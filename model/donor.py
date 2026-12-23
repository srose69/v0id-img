"""Initialising the experts of v0id-img from the experts of a donor MoE whose experts are SwiGLU (DSMoE / EfficientMoE): the weights are carried
over and the output matrix is refitted on real tokens that the donor's experts saw.

For a donor expert with ``gate G, up U [h, d_d]`` and ``down D [d_d, h]`` and calibration tokens ``x [N, d_d]``:

1. width (only if the trunk is narrower, ``d < d_d``): ``Q_in`` the ``d`` leading eigenvectors of the covariance of the inputs, the linear
   reconstruction ``R = S Q_in^T (Q_in S Q_in^T)^+``, ``Q_out`` the same for the outputs; the best ``hidden'`` neurons by
   ``mean|SiLU(G_j x) (U_j x)| * |D[:, j]|`` are kept; ``G' = G[sel] R``, ``U' = U[sel] R``, ``D' = Q_out D[:, sel]``, the tokens become ``Q_in x``;
2. a SwiGLU expert takes ``G', U'``;
3. a SwiMGLU expert takes one shared ``W`` that holds, in every row, the columns of whichever of ``G'``, ``U'`` is relatively larger
   (``|G_jc| / |G_j| >= |U_jc| / |U_j|`` goes to the gate), with the first mask equal to that choice and the other three masks equal to one
   (their value branches are zero); the rest is learned when the training goes on;
4. the output matrix ``P = (H^T H / N + lambda I)^{-1} H^T Y / N`` with ``lambda = 1e-2 mean diag(H^T H / N)`` for ``H`` the hidden activations of the
   new expert and ``Y`` the output of the donor expert; an expert with fewer than 300 tokens keeps the donor's ``D`` times one fitted scalar, one with
   fewer than 30 gets the median scalar of the others of its block.

Fitting from data is needed: a fit from the weights alone does not carry over to real tokens, which are low-rank, off-centre and routed by the donor.

The scale of a transplanted expert is set apart from the function it carries, in two steps, so that every expert of the trunk, transplanted or not, writes in the same range:

0. the input: the tokens of the donor have their own rms ``s`` (about 0.25 after the width is cut), the trunk gives an expert inputs at unit rms. The expert is written for
   the tokens ``x / s``: ``G' = s G``, ``U' = s U``, so that on a unit-rms input it computes what the donor computes on ``x`` (a SwiGLU is quadratic in its input: left as it is
   the same weights would give an output ``(1 / s)^2`` times larger);
5. the output: ``P`` is multiplied by one factor so that the output of the expert on these tokens has the rms of the output of a freshly initialised expert of the same block
   on them. An expert that saw no tokens takes the median ``s`` of its block and unit-rms Gaussian probes for both of these.
"""
import torch
from torch.nn import functional as F

RIDGE = 1e-2
MIN_FIT, MIN_SCALE = 300, 30


def _error(prediction, target):
    return float((prediction - target).square().sum() / target.square().sum().clamp_min(1e-12))


@torch.no_grad()
def donor_function(G, U, D, x):
    return (F.silu(x @ G.T) * (x @ U.T)) @ D.T


@torch.no_grad()
def neuron_scores(G, U, D, x):
    """mean_x |SiLU(G_j x) (U_j x)| * |D[:, j]|: how much neuron j writes."""
    return (F.silu(x @ G.T) * (x @ U.T)).abs().mean(0) * D.norm(dim=0)


@torch.no_grad()
def width_basis(x, y, d):
    """-> Q_in [d, d_d], R [d_d, d], Q_out [d, d_out]: the leading eigenvectors of the covariances of the tokens and of the outputs."""
    def top(a):
        cov = a.T @ a / len(a)
        _, vectors = torch.linalg.eigh(cov)
        return vectors[:, -d:].flip(-1).T, cov
    q_in, cov = top(x)
    reconstruction = cov @ q_in.T @ torch.linalg.pinv(q_in @ cov @ q_in.T)
    q_out, _ = top(y)
    return q_in, reconstruction, q_out


@torch.no_grad()
def reduce_width(G, U, D, x, d, hidden=None):
    """-> G', U', D', x': the donor expert in a trunk of width ``d`` (and ``hidden`` neurons: the best ones)."""
    q_in, r, q_out = width_basis(x, donor_function(G, U, D, x), d)
    if hidden is not None and hidden < G.shape[0]:
        keep = neuron_scores(G, U, D, x).topk(hidden).indices.sort().values
        G, U, D = G[keep], U[keep], D[:, keep]
    return G @ r, U @ r, q_out @ D, x @ q_in.T


@torch.no_grad()
def split_columns(G, U):
    """The shared W and the choice of the gate: where the column is relatively larger in G it goes to the gate, else to the value branch."""
    to_gate = G.abs() / G.norm(dim=1, keepdim=True).clamp_min(1e-12) >= U.abs() / U.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.where(to_gate, G, U), to_gate


@torch.no_grad()
def fit_output(h, y):
    """P [hidden, d_out] by ridge regression of the outputs y on the hidden activations h."""
    gram = h.T @ h / len(h)
    ridge = RIDGE * gram.diagonal().mean()
    return torch.linalg.solve(gram + ridge * torch.eye(gram.shape[0], device=h.device, dtype=h.dtype), h.T @ y / len(h))


@torch.no_grad()
def fit_scalar(h_out, y):
    """The scalar s that minimises |s h_out - y|."""
    return float((h_out * y).sum() / h_out.square().sum().clamp_min(1e-12))


def _rms(x):
    return float(x.float().square().mean().sqrt())


@torch.no_grad()
def rebase_input(G, U, x):
    """-> G', U', x', s: the same function on tokens at unit rms (x' = x / s, G' = s G, U' = s U)."""
    s = max(_rms(x), 1e-12)
    return G * s, U * s, x / s, s


@torch.no_grad()
def match_output(expert, tokens, target):
    """Multiplies the output matrix of ``expert`` so that its output on ``tokens`` has the rms ``target``. -> the factor."""
    weight = expert.down_proj.weight
    factor = target / max(_rms(expert(tokens.to(weight))), 1e-12)
    weight.mul_(factor)
    return factor


@torch.no_grad()
def convert_expert(G, U, D, x, kind, fallback=None):
    """-> dict(weights, error, mode, scalar) for a SwiGLU (``G``, ``U``, ``P``) or SwiMGLU (``W``, ``to_gate``, ``P``) target.
    mode: ``fit`` (300 tokens or more), ``scalar`` (30 or more), ``fallback`` (fewer, with ``fallback`` given) or ``unseen`` (fewer, none given)."""
    n = len(x)
    target = donor_function(G, U, D, x)
    if kind == 'swiglu':
        weights, hidden = {'G': G, 'U': U}, F.silu(x @ G.T) * (x @ U.T)
    else:
        W, to_gate = split_columns(G, U)
        weights = {'W': W, 'to_gate': to_gate}
        hidden = F.silu(x @ (W * to_gate).T) * (x @ (W * ~to_gate).T)
    if n < MIN_SCALE:
        if fallback is None:
            return {'weights': None, 'error': None, 'mode': 'unseen', 'scalar': None}
        return {'weights': {**weights, 'P': D.T * fallback}, 'error': None, 'mode': 'fallback', 'scalar': None}
    if n >= MIN_FIT:
        P, mode, scalar = fit_output(hidden, target), 'fit', None
    else:
        scalar = fit_scalar(hidden @ D.T, target)
        P, mode = D.T * scalar, 'scalar'
    return {'weights': {**weights, 'P': P}, 'error': _error(hidden @ P, target), 'mode': mode, 'scalar': scalar}


@torch.no_grad()
def write_expert(expert, weights):
    """Writes a converted expert into a SwiGLUExpert or a SwiMGLUExpert (plain, not NVFP4-converted); the memory projection keeps its init."""
    expert.down_proj.weight.copy_(weights['P'].T.to(expert.down_proj.weight))
    if 'W' in weights:
        expert.weight.copy_(weights['W'])
        logits = torch.ones_like(expert.mask_logits)
        logits[0] = torch.where(weights['to_gate'], 1.0, -1.0)
        expert.mask_logits.copy_(logits)
    else:
        expert.gate_proj.weight.copy_(weights['G'])
        expert.up_proj.weight.copy_(weights['U'])


def _prepare(weights, tokens, dim, hidden):
    """The donor expert in the width and the number of neurons of the target: (G, U, D, x), or None when there are too few tokens to reduce the width."""
    G, U, D = (w.float() for w in weights)
    x = tokens.float()
    if G.shape[1] != dim:
        if len(x) < dim:
            return None
        G, U, D, x = reduce_width(G, U, D, x, dim, hidden)
    elif hidden < G.shape[0]:
        score = neuron_scores(G, U, D, x) if len(x) else G.norm(dim=1) * U.norm(dim=1) * D.norm(dim=0)       # without tokens: by the weights alone
        keep = score.topk(hidden).indices.sort().values
        G, U, D = G[keep], U[keep], D[:, keep]
    if G.shape[0] < hidden:
        raise ValueError(f'the donor expert has {G.shape[0]} neurons, the expert needs {hidden}')
    return G, U, D, x


@torch.no_grad()
def init_block(block, donor, calibration):
    """Initialises the routed and the shared experts of a block of V0IDImg from a donor MoE layer.

    donor: ``{'experts': [(G, U, D), ...], 'shared': (G, U, D) or None}``; calibration: ``{'experts': [tokens or None, ...], 'shared': tokens}`` in
    the input space of the donor. Expert i of the block takes expert i of the donor (the donor needs at least as many). -> a report per expert."""
    kind, dim, hidden = block.block.ffn.kind, block.cfg.dim, block.block.ffn.hidden
    routed = block.moe.experts
    if len(donor['experts']) < len(routed):
        raise ValueError(f'the donor has {len(donor["experts"])} experts, the block needs {len(routed)}')
    report, pending, scalars, inputs, factors = {}, [], [], [], []
    for i, expert in enumerate(routed):
        tokens = calibration['experts'][i]
        tokens = torch.zeros(0, donor['experts'][i][0].shape[1]) if tokens is None else tokens
        prepared = _prepare(donor['experts'][i], tokens, dim, hidden)
        if prepared is None or len(prepared[3]) < MIN_SCALE:
            pending.append(i)
            report[f'expert{i}'] = {'mode': 'unseen', 'tokens': len(tokens)}
            continue
        G, U, x, s = rebase_input(prepared[0], prepared[1], prepared[3])
        target = _rms(expert(x.to(expert.down_proj.weight)))                       # what the expert gives on them before it is overwritten
        result = convert_expert(G, U, prepared[2], x, kind)
        write_expert(expert, result['weights'])
        factor = match_output(expert, x, target)
        inputs.append(s), factors.append(factor)
        if result['scalar'] is not None:
            scalars.append(result['scalar'])
        report[f'expert{i}'] = {'mode': result['mode'], 'error': result['error'], 'tokens': len(tokens), 'input_scale': s, 'output_scale': factor}
    fallback = float(torch.tensor(scalars).median()) if scalars else 1.0
    s_block = float(torch.tensor(inputs).median()) if inputs else 1.0
    probe = torch.randn(256, dim, generator=torch.Generator().manual_seed(0))
    for i in pending:
        weights = donor['experts'][i]
        if weights[0].shape[1] != dim:                         # no tokens to reduce the width with: the expert keeps its initial weights
            report[f'expert{i}']['mode'] = 'untouched'
            continue
        G, U, D, _ = _prepare(weights, torch.zeros(0, dim), dim, hidden)
        target = _rms(routed[i](probe.to(routed[i].down_proj.weight)))
        result = convert_expert(G * s_block, U * s_block, D, torch.zeros(0, dim), kind, fallback=fallback)
        write_expert(routed[i], result['weights'])
        factor = match_output(routed[i], probe, target)
        report[f'expert{i}'] = {'mode': 'fallback', 'error': None, 'tokens': report[f'expert{i}']['tokens'], 'input_scale': s_block, 'output_scale': factor}
    shared_tokens = calibration.get('shared')
    if block.shared is not None and donor.get('shared') is not None and shared_tokens is not None:
        prepared = _prepare(donor['shared'], shared_tokens, dim, block.block.shared.hidden)
        if prepared is not None:
            G, U, x, s = rebase_input(prepared[0], prepared[1], prepared[3])
            target = _rms(block.shared(x.to(block.shared.down_proj.weight)))
            result = convert_expert(G, U, prepared[2], x, kind)
            report['shared'] = {'mode': result['mode'], 'error': result['error'], 'tokens': len(shared_tokens)}
            if result['weights'] is not None:
                write_expert(block.shared, result['weights'])
                report['shared'].update(input_scale=s, output_scale=match_output(block.shared, x, target))
    return report
