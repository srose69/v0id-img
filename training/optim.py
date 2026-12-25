"""Optimizers: adamw (mlops AdamW on CUDA, torch AdamW otherwise), muon (+ adamw for the rest),
adamwqat (NVFP4 weights trained in place by mlops AdamWQAT, adamw for the dense rest)."""
import re

import torch

OPTIMIZERS = ('adamw', 'muon', 'adamwqat')
# 2-D hidden matrices that Muon orthogonalizes: the projections of the attention, of the SwiGLU experts (gate, up, down, memory) and the shared weight of SwiMGLU;
# everything else (embeddings, routers, the bank and its readers, the modulator, norms, mHC, mask logits, heads, ...) is trained by AdamW.
MUON_NAME = re.compile(r'\.attn\.(q|k|v|gate|o)_proj\.weight$|\.(gate|up|down|mem)_proj\.weight$|\.(experts\.\d+|shared)\.weight$')


# The epsilon of Adam of the dense part is that of the NVFP4 weights (AdamWQAT's default): the gradient of many families at the start (the rows of the banks, the readers of the memory, W_S, the heads that read the
# streams) is below 1e-8 per element, and an epsilon of 1e-8 would make Adam a plain SGD with a tiny rate on them; at 1e-12 they move (measured on a fresh model: the visual bank 12 times as far in 24 steps, the loss the same).
ADAM_EPS = 1e-12

# What is a table or a coordinate and not a weight that should be small: the shift, scale and gate of a block (``delta``) and the embeddings of the round and the iteration (they start at unit rms), the phases of
# ToPE (angles: decay pulls them to 0, which is a rotation), the rows of the banks (a lookup: decay is forgetting the rows that are not addressed this step), the routers and the offsets of the experts.
NO_DECAY = re.compile(r'(^|\.)(delta|e_in|e_out|rot_in|rot_out|rows|router_weight|offset_scale|offset_shift)$')


class OptimizerSet:
    """Several optimizers behaving as one; ``base_lr`` of every group drives the LR schedule."""
    def __init__(self, optimizers):
        self.optimizers = optimizers
        for group in self.param_groups:
            group['base_lr'] = group['lr']

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def set_lr_factor(self, factor):
        for group in self.param_groups:
            group['lr'] = group['base_lr'] * factor

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.optimizers:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, states):
        for o, s in zip(self.optimizers, states):
            o.load_state_dict(s)


def _adamw(params, lr, weight_decay, betas, device, names=None):
    """Weight decay on matrices only; norms, biases and scalar gates are not decayed, nor is what is not a matrix of weights though it is stored as one (``NO_DECAY``): ``names`` maps id(p) to the name."""
    decayed = lambda p: p.ndim >= 2 and not (names and NO_DECAY.search(names.get(id(p), '')))
    groups = [{'params': [p for p in params if decayed(p)], 'weight_decay': weight_decay},
              {'params': [p for p in params if not decayed(p)], 'weight_decay': 0.}]
    groups = [g for g in groups if g['params']]
    if device.type == 'cuda':
        try:
            from mlops.optim import AdamW
            return AdamW(groups, lr=lr, betas=betas, eps=ADAM_EPS)
        except ImportError:
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=ADAM_EPS)


def _muon(params, lr, weight_decay, momentum):
    if hasattr(torch.optim, 'Muon'):   # torch >= 2.9
        return torch.optim.Muon(params, lr=lr, weight_decay=weight_decay, momentum=momentum)
    try:
        from muon import SingleDeviceMuon  # pip: muon-optimizer (Keller Jordan's reference)
    except ImportError as error:
        raise RuntimeError('--optim muon needs torch >= 2.9 or the muon-optimizer package') from error
    return SingleDeviceMuon(params, lr=lr, weight_decay=weight_decay, momentum=momentum)


def build_optimizer(model, name, device, lr, weight_decay=0.01, betas=(0.9, 0.999),
                    muon_lr=0.02, muon_momentum=0.95):
    if name not in OPTIMIZERS:
        raise ValueError(f'unknown optimizer {name!r}; choose from {OPTIMIZERS}')
    names = {id(p): n for n, p in model.named_parameters()}
    if name == 'adamwqat':
        from mlops.optim import AdamWQAT, split_params
        dense, qat = split_params(model)
        if not qat:
            raise ValueError('adamwqat found no NVFP4 layers; convert the model first (training.qat)')
        return OptimizerSet([_adamw(dense, lr, weight_decay, betas, device, names),
                             AdamWQAT(qat, lr=lr, betas=betas, weight_decay=weight_decay)])
    params = [p for p in model.parameters() if p.requires_grad]
    if name == 'adamw':
        return OptimizerSet([_adamw(params, lr, weight_decay, betas, device, names)])
    hidden = [p for p in params if p.ndim == 2 and MUON_NAME.search('.' + names[id(p)])]
    ids = {id(p) for p in hidden}
    rest = [p for p in params if id(p) not in ids]
    if not hidden:
        raise ValueError('muon found no hidden 2-D matrices')
    return OptimizerSet([_muon(hidden, muon_lr, weight_decay, muon_momentum),
                         _adamw(rest, lr, weight_decay, betas, device, names)])
