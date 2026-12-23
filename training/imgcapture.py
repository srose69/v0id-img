"""The donor file of ``train.py --init-donor``: the experts of a DSMoE donor (DiT with mixture-of-experts layers, yhlleo/EfficientMoE) and the tokens each of them received.

pictures -> latent of the VAE the donor was trained with (256 x 256, centre crop) -> the DiT of the donor at several noise levels (rectified flow,
``z_t = t z_1 + (1 - t) noise``, the unconditional class) with a forward hook on the experts of every MoE layer. For a routed expert the rows it was given, for the shared
expert a sample of the rows of every pass. The MoE layers of the donor, in depth order, go to the blocks of the model that ``--blocks`` names (by default spread over the
depth of the model). The donor, the VAE it needs and its code come from ``python fetch.py donor-b donor``.

The rows are kept in half precision; ``model/donor.py`` widens them. A routed expert that the donor's router rarely chose has few rows: below the width of the model the
width cannot be cut by PCA for it, and ``--init-donor`` leaves it as initialised (the report says so). More pictures and noise levels give more rows to the rare ones; one
that the router never chose stays without any.
"""
import contextlib
import importlib
import re
import sys
from pathlib import Path

import torch

from .imgdata import cover_crop, list_images

SIZE = 256                                            # the resolution the DSMoE donors were trained at
LATENT_SCALE = 0.18215                                # of the SD VAE
SHARED_ROWS = 128                                     # rows of the shared expert kept from every pass
PLAIN_TYPES = ('list', 'dict', 'set', 'tuple', 'frozenset', 'int', 'float', 'str', 'bool')
ALLOWED_PREFIXES = ('omegaconf.', 'typing.Any', 'collections.defaultdict', 'collections.OrderedDict', 'argparse.Namespace')


def spread(donor_layers, blocks):
    """Where the MoE layers of a donor go: block indices at the same relative depth, strictly increasing."""
    if donor_layers > blocks:
        raise ValueError(f'the donor has {donor_layers} MoE layers and the model {blocks} blocks: name the blocks with --blocks')
    out = [round((j + 0.5) * blocks / donor_layers - 0.5) for j in range(donor_layers)]
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f'the layers of the donor do not spread over {blocks} blocks ({out}): name the blocks with --blocks')
    return out


def load_donor_checkpoint(path):
    """``torch.load(weights_only=True)`` of a donor checkpoint. The training config stored beside its weights is an omegaconf object: the unpickler is allowed exactly the
    classes it asks for out of a short list of harmless ones, nothing else (no code from a file runs)."""
    allowed = []
    for _ in range(24):
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        except Exception as error:
            match = re.search(r'Unsupported global: GLOBAL ([\w\.]+)', str(error))
            if not match:
                raise
            name = match.group(1)
            if name in PLAIN_TYPES:
                import builtins
                allowed.append(getattr(builtins, name))
            elif name.startswith(ALLOWED_PREFIXES):
                module, _, attribute = name.rpartition('.')
                allowed.append(getattr(importlib.import_module(module), attribute))
            else:
                raise ValueError(f'{path} wants {name}, which is not on the list of what a donor checkpoint may contain') from error
    raise RuntimeError(f'{path}: too many classes asked for while unpickling')


@contextlib.contextmanager
def donor_code(folder):
    """The package ``models`` of the code of the donor (``folder`` is the checkout of EfficientMoE) importable for the length of a ``with``."""
    path = str(Path(folder) / 'DSMoE')
    if not (Path(path) / 'models' / 'models_DSMoE.py').is_file():
        raise FileNotFoundError(f'{folder}: no DSMoE/models/models_DSMoE.py (python fetch.py donor-code)')
    sys.path.insert(0, path)
    try:
        yield importlib.import_module('models.models_DSMoE')
    finally:
        sys.path.remove(path)


def build_donor(donor_dir, code_dir):
    """-> the DiT of the donor in eval mode on the CPU, its config (omegaconf)."""
    from omegaconf import OmegaConf
    donor_dir = Path(donor_dir)
    config = OmegaConf.load(next(donor_dir.glob('config_*.yaml')))
    with donor_code(code_dir) as module:
        model = module.DiT(**config.model.params)
    state = load_donor_checkpoint(donor_dir / 'checkpoints' / '0700000.pt')
    missing, unexpected = model.load_state_dict(state['ema'] if 'ema' in state else state, strict=False)
    if missing or unexpected:
        raise ValueError(f'{donor_dir}: {len(missing)} missing and {len(unexpected)} unexpected weights for the code of the donor')
    return model.eval(), config


def donor_weights(mlp):
    """(gate G, up U, down D) of an expert as half tensors: G, U [neurons, width], D [width, neurons]."""
    return tuple(w.detach().half().cpu() for w in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight))


@torch.no_grad()
def capture(donor_dir, code_dir, sd_vae, images, blocks=None, model_blocks=None, device='cpu', limit=None, noise_levels=8, per_expert=4000, seed=0, log=print):
    """-> ``{'blocks': {block: {'donor': {'experts': [(G, U, D)], 'shared': (G, U, D)}, 'calibration': {'experts': [rows or None], 'shared': rows}}}}``.
    blocks: the indices (0-based) of the blocks the MoE layers of the donor go to, in order, or None to spread them over ``model_blocks`` blocks;
    images: a folder; limit: the most pictures to use."""
    from diffusers import AutoencoderKL
    from PIL import Image
    device = torch.device(device)
    model, config = build_donor(donor_dir, code_dir)
    layers = [i for i, block in enumerate(model.blocks) if block.use_moe]
    if blocks is None and model_blocks is None:
        raise ValueError('name the blocks the MoE layers of the donor go to, or the number of blocks of the model to spread them over')
    blocks = spread(len(layers), model_blocks) if blocks is None else blocks
    if len(blocks) != len(layers):
        raise ValueError(f'the donor has {len(layers)} MoE layers (blocks {layers}), {len(blocks)} blocks of the model were named')
    width, experts = config.model.params.hidden_size, config.model.params.MoE_config.num_experts
    model = model.to(device)
    null_class = model.y_embedder.embedding_table.num_embeddings - 1               # the unconditional label: the last row of the table
    vae = AutoencoderKL.from_pretrained(str(sd_vae)).to(device).eval()
    paths = list_images(images)[:limit]
    if not paths:
        raise FileNotFoundError(f'no pictures in {images}')
    log(f'donor {width} wide, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters, MoE layers {layers} -> blocks {list(blocks)}; {len(paths)} pictures x {noise_levels} noise levels')

    rows = {i: {'experts': [[] for _ in range(experts)], 'shared': []} for i in layers}
    chooser = torch.Generator().manual_seed(seed)

    def hook(layer):
        def run(module, arguments):
            hidden, index, _ = arguments
            hidden, index = hidden.detach().half().cpu(), index.detach().cpu()
            for e, taken in enumerate(rows[layer]['experts']):
                chosen = (index == e).any(1)
                if chosen.any():
                    taken.append(hidden[chosen])
            rows[layer]['shared'].append(hidden[torch.randperm(len(hidden), generator=chooser)[:SHARED_ROWS]])
        return run

    handles = [model.blocks[i].mlp.experts.register_forward_pre_hook(hook(i)) for i in layers]
    times = torch.linspace(0.05, 0.95, noise_levels)
    noise = torch.Generator(device=device).manual_seed(seed)
    try:
        for n, path in enumerate(paths):
            x = torch.from_numpy(cover_crop(Image.open(path).convert('RGB'), SIZE, SIZE)).permute(2, 0, 1)[None].float().to(device) * 2 - 1
            z1 = vae.encode(x).latent_dist.sample().mul(LATENT_SCALE)
            for t in times:
                zt = t * z1 + (1 - t) * torch.randn(z1.shape, device=device, generator=noise)
                model(zt, t.view(1).to(device), torch.tensor([null_class], device=device))
            if (n + 1) % 10 == 0 or n + 1 == len(paths):
                log(f'{n + 1}/{len(paths)} pictures')
    finally:
        for handle in handles:
            handle.remove()

    def keep(parts, cap):
        taken = torch.cat(parts) if parts else torch.zeros(0, width, dtype=torch.half)
        return taken[torch.randperm(len(taken), generator=chooser)[:cap]] if len(taken) > cap else taken

    out = {}
    for layer, block in zip(layers, blocks):
        mlp = model.blocks[layer].mlp
        seen = [keep(parts, per_expert) for parts in rows[layer]['experts']]
        calibration = {'experts': [taken if len(taken) else None for taken in seen], 'shared': keep(rows[layer]['shared'], 4 * per_expert)}
        out[int(block)] = {'donor': {'experts': [donor_weights(expert) for expert in mlp.experts.blocks], 'shared': donor_weights(mlp.shared_experts)}, 'calibration': calibration}
        counts = sorted(len(taken) for taken in seen)
        log(f'donor layer {layer} -> block {block}: rows per expert min {counts[0]} median {counts[len(counts) // 2]} max {counts[-1]}, shared {len(calibration["shared"])}')
    return {'blocks': out}
