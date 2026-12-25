"""Running v0id-img: loading a checkpoint and editing a picture (prefix once, source once, then the Euler steps of the sampler)."""
from pathlib import Path
import warnings

import numpy as np
import torch
from tokenizers import Tokenizer

from model import build_model, stored_config
from . import imgbundle
from .imgcodec import is_hub_id
from . import imgflow as FL
from . import imgprompt as P


FORMAT = 'v0id-img-ckpt-v1'


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def qat_include(name):
    """NVFP4 for the weights of the experts, the shared experts and the attention (the text layers' included); the rest stays dense. The name is taken with a dot on both sides, so a
    module that is itself an expert or a shared expert (a SwiMGLU one has its own weight) is included as well as its layers."""
    return any(part in f'.{name}.' for part in ('.experts.', '.shared.', '.attn.', '.mlp.'))


def load_weights(model, state, device='cpu', strict=True):
    """Loads a state dict; a checkpoint trained with NVFP4 QAT keeps the quantized layers, so the model is converted the same way first
    (mlops is needed for that)."""
    if any(key.endswith('.nvfp4_data') for key in state):
        from .qat import convert_to_qat
        convert_to_qat(model, device, include=qat_include)
    return model, model.load_state_dict(state, strict=strict)


def load_stored(model, state, device='cpu'):
    """``load_weights`` of a stored model, strict, except for the weights that a model of an older form did not have (``model.model.LEGACY_ZERO``): those are zero, so the model
    computes what the stored one did."""
    from model.model import without_legacy, zero_legacy
    model, result = load_weights(model, without_legacy(state), device, strict=False)
    missing = zero_legacy(model, list(result.missing_keys))
    if missing or result.unexpected_keys:
        raise RuntimeError(f'the weights do not fit the config (missing {missing[:3]}, unexpected {list(result.unexpected_keys)[:3]})')
    return model, result


def load_checkpoint(path, device='cpu', kernels=True):
    """-> model (eval), cfg, tokenizer, the payload (for a bundle its meta.json). ``path`` is a checkpoint of the trainer or a .srs bundle (pack.py); both hold
    the resolved config, so no YAML is needed. On CUDA the model runs with the kernels (model/fast.py) unless ``kernels`` is False; without nvcc, or with
    sizes the kernels cannot take, it runs in PyTorch and says so."""
    resident = False
    if imgbundle.is_bundle(path):
        from model import fast, fp4
        resident = kernels and torch.device(device).type == 'cuda' and fp4.available() and fast.FP4 != 'off'          # NVFP4 weights of the experts stay NVFP4 on the device
        model, cfg, tokenizer, payload = imgbundle.load(path, resident=resident)
    else:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload.get('format') != FORMAT:
            raise ValueError(f"{path}: not a v0id-img checkpoint or bundle (format {payload.get('format')!r})")
        cfg = stored_config(payload['config'])
        model, _ = load_stored(build_model(cfg, radio_dim=payload.get('radio_dim')), payload['state'], device)
        tokenizer = Tokenizer.from_str(payload['tokenizer_json'])
    model = model.to(device).eval()
    if kernels and torch.device(device).type == 'cuda':
        try:
            model.enable_kernels()
        except (ValueError, RuntimeError) as error:
            if resident:
                raise RuntimeError(f'the NVFP4 weights of the experts were kept as NVFP4 for the kernels, which cannot run: {error}') from error
            warnings.warn(f'the CUDA kernels are off, the model runs in PyTorch: {error}')
    return model, cfg, tokenizer, payload


def model_sources(path, payload, cfg, vae=None, radio=None):
    """-> the VAE and C-RADIO to open for a model: what was passed; else the files a full bundle holds (unpacked into the cache); else where the run that made the model
    kept them, when that is a hub id or a path that is still there; else None, the hub id of the default. A model that runs through the toy VAE or the toy extractor
    needs no files. Whether C-RADIO's code may run is never read from a file: that stays a flag of the caller."""
    chosen = {'vae': vae, 'radio': radio}
    bundle = imgbundle.is_bundle(path)
    for part in chosen:
        if chosen[part] is not None or not imgbundle.uses_network(cfg, part):
            continue
        if bundle:
            chosen[part] = imgbundle.full_folder(path, part)
        if chosen[part] is None:
            recorded = ((payload.get('sources') if bundle else payload.get('args')) or {}).get(part)
            if recorded and (is_hub_id(recorded) or Path(recorded).exists()):
                chosen[part] = recorded
            elif recorded:
                warnings.warn(f'{path} was made with the {part} at {recorded}, which is not here: the default is used (--{part} names another)')
    return chosen['vae'], chosen['radio']


@torch.no_grad()
def edit(model, cfg, codec, radio, tokenizer, hasher, image, fields, steps=None, seed=0, outer=None, inner=None, device='cpu', dtype=None, progress=None,
         preview_every=0, vhasher=None):
    """image: float [H, W, 3] sRGB in [0, 1] with the sides a multiple of the pixels of a token; fields: {'scene', 'edit', 'not', 'note'}.
    -> the edited picture, float [H, W, 3] in [0, 1]. The prefix (text, statistics) and the source latents are computed once.
    progress(step, steps, picture) is called after every step of the sampler; every ``preview_every`` steps (0: never) ``picture`` is the estimate of the finished
    picture at that step (float [H, W, 3], decoded by the VAE), otherwise None; an exception raised by it stops the edit."""
    steps = steps or cfg.flow.steps
    height, width = image.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().to(device)
    z_x, grid = codec.encode(x * 2 - 1)
    f_x = radio(x).to(z_x.dtype) if radio is not None else None                # C-RADIO runs in half; the model takes what the latents are
    stats = P.image_stats(image)
    ids = P.build_ids(tokenizer, cfg.prompt, fields, P.stat_block_ids(stats) if cfg.prompt.stats.tokens else None)
    slots = None
    if hasher is not None:
        slots = torch.from_numpy(P.bank_slots(ids, hasher, cfg.prompt))[None].to(device)
    stat_vec = torch.from_numpy(P.stat_vector(stats))[None].to(device)
    vprep = None                                    # the visual bank of this picture and command: made once, read at every step of the sampler
    if vhasher is not None:
        vprep = model.visual_prep(z_x, grid, torch.from_numpy(P.command_grams(ids, vhasher, cfg.prompt))[None].to(device))
    with torch.autocast(device_type=torch.device(device).type, dtype=dtype, enabled=dtype is not None):
        prefix = model.encode_prompt(torch.from_numpy(ids)[None].to(device), stat_vec, cache_kv=True)

        def velocity(noisy, sigma):
            out = model(noisy, z_x, f_x, sigma, prefix, grid, slots=slots, outer=outer, inner=inner, vprep=vprep)
            return out.velocities[-1][1].float()

        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = FL.make_noise(z_x.shape, grid, cfg, generator=generator).to(device)
        sigmas = FL.sigma_schedule(steps, z_x.shape[1])

        def after_step(step, total, x, v, sigma):
            if progress is None:
                return
            estimate = None
            if preview_every and step < total and step % preview_every == 0:
                with torch.autocast(device_type=torch.device(device).type, enabled=False):
                    estimate = to_picture(codec.decode(x - sigma * v, grid))
            progress(step, total, estimate)

        tokens = FL.euler_sample(velocity, noise, sigmas, after_step)
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        return to_picture(codec.decode(tokens, grid))


def to_picture(decoded):
    """The output of the VAE [1, 3, H, W] in [-1, 1] -> float [H, W, 3] in [0, 1]."""
    return (decoded.float() * 0.5 + 0.5)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
