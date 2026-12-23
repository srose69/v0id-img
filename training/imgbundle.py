"""The .srs bundle of v0id-img: one file to run a model on, without the optimizer, the QAT machinery or the YAML.

A stored zip: ``meta.json`` (name, stage, step, the dtype of the weights, radio_dim), ``config.json`` (the resolved model config), ``model.pt`` (the weights,
readable with ``torch.load(weights_only=True)``) and ``tokenizer.json``. The masks of SwiMGLU are stored as one bit per weight, the weights of an NVFP4 QAT
checkpoint stay NVFP4 (packed codes, block scales, amax: a quarter of the size of fp16); ``--dtype fp16`` halves the dense ones. ``load`` decodes everything to dense
float32 tensors with numpy, so a bundle needs neither mlops nor a GPU; ``load(path, resident=True)`` (what ``load_checkpoint`` does for a CUDA model with kernels) keeps the
NVFP4 weights of the experts and of the shared experts as NVFP4, and the masks of their SwiMGLU as bits: the kernels of inference read them in that form (model/fp4.py).
"""
import contextlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import torch
from tokenizers import Tokenizer

from dynamik.nvfp4 import dequantize_nvfp4
from model import build_model, config_from_dict, config_to_dict
from model.experts import without_weights

FORMAT = 'srs-img-v1'
CHECKPOINT_FORMAT = 'v0id-img-ckpt-v1'
DROPPED = ('assignment_counts', 'last_counts', 'num_updates', 'qat_state', 'nvfp4_format', 'load', 'candidate')       # training bookkeeping
STAY_FP32 = ('router', 'selection_bias', 'norm', 'alpha', 'bias', 'a_log', 'delta', 'e_in', 'e_out')
QUANTIZABLE = re.compile(r'\.(experts\.\d+|shared)\.(weight|gate_proj\.weight|up_proj\.weight|down_proj\.weight|mem_proj\.weight)$|\.attn\.(q|k|v|o)_proj\.weight$|'
                         r'\.mlp\.(gate|up|down)_proj\.weight$')


def is_bundle(path):
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return 'meta.json' in archive.namelist() and json.loads(archive.read('meta.json')).get('format') == FORMAT


def logical_name(prefix):
    """The module prefix of the buffers of a QAT layer -> the weight name the dense model uses."""
    return (prefix[:-len('.qat_weight')] if prefix.endswith('.qat_weight') else prefix) + '.weight'


def quantized_parts(data, scales, amax, ue5m3, scale_max, cols):
    rows = data.shape[0]
    return {'q4': data.reshape(rows, -1)[:, :cols // 2].contiguous(), 'q4_scales': scales.reshape(-1, scales.shape[-1])[:rows, :cols // 16].contiguous(),
            'q4_amax': amax.reshape(-1).float().contiguous(), 'q4_fmt': torch.tensor([int(ue5m3), int(scale_max)], dtype=torch.int32)}


def pack_state(state, dtype):
    """The state dict of a checkpoint -> the tensors of the bundle. dtype: fp32 | fp16 | nvfp4 (post-training quantization on CUDA)."""
    packed, quantized = {}, {}
    for name, tensor in state.items():
        prefix, _, leaf = name.rpartition('.')
        if leaf in DROPPED:
            continue
        if leaf == 'nvfp4_data':
            fmt = state[f'{prefix}.nvfp4_format'].tolist()
            data, scales, amax = tensor.cpu(), state[f'{prefix}.nvfp4_scales'].cpu(), state[f'{prefix}.nvfp4_amax'].cpu().view(torch.float32)
            quantized[logical_name(prefix)] = quantized_parts(data, scales, amax, fmt[0], fmt[1], data.shape[1] * 2)
        elif leaf in ('nvfp4_scales', 'nvfp4_amax'):
            continue
        elif leaf == 'mask_logits':                          # one bit per weight: bit k % 8 of byte k // 8, [mask, row, K / 8]
            packed[f'{prefix}.bits'] = torch.from_numpy(np.packbits((tensor.detach().cpu() >= 0).numpy(), axis=-1, bitorder='little'))
        else:
            packed[name] = tensor.detach().cpu().contiguous().clone()
    if dtype == 'nvfp4':
        import nvfp4effma
        for name in [n for n in packed if QUANTIZABLE.search(n) and packed[n].ndim == 2 and packed[n].shape[1] % 64 == 0]:
            q = nvfp4effma.quantize(packed.pop(name).float().cuda())
            quantized[name] = quantized_parts(q.data.cpu(), q.scales.view(torch.uint8).cpu(), q.global_scale.cpu(), q.ue5m3,
                                              q.scale_max or (114688 if q.ue5m3 else 448), q.cols)
    for name, parts in quantized.items():
        if dtype in ('fp32', 'fp16'):                         # a dense bundle from an NVFP4 checkpoint: decode now
            packed[name] = torch.from_numpy(dequantize_nvfp4(parts['q4'].numpy(), parts['q4_scales'].numpy(), parts['q4_amax'].numpy(), parts['q4_fmt'].tolist(),
                                                              parts['q4'].shape[1] * 2))
        else:
            for suffix, tensor in parts.items():
                packed[name[:-len('weight')] + suffix] = tensor
    if dtype == 'fp16':
        for name, tensor in packed.items():
            if tensor.dtype == torch.float32 and tensor.numel() >= 4096 and not any(part in name for part in STAY_FP32):
                packed[name] = tensor.half()
    return packed


RESIDENT = re.compile(r'\.(experts\.\d+|shared)\.(weight|gate_proj\.weight|up_proj\.weight|down_proj\.weight|mem_proj\.weight)$')


def dense_state(packed, kept=None):
    """The tensors of a bundle -> the state dict of the dense model (float32): NVFP4 decoded, mask bits unpacked to +-1 logits. ``kept`` (a dict): the NVFP4 weights of the
    experts and the shared experts are not decoded, their parts (q4, q4_scales, q4_amax, q4_fmt) are put into it under the name of the weight."""
    state = {}
    for name, tensor in packed.items():
        prefix, _, leaf = name.rpartition('.')
        if leaf in ('q4_scales', 'q4_amax', 'q4_fmt'):
            continue
        if leaf == 'q4':
            parts = [packed[f'{prefix}.{suffix}'] for suffix in ('q4_scales', 'q4_amax', 'q4_fmt')]
            if kept is not None and RESIDENT.search(f'{prefix}.weight'):
                kept[f'{prefix}.weight'] = dict(q4=tensor, q4_scales=parts[0], q4_amax=parts[1], q4_fmt=parts[2])
                continue
            state[f'{prefix}.weight'] = torch.from_numpy(dequantize_nvfp4(tensor.numpy(), parts[0].numpy(), parts[1].numpy(), parts[2].tolist(), tensor.shape[1] * 2))
        elif leaf == 'bits':
            if kept is not None and re.search(r'\.(experts\.\d+|shared)$', prefix):          # the masks of a resident expert stay one bit per weight (4 bits with the 4 masks)
                kept[f'{prefix}.mask_logits'] = tensor
                continue
            masks = np.unpackbits(tensor.numpy(), axis=-1, bitorder='little')
            state[f'{prefix}.mask_logits'] = torch.from_numpy(np.where(masks > 0, 1.0, -1.0).astype(np.float32))
        else:
            state[name] = tensor.float() if tensor.is_floating_point() else tensor
    return state


def write(checkpoint, path, dtype='auto', tokenizer_json=None):
    """checkpoint: a loaded v0id-img checkpoint (training/imgrun.py). -> the path written. dtype auto: NVFP4 for a QAT checkpoint, fp32 otherwise."""
    if checkpoint.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f"not a v0id-img checkpoint (format {checkpoint.get('format')!r})")
    cfg = config_from_dict(checkpoint['config'])
    state = checkpoint['state']
    qat = any(key.endswith('nvfp4_data') for key in state)
    dtype = ('nvfp4' if qat else 'fp32') if dtype == 'auto' else dtype
    tokenizer_json = tokenizer_json or checkpoint['tokenizer_json']
    if Tokenizer.from_str(tokenizer_json).get_vocab_size() != cfg.vocab_size:
        raise ValueError('the tokenizer does not match the vocabulary of the model')
    if not qat:
        build_model(cfg, radio_dim=checkpoint.get('radio_dim')).load_state_dict(state, strict=True)        # the weights fit the declared config
    meta = {'format': FORMAT, 'name': cfg.name, 'source_format': checkpoint['format'], 'stage': checkpoint.get('stage'), 'step': checkpoint.get('step'),
            'best_loss': checkpoint.get('best_loss'), 'dtype': dtype, 'radio_dim': checkpoint.get('radio_dim'), 'qat': qat,
            'crop': (checkpoint.get('train') or {}).get('crop')}
    weights = io.BytesIO()
    torch.save({'format': FORMAT, 'state': pack_state(state, dtype)}, weights)
    path = Path(path)
    temporary = path.with_suffix('.srs.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_STORED) as bundle:
        bundle.writestr('meta.json', json.dumps(meta, indent=1))
        bundle.writestr('config.json', json.dumps(config_to_dict(cfg), indent=1))
        bundle.writestr('model.pt', weights.getvalue())
        bundle.writestr('tokenizer.json', tokenizer_json)
    temporary.replace(path)
    return path


def read(path):
    """-> meta, config dict, the tensors of the bundle, the tokenizer json."""
    with zipfile.ZipFile(path) as bundle:
        meta = json.loads(bundle.read('meta.json'))
        if meta.get('format') != FORMAT:
            raise ValueError(f"{path}: not a v0id-img bundle (format {meta.get('format')!r}); pack a checkpoint with pack.py")
        config = json.loads(bundle.read('config.json'))
        packed = torch.load(io.BytesIO(bundle.read('model.pt')), map_location='cpu', weights_only=True)['state']
        tokenizer_json = bundle.read('tokenizer.json').decode('utf-8')
    return meta, config, packed, tokenizer_json


def load(path, resident=False):
    """-> model (eval, dense float32, on the CPU), cfg, tokenizer, meta. ``resident``: the NVFP4 weights of the experts and of the shared experts are not decoded: the layer
    keeps their parts (``fp4_parts``, read by model/fp4.py) and has no dense weight (an empty one), so the model runs only on the kernels of inference (model/fast.py,
    the NVFP4 GEMMs of NVFP4EffMA) and needs 4 bits per weight of them, not 32."""
    meta, config, packed, tokenizer_json = read(path)
    cfg = config_from_dict(config)
    kept = {} if resident else None
    with (without_weights() if resident else contextlib.nullcontext()):               # a resident model never needs the dense weights of its experts: not even made
        model = build_model(cfg, radio_dim=meta.get('radio_dim'))
    missing, unexpected = model.load_state_dict(dense_state(packed, kept), strict=False, assign=resident)
    stray = [k for k in missing if k.rpartition('.')[2] not in DROPPED and k not in (kept or {})]
    if unexpected or stray:
        raise ValueError(f'{path}: the weights do not fit the config (missing {stray[:3]}, unexpected {list(unexpected)[:3]})')
    keep_resident(model, kept or {})
    return model.eval(), cfg, Tokenizer.from_str(tokenizer_json), meta


def keep_resident(model, kept):
    """Give the layers named in ``kept`` (``dense_state``) their NVFP4 parts, or the bits of their masks, and free their dense weight (the logits of the masks)."""
    for name, parts in kept.items():
        layer = model.get_submodule(name.rpartition('.')[0])
        if name.endswith('mask_logits'):
            layer.mask_bits = parts
            layer.mask_logits = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        else:
            layer.fp4_parts = parts
            layer.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)        # the random start of the layer is freed
