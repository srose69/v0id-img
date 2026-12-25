"""NVFP4 quantization-aware training with mlops.optim (QATLinear + AdamWQAT).

Eligible layers are bias-free ``nn.Linear`` with ``in_features % 64 == 0`` and the SwiMGLU
shared weight (whose masks are applied to its dequantized values). Router, embeddings,
tied head, norms, mHC parameters and mask logits stay dense.
"""
from torch import nn

DEFAULT_EXCLUDE = ('router', 'head', 'embedding.')


def convert_to_qat(model, device, scale_dtype=None, act='exact', exclude=DEFAULT_EXCLUDE, include=None, grad_dtype=None, backward_chunk_rows=None):
    """include: an optional predicate on the full name of a module; only the layers it accepts are converted (v0id-img converts the experts,
    the shared experts and the attention only). grad_dtype: None (the gradient of a NVFP4 weight is float32 until the step) or torch.float8_e5m2 /
    torch.float8_e4m3fn (a byte per value and a scale, a quarter of the memory). backward_chunk_rows: None (the backward makes the whole float32 weight and the whole float32
    gradient of a layer), an int or 'auto' (mlops-optimizers 0.4: at most that many rows of them at a time, the scratch of the backward is rows x in_features)."""
    from mlops.optim import QATLinear
    from model.layers import SwiMGLU
    chunk = {} if backward_chunk_rows is None else {'backward_chunk_rows': backward_chunk_rows}          # an older mlops-optimizers does not have the keyword
    converted = []
    for name, module in list(model.named_modules()):
        if isinstance(module, SwiMGLU) and (include is None or include(name)):
            module.qat_weight = QATLinear(module.weight.shape[1], module.weight.shape[0],
                                          weight=module.weight.data, scale_dtype=scale_dtype,
                                          grad_dtype=grad_dtype, act=act, device=device, **chunk)
            del module.weight
            converted.append(f'{name}.weight')
        for child_name, child in list(module.named_children()):
            full = f'{name}.{child_name}' if name else child_name
            if (type(child) is nn.Linear and child.bias is None and child.in_features % 64 == 0
                    and not any(part in full for part in exclude) and (include is None or include(full))):
                setattr(module, child_name, QATLinear(child.in_features, child.out_features,
                                                      weight=child.weight.data, scale_dtype=scale_dtype,
                                                      grad_dtype=grad_dtype, act=act, device=device, **chunk))
                converted.append(full)
    return converted
