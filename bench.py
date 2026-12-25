"""Time the trunk of a model: one pass of inference in each mode the weights allow, or a step of training (forward and backward), on the current CUDA device.

    python bench.py configs/v0id-img-ref.yaml --tokens 576 3600                 random weights: PyTorch, the kernels with cuBLAS, the kernels (auto)
    python bench.py configs/v0id-img-2b7-a250m.yaml --weights nvfp4 --tokens 9216       the experts as random NVFP4 on the card: W4A16 and W4A8 (nvfp4effma)
    python bench.py runs/img/best.srs --tokens 576                              a trained model; its modes follow from how its weights are kept
    python bench.py configs/v0id-img-ref.yaml --train --tokens 576              a step of training: the kernels of primitives/cuda/train against PyTorch

The modes alternate in one process (the order reverses every round), so that the clocks and the temperature of the card do not decide between them, and the table gives the
minimum and the median over the rounds with the peak memory of PyTorch. The pass is one evaluation of the trunk (the outer loops and the heads included), that is one step of the
sampler; the input is random with the shapes of a picture of the given number of tokens (one token is 16 x 16 pixels). The numbers say how fast a build is, not whether a model is good:
weights random, a trained one differs only in the routing, which changes how many rows an expert gets.
"""
import argparse
import json
import math
import os
import time
from contextlib import contextmanager

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')       # as the editing session does (training/imgsession.py)
import torch

from model import build_model, fast, fp4, load_config
from model.config import head_sizes
from model.experts import without_weights
from model.layers import SwiMGLU
from training import imgbundle, imgprompt as P
from training.imgrun import load_checkpoint

RADIO_DIM = 1152            # C-RADIOv4-SO400M, what a config with `radio.dim: null` reads from the model


def grid_for(tokens):
    """(h, w) with h w = tokens and the sides as equal as the number allows."""
    h = max(d for d in range(1, int(math.isqrt(tokens)) + 1) if tokens % d == 0)
    return (tokens // h, h) if tokens // h >= h else (h, tokens // h)


def random_nvfp4_experts(model, device):
    """The weights of the experts and of the shared experts of a model built without them (``without_weights``): random NVFP4 made on the card, kept as the parts of a bundle
    (``fp4_parts``), the masks of SwiMGLU as random bits. A layer whose input is not a multiple of 64 has no NVFP4 form: it gets a dense random weight."""
    import nvfp4effma

    def layer_weights(layer):
        out, inp = layer.weight.shape
        if inp % 64:
            layer.weight = torch.nn.Parameter(torch.randn(out, inp) / inp ** .5, requires_grad=False)
            return
        q = nvfp4effma.quantize(torch.randn(out, inp, device=device) / inp ** .5)
        ue5m3 = int(q.ue5m3)
        layer.fp4_parts = imgbundle.quantized_parts(q.data.cpu(), q.scales.view(torch.uint8).cpu(), q.global_scale.cpu(), ue5m3,
                                                    q.scale_max or (114688 if ue5m3 else 448), q.cols)
        layer.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    for block in model.blocks:
        for expert in list(block.moe.experts) + ([block.shared] if block.shared is not None else []):
            if isinstance(expert, SwiMGLU):
                masks, hidden, inp = expert.mask_logits.shape
                expert.mask_bits = torch.randint(0, 256, (masks, hidden, inp // 8), dtype=torch.uint8)
                expert.mask_logits = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                layer_weights(expert)
            else:
                layer_weights(expert.gate_proj)
                layer_weights(expert.up_proj)
            layer_weights(expert.down_proj)
            if getattr(expert, 'mem_proj', None) is not None:
                layer_weights(expert.mem_proj)


def build(source, weights, half, device):
    """-> model on ``device`` with the kernels enabled, cfg."""
    if source.endswith(('.yaml', '.yml')):
        cfg = load_config(source, vocab_size=16384)
        torch.manual_seed(0)
        if weights == 'nvfp4':
            if not fp4.available():
                raise SystemExit('--weights nvfp4 needs nvfp4effma')
            with without_weights():
                model = build_model(cfg, radio_dim=RADIO_DIM)
            random_nvfp4_experts(model, device)
        else:
            model = build_model(cfg, radio_dim=RADIO_DIM)
        model = model.to(device).eval()
        if half:
            model.half()
        model.enable_kernels()
        return model, cfg
    model, cfg, *_ = load_checkpoint(source, device, kernels=True)
    if half:
        model.half().enable_kernels()
    return model, cfg


def make_inputs(model, cfg, tokens, device, dtype, batch=1):
    h, w = grid_for(tokens)
    g = torch.Generator(device='cpu').manual_seed(1)
    rand = lambda *shape: torch.randn(*shape, generator=g).to(device)
    ids = torch.randint(100, cfg.vocab_size, (batch, cfg.prompt.length), generator=g).to(device)
    stat = rand(batch, P.VECTOR_DIM)
    inputs = dict(noisy=rand(batch, tokens, cfg.vae.token_channels).to(dtype), source=rand(batch, tokens, cfg.vae.token_channels).to(dtype),
                  radio=rand(batch, tokens, model.radio_in.in_features).to(dtype) if model.radio_in is not None else None,
                  sigma=torch.rand(batch, generator=g).to(device), grid=(h, w))
    if cfg.bank is not None:
        inputs['slots'] = torch.randint(0, sum(head_sizes(cfg.bank)), (batch, 200), generator=g).to(device)
    if cfg.vbank is not None:
        inputs['vgrams'] = torch.randint(1, 1 << 60, (batch, cfg.vbank.grams), generator=g).to(device)
    return ids, stat, inputs


@contextmanager
def mode(model, name):
    """Switch the model to a mode of the table for the length of a ``with``."""
    saved = model._fast, model._kernels, fast.GROUPED_BELOW, fast.FP4_ACT
    try:
        if name == 'pytorch':
            model._fast = model._kernels = None
        elif name == 'kernels, cuBLAS':
            fast.GROUPED_BELOW = 0
        elif name == 'kernels':
            fast.GROUPED_BELOW = None
        elif name == 'NVFP4 W4A16':
            fast.FP4_ACT = 'exact'
        elif name == 'NVFP4 W4A8':
            fast.FP4_ACT = 'int8'
        else:
            raise ValueError(name)
        yield
    finally:
        model._fast, model._kernels, fast.GROUPED_BELOW, fast.FP4_ACT = saved


def timed(fn):
    torch.cuda.synchronize()
    start = time.time()
    fn()
    torch.cuda.synchronize()
    return (time.time() - start) * 1000


def alternate(modes, run, rounds, warmup=2):
    """modes: [(name, a function that makes the context of the mode)]. -> {mode: [ms per round]} (the modes in turn, the order reversed every other round) and
    {mode: peak GiB of one pass}."""
    times, peaks = {name: [] for name, _ in modes}, {}
    for name, context in modes:
        with context():
            for _ in range(warmup):
                run()
            torch.cuda.reset_peak_memory_stats()
            run()
            peaks[name] = torch.cuda.max_memory_allocated() / 2 ** 30
    for r in range(rounds):
        for name, context in (modes if r % 2 == 0 else modes[::-1]):
            with context():
                times[name].append(timed(run))
    return times, peaks


def report(title, times, peaks):
    print(title)
    print(f'  {"mode":22s} {"min ms":>10s} {"median ms":>10s} {"peak GiB":>9s}')
    rows = {}
    for name, values in times.items():
        values = sorted(values)
        rows[name] = dict(min=values[0], median=values[len(values) // 2], peak_gib=peaks[name])
        print(f'  {name:22s} {values[0]:10.1f} {values[len(values) // 2]:10.1f} {peaks[name]:9.2f}')
    return rows


def not_nvfp4(cfg):
    """The sizes of a config that keep a block off the NVFP4 GEMMs (the input of a GEMM is a multiple of 64): [(key, size)]."""
    sizes = [('dim', cfg.dim)] + [('ffn.hidden', b.ffn.hidden) for b in cfg.blocks] + [('shared.hidden', b.shared.hidden) for b in cfg.blocks if b.shared is not None]
    sizes += [('bank.read_dim', cfg.bank.read_dim)] if cfg.bank is not None and any(b.memory for b in cfg.blocks) else []
    sizes += [('vbank.read_dim', cfg.vbank.read_dim)] if cfg.vbank is not None and any(b.vmemory for b in cfg.blocks) else []
    return sorted({(key, size) for key, size in sizes if size % 64})


def bench_inference(model, cfg, tokens, args, device, dtype):
    ids, stat, inputs = make_inputs(model, cfg, tokens, device, dtype)
    blocks = list(model._fast.blocks.values())
    resident = sum(fb.fp4 is not None for fb in blocks)
    if resident:
        names = ['NVFP4 W4A16', 'NVFP4 W4A8']
        if resident < len(blocks):
            print(f'  {resident} of {len(blocks)} blocks keep their experts as NVFP4; the others are decoded to dense weights (sizes {not_nvfp4(cfg)} are not multiples of 64)')
    elif args.weights == 'nvfp4':                                                  # the experts have no dense form here: only the kernels on the decoded weights can run
        names = ['kernels']
        print(f'  no block of this config runs on the NVFP4 GEMMs (sizes {not_nvfp4(cfg)} are not multiples of 64): the experts are decoded to dense weights, one mode')
    else:
        names = ['pytorch', 'kernels, cuBLAS', 'kernels']
        if args.no_pytorch:
            names.remove('pytorch')
    with torch.no_grad():
        prefix = model.encode_prompt(ids, stat, cache_kv=True)
        vprep = model.visual_prep(inputs['source'], inputs['grid'], inputs['vgrams']) if cfg.vbank is not None else None
        run = lambda: model(inputs['noisy'], inputs['source'], inputs['radio'], inputs['sigma'], prefix, inputs['grid'], slots=inputs.get('slots'),
                            outer=args.outer, inner=args.inner, vprep=vprep)
        times, peaks = alternate([(n, lambda n=n: mode(model, n)) for n in names], run, args.rounds)
    return report(f'inference, {tokens} tokens ({inputs["grid"][0]} x {inputs["grid"][1]})', times, peaks)


def bench_training(model, cfg, tokens, args, device):
    model.disable_kernels()
    model.train().set_checkpointing(True)
    ids, stat, inputs = make_inputs(model, cfg, tokens, device, torch.float32)

    def step():
        model.zero_grad(set_to_none=True)
        prefix = model.encode_prompt(ids, stat)
        out = model(inputs['noisy'], inputs['source'], inputs['radio'], inputs['sigma'], prefix, inputs['grid'], slots=inputs.get('slots'), vgrams=inputs.get('vgrams'))
        sum(v.float().square().mean() for _, v in out.velocities).backward()

    class Switch:                                                           # the training kernels on or off for a ``with``
        def __init__(self, on):
            self.on = on

        def __enter__(self):
            model.enable_kernels(inference=False) if self.on else model.disable_kernels()

        def __exit__(self, *exc):
            model.disable_kernels()
    times, peaks = alternate([('pytorch', lambda: Switch(False)), ('kernels', lambda: Switch(True))], step, args.rounds, warmup=1)
    return report(f'training step (forward and backward, checkpointing by blocks), {tokens} tokens ({inputs["grid"][0]} x {inputs["grid"][1]})', times, peaks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='a config (YAML, random weights), a checkpoint or an .srs')
    parser.add_argument('--tokens', type=int, nargs='+', default=[576], help='sizes of the picture in tokens (576 is 512 x 288 px, 3600 is 1280 x 720, 9216 is 2K)')
    parser.add_argument('--weights', choices=['dense', 'nvfp4'], default='dense', help='for a config: the experts as dense float32 or as random NVFP4 on the card')
    parser.add_argument('--half', action='store_true', help='half-precision activations and dense weights')
    parser.add_argument('--train', action='store_true', help='time a step of training instead of a pass of inference')
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--outer', type=int, help='iterations of the outer loop (default: the configured inference number)')
    parser.add_argument('--inner', type=int, help='iterations of the inner loop of every block')
    parser.add_argument('--no-pytorch', action='store_true', help='skip the PyTorch mode of inference (slow for big pictures)')
    parser.add_argument('--json', help='also write the table to this file')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit('bench.py needs a CUDA device')
    device = torch.device('cuda')
    model, cfg = build(args.model, args.weights, args.half, device)
    dtype = torch.float16 if args.half else torch.float32
    name = torch.cuda.get_device_name(device)
    print(f'{cfg.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters on the card, {"half" if args.half else "float32"}, {name}')
    if args.train and args.weights == 'nvfp4':
        raise SystemExit('a step of training needs dense weights')
    results = {}
    for tokens in args.tokens:
        results[tokens] = bench_training(model, cfg, tokens, args, device) if args.train else bench_inference(model, cfg, tokens, args, device, dtype)
    if args.json:
        with open(args.json, 'w') as stream:
            json.dump({'model': cfg.name, 'device': name, 'half': args.half, 'train': args.train, 'results': results}, stream, indent=1)
    return results


if __name__ == '__main__':
    main()
