"""The CUDA kernels of v0id-img (primitives/cuda/img/ for inference, primitives/cuda/train/ for training): the source is generated, compiled by nvcc for the
architecture of the device, cached by a hash of the source, the primitives and the flags, and loaded with ctypes. The functions take device pointers and sizes and
launch on a CUDA stream; ``model/kernels.py`` calls them with the memory of torch tensors.

Two kinds of source are generated from the same tables:

* **For a model** (``plan``, ``generate_model``): a pair of files in ``kernels/<name>/``, ``infer_<hash>.cu`` and ``train_<hash>.cu``, that hold every kernel the model
  calls with its sizes as template constants (the width, the hidden size of an expert, the number of experts and of the chosen ones, the rank and the state of the SSM,
  the dilation of a block, the width of its memory): ``modulate_f32__D2048``. A call finds its instance by the sizes of its arguments (``ImgKernels.call``).
* **Generic** (``generate``): the same entry points over runtime sizes, for the tests and for a call whose sizes the model did not bake; it is built on first use.

Typed kernels exist for float (``f32``) and half (``f16``) activations, ``route`` and ``bucket`` work on float logits and int32 indices. The kernels of training
(names ``tr_*``) are float32 and come with their gradients.
"""
import ctypes
import operator
import os
import threading

from . import ROOT
from .build import compile_cached, device_arch, digest, kernel_dir, nvcc, nvcc_flags, read_tree

PRIMITIVES = os.path.join(ROOT, 'primitives', 'cuda')

TYPES = (('f32', 'float'), ('f16', '__half'))

# Inference: name -> (the parameters after the stream, the call, the sizes a model bakes in (names of parameters, in the order of the template arguments), typed).
# ``{T}`` is the type of the activations, ``{TPL}`` the template arguments: <T, sizes...> for a typed kernel, <sizes...> for the others, nothing for the generic ones.
INFER = {
    'modulate': ('const void* x, const void* m, const void* delta, void* out, int rows, int D, int rpi, float eps',
                 'modulate{TPL}((cudaStream_t)s, (const {T}*)x, (const {T}*)m, (const {T}*)delta, ({T}*)out, rows, D, rpi, eps)', ('D',), True),
    'dw_gate': ('void* y, const void* u, const void* w, const void* m, const void* delta, int B, int H, int W, int D, int dil',
                'dw_gate{TPL}((cudaStream_t)s, ({T}*)y, (const {T}*)u, (const {T}*)w, (const {T}*)m, (const {T}*)delta, B, H, W, D, dil)', ('D', 'dil'), True),
    'gather': ('const void* u, const void* mem, const void* a, const void* c, const void* order, const void* expert_of, const void* offsets, int cap, void* X, int n, int D, '
               'int Dr, int K',
               'gather{TPL}((cudaStream_t)s, (const {T}*)u, (const {T}*)mem, (const {T}*)a, (const {T}*)c, (const int*)order, (const int*)expert_of, (const int*)offsets, cap, '
               '({T}*)X, n, D, Dr, K)', ('D', 'Dr', 'K'), True),
    'combine': ('const void* Y, const void* pos_of, const void* expert_of, const void* offsets, int cap, const void* wgt, void* y, void* z_out, const void* m, '
                'const void* delta, int rows, int D, int K, int rpi',
                'combine{TPL}((cudaStream_t)s, (const {T}*)Y, (const int*)pos_of, (const int*)expert_of, (const int*)offsets, cap, (const float*)wgt, ({T}*)y, ({T}*)z_out, '
                '(const {T}*)m, (const {T}*)delta, rows, D, K, rpi)', ('D', 'K'), True),
    'swiglu_act': ('const void* Z, int ldz, int h, int n, void* out',
                   'swiglu_act{TPL}((cudaStream_t)s, (const {T}*)Z, ldz, h, n, ({T}*)out)', ('h',), True),
    'swimglu_act': ('const void* Z, int ldz, int h, int n, void* out, int with_mem',
                    'swimglu_act{TPL}((cudaStream_t)s, (const {T}*)Z, ldz, h, n, ({T}*)out, with_mem)', ('h',), True),
    'ssm_step': ('void* state, const void* pre, const void* p, const void* Bv, const void* Cv, const void* A, void* out, int rho, int n, int rows, int first',
                 'ssm_step{TPL}((cudaStream_t)s, (float*)state, (const {T}*)pre, (const {T}*)p, (const float*)Bv, (const float*)Cv, (const float*)A, ({T}*)out, rho, n, rows, '
                 'first)', ('rho', 'n'), True),
    'memory_read': ('const void* a, const void* bias, const void* valid, const void* V, void* out, int rows, int C, int Dr, int topk, int rpi, void* chosen',
                    'memory_read{TPL}((cudaStream_t)s, (const float*)a, (const float*)bias, (const uint8_t*)valid, (const {T}*)V, ({T}*)out, rows, C, Dr, topk, rpi, '
                    '(int*)chosen)', ('Dr', 'topk'), True),
    # the experts of a block from the choice of the router to the gated residual (img/routed.cuh): kind 1 SwiGLU, 2 SwiMGLU
    'routed': ('const void* u, const void* mem, const void* idx, const void* wgt, void* y, void* z_out, const void* lm, const void* delta_r, const void* up, const void* down, '
               'const void* a, const void* c, int rows, int rpi, float padded_below, float grouped_below, int kind, int D, int H, int E, int K, int Dr, const void* fp4, float chunk_mb',
               'routed{TPL}((cudaStream_t)s, (const {T}*)u, (const {T}*)mem, (const int*)idx, (const float*)wgt, ({T}*)y, ({T}*)z_out, (const {T}*)lm, (const {T}*)delta_r, '
               '(const {T}*)up, (const {T}*)down, (const {T}*)a, (const {T}*)c, rows, rpi, padded_below, grouped_below, kind, D, H, E, K, Dr, (const Fp4Experts*)fp4, chunk_mb)',
               ('kind', 'D', 'H', 'E', 'K', 'Dr'), True),
    # a block from its first depthwise convolution to its last, in one call (img/block.cuh): args is a BlockArgs (model/kernels.py)
    'body': ('const void* args, int kind, int D, int H, int Hs, int E, int K, int min_new, int mem, int mt, int dv, int mv, int rho, int n, int dil, int streams, int mhc',
             'body{TPL}((cudaStream_t)s, (const BlockArgs*)args, kind, D, H, Hs, E, K, min_new, mem, mt, dv, mv, rho, n, dil, streams, mhc)',
             ('kind', 'D', 'H', 'Hs', 'E', 'K', 'min_new', 'mem', 'mt', 'dv', 'mv', 'rho', 'n', 'dil', 'streams', 'mhc'), True),
    'route': ('const void* logits, int ld, const void* bias, const void* prev, void* idx, void* wgt, int rows, int E, int K, int min_new',
              'route{TPL}((cudaStream_t)s, (const float*)logits, ld, (const float*)bias, (const int*)prev, (int*)idx, (float*)wgt, rows, E, K, min_new)',
              ('E', 'K', 'min_new'), False),
    'bucket': ('const void* idx, int n, int E, void* counts, void* offsets, void* scratch, void* order, void* pos_of, void* expert_of',
               'bucket{TPL}((cudaStream_t)s, (const int*)idx, n, E, (int*)counts, (int*)offsets, (int*)scratch, (int*)order, (int*)pos_of, (int*)expert_of)', ('E',), False),
}

# Training: name -> argument letters after the stream: f float pointer, n int pointer, u byte pointer, i int, e float. The wrappers are generated; the callee is
# tr::name unless the table says otherwise.
TRAIN = {
    'modulate_forward': 'fffff' + 'iii' + 'e',          # x, m, delta, out, inv, rows, D, rpi, eps
    'modulate_backward': 'f' * 8 + 'iii',               # dout, x, inv, m, delta, dx, dm, partial, rows, D, rpi
    'dw_forward': 'f' * 6 + 'i' * 5,                    # y, u, w, m, delta, out, B, H, W, D, dil
    'dw_backward': 'f' * 9 + 'i' * 5,                   # dout, u, w, m, delta, du, dwt, dm, partial, B, H, W, D, dil
    'swiglu_forward': 'ffff' + 'i',                     # g, v, e, out, n
    'swiglu_backward': 'f' * 6 + 'i',                   # dout, g, v, e, dg, dv, n
    'swimglu_forward': 'fff' + 'ii',                    # Z, E, out, h, rows
    'swimglu_backward': 'f' * 5 + 'ii',                 # dout, Z, E, dZ, dE, h, rows
    'gather_forward': 'ffff' + 'nn' + 'ff' + 'iiii',    # u, mem, a, c, order, expert_of, Xu, Xm, n, D, Dr, K
    'gather_backward': 'ffff' + 'nnnn' + 'ffff' + 'i' * 5,   # dXu, dXm, u, a, order, pos_of, expert_of, offsets, du, dmem, da, dc, rows, E, D, Dr, K
    'combine_forward': 'f' + 'n' + 'f' * 6 + 'iiii',   # Y, pos_of, wgt, y, y_out, z_out, m, delta, rows, D, K, rpi
    'combine_backward': 'ffff' + 'n' + 'fff' + 'ffff' + 'iiii',   # dy_out, dz_extra, Y, z, pos_of, wgt, m, delta, dY, dwgt, dm, partial, rows, D, K, rpi
    'route_backward': 'f' + 'i' + 'n' + 'ff' + 'iii',   # logits, ld, idx, dwgt, dlogits, rows, K, E
    'ssm_forward': 'f' * 8 + 'iii',                     # sp, pre, p, Bv, Cv, A, s_out, out, rho, n, rows
    'ssm_backward': 'f' * 16 + 'iii',                   # sp, s_new, pre, p, Bv, Cv, A, dout, dsn, dpre, dp, dB, dC, dA, dsp, partial, rho, n, rows
    'memory_forward': 'ff' + 'u' + 'ff' + 'iiiii' + 'n',     # a, bias, valid, V, out, rows, C, Dr, topk, rpi, chosen   (memory_read<float> of img/memory.cuh)
    'memory_backward': 'ff' + 'n' + 'fff' + 'iiiii',    # dout, a, chosen, V, wd, da, rows, C, Dr, topk, rpi
}
# The sizes a model bakes into a training kernel: (name, the index of the argument), in the order of the template arguments of the kernel.
TRAIN_BAKE = {
    'modulate_forward': (('D', 6),), 'modulate_backward': (('D', 9),),
    'dw_forward': (('D', 9), ('dil', 10)), 'dw_backward': (('D', 12), ('dil', 13)),
    'swimglu_forward': (('h', 3),), 'swimglu_backward': (('h', 5),),
    'gather_forward': (('D', 9), ('Dr', 10), ('K', 11)), 'gather_backward': (('D', 14), ('Dr', 15), ('K', 16)),
    'combine_forward': (('D', 9), ('K', 10)), 'combine_backward': (('D', 13), ('K', 14)),
    'route_backward': (('K', 6),),
    'ssm_forward': (('rho', 8), ('n', 9)), 'ssm_backward': (('rho', 16), ('n', 17)),
    'memory_forward': (('Dr', 7), ('topk', 8)), 'memory_backward': (('Dr', 8), ('topk', 9)),
}
_CALLEE = {'memory_forward': 'memory_read<float{C}>'}
_STATUS = ('routed', 'body')       # the entries whose function returns a status (the failure of an NVFP4 GEMM, 2000 + its code), which the call returns before the last CUDA error
_PARAM = {'f': 'void*', 'n': 'void*', 'u': 'void*', 'i': 'int', 'e': 'float'}
_CAST = {'f': '(float*)', 'n': '(int*)', 'u': '(uint8_t*)', 'i': '', 'e': ''}


# ---------------------------------------------------------------------------------------------------------------------------------- the entry points
def _letters(params):
    """The argument letters of a parameter list of INFER: p pointer, i int, e float."""
    return ''.join('p' if '*' in p else 'i' if p.split()[0] == 'int' else 'e' for p in params.split(','))


def _names(params):
    return [p.split()[-1].lstrip('*') for p in params.split(',')]


def _suffix(names, values):
    return '__' + '_'.join(f'{n}{v}' for n, v in zip(names, values))


def _infer_wrapper(name, tag, ctype, values=None):
    params, call, sizes, typed = INFER[name]
    symbol = f'v0img_{name}_{tag}' if typed else f'v0img_{name}'
    checks = ''
    if values is not None:
        symbol += _suffix(sizes, values)
        checks = ''.join(f'if ({n} != {v}) return 1000;\n  ' for n, v in zip(sizes, values))      # a call with other sizes than the instance has is refused, not run
    template = ', '.join(([ctype] if typed else []) + [str(v) for v in values or ()])
    body = call.replace('{TPL}', f'<{template}>' if template else '').replace('{T}', ctype)
    run = f'const int status = (int)({body});\n    if (status) return status;' if name in _STATUS else f'{body};'
    return f'int {symbol}(void* s, {params}) {{\n  {checks}try {{\n    {run}\n  }} catch (const WorkspaceError&) {{\n    return 2;\n  }}\n  return (int)cudaGetLastError();\n}}\n'


def _train_wrapper(name, values=None):
    letters = TRAIN[name]
    params = ', '.join(f'{_PARAM[c]} a{i}' for i, c in enumerate(letters))
    args = ', '.join(f'{_CAST[c]}a{i}' for i, c in enumerate(letters))
    symbol, checks, consts = f'v0tr_{name}', '', ''
    if values is not None:
        bake = TRAIN_BAKE[name]
        symbol += _suffix([n for n, _ in bake], values)
        checks = ''.join(f'if (a{i} != {v}) return 1000;\n  ' for (_, i), v in zip(bake, values))
        consts = ', '.join(str(v) for v in values)
    callee = _CALLEE.get(name, f'tr::{name}' + ('<{C}>' if consts else '')).replace('{C}', (', ' + consts) if name in _CALLEE and consts else consts)
    return f'int {symbol}(void* s, {params}) {{\n  {checks}{callee}((cudaStream_t)s, {args});\n  return (int)cudaGetLastError();\n}}\n'


_HEAD = ('// generated by dynamik/cuda_img.py{what}\n#include "img/kernels.cuh"\n#include "train/kernels.cuh"\nusing namespace v0;\nextern "C" {\n'
         'int v0img_block_args_size() { return (int)sizeof(BlockArgs); }\n'
         'void v0img_set_oom_hook(void (*hook)()) { oom_hook() = hook; }\n')


def generate():
    """The generic library: every entry point over runtime sizes."""
    parts = [_HEAD.replace('{what}', '')]
    for tag, ctype in TYPES:
        parts.extend(_infer_wrapper(name, tag, ctype) for name, spec in INFER.items() if spec[3])
    parts.extend(_infer_wrapper(name, None, 'float') for name, spec in INFER.items() if not spec[3])
    parts.extend(_train_wrapper(name) for name in TRAIN)
    parts.append('}\n')
    return ''.join(parts)


def body_sizes(cfg, block):
    """The sizes of the call ``body`` of a block (the order of INFER['body']), or None when the block is not run by it: it needs a plain, static or mhc residual, at most
    16 iterations of the loop and 16 streams, and, if it reads the visual bank, a row of 8, 16, 32, 64 or 128 and at most 16 chosen rows (img/block.cuh, img/vmemory.cuh)."""
    residual = block.residual or cfg.residual.type
    if residual not in ('plain', 'static', 'mhc') or block.loops.most > 16 or (residual != 'plain' and cfg.residual.streams > 16):
        return None
    if block.vmemory and not (vmemory_width_ok(cfg.vbank.row_dim) and cfg.vbank.top_k <= 16):
        return None
    f = block.ffn
    text, vis = (cfg.bank.read_dim if block.memory else 0), (cfg.vbank.read_dim if block.vmemory else 0)
    return (1 if f.kind == 'swiglu' else 2, cfg.dim, f.hidden, block.shared.hidden if block.shared else 0, f.experts, f.top_k, f.min_new, text + vis, text,
            cfg.vbank.row_dim if block.vmemory else 0, vis, block.ssm.rank if block.ssm else 0, block.ssm.state if block.ssm else 0, block.dw.dilation,
            cfg.residual.streams if residual != 'plain' else 0, int(residual == 'mhc'))


def vmemory_width_ok(row_dim):
    """The width of a row of the visual bank that img/vmemory.cuh reads (a power of two of 16-byte groups for float and for half)."""
    return row_dim in (8, 16, 32, 64, 128)


def plan(cfg):
    """The sizes of a model: ({inference kernel: {sizes}}, {training kernel: {sizes}}), the sizes in the order of the entries of INFER and TRAIN_BAKE. A block with no
    memory reads no bank (the width of the memory is 0, the kernels of the memory are not needed)."""
    infer, train = {}, {}

    def add(table, name, *sizes):
        table.setdefault(name, set()).add(tuple(sizes))

    d = cfg.dim
    for block in cfg.blocks:
        f, bank, vbank = block.ffn, cfg.bank, cfg.vbank
        mem = (bank.read_dim if block.memory else 0) + (vbank.read_dim if block.vmemory else 0)
        act = 'swiglu_act' if f.kind == 'swiglu' else 'swimglu_act'
        add(infer, 'modulate', d)
        add(infer, 'dw_gate', d, block.dw.dilation)
        add(infer, 'gather', d, mem, f.top_k)
        add(infer, 'combine', d, f.top_k)
        add(infer, act, f.hidden)
        add(infer, 'routed', 1 if f.kind == 'swiglu' else 2, d, f.hidden, f.experts, f.top_k, mem)
        if body_sizes(cfg, block):
            add(infer, 'body', *body_sizes(cfg, block))
        add(infer, 'route', f.experts, f.top_k, f.min_new)
        add(infer, 'bucket', f.experts)
        add(train, 'modulate_forward', d)
        add(train, 'modulate_backward', d)
        add(train, 'dw_forward', d, block.dw.dilation)
        add(train, 'dw_backward', d, block.dw.dilation)
        add(train, 'gather_forward', d, mem, f.top_k)
        add(train, 'gather_backward', d, mem, f.top_k)
        add(train, 'combine_forward', d, f.top_k)
        add(train, 'combine_backward', d, f.top_k)
        add(train, 'route_backward', f.top_k)
        for hidden in [f.hidden] + ([block.shared.hidden] if block.shared else []):
            if f.kind == 'swimglu':
                add(train, 'swimglu_forward', hidden)
                add(train, 'swimglu_backward', hidden)
        if block.shared:
            add(infer, act, block.shared.hidden)
        if block.ssm:
            add(infer, 'ssm_step', block.ssm.rank, block.ssm.state)
            add(train, 'ssm_forward', block.ssm.rank, block.ssm.state)
            add(train, 'ssm_backward', block.ssm.rank, block.ssm.state)
        if block.memory:
            add(infer, 'memory_read', bank.read_dim, bank.top_k)
            add(train, 'memory_forward', bank.read_dim, bank.top_k)
            add(train, 'memory_backward', bank.read_dim, bank.top_k)
    return infer, train


def generate_model(cfg):
    """-> (the source of inference, the source of training) of a model: the instances of its kernels with its sizes as constants."""
    infer, train = plan(cfg)
    a = [_HEAD.replace('{what}', f' for the model {cfg.name}: inference')]
    for name, spec in INFER.items():
        for sizes in sorted(infer.get(name, ())):
            for tag, ctype in (TYPES if spec[3] else ((None, 'float'),)):
                a.append(_infer_wrapper(name, tag, ctype, sizes))
    a.append('}\n')
    b = [_HEAD.replace('{what}', f' for the model {cfg.name}: training')]
    b.extend(_train_wrapper(name) for name in ('swiglu_forward', 'swiglu_backward'))              # these have no size to bake
    for name in TRAIN_BAKE:
        b.extend(_train_wrapper(name, sizes) for sizes in sorted(train.get(name, ())))
    b.append('}\n')
    return ''.join(a), ''.join(b)


# ---------------------------------------------------------------------------------------------------------------------------------- the library
_CTYPES = {'p': ctypes.c_void_p, 'f': ctypes.c_void_p, 'n': ctypes.c_void_p, 'u': ctypes.c_void_p, 'i': ctypes.c_int, 'e': ctypes.c_float}


def _release_cached_memory():
    """What the libraries call when the card has no room for a buffer of theirs: the memory that PyTorch caches and does not use is given back."""
    import torch
    torch.cuda.empty_cache()


class ImgKernels:
    """The loaded libraries. ``call(name, tag, stream, *args)``: pointers are ints (data_ptr) or None, sizes ints, eps float; the kernels of training are called as
    ``call('tr_name', None, stream, ...)``. The instance of a kernel for the sizes of its arguments is looked for in the libraries of the model; without one the generic
    library is built (once) and used, and ``misses`` counts the calls that took that way."""
    def __init__(self, paths, generic=None):
        self.libs = [ctypes.CDLL(p) for p in paths]
        self._generic, self._generic_lib = generic, None
        self._hook = ctypes.CFUNCTYPE(None)(_release_cached_memory)
        for lib in self.libs:
            lib.v0img_set_oom_hook(self._hook)
        self.entries = {}             # (name, tag) -> [the sizes of a call, {sizes: function}, symbol, argument letters, [size names], the key of the misses]
        for name, (params, _, sizes, typed) in INFER.items():
            names = _names(params)
            for tag, _ in (TYPES if typed else ((None, None),)):
                key = f'{name}_{tag}' if tag else name
                self.entries[(name, tag)] = self._entry(f'v0img_{key}', _letters(params), [(n, names.index(n)) for n in sizes], key)
        for name, letters in TRAIN.items():
            self.entries[(f'tr_{name}', None)] = self._entry(f'v0tr_{name}', letters, list(TRAIN_BAKE.get(name, ())), f'tr_{name}')
        self.misses = {}

    @staticmethod
    def _entry(symbol, letters, bake, key):
        indexes = [i for _, i in bake]
        pick = operator.itemgetter(*indexes) if indexes else (lambda args: ())        # the sizes of a call: one int, or a tuple of them
        return [pick, {}, symbol, letters, [n for n, _ in bake], key]

    def _resolve(self, entry, sizes):
        _, fns, symbol, letters, names, key = entry
        values = sizes if isinstance(sizes, tuple) else (sizes,)
        fn = self._find(symbol + (_suffix(names, values) if names else ''), letters)
        if fn is None:
            self.misses[key] = self.misses.get(key, 0) + 1
            fn = self._find(symbol, letters, generic=True)
        fns[sizes] = fn
        return fn

    def _find(self, name, letters, generic=False):
        libs = self.libs
        if generic:
            if self._generic_lib is None:
                self._generic_lib = ctypes.CDLL(self._generic())
                self._generic_lib.v0img_set_oom_hook(self._hook)
            libs = [self._generic_lib]
        for lib in libs:
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.restype = ctypes.c_int
                fn.argtypes = [ctypes.c_void_p] + [_CTYPES[c] for c in letters]
                return fn
        if generic:
            raise RuntimeError(f'no kernel {name} in the generic library')
        return None

    def call(self, name, tag, stream, *args):
        entry = self.entries[(name, tag)]
        sizes = entry[0](args)
        fn = entry[1].get(sizes) or self._resolve(entry, sizes)
        status = fn(stream, *args)
        if status == 2:
            raise RuntimeError(f'{entry[5]}: the card has no room for the workspace of the kernels (it grows with the picture: the tokens of the pass); free memory on the card or use a smaller picture')
        if status:
            raise RuntimeError(f'{entry[5]}: CUDA error {status}')


_loaded = {}
_lock = threading.Lock()


_fp4 = []


def nvfp4():
    """-> (the include directories, the path of the library) of NVFP4EffMA, or None when the package is not installed: the NVFP4 GEMMs of img/fp4.cuh are built only with
    it, and its library (the C API nvfp4a_*, which the libraries of a model call) is loaded with global symbols before they are, so that their calls resolve."""
    if not _fp4:
        try:
            import nvfp4effma
            library = os.path.join(os.path.dirname(nvfp4effma.__file__), next(n for n in os.listdir(os.path.dirname(nvfp4effma.__file__)) if n.startswith('_C.') and n.endswith('.so')))
            ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
            _fp4.append((nvfp4effma.get_include(), library))
        except (ImportError, StopIteration, OSError):
            _fp4.append(None)
    return _fp4[0]


def _compile(directory, stem, source, arch, rebuild):
    cc = nvcc()
    fp4 = nvfp4()
    flags = nvcc_flags(arch, PRIMITIVES, *(fp4[0] if fp4 else ())) + (['-DV0_NVFP4'] if fp4 else [])
    key = digest(source, read_tree(PRIMITIVES, ('.cuh',)), ' '.join(flags))
    return compile_cached(directory, f'{stem}_{key}', source, 'cu', lambda src, out: [cc, *flags, src, '-lcublas', '-o', out], rebuild)


def build(device=0, rebuild=False, directory=None, name='generic', cfg=None):
    """-> ImgKernels for the architecture of ``device``. With ``cfg``: the kernels of that model, in its folder ``kernels/<cfg.name>/`` (dynamik/build.py kernel_dir): the
    pair ``infer_<hash>.cu`` and ``train_<hash>.cu`` with the library of each next to it; the hash covers the source (so the sizes), the primitives and the flags, an
    unchanged model finds its libraries there and a changed primitive rebuilds. Without: the generic library, in the folder ``name``."""
    arch = device_arch(device)
    with _lock:
        def generic():                      # built on first use, in kernels/generic/
            return _compile(directory if cfg is None and directory else kernel_dir('generic'), 'cuda_img', generate(), arch, rebuild)
        if cfg is None:
            path = generic()
            if (arch, path) not in _loaded or rebuild:
                _loaded[(arch, path)] = ImgKernels([], generic=lambda: path)
            return _loaded[(arch, path)]
        directory = directory or kernel_dir(cfg.name)
        infer, train = generate_model(cfg)
        paths = (_compile(directory, 'infer', infer, arch, rebuild), _compile(directory, 'train', train, arch, rebuild))
        if (arch, paths) not in _loaded or rebuild:
            _loaded[(arch, paths)] = ImgKernels(list(paths), generic=generic)
        return _loaded[(arch, paths)]
