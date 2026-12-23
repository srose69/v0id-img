"""Shared build helpers: where generated sources and compiled kernels live, hashing, running a compiler."""
import contextlib
import fcntl
import hashlib
import itertools
import os
import shutil
import subprocess


def nvcc():
    for candidate in (os.environ.get('NVCC'), shutil.which('nvcc'), '/usr/local/cuda/bin/nvcc', '/usr/local/cuda-12.0/bin/nvcc'):
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError('nvcc not found (set NVCC or add CUDA to PATH)')


def host_compiler():
    """nvcc 12.0 accepts gcc <= 12: prefer an installed g++-12 / g++-11 / g++-10 over a newer default g++."""
    for name in (os.environ.get('NVCC_CCBIN'), 'g++-12', 'g++-11', 'g++-10', 'g++'):
        if name and shutil.which(name):
            return shutil.which(name)
    raise RuntimeError('no host C++ compiler for nvcc')


def device_arch(device):
    """sm_XY of CUDA device `device` (as numbered by CUDA_VISIBLE_DEVICES), via nvidia-smi."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    physical = visible.split(',')[device] if visible else str(device)
    out = subprocess.run(['nvidia-smi', '-i', physical, '--query-gpu=compute_cap', '--format=csv,noheader'], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f'cannot query device {device}: {out.stderr.strip()}')
    return 'sm_' + out.stdout.strip().replace('.', '')


def nvcc_flags(arch, *include_dirs):
    """The flags of a shared library for the architecture ``arch`` (sm_XY) with the given include directories."""
    return ['-O3', '-std=c++17', '-shared', '-ccbin', host_compiler(), '-Xcompiler', '-fPIC', f'-arch={arch}', '--expt-relaxed-constexpr', '-lineinfo',
            *[f'-I{d}' for d in include_dirs]]


def kernel_dir(name):
    """The folder of the kernels of the model ``name``: $V0ID_KERNEL_DIR (one folder for everything: the tests), else ``kernels/<name>/`` of the repository, else
    ``~/.cache/v0id/kernels/<name>/`` when the repository is read-only."""
    repository = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kernels', name)
    for candidate in (os.environ.get('V0ID_KERNEL_DIR'), repository, os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'kernels', name)):
        if not candidate:
            continue
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, '.write-test')
            open(probe, 'w').close()
            os.remove(probe)
            return candidate
        except OSError:
            continue
    raise OSError('no writable directory for generated kernels; set V0ID_KERNEL_DIR')


@contextlib.contextmanager
def build_lock(target):
    """Exclusive lock on <target>.lock: the tests (and any two programs) may ask for the same kernels at the same time; one
    builds, the others wait and find the result. Check for the product again after taking the lock."""
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target + '.lock', 'w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


_counter = itertools.count()


def private_path(directory, stem, suffix):
    """A file name no other process or session uses: for data that belongs to one running session (the weights a
    server process reads at startup)."""
    return os.path.join(directory, f'{stem}.{os.getpid()}.{next(_counter)}{suffix}')


def write_atomic(path, text):
    tmp = private_path(os.path.dirname(path), os.path.basename(path), '.tmp')
    with open(tmp, 'w', encoding='utf-8') as stream:
        stream.write(text)
    os.replace(tmp, path)


def read_tree(directory, suffixes):
    """Concatenated text of the primitive sources, the sub-folders included (part of the cache key)."""
    text = []
    for folder, folders, names in os.walk(directory):
        folders.sort()
        for name in sorted(names):
            if name.endswith(suffixes):
                text.append(open(os.path.join(folder, name), encoding='utf-8').read())
    return '\n'.join(text)


def digest(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode() if isinstance(p, str) else p)
    return h.hexdigest()[:14]


def compile_cached(directory, name, source, extension, command, rebuild=False, extra_files=()):
    """Write `source` as <name>.<extension>, run `command(src, out)` to produce <name>.so; skip if it exists."""
    src = os.path.join(directory, f'{name}.{extension}')
    out = os.path.join(directory, f'{name}.so')
    with build_lock(out):
        if rebuild or not os.path.exists(out):
            write_atomic(src, source)
            tmp = private_path(directory, name, '.so.tmp')
            done = subprocess.run(command(src, tmp), capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f'kernel build failed ({" ".join(command(src, out)[:2])}):\n{done.stderr[-4000:]}')
            os.replace(tmp, out)
    return out
