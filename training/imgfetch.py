"""What the model needs besides its own weights, and how to get it: the FLUX.2 VAE and C-RADIO (the two frozen networks around the trunk), the donors of the
initialisation of the experts with the code to run them, and the reference code of the tests. Every item is downloaded into a folder of its own; one that is already
complete is not downloaded again. ``--check`` says which of the libraries these networks run on are missing from the interpreter and which items are not on disk.

  python fetch.py --list                      the items, what they are for, what is on disk
  python fetch.py --check                     the libraries of the VAE, of C-RADIO and of the donors in this interpreter, and the items missing on disk
  python fetch.py train                       the VAE and C-RADIO (a group: vae radio)
  python fetch.py donor-b sd-vae donor-code   a donor and what captures its tokens (a group: donor = sd-vae donor-code donor-s)
  python fetch.py all --dir /data/models

Items come from the hub (``huggingface_hub``) or from a pinned archive on GitHub; a downloaded file is checked against its hash where the source has a fixed one. The code
of C-RADIO and of the donor is third-party code that the scripts run: read it before ``--trust-remote-code``.
"""
import argparse
import hashlib
import importlib
import importlib.util
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / 'data' / 'models'
REFERENCE_DIR = ROOT / 'tests' / 'reference'
EFFICIENTMOE_COMMIT = 'cd7a27c746f1575d34a25d4077d278cd7da836aa'


@dataclass(frozen=True)
class Item:
    name: str
    kind: str                       # hub | archive | file
    source: str                     # hub id, archive URL, file URL
    folder: str                     # the folder (or for a file, its path) under --dir, or under tests/reference when ``reference``
    present: tuple                  # files that say the item is complete, relative to the folder
    use: str
    size: str = ''                  # a rough size, for the list
    allow: tuple = ()               # hub: only these patterns
    ignore: tuple = ()              # hub: not these
    sha256: str = ''                # file: the expected hash
    reference: bool = False

    def path(self, directory):
        return (REFERENCE_DIR if self.reference else Path(directory)) / self.folder


ITEMS = {item.name: item for item in (
    Item('vae', 'hub', 'black-forest-labs/FLUX.2-klein-4B', 'FLUX.2-klein-4B', ('vae/config.json', 'vae/diffusion_pytorch_model.safetensors'),
         '--vae DIR: the VAE of the FLUX.2 family that makes the latents of the pictures (the folder `vae` of the repository)', '170 MB', allow=('vae/*',)),
    Item('radio', 'hub', 'nvidia/C-RADIOv4-SO400M', 'C-RADIOv4-SO400M', ('config.json', 'model.safetensors', 'radio_model.py'),
         '--radio DIR --trust-remote-code: the features of the source picture (its code runs: read it)', '1.7 GB', ignore=('*.pth.tar',)),
    Item('sd-vae', 'hub', 'stabilityai/sd-vae-ft-mse', 'sd-vae-ft-mse', ('config.json', 'diffusion_pytorch_model.safetensors'),
         '--sd-vae DIR of --capture-donor: the VAE the DSMoE donors were trained with', '320 MB', allow=('config.json', 'diffusion_pytorch_model.safetensors')),
    Item('donor-s', 'hub', 'YHLLEO/DSMoE-S-E16', 'DSMoE-S-E16', ('checkpoints/0700000.pt',),
         'DONOR_DIR of --capture-donor: DSMoE-S, 384 wide, 16 experts (a trunk that is wider than 384 cannot take it)', '1.5 GB'),
    Item('donor-b', 'hub', 'YHLLEO/DSMoE-B-E16', 'DSMoE-B-E16', ('checkpoints/0700000.pt',),
         'DONOR_DIR of --capture-donor: DSMoE-B, 768 wide, 16 experts of 1536 neurons and a shared one', '5.9 GB'),
    Item('donor-code', 'archive', f'https://github.com/yhlleo/EfficientMoE/archive/{EFFICIENTMOE_COMMIT}.zip', 'EfficientMoE', ('DSMoE/models/models_DSMoE.py',),
         '--donor-code DIR of --capture-donor: the model code of the DSMoE donors (yhlleo/EfficientMoE, pinned commit; third-party)', '1 MB'),
    Item('engram', 'file', 'https://raw.githubusercontent.com/deepseek-ai/Engram/main/engram_demo_v1.py', 'engram/engram_demo_v1.py', ('',),
         'tests/test_img_reference.py: the addressing of the text bank is checked against this file of deepseek-ai/Engram', '40 KB', reference=True,
         sha256='9d082070654df217e21bbca9926a4267bdf2cce7777aa6739747c24de30d2044'),
)}
GROUPS = {'train': ('vae', 'radio'), 'donor': ('sd-vae', 'donor-code', 'donor-s'), 'tests': ('engram',), 'all': tuple(ITEMS)}

# (module, what to install, what needs it, needed by default)
RUNTIMES = (
    ('PIL', 'pillow', 'reading and writing pictures', True),
    ('diffusers', 'diffusers', 'the FLUX.2 VAE and the SD VAE of the donors', True),
    ('transformers', 'transformers', 'C-RADIO (AutoModel with the code of its repository)', True),
    ('timm', 'timm', 'the code of C-RADIO and of the DSMoE donors imports it', True),
    ('torchvision.ops', 'torchvision (the build that goes with torch)', 'timm imports it', True),
    ('safetensors', 'safetensors', 'the weights of the VAE and of C-RADIO', True),
    ('distutils', 'setuptools (Python 3.12 has no distutils of its own)', 'the code of C-RADIO imports it', True),
    ('huggingface_hub', 'huggingface_hub', 'fetch.py, and the VAE and C-RADIO from the hub by id', True),
    ('omegaconf', 'omegaconf', '--capture-donor: the config and the checkpoint of a DSMoE donor', False),
    ('accelerate', 'accelerate', 'faster, lighter loading of the VAE and of C-RADIO', False),
    ('sympy', 'sympy', 'tests/test_img_reference.py (the reference of Engram)', False),
)


def is_present(item, directory=DEFAULT_DIR):
    base = item.path(directory)
    return all((base / name).is_file() if name else base.is_file() for name in item.present)


def can_import(module):
    if module == 'distutils':
        return importlib.util.find_spec('distutils') is not None
    try:
        importlib.import_module(module)
    except Exception:                                                       # a torchvision of another build raises RuntimeError, not ImportError
        return False
    return True


def missing_runtimes(required_only=False):
    """-> [(module, install, use, required)] of the libraries that this interpreter cannot import."""
    return [entry for entry in RUNTIMES if not (required_only and not entry[3]) and not can_import(entry[0])]


def download_hub(item, target):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise SystemExit('the hub items need huggingface_hub: pip install huggingface_hub') from error
    snapshot_download(item.source, local_dir=str(target), allow_patterns=list(item.allow) or None, ignore_patterns=list(item.ignore) or None)


def download_url(url, destination):
    request = urllib.request.Request(url, headers={'User-Agent': 'v0id-img-fetch'})
    with urllib.request.urlopen(request, timeout=60) as response, open(destination, 'wb') as out:
        shutil.copyfileobj(response, out)


def extract_archive(archive, target):
    """The single top folder of a GitHub archive becomes ``target``; no member may leave it."""
    with zipfile.ZipFile(archive) as bundle:
        top = {name.split('/')[0] for name in bundle.namelist()}
        if len(top) != 1:
            raise ValueError(f'{archive}: expected one top folder, found {sorted(top)[:3]}')
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            for member in bundle.namelist():
                if not (Path(scratch) / member).resolve().is_relative_to(Path(scratch).resolve()):
                    raise ValueError(f'{archive}: {member} points out of the folder')
            bundle.extractall(scratch)
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(Path(scratch) / top.pop()), str(target))


def fetch(item, directory=DEFAULT_DIR):
    """Downloads one item unless it is complete. -> the path."""
    target = item.path(directory)
    if is_present(item, directory):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if item.kind == 'hub':
        download_hub(item, target)
    elif item.kind == 'archive':
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            archive = Path(scratch) / 'archive.zip'
            download_url(item.source, archive)
            extract_archive(archive, target)
    else:
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            part = Path(scratch) / 'file'
            download_url(item.source, part)
            if item.sha256 and hashlib.sha256(part.read_bytes()).hexdigest() != item.sha256:
                raise ValueError(f'{item.source}: the hash is not the one this repository was checked against (the upstream file changed)')
            shutil.move(str(part), str(target))
    if not is_present(item, directory):
        raise RuntimeError(f'{item.name}: downloaded, but {", ".join(item.present)} is missing in {target}')
    return target


def expand(names):
    out = []
    for name in names:
        for member in GROUPS.get(name, (name,)):
            if member not in ITEMS:
                raise SystemExit(f'unknown item {member!r}: {", ".join(list(ITEMS) + list(GROUPS))}')
            if member not in out:
                out.append(member)
    return out


def show_list(directory):
    width = max(map(len, ITEMS))
    for name, item in ITEMS.items():
        print(f'{name:{width}s}  {"on disk" if is_present(item, directory) else "missing"}  {item.size:>7s}  {item.path(directory)}\n{"":{width}s}  {item.use}')
    print('groups: ' + '; '.join(f'{g} = {" ".join(m)}' for g, m in GROUPS.items()))


def check(directory, names):
    """Prints the libraries that are missing and the items that are not on disk. -> True when everything the default use needs is there."""
    ok = True
    print(f'interpreter {sys.executable} (Python {sys.version_info.major}.{sys.version_info.minor})')
    absent = {m[0]: m for m in missing_runtimes()}
    for module, install, use, required in RUNTIMES:
        state = 'ok' if module not in absent else ('MISSING' if required else 'missing (optional)')
        print(f'  {module:16s} {state:18s} {use}' + ('' if module not in absent else f'   -> pip install {install}'))
        ok &= module not in absent or not required
    for name in names:
        item = ITEMS[name]
        here = is_present(item, directory)
        print(f'  {name:16s} {"ok" if here else "MISSING":18s} {item.path(directory)}' + ('' if here else f'   -> python fetch.py {name}'))
        ok &= here
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('items', nargs='*', help=f'items or groups: {", ".join(list(ITEMS) + list(GROUPS))}')
    p.add_argument('--dir', type=Path, default=DEFAULT_DIR, help=f'where the items go (default {DEFAULT_DIR.relative_to(ROOT)})')
    p.add_argument('--list', action='store_true')
    p.add_argument('--check', action='store_true', help='the libraries of this interpreter and the items on disk (those named, else the group train)')
    args = p.parse_args(argv)
    if args.list:
        return show_list(args.dir)
    if args.check:
        return 0 if check(args.dir, expand(args.items or ['train'])) else 1
    if not args.items:
        p.error('name items or a group (see --list)')
    for name in expand(args.items):
        item = ITEMS[name]
        if is_present(item, args.dir):
            print(f'{name}: already in {item.path(args.dir)}')
            continue
        print(f'{name}: {item.source} -> {item.path(args.dir)} ({item.size})')
        print(f'{name}: ready in {fetch(item, args.dir)}')
    absent = missing_runtimes(required_only=True)
    if absent:
        print('missing libraries: ' + ', '.join(f'{install} ({module})' for module, install, _, _ in absent) + '; python fetch.py --check lists them')
    return 0
