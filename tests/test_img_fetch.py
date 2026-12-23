"""fetch.py: the items the model runs on besides its weights, what counts as downloaded, the archive that is unpacked, the hash that is checked, and the libraries that
are looked for in the interpreter. Nothing here touches the network: the downloads are replaced."""
import re
import zipfile

import pytest

from training import imgfetch as F
from .conftest import ROOT


def requirement_names(name, seen=None):
    """The packages a requirements file names, the files it includes followed (comments and markers dropped)."""
    out = set()
    for line in (ROOT / name).read_text().splitlines():
        line = line.split('#')[0].strip()
        if line.startswith('-r '):
            out |= requirement_names(line[3:].strip())
        elif line:
            out.add(re.split(r'[<>=!~;\[ ]', line, 1)[0].lower().replace('_', '-'))
    return out


def test_every_group_names_known_items_and_the_items_say_what_they_are_for():
    assert {m for members in F.GROUPS.values() for m in members} <= set(F.ITEMS)
    for name, item in F.ITEMS.items():
        assert item.name == name and item.kind in ('hub', 'archive', 'file') and item.use and item.present
    assert F.GROUPS['all'] == tuple(F.ITEMS) and F.expand(['train', 'vae']) == ['vae', 'radio']
    with pytest.raises(SystemExit):
        F.expand(['no-such-item'])


def test_an_item_is_there_when_its_marker_files_are(tmp_path):
    item = F.ITEMS['donor-b']
    assert not F.is_present(item, tmp_path)
    (tmp_path / 'DSMoE-B-E16' / 'checkpoints').mkdir(parents=True)
    assert not F.is_present(item, tmp_path)
    (tmp_path / 'DSMoE-B-E16' / 'checkpoints' / '0700000.pt').write_bytes(b'x')
    assert F.is_present(item, tmp_path)


def test_a_hub_item_is_downloaded_once_and_checked_afterwards(tmp_path, monkeypatch):
    calls = []

    def download(item, target):
        calls.append(item.name)
        for name in item.present:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(b'weights')
    monkeypatch.setattr(F, 'download_hub', download)
    assert F.fetch(F.ITEMS['radio'], tmp_path) == tmp_path / 'C-RADIOv4-SO400M' and calls == ['radio']
    F.fetch(F.ITEMS['radio'], tmp_path)
    assert calls == ['radio']                                                        # complete: not downloaded again
    monkeypatch.setattr(F, 'download_hub', lambda item, target: None)                # a download that leaves the item incomplete is an error
    with pytest.raises(RuntimeError, match='donor-s'):
        F.fetch(F.ITEMS['donor-s'], tmp_path)


def make_archive(path, members):
    with zipfile.ZipFile(path, 'w') as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)


def test_an_archive_becomes_the_folder_of_the_item_and_cannot_write_outside_it(tmp_path, monkeypatch):
    def download(url, destination):
        make_archive(destination, {'EfficientMoE-abc/DSMoE/models/models_DSMoE.py': 'x = 1', 'EfficientMoE-abc/README.md': 'r'})
    monkeypatch.setattr(F, 'download_url', download)
    assert (F.fetch(F.ITEMS['donor-code'], tmp_path) / 'DSMoE/models/models_DSMoE.py').read_text() == 'x = 1'
    evil = tmp_path / 'evil.zip'
    make_archive(evil, {'top/../../escaped.txt': 'x'})
    with pytest.raises(ValueError, match='out of the folder'):
        F.extract_archive(evil, tmp_path / 'target')
    assert not (tmp_path.parent / 'escaped.txt').exists()
    two = tmp_path / 'two.zip'
    make_archive(two, {'a/x': '1', 'b/y': '2'})
    with pytest.raises(ValueError, match='one top folder'):
        F.extract_archive(two, tmp_path / 'target2')


def test_a_file_is_kept_only_when_its_hash_is_the_expected_one(tmp_path, monkeypatch):
    item = F.Item('probe', 'file', 'https://example.invalid/f.py', 'f.py', ('',), 'a test', sha256='0' * 64)
    monkeypatch.setattr(F, 'download_url', lambda url, destination: destination.write_bytes(b'changed upstream'))
    with pytest.raises(ValueError, match='hash'):
        F.fetch(item, tmp_path)
    assert not (tmp_path / 'f.py').exists()
    import hashlib
    good = F.Item('probe', 'file', 'https://example.invalid/f.py', 'f.py', ('',), 'a test', sha256=hashlib.sha256(b'changed upstream').hexdigest())
    assert F.fetch(good, tmp_path) == tmp_path / 'f.py' and (tmp_path / 'f.py').read_bytes() == b'changed upstream'


def test_the_reference_of_engram_is_pinned_to_the_file_the_tests_were_written_against():
    item = F.ITEMS['engram']
    assert item.reference and item.path('anywhere') == F.REFERENCE_DIR / 'engram/engram_demo_v1.py' and len(item.sha256) == 64


def test_a_library_that_cannot_be_imported_is_reported_with_what_to_install(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(F, 'can_import', lambda module: module not in ('diffusers', 'torchvision.ops'))
    absent = {module: install for module, install, _, _ in F.missing_runtimes()}
    assert 'diffusers' in absent and 'torchvision.ops' in absent and 'torchvision' in absent['torchvision.ops']
    assert F.check(tmp_path, ['vae']) is False
    out = capsys.readouterr().out
    assert 'pip install diffusers' in out and 'python fetch.py vae' in out and 'MISSING' in out


def test_a_library_of_another_build_that_fails_to_import_counts_as_missing(monkeypatch):
    import importlib

    def fail(name, *args):
        raise RuntimeError('torchvision::nms does not exist')                      # a torchvision of another build fails this way, not with an ImportError
    monkeypatch.setattr(importlib, 'import_module', fail)
    assert F.can_import('torchvision.ops') is False
    monkeypatch.undo()
    assert F.can_import('torch') is True and F.can_import('no_such_module_here') is False


def test_main_lists_checks_and_downloads(tmp_path, monkeypatch, capsys):
    def download(item, target):
        for name in item.present:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(b'w')
    monkeypatch.setattr(F, 'download_hub', download)
    F.main(['--list', '--dir', str(tmp_path)])
    assert 'missing' in capsys.readouterr().out
    F.main(['vae', '--dir', str(tmp_path)])
    assert 'vae: ready' in capsys.readouterr().out and F.is_present(F.ITEMS['vae'], tmp_path)
    F.main(['vae', '--dir', str(tmp_path)])
    assert 'already' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        F.main(['--dir', str(tmp_path)])                                              # nothing named


def test_the_requirements_name_every_library_the_check_looks_for():
    """What fetch.py --check calls required is in requirements.txt; the capture of a donor adds omegaconf; the tests add pytest and sympy."""
    base, donor, dev = requirement_names('requirements.txt'), requirement_names('requirements-donor.txt'), requirement_names('requirements-dev.txt')
    required = {install.split()[0].lower().replace('_', '-') for _, install, _, needed in F.RUNTIMES if needed}
    assert required <= base, required - base
    assert {'torch', 'numpy', 'tokenizers', 'pyyaml'} <= base
    assert base < donor < dev and 'omegaconf' in donor - base and {'pytest', 'pytest-xdist', 'sympy'} <= dev - donor
