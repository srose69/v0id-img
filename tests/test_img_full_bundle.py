"""A full .srs (pack.py, the default): the files of the VAE and of C-RADIO inside the bundle, unpacked once into a cache named by their hashes, and the choice of where a
session gets them from (a flag, the bundle, where the run that made the model kept them). The networks here are folders of small made-up files."""
import copy
import json
import zipfile

import pytest
import torch
import yaml

import pack
from model import build_model, config_to_dict, load_config
from training import imgbundle
from training.imgrun import model_sources
from .conftest import ROOT

TOY = yaml.safe_load(open(ROOT / 'configs/v0id-img-test.yaml'))


def real_networks_config(tokenizer):
    """The toy model declared as one that runs through the real VAE and C-RADIO (nothing is loaded when the model is built)."""
    data = copy.deepcopy(TOY)
    data['vae']['name'] = 'flux2'
    data['radio'] = {'name': 'C-RADIOv4-SO400M', 'dim': 24}
    return load_config(data, vocab_size=tokenizer.get_vocab_size())


def make_checkpoint(cfg, tokenizer, args=None):
    torch.manual_seed(0)
    model = build_model(cfg)
    payload = {'format': imgbundle.CHECKPOINT_FORMAT, 'config': config_to_dict(cfg), 'state': model.state_dict(), 'tokenizer_json': tokenizer.to_str(), 'radio_dim': 24,
               'stage': 'sft', 'step': 3, 'best_loss': 1.0}
    if args is not None:
        payload['args'] = args
    return payload


@pytest.fixture
def networks(tmp_path):
    """Folders the size of a few bytes with the file names of the real ones."""
    vae, radio = tmp_path / 'vae', tmp_path / 'radio'
    vae.mkdir()
    radio.mkdir()
    (vae / 'config.json').write_text('{"vae": 1}')
    (vae / 'diffusion_pytorch_model.safetensors').write_bytes(b'vae weights' * 100)
    (vae / 'diffusion_pytorch_model.fp16.safetensors').write_bytes(b'not wanted')
    for name, data in (('config.json', b'{}'), ('model.safetensors', b'radio weights' * 100), ('radio_model.py', b'x = 1\n'), ('README.md', b'docs'), ('c.pth.tar', b'old')):
        (radio / name).write_bytes(data)
    return vae, radio


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('V0ID_IMG_CACHE', str(tmp_path / 'cache'))


def test_a_full_bundle_holds_the_files_of_both_networks_and_their_hashes(tokenizer, networks, tmp_path):
    cfg = real_networks_config(tokenizer)
    vae, radio = networks
    path = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'm.srs', full={'vae': vae, 'radio': radio}, sources={'vae': str(vae), 'radio': str(radio)})
    with zipfile.ZipFile(path) as bundle:
        names = set(bundle.namelist())
        meta = json.loads(bundle.read('meta.json'))
    assert {'vae/config.json', 'vae/diffusion_pytorch_model.safetensors', 'radio/config.json', 'radio/model.safetensors', 'radio/radio_model.py'} <= names
    assert not any(n.endswith(('README.md', '.pth.tar', 'fp16.safetensors')) for n in names)                        # documentation, the old weights, other variants: not what runs
    assert sorted(meta['full']['vae']) == ['config.json', 'diffusion_pytorch_model.safetensors'] and set(meta['full']['radio']) == {'config.json', 'model.safetensors', 'radio_model.py'}
    assert meta['sources'] == {'vae': str(vae), 'radio': str(radio)}
    assert imgbundle.load(path)[1].name == cfg.name                                                                  # the denoiser loads as before


def test_a_model_of_the_toy_networks_has_nothing_to_put_in(tokenizer, networks, tmp_path):
    cfg = load_config(copy.deepcopy(TOY), vocab_size=tokenizer.get_vocab_size())
    vae, radio = networks
    path = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'toy.srs', full={'vae': vae, 'radio': radio}, sources={'vae': str(vae)})
    meta = imgbundle.read(path)[0]
    assert 'full' not in meta and 'sources' not in meta and imgbundle.full_folder(path, 'vae') is None


def test_the_networks_are_unpacked_once_into_a_folder_named_by_their_hashes(tokenizer, networks, tmp_path):
    cfg = real_networks_config(tokenizer)
    vae, radio = networks
    path = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'm.srs', full={'vae': vae, 'radio': radio})
    folder = imgbundle.full_folder(path, 'vae')
    assert folder.parent == tmp_path / 'cache' / 'networks' and (folder / 'config.json').read_text() == '{"vae": 1}'
    assert sorted(p.name for p in folder.iterdir()) == ['config.json', 'diffusion_pytorch_model.safetensors']
    marker = (folder / 'config.json').stat().st_mtime_ns
    assert imgbundle.full_folder(path, 'vae') == folder and (folder / 'config.json').stat().st_mtime_ns == marker       # there already: not unpacked again
    other = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'other.srs', full={'vae': vae, 'radio': radio})
    assert imgbundle.full_folder(other, 'vae') == folder                                                              # the same files, the same folder, for every bundle
    (folder / 'diffusion_pytorch_model.safetensors').write_bytes(b'cut')                                              # a damaged unpacking is made again
    assert (imgbundle.full_folder(path, 'vae') / 'diffusion_pytorch_model.safetensors').read_bytes() == b'vae weights' * 100
    assert imgbundle.full_folder(path, 'radio').name.startswith('radio-')
    assert sorted(p.name for p in (tmp_path / 'cache' / 'networks').iterdir() if not p.name.startswith(('vae-', 'radio-'))) == []        # no scratch folder is left


def test_a_file_that_does_not_match_its_hash_is_not_unpacked(tokenizer, networks, tmp_path, monkeypatch):
    cfg = real_networks_config(tokenizer)
    vae, _ = networks
    monkeypatch.setattr(imgbundle, 'file_sha256', lambda path: '0' * 64)
    path = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'bad.srs', full={'vae': vae})
    with pytest.raises(ValueError, match='does not match its hash'):
        imgbundle.full_folder(path, 'vae')
    assert list((tmp_path / 'cache' / 'networks').iterdir()) == []                                                   # nothing half-unpacked is left


def test_a_folder_that_is_not_a_network_is_refused(tokenizer, tmp_path):
    cfg = real_networks_config(tokenizer)
    (tmp_path / 'empty').mkdir()
    with pytest.raises(ValueError, match='not a folder of C-RADIO'):
        imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'x.srs', full={'radio': tmp_path / 'empty'})
    with pytest.raises(FileNotFoundError, match='fetch.py vae'):
        imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'y.srs', full={'vae': tmp_path / 'nope'})


def test_a_session_takes_the_networks_from_a_flag_then_the_bundle_then_the_run_that_made_the_model(tokenizer, networks, tmp_path):
    cfg = real_networks_config(tokenizer)
    vae, radio = networks
    full = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'full.srs', full={'vae': vae, 'radio': radio}, sources={'vae': 'elsewhere/not-here', 'radio': str(radio)})
    meta = imgbundle.read(full)[0]
    got_vae, got_radio = model_sources(full, meta, cfg)
    assert got_vae == imgbundle.full_folder(full, 'vae') and got_radio == imgbundle.full_folder(full, 'radio')        # the bundle before what the run recorded
    assert model_sources(full, meta, cfg, vae='mine', radio=None)[0] == 'mine' and model_sources(full, meta, cfg, vae='mine')[1] == got_radio
    bare = imgbundle.write(make_checkpoint(cfg, tokenizer), tmp_path / 'bare.srs', sources={'vae': 'elsewhere/not-here', 'radio': str(tmp_path / 'gone')})
    with pytest.warns(UserWarning, match='not here'):
        assert model_sources(bare, imgbundle.read(bare)[0], cfg) == ('elsewhere/not-here', None)                      # a hub id is kept; a path that is gone falls back to the default
    trained = {'args': {'vae': str(vae), 'radio': 'nvidia/C-RADIOv4-SO400M'}}
    assert model_sources(tmp_path / 'best.pt', trained, cfg) == (str(vae), 'nvidia/C-RADIOv4-SO400M')                # a checkpoint of the trainer: the paths of its run
    assert model_sources(tmp_path / 'best.pt', {}, cfg) == (None, None)
    toy = load_config(copy.deepcopy(TOY), vocab_size=tokenizer.get_vocab_size())
    assert model_sources(tmp_path / 'best.pt', trained, toy) == (None, None)                                         # the toy networks have no files


def test_pack_puts_the_networks_in_by_default_and_leaves_them_out_on_request(tokenizer, networks, tmp_path, capsys):
    cfg = real_networks_config(tokenizer)
    vae, radio = networks
    checkpoint = tmp_path / 'best.pt'
    torch.save(make_checkpoint(cfg, tokenizer, args={'vae': str(vae), 'radio': str(radio)}), checkpoint)
    pack.main([str(checkpoint), '-o', str(tmp_path / 'full.srs')])
    assert set(imgbundle.read(tmp_path / 'full.srs')[0]['full']) == {'vae', 'radio'} and 'holds vae, radio' in capsys.readouterr().out
    pack.main([str(checkpoint), '-o', str(tmp_path / 'bare.srs'), '--no-full'])
    meta = imgbundle.read(tmp_path / 'bare.srs')[0]
    assert 'full' not in meta and meta['sources'] == {'vae': str(vae), 'radio': str(radio)} and 'holds no VAE or C-RADIO' in capsys.readouterr().out
    assert (tmp_path / 'bare.srs').stat().st_size < (tmp_path / 'full.srs').stat().st_size
    other = tmp_path / 'other-vae'
    other.mkdir()
    (other / 'config.json').write_text('{"vae": 2}')
    (other / 'diffusion_pytorch_model.safetensors').write_bytes(b'other weights')
    pack.main([str(checkpoint), '-o', str(tmp_path / 'chosen.srs'), '--vae', str(other)])
    assert (imgbundle.full_folder(tmp_path / 'chosen.srs', 'vae') / 'config.json').read_text() == '{"vae": 2}'


def test_pack_leaves_no_file_behind_when_a_network_cannot_be_read(tokenizer, networks, tmp_path, monkeypatch):
    cfg = real_networks_config(tokenizer)
    _, radio = networks
    torch.save(make_checkpoint(cfg, tokenizer, args={'vae': str(tmp_path / 'gone'), 'radio': str(radio)}), tmp_path / 'moved.pt')

    def unreachable(part, source):
        raise FileNotFoundError(f'{source} is not reachable')
    monkeypatch.setattr(imgbundle, 'network_folder', unreachable)
    with pytest.raises(SystemExit):
        pack.main([str(tmp_path / 'moved.pt'), '-o', str(tmp_path / 'moved.srs')])
    assert not (tmp_path / 'moved.srs').exists() and not (tmp_path / 'moved.srs.tmp').exists()
