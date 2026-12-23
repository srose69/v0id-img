"""The whole path on the toy config: vocabulary -> cache -> training -> checkpoint -> an edited picture. CPU, toy VAE and toy RADIO."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

import train
from model import load_config
from training import imgdata as ID
from training import imgtrain
from training import imgprompt as P
from training import imgrun
from training.imgcodec import make_codec, make_radio
from .conftest import ROOT

CONFIG = str(ROOT / 'configs/v0id-img-test.yaml')


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp('img')
    rng = np.random.default_rng(0)
    photos = base / 'photos'
    photos.mkdir()
    for i in range(14):                                                    # smooth colourful pictures of a bit more than the crop
        y, x = np.mgrid[0:80, 0:96] / 96.0
        arrays = [0.5 + 0.4 * np.sin(2 * np.pi * (rng.uniform(0.5, 2) * x + rng.uniform(0.5, 2) * y) + rng.uniform(0, 6)) for _ in range(3)]
        Image.fromarray((np.clip(np.stack(arrays, -1), 0, 1) * 255).astype(np.uint8)).save(photos / f'p{i:02d}.png')
    tok_dir, cache, out = base / 'tok', base / 'cache', base / 'run'
    imgtrain.main(['--config', CONFIG, '--build-tokenizer', '--tokenizer', str(tok_dir / 'tokenizer.json'), '--synthetic', '200', '--vocab-size', '512'])
    imgtrain.main(['--config', CONFIG, '--prepare', str(photos), '--cache', str(cache), '--stage', 'sft', '--per-source', '4',
                   '--validation-fraction', '0.2', '--device', 'cpu', '--seed', '1'])
    imgtrain.main(['--config', CONFIG, '--cache', str(cache), '--tokenizer', str(tok_dir / 'tokenizer.json'), '--out', str(out),
                   '--device', 'cpu', '--steps', '24', '--warmup', '2', '--eval-every', '12', '--log-every', '4', '--batch-size', '4', '--lr', '2e-3',
                   '--seed', '3'])
    return {'tok': tok_dir / 'tokenizer.json', 'cache': cache, 'out': out, 'photos': photos}


def test_the_cache_has_what_the_documented_pairs_need(run):
    meta = json.loads((run['cache'] / 'meta.json').read_text())
    assert meta['crop'] == [64, 64] and meta['grid'] == [4, 4] and meta['radio_dim'] == 24 and meta['stage'] == 'sft'
    assert meta['counts']['train'] > 0 and meta['counts']['val'] > 0
    files = sorted((run['cache'] / 'train').glob('*.npz'))
    with np.load(files[0]) as d:
        assert d['z_x'].shape == (16, 16) and d['z_y'].shape == (16, 16) and d['f_x'].shape == (16, 24) and d['stat_vec'].shape == (3815,)
        assert d['stat_ids'].shape == (100,) and d['y_stats'].shape == (82,) and d['y_img'].shape == (64, 64, 3) and d['y_img'].dtype == np.uint8
    sources = {json.loads(str(np.load(f)['program']))['seed'] for f in files}
    assert len(sources) > 1


def test_a_cache_held_in_memory_gives_the_same_samples(run):
    from tokenizers import Tokenizer
    cfg = load_config(CONFIG)
    tokenizer = Tokenizer.from_file(str(run['tok']))
    disk, ram = (ID.CacheDataset(run['cache'], 'train', cfg, tokenizer, in_ram=flag) for flag in (False, True))
    assert ram.memory is not None and disk.memory is None and len(ram) == len(disk) > 0
    for i in (0, len(disk) - 1):
        a, b = disk[i], ram[i]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the workers of the loader are for a CUDA device')
def test_the_loader_prepares_batches_ahead_on_the_cpu(run):
    from tokenizers import Tokenizer
    from model import train_section
    section = train_section(CONFIG)
    dataset = ID.CacheDataset(run['cache'], 'train', load_config(CONFIG), Tokenizer.from_file(str(run['tok'])))
    loader = imgtrain.training_loader(dataset, section, torch.device('cuda'))
    assert loader.num_workers == section['threads'] and loader.prefetch_factor == 10 and loader.persistent_workers and loader.pin_memory
    assert len(next(iter(loader))['ids']) == section['batch_size']
    cpu = imgtrain.training_loader(dataset, section, torch.device('cpu'))
    assert cpu.num_workers == 0 and cpu.prefetch_factor is None


def test_one_source_meets_several_commands_and_the_identity(run):
    by_source = {}
    for split in ('train', 'val'):
        for f in sorted((run['cache'] / split).glob('*.npz')):
            with np.load(f) as d:
                by_source.setdefault(str(d['source']), []).append((split, json.loads(str(d['fields']))['edit']))
    assert all(len({s for s, _ in v}) == 1 for v in by_source.values())                  # a photo is in one split only
    assert all(len({e for _, e in v}) >= 2 for v in by_source.values())                  # different commands for one source
    assert any(e in ('no processing', 'leave it as it is', 'без обработки', 'оставь как есть') for v in by_source.values() for _, e in v)


def test_identity_pairs_have_the_target_of_the_source(run):
    for f in sorted((run['cache'] / 'train').glob('*.npz')):
        with np.load(f) as d:
            if json.loads(str(d['program']))['presets'] == [] and not json.loads(str(d['program']))['ops']:
                np.testing.assert_array_equal(d['z_x'], d['z_y'])
                return
    pytest.fail('no identity pair found')


def test_training_ran_and_logged_like_the_text_models(run):
    out = run['out']
    lines = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines()]
    assert [l['event'] for l in lines][:2] == ['start', 'validation'] and lines[1]['step'] == 0 and lines[-1]['event'] == 'finished'    # the validation of step 0 comes first
    trains = [l for l in lines if l['event'] == 'train']
    assert len(trains) >= 5 and all(np.isfinite(l['loss']) for l in trains) and sum(l['event'] == 'validation' for l in lines) == 3
    assert trains[-1]['loss'] < trains[0]['loss']                                        # the loss goes down
    assert {'fm', 'stat', 'align'} <= set(trains[0]['terms']) and {'lr', 'grad_norm', 'samples_per_second', 'epoch'} <= set(trains[0])
    assert lines[-1]['reason'] == 'max_steps' and lines[-1]['last_step'] == 24 and lines[-1]['best_loss'] is not None
    text = (out / 'train.log').read_text()
    assert 'TRAIN' in text and 'VALID step 0' in text and 'FINISHED | max_steps' in text and 'img/s' in text and '=== SFT | v0id-img-test' in text
    assert {p.name for p in out.iterdir()} >= {'train.log', 'history.jsonl', 'config.json', 'args.json', 'tokenizer.json', 'metrics.json', 'best.pt', 'last.pt'}
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['format'] == 'v0id-img-ckpt-v1' and payload['step'] == 24 and 'optimizer' in payload and 'state' in payload and 'tokenizer_json' in payload
    assert 'optimizer' not in torch.load(out / 'best.pt', map_location='cpu', weights_only=False)


def test_train_py_is_the_entry_of_the_image_trainer(run, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'by-train-py'
    monkeypatch.setattr('sys.argv', ['train.py', '--config', CONFIG, '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(out), '--device', 'cpu',
                                     '--steps', '2', '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '2', '--log-json'])
    train.main()
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    assert [e['event'] for e in printed] == ['start', 'validation', 'train', 'train', 'validation', 'finished']            # --log-json prints the events as JSON lines


def test_checkpoint_loads_without_the_yaml_and_edits_a_picture(run):
    model, cfg, tokenizer, payload = imgrun.load_checkpoint(run['out'] / 'last.pt')
    assert cfg.name == 'v0id-img-test' and payload['step'] == 24 and cfg.vocab_size == tokenizer.get_vocab_size()
    codec, radio = make_codec(cfg), make_radio(cfg)
    hasher = P.BankHasher(tokenizer, cfg.bank)
    x = np.asarray(Image.open(sorted(run['photos'].glob('*.png'))[0]).convert('RGB').crop((0, 0, 64, 64))).astype(np.float64) / 255
    fields = {'edit': 'apply vivid', 'not': 'do not change the brightness'}
    a = imgrun.edit(model, cfg, codec, radio, tokenizer, hasher, x, fields, steps=3, seed=1)
    b = imgrun.edit(model, cfg, codec, radio, tokenizer, hasher, x, fields, steps=3, seed=1)
    c = imgrun.edit(model, cfg, codec, radio, tokenizer, hasher, x, dict(fields, edit='apply cool_matte'), steps=3, seed=1)
    assert a.shape == x.shape and np.isfinite(a).all() and 0 <= a.min() and a.max() <= 1
    np.testing.assert_array_equal(a, b)                                                  # a fixed seed gives a fixed picture
    assert not np.allclose(a, c, atol=1e-4)                                              # the command is read
    more = imgrun.edit(model, cfg, codec, radio, tokenizer, hasher, x, fields, steps=3, seed=1, outer=4, inner=5)
    assert np.isfinite(more).all() and not np.allclose(a, more)                          # more iterations than trained run


def test_evaluate_reports_every_measurement(run, tmp_path):
    imgtrain.main(['--config', CONFIG, '--evaluate', str(run['out'] / 'last.pt'), '--cache', str(run['cache']), '--out', str(tmp_path), '--device', 'cpu',
                   '--steps-sampler', '2', '--seed', '1'])
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['samples'] == len(list((run['cache'] / 'val').glob('*.npz'))) > 0
    assert report['content']['ssim_source'] is not None and report['routes']['mean_overlap'] is not None and 0 < report['routes']['bank_use'] <= 1
    assert report['controllability']['pairs'] > 0 and report['identity_gate']['pairs'] >= 1
    assert report['identity_gate']['vae_roundtrip_psnr'] > 0 and report['seconds_per_picture'] > 0
    assert report['color']['de00_unedited'] is not None


def test_held_out_combinations_are_only_in_the_validation_split(run):
    held = {'train': 0, 'val': 0}
    for split in held:
        for f in (run['cache'] / split).glob('*.npz'):
            with np.load(f) as d:
                held[split] += bool(d['held_out'])
    assert held['train'] == 0


def test_edit_cli_writes_a_png_cut_to_whole_tokens(run, tmp_path):
    import edit_img
    source = tmp_path / 'in.png'
    Image.open(sorted(run['photos'].glob('*.png'))[1]).crop((0, 0, 70, 53)).save(source)                 # 70 x 53: not a multiple of 16
    edit_img.main([str(run['out'] / 'last.pt'), str(source), str(tmp_path / 'out' / 'o.png'), '--edit', 'apply vivid', '--steps', '2', '--device', 'cpu'])
    out = Image.open(tmp_path / 'out' / 'o.png')
    assert out.size == (64, 48) and out.mode == 'RGB'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='NVFP4 QAT needs CUDA')
def test_a_checkpoint_trained_with_nvfp4_qat_loads_and_edits(run, tmp_path):
    pytest.importorskip('mlops.optim')
    out = tmp_path / 'qat'
    imgtrain.main(['--config', CONFIG, '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(out), '--device', 'cuda',
                   '--optim', 'adamwqat', '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2'])
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['qat'] and any(key.endswith('.nvfp4_data') for key in payload['state'])    # the quantized layers are in the state
    model, cfg, tokenizer, _ = imgrun.load_checkpoint(out / 'last.pt', 'cuda')
    x = np.full((64, 64, 3), 0.4)
    picture = imgrun.edit(model, cfg, make_codec(cfg, device='cuda'), make_radio(cfg, device='cuda'), tokenizer, P.BankHasher(tokenizer, cfg.bank), x,
                          {'edit': 'apply vivid'}, steps=2, device='cuda')
    assert picture.shape == x.shape and np.isfinite(picture).all()
    # continue it: --init converts the model first, and a plain optimizer is refused
    again = tmp_path / 'again'
    imgtrain.main(['--config', CONFIG, '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(again), '--device', 'cuda',
                   '--optim', 'adamwqat', '--steps', '2', '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '2', '--init', str(out / 'last.pt')])
    with pytest.raises(ValueError, match='NVFP4'):
        imgtrain.main(['--config', CONFIG, '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'plain'), '--device', 'cuda',
                       '--optim', 'adamw', '--steps', '2', '--warmup', '1', '--init', str(out / 'last.pt')])


def test_an_extractor_that_runs_in_half_still_feeds_a_model_of_float(run):
    """C-RADIO runs in half precision; its features reach a model whose weights and latents are float."""
    class HalfRadio(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image01):
            return self.inner(image01).half()
    model, cfg, tokenizer, _ = imgrun.load_checkpoint(run['out'] / 'last.pt', 'cpu')
    x = np.full((64, 64, 3), 0.4)
    picture = imgrun.edit(model, cfg, make_codec(cfg), HalfRadio(make_radio(cfg)), tokenizer, P.BankHasher(tokenizer, cfg.bank), x, {'edit': 'apply vivid'}, steps=2, seed=1)
    reference = imgrun.edit(model, cfg, make_codec(cfg), make_radio(cfg), tokenizer, P.BankHasher(tokenizer, cfg.bank), x, {'edit': 'apply vivid'}, steps=2, seed=1)
    assert picture.shape == x.shape and np.isfinite(picture).all() and np.abs(picture - reference).max() < 0.05          # half features move the picture only a little


def test_validation_split_is_decided_by_the_photo():
    assert ID.split_of('a/b/photo_1.png', 0.5) == ID.split_of('/elsewhere/photo_1.jpg', 0.5)
    assert {ID.split_of(f'p{i}.png', 0.5) for i in range(40)} == {'train', 'val'}


def test_base_stage_is_the_source_as_the_target(tmp_path, run):
    cfg = load_config(CONFIG)
    count = ID.prepare(tmp_path, ID.list_images(run['photos'])[:3], cfg, make_codec(cfg), make_radio(cfg), stage='base', crop=(64, 64), validation_fraction=0.0)
    assert count == 3
    for f in (tmp_path / 'train').glob('*.npz'):
        with np.load(f) as d:
            np.testing.assert_array_equal(d['z_x'], d['z_y'])
            assert json.loads(str(d['fields']))['not'] == '' and json.loads(str(d['fields']))['note'] == ''


def test_training_with_a_mix_of_efforts_runs_every_loop_count_it_is_given(run, tmp_path, monkeypatch):
    import yaml
    data = yaml.safe_load(open(CONFIG))
    data['train']['effort_mix'] = {'low': 1, 'medium': 1, 'xhigh': 1}
    config = tmp_path / 'mix.yaml'
    config.write_text(yaml.safe_dump(data))
    seen, real = [], imgtrain.sample_loss

    def spy(*args, **kwargs):
        seen.append(args[-1])
        return real(*args, **kwargs)
    monkeypatch.setattr(imgtrain, 'sample_loss', spy)
    imgtrain.main(['--config', str(config), '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'run'), '--device', 'cpu',
                   '--steps', '12', '--warmup', '1', '--eval-every', '12', '--log-every', '4', '--batch-size', '2', '--seed', '5'])
    assert {(1, 'infer'), (3, 'infer'), (5, 6)} <= set(seen)                                    # low, medium (what inference runs) and xhigh all came up
    lines = [json.loads(l) for l in (tmp_path / 'run' / 'history.jsonl').read_text().splitlines()]
    assert lines[-1]['event'] == 'finished' and all(np.isfinite(l['loss']) for l in lines if l['event'] == 'train')


def test_a_mix_names_efforts_of_the_model_and_may_run_fewer_iterations_than_trained(run, tmp_path):
    import yaml
    for mix, message in (({'ultra': 1}, 'not efforts of the model'), ({'high': 1, 'extra': 1}, 'not efforts')):
        data = yaml.safe_load(open(CONFIG))
        data['train']['effort_mix'] = mix
        config = tmp_path / 'bad.yaml'
        config.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError, match=message):
            imgtrain.main(['--config', str(config), '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / f"r{len(mix)}"), '--device', 'cpu',
                           '--steps', '2', '--warmup', '1'])
    data = yaml.safe_load(open(CONFIG))
    data['effort'] = {'default': 'thin', 'levels': {'thin': {'outer': 1, 'inner': 1}}}
    data['train']['effort_mix'] = {'thin': 1}
    config = tmp_path / 'thin.yaml'
    config.write_text(yaml.safe_dump(data))
    imgtrain.main(['--config', str(config), '--cache', str(run['cache']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'thin'), '--device', 'cpu',
                   '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2'])         # one pass of one iteration: the routes of the rest are zeros
    lines = [json.loads(l) for l in (tmp_path / 'thin' / 'history.jsonl').read_text().splitlines()]
    assert lines[-1]['event'] == 'finished' and all(np.isfinite(l['loss']) for l in lines if l['event'] == 'train')
    with pytest.raises(ValueError, match='effort_mix'):
        data['train']['effort_mix'] = {'thin': -1}
        load_config(data) and __import__('model').train_section(data)
