"""The whole path on the toy config: dataset -> vocabulary -> training -> checkpoint -> an edited picture and its evaluation. CPU, toy VAE and toy RADIO."""
import json

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer

import train
from model import load_config
from training import imgdata as ID
from training import imgdataset as DS
from training import imgsft as S
from training import imgtrain
from training import imgprompt as P
from training import imgrun
from training import imgteacher as T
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
    tok_dir, dataset, out = base / 'tok', base / 'dataset', base / 'run'
    imgtrain.main(['--config', CONFIG, '--make-dataset', str(photos), '--out', str(dataset), '--stage', 'sft', '--per-source', '6', '--validation-fraction', '0.2', '--seed', '1'])
    imgtrain.main(['--config', CONFIG, '--build-tokenizer', '--dataset', str(dataset), '--tokenizer', str(tok_dir / 'tokenizer.json'), '--synthetic', '200', '--vocab-size', '700'])
    imgtrain.main(['--config', CONFIG, '--dataset', str(dataset), '--tokenizer', str(tok_dir / 'tokenizer.json'), '--out', str(out),
                   '--device', 'cpu', '--steps', '24', '--warmup', '2', '--eval-every', '12', '--log-every', '4', '--batch-size', '4', '--lr', '2e-3',
                   '--seed', '3'])
    return {'tok': tok_dir / 'tokenizer.json', 'dataset': dataset, 'out': out, 'photos': photos}


def stream_of(run, **kw):
    """The stream of the dataset of ``run`` with a builder of the toy model on the CPU."""
    tokenizer = Tokenizer.from_file(str(run['tok']))
    cfg = load_config(CONFIG, vocab_size=tokenizer.get_vocab_size())
    hasher = P.BankHasher(tokenizer, cfg.bank)
    builder = S.Builder(cfg, tokenizer, hasher, P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None, make_codec(cfg), make_radio(cfg), (64, 64), 'cpu')
    options = dict(pool=6, rotate=2, batch_size=3, seed=1, lookahead=4, log=None)
    options.update(kw)
    return S.SftStream(run['dataset'], builder, **options)


def test_the_dataset_has_what_the_documented_pairs_need(run):
    header, records, root = DS.read(run['dataset'])
    assert header['stage'] == 'sft' and header['sources'] == 14 and root == run['dataset'] and len(DS.photos_of(root)) == 14
    assert {r['split'] for r in records} == {'train', 'val'} and len({r['source'] for r in records if r['split'] == 'train'}) > 1
    stream = stream_of(run)
    batch = stream.batch(0)
    assert batch['z_x'].shape == (3, 16, 16) and batch['z_y'].shape == (3, 16, 16) and batch['f_x'].shape == (3, 16, 24) and batch['stat_vec'].shape == (3, 3815)
    assert batch['y_stats'].shape == (3, 82) and batch['y_img'].shape == (3, 3, 64, 64) and batch['ids'].shape[1] == load_config(CONFIG).prompt.text_len + 100
    stream.close()


def test_one_source_meets_several_commands_and_the_identity(run):
    _, records, _ = DS.read(run['dataset'])
    by_source = {}
    for record in records:
        by_source.setdefault(record['source'], []).append((record['split'], record['prompts'][0]['edit']))
    assert all(len({s for s, _ in v}) == 1 for v in by_source.values())                  # a photo is in one split only
    assert all(len({e for _, e in v}) >= 2 for v in by_source.values())                  # different commands for one source
    assert any(e in ('no processing', 'leave it as it is', 'без обработки', 'оставь как есть') for v in by_source.values() for _, e in v)


def test_identity_pairs_have_the_target_of_the_source(run):
    stream = stream_of(run)
    record = next(r for r in stream.train if T.Program.from_dict(r['program']).identity)
    entry = stream.builder.entry(record, stream.builder.source(stream.path_of(record['source']), record['source']))
    assert float((torch.from_numpy(entry['arrays']['z_x']).float() - torch.from_numpy(entry['arrays']['z_y']).float()).abs().max()) < 0.05      # the target is the source (quantized to 8 bits before it is encoded)
    stream.close()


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
    assert 'TRAIN' in text and 'VALID step 0' in text and 'FINISHED  max_steps' in text and 'img/s' in text and 'SFT   v0id-img-test' in text
    assert {p.name for p in out.iterdir()} >= {'train.log', 'history.jsonl', 'config.json', 'args.json', 'tokenizer.json', 'metrics.json', 'best.pt', 'last.pt'}
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['format'] == 'v0id-img-ckpt-v1' and payload['step'] == 24 and 'optimizer' in payload and 'state' in payload and 'tokenizer_json' in payload
    assert 'optimizer' not in torch.load(out / 'best.pt', map_location='cpu', weights_only=False)


def test_train_py_is_the_entry_of_the_image_trainer(run, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'by-train-py'
    monkeypatch.setattr('sys.argv', ['train.py', '--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(out), '--device', 'cpu',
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
    imgtrain.main(['--config', CONFIG, '--evaluate', str(run['out'] / 'last.pt'), '--dataset', str(run['dataset']), '--out', str(tmp_path), '--device', 'cpu',
                   '--steps-sampler', '2', '--seed', '1'])
    report = json.loads((tmp_path / 'report.json').read_text())
    _, records, _ = DS.read(run['dataset'])
    wanted = [r for r in records if r['split'] == 'val' or T.is_held_out(T.Program.from_dict(r['program']))]
    assert report['samples'] == len(wanted) > 0 and report['split'] == 'val'                 # the validation photos, and the held-out combinations of every photo
    assert report['content']['ssim_source'] is not None and report['routes']['mean_overlap'] is not None and 0 < report['routes']['bank_use'] <= 1
    assert report['controllability']['pairs'] > 0 and report['identity_gate']['pairs'] >= 1
    assert report['identity_gate']['vae_roundtrip_psnr'] > 0 and report['seconds_per_picture'] > 0
    assert report['color']['de00_unedited'] is not None
    assert report['composition']['held_out_samples'] == sum(T.is_held_out(T.Program.from_dict(r['program'])) for r in wanted)


def test_held_out_combinations_are_never_trained_on_and_are_evaluated(run, tmp_path):
    _, records, _ = DS.read(run['dataset'])
    held = [r for r in records if T.is_held_out(T.Program.from_dict(r['program']))]
    assert held                                                                          # the dataset has some: blends of some pairs of presets, some presets with an operation
    stream = stream_of(run)
    assert not any(T.is_held_out(T.Program.from_dict(r['program'])) for r in stream.train)
    assert {json.dumps(r, sort_keys=True) for r in held if r['split'] == 'val'} <= {json.dumps(r, sort_keys=True) for r in stream.val}
    stream.close()
    imgtrain.main(['--config', CONFIG, '--evaluate', str(run['out'] / 'last.pt'), '--dataset', str(run['dataset']), '--out', str(tmp_path), '--device', 'cpu',
                   '--steps-sampler', '1', '--limit', '6'])
    assert json.loads((tmp_path / 'report.json').read_text())['samples'] == 6                      # --limit spreads a few over the records


def test_evaluate_on_the_train_split_edits_the_records_that_training_meets(run, tmp_path):
    imgtrain.main(['--config', CONFIG, '--evaluate', str(run['out'] / 'last.pt'), '--dataset', str(run['dataset']), '--out', str(tmp_path), '--device', 'cpu',
                   '--steps-sampler', '1', '--split', 'train', '--limit', '4'])
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['split'] == 'train' and report['samples'] == 4 and report['composition']['held_out_samples'] == 0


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
    imgtrain.main(['--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(out), '--device', 'cuda',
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
    imgtrain.main(['--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(again), '--device', 'cuda',
                   '--optim', 'adamwqat', '--steps', '2', '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '2', '--init', str(out / 'last.pt')])
    with pytest.raises(ValueError, match='NVFP4'):
        imgtrain.main(['--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'plain'), '--device', 'cuda',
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


def test_validation_split_is_decided_by_the_bytes_of_the_photo(tmp_path):
    rng = np.random.default_rng(5)
    (tmp_path / 'a').mkdir(), (tmp_path / 'b').mkdir()
    paths = []
    for i in range(40):
        path = tmp_path / 'a' / f'p{i}.png'
        Image.fromarray((rng.random((8, 8, 3)) * 255).astype(np.uint8)).save(path)
        paths.append(path)
    splits = [ID.split_of_hash(ID.sha256_file(path), 0.5) for path in paths]
    assert set(splits) == {'train', 'val'}                                                                              # different pictures fall on both sides
    for path, split in zip(paths, splits):
        copy = tmp_path / 'b' / f'other_name_{path.stem}.png'
        copy.write_bytes(path.read_bytes())
        assert ID.split_of_hash(ID.sha256_file(copy), 0.5) == split                                                    # the same bytes under another name and folder: the same split


def test_base_stage_is_the_source_as_the_target(tmp_path, run):
    DS.build(run['photos'], tmp_path / 'base', stage='base', validation_fraction=0.0, log=lambda line: None)
    header, records, _ = DS.read(tmp_path / 'base')
    assert header['stage'] == 'base' and len(records) == 14
    for record in records:
        assert T.Program.from_dict(record['program']).identity and all(p['not'] == '' and p['note'] == '' for p in record['prompts'])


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
    imgtrain.main(['--config', str(config), '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'run'), '--device', 'cpu',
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
            imgtrain.main(['--config', str(config), '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / f"r{len(mix)}"), '--device', 'cpu',
                           '--steps', '2', '--warmup', '1'])
    data = yaml.safe_load(open(CONFIG))
    data['effort'] = {'default': 'thin', 'levels': {'thin': {'outer': 1, 'inner': 1}}}
    data['train']['effort_mix'] = {'thin': 1}
    config = tmp_path / 'thin.yaml'
    config.write_text(yaml.safe_dump(data))
    imgtrain.main(['--config', str(config), '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'thin'), '--device', 'cpu',
                   '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2'])         # one pass of one iteration: the routes of the rest are zeros
    lines = [json.loads(l) for l in (tmp_path / 'thin' / 'history.jsonl').read_text().splitlines()]
    assert lines[-1]['event'] == 'finished' and all(np.isfinite(l['loss']) for l in lines if l['event'] == 'train')
    with pytest.raises(ValueError, match='effort_mix'):
        data['train']['effort_mix'] = {'thin': -1}
        load_config(data) and __import__('model').train_section(data)
