"""The YAML of v0id-img: every shipped config loads, builds and takes a training step; the loader says which key is wrong."""
import glob
import re
from pathlib import Path

import pytest
import torch
import yaml

from model import build_model, config_from_dict, config_to_dict, load_config, train_section
from model.config import ImgConfig, head_sizes
from training import imgprompt as P
from .conftest import ROOT

CONFIGS = sorted(glob.glob(str(ROOT / 'configs' / '*.yaml')))
TEST = ROOT / 'configs/v0id-img-test.yaml'


def raw():
    return yaml.safe_load(TEST.read_text())


def name(path):
    return Path(path).stem


@pytest.mark.parametrize('path', CONFIGS, ids=name)
def test_config_loads_round_trips_and_has_a_train_section(path):
    cfg = load_config(path)
    assert isinstance(cfg, ImgConfig) and cfg.name == name(path)
    assert config_from_dict(config_to_dict(cfg)) == cfg
    section = train_section(path)
    assert section['crop'][0] % 16 == 0 and section['optim'] in ('adamw', 'muon', 'adamwqat') and 0 <= section['warmup'] < section['steps']


MILLIONS = {'v0id-img-test': 4, 'v0id-img-ref': 143, 'v0id-img-140m-a32m': 139, 'v0id-img-270m-a57m': 265, 'v0id-img-550m-a100m': 549, 'v0id-img-1b1-a160m': 1115,
            'v0id-img-2b7-a250m': 2747}                                                 # parameters with D = 1152 (docs/config.md)
ACTIVE = {'v0id-img-140m-a32m': 32, 'v0id-img-270m-a57m': 57, 'v0id-img-550m-a100m': 101, 'v0id-img-1b1-a160m': 160, 'v0id-img-2b7-a250m': 254}      # millions met by a token in an iteration
SMALL = 130                                                                    # the configs up to this many millions take a step here; the others are built on the meta device


def test_every_shipped_config_has_a_documented_size():
    assert set(MILLIONS) == {name(path) for path in CONFIGS}


@pytest.mark.parametrize('path', CONFIGS, ids=name)
def test_config_builds_with_the_documented_size(path):
    from model.budget import build_meta
    assert round(build_meta(load_config(path, vocab_size=16384)).parameter_count() / 1e6) == MILLIONS[name(path)]


@pytest.mark.parametrize('path', [p for p in CONFIGS if name(p) in ACTIVE], ids=name)
def test_the_tiers_have_the_documented_active_parameters_and_fit_the_kernels(path):
    from model.budget import active_parameters, build_meta
    cfg = load_config(path, vocab_size=16384)
    model = build_meta(cfg)
    assert round(active_parameters(model, cfg) / 1e6) == ACTIVE[name(path)]
    for block in cfg.blocks:
        for width in (cfg.dim, block.ffn.hidden, block.shared.hidden, block.ssm.rank, block.ssm.state):
            assert width % 4 == 0                                                                     # the kernels load 16 bytes at a time
        assert block.ffn.experts <= 256 and block.ffn.top_k <= 16 and block.ssm.state <= 16


@pytest.mark.parametrize('path', [p for p in CONFIGS if name(p) != 'v0id-img-test'], ids=name)
def test_every_block_of_a_shipped_config_runs_on_the_nvfp4_gemms(path):
    import bench
    cfg = load_config(path, vocab_size=16384)
    assert bench.not_nvfp4(cfg) == []                                                               # the input of every GEMM is a multiple of 64
    assert not cfg.vbank or cfg.vbank.row_dim in (8, 16, 32, 64, 128)                              # and the visual bank is read by the generated call of a block


@pytest.mark.parametrize('path', [p for p in CONFIGS if MILLIONS.get(name(p), 1e9) <= SMALL], ids=name)
def test_a_small_config_takes_a_training_step(path):
    cfg = load_config(path)
    if cfg.radio.dim is None:
        cfg = load_config(path, radio={'name': 'x', 'dim': 24})
    model = build_model(cfg).train()
    b, n = 2, 16
    ids = torch.randint(100, cfg.vocab_size, (b, cfg.prompt.length))
    prefix = model.encode_prompt(ids, torch.randn(b, P.VECTOR_DIM))
    grams = torch.randint(0, 1 << 62, (b, cfg.vbank.grams)) if cfg.vbank is not None else None
    out = model(torch.randn(b, n, cfg.vae.token_channels), torch.randn(b, n, cfg.vae.token_channels), torch.randn(b, n, cfg.radio.dim),
                torch.rand(b), prefix, (4, 4), slots=torch.randint(0, sum(head_sizes(cfg.bank)), (b, 20)), vgrams=grams)
    sum(v.square().mean() for _, v in out.velocities).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if cfg.vbank is not None:                                                                         # the blocks that read the visual bank have learned to read it
        assert all(b.vreader.value_proj.weight.grad is not None for b in model.blocks if b.vreader is not None)


def test_the_big_configs_build_with_the_documented_sizes():
    ref = build_model(ROOT / 'configs/v0id-img-ref.yaml', radio_dim=1152)
    assert round(ref.parameter_count() / 1e6) == 143 and len(ref.blocks) == 6
    kinds = [type(b.moe.experts[0]).__name__ for b in ref.blocks]
    assert kinds == ['SwiGLUExpert', 'SwiGLUExpert', 'SwiMGLUExpert', 'SwiMGLUExpert', 'SwiGLUExpert', 'SwiGLUExpert']
    assert [b.attn is not None for b in ref.blocks] == [False, False, True, False, False, True]
    assert [b.dw_in.dilation[0] for b in ref.blocks] == [1, 2, 4, 1, 2, 4]
    assert ref.modulator.sets == 7 and ref.blocks[0].delta.shape == (7, 3, 768)             # 7 sets of (shift, scale, gate): 21 d
    assert round(build_model(ROOT / 'configs/v0id-img-140m-a32m.yaml', radio_dim=1152).parameter_count() / 1e6) == 139


def test_radio_dimension_comes_from_the_model_when_the_config_says_null():
    with pytest.raises(ValueError, match='radio.dim is null'):
        build_model(ROOT / 'configs/v0id-img-ref.yaml')


def test_the_loader_takes_a_path_a_dict_a_yaml_text_and_a_config():
    cfg = load_config(raw())
    assert isinstance(cfg, ImgConfig) and isinstance(load_config(TEST), ImgConfig) and isinstance(load_config(TEST.read_text()), ImgConfig)
    assert load_config(cfg) is cfg or load_config(cfg).name == cfg.name
    with pytest.raises(ValueError, match='unknown arch'):
        load_config(dict(raw(), arch='v0id'))


def mutate(path, value):
    data = raw()
    node = data
    keys = path.split('.')
    for key in keys[:-1]:
        node = node[int(key)] if key.isdigit() else node[key]
    last = keys[-1]
    if value == 'DELETE':
        del node[int(last) if last.isdigit() else last]
    else:
        node[int(last) if last.isdigit() else last] = value
    return data


BAD = [
    ('dimm', 1, 'unknown keys'),
    ('blocks.0.attnn', {}, "blocks[0]: unknown keys"),
    ('blocks.0.ffn.expertz', 3, 'blocks[0].ffn: unknown keys'),
    ('blocks', 'DELETE', 'non-empty blocks'),
    ('blocks.0.ffn', 'DELETE', 'blocks[0]: ffn is required'),
    ('blocks.0.ffn.kind', 'gelu', 'swiglu or swimglu'),
    ('blocks.0.ffn.top_k', 99, 'top_k must be in'),
    ('blocks.0.ffn.min_new', 3, 'min_new must be in [1, top_k]'),
    ('blocks.0.ffn.experts', 1, 'top_k must be in'),
    ('blocks.1.ffn.experts', 2, 'experts must be at least top_k + min_new'),
    ('blocks.0.attn.head_dim', 64, 'must equal sum(rope.axes_dims)'),
    ('blocks.0.attn.kv_heads', 3, 'kv_heads must divide'),
    ('blocks.0.ssm.rank', 999, 'rank must not exceed dim'),
    ('blocks.0.loops', 0, 'must be a positive integer'),
    ('blocks.0.loops', {'train': 2, 'inferr': 1}, 'unknown keys'),
    ('blocks.0.memory', 'yes', 'memory must be true or false'),
    ('bank', None, 'memory needs a bank'),
    ('bank.table', 1, 'at least 2'),
    ('bank.orders', [], 'orders'),
    ('dim', 130, 'multiple of 8'),
    ('embedding_dim', 4096, 'must not exceed dim'),
    ('rope.axes_dims', [8, 8, 8], 'four even integers'),
    ('prompt.fields.edit', 0, 'edit'),
    ('prompt.fields.nope', 4, 'unknown keys'),
    ('prompt.stats.continuous', -1, 'non-negative'),
    ('text_layers.kv_heads', 3, 'kv_heads must divide'),
    ('flow.sigma.dist', 'uniform', 'logit_normal'),
    ('flow.noise', {'beta': -1.0}, 'flow.noise.beta'),
    ('flow.noise', {'power': 1.0}, 'unknown keys'),
    ('arch', 'v0id', None),
]


@pytest.mark.parametrize('path,value,message', BAD, ids=[b[0] + '=' + str(b[1])[:12] for b in BAD])
def test_the_loader_names_the_wrong_key(path, value, message):
    data = mutate(path, value)
    if path == 'arch':
        with pytest.raises(Exception):
            load_config(data)
        return
    with pytest.raises(ValueError, match=re.escape(message)):
        load_config(data)


def test_ssm_needs_a_loop_and_a_missing_optional_part_is_fine():
    data = raw()
    data['blocks'][0]['loops'] = 1
    with pytest.raises(ValueError, match='ssm needs loops >= 2'):
        load_config(data)
    data['blocks'][0]['ssm'] = None
    data['bank'] = None
    for block in data['blocks']:
        block['memory'] = False
    cfg = load_config(data)
    model = build_model(cfg)
    assert model.bank is None and model.blocks[0].ssm is None and model.blocks[0].reader is None


def test_loops_accept_a_number_or_train_and_infer():
    data = raw()
    data['loops'] = 3
    cfg = load_config(data)
    assert (cfg.loops.train, cfg.loops.infer) == (3, 3)
    data['loops'] = {'train': 2}
    assert load_config(data).loops.infer == 2
    data['loops'] = {'train': 2, 'infer': 6}
    assert load_config(data).loops.infer == 6


def test_a_disabled_path_is_not_built():
    data = raw()
    data['radio'] = None
    data['prompt']['stats'] = {'tokens': False, 'continuous': 0}
    cfg = load_config(data)
    model = build_model(cfg)
    assert model.radio_in is None and model.stat_proj is None and model.stat_head is None and cfg.prompt.length == cfg.prompt.text_len
    ids = torch.randint(100, cfg.vocab_size, (1, cfg.prompt.length))
    prefix = model.encode_prompt(ids)
    out = model(torch.randn(1, 16, 16), torch.randn(1, 16, 16), None, torch.rand(1), prefix, (4, 4))
    assert out.velocities[-1][1].shape == (1, 16, 16)


def test_train_section_checks_its_keys():
    data = raw()
    data['train']['stpes'] = 3
    with pytest.raises(ValueError, match='train: unknown keys'):
        train_section(data)
    data = raw()
    data['train']['loss'] = {'color': {'labb': 1}}
    with pytest.raises(ValueError, match='train.loss.color: unknown keys'):
        train_section(data)
    for key, value, message in (('optim', 'sgd', 'optim'), ('stage', 'x', 'stage'), ('crop', [30, 64], 'multiple of 16'), ('warmup', 99, 'warmup'),
                                ('checkpoint', 'yes', 'checkpoint')):
        data = raw()
        data['train'][key] = value
        with pytest.raises(ValueError, match=message):
            train_section(data)
    assert train_section(raw())['loss']['color']['crop_tokens'] == 16                   # missing keys take their defaults


def test_train_section_names_the_models_the_dataset_and_the_run(tmp_path):
    from training import imgtrain
    paths = {'vae': 'data/models/FLUX.2-klein-4B', 'radio': 'data/models/C-RADIOv4-SO400M', 'trust_remote_code': True, 'dataset': 'runs/c/dataset', 'tokenizer': 'runs/c/tok.json',
             'out': 'runs/c/run'}
    assert all(train_section(raw())[key] in (None, False) for key in paths)                  # nothing is named unless the YAML says so
    for key, value in (('vae', 3), ('radio', ''), ('out', ['a']), ('trust_remote_code', 'yes')):
        data = raw()
        data['train'][key] = value
        with pytest.raises(ValueError, match=f'train.{key}'):
            train_section(data)
    data = raw()
    data['train'].update(paths)
    config = tmp_path / 'named.yaml'
    config.write_text(yaml.safe_dump(data))
    args = imgtrain.parse_args(['--config', str(config)])
    assert (str(args.vae), str(args.radio), args.trust_remote_code, str(args.dataset), str(args.tokenizer), str(args.out)) == \
        (paths['vae'], paths['radio'], True, paths['dataset'], paths['tokenizer'], paths['out'])
    args = imgtrain.parse_args(['--config', str(config), '--vae', 'other', '--dataset', 'elsewhere', '--out', 'here', '--no-trust-remote-code'])         # a flag wins
    assert (str(args.vae), str(args.dataset), str(args.out), args.trust_remote_code, str(args.radio)) == ('other', 'elsewhere', 'here', False, paths['radio'])
    args = imgtrain.parse_args(['--config', str(config), '--evaluate', 'x.pt', '--out', 'report'])                             # --evaluate reads the dataset that is named
    assert str(args.dataset) == paths['dataset'] and str(args.out) == 'report'
    args = imgtrain.parse_args(['--config', str(config), '--build-tokenizer'])
    assert str(args.tokenizer) == paths['tokenizer'] and args.out is None                                                      # `out` names the run folder of training only
    with pytest.raises(SystemExit):
        imgtrain.parse_args(['--config', str(config), '--evaluate', 'x.pt'])                                                   # --evaluate needs its own --out for the report
    bare = tmp_path / 'bare.yaml'
    bare.write_text(yaml.safe_dump(raw()))
    with pytest.raises(SystemExit) as refusal:
        imgtrain.parse_args(['--config', str(bare), '--tokenizer', 'tok.json'])                                                # training needs a dataset, and says how to make one
    assert refusal.value.code == 2


def test_a_path_to_a_model_that_is_not_there_says_how_to_get_it_and_a_hub_id_is_left_alone(tmp_path):
    from training.imgcodec import check_source
    for source, item in (('data/models/nope', 'vae'), (str(tmp_path / 'missing'), 'radio'), ('vae', 'vae')):
        with pytest.raises(FileNotFoundError, match=f'fetch.py {item}'):
            check_source(source, item)
    assert check_source(None, 'vae') is None and check_source('nvidia/C-RADIOv4-SO400M', 'radio') == 'nvidia/C-RADIOv4-SO400M'
    assert check_source(str(tmp_path), 'vae') == str(tmp_path)


def test_the_efforts_are_presets_of_the_loops():
    cfg = load_config(ROOT / 'configs/v0id-img-test.yaml')
    levels = {name: (level.outer, level.inner) for name, level in cfg.effort_levels.items()}
    assert levels == {'low': (1, None), 'medium': (None, None), 'high': (4, 5), 'xhigh': (5, 6)} and cfg.effort.default == 'medium'      # loops 3 (infer), blocks 3 and 4
    data = config_to_dict(cfg)
    data['effort'] = {'default': 'fast', 'levels': {'fast': {'outer': 1, 'inner': 2}, 'slow': {'outer': 6}}}
    custom = load_config(data)
    assert {n: (l.outer, l.inner) for n, l in custom.effort_levels.items()} == {'fast': (1, 2), 'slow': (6, None)}
    assert load_config(config_to_dict(custom)).effort_levels['slow'].outer == 6                        # what a checkpoint stores loads again


@pytest.mark.parametrize('effort,message', [
    ({'default': 'ultra'}, 'effort.default'), ({'levels': {'a': {'outer': 0}}, 'default': 'a'}, 'effort.levels.a.outer'),
    ({'levels': {}}, 'non-empty'), ({'levels': {'a': {'depth': 2}}, 'default': 'a'}, 'unknown keys'), ({'speed': 1}, 'unknown keys'),
])
def test_a_wrong_effort_names_the_key(effort, message):
    data = config_to_dict(load_config(ROOT / 'configs/v0id-img-test.yaml'))
    data['effort'] = effort
    with pytest.raises(ValueError, match=message):
        load_config(data)
