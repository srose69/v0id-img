"""Train v0id-img, the editor of pictures by a text command: ``python train.py --config configs/X.yaml ...`` (train.py is the entry of this module). One mode flag chooses what to do; without one it trains:

  python train.py --config C.yaml --build-tokenizer --tokenizer DIR/tokenizer.json        the vocabulary (with the special tokens of the prompt)
  python train.py --config C.yaml --make-dataset PHOTOS --out DATASET [--presets DIR ...]   the dataset: DATASET/dataset.jsonl and the photos in DATASET/data/ (training/imgdataset.py)
  python train.py --config C.yaml --dataset DATASET --tokenizer T [--init CKPT]             train from a dataset: the pairs are made from a pool in memory that slides over the records
  python train.py --config C.yaml --evaluate RUN/best.pt --dataset DATASET --out REPORT     colour, content, identity gate, commands, composition, routes (on the validation photos of the dataset)
  python train.py --config C.yaml --capture-donor DONOR_DIR --images PHOTOS --out donor.pt  the experts of a DSMoE donor and the tokens they got (training/imgcapture.py)
  python train.py --config C.yaml --init-donor donor.pt --tokenizer T --out init.pt         experts from a SwiGLU donor (model/donor.py)

The model and the training settings come from one YAML; the `train:` section supplies the defaults of the flags and a flag wins. Stage ``base``:
the source is the target and the command says there is nothing to do (any photos); stage ``sft``: pairs made by the teacher (training/imgteacher.py).
A run folder holds train.log, history.jsonl, config.json, args.json, tokenizer.json, metrics.json, best.pt and last.pt (the best validation flow loss
and the latest state with the optimizer).
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn

from model import build_model, config_to_dict, load_config, train_section
from . import data as D
from . import imgdata as ID
from . import imgdataset as DS
from . import imgflow as FL
from . import imgprompt as P
from . import imgsft as SFT
from . import imgteacher as T
from .imgcodec import make_codec, make_radio
from .imgswap import Turn
from .imgloss import compute_losses
from .imgrun import FORMAT, load_weights, qat_include, save_checkpoint
from .logging import RunLogger
from .optim import build_optimizer

FLAGS = (('stage', str), ('optim', str), ('steps', int), ('warmup', int), ('batch_size', int), ('grad_accum', int), ('lr', float), ('muon_lr', float),
         ('weight_decay', float), ('clip', float), ('checkpoint', str), ('kernels', bool), ('validation_fraction', float), ('eval_every', int), ('eval_examples', int),
         ('patience', int), ('log_every', int), ('seed', int), ('pool', int), ('rotate', int), ('workers', int), ('pool_cache', bool), ('random_crop', bool),
         ('source_jitter', float), ('prompt_noise', float), ('park_encoders', bool))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group()
    what.add_argument('--make-dataset', type=Path, metavar='PHOTOS', help='write the dataset to the folder --out: dataset.jsonl (per photo its hash, the programs and their prompts; the presets by their hashes) and the photos in data/; '
                                                                       '--validation-fraction of the photos, chosen by their hash, are validation')
    what.add_argument('--build-tokenizer', action='store_true', help='train the vocabulary and write it to --tokenizer')
    what.add_argument('--evaluate', type=Path, metavar='CKPT', help='measure a checkpoint on the validation photos of --dataset; the report goes to --out')
    what.add_argument('--init-donor', type=Path, metavar='DONOR.pt', help='write a checkpoint whose experts come from a donor (to --out)')
    what.add_argument('--capture-donor', type=Path, metavar='DONOR_DIR', help='write the donor file of --init-donor (to --out): a DSMoE donor run over --images')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, help='tokenizer.json')
    p.add_argument('--out', type=Path, help='the run folder (default runs/img-STAGE-NAME-TIME); a report folder or a checkpoint for the other modes')
    p.add_argument('--init', type=Path, help='start from the weights of a checkpoint (a fresh optimizer)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--vae', help='a hub id or a folder of the FLUX.2 VAE (ignored by the toy codec)')
    p.add_argument('--radio', help='a hub id or a folder of C-RADIO (default nvidia/C-RADIOv4-SO400M; ignored by the toy extractor)')
    p.add_argument('--trust-remote-code', action=argparse.BooleanOptionalAction, help='C-RADIO runs the code of its repository: allow it')
    p.add_argument('--log-json', action='store_true')
    p.add_argument('--dataset', type=Path, help='the dataset of --make-dataset (its folder or its dataset.jsonl): train from it (the pairs are made from a pool in memory), evaluate on its validation photos, or, with --build-tokenizer, add its prompts to the corpus')
    p.add_argument('--presets', type=Path, nargs='+', metavar='DIR', help='folders of presets (<preset>_<backend>_phrases.txt, with _ops.txt for the lab backend and _command.txt for a program; docs/guide.md): '
                                                                          '--make-dataset and --build-tokenizer use them (default: presets/); a dataset keeps its presets, so --dataset needs no folder')
    p.add_argument('--min-side', type=int, default=0, help='--make-dataset: leave out the photos whose shorter side is under this many pixels (288 is the height of the crop)')
    for name, kind in FLAGS:
        if kind is bool:
            p.add_argument('--' + name.replace('_', '-'), action=argparse.BooleanOptionalAction)
        else:
            p.add_argument('--' + name.replace('_', '-'), type=kind)
    p.add_argument('--crop', type=int, nargs=2, metavar=('W', 'H'), help='the training crop in pixels, multiples of 16')
    p.add_argument('--qat-scale', choices=('ue5m3', 'e4m3'))
    p.add_argument('--qat-grad', choices=('e5m2', 'e4m3'), help='the gradients of the NVFP4 weights in FP8 (a byte per value) instead of float32 until the step; adamwqat only')
    p.add_argument('--noise-beta', type=float, help='flow.noise.beta of the model for this run: the start noise of the flow has the amplitude spectrum f^-beta over the latents (0 white, 0.75 or 1 coloured); it goes into the checkpoint')
    p.add_argument('--anchor-weight', type=float, help='train.loss.anchor.weight: the flow loss of a token is multiplied by 1 + weight W, W the density of the anchors of the target on it (0: off)')
    p.add_argument('--anchor-color', type=float, help='train.loss.anchor.color: the coefficient of the colour error of the decoded window at the anchors of the target (0: off)')
    p.add_argument('--anchor-position', type=float, help='train.loss.anchor.position: the coefficient of the term that holds the detail of the target at its place in the decoded window (0: off)')
    p.add_argument('--qat-backward-chunk', type=lambda text: text if text == 'auto' else int(text), metavar='ROWS|auto',
                   help='the backward of an NVFP4 layer makes at most this many rows of its float32 weight and gradient at a time (mlops-optimizers 0.4); adamwqat only')
    make = p.add_argument_group('--make-dataset')
    make.add_argument('--per-source', type=int, default=4, help='sft: programs per photo (the identity is one of them)')
    make.add_argument('--captions', type=Path, help='JSON {file name: description of the scene} for the field `scene`')
    p.add_argument('--limit', type=int, help='--evaluate: the most pictures to edit; --capture-donor: the most photos to run')
    tok = p.add_argument_group('--build-tokenizer')
    tok.add_argument('--texts', type=Path, nargs='*', help='more lines for the vocabulary')
    tok.add_argument('--vocab-size', type=int)
    tok.add_argument('--synthetic', type=int, default=2000, help='programs of the teacher rendered into the corpus')
    ev = p.add_argument_group('--evaluate')
    ev.add_argument('--split', choices=('val', 'train'), default='val', help='val: the records of the validation photos and the held-out combinations of every photo; train: the records that training meets')
    ev.add_argument('--steps-sampler', type=int, help='steps of the sampler (default: flow.steps)')
    ev.add_argument('--outer', type=int, help='iterations of the outer loop (default: the config)')
    ev.add_argument('--inner', type=int, help='iterations of the inner loop of every block (default: the config)')
    p.add_argument('--radio-dim', type=int, help='--init-donor: D of C-RADIO when the config says radio.dim: null')
    cap = p.add_argument_group('--capture-donor')
    cap.add_argument('--images', type=Path, help='the pictures the donor is run on (a folder, searched recursively)')
    cap.add_argument('--sd-vae', type=Path, default=Path('data/models/sd-vae-ft-mse'), help='the VAE the donor was trained with (python fetch.py sd-vae)')
    cap.add_argument('--donor-code', type=Path, default=Path('data/models/EfficientMoE'), help='the checkout of yhlleo/EfficientMoE (python fetch.py donor-code)')
    cap.add_argument('--blocks', help='the blocks the MoE layers of the donor go to, 0-based and in order, e.g. 0,2,4,5,7 (default: spread over the depth of the model)')
    cap.add_argument('--noise', type=int, default=8, help='noise levels per picture')
    cap.add_argument('--per-expert', type=int, default=4000, help='the most rows kept for a routed expert (the shared one keeps four times as many)')
    section = train_section(p.parse_known_args(argv)[0].config)
    p.set_defaults(**{key: section[key] for key, _ in FLAGS}, qat_scale=section['qat_scale'], qat_grad=section['qat_grad'], qat_backward_chunk=section['qat_backward_chunk'], crop=section['crop'], trust_remote_code=section['trust_remote_code'],
                   **{key: section[key] for key in ('vae', 'radio', 'tokenizer', 'dataset', 'presets') if section[key] is not None})
    args = p.parse_args(argv)
    args.section = section
    if isinstance(args.presets, str):
        args.presets = [Path(args.presets)]                                                 # train.presets is a folder or a list of them
    elif args.presets and not isinstance(args.presets[0], Path):
        args.presets = [Path(folder) for folder in args.presets]
    if args.out is None and not (args.make_dataset or args.build_tokenizer or args.evaluate or args.init_donor or args.capture_donor):
        args.out = Path(section['out']) if section['out'] is not None else None            # the run folder; in the other modes --out is a file or a report, which a section does not name
    if min(args.steps, args.batch_size, args.grad_accum, args.eval_every, args.log_every, args.pool, args.rotate, args.workers) < 1 or not 0 <= args.warmup < args.steps \
            or args.patience < 0 or args.eval_examples < 0:
        p.error('invalid training settings; require 0 <= warmup < steps and positive sizes')
    if args.noise_beta is not None and not 0 <= args.noise_beta <= 3:
        p.error('--noise-beta must be in [0, 3]')
    if any(v < 0 for v in (args.anchor_weight, args.anchor_color, args.anchor_position) if v is not None):
        p.error('--anchor-weight, --anchor-color and --anchor-position must not be negative')
    args.mode = 'make-dataset' if args.make_dataset else 'build-tokenizer' if args.build_tokenizer else \
        'evaluate' if args.evaluate else 'init-donor' if args.init_donor else 'capture-donor' if args.capture_donor else 'train'
    need = {'make-dataset': ('out',), 'build-tokenizer': ('tokenizer',), 'evaluate': ('dataset', 'out'), 'init-donor': ('tokenizer', 'out'),
            'capture-donor': ('images', 'out'), 'train': ('dataset', 'tokenizer')}[args.mode]
    missing = [name for name in need if getattr(args, name) is None]
    if missing:
        p.error(f'--{args.mode} needs ' + ', '.join('--' + m for m in missing) + (' (make one: --make-dataset PHOTOS --out DATASET)' if 'dataset' in missing else ''))
    return args


def settings(args):
    """The ``train:`` section with the flags on top (the nested loss and empty_rate come from the section)."""
    section = dict(args.section)
    for name, _ in FLAGS:
        section[name] = getattr(args, name)
    section['crop'], section['qat_scale'], section['qat_grad'], section['qat_backward_chunk'] = list(args.crop), args.qat_scale, args.qat_grad, args.qat_backward_chunk
    given = {key: value for key, value in (('weight', args.anchor_weight), ('color', args.anchor_color), ('position', args.anchor_position)) if value is not None}
    if given:
        section['loss'] = {**section['loss'], 'anchor': {**section['loss']['anchor'], **given}}
    return section


# ------------------------------------------------------------------------------------------------------------------ the data side
def synthesize_texts(count, seed):
    """The commands of the teacher in both languages: the corpus the vocabulary is trained on (with the lines of ``--texts``)."""
    rng = np.random.default_rng(seed)
    texts = []
    for _ in range(count):
        program = T.random_program(rng, exclude_rate=0.5, strength_rate=0.5)
        for lang in T.LANGS:
            texts.extend(v for v in T.render(program, lang, int(rng.integers(0, 2))).values() if v)
    return texts


def dataset_texts(path):
    """Every text the prompts of a dataset say: the vocabulary is trained on them, so the words of the presets are not spelled out letter by letter."""
    _, records, _ = DS.read(path)
    fields = [(key, text) for record in records for prompt in record['prompts'] for key, text in prompt.items() if text and key != 'lang']
    texts = sorted({text for _, text in fields})
    rng = np.random.default_rng(0)                                                    # the vocabulary meets the ways a command is typed (``say_differently``) as well
    commands = sorted({(p.get('lang', 'en'), p['edit']) for r in records for p in r['prompts']})
    return texts + [T.say_differently(text, rng, lang) for lang, text in commands for _ in range(2)]


def build_tokenizer(args, cfg):
    texts = synthesize_texts(args.synthetic, args.seed)
    for path in args.texts or []:
        texts.extend(line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    if args.dataset:
        texts.extend(dataset_texts(args.dataset))
    tokenizer = D.train_tokenizer(texts, args.vocab_size or cfg.vocab_size)
    args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.tokenizer))
    print(f'{args.tokenizer}: {tokenizer.get_vocab_size()} tokens from {len(texts)} texts')


def make_dataset(args, cfg, section):
    """The dataset (training/imgdataset.py): per photo its hash, the programs of the teacher and their prompts, and the photos in ``--out/data/``; the pictures of a pair are made when training needs them."""
    captions = json.loads(args.captions.read_text(encoding='utf-8')) if args.captions else None
    DS.build(args.make_dataset, args.out, presets=args.presets, stage=section['stage'], per_source=args.per_source, seed=section['seed'], empty_rate=section['empty_rate'],
             captions=captions, min_side=args.min_side, validation_fraction=section['validation_fraction'])


# ------------------------------------------------------------------------------------------------------------------ training
def learning_rate_factor(step, steps, warmup):
    if warmup and step <= warmup:
        return step / warmup
    progress = min(1., (step - warmup) / max(1, steps - warmup))
    return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def effort_picker(cfg, section, seed):
    """``train.effort_mix`` -> a function that draws (outer, inner) for a step of training: the loops of an effort level chosen by its share, a level's null meaning
    what inference runs (as everywhere else); None, None (the trained loops) without a mix. The model then learns to work with every number of iterations it will be
    asked for."""
    mix = section['effort_mix']
    if not mix:
        return lambda: (None, None)
    levels = cfg.effort_levels
    unknown = sorted(set(mix) - set(levels))
    if unknown:
        raise ValueError(f'train.effort_mix: {unknown} are not efforts of the model {list(levels)}')
    rng = random.Random(seed)
    names = list(mix)
    shares = [mix[name] for name in names]
    return lambda: (lambda level: (level.outer or cfg.loops.infer, level.inner or 'infer'))(levels[rng.choices(names, shares)[0]])


def sample_loss(model, codec, batch, cfg, section, grid, generator=None, loops=(None, None)):
    """One flow-matching draw of sigma and noise for every item of the batch: the total loss and its terms. loops: (outer, inner) iterations of the trunk."""
    z_y, device = batch['z_y'], batch['z_y'].device
    sigma = FL.sample_sigma(z_y.shape[0], cfg.flow.sigma, device=device, generator=generator)
    noisy, target = FL.make_noisy(z_y, sigma, FL.make_noise(z_y.shape, grid, cfg, device=device, generator=generator))
    prefix = model.encode_prompt(batch['ids'], batch['stat_vec'])
    out = model(noisy, batch['z_x'], batch.get('f_x'), sigma, prefix, grid, slots=batch['slots'], outer=loops[0], inner=loops[1], vgrams=batch.get('vgrams'))
    valid = torch.from_numpy(P.valid_text_mask(batch['ids'].cpu().numpy(), cfg.prompt)).to(device)[:, :cfg.prompt.text_len]
    pooled = model.pooled_text(prefix, valid)
    return compute_losses(model, codec, out, noisy, sigma, target, grid, prefix, pooled, batch['y_img'], batch['y_stats'], section['loss'],
                          checkpoint_decode=section['checkpoint'] == 'block')


@torch.inference_mode()
def validate(model, codec, dataset, cfg, section, grid, device, amp, batch_size, limit=0):
    """The terms of the loss on a fixed sample of the validation split (fixed noise): ``fm`` is the monitored one."""
    model.eval()
    indices = list(range(len(dataset)))
    if limit and limit < len(indices):
        indices = indices[::max(1, len(indices) // limit)][:limit]
    generator = torch.Generator(device=device).manual_seed(1234)
    sums, count = {}, 0
    for start in range(0, len(indices), batch_size):
        batch = to_device(ID.collate([dataset[i] for i in indices[start:start + batch_size]]), device)
        with amp():
            _, terms = sample_loss(model, codec, batch, cfg, section, grid, generator)
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + value * len(batch['ids'])
        count += len(batch['ids'])
    model.train()
    return {key: value / count for key, value in sums.items()}


def fit_visual_bank(model, stream, samples):
    """The principal components of the latents of the source of the first ``samples`` training photos of the stream: the codes of the visual bank."""
    latents = stream.latents(samples)
    model.vbank.fit(torch.cat([z.reshape(-1, model.vbank.channels) for z in latents]))


def open_dataset(args, cfg, section, tokenizer, hasher, vhasher, device):
    """The data of a run from a dataset: the codec and C-RADIO that make the pictures of the pool, the stream of batches and the fixed validation set.
    -> codec, meta (stage, grid, radio_dim), stream, validation."""
    park = section['park_encoders'] and device.type == 'cuda'
    codec = make_codec(cfg, args.vae, device, park=park)
    radio = make_radio(cfg, args.trust_remote_code, device, args.radio, park=park)
    turn = Turn() if park else None                                                          # the card goes to the builder of the pool and to the step of training one at a time
    header = DS.read(args.dataset)[0]
    crop = section['crop']
    grid = codec.grid_of(crop[1], crop[0])
    radio_dim = None
    if radio is not None:
        with torch.no_grad():
            radio_dim = radio(torch.zeros(1, 3, 32, 32, device=device)).shape[-1]
    fingerprint = {'vae': str(args.vae), 'vae_name': cfg.vae.name, 'radio': str(args.radio) if radio is not None else None, 'radio_dtype': str(radio.dtype) if radio is not None and hasattr(radio, 'dtype') else None}
    builder = SFT.Builder(cfg, tokenizer, hasher, vhasher, codec, radio, crop, device, empty_scene=section['empty_rate']['scene'], prompt_noise=section['prompt_noise'], turn=turn,
                          fingerprint=fingerprint)
    stream = SFT.SftStream(args.dataset, builder, section['pool'], section['rotate'], section['batch_size'], section['seed'],
                           random_crop=section['random_crop'], source_jitter=section['source_jitter'], workers=section['workers'],
                           cache=pool_cache_root() if section['pool_cache'] else None)
    return codec, {'stage': header['stage'], 'grid': list(grid), 'radio_dim': radio_dim}, stream, stream.validation(section['eval_examples'])


def pool_cache_root():
    """Where the cache of the first pool is kept: ``runs/cache/pools`` of the repository (``V0ID_IMG_POOL_CACHE`` names another folder)."""
    return Path(os.environ.get('V0ID_IMG_POOL_CACHE') or Path(__file__).resolve().parent.parent / 'runs' / 'cache' / 'pools')


VOCAB_TABLES = ('embedding.weight', 'text_ple.token_table.weight')


def remap_vocab(init, tokenizer, model):
    """A checkpoint made with another vocabulary: the rows of its token tables follow the strings of the tokens. A token that the new vocabulary has keeps the row it had; the
    others start as the model made them. The weights that hash the ids of tokens (the banks) are not moved: their slots follow the new ids."""
    old_json = init.get('tokenizer_json')
    if not old_json:
        return
    old, new = Tokenizer.from_str(old_json).get_vocab(), tokenizer.get_vocab()
    if old == new:
        return
    fresh = model.state_dict()
    kept = 0
    for key in VOCAB_TABLES:
        table = init['state'].get(key)
        if table is None or key not in fresh:
            continue
        rows = fresh[key].clone().to(table.dtype)
        for token, index in new.items():
            if token in old and old[token] < len(table):
                rows[index] = table[old[token]]
                kept += 1
        init['state'][key] = rows
    print(f'the vocabulary of the checkpoint ({len(old)} tokens) is not the one of the run ({len(new)}): {kept // max(1, len(VOCAB_TABLES))} rows of the token tables carried over by the token string')


def load_init(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('format') != FORMAT:
        raise ValueError(f"{path}: not a v0id-img checkpoint (format {checkpoint.get('format')!r})")
    return checkpoint


def train(args, cfg, section):
    random.seed(section['seed'])
    torch.manual_seed(section['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cfg = load_config(args.config, vocab_size=tokenizer.get_vocab_size())
    if args.noise_beta is not None:
        cfg.flow.noise.beta = args.noise_beta                                      # a key of the model: config.json and the checkpoint carry it to the sampler
    hasher = P.BankHasher(tokenizer, cfg.bank) if cfg.bank is not None else None
    vhasher = P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None
    codec, meta, train_set, validation = open_dataset(args, cfg, section, tokenizer, hasher, vhasher, device)         # the pairs are made from a pool in memory
    loader = train_set
    section = {**section, 'stage': meta['stage']}                        # the stage of the run is that of the data it trains on
    grid = tuple(meta['grid'])

    output = args.out or Path('runs') / f"img-{section['stage']}-{cfg.name}-{datetime.now():%Y%m%d-%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(output / 'tokenizer.json'))
    (output / 'config.json').write_text(json.dumps(config_to_dict(cfg), indent=1) + '\n')
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'section'}
    (output / 'args.json').write_text(json.dumps(run_args, indent=1) + '\n')
    log = RunLogger(output, args.log_json)

    # ---- model + optimizer
    model = build_model(cfg, radio_dim=meta.get('radio_dim'))
    qat = section['optim'] == 'adamwqat'
    init = load_init(args.init) if args.init else None
    converted = init is not None and any(k.endswith('.nvfp4_data') for k in init['state'])
    if converted and not qat:
        raise ValueError('the init checkpoint holds NVFP4 weights; train it with --optim adamwqat')
    if init is not None:
        remap_vocab(init, tokenizer, model)
        own = model.state_dict()
        odd = sorted(k for k, v in init['state'].items() if k in own and own[k].shape != v.shape)
        if odd:                                                            # a tensor of another shape (a router of an older form) keeps its start
            print(f'--init: {len(odd)} tensors have another shape in the model and are not loaded: {odd[:4]}')
            init['state'] = {k: v for k, v in init['state'].items() if k not in odd}
        load_weights(model, init['state'], device, strict=False)           # converts the model first when the checkpoint is NVFP4
    if model.vbank is not None and not bool(model.vbank.fitted):
        fit_visual_bank(model, train_set, section['vbank_fit'])
    if qat and not converted:
        from .qat import convert_to_qat
        grad = {None: None, 'e5m2': torch.float8_e5m2, 'e4m3': torch.float8_e4m3fn}[section['qat_grad']]
        convert_to_qat(model, device, scale_dtype=section['qat_scale'], include=qat_include, grad_dtype=grad, backward_chunk_rows=section['qat_backward_chunk'])
    model.to(device).train()
    model.set_checkpointing(section['checkpoint'] == 'block')
    if section['kernels'] and device.type == 'cuda':
        model.enable_kernels(inference=False)                  # the weights change at every step: no dense caches of the inference path
    if section['checkpoint'] == 'block':
        codec.enable_checkpointing()                           # the decoder of the colour loss runs backward one block at a time
    optimizer = build_optimizer(model, section['optim'], device, section['lr'], section['weight_decay'], muon_lr=section['muon_lr'])
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    amp = lambda: torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None)
    started = time.monotonic()
    log('start', loss=section['loss'], stage=section['stage'], model=cfg.name, parameters=model.parameter_count(), device=str(device), optimizer=section['optim'], qat=qat,
        steps=section['steps'], batch_size=section['batch_size'], grad_accum=section['grad_accum'], lr=section['lr'], warmup=section['warmup'],
        patience=section['patience'], data={'train': f'{len(train_set)} records of {args.dataset}', 'validation': f'{len(validation)} samples',
              'crop': f"{section['crop'][0]} x {section['crop'][1]} px = {grid[1]} x {grid[0]} tokens of 16 px (width x height)"},
        output=str(output), init=str(args.init) if args.init else None)

    best_loss, best_step, stale, step, samples, seen = None, 0, 0, 0, 0, 0
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def checkpoint(with_optimizer):
        payload = {'format': FORMAT, 'stage': section['stage'], 'config': config_to_dict(cfg), 'state': model.state_dict(), 'step': step, 'best_step': best_step,
                   'best_loss': best_loss, 'seen_samples': seen, 'args': run_args, 'qat': qat, 'tokenizer_json': tokenizer.to_str(),
                   'radio_dim': meta.get('radio_dim'), 'meta': meta, 'train': {k: v for k, v in section.items()}}
        if with_optimizer:
            payload['optimizer'] = optimizer.state_dict()
        return payload

    turn = train_set.builder.turn                                                                          # the card shared with the builder of the pool
    with turn():
        initial = validate(model, codec, validation, cfg, section, grid, device, amp, section['batch_size'], section['eval_examples'])
    best_loss = initial['fm']
    log('validation', step=0, validation=initial, seconds=time.monotonic() - started)
    save_checkpoint(output / 'best.pt', checkpoint(False))

    generator = torch.Generator(device=device).manual_seed(section['seed'])
    pick_loops = effort_picker(cfg, section, section['seed'])
    iterator = iter(loader)
    interval = {'loss': 0.0, 'terms': {}, 'count': 0, 'start': time.monotonic()}
    reason = 'max_steps'
    for step in range(1, section['steps'] + 1):
        factor = learning_rate_factor(step, section['steps'], section['warmup'])
        optimizer.set_lr_factor(factor)
        optimizer.zero_grad()
        for _ in range(section['grad_accum']):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            with turn():
                with amp():
                    loss, terms = sample_loss(model, codec, to_device(batch, device), cfg, section, grid, generator, pick_loops())
                if not torch.isfinite(loss).item():
                    raise FloatingPointError('nonfinite loss')
                (loss / section['grad_accum']).backward()
            n = len(batch['ids'])
            samples += n
            seen += n
            interval['loss'] += float(loss) * n
            interval['count'] += n
            for key, value in terms.items():
                interval['terms'][key] = interval['terms'].get(key, 0.0) + value * n
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), section['clip'], error_if_nonfinite=True)
        optimizer.step()
        model.update_router_bias()
        if step % section['log_every'] == 0 or step == section['steps'] or stop:
            seconds, count = time.monotonic() - interval['start'], interval['count']
            log('train', step=step, epoch=samples / len(train_set), loss=interval['loss'] / count, terms={k: v / count for k, v in interval['terms'].items()},
                lr=section['lr'] * factor, grad_norm=grad_norm.item(), seen_samples=seen, samples_per_second=count / seconds, seconds=time.monotonic() - started,
                peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None)
            interval = {'loss': 0.0, 'terms': {}, 'count': 0, 'start': time.monotonic()}
        if step % section['eval_every'] == 0 or step == section['steps']:
            evaluation_start = time.monotonic()
            with turn():
                metrics = validate(model, codec, validation, cfg, section, grid, device, amp, section['batch_size'], section['eval_examples'])
            improved = metrics['fm'] < best_loss
            stale = 0 if metrics['fm'] < best_loss - .001 else stale + 1
            if improved:
                best_loss, best_step = metrics['fm'], step
                save_checkpoint(output / 'best.pt', checkpoint(False))
            save_checkpoint(output / 'last.pt', checkpoint(True))
            log('validation', step=step, validation=metrics, best_loss=best_loss, best_step=best_step, improved=improved, stale=stale,
                seconds=time.monotonic() - started)
            interval['start'] += time.monotonic() - evaluation_start
            if section['patience'] and stale >= section['patience']:
                reason = 'early_stopping'
                break
        if stop:
            reason = 'signal'
            break
    save_checkpoint(output / 'last.pt', checkpoint(True))
    summary = {'stage': section['stage'], 'reason': reason, 'last_step': step, 'best_step': best_step, 'best_loss': best_loss, 'seen_samples': seen,
               'seconds': time.monotonic() - started}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=1) + '\n')
    log('finished', **summary)
    loader.close()                                             # the thread that makes the entries of the pool


# ------------------------------------------------------------------------------------------------------------------ the other modes
def evaluate_checkpoint(args):
    from .imgmetrics import evaluate, format_report
    report = evaluate(args.evaluate, args.dataset, tuple(args.crop), args.split, args.limit, args.steps_sampler, args.device, args.vae, args.trust_remote_code, args.seed,
                      args.outer, args.inner, args.radio)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=1))
    print(format_report(report))


def init_from_donor(args):
    """The donor file is a torch file ``{'blocks': {block index (0-based): {'donor': {'experts': [(G, U, D), ...], 'shared': (G, U, D)},
    'calibration': {'experts': [tokens or None, ...], 'shared': tokens}}}}`` (model/donor.py); blocks that are not in it keep their initial
    weights. Continue from the checkpoint with ``--init``."""
    from model.donor import init_block
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cfg = load_config(args.config, vocab_size=tokenizer.get_vocab_size())
    model = build_model(cfg, radio_dim=args.radio_dim)
    donor = torch.load(args.init_donor, map_location='cpu', weights_only=False)
    report = {f'block{int(index) + 1}': init_block(model.blocks[int(index)], parts['donor'], parts['calibration']) for index, parts in donor['blocks'].items()}
    save_checkpoint(args.out, {'format': FORMAT, 'stage': 'init', 'config': config_to_dict(cfg), 'state': model.state_dict(), 'step': 0, 'best_step': 0,
                               'best_loss': None, 'seen_samples': 0, 'qat': False, 'tokenizer_json': tokenizer.to_str(), 'radio_dim': args.radio_dim,
                               'report': report})
    for block, experts in report.items():
        modes = [e['mode'] for e in experts.values()]
        print(f'{block}: ' + ', '.join(f'{m} {modes.count(m)}' for m in sorted(set(modes))))


def capture_donor(args, cfg):
    from .imgcapture import capture
    blocks = [int(b) for b in args.blocks.split(',')] if args.blocks else None
    donor = capture(args.capture_donor, args.donor_code, args.sd_vae, args.images, blocks, model_blocks=len(cfg.blocks), device=args.device, limit=args.limit,
                    noise_levels=args.noise, per_expert=args.per_expert, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(donor, args.out)
    print(f'{args.out}: {args.out.stat().st_size / 2 ** 20:.0f} MiB; continue with --init-donor {args.out}')


def main(argv=None):
    args = parse_args(argv)
    if args.presets is not None and args.mode != 'make-dataset':                        # (the builder reads them itself)
        T.use(T.read_presets(*args.presets))
    cfg, section = load_config(args.config), settings(args)
    {'make-dataset': lambda: make_dataset(args, cfg, section),
     'build-tokenizer': lambda: build_tokenizer(args, cfg), 'evaluate': lambda: evaluate_checkpoint(args),
     'init-donor': lambda: init_from_donor(args), 'capture-donor': lambda: capture_donor(args, cfg), 'train': lambda: train(args, cfg, section)}[args.mode]()


if __name__ == '__main__':
    main()
