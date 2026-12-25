"""v0id-img model configuration: a YAML file describing the stem and a list of blocks.

A path, a YAML string or a dict is accepted; an unknown key or an invalid value raises ``ValueError`` naming the key. ``config_to_dict`` gives
the resolved JSON-serializable form that checkpoints store, so nothing else needs the YAML file. The optional ``train:`` section is not part of
the model: see ``train_section``.
"""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ARCH = 'v0id-img'


def _build(cls, data, where):
    """A dataclass from a mapping: an unknown key is an error that names it."""
    if isinstance(data, cls):
        return data
    data = {} if data is None else dict(data)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}; allowed: {sorted(known)}')
    return cls(**data)


def _positive(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')


STATS_LEN = 100                      # <|vg_stats|>, 11 group markers, 87 quantized values, <|vg_stats_end|> (training/imgprompt.py)
SOFT_STATS_DIM = 82                  # S(.) of the losses (training/imgloss.py): 28 percentiles, 6 Lab moments, 3 x 16 soft histogram bins
FIELD_ORDER = ('scene', 'edit', 'not', 'note')
FFN_KINDS = ('swiglu', 'swimglu')
RESIDUALS = ('plain', 'gate', 'mhc', 'static')
STREAMED = ('mhc', 'static')         # the types whose state has `streams` streams; a block may choose any type with the layout of the state of the config
STAGES = ('base', 'sft')
OPTIMS = ('adamw', 'muon', 'adamwqat')
CHECKPOINTS = ('block', 'none')


@dataclass
class RopeConfig:
    axes_dims: List[int] = field(default_factory=lambda: [32, 32, 32, 32])      # (T, H, W, L); the sum is head_dim
    theta: float = 10000.0


@dataclass
class VaeConfig:
    name: str = 'flux2'
    latent_channels: int = 32
    stride: int = 8
    patch: int = 2

    @property
    def token_channels(self):
        return self.latent_channels * self.patch * self.patch


@dataclass
class RadioConfig:
    name: str = 'C-RADIOv4-SO400M'
    dim: Optional[int] = None        # D; null: read from the model when it is created


@dataclass
class StatsConfig:
    tokens: bool = True              # the block of quantized stat tokens (100 tokens)
    continuous: int = 4              # K continuous stat tokens from W_S; 0 switches the path off


@dataclass
class PromptConfig:
    fields: Dict[str, int] = field(default_factory=lambda: {'scene': 52, 'edit': 52, 'not': 23, 'note': 23})   # token budgets; 0 drops a field
    stats: StatsConfig = field(default_factory=StatsConfig)

    @property
    def enabled(self):
        return [name for name in FIELD_ORDER if self.fields.get(name, 0) > 0]

    @property
    def text_len(self):
        """<|im_start|> and <|im_end|>, then a marker and the budget of every enabled field."""
        return 2 + sum(1 + self.fields[name] for name in self.enabled)

    @property
    def stats_len(self):
        return STATS_LEN if self.stats.tokens else 0

    @property
    def length(self):
        return self.text_len + self.stats_len


@dataclass
class ResidualConfig:
    """How a sublayer is added to the state (layers.py, hyper_connections.py). The gate of the modulator multiplies the branch
    in every type. plain: y + gate branch; gate: y + gate sigmoid(W y + b) branch (a matrix per sublayer); mhc: `streams` streams, a pre-mix before the sublayer,
    a post-scale and a doubly stochastic mix of the streams after it (arXiv:2512.24880); static: the same with mappings that are learned constants, not functions of the
    state. The type of the config fixes the layout of the state ([N, d] or [N, streams, d]); `blocks[].residual` picks another type with that layout for a block."""
    type: str = 'plain'
    streams: int = 4                 # mhc, static
    sinkhorn_iters: int = 20         # mhc, static


@dataclass
class PleConfig:
    """Per-layer embeddings (Gemma 3n, ple.py): every text layer and every block reads a vector of its own, ``dim`` wide. The text layers read the table
    of their token ids; a block has no token ids, it reads the projection of the initial state of its tokens."""
    dim: int = 128


@dataclass
class TextLayersConfig:
    count: int = 2
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 512
    ple: bool = True                 # read the per-layer embedding after the layer (when the config has `ple`)


@dataclass
class ModulatorConfig:
    bottleneck: int = 128


@dataclass
class LoopSpec:
    train: int = 1
    infer: Optional[int] = None      # null: the same as train

    def resolve(self):
        if self.infer is None:
            self.infer = self.train
        return self

    @property
    def most(self):
        return max(self.train, self.infer)


@dataclass
class BankConfig:
    orders: List[int] = field(default_factory=lambda: [2, 3])
    heads_per_order: int = 8
    table: int = 16384               # rows of the first head; every head has its own table, whose size is the next distinct prime (head_sizes)
    seed: int = 0                    # of the multipliers of the hash
    row_dim: int = 64                # d_h
    read_dim: int = 64               # d_r
    top_k: int = 4                   # k_m
    bias_lr: float = 0.001


VBANK_KEYS = ('fine', 'ahead', 'behind', 'frame')       # what of a token goes into a slot: its fine code; its coarse code with those of the right and the lower neighbour;
                                                         # with those of the left and the upper neighbour; its coarse code with the code of the whole frame


@dataclass
class VbankConfig:
    """The visual bank: slots addressed by the n-grams of the command crossed with codes of the latent of the source token. ``fields``: how many n-grams of a
    field of the prompt are crossed (the whole field, then its bigrams, then its trigrams); ``keys``: which of VBANK_KEYS are crossed."""
    fields: Dict[str, int] = field(default_factory=lambda: {'scene': 3, 'edit': 8, 'not': 3, 'note': 2})
    keys: List[str] = field(default_factory=lambda: list(VBANK_KEYS))
    heads: int = 2                   # independent hashes of every (n-gram, key)
    table: int = 16384               # rows of the first table; every (key, head) has its own table of the next distinct prime size
    seed: int = 0
    row_dim: int = 64                # d_h
    read_dim: int = 64               # d_r
    top_k: int = 8
    bias_lr: float = 0.001
    coarse_bits: int = 6             # the first bits of the principal components of the latent
    fine_bits: int = 12
    frame_bits: int = 3              # bits of the code of the whole frame

    @property
    def grams(self):
        return sum(self.fields.values())

    @property
    def slots(self):
        """K: the candidates of a token."""
        return self.grams * len(self.keys) * self.heads


@dataclass
class InitConfig:
    weak_std: float = 0.02
    gate_std: float = 0.1            # the gates of the sublayers start at N(0, gate_std^2): open enough for a block to write from the first step


@dataclass
class EffortLevel:
    """The iterations of the loops of one effort: ``outer`` passes of the trunk, ``inner`` iterations of the inner loop of every block; null: as configured
    for inference (``loops.infer``, ``blocks[].loops.infer``)."""
    outer: Optional[int] = None
    inner: Optional[int] = None


@dataclass
class EffortConfig:
    """Named presets of the loops: more effort, more iterations per step of the sampler and a time per step in proportion. ``levels`` null: low (one outer
    pass), medium (as configured), high and xhigh (one and two more iterations of both loops than configured for inference)."""
    default: str = 'medium'
    levels: Optional[Dict[str, EffortLevel]] = None


@dataclass
class AttnConfig:
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 128
    kv_from: Optional[int] = None    # an earlier block that owns the K/V (of the prefix and of the noisy tokens): this block only has its own queries


@dataclass
class DwConfig:
    dilation: int = 1


@dataclass
class SharedConfig:
    hidden: int = 512


@dataclass
class FfnConfig:
    kind: str = 'swiglu'             # swiglu | swimglu
    hidden: int = 256
    experts: int = 16
    top_k: int = 4
    min_new: int = 1                 # experts of an iteration that must not have been in the set of the previous one
    router_bias_lr: float = 0.001


@dataclass
class SsmConfig:
    rank: int = 96                   # rho
    state: int = 4                   # n


@dataclass
class BlockConfig:
    attn: Optional[AttnConfig] = None
    dw: DwConfig = field(default_factory=DwConfig)
    shared: Optional[SharedConfig] = None
    ffn: FfnConfig = field(default_factory=FfnConfig)
    loops: LoopSpec = field(default_factory=LoopSpec)
    ssm: Optional[SsmConfig] = None
    memory: bool = True
    vmemory: bool = False            # the experts also read the visual bank (needs `vbank`)
    ple: bool = True                 # read the per-layer embedding after the block (when the config has `ple`)
    residual: Optional[str] = None  # the residual type of this block's sublayers; null: the type of the config

    @property
    def kv_owner(self):
        return None if self.attn is None else self.attn.kv_from


@dataclass
class SigmaConfig:
    dist: str = 'logit_normal'
    mean: float = 0.0
    std: float = 1.0


@dataclass
class NoiseConfig:
    beta: float = 1.0                # the amplitude spectrum of the start noise is f^-beta over the latent grid: 0 white, 1 (the default) the spectrum of a picture (power 1/f^2)


@dataclass
class FlowConfig:
    steps: int = 28
    sigma: SigmaConfig = field(default_factory=SigmaConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)


@dataclass
class ImgConfig:
    arch: str = ARCH
    name: str = 'v0id-img'
    vocab_size: int = 16384
    dim: int = 768
    embedding_dim: int = 128
    norm_eps: float = 1e-6
    residual: ResidualConfig = field(default_factory=ResidualConfig)
    ple: Optional[PleConfig] = None
    rope: RopeConfig = field(default_factory=RopeConfig)
    vae: VaeConfig = field(default_factory=VaeConfig)
    radio: Optional[RadioConfig] = field(default_factory=RadioConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    text_layers: TextLayersConfig = field(default_factory=TextLayersConfig)
    modulator: ModulatorConfig = field(default_factory=ModulatorConfig)
    loops: LoopSpec = field(default_factory=LoopSpec)
    deep_supervision: bool = True
    bank: Optional[BankConfig] = None
    vbank: Optional[VbankConfig] = None
    init: InitConfig = field(default_factory=InitConfig)
    effort: EffortConfig = field(default_factory=EffortConfig)
    blocks: List[BlockConfig] = field(default_factory=list)
    flow: FlowConfig = field(default_factory=FlowConfig)

    @property
    def head_dim(self):
        return sum(self.rope.axes_dims)

    @property
    def max_inner_train(self):
        return max(block.loops.train for block in self.blocks)

    @property
    def outer_train(self):
        return self.loops.train

    @property
    def ple_blocks(self):
        """The blocks that read a per-layer embedding."""
        return [i for i, block in enumerate(self.blocks) if self.ple is not None and block.ple]

    def block_residual(self, index):
        """The residual type of the sublayers of block ``index``."""
        return self.blocks[index].residual or self.residual.type

    @property
    def ple_text(self):
        return self.ple is not None and self.text_layers.ple

    @property
    def effort_levels(self):
        """{name: EffortLevel}: the configured presets, or the derived ones."""
        if self.effort.levels is not None:
            return self.effort.levels
        outer, inner = self.loops.infer, max(block.loops.infer for block in self.blocks)
        return {'low': EffortLevel(outer=1), 'medium': EffortLevel(), 'high': EffortLevel(outer + 1, inner + 1), 'xhigh': EffortLevel(outer + 2, inner + 2)}

    def kv_sources(self):
        """The blocks whose K/V some later block reads."""
        return sorted({block.kv_owner for block in self.blocks if block.kv_owner is not None})


# ------------------------------------------------------------------------------------------------------------------ building
def _loops(value, where):
    if isinstance(value, LoopSpec):
        return value.resolve()
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{where}: loops must be an integer or {{train, infer}}, got {value!r}')
    if isinstance(value, int):
        return LoopSpec(value, value)
    return _build(LoopSpec, value, where).resolve()


def _optional(cls, value, where, default_when_empty=False):
    if value is None:
        return cls() if default_when_empty else None
    return _build(cls, value, where)


def _effort(value):
    if isinstance(value, EffortConfig):
        return value
    data = dict(value or {})
    levels = data.pop('levels', None)
    config = _build(EffortConfig, data, 'effort')
    if levels is not None:
        if not isinstance(levels, dict) or not levels:
            raise ValueError('effort.levels must be a non-empty mapping of names to {outer, inner}')
        config.levels = {str(name): _build(EffortLevel, level, f'effort.levels.{name}') for name, level in levels.items()}
    return config


def _vbank(value):
    if value is None or isinstance(value, VbankConfig):
        return value
    data = dict(value)
    quotas = data.pop('fields', None)
    config = _build(VbankConfig, data, 'vbank')
    if quotas is not None:
        if not isinstance(quotas, dict):
            raise ValueError('vbank.fields must be a mapping of field names to the number of n-grams')
        unknown = set(quotas) - set(FIELD_ORDER)
        if unknown:
            raise ValueError(f'vbank.fields: unknown keys {sorted(unknown)}; allowed: {list(FIELD_ORDER)}')
        config.fields = {name: quotas.get(name, 0) for name in FIELD_ORDER}
    return config


def _block(data, index):
    where = f'blocks[{index}]'
    data = dict(data)
    if 'ffn' not in data:
        raise ValueError(f'{where}: ffn is required')
    block = BlockConfig(
        attn=_optional(AttnConfig, data.pop('attn', None), f'{where}.attn'),
        dw=_build(DwConfig, data.pop('dw', None), f'{where}.dw'),
        shared=_optional(SharedConfig, data.pop('shared', None), f'{where}.shared'),
        ffn=_build(FfnConfig, data.pop('ffn'), f'{where}.ffn'),
        loops=_loops(data.pop('loops', 1), f'{where}.loops'),
        ssm=_optional(SsmConfig, data.pop('ssm', None), f'{where}.ssm'))
    if 'memory' in data:
        block.memory = data.pop('memory')
    if 'vmemory' in data:
        block.vmemory = data.pop('vmemory')
    if 'ple' in data:
        block.ple = data.pop('ple')
    if 'residual' in data:
        block.residual = data.pop('residual')
    if data:
        raise ValueError(f'{where}: unknown keys {sorted(data)}; allowed: {sorted(f.name for f in fields(BlockConfig))}')
    return block


def config_from_dict(data):
    data = dict(data)
    blocks = data.pop('blocks', None)
    if not blocks:
        raise ValueError('config needs a non-empty blocks list')
    cfg = ImgConfig()
    prompt = dict(data.pop('prompt', None) or {})
    cfg.residual = _build(ResidualConfig, data.pop('residual', None), 'residual')
    cfg.ple = _optional(PleConfig, data.pop('ple', None), 'ple')
    cfg.rope = _build(RopeConfig, data.pop('rope', None), 'rope')
    cfg.vae = _build(VaeConfig, data.pop('vae', None), 'vae')
    cfg.radio = _optional(RadioConfig, data.pop('radio', {}), 'radio')
    stats = _build(StatsConfig, prompt.pop('stats', None), 'prompt.stats')
    fields_ = prompt.pop('fields', None)
    cfg.prompt = _build(PromptConfig, prompt, 'prompt')
    cfg.prompt.stats = stats
    if fields_ is not None:
        if not isinstance(fields_, dict):
            raise ValueError('prompt.fields must be a mapping')
        unknown = set(fields_) - set(FIELD_ORDER)
        if unknown:
            raise ValueError(f'prompt.fields: unknown keys {sorted(unknown)}; allowed: {list(FIELD_ORDER)}')
        cfg.prompt.fields = {name: fields_.get(name, 0) for name in FIELD_ORDER}
    else:
        cfg.prompt.fields = dict(cfg.prompt.fields)
    cfg.text_layers = _build(TextLayersConfig, data.pop('text_layers', None), 'text_layers')
    cfg.modulator = _build(ModulatorConfig, data.pop('modulator', None), 'modulator')
    cfg.loops = _loops(data.pop('loops', 1), 'loops')
    cfg.bank = _optional(BankConfig, data.pop('bank', None), 'bank')
    cfg.vbank = _vbank(data.pop('vbank', None))
    cfg.init = _build(InitConfig, data.pop('init', None), 'init')
    cfg.effort = _effort(data.pop('effort', None))
    flow = dict(data.pop('flow', None) or {})
    cfg.flow = _build(FlowConfig, {k: v for k, v in flow.items() if k not in ('sigma', 'noise')}, 'flow')
    cfg.flow.sigma = _build(SigmaConfig, flow.get('sigma'), 'flow.sigma')
    cfg.flow.noise = _build(NoiseConfig, flow.get('noise'), 'flow.noise')
    top = _build(ImgConfig, {k: v for k, v in data.items()}, 'config')
    for name in ('arch', 'name', 'vocab_size', 'dim', 'embedding_dim', 'norm_eps', 'deep_supervision'):
        setattr(cfg, name, getattr(top, name))
    cfg.blocks = [_block(block, i) for i, block in enumerate(blocks)]
    validate(cfg)
    return cfg


def config_to_dict(cfg):
    return asdict(cfg)


def _read(source):
    if isinstance(source, ImgConfig):
        return config_to_dict(source)
    if isinstance(source, dict):
        return dict(source)
    text = Path(source).read_text(encoding='utf-8') if Path(str(source)).suffix in (
        '.yaml', '.yml', '.json') and Path(source).exists() else str(source)
    return yaml.safe_load(text)


def stored_config(data):
    """The config that a checkpoint or a bundle stored -> ImgConfig. One that was made before ``flow.noise`` existed was trained, and is sampled, with white noise: the default of a YAML that does not
    name it (coloured) is not what such a model learned."""
    data = dict(data)
    flow = dict(data.get('flow') or {})
    flow.setdefault('noise', {'beta': 0.0})
    data['flow'] = flow
    return config_from_dict(data)


def load_config(source, **overrides):
    """source: path to .yaml/.json, YAML text, dict or ImgConfig. Top-level overrides win. The `train:` section is not part of the model."""
    data = _read(source)
    data.pop('train', None)
    data.update(overrides)
    return config_from_dict(data)


# ------------------------------------------------------------------------------------------------------------------ validation
def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def head_sizes(bank):
    """The table sizes of the heads, order by order: for every head the next prime after the previous one (the first after ``table - 1``),
    all distinct: ``calculate_vocab_size_across_layers`` of the reference Engram, for one layer."""
    sizes, seen, start = [], set(), bank.table - 1
    for _ in bank.orders:
        for _ in range(bank.heads_per_order):
            candidate = start + 1
            while not is_prime(candidate) or candidate in seen:
                candidate += 1
            seen.add(candidate)
            sizes.append(candidate)
            start = candidate
        start = bank.table - 1                          # the next order starts from the base again
    return sizes


def vbank_sizes(vbank):
    """The rows of the table of every (key, head), key by key: the next prime after the previous one, the first after ``table - 1``; all distinct."""
    sizes, previous = [], vbank.table - 1
    for _ in range(len(vbank.keys) * vbank.heads):
        candidate = previous + 1
        while not is_prime(candidate):
            candidate += 1
        sizes.append(candidate)
        previous = candidate
    return sizes


def validate(c):
    if c.arch != ARCH:
        raise ValueError(f'unknown arch {c.arch!r}; this loader implements {ARCH}')
    for name in ('vocab_size', 'dim', 'embedding_dim'):
        _positive(getattr(c, name), name)
    if c.embedding_dim > c.dim:
        raise ValueError('embedding_dim must not exceed dim')
    if c.dim % 8:
        raise ValueError('dim must be a multiple of 8 (the masks of SwiMGLU are stored as bits)')
    if c.norm_eps <= 0:
        raise ValueError('norm_eps must be positive')
    if len(c.rope.axes_dims) != 4 or any(not isinstance(a, int) or a < 2 or a % 2 for a in c.rope.axes_dims):
        raise ValueError('rope.axes_dims must be four even integers (T, H, W, L)')
    if c.rope.theta <= 0:
        raise ValueError('rope.theta must be positive')
    for name in ('latent_channels', 'stride', 'patch'):
        _positive(getattr(c.vae, name), f'vae.{name}')
    if c.radio is not None and c.radio.dim is not None:
        _positive(c.radio.dim, 'radio.dim')

    p = c.prompt
    for name, budget in p.fields.items():
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
            raise ValueError(f'prompt.fields.{name} must be a non-negative integer, got {budget!r}')
    if p.fields.get('edit', 0) < 1:
        raise ValueError('prompt.fields.edit (the command) needs a budget of at least 1 token')
    if not isinstance(p.stats.continuous, int) or p.stats.continuous < 0:
        raise ValueError('prompt.stats.continuous must be a non-negative integer')

    t = c.text_layers
    _positive(t.count, 'text_layers.count')
    _positive(t.hidden, 'text_layers.hidden')
    if t.heads < 1 or t.kv_heads < 1 or t.heads % t.kv_heads:
        raise ValueError('text_layers.kv_heads must divide text_layers.heads')
    if c.dim % t.heads or (c.dim // t.heads) % 2:
        raise ValueError('text_layers: dim / heads must be an even integer')
    _positive(c.modulator.bottleneck, 'modulator.bottleneck')
    if c.init.weak_std <= 0 or c.init.gate_std <= 0:
        raise ValueError('init.weak_std and init.gate_std must be positive')
    if c.residual.type not in RESIDUALS:
        raise ValueError(f'residual.type must be one of {RESIDUALS}, got {c.residual.type!r}')
    if c.residual.type in STREAMED:
        if not isinstance(c.residual.streams, int) or c.residual.streams < 2:
            raise ValueError('residual.streams must be an integer >= 2')
        _positive(c.residual.sinkhorn_iters, 'residual.sinkhorn_iters')
    for name, level in c.effort_levels.items():
        for key in ('outer', 'inner'):
            value = getattr(level, key)
            if value is not None:
                _positive(value, f'effort.levels.{name}.{key}')
    if c.effort.default not in c.effort_levels:
        raise ValueError(f'effort.default {c.effort.default!r} is not one of the levels {list(c.effort_levels)}')
    if c.ple is not None:
        _positive(c.ple.dim, 'ple.dim')
    if not isinstance(t.ple, bool):
        raise ValueError('text_layers.ple must be true or false')

    for where, spec in [('loops', c.loops)] + [(f'blocks[{i}].loops', b.loops) for i, b in enumerate(c.blocks)]:
        _positive(spec.train, f'{where}.train')
        _positive(spec.infer, f'{where}.infer')

    if c.bank is not None:
        b = c.bank
        if not b.orders or any(not isinstance(n, int) or n < 1 for n in b.orders):
            raise ValueError('bank.orders must be a non-empty list of positive integers')
        for name in ('heads_per_order', 'row_dim', 'read_dim', 'top_k'):
            _positive(getattr(b, name), f'bank.{name}')
        _positive(b.table, 'bank.table')
        if b.table < 2 or not isinstance(b.seed, int):
            raise ValueError('bank.table must be at least 2 and bank.seed an integer')
        if b.bias_lr < 0:
            raise ValueError('bank.bias_lr must be >= 0')

    if c.vbank is not None:
        v = c.vbank
        for name, quota in v.fields.items():
            if not isinstance(quota, int) or isinstance(quota, bool) or quota < 0:
                raise ValueError(f'vbank.fields.{name} must be a non-negative integer, got {quota!r}')
            if quota and name not in c.prompt.enabled:
                raise ValueError(f'vbank.fields.{name} names a field that the prompt does not have (prompt.fields.{name} is 0)')
        if v.grams < 1:
            raise ValueError('vbank.fields needs at least one n-gram')
        if not isinstance(v.keys, list) or not v.keys or len(set(v.keys)) != len(v.keys) or any(k not in VBANK_KEYS for k in v.keys):
            raise ValueError(f'vbank.keys must be a non-empty list without repeats of {list(VBANK_KEYS)}, got {v.keys!r}')
        for name in ('heads', 'table', 'row_dim', 'read_dim', 'top_k', 'coarse_bits', 'fine_bits', 'frame_bits'):
            _positive(getattr(v, name), f'vbank.{name}')
        if v.table < 2 or not isinstance(v.seed, int) or v.bias_lr < 0:
            raise ValueError('vbank.table must be at least 2, vbank.seed an integer and vbank.bias_lr >= 0')
        if not v.coarse_bits <= v.fine_bits <= min(30, c.vae.token_channels):
            raise ValueError('vbank: coarse_bits <= fine_bits <= min(30, the channels of a token) is required')
        if v.coarse_bits > 16 or v.frame_bits > v.fine_bits:
            raise ValueError('vbank: coarse_bits must be at most 16 and frame_bits at most fine_bits')
        if v.slots > 256 or v.top_k > v.slots:
            raise ValueError(f'vbank: the candidates of a token (n-grams x keys x heads = {v.slots}) must be at most 256 and at least top_k')

    for i, block in enumerate(c.blocks):
        where = f'blocks[{i}]'
        if not isinstance(block.vmemory, bool):
            raise ValueError(f'{where}.vmemory must be true or false')
        if block.vmemory and c.vbank is None:
            raise ValueError(f'{where}.vmemory needs a vbank')
        if block.attn is not None:
            a = block.attn
            if a.heads < 1 or a.kv_heads < 1 or a.heads % a.kv_heads:
                raise ValueError(f'{where}.attn.kv_heads must divide heads')
            if a.head_dim != c.head_dim:
                raise ValueError(f'{where}.attn.head_dim ({a.head_dim}) must equal sum(rope.axes_dims) ({c.head_dim}) and match the other attention blocks')
            if a.kv_from is not None:
                j = a.kv_from
                if not isinstance(j, int) or isinstance(j, bool) or not 0 <= j < i:
                    raise ValueError(f'{where}.attn.kv_from must be the index of an earlier block, got {j!r}')
                source = c.blocks[j].attn
                if source is None or source.kv_from is not None:
                    raise ValueError(f'{where}.attn.kv_from: block {j} has no attention of its own to read from')
                if source.kv_heads != a.kv_heads or source.head_dim != a.head_dim:
                    raise ValueError(f'{where}.attn: kv_heads and head_dim must match the source block {j}')
        if not isinstance(block.ple, bool):
            raise ValueError(f'{where}.ple must be true or false')
        if block.residual is not None:
            if block.residual not in RESIDUALS:
                raise ValueError(f'{where}.residual must be one of {RESIDUALS}, got {block.residual!r}')
            if (block.residual in STREAMED) != (c.residual.type in STREAMED):
                raise ValueError(f'{where}.residual {block.residual!r} has not the layout of the state of residual.type {c.residual.type!r} '
                                 f'(streams: {STREAMED}; one stream: plain, gate)')
        _positive(block.dw.dilation, f'{where}.dw.dilation')
        f = block.ffn
        if f.kind not in FFN_KINDS:
            raise ValueError(f'{where}.ffn.kind must be swiglu or swimglu, got {f.kind!r}')
        _positive(f.hidden, f'{where}.ffn.hidden')
        _positive(f.experts, f'{where}.ffn.experts')
        if not 1 <= f.top_k <= f.experts:
            raise ValueError(f'{where}.ffn.top_k must be in [1, experts]')
        if f.router_bias_lr < 0:
            raise ValueError(f'{where}.ffn.router_bias_lr must be >= 0')
        if block.loops.most >= 2:
            if not 1 <= f.min_new <= f.top_k:
                raise ValueError(f'{where}.ffn.min_new must be in [1, top_k]')
            if f.experts < f.top_k + f.min_new:
                raise ValueError(f'{where}.ffn: experts must be at least top_k + min_new when loops >= 2, otherwise a new expert cannot be chosen')
        if block.shared is not None:
            _positive(block.shared.hidden, f'{where}.shared.hidden')
        if block.ssm is not None:
            if block.loops.most < 2:
                raise ValueError(f'{where}.ssm needs loops >= 2')
            _positive(block.ssm.rank, f'{where}.ssm.rank')
            _positive(block.ssm.state, f'{where}.ssm.state')
            if block.ssm.rank > c.dim:
                raise ValueError(f'{where}.ssm.rank must not exceed dim')
        if not isinstance(block.memory, bool):
            raise ValueError(f'{where}.memory must be true or false')
        if block.memory and c.bank is None:
            raise ValueError(f'{where}.memory needs a bank')
    if c.flow.steps < 1:
        raise ValueError('flow.steps must be >= 1')
    if c.flow.sigma.dist != 'logit_normal' or c.flow.sigma.std <= 0:
        raise ValueError('flow.sigma must be logit_normal with std > 0')
    beta = c.flow.noise.beta
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not 0 <= beta <= 3:
        raise ValueError(f'flow.noise.beta must be a number in [0, 3], got {beta!r}')


# ------------------------------------------------------------------------------------------------------------------ train section
TRAIN_DEFAULTS = {
    'stage': 'base', 'optim': 'adamw', 'steps': 10000, 'warmup': 200, 'batch_size': 1, 'grad_accum': 4, 'crop': [512, 288],
    'lr': 3e-4, 'muon_lr': 0.02, 'weight_decay': 0.01, 'clip': 1.0, 'qat_scale': None, 'qat_grad': None, 'qat_backward_chunk': None,
    'empty_rate': {'scene': 0.5, 'not': 0.5, 'note': 0.5},
    'loss': {'fm': 1.0, 'color': {'lab': 0.5, 'de': 0.5, 'stats': 0.25, 'sigma_cut': 0.5, 'crop_tokens': 16}, 'stat_head': 0.1, 'align': 0.1,
             'anchor': {'weight': 0.0, 'color': 0.0, 'position': 0.0, 'per_token': 6.0, 'radius': 4, 'coverage': 0.98, 'tolerance': 16.0}},
    'checkpoint': 'block', 'kernels': True, 'effort_mix': None, 'vbank_fit': 256, 'validation_fraction': 0.02, 'eval_every': 500, 'eval_examples': 64, 'patience': 8, 'log_every': 25, 'seed': 42,
    'vae': None, 'radio': None, 'trust_remote_code': False, 'tokenizer': None, 'out': None,
    'dataset': None, 'presets': None, 'pool': 100, 'rotate': 1, 'workers': 4, 'pool_cache': True, 'random_crop': True, 'source_jitter': 0.5, 'prompt_noise': 0.3, 'park_encoders': True,
}
PATH_KEYS = ('vae', 'radio', 'tokenizer', 'out', 'dataset')


def _merge(defaults, given, where):
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}; allowed: {sorted(defaults)}')
    out = {}
    for key, default in defaults.items():
        value = given.get(key, default)
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise ValueError(f'{where}.{key} must be a mapping')
            value = _merge(default, value, f'{where}.{key}')
        out[key] = value
    return out


def train_section(source):
    """The `train:` section of a model YAML resolved against TRAIN_DEFAULTS: defaults for train.py, which its flags override."""
    data = _read(source)
    given = data.get('train') or {}
    if not isinstance(given, dict):
        raise ValueError('train: must be a mapping')
    section = _merge(TRAIN_DEFAULTS, given, 'train')
    if section['stage'] not in STAGES:
        raise ValueError(f'train.stage must be one of {STAGES}, got {section["stage"]!r}')
    if section['optim'] not in OPTIMS:
        raise ValueError(f'train.optim must be one of {OPTIMS}, got {section["optim"]!r}')
    if section['checkpoint'] not in CHECKPOINTS:
        raise ValueError(f'train.checkpoint must be one of {CHECKPOINTS}, got {section["checkpoint"]!r}')
    for key in ('kernels', 'trust_remote_code', 'random_crop', 'park_encoders', 'pool_cache'):
        if not isinstance(section[key], bool):
            raise ValueError(f'train.{key} must be true or false')
    if section['qat_grad'] not in (None, 'e5m2', 'e4m3'):
        raise ValueError(f'train.qat_grad must be null, e5m2 or e4m3, got {section["qat_grad"]!r}')
    chunk = section['qat_backward_chunk']
    if chunk is not None and chunk != 'auto' and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError(f'train.qat_backward_chunk must be null, auto or a positive number of rows, got {chunk!r}')
    for key in ('source_jitter', 'prompt_noise'):
        if isinstance(section[key], bool) or not isinstance(section[key], (int, float)) or not 0 <= section[key] <= 1:
            raise ValueError(f'train.{key} must be a share in [0, 1]')
    for key in PATH_KEYS:
        if section[key] is not None and not (isinstance(section[key], str) and section[key].strip()):
            raise ValueError(f'train.{key} must be a path (or a hub id for vae and radio) as a string, or null')
    folders = section['presets']
    if folders is not None and not (isinstance(folders, str) and folders.strip() or isinstance(folders, list) and folders and all(isinstance(f, str) and f.strip() for f in folders)):
        raise ValueError('train.presets must be a folder of presets, or a list of them, as strings, or null')
    mix = section['effort_mix']
    if mix is not None and (not isinstance(mix, dict) or not mix or any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in mix.values())
                            or sum(mix.values()) <= 0):
        raise ValueError('train.effort_mix must be a mapping of effort names to shares (not negative, not all zero), or null')
    crop = section['crop']
    if not (isinstance(crop, (list, tuple)) and len(crop) == 2 and all(isinstance(v, int) and v >= 16 and v % 16 == 0 for v in crop)):
        raise ValueError('train.crop must be [width, height] in pixels, both a multiple of 16')
    for key in ('steps', 'batch_size', 'grad_accum', 'eval_every', 'log_every', 'vbank_fit', 'pool', 'rotate', 'workers'):
        _positive(section[key], f'train.{key}')
    if not 0 <= section['warmup'] < section['steps']:
        raise ValueError('train.warmup must satisfy 0 <= warmup < steps')
    for key in ('patience', 'eval_examples'):
        if not isinstance(section[key], int) or section[key] < 0:
            raise ValueError(f'train.{key} must be a non-negative integer')
    anchor = section['loss']['anchor']
    if any(isinstance(anchor[k], bool) or not isinstance(anchor[k], (int, float)) for k in anchor) or min(anchor['weight'], anchor['color'], anchor['position']) < 0 \
            or anchor['per_token'] <= 0 or not isinstance(anchor['radius'], int) or not 1 <= anchor['radius'] <= 16 or not 0 < anchor['coverage'] <= 1 or not 1 <= anchor['tolerance'] <= 64:
        raise ValueError('train.loss.anchor needs weight, color and position >= 0, per_token > 0, radius an integer of 1 to 16 pixels, coverage in (0, 1] and tolerance of 1 to 64 pixels')
    for key, rate in section['empty_rate'].items():
        if key not in ('scene', 'not', 'note') or not 0 <= rate <= 1:
            raise ValueError(f'train.empty_rate.{key} must be a share in [0, 1] (scene, not, note)')
    return section
