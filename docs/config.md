# Config reference

`load_config(path | yaml text | dict)` (`model/__init__.py`) builds an `ImgConfig` (`model/config.py`) from a config with `arch: v0id-img`. Unknown keys and
invalid values raise `ValueError` naming the key. `config_to_dict` gives the resolved form that checkpoints and bundles store, so nothing needs the YAML
afterwards. Write floats with a point (`1.0e-6`, PyYAML reads `1e-6` as a string). All shipped configs are in `configs/`. How to use it is in [guide.md](guide.md), the
mathematics of the kernels in [math.md](math.md).

## Top level

| key | default | |
|---|---|---|
| `arch` | `v0id-img` | |
| `name` | `v0id-img` | shown in logs |
| `vocab_size` | 16384 | `train.py` replaces it with the size of the tokenizer |
| `dim` | 768 | residual width, a multiple of 8 |
| `embedding_dim` | 128 | width of the token table (≤ `dim`); `W_up` lifts it to `dim` |
| `norm_eps` | 1.0e-6 | |
| `rope` | `{axes_dims: [32, 32, 32, 32], theta: 10000}` | RoPE axes (T, H, W, L) of the image tokens; the sum is `head_dim` of the attention blocks |
| `vae` | `{name: flux2, latent_channels: 32, stride: 8, patch: 2}` | `flux2` (diffusers `AutoencoderKLFlux2`) or `toy` (tests); a token has `latent_channels * patch^2` channels |
| `effort` | `{default: medium, levels: null}` | the presets of the loops for inference, see below |
| `radio` | `{name: C-RADIOv4-SO400M, dim: null}` | the dense features of the source; `dim` null: taken from the model when it is created; `radio: null` switches the path off |
| `prompt` | see below | |
| `residual` | `{type: plain, streams: 4, sinkhorn_iters: 20}` | how a sublayer is added to the state, see below |
| `ple` | null | `{dim: 128}`: per-layer embeddings, see below; `null` switches them off |
| `text_layers` | `{count: 2, heads: 6, kv_heads: 2, hidden: 512, ple: true}` | causal GQA and a dense SwiGLU, `head_dim = dim / heads`; `ple`: the layers read their per-layer embedding (when `ple` is set) |
| `modulator` | `{bottleneck: 128}` | the shared modulator `Linear(d -> 128) -> Linear(128 -> 3 S d)`, `S = 4 + max loops` sets |
| `loops` | 1 | the outer loop: an integer or `{train, infer}`; `infer` defaults to `train` |
| `deep_supervision` | true | a head and a flow loss after every outer iteration in training |
| `bank` | null | the n-gram bank of the text, see below; `null` switches memory off |
| `vbank` | null | the visual bank, see below; `null` switches it off |
| `init` | `{weak_std: 0.02, gate_std: 0.1}` | `weak_std`: the scale of the weak noise that replaces zeros (the exits); `gate_std`: where the gates of the sublayers start |
| `blocks` | required | a non-empty list, see below |
| `flow` | `{steps: 28, sigma: {dist: logit_normal, mean: 0.0, std: 1.0}}` | sampler steps; the distribution of sigma in training |

## `prompt`

| key | default | |
|---|---|---|
| `fields` | `{scene: 52, edit: 52, not: 23, note: 23}` | token budgets of the fields; 0 drops a field together with its marker; `edit` must be at least 1 |
| `stats.tokens` | true | the block of 100 quantized stat tokens |
| `stats.continuous` | 4 | `K` continuous stat tokens from `W_S` (a `Linear(3815 -> K d)`); 0 switches them off |

Derived: `text_len = 2 + sum(1 + budget)` over the enabled fields (156 by default), the block of statistics at `text_len ... text_len + 99`, the length of
`ids` `L = text_len + 100`.

## `residual`

Four residual types, for the sublayers of the blocks and for the text layers of the prompt. The gate of the modulator multiplies the branch of a sublayer in
every type. The type of the config fixes the layout of the state; a block may choose another type with the same layout in `blocks[].residual`: `mhc` and
`static` with each other, `plain` and `gate` with each other.

| `type` | keys | state |
|---|---|---|
| `plain` | | `[batch, tokens, dim]`; `y + gate * branch`, no parameters |
| `gate` | | `[batch, tokens, dim]`; `y + gate * sigmoid(W y + b) * branch`, a `dim x dim` matrix and a bias per sublayer (weak noise, bias -2) |
| `mhc` | `streams` (>= 2, default 4), `sinkhorn_iters` (default 20) | `[batch, tokens, streams, dim]`; a pre-mix of the streams before every sublayer (then the same modulation), a post-scale of the branch and a doubly stochastic mix of the streams after it (arXiv:2512.24880); a learned sigmoid mix reads the streams out before the final norm of the text layers and before the head |

| `static` | `streams`, `sinkhorn_iters` | the layout of `mhc`; the same pre-mix, post-scale and doubly stochastic mix, but the mappings are learned constants and not functions of the state: no projection of the flattened streams per sublayer, so it is the cheap one (at 2K a dynamic `mhc` reads the whole state several times per sublayer) |

A block has a connection per sublayer (attention, the depthwise convolution, the shared expert, every iteration of the inner loop, the output convolution).
Memory of the state grows with `streams`. A checkpoint of the `plain` scheme loads into a model with the others (`strict=False`): the connections are new keys.

## `effort`

Named presets of the loops: how many iterations a step of the sampler runs. The time of a step grows with them (measured on a GTX 1080 for `v0id-img-ref`, the
trunk alone at 512 x 288: 56 ms low, 110 ms medium, 214 ms high, 368 ms xhigh; at 1280 x 720: 251, 484, 908, 1477 ms).

| key | default | |
|---|---|---|
| `default` | `medium` | the level used when a call names none |
| `levels` | null | `{name: {outer, inner}}`: `outer` passes of the trunk and `inner` iterations of the inner loop of every block; null inside a level: as configured for inference (`loops.infer`, `blocks[].loops.infer`) |

With `levels: null` the levels are derived: `low` one outer pass, `medium` as configured, `high` and `xhigh` one and two more iterations of both loops than
configured for inference. `outer` smaller than trained is what the deep supervision trains (a head after every pass); more than trained reuses the iteration
embeddings, routers and biases of the last trained one, so it is an extrapolation unless the model was trained with `train.effort_mix`. `edit_img.py --effort`,
`chat.py /effort`, the field `effort` of the server and the page choose a level; `outer` and `inner` given directly win.

## `ple`

Per-layer embeddings of Gemma 3n (`model/ple.py`): `dim` is the width of the vector a layer reads. After a layer
`x + RMSNorm(W_out(gelu(W_gate x) * p_l))`, `p_l` the vector of the layer. The text layers get `p_l` from the table of their token ids and the projection of
the embedding (`PerLayerEmbeddingBank`); a block has no token ids, so its `p_l` is the normalized projection of the initial state of its tokens
(`TrunkPLE`, no table). The output norm starts as weak noise. `text_layers.ple` and `blocks[].ple` (default true) choose which layers read.

## `bank`

| key | default | |
|---|---|---|
| `orders` | `[2, 3]` | n-gram orders |
| `heads_per_order` | 8 | hash heads of an order |
| `table` | 16384 | rows of the first head; every head has a table of its own with the next distinct prime number of rows (`head_sizes`) |
| `seed` | 0 | of the multipliers of the hash |
| `row_dim` | 64 | `d_h`, width of a row |
| `read_dim` | 64 | `d_r`, width of the extract that enters an expert |
| `top_k` | 4 | `k_m`, slots read per token |
| `bias_lr` | 0.001 | step of the balancing bias of the slots |

The addressing is that of deepseek-ai/Engram for one layer (see the tests against its reference file).

## `vbank`

A second memory, separate from `bank`: its slots are addressed by the n-grams of the command crossed with codes of the latent of the source token, so a row stores a
hint for "this command on this content". The codes are the signs of the principal components of the latent (found once from the first `train.vbank_fit` samples of
the cache at the start of training and kept in the checkpoint). A token has up to four keys (`keys`): `fine`, its fine code; `ahead`, its coarse code with those of its
right and lower neighbours; `behind`, with those of its left and upper neighbours; `frame`, its coarse code with the code of the whole frame. The whole construction (the n-grams of the command, the codes, the keys, the slots, the read, the balancing) is written out in
[math.md](math.md), section 6 (VGRAM).

| key | default | |
|---|---|---|
| `fields` | `{scene: 3, edit: 8, not: 3, note: 2}` | how many n-grams of a field are crossed with the codes (the whole field, then its bigrams, then its trigrams); 0 drops a field; the field must be in the prompt |
| `keys` | `[fine, ahead, behind, frame]` | which keys of a token are crossed with the n-grams; each costs `fields x heads` candidates per token |
| `heads` | 2 | independent hashes of every (n-gram, key) |
| `table` | 16384 | rows of the first table; every (key, head) has a table of its own with the next distinct prime number of rows (`vbank_sizes`) |
| `seed` | 0 | of the salts of the hash |
| `row_dim`, `read_dim` | 64, 64 | width of a row and of the extract that enters an expert |
| `top_k` | 8 | slots read per token, of the `K` candidates |
| `bias_lr` | 0.001 | step of the balancing bias of the slots |
| `coarse_bits`, `fine_bits`, `frame_bits` | 6, 12, 3 | bits of the coarse code and of the fine code of a token (`coarse_bits <= fine_bits <= min(30, channels of a token)`), bits of the code of the frame |

The candidates of a token are `K = sum(fields) * len(keys) * heads` slots (at most 256). A block reads the bank with `blocks[].vmemory`; its experts then get the extract of
the text bank (if `memory`) followed by that of the visual bank, so `mem_proj` is as wide as both together.

## `blocks[]`

| key | default | |
|---|---|---|
| `attn` | null | `{heads, kv_heads, head_dim, kv_from}` of a bidirectional GQA that reads the prefix; `head_dim` must equal `sum(rope.axes_dims)`; null: no attention in the block. `kv_from`: the index of an earlier block with an attention of its own; this block then has only queries, a gate and an output, and reads the K/V that block computed (those of the prefix, of the noisy tokens with RoPE, and its sink key); `kv_heads` and `head_dim` must match |
| `ple` | true | the block reads its per-layer embedding (when the config has `ple`) |
| `dw.dilation` | 1 | dilation of the two depthwise 3 x 3 convolutions of the block |
| `shared` | null | `{hidden}` of the shared expert (the kind of `ffn.kind`, no memory, no time offsets); null: none |
| `ffn.kind` | `swiglu` | `swiglu` or `swimglu` (also the kind of the shared expert) |
| `ffn.hidden` | 256 | width of a routed expert |
| `ffn.experts` | 16 | routed experts |
| `ffn.top_k` | 4 | `1 <= top_k <= experts` |
| `ffn.min_new` | 1 | experts of an iteration that must not be in the set of the previous one (`1 <= min_new <= top_k`, `experts >= top_k + min_new`; used when the block runs 2 or more iterations) |
| `ffn.router_bias_lr` | 0.001 | step of the balancing bias of every (iteration, expert); the bias is added to the router logits normalised to unit rms over the experts, so a step is in those units |
| `loops` | 1 | the inner loop `R_in`: an integer or `{train, infer}` |
| `ssm` | null | `{rank, state}` of the SSM state along the iterations (`rank <= dim`, needs `loops >= 2`); its read goes to the router of the next iteration and, scaled by a learned vector, into the residual |
| `memory` | true | the experts read the extract of the bank (needs `bank`) |
| `vmemory` | false | the experts also read the extract of the visual bank (needs `vbank`) |
| `residual` | null | the residual type of this block; null: the type of the config. Must have the layout of the state of `residual.type` (`mhc`/`static`, or `plain`/`gate`) |

Iterations beyond the trained ones (`infer > train`) reuse the iteration embedding, the router and the bias of the last trained one.

## `flow`

`steps` of the Euler sampler (the schedule of FLUX.2: `linspace(1, 1/steps, steps)` shifted by `mu` of `compute_empirical_mu`); `sigma` of
training: `logit_normal` with `mean`, `std > 0`.

## `train` (optional)

Defaults of the flags of `train.py` (`training/imgtrain.py` for `arch: v0id-img`); a flag wins. Not part of the model: `load_config` drops it and it is not stored in checkpoints (the training
section used is stored next to the checkpoint). An unknown key is an error, also inside `empty_rate` and `loss`.

| key | default | |
|---|---|---|
| `stage` | `base` | `base`: the source is the target, any photos; `sft`: pairs made by the teacher |
| `optim` | `adamw` | `adamw`, `muon`, `adamwqat` (NVFP4 QAT of the experts, shared experts and attention) |
| `steps`, `warmup` | 10000, 200 | `0 <= warmup < steps` |
| `batch_size`, `grad_accum` | 1, 4 | |
| `crop` | `[512, 288]` | `[width, height]` of the training crop in pixels, multiples of 16 |
| `lr`, `muon_lr`, `weight_decay`, `clip` | 3e-4, 0.02, 0.01, 1.0 | the learning rate decays with a cosine to 10% after the warmup |
| `empty_rate` | `{scene: 0.5, not: 0.5, note: 0.5}` | `scene`: the share of examples whose caption is dropped in training; `not`, `note`: the share of programs without a negation or a strength (applied by `prepare`) |
| `loss` | `{fm: 1.0, color: {lab: 0.5, de: 0.5, stats: 0.25, sigma_cut: 0.5, crop_tokens: 16}, stat_head: 0.1, align: 0.1}` | the coefficients of the losses |
| `checkpoint` | `block` | gradient checkpointing of the blocks: `block` or `none`. With `block` the dense weight that a SwiMGLU expert makes of its NVFP4 codes inside a call (and the four copies with the masks) is made again in the backward too, not kept for every expert of every iteration |
| `qat_grad` | null | `adamwqat`: the gradient of an NVFP4 weight is float32 until the step (`null`) or FP8, `e5m2` or `e4m3`, a byte per value and a scale (a quarter of the memory of the gradients: 0.14 GiB less at 125M, summed over the micro-steps as float32 one layer at a time) |
| `park_encoders` | true | with a manifest: C-RADIO and the encoder of the VAE (together about 0.9 GiB at 125M) wait in pinned RAM and are on the card only while they make a record; the card goes to the builder of the pool and to the step of training one at a time, in the order of asking. About 1 GiB less at the peak, about a tenth slower; `false` keeps them on the card |
| `effort_mix` | null | `{level: share}`: every step of training draws an effort by its share and runs the loops of that level, so the iterations beyond the trained ones are trained (e.g. `{low: 1, medium: 2, high: 1}`). The levels must be efforts of the model and not run fewer inner iterations than the blocks were configured for in training |
| `cache_in_ram` | false | read the whole cache (both splits, as stored: fp16) into memory at the start instead of one `npz` per sample; about 1.3 MB per sample at 512 x 288 with C-RADIO features, so for sets that fit |
| `prefetch` | 10 | on CUDA, `threads` workers make the next batches on the CPU (read the sample, ids, slots of the banks, hashes of the n-grams) and keep `prefetch` batches per worker ready in memory; 0: the loader default |
| `vbank_fit` | 256 | the first samples of the cache whose source latents give the principal components of the visual bank (skipped when the checkpoint given by `--init` already has them) |
| `kernels` | true | on CUDA the blocks run the training kernels (`primitives/cuda/train/`, `model/fused.py`): the same numbers, about twice as fast, less activation memory. Needs nvcc and sizes the kernels take (below); `false`: PyTorch |
| `validation_fraction`, `eval_every`, `eval_examples`, `patience`, `log_every` | 0.02, 500, 64, 8, 25 | `validation_fraction`: the share of the photos for validation by the hash of each; used by `--split-val` (it moves them into `photos/val/`), by `--make-manifest` for a folder without `val/`, and by `--prepare`; a manifest records the split, so a run from it does not read this key. `eval_examples`: validation examples per evaluation (0 = all); `patience`: evaluations without an improvement of the flow loss before the run stops (0 = never) |
| `seed`, `threads` | 42, 2 | |
| `vae`, `radio` | null | where the two frozen networks are: a folder (`python fetch.py train` makes `data/models/FLUX.2-klein-4B` and `data/models/C-RADIOv4-SO400M`) or a hub id; null takes the hub id of the default. A path that is not there says which `fetch.py` item to run. `--vae` and `--radio` win |
| `trust_remote_code` | false | C-RADIO runs the code of its repository: `true` says you read it (`--trust-remote-code` and `--no-trust-remote-code` win). The shipped configs leave it `false` |
| `presets` | null | a YAML file of your own presets, each a command that makes the target from the source (`--make-manifest`, `--prepare`; [guide.md](guide.md) "Your own presets"); a manifest keeps them |
| `manifest`, `photos` | null | the sft data without pairs on disk: a manifest of `--make-manifest` (a hash, a program and prompts per record) replaces `cache`; `photos` is the folder of the photos when it is not where `manifest.sources.json` says |
| `pool`, `rotate` | 100, 1 | with a manifest: records held in memory (the source, the teacher's result, their latents and features) and how many of them are replaced per batch; a record is drawn `batch_size / rotate` times on average, a larger `rotate` builds records that are never drawn |
| `random_crop` | true | with a manifest: the training crop sits at a point of what the photo overflows it by, drawn from `(seed, position)` (a record that comes again in the next epoch shows another part of a photo that is not 16:9), not at the centre; the validation set is always cut at the centre. `false`: the centre. `--no-random-crop` |
| `source_jitter` | 0.5 | with a manifest: the share of records whose source gets a mild random change of tone and colour (one to three of exposure ±1 EV, contrast ±0.4, saturation ±0.5, warmth ±0.5, tint ±0.4) before the program of the record is applied; the teacher then makes the target from the changed source, so it stays exact. Drawn from `(seed, position)`; the validation records are never changed. `0`: off. `--source-jitter` |
| `prompt_noise` | 0.3 | with a manifest: the share of draws in which the command is typed differently (the case, a full stop or an exclamation mark, a polite or filler opening such as "please" or "пожалуйста"); what it says does not change. The vocabulary is trained on such variants too. Never in validation. `--prompt-noise` |
| `cache`, `tokenizer` | null | the folder of `--prepare` and the file of `--build-tokenizer`, so that the modes need no flag for them |
| `out` | null | the run folder of training (in the other modes `--out` is a report or a file and has no default); null: `runs/img-STAGE-NAME-TIME`. Paths are relative to the folder `train.py` is run in |

## Constraints that matter

* `head_dim` is the same in all attention blocks and equals `sum(rope.axes_dims)`; `heads * head_dim` need not equal `dim`;
* NVFP4 QAT quantizes a layer only if its input width is a multiple of 64 (`dim`, `ffn.hidden` of the up projections, `read_dim`, the `W` of SwiMGLU);
  the others stay dense;
* the train crop is a multiple of 16 pixels and the token grid of a picture is `(H / 16) x (W / 16)`;
* a stat vector has 3815 numbers, so `W_S` has `3815 * K * dim` weights;
* the CUDA kernels load 16 bytes at a time: `dim`, `ffn.hidden`, `shared.hidden`, `bank.read_dim`, `vbank.read_dim`, `ssm.rank` and `ssm.state` must be multiples of 4 (8 for a half
  model); `ffn.experts <= 256`, `ffn.top_k <= 16`, `ssm.state <= 16`. `enable_kernels()` says which size is wrong; the PyTorch path takes any size.

## Shipped configs

Parameters are those with `radio.dim = 1152` (`python -m model.budget configs/*.yaml` prints them with the FLOPs of a step of the sampler, from the config alone).

The ladder is named as a mixture of experts: `total-Aactive`. Active parameters are what a token meets in one iteration of the inner loop: the blocks without their experts, `top_k` of
the `experts`, the router of one iteration, the layers that read and write every token; the tables of the banks, the embeddings and the layers of the prompt are not counted, nor is the
reuse of the weights by the loops (the FLOPs show that). Every config of the ladder is a schedule: where the attention is and which blocks share its K/V, SwiGLU or SwiMGLU,
how many iterations of the inner loop, which residual (`static` nearly everywhere, dynamic `mhc` in a few blocks), PLE, and which memory a block reads. The comment at the head of
each file says why. None of them has been trained; the sizes and the FLOPs are those of the model.

| config | params | active | what it is |
|---|---|---|---|
| `v0id-img-test` | 4M | | every feature at toy size (toy VAE, toy RADIO) for the tests and smoke runs |
| `v0id-img-125m-a35m` | 121M | 32M | 8 blocks of width 512, attention in the 3rd and 6th (shared K/V), 2 streams; for an 8 GB card |
| `v0id-img-250m-a60m` | 236M | 57M | 10 blocks of width 768, attention in the 4th, 7th, 10th on one set of K/V, 4 streams |
| `v0id-img-500m-a100m` | 508M | 101M | 12 blocks of width 1024, attention in four blocks on two sets of K/V, 4 streams |
| `v0id-img-1b-a170m` | 1047M | 160M | 14 blocks of width 1280, attention in five blocks on two sets of K/V, 56 experts per block |
| `v0id-img-2b5-a250m` | 2558M | 254M | 20 blocks of width 2048 for pictures of 2K (9216 tokens): attention in five blocks on three sets of K/V, 96 experts, 128 candidates of the visual bank per token |
| `v0id-img-ref` | 141M | 40M | the reference scheme: 6 blocks, attention in the 3rd and 6th, SwiGLU experts in blocks 1, 2, 5, 6 and SwiMGLU in 3, 4, inner loop 3 with an SSM state, outer loop 2, bank |
