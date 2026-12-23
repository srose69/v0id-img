# v0id-img

**Edit a picture with a sentence: a looped mixture-of-experts denoiser in the latent space of FLUX.2, trained on a YAML you write, run from one file on kernels built for exactly that model.**

v0id-img reads the source picture with a frozen VAE and C-RADIO and draws the result with a small denoiser made of v0id parts: mixture-of-experts layers, an n-gram
memory that pulls different things for different prompts, an inner loop of experts and an outer loop of the whole trunk. The first task is to reproduce a
processing (a preset, a LUT, an exposure curve) from its name; after training the teacher is not needed.

**Train it on your own presets.** A preset is a command: ImageMagick, a LUT through ffmpeg, a script of yours, anything that makes one picture from another. Put it in a YAML file with what a person
would say for it (`--presets my.yaml`), and the model learns to reproduce it from a sentence, blended with other presets, weakened, with a negation ("do not change the colors"); from then on the
sentence is all you need. The built-in presets are lists of operations that the teacher runs exactly on Lab. See [docs/guide.md](docs/guide.md).

Around it is the whole path from photos to a page you can open:

- training with AdamW, Muon or 4-bit (NVFP4) quantization-aware training, on CUDA kernels with their own backward
- a single-file model format
- a local server with a page in the browser: the source on the left, the result on the right, replaced at every few steps of the sampler

P.S: I❤️⭐️

> [!NOTE]
> **Status.** The whole path runs and is tested: the prompt, the trunk with its memories, the kernels (forward and backward), training, the `.srs` file, the server. What is **not** done:
> no model of the ladder has been trained to quality on real photos, and the speeds below are measured on a GTX 1080 with
> random weights. The mathematics is written out in [docs/math.md](docs/math.md).

## License

**Apache License 2.0 with Commons Clause 1.0**, see [LICENSE](LICENSE).

> [!NOTE]
> Source-available, not OSI open source.
> Commons Clause forbids selling a product or service whose value comes entirely or substantially from v0id-img, paid hosting and support included.
> Other commercial use is allowed. Keep the license and attribution notices, Commons Clause among them.

<details>
<summary><b>Features</b></summary>

**Prompt**

- Four fields: the scene, the command, what not to do, details such as the strength. Colours are written as hex codes (`tint towards #ff8800 by 0.4`).
- A block of 100 statistics tokens of the source (percentiles, Lab moments, white balance, histograms, 32 levels each) and 4 continuous statistics tokens.
- The special tokens of the prompt sit after the 33 of Qwen4 in one list ([training/chatml.py](training/chatml.py)); text in a field never produces one.
- Two causal text layers read it once per picture; the result is cached for every step of the sampler.

**Trunk**

- The state is the grid of latent tokens of FLUX.2 (16 × 16 pixels each); the source enters by position, as its latent plus its C-RADIO features.
- Blocks of attention (every third; a sink key, a sigmoid gate, a prefix that never sees the noisy tokens), a depthwise 3 × 3 convolution, a shared expert, the inner loop
  and a second convolution.
- adaLN modulation from the time and the iteration number, with a gate on every sublayer that starts open (`init.gate_std`); the matrices of the exits start as weak noise, not zeros.
- Flow matching, the sampler and the schedule of FLUX.2.

**Experts and memory**

- Routed experts, SwiGLU or SwiMGLU (one shared weight and four binary masks) per block; routers with aux-loss-free balancing, one per iteration; their logits are normalised over the experts and the chosen
  experts are weighed by a softmax of them, so no weight saturates.
- **ToPE**, the time as a rotation: the noise level, the round of the outer loop and the iteration of the inner loop turn the channels of the router's input in pairs, as RoPE turns a head by its position
  ([docs/math.md](docs/math.md) §16). Which experts a token meets depends on the token and on when it is, and the time cannot make the choice independent of the token.
- The rule of new experts: from the second iteration at least `min_new` of a token's experts were not in the previous set.
- An n-gram bank as a memory of the prompt: the hashes of the prompt's 2- and 3-grams give candidate slots, a router per block weighs them, the best four enter the
  experts as an addition to the value branch (`mem_proj`, so the memory can steer what passes the gate).
- A second, visual bank: slots addressed by the n-grams of the command crossed with codes of the latent of the source token (signs of its principal components, with its
  neighbours, with the code of the frame), made once per picture. A block chooses which of the two memories it reads.
- A low-rank SSM state carries what an iteration learned to the next one: its read, normalised, goes to the router and, through a learned scale, into the residual.

**Loops and effort**

- An inner loop per block and an outer loop of the trunk, any number of iterations, `{train, infer}` for each; a head and a loss after every outer pass.
- Effort levels (`low`, `medium`, `high`, `xhigh` or your own) are numbers of loops per step: more effort, more iterations, more time. `train.effort_mix` trains with a random
  effort so that the extra iterations are trained and not extrapolated.

**From the text model v0id**

- Residual types: `plain`, `gate`, `mhc` (several streams, a Sinkhorn-normalized mixing matrix) and the cheap `static` (the same streams, learned constant mappings);
  a block may choose its own type, so dynamic `mhc` can sit in a few blocks and `static` in the rest.
- Per-layer embeddings (`ple`) in the text layers and in the blocks.
- `kv_from`: a block reads the K/V of an earlier one.

**Data**

- A teacher of operations on Lab (exposure, contrast, fade, saturation, hue, warmth, tint, split tone, vignette, grain, sharpness, and presets made of them), exact in numpy; the ones ImageMagick has can run through it (`--engine imagemagick`). The target is made, not guessed.
- Your own presets: a preset can be a command (ImageMagick, a LUT through ffmpeg, G'MIC, darktable with an `.xmp`, a script) that you describe in a YAML file with what a person would say for it; it is sampled,
  blended and negated like the built-in ones ([docs/guide.md](docs/guide.md), "Your own presets").
- Commands from a grammar in two languages, with strength and a built negation: the named component of the target is fixed to the source's, and every source meets the
  same command with different negations.
- Photos are split into train and validation before the programs and the crops are made; some combinations of commands are held out.

**Training**

- Two stages: `base` (the source is the target, any photos) and `sft` (pairs from the teacher).
- Losses: flow matching on every outer pass, colour (Lab, ΔE76, statistics) at low noise, a statistics head, an alignment of the routes with the command.
- Optimizers: AdamW, Muon (hidden matrices) with AdamW for the rest, `adamwqat` (NVFP4 weights trained in place without a master copy, `e4m3` or `ue5m3` scales).
- Everything in one YAML: the blocks, the loops, the prompt, the bank and a `train:` section; a flag overrides it.
- A start from the experts of a SwiGLU mixture of experts (DSMoE): the width, the neurons and the output matrix are refitted on the tokens each expert got.
- Run directory with `best.pt`, `last.pt`, `train.log`, `history.jsonl`, `metrics.json`. `--init` starts from the weights of a checkpoint with a fresh optimizer and schedule; it is a
  fine-tune, not a resume ([docs/guide.md](docs/guide.md#7-pitfalls)).

**Model file**

- One `.srs` file: config, weights of the denoiser, tokenizer, and by default the files of the VAE and of C-RADIO (about 1.8 GB; `pack.py --no-full` leaves them out). Weight formats `fp32`,
  `fp16`, `nvfp4`; the masks are one bit per weight ([docs/guide.md](docs/guide.md#7-pitfalls)).
- It loads without PyTorch's training stack, without `mlops` and without a GPU.

**Kernels**

- CUDA kernels for the trunk, forward and backward, built for the architecture of the card on first use and cached by the hash of their sources.
- Every load is 16 bytes wide; no atomic adds of floats, so a run gives the same numbers every time.
- Matrix products stay cuBLAS and the NVFP4 layers, so QAT, autocast and gradient checkpointing work as before.
- About twice as fast as PyTorch for a training step, 1.6 to 2.1 times for inference, with a gradient that equals the autograd one to 1e-6.
- A block of inference is one generated call (the depthwise convolutions, the shared expert, every iteration of the inner loop with the text and the visual bank, the router, the
  experts, the SSM state; plain, static or dynamic mHC residual); the experts of a block are one grouped GEMM instead of a launch each.
- **NVFP4 experts at inference.** A bundle with NVFP4 weights keeps the experts at 4 bits on the card (`--fp4 auto`) and runs them on the GEMMs of NVFP4EffMA, in two modes
  (`--fp4-act exact` as the QAT of training computes, `int8` about 1.4 times faster with a little noise). A 2.5B model with 96 experts per block fits a 2K picture on an 8 GB
  card. The numerics: [docs/math.md](docs/math.md), part II.

**Running**

- `edit_img.py` for one picture, with the estimates of the picture written at every few steps.
- `chat.py` for a conversation of edits: the result is the next source; `/not`, `/scene`, `/note`, `/effort`, `/undo`.
- `serve.py --web` for the page: the source and the fields on the left, the result on the right, a button to download it, Stop; the API behind it streams the stages.

**Tests**

- Every kernel and its backward against the autograd of the expression it replaces; the whole model by the loss and the gradient of every parameter.
- The sampler against diffusers, the bank against the reference of Engram, the VAE round trip on the real weights.
- Every shipped config builds and takes a training step; the server is tested over HTTP, with a dropped connection and a second request that waits.

**Ready configs:** a toy, the 141M reference and a ladder named as a mixture of experts, 125M-A35M, 250M-A60M, 500M-A100M, 1B-A170M and 2.5B-A250M (for pictures of 2K),
listed in [docs/config.md](docs/config.md#shipped-configs).

</details>

## Edit a picture

```bash
pip install -r requirements.txt
python fetch.py train              # the FLUX.2 VAE and C-RADIO into data/models/ (they are not in a checkpoint); `python fetch.py --check` says what this machine lacks

python edit_img.py runs/img/best.pt in.png out.png --edit "apply warm_sunset, then exposure +0.5" --not "do not change the colors" --trust-remote-code
python edit_img.py model.srs in.png out.png --edit "tint towards #ff8800 by 0.4" --effort high --stages stages --preview-every 4 --trust-remote-code
```

`--trust-remote-code` is needed by every command that runs C-RADIO (the editing scripts, `--prepare`, `--evaluate`): its code runs only when you say so, and a file never says it for you.

Without `--vae` and `--radio` the two networks come from the files of a full `.srs`, else from where the training run kept them (a checkpoint records that), else from the hub by id. Pass
the folders `fetch.py` made to name others: `--vae data/models/FLUX.2-klein-4B --radio data/models/C-RADIOv4-SO400M`. C-RADIO's code runs only with `--trust-remote-code`, also from a bundle.

The sides of the picture are cut to whole tokens (16 px). `--effort` is a level of the model; `--outer` and `--inner` set the iterations of the loops directly.

An `.srs` with NVFP4 weights keeps its experts at 4 bits per weight on the card when `nvfp4effma` is installed, and runs them on its GEMMs (`--fp4 off` decodes them to dense weights
instead, `--fp4-act int8` trades a little noise for speed). The 2.5B-A250M config with random weights runs one pass over a 2K picture on an 8 GB card this way, in 15 to 18 s.

> [!IMPORTANT]
> The vocabulary of v0id-img has 49 special tokens of its own after the 33 of Qwen4. A tokenizer or a checkpoint of the text v0id does not fit; build the vocabulary with
> `--build-tokenizer`.

## Train it on your own photos

```bash
pip install -r requirements.txt && python fetch.py train
C=configs/v0id-img-125m-a35m.yaml            # its train: section names the VAE and C-RADIO folders of fetch.py; set trust_remote_code: true there after reading C-RADIO's code
python train.py --config $C --split-val photos/ --validation-fraction 0.1          # a tenth of the pictures (chosen by their hash) moves into photos/val/: the validation set
python train.py --config $C --make-manifest photos/ --out runs/data/sft.jsonl --stage sft --min-side 288      # a hash, a program and prompts per record: no pairs on disk
python train.py --config $C --build-tokenizer --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json
python train.py --config $C --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json --out runs/img --trust-remote-code
python train.py --config $C --prepare photos/val --cache runs/val-cache --validation-fraction 1 --stage sft --trust-remote-code      # a cache of the validation photos, for --evaluate
python train.py --config $C --evaluate runs/img/best.pt --cache runs/val-cache --out runs/report --trust-remote-code
```

The paths of the models, of the cache, of the tokenizer and of the run folder can be written in the `train:` section of your YAML (`vae`, `radio`, `trust_remote_code`, `cache`, `tokenizer`,
`out`) and then dropped from the commands; a flag wins. The editing scripts (`edit_img.py`, `chat.py`, `serve.py`) read no YAML: they take `--vae` and `--radio`.

The experts can start from a donor, a mixture of experts of SwiGLU experts (DSMoE), instead of from noise. `fetch.py` downloads the donor, the VAE it was trained with and its code;
`--capture-donor` runs the donor over your photos and writes the experts and the tokens each of them received; `--init-donor` turns that into the starting checkpoint, with every
transplanted expert written for the unit-rms inputs of the trunk and brought to the output range of a fresh one (the donor must be at least as wide as the model: DSMoE-B is 768 wide):

```bash
pip install -r requirements-donor.txt && python fetch.py donor-b donor
python train.py --config $C --capture-donor data/models/DSMoE-B-E16 --images photos/ --out runs/donor.pt
python train.py --config $C --init-donor runs/donor.pt --tokenizer runs/tok/tokenizer.json --out runs/init.pt --radio-dim 1152
python train.py --config $C --cache runs/cache --tokenizer runs/tok/tokenizer.json --init runs/init.pt --out runs/img
```

A first run on any photos is the identity (`--stage base`: the source is the target, the command says there is nothing to do); the pairs of the teacher (`--stage sft`) continue
from it. The stage of a run is that of its data; `--init` takes the weights of the first run and starts a new optimizer and schedule (it is not a resume). Both stages are streamed the
same way, from a manifest, and share one vocabulary (trained on the sft manifest, which says more words):

```bash
python train.py --config $C --split-val photos/ --validation-fraction 0.1
python train.py --config $C --make-manifest photos/ --out runs/data/base.jsonl --stage base --min-side 288
python train.py --config $C --make-manifest photos/ --out runs/data/sft.jsonl --stage sft --min-side 288
python train.py --config $C --build-tokenizer --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json
python train.py --config $C --manifest runs/data/base.jsonl --tokenizer runs/data/tok.json --out runs/base-run --trust-remote-code
python train.py --config $C --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json --init runs/base-run/best.pt --out runs/sft-run --trust-remote-code
```

Nothing is made up front. A manifest holds, per record, the hash of a photo, whether it is validation, the program of the teacher and several phrasings of its command (a hundred photos
are 320 KB; the pairs would be gigabytes), and the pairs are made while training from a pool of 100 records in memory that slides over the dataset. All of it is a function of the manifest and
`train.seed`, so a step can be repeated. The photos are any folder of `.png .jpg .jpeg .webp .avif .bmp .tif .tiff` (subfolders are searched; a flat folder with each file named by the
sha256 of its bytes is the simplest to keep, and two files of the same bytes are one photo); `--split-val` moves the validation share into `photos/val/` and a manifest takes the split from that
folder; `--min-side` leaves out photos that the crop would have to scale up; the crop of a record sits at a drawn point of what the photo overflows it by, not at the centre
(`train.random_crop`; the validation set is cut at the centre). Two more variations are drawn the same way: a mild random change of the tone and colour of the source before the teacher
makes the target (`train.source_jitter`: the label stays exact, and the model learns the operation rather than the photos) and the way a command is typed (`train.prompt_noise`: case,
punctuation, "please"); neither touches validation. The prompts of the presets are written from what each preset does, not from its pictures; the vocabulary is trained
on them, and `--init` carries a checkpoint made with another vocabulary over by the string of each token. `--prepare` (a cache of pairs on disk) still works, and is what `--evaluate` reads.

A long run goes in the background; the log of a run is `<out>/train.log`. A shell alias for `python` is not seen by `nohup`: give it the interpreter's path.

```bash
nohup /path/to/python train.py --config $C --cache runs/cache --tokenizer runs/tok/tokenizer.json --out runs/img > runs/stdout.log 2>&1 &
tail -f runs/img/train.log          # appears after the model and the cache are loaded
```

How the examples are made:

- **Exact targets.** A pair is a photo, a command and what the teacher's program made of it; the target is not a guess.
- **A command and its negation.** The same photo meets the same command with and without a protected component, so the model must read the field.
- **Honest validation.** A photo is in train or in validation, never both, and some combinations of commands are only in validation.
- **A first stage without a teacher.** `--stage base` trains the identity on any photos before the pairs.

> [!TIP]
> `--trust-remote-code` lets the code of the C-RADIO repository run (it extracts the features of the source): read it first. It needs `timm` (and `setuptools` on Python 3.12), which
> `requirements.txt` names; `python fetch.py --check` looks for every library of the VAE and of C-RADIO in the interpreter you run it with.
> `--radio DIR` and `--vae DIR` take the folders `fetch.py` made (or a hub id). Without RADIO use a config with `radio: null`.
> For 4-bit weights trained as 4-bit set `optim: adamwqat` in the `train:` section (CUDA, `mlops-optimizers`); the shipped configs of the ladder do.
> `train.effort_mix` trains with a random number of loops, so that `--effort high` is not an extrapolation.
> `train.cache_in_ram` keeps the whole cache in memory, `train.prefetch` makes the next batches on the CPU while the card computes.

The reference config takes 2.1 GiB for a step of the trunk at 512 × 288 with checkpointing by blocks on a GTX 1080. For training the configs of the ladder are sized for 8 GB (125M-A35M)
to 48 GB and more (2.5B-A250M); none of them has been trained yet. Running a trained NVFP4 model needs far less (see above).

## In the browser

```bash
python pack.py runs/img/best.pt                       # -> runs/img/best.srs, with the VAE and C-RADIO inside (--no-full: without)
python serve.py runs/img/best.srs --web --open --trust-remote-code        # http://127.0.0.1:8000/
```

A black page with purple frames: on the left the source picture (choose, drop or paste), the four fields of the prompt with their token budgets, the effort and the
settings; on the right the result. While the sampler runs the picture is replaced by its estimate every few steps (you choose how often, 0 for the end only) and by
the finished one at the end. **Download** saves what is shown, **Stop** ends the run.

The same server is an API without the page. `POST /api/edit` streams JSON lines (`queued`, `start`, `step`, `stage`, `done`, `error`); see the head of [serve.py](serve.py).

> [!WARNING]
> The server computes one picture at a time and listens on `127.0.0.1` unless you pass `--host`. Behind another address use `--api-key`.

## Why

- **Compose, don't fork.** A different task needs a different net: change the YAML, not the code.
  - blocks with their own attention, experts, loops, SSM state and memory
  - residual types, per-layer embeddings, shared K/V between blocks
  - effort levels, from one outer pass to as many as you want to pay for
- **Exact data.** The teacher is a set of operations, so a target is made, not found; the negation field is built from the grammar.
- **Ship one file.** `pack.py` writes an `.srs`: config, the denoiser's weights (fp32, fp16 or NVFP4; masks at 1 bit per weight), tokenizer and the files of the frozen VAE and C-RADIO, so the one file is the whole pipeline (`--no-full`: the denoiser alone, the networks then come from the hub or from folders you name).
- **Kernels fitted to the model.** They are built for the card and the sizes, cached by the text of their sources and compared with PyTorch on every run of the tests.
- **A page, not a notebook.** `serve.py --web` is one command and one file of HTML; nothing leaves your machine.
- **Hackable at every level.** A kernel is a small file with its backward next to it in `primitives/cuda/train/`.

## Seven configs, one codebase

A toy that runs the whole path on a CPU in a minute (a toy VAE and a toy RADIO):

```yaml
arch: v0id-img
dim: 128
embedding_dim: 64
rope: {axes_dims: [8, 8, 8, 8]}
vae: {name: toy, latent_channels: 4}
radio: {name: toy, dim: 24}
prompt: {fields: {scene: 8, edit: 8, not: 4, note: 4}}
text_layers: {count: 2, heads: 4, kv_heads: 2, hidden: 128}
modulator: {bottleneck: 32}
loops: {train: 2, infer: 3}
bank: {orders: [2, 3], heads_per_order: 2, table: 256, row_dim: 16, read_dim: 16, top_k: 2}
blocks:
  - {attn: {heads: 4, kv_heads: 2, head_dim: 32}, shared: {hidden: 64}, ffn: {kind: swiglu, hidden: 48, experts: 6, top_k: 2}, loops: 3, ssm: {rank: 16, state: 4}}
  - {dw: {dilation: 2}, shared: {hidden: 64}, ffn: {kind: swimglu, hidden: 48, experts: 6, top_k: 2}, loops: {train: 3, infer: 4}, ssm: {rank: 16, state: 4}}
```

The same trunk with hyper-connections, per-layer embeddings, a block that reads the K/V of the first one and its own levels of effort:

```yaml
residual: {type: mhc, streams: 4}
ple: {dim: 128}
effort:
  default: medium
  levels: {low: {outer: 1}, medium: {}, high: {outer: 3, inner: 4}, xhigh: {outer: 4, inner: 6}}
blocks:
  - {attn: {heads: 6, kv_heads: 2, head_dim: 128}, ffn: {kind: swiglu, experts: 16, top_k: 4}, loops: 3}
  - {attn: {heads: 6, kv_heads: 2, head_dim: 128, kv_from: 0}, ffn: {kind: swimglu, experts: 16, top_k: 4}, loops: 3}
```

| shipped config | parameters | active | what it is |
|---|---|---|---|
| `v0id-img-test` | 4M | | every feature at toy size, for the tests and smoke runs |
| `v0id-img-125m-a35m` | 121M | 32M | 8 blocks of width 512, attention in two, 2 streams: for 8 GB |
| `v0id-img-250m-a60m` | 236M | 57M | 10 blocks of width 768, attention in three blocks on one set of K/V |
| `v0id-img-500m-a100m` | 508M | 101M | 12 blocks of width 1024, attention in four blocks on two sets of K/V |
| `v0id-img-1b-a170m` | 1047M | 160M | 14 blocks of width 1280, attention in five blocks, 56 experts per block |
| `v0id-img-2b5-a250m` | 2558M | 254M | 20 blocks of width 2048 for pictures of 2K: attention in five blocks on three sets of K/V, 96 experts |
| `v0id-img-ref` | 141M | 40M | the reference: 6 blocks, attention in the 3rd and 6th, SwiGLU experts in blocks 1, 2, 5, 6 and SwiMGLU in 3, 4, inner loop 3 with an SSM state, outer loop 2, bank |

"Active" is what a token meets in one iteration. Each config of the ladder starts with a comment that says where the attention is and why, which blocks are SwiGLU and which
SwiMGLU, how many iterations of the inner loop each block runs, and which residual and which memory it uses.

Every key and constraint: [docs/config.md](docs/config.md). How it works: [docs/guide.md](docs/guide.md). The mathematics (the looped time-conditioned experts, the text bank, VGRAM, the residual families, the objective, NVFP4): [docs/math.md](docs/math.md).

## Quick start

```bash
pip install -r requirements.txt
python fetch.py train                                     # the VAE and C-RADIO into data/models/, which the configs name; `python fetch.py --check` looks for what is missing

python train.py --config configs/v0id-img-125m-a35m.yaml --split-val photos/ --validation-fraction 0.1
python train.py --config configs/v0id-img-125m-a35m.yaml --make-manifest photos/ --out runs/data/sft.jsonl --stage sft --min-side 288
python train.py --config configs/v0id-img-125m-a35m.yaml --build-tokenizer --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json
python train.py --config configs/v0id-img-125m-a35m.yaml --manifest runs/data/sft.jsonl --tokenizer runs/data/tok.json --out runs/img --trust-remote-code

python pack.py runs/img/best.pt                           # --dtype fp16 | nvfp4 | auto; --no-full leaves the VAE and C-RADIO out
python edit_img.py runs/img/best.srs in.png out.png --edit "apply vivid" --trust-remote-code
python chat.py runs/img/best.srs photo.png --out-dir edits --trust-remote-code
python serve.py runs/img/best.srs --web --open --trust-remote-code
```

> [!TIP]
> Batch size, steps, learning rate, the crop and the weights of the losses live in the `train:` section of the model YAML ([docs/config.md](docs/config.md#train-optional)); a flag overrides it.

## Make it yours

- **Tune a kernel.** Edit a file in `primitives/cuda/train/` or `primitives/cuda/img/`. The cache key includes their text, so the next run rebuilds. `pytest tests/test_img_fused.py` compares the result with PyTorch.
- **Add a kernel.** Write it with its backward, add its signature to `TRAIN` in `dynamik/cuda_img.py`, wrap it in an `autograd.Function` in `model/fused.py` and add its comparison to the test.
- **Add a block feature.** `model/` holds the PyTorch definition and `model/config.py` the config schema; the kernels take the resolved config.
- **Add a preset of your own.** A command that makes the target from the source, in a YAML file with its phrasings: `python train.py --config $C --make-manifest photos/ --out m.jsonl --presets my.yaml`
  (check one with `python -m training.imgteacher my.yaml NAME photo.png result.png`; [docs/guide.md](docs/guide.md)).
- **Add an operation to the teacher.** `training/imgteacher.py`: an operation on Lab, its text in both languages and the component it belongs to for the negation.

## Contributing

Pull requests are welcome and get merged as fast as time allows. The bar is simple: it has to work and it has to be fast.

A faster kernel, a new operation of the teacher, a block feature or a better sampler all qualify when:

- `pytest tests` passes against the PyTorch model
- `python bench.py <config> --tokens 576` (inference) and `python bench.py <config> --train` (a step of training) are not slower than what it replaces; paste the tables in the pull request

## Layout

```
fetch.py        downloads the VAE, C-RADIO, donors and their code into data/models/, and checks the libraries they run on (training/imgfetch.py)
train.py        training of the image editor (arch: v0id-img goes to training/imgtrain.py)
edit_img.py     one picture, a checkpoint or an .srs
pack.py         checkpoint -> .srs
chat.py         a conversation of edits
serve.py        the local server and its API
web/            the page of serve.py --web
model/          the trunk: blocks, banks (bank.py, vbank.py), config.py, the kernels over tensors (kernels.py, fast.py, fp4.py, fused.py), donor.py (the experts from a SwiGLU donor),
                budget.py (`python -m model.budget`)
configs/        the YAML of the models: a toy, the reference and the ladder from 125M to 2.5B
kernels/        the generated kernels of a model with its sizes baked in (infer_*.cu, train_*.cu) and their libraries, one folder per model (v0id-img-ref's is kept)
training/       img*.py: the prompt, the codecs, flow matching, the losses, the teacher and the texts of its presets, the data (imgdata.py: a cache; imgsft.py: the manifest and the pool that
                streams it), the bundle, the session, the downloads and the capture of a donor; QAT, optimizers, the log
requirements*.txt   the libraries: the model and its pipeline; + the capture of a donor; + the tests
dynamik/        the build of kernels (nvcc, the cache, a file lock) and cuda_img.py, the generator and the loader of the kernels of v0id-img
primitives/     cuda/img/ and cuda/train/: the kernels of the trunk
text/           the tables of special tokens for the C text layer (gen_specials.py) and the layer itself
bench.py        the time of a pass of inference (PyTorch, the kernels, NVFP4) or of a step of training
docs/           guide.md (how it works), config.md (every key), math.md (the model end to end, its formulas, the numerics of NVFP4 and of the kernels)
tests/          pytest
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest                    # about 510 tests, about a minute and a half
pytest tests/test_img_fused.py tests/test_img_variants.py       # the kernels and the residual / PLE / kv_from variants
```

- `CUDA_VISIBLE_DEVICES=<gpu>` adds the kernels (`nvcc`), the NVFP4 experts of inference (`nvfp4effma`), and the NVFP4 QAT and the bundle of a QAT model (`mlops-optimizers` as well).
  Without `nvfp4effma` those tests are skipped and a bundle runs on dense weights.
- `python -m pytest tests/test_img_reference.py` compares the sampler, the VAE and the bank with diffusers and Engram; it needs diffusers, transformers and sympy, and the code of Engram
  (`python fetch.py tests`) and a test picture in `tests/reference/` (not in the repository; the tests that lack their reference are skipped).
- The capture of a donor is tested on a small donor built from the real code of the donor (`python fetch.py donor-code`); without it, or without diffusers and omegaconf, those tests are skipped.
- Kernel builds take a file lock (`dynamik/build.py`), so any number of workers may ask for the same kernels at once.
