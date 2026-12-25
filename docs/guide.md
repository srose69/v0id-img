# Guide

How v0id-img works, from the prompt to the kernels. Every config key is in [config.md](config.md); the mathematics is in [math.md](math.md): the looped trunk and its time-conditioned experts, the text bank, VGRAM (the visual n-gram bank), the families of residual connections, the objective, and the numerics of NVFP4 and of the kernels.

Contents: 1 the model · 2 training (the dataset, presets, losses, anchors, memory of the card, a donor, evaluating) · 3 the bundle · 4 running (the scripts, the NVFP4 experts, memory at inference) · 5 kernels · 6 numbers and limits · 7 pitfalls.
The implementation notes that are not mathematics (the format of NVFP4, the grouped GEMM, the memory of a large picture, the stream of samples) are in [notes.md](notes.md).

## 1. The model

```
fields p q m n ─ stats(x) ─▶ ids [256] ─ TextLayers ─▶ T [256 × d] ┐
source x ─ s(x) ─ W_S ───────────────────────────────▶ S [4 × d]   ┴▶ prefix P = [T; S]   (once per picture)

x ─ FLUX.2 encoder ─▶ z_x ─┐
x ─ C-RADIO ──────────▶ f_x ┼▶ y₀ = E_n(X_t) + E_s(z_x) + W_r f_x ─▶ R_out × { block₁ … block_L } ─▶ head ─▶ v̂
noise X_t = (1 − σ) z_y + σ ε ┘

Euler over σ ─▶ X₀ ─▶ FLUX.2 decoder ─▶ the edited picture
```

**The picture is the state.** The VAE of FLUX.2 turns a picture into a grid of 128-channel tokens (a token is 16 × 16 pixels). The source enters by position: its
latent and its C-RADIO features are added to the noisy token of the same cell, so the trunk never has to find which source pixel belongs to which cell.

**The prompt** has four fields: `p` the scene, `q` the command, `m` what not to do, `n` details such as the strength. They sit in a fixed 156-token text part
(a marker and a budget per field), followed by 100 tokens of statistics of the source (percentiles, Lab moments, white balance, histograms, each value one of
32 levels) and 4 continuous statistics tokens. Colours are written as hex codes. The text part is a small causal transformer (`text_layers`) that reads the prompt once per picture; the blocks attend to the result, and the padding of the prefix is masked.
The mean of its command tokens, normalised, is a vector `c` that also enters the trunk directly: into the time embedding, as a shift of the input of the shared expert of every block, and into the initial state of the trunk
([math.md](math.md) §1.3, §2), so the command reaches the picture without depending on what attention picks from the prefix.

**A block** is: attention (every third block; bidirectional over the noisy tokens and the prefix, with a sink key and a sigmoid gate), a depthwise 3 × 3
convolution, a shared expert, the inner loop, a second convolution. Every sublayer is `RMSNorm(y)(1 + scale) + shift` with a shift, scale and gate that come
from the time σ, the command and the iteration number, and its branch is added to the state by the residual connection.

**The inner loop** runs `R_in` times over the same experts. Every iteration has its own router, which sees the token and the SSM state of the previous iteration turned by
the time (ToPE: the noise level, the round and the iteration rotate the channels in pairs, as RoPE does a position; [math.md](math.md) §10), and must pick at least `min_new` experts that the previous iteration did not. Experts are SwiGLU or SwiMGLU (one shared weight and four binary masks)
and get a read of the memory, so one expert has two heads: it reads the picture and the memory. A low-rank SSM state carries what an iteration learned to
the router and the residual of the next one (its read is normalised, and enters the residual through a learned scale). The router normalises its logits over the experts and weighs the
chosen ones by a softmax, so no weight saturates. **The outer loop** runs all blocks again with the same weights and the same residual; a head after every pass is supervised.

**The memory** is an n-gram bank, shared by all blocks. The hashes of the 2- and 3-grams of the prompt give a few thousand candidate slots (the indices are
computed once per prompt); every block has a router that weighs them from the state and the time, and the best four enter the experts as `W_m r`. Different
prompts pull different rows, and nothing in the bank is tied to a word.

**The visual memory** (`vbank`) is a second bank, separate from the first, that stores a hint for "this command on this content". Its slots are addressed by the n-grams of
the command (the whole field, its bigrams and trigrams, for every field) crossed with codes of the latent of the source token: the signs of its principal components, alone, with
the codes of its neighbours on one side or the other, and with the code of the whole frame. The slots depend only on the source and the command, so they are made once per picture
and the rows they select are read once for all blocks and all steps of the sampler. A block reads the two memories with `memory` and `vmemory`; its experts get both extracts.
The principal components are fitted at the start of training on the first training photos of the dataset and are kept in the checkpoint. The memory is only as good as its keys repeat:
the coarse ones do, the fine ones need data; on a toy set of 300 samples the bank made no measurable difference.

**Effort** is a number of loops. `low` runs one outer pass, `medium` what the config says, `high` and `xhigh` more iterations of both loops; a step takes
proportionally longer. Fewer outer passes than trained are what the deep supervision trains, more are an extrapolation unless the model was trained with a
mix of efforts (`train.effort_mix`).

**From the text model v0id** the trunk can also take: the residual types `plain`, `gate` and `mhc` (several streams, a Sinkhorn-normalized mixing matrix) and `static`
(the same streams with mappings that are learned constants, which is much cheaper; a block can choose its own type among those with the same layout of the state), per-layer
embeddings (`ple`; the text layers read the table of their token ids, a block reads the projection of the initial state of its tokens) and `kv_from` (a block
reads the K/V of an earlier one). All of them are keys in the YAML.

## 2. Training

```bash
C=configs/v0id-img-140m-a32m.yaml
python train.py --config $C --make-dataset photos/ --out runs/dataset --stage sft --min-side 288      # runs/dataset/dataset.jsonl and the photos in runs/dataset/data/; a hash, a program and prompts per record, no pairs
python train.py --config $C --build-tokenizer --dataset runs/dataset --tokenizer runs/tok.json        # the vocabulary: the special tokens, the templated texts, the prompts
python train.py --config $C --dataset runs/dataset --tokenizer runs/tok.json --out runs/img --trust-remote-code
python train.py --config $C --evaluate runs/img/best.pt --dataset runs/dataset --out runs/report --trust-remote-code    # the validation photos of the dataset, and the held-out combinations of commands
```

The first stage is streamed the same way: `--make-dataset ... --stage base` writes one identity record per photo (four phrasings of "leave it as it is"), and a run on it is the pretraining.
Both stages can share the vocabulary of the sft dataset, so `--init <base run>/best.pt` needs no change of the token tables.

The `train:` section of the YAML can name the VAE, C-RADIO, the dataset, the tokenizer and the run folder (`vae`, `radio`, `trust_remote_code`, `dataset`, `tokenizer`, `out`, section "train" of
[config.md](config.md)); with them written the commands shrink to `python train.py --config $C --build-tokenizer` and `python train.py --config $C`. `--trust-remote-code` is what
`trust_remote_code: true` does: C-RADIO's code runs only with it. The two stages chain through `--init` (below): `--stage base` first, then `--stage sft` with `--init <base run>/best.pt`.

### Two stages

`base`: the source is the target and the command says there is nothing to do, any photos, no teacher. `sft`: pairs `(x, command, y)` made by
the teacher: operations on Lab (exposure, tone, colour, saturation, vignette, grain, sharpness, presets), run by the exact teacher (the `lab` backend: numpy, deterministic), so the
target is exact; or the presets of other backends, programs that make the picture (below). The commands are said in English and Russian, with a strength, and with a negation that is built, not sampled: the component it names is
fixed to the source's value when the target is made, and every source meets pairs with the same command and different negations, so the model cannot ignore the field.

### The dataset

`--make-dataset PHOTOS --out DATASET` writes one file, `DATASET/dataset.jsonl` (`training/imgdataset.py`), and the photos in `DATASET/data/`, each under the sha256 of its bytes (a hard link
where the folder is on the same disk, else a copy; two files of the same bytes are one photo). The file has a header line (the stage, the seed, every preset by its hash with its definition and its phrases) and a line per record: the sha256 of
the source photo, its split, the program of the teacher (the presets by their hashes, the operations, the strength, the protected components, the seed of the grain) and its prompts. A hundred photos
are about 500 records and a few hundred KB beside the photos, where the pairs would be gigabytes. The split of a photo is a function of its hash (`--validation-fraction`): the same photos are
validation in every dataset, whatever they are called. The pairs are made while training:
a pool of `train.pool` records (100) is held in memory (the source cut to the crop, the teacher's result, the latents of both, the features of C-RADIO, the statistics) and slides over
the records, `train.rotate` of them replaced per batch (a record is drawn `batch_size / rotate` times before it leaves the window: twice by default, `rotate: 1` with a batch of 2; a
larger `rotate` builds records that are never drawn), so the whole dataset passes through a small amount of memory. All of it is a function of the dataset and of `train.seed`: the order of
the records (the sources shuffled every epoch, the records of a source together), the window of the pool at a batch, which records a batch takes, which phrasing of the command each takes
and whether its caption is dropped. The same dataset and seed give the same batches at every step, so a run can be repeated or started from the middle of the stream without
storing anything; the photo is checked against its hash when it is read. The validation set is the fixed records of the validation photos (the first phrasing, no dropout), made once.

### Presets

A preset is a look and the way it is made. It lives in a folder next to others, in files named by the preset and the backend that makes it:

```
presets/warm_sunset_lab_phrases.txt             what a person says for it, a phrase a line, in as many languages as you like
presets/warm_sunset_lab_ops.txt                 the operations of the teacher that make it, one a line: `warmth 0.6`
my_presets/my_film_imagemagick_phrases.txt      the phrases of a preset of your own
my_presets/my_film_imagemagick_command.txt      its command: a line, and optionally a line "timeout: 300" (seconds, 120 by default)
```

The backend is one of `lab`, `imagemagick`, `ffmpeg`, `gmic`, `darktable` and `script`. A preset of the `lab` backend is made of operations of the teacher (exposure, contrast, fade, saturation, hue, warmth, tint,
split_tone, vignette, grain, sharpen), listed in its `_ops.txt` and run exactly in Lab; a preset of any other backend is a program, and its `_command.txt` is the line that runs it. On the `imagemagick` backend a preset that has
`_ops.txt` and no command gets one made from them, if they are only saturation, contrast and exposure (`muted_tones`, `vivid`, `bw_contrast`).

A phrases file has one phrase a line (blank lines and lines that begin with `#` are skipped). The lines before the first `[xx]` are English, and a line `[ru]`, `[es]`, `[de]` or `[fr]` (any two letters will do) starts the
phrases of that language; two English phrases at least, three to five of each language are better, and a language that a file lacks is simply not taught for that look. The first phrase of each language is the short name of the
look, which the texts that blend two presets use. Say what the look is, not what the numbers are, and write the phrases from what the preset does, not from its pictures: the teacher cannot read what a command does. A look said
only in a language that has no grammar here (every language but English and Russian, whose words for the operations, the negation and the strength are in `training/imgteacher.py`) is said by its phrases alone: it is
taught without extra operations and without a negation or a strength, and a blend of two presets is said in English and Russian.

The same look on two backends is two presets: each has its own phrases and its own hash, a blend never mixes two makers of one look, and it is held out of training as one. `presets/` holds the looks of the
`lab` backend and, in a folder each, `presets/imagemagick/`, `presets/ffmpeg/`, `presets/gmic/`, `presets/darktable/` and `presets/script/` the ones that those programs make (a look of the same name has the same phrases).
A darktable look is a style, `<preset>_darktable.xmp` next to its command, made of the modules of darktable 4.6 whose parameters are plain numbers (exposure, vignette, grain, soften, monochrome, split-toning); the command names it
relative to the folder of the repository, where commands run. The film emulations of `presets/darktable/` (Kodak Portra, Fuji Velvia, Ilford HP5, Tri-X, CineStill and the like, 53 of them) are the
[t3mujinpack](https://github.com/t3mujin/t3mujinpack) of João Almeida, MIT license (`LICENSE-t3mujinpack.txt`), its `.dtstyle` files turned into `.xmp` with the same modules and parameters (a tone curve in Lab and a channel mixer,
no LUT files); their phrases are the name of the film in five languages. Any other style, exported from darktable or downloaded as a `.dtstyle`, becomes a preset with
`python tools/dtstyle_to_preset.py STYLE_OR_FOLDER --out presets/darktable` (its xmp, its command and phrases with the name of the style, which are a start: say in them what the look is). `--presets DIR [DIR ...]`
(or `train.presets`) names the folders of `--make-dataset` and `--build-tokenizer` (default: `presets/`, the `lab` looks): `--presets presets presets/*/` teaches all of them, and a program that is not installed is named
before anything is made. All the presets of the folders are in the dataset, so a folder is the choice of what is taught.

A preset is known by the sha256 of what makes its picture: its name, backend, operations, command and timeout, not its phrases. A program names its presets by those hashes, and the dataset keeps the definitions in its first
line, so training needs neither the folders nor the programs of a backend that its presets do not use; `--make-dataset` says which program of which preset is missing. Check a preset before it makes data with
`python -m training.imgteacher FOLDER PRESET_BACKEND picture.png result.png` (`my_film_imagemagick`): it runs it on one picture as the teacher would and says what it took and changed.

The command line of a preset for the usual tools:

| tool | `command` |
|---|---|
| ImageMagick (`apt install imagemagick`; `convert` in version 6) | `magick {src} -modulate 100,120 -sigmoidal-contrast 3,50% {dst}` |
| FFmpeg, a `.cube` LUT (`apt install ffmpeg`) | `ffmpeg -y -v error -i {src} -vf lut3d=file=/path/look.cube {dst}` |
| G'MIC (`apt install gmic`) | `gmic {src} -blur 1.5 -o {dst}` (any G'MIC commands between the two) |
| darktable, an `.xmp` style (`apt install darktable`) | `darktable-cli {src} /path/look.xmp {dst} --core --configdir {tmp}/dt --library :memory:` |
| a script of yours, in any language | `python /path/look.py {src} {dst}` |

The tests run every one of them that is installed (tests/test_img_presets.py). darktable applies nothing to a picture that is not a raw file unless an `.xmp` says so, so give it one: without it the result is the source.
`{tmp}` is an empty folder of its own for the call (darktable wants one for its settings, and two calls at once must not share it). A tool that takes seconds to start (darktable does) is
not a problem in the steady state: a record is made per batch, and a batch takes longer; it only makes the first fill of the pool slower, which is a hundred records. Adobe Photoshop `.jsx` scripts run
only inside Photoshop (Windows, macOS): the command can be a wrapper that calls it on a machine that has it (`ssh host photoshop-wrapper {src} {dst}`), as long as it writes the picture to `{dst}`.

A preset of a backend other than `lab` is sampled, blended with another preset, followed by operations, weakened by a strength and said in a prompt like the built-in ones. Its command runs without a shell, once per record that
has it (the source goes to it as an 8-bit PNG), with the timeout of its file at most; the result is taken into Lab, so a protected brightness or colour is put back after it (it has no other components to protect). It must keep the
size of the picture and make the same result for the same picture. The command of a backend runs that backend's program (`imagemagick`: `magick` or `convert`, `ffmpeg`, `gmic`, `darktable-cli`; `script`: anything).

### The crop and what varies

The crop is 512 × 288 by default (`train.crop`; a token grid of 18 × 32, so that the samples of a batch have one shape and the step fits in memory), and the photo is scaled to cover it. What
overflows is cut: not at the centre, but at a point drawn from `(seed, position)` (`train.random_crop`, on by default; `--no-random-crop` for the centre), so that a record which comes
again in the next epoch shows another part of a portrait or a very wide photo, and the validation set stays at the centre. A record is encoded for its own crop; records of a photo that
has nothing to cut off share one encoding. At inference there is no crop: the grid follows the size of the picture.

Besides the crop, everything is drawn from `(seed, position)`, so it is the same at every run, and none of it touches the validation set.
- *The tone of the source* (`train.source_jitter`, 0.5): before the program of a record is applied, the source gets a mild random change of exposure, contrast, saturation, warmth and tint
  (`JITTER_OPS` in `training/imgteacher.py`), and the teacher makes the target from the changed source, so the label stays exact. The model then meets every command on photos that are darker,
  brighter, warmer or flatter than the ones it has, and has to learn the operation, not 300 particular photos. The statistics of the source that go into the prompt are those of the changed one.
- *How the command is typed* (`train.prompt_noise`, 0.3): the case, a full stop or an exclamation mark, a polite or filler opening ("please", "пожалуйста"). What it says does not change; the
  vocabulary is trained on such variants too.
- *More programs per photo* is a parameter of the dataset, `--per-source` (4 by default; 12 or more costs 0.7 KB a record and gives more different pairs rather than the same ones again).
- Several phrasings of every command, in up to five languages, the caption dropped half of the time, the twin of a program with a protected component, the held-out combinations.
There are no flips, rotations or zoom: the commands do not mention direction, and a mirrored picture teaches the model nothing about tone or colour.
The photos are found in the folder and its subfolders (`.png .jpg .jpeg .webp .avif .bmp .tif .tiff`); two files with the same bytes are one source, and `--min-side` leaves out the photos
that the crop would have to scale up.

### The prompts and the vocabulary

The prompts of a preset are its phrases (`<preset>_<backend>_phrases.txt`): a preset alone is said in each of them, in every language it has; a preset with extra operations in three of them (the first two English and the
first Russian) with the operations after it; a blend in three (the numbers and two natural ones made of the short names); the identity in four. A dataset carries them all, and the vocabulary has to know the words:
`--build-tokenizer --dataset DATASET` trains it on the prompts of the dataset as well (it takes far fewer tokens to say a preset than with a vocabulary of the templated texts only, which spells the words out and
does not fit the 48 tokens of the field for the longest). A checkpoint made with another vocabulary is carried over by the string of each token (`--init` does it, the token tables only: the
slots of the banks follow the new ids).

```bash
python train.py --config $C --make-dataset photos/ --out runs/sft --stage sft [--presets presets my_presets] [--captions captions.json] [--min-side 288]
python train.py --config $C --build-tokenizer --dataset runs/sft --tokenizer runs/tok.json
python train.py --config $C --dataset runs/sft --tokenizer runs/tok.json --init runs/base-run/best.pt --out runs/sft-run
```

What the pool holds per record: the latents of the source and the target (fp16), the features of C-RADIO, the statistics and their quantized tokens, the statistics of the target, the target
picture crop. The ids of the prompt and the slots of the banks are built when a sample is taken, because the dropout of the caption (`train.empty_rate.scene`) and the way a command is typed change them.

The first pool is made once: its records are kept on disk (`train.pool_cache`, in `runs/cache/pools/<key>/` of the repository, about 2 MB a record), and the next run on the same dataset with the same seed and crop, the same
draws of the crop and of the jitter and the same VAE and C-RADIO reads them instead of making them, so a pool of 100 is there in seconds and not in a minute. A change of any of those is another key and another folder; a file
that is not whole is made again. The log says how many records came from the cache.

### Losses

Flow matching on every outer pass (deep supervision, later passes weigh more), a colour loss at low noise on a decoded estimate (Lab, ΔE76 and
the statistics of the result), an auxiliary head that predicts the target's statistics from the prompt, and an alignment loss that ties the routes of the experts to
the command. The VAE decoder sits in the graph with frozen weights; the colour loss decodes only the samples whose noise is low enough to count, and the decoder runs backward one block
at a time (with `train.checkpoint: block`), which keeps the colour term from being the biggest part of the memory of a step. `train.loss.color.crop_tokens` sets the window it decodes.

### Anchors

The flow loss counts a token of sky as much as one with the letters of a sign. The anchors of the target picture are the points that hold its detail (the corners of letters, the eyes, the turns of contours),
and `train.loss.anchor` makes the loss answer for them in three ways, each with a coefficient of its own (1.0 in the shipped configs, 0 is off): `weight` multiplies the flow loss of a token by `1 + weight W`, `W` being the density of the anchors on it;
`color` adds the Lab error of the decoded window at the pixels of the anchors; `position` adds a term that holds the detail near an anchor at the same place, and as strong, as in the target. The window terms use the window that the colour loss
already decodes, so they cost no pass of the decoder, and they act at small noise only, as the colour loss does. The anchors are made from the target alone, without gradient, in a few operations over the batch, so nothing is stored with the data.
`fm` in the log stays the plain flow loss, so a run with anchors is compared with one without on a number. `python -m training.imganchor PICTURE --out DIR` writes the anchors on the picture and the weights on its tokens, to look at.
The keys: [config.md](config.md#trainlossanchor), the mathematics: [math.md](math.md) §12. A fine texture (sand, brush strokes) counts as detail for the measure, and a picture of it gets dense anchors everywhere.

### The start noise

The flow starts from a noise `ε`, coloured by default: `flow.noise.beta` (1) gives it the amplitude spectrum `f^-beta` over the grid of the latents (0 is white noise, 0.75 and 1 more and more like the large
smooth forms of a picture), unit variance, a field per channel. Training and the sampler draw it the same way, and it is stored with the model (a checkpoint without the key is white). [config.md](config.md#flow), [math.md](math.md) §11.

### Memory of the card and optimizers

At the smallest config of the ladder, batch 2 at 512 × 288, a step holds the weights (0.5 GiB, the experts NVFP4), the gradients and the states of the optimizer (about 1 GiB), the decoder of the VAE
for the colour loss, and at its peak the backward of a block and of the colour window. What a step does not use stays out of the card: C-RADIO (0.8 GiB) and the encoder of the VAE only make the records of
the pool, so they wait in pinned RAM and go to the card for the time of a record (`train.park_encoders`), the builder and the step taking the card by turns. A SwiMGLU expert makes its dense weight (the NVFP4
codes dequantised, four copies with the masks) inside a call and remakes it in the backward (`train.checkpoint: block`). Measured on a GTX 1080 in an sft run (`runs/tools/vram_budget.py`,
`checkpoint_memory.py`): the peak in the log went from 4.27 to 3.33 GiB.

Optimizers: AdamW, Muon (hidden matrices) with AdamW for the rest, or `adamwqat`: the weights of the experts, the shared experts and the attention are
trained as NVFP4 with no master copy (CUDA, [`mlops-optimizers`](https://github.com/srose69/mlops) and [`nvfp4effma`](https://github.com/srose69/nvfp4effma)). The balancing of the routers and of the bank slots is aux-loss-free: a bias that follows the load. Weight decay is on the matrices of weights only: not
on the norms and biases, nor on what is a table or a coordinate though it is stored as a matrix (the shift, scale and gate of a block, the embeddings of the round and the iteration, the phases of ToPE, the rows of the banks, the
routers and the offsets of the experts). The epsilon of Adam is 1e-12 for the dense part as for the NVFP4 weights: the gradient of many families at the start (the banks, the readers of the memory, `W_S`) is under 1e-8 per element.

Kernels: on CUDA the blocks run the training kernels (`train.kernels`, default on): the same numbers as PyTorch to 1e-6, about twice as fast, and the
activations that PyTorch keeps are recomputed in registers. The matrix products stay cuBLAS or the NVFP4 layers. Gradient checkpointing by block (`train.checkpoint`)
works with them. Reference config on an 8 GB GTX 1080, one step of the trunk at 512 × 288 with checkpointing: 782 ms against 1483 ms.

More loops: `train.effort_mix: {low: 1, medium: 2, high: 1}` draws an effort for every step of training, so the iterations beyond the configured ones are trained
too. Validation always runs the configured loops, so its numbers compare between runs.

### From a donor

`--init-donor` starts the experts from a SwiGLU mixture of experts (DSMoE): the width is cut by PCA, the neurons are chosen by importance, a
SwiMGLU block gets the columns split between gate and value, and the output matrix is refitted on the tokens each expert got (`model/donor.py`). The scale is set apart: the expert is written
for inputs at unit rms (the tokens of the donor are at their own, smaller rms) and its output is brought to the rms of a freshly initialised expert, so that transplanted and untouched experts
write in one range (the report has `input_scale` and `output_scale` per expert; [math.md](math.md) §3). The donor file holds, per block,
the weights of its experts and the tokens each expert received. `--capture-donor DONOR_DIR --images PHOTOS` writes that file from a DSMoE donor (`training/imgcapture.py`): the photos
go through the VAE the donor was trained with (256 x 256, centre crop), then through the donor at several noise levels (`--noise`, the unconditional class), and a hook on every
MoE layer keeps the rows each routed expert received (`--per-expert` at most) and a sample for the shared one. The MoE layers of the donor go to the blocks at the same relative
depth of the model, or to the blocks `--blocks 0,2,4,5,7` names. `python fetch.py donor-b donor` downloads the donor (DSMoE-S-E16 is 384 wide, DSMoE-B-E16 768), the SD VAE
and the code of the donor (yhlleo/EfficientMoE at a pinned commit; third-party code that runs, as C-RADIO's does). The donor has to be at least as wide as the model: the width is
only ever cut. When the width is cut, an expert needs at least `dim` tokens for its PCA: one the donor's router sent fewer (the rare ones of a layer) keeps its initial weights, and the report written with the checkpoint counts them as
`untouched`. Captured from a 768-wide donor (100 photos, 8 noise levels, the unconditional class) for the 512-wide `140m-a32m`, 1 to 7 of the 16 experts of a block were such.

### A run, and its evaluation

A run directory holds `train.log`, `history.jsonl`, `config.json`, `args.json`, `tokenizer.json`, `metrics.json`, `best.pt` (the best validation flow
loss) and `last.pt` (the latest state, the optimizer included; `--init` takes only its weights, see section 7).

Evaluating: `--evaluate CKPT --dataset DATASET --out REPORT` edits the first phrasing of every record of the validation photos, cut at the centre to `train.crop`, and the held-out combinations of
commands (the blends of some pairs of presets, the extra operations after some presets: chosen by the names, never met by training, taken from every photo), and reports the identity gate (PSNR against the
VAE round trip), ΔE00 of the colour against the teacher, SSIM against the source and the target, controllability (does the command change the result), the held-out combinations against the seen ones, and the routes
(overlap between iterations, load, entropy, use of the bank). `--limit N` spreads N pictures over the records; `--split train` edits the records that training meets. The pictures and the targets are made from the
dataset, so no cache is written. LPIPS is not in it.

## 3. The bundle

```bash
python pack.py runs/img/best.pt                      # -> runs/img/best.srs; NVFP4 stays NVFP4, otherwise fp32
python pack.py best.pt -o model.srs --dtype fp16     # the dense weights in half precision
python pack.py best.pt --dtype nvfp4                 # post-training NVFP4 of the experts and the attention (CUDA, nvfp4effma)
python pack.py best.pt --no-full                     # the denoiser only: without the VAE and C-RADIO (about 1.8 GB less)
```

An `.srs` is a stored zip: `meta.json`, `config.json` (the resolved config), `model.pt` (weights only, `torch.load(weights_only=True)`) and `tokenizer.json`, and by default
`vae/` and `radio/` with the files of the two frozen networks (section 7). The
masks of SwiMGLU are one bit per weight; NVFP4 weights are packed codes, block scales and amax; the optimizer, the balancing counters and the QAT state are not in
it. Loading decodes everything to dense float32 with numpy (the decoder is bit-exact with nvfp4effma), so a bundle needs neither `mlops` nor a GPU, and every
script takes a checkpoint or a bundle. The exception is a CUDA model that runs with the kernels (the default): there the NVFP4 weights of the experts and of the shared
experts are **not** decoded. They stay four bits per weight on the card (the masks of SwiMGLU one bit), the experts are never made as dense tensors (not even at load, so the
host memory is the dense rest of the model plus the bundle), and the GEMMs of the experts are those of NVFP4EffMA, which decode inside the product. Sections 4 and 5 give the switches.

## 4. Running

```bash
python edit_img.py model.srs in.png out.png --edit "apply warm_sunset" --not "do not change the colors" --effort high --trust-remote-code
python chat.py model.srs photo.png --out-dir edits --trust-remote-code       # a conversation: every result is the next source
python serve.py model.srs --web --open --trust-remote-code                   # the page, http://127.0.0.1:8000/
```

All three need `--trust-remote-code` for a model that runs through the real C-RADIO (the toy configs of the tests do not): the code of C-RADIO, also the copy inside a full bundle, runs only
when the flag says so.

**`edit_img.py`** edits one picture; `--stages DIR --preview-every N` writes the estimate of the picture every N steps. **`chat.py`** keeps the model, the VAE and
C-RADIO loaded: a line is a command, `/scene /not /note` set the other fields, `/effort`, `/steps`, `/seed`, `/undo`, `/reset`, `/save`, `/open`.

**`serve.py`** is a local server on the standard library. With `--web` it serves one page:

- left: the source picture (choose, drop or paste), the four fields with their token budgets, the effort, the settings (steps, seed, how often to show a stage);
- right: the result, replaced by the estimate `X − σ v̂` decoded by the VAE every few steps and by the finished picture at the end, with a progress bar;
- a button downloads what is shown, Stop closes the request and the sampler stops.

The API is the same server without the page: `POST /api/edit` with JSON (`image`, the fields, `steps`, `seed`, `effort`, `outer`, `inner`, `preview_every`)
streams events as JSON lines: `queued`, `start`, `step`, `stage` (a JPEG data URL), `done` (a PNG data URL), `error`; `GET /api/info` lists the model, the budgets
and the efforts. `--api-key` and `--cors` are optional. One picture is computed at a time; a second request waits. A picture larger than `--max-pixels` is made
smaller first, and the sides are cut to whole tokens (16 px).

On CUDA the inference kernels run the passes without gradients (`--no-kernels` to turn them off): the same operations on dense caches of the weights, float or half,
1.6 to 2.1 times faster than PyTorch. The experts of a bundle with NVFP4 weights run on the NVFP4 GEMMs, with two switches (`edit_img.py`, `chat.py`, `serve.py`):

| switch | values | |
|---|---|---|
| `--fp4` | `auto` (default), `off` | `auto`: the NVFP4 experts stay NVFP4 on the card; `off`: they are decoded to dense weights (more memory, the dense GEMMs) |
| `--fp4-act` | `exact` (default), `int8` | how the activations enter the NVFP4 GEMM: as they are (W4A16, what the QAT of training computes), or quantized to int8 per 16 values (W4A8 on DP4A: about 1.4 times faster, noise of about 0.5% on every activation; the router may then choose another expert for a token whose scores are close, and its effect on the quality of a trained model has not been measured) |

The NVFP4 path needs `dim`, `ffn.hidden`, `shared.hidden`, `bank.read_dim` and `vbank.read_dim` to be multiples of 64 (the input of a GEMM); a block with another size runs on dense weights.
`python bench.py CONFIG --weights nvfp4` says which sizes keep a config off it.
In Python: `model.fast.FP4`, `model.fast.FP4_ACT`, `model.fast.GROUPED_BELOW` (rows per expert under which float32 on a card older than Volta uses the grouped GEMM instead of cuBLAS),
`model.fast.ROUTED_CHUNK_MB` (the experts take the tokens in pieces whose buffers are about this many MB). Measured on a GTX 1080, `v0id-img-ref`, one pass at 576 / 3600 tokens:
dense 90 / 545 ms, NVFP4 W4A16 91 / 470 ms, NVFP4 W4A8 64 / 333 ms. The formulas are in [math.md](math.md).

### Memory at inference

The text part of the model (the word embeddings, the layers of the prompt and `W_S`) is needed once per edit, so a model on the card keeps it in RAM between two edits (`model.park_text`).
The editing scripts and `bench.py` set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (a value you set wins): a pass makes and frees state-sized buffers of every size, and without growing segments the cache of PyTorch
fragments until a 2K picture of a large model no longer fits a card that it nearly fills. The buffers of the kernels are made on demand and kept; when the card has no room for one, the cache of PyTorch is given back first, and if that is not enough
the call says that the card has no room for the workspace (it grows with the number of tokens) and does not run. Measured on a GTX 1080 that shares its 8 GB with a desktop (2.2 GiB), `v0id-img-2b7-a250m` with random NVFP4 experts, one pass over a 2K picture
(9216 tokens): 18.7 s with `--fp4-act exact` and 14.8 s with `int8`, a PyTorch peak of 3.5 GiB.

## 5. Kernels

```
primitives/cuda/img/     inference: modulate, dw, route, bucket, gather, act, ssm, memory, vmemory (the visual bank), ggemm (the grouped GEMM), fp4 (NVFP4 weights),
                         routed (the experts), block (a whole block)
primitives/cuda/train/   training: the same with their backward (modulate, dw, act, gather, combine, route, ssm, memory)
dynamik/cuda_img.py      the generator of the wrappers, the build for the architecture of the card, the cache, the ctypes loader (and of NVFP4EffMA's library)
model/kernels.py         the kernels over the memory of torch tensors
model/fast.py            the inference path (dense caches of the weights, QAT layers dequantized; the experts as NVFP4 when they have that form)
model/fp4.py             the NVFP4 stacks of the experts of a block (the masks of SwiMGLU applied to the codes)
model/fused.py           the training path (an autograd.Function per kernel)
kernels/<name>/          the generated source and the library of the model `<name>` (the source of v0id-img-ref is in the repository)
```

- **Built for the card and for the model.** The generator writes a pair of files into `kernels/<name>/` of the model, `infer_<hash>.cu` and `train_<hash>.cu`: every
  kernel the model calls, once for each combination of sizes it has (the width, the hidden size of an expert, the experts and the chosen ones, the rank and the state of
  the SSM, the dilation, the width of the memory), with those sizes as template constants (`modulate_f32__D768`, `dw_gate_f32__D768_dil4`). `nvcc` compiles them for the
  architecture of the device once (`V0ID_KERNEL_DIR` puts everything into one folder, as the tests do); the cache key is the text of the sources, the flags and the
  architecture, so editing a `.cuh` or changing a size rebuilds on the next run. A call finds its instance by the sizes in its arguments and takes the generic kernel
  (built on first use, `kernels/generic/`) when the model has none; `lib.misses` counts those calls and the tests require none for a model of the shipped configs.
  A block of the inference path is one generated call, `body` (`primitives/cuda/img/block.cuh`): from its first depthwise convolution to its last, with the shared
  expert, every iteration of the inner loop (the modulation, the read of the text bank and of the visual bank, the router, the experts, the SSM state), the GEMMs of
  the shapes of the model and the residual (plain, static, or the dynamic `mhc`, whose mappings are made on the device before every sublayer: a GEMM over the flattened
  streams, then `mhc_maps_k` for the sigmoids and the Sinkhorn normalisation). The weights are set once in a `BlockArgs` (mirrored in `model/kernels.py`), the state and
  the modulation at every call, and the workspace belongs to the library. The graph is cut where PyTorch is needed: the attention that opens a block, the per-layer
  embedding that closes it. A block runs step by step as before only with a `gate` residual, a row of the visual bank that is not 8, 16, 32, 64 or 128 wide, more than 16
  rows chosen from the bank, or a probe on its router (`dynamik/cuda_img.py body_sizes`). The experts alone are also one call, `routed` (`img/routed.cuh`), which is what
  `body` uses. The training path (`model/fused.py`) still launches the kernels from PyTorch.
- **The GEMMs of the experts.** cuBLAS runs the GEMM of every expert on its own rows: 32 launches per iteration, and the host must read the row counts first. For float32
  on a card older than Volta `img/ggemm.cuh` replaces them by one launch of a grouped GEMM whose tiles (128 or 32 rows of an expert by 64 columns, by the mean rows per
  expert) are scheduled on the device from the sorted offsets, so nothing waits for the host. Measured on a GTX 1080 (`v0id-img-ref`, a whole pass): 576 tokens
  120 to 95 ms, 1152 tokens 173 to 164 ms; from about 500 rows per expert (2304 tokens and more) the two are the same, so `fast.GROUPED_BELOW` (400 rows per expert) keeps
  cuBLAS there; half and cards with tensor cores keep cuBLAS (the SIMT kernel does not beat it).
- **16 bytes at a time.** Every load and store is a `float4` or a `uint4` of halves; the sizes along a row must be multiples of 4 (8 for half). `enable_kernels()`
  names the size that is wrong; the PyTorch path takes any size.
- **No atomic adds of floats.** The gradient of a sum over rows (modulation, gates, taps, the `A` of the SSM) is made in two steps in a fixed order; the gradient
  of the bank values is a GEMM over a dense matrix of weights. A run gives the same numbers every time.
- **Checked against PyTorch.** Every kernel and its backward is compared with the autograd of the expression it replaces on random inputs; the whole model is
  compared by the loss and the gradient of every parameter, on every residual type, with PLE and with `kv_from`.
- **Tune one.** Edit a file in `primitives/cuda/train/`, run `pytest tests/test_img_fused.py`. Add one: write the kernel and its backward, add its signature to the
  table in `dynamik/cuda_img.py` (`TRAIN`), wrap it in `model/fused.py` and add its comparison to the test.

## 6. Numbers and limits

Measured on a GTX 1080 (8 GB, no bf16), reference config, about 141M parameters:

| | PyTorch | kernels |
|---|---|---|
| training step of the trunk, 512 × 288, checkpointing | 1483 ms, 2.1 GiB | 782 ms, 2.1 GiB |
| training step of the trunk, 512 × 288, no checkpointing | does not fit | 576 ms, 4.6 GiB |
| inference, one step at 1280 × 720 | 853 ms | 511 ms |
| inference, one step at 512 × 288 | 242 ms | 115 ms |

- In training the mHC mappings and the merge of its streams, the read of the per-layer embedding and the attention run in PyTorch; the kernels give the branch (inference
  has the mHC and the visual bank inside the generated call of a block, see section 5).
- The kernels of training compute in float32 (the matrix products follow autocast).
- The bundle and the server need PyTorch. There is no stand-alone runtime for the image blocks yet.
- The quality on real data (many photos, trained to convergence) is not measured: what is checked is that the whole path runs on the real VAE and NVFP4 on a
  GTX 1080 and that the model learns on a small set. More loops than trained are an extrapolation of unknown quality unless `effort_mix` was used.
- FP8 attention (FlashAttention-3), the specialized depthwise kernel and LPIPS in `--evaluate` are not done.

Measured on the same card, by the parts of the pipeline (the formulas are in [math.md](math.md)):

- **Start noise** (grid of the 512 × 288 crop, 18 × 32 tokens; at 128 × 128 in the brackets): the correlation of a latent pixel with its right neighbour is 0 for `β = 0`, 0.30 for 0.5, 0.52 (0.55) for 0.75 and 0.73 (0.80)
  for 1. Whether the model learns faster from the coloured noise is not measured.
- **Anchor extractor**, 12 photographs of 512 × 288, against the script it was made from: the scores correlate at 1.000; 1215 anchors a picture against 1136, 94% of the anchors of the script have one of ours within 4 pixels
  (90% the other way). 17 ms for one picture against 184 ms on the CPU with 4 threads, 31 ms for a batch of 4, under 50 MB at a batch of 8. A photograph has 2.1 anchors a token (quantiles 50, 75, 90% of the tokens:
  0.9, 4.1, 5.9).
- **Terms of the window** (colour and position), a window of 256 × 256 pixels, 330 to 510 anchors: 36 ms and 106 MB of peak above the step for 2 pictures, 69 ms and 212 MB for 4. Whether the anchors help the model is
  not measured.
- **Attention** is 2.8% of a step of the trunk (47 of 1704 ms on the GTX 1080; 68 of 2454 ms on a Tesla P4), so a faster attention kernel changes the step little at this size.
- **Memory of the colour loss**: the window of the VAE decoder is decoded in pieces, 3.2 GiB against 1.9 GiB at the largest window.
- **Command into the prediction.** A fresh model is moved by the command by about 0.7% of the change that `σ` makes (10%), measured by permuting the commands of a batch; the three paths of the command (`temb`, the shared
  expert, the initial state) and the masked PAD are what raise it, and whether the command is heard after SFT is not measured (there is no SFT checkpoint).
- **Heads and initial scale.** `proj_out` at `N(0, 0.02²)` instead of the weak init gave a loss of 1.40 against 1.23 after 40 steps, so the head stays weak. Dense AdamW with `ε = 10⁻¹²` instead of `10⁻⁸` lets the families with
  small gradients (the banks, the readers, the text part) move more at the same final loss.
- **NVFP4 and the grouped GEMM**: the W4A8 product has a noise of 4.7 to 4.9 × 10⁻³ relative; the grouped GEMM of the experts takes 95 ms against 120 and 164 against 173 in the two sizes tried.
- **Training pool** (the refs folder, 319 photos): 279 have more than 8 px to choose a crop from, the median overflow is 96 px and the largest 1224. 40 records took 16 s with the centre crop and 42 s with a random one on
  a Tesla P4; a pool of 100 fills in about a minute on the GTX 1080, and with `ρ = 4, B = 2` the steps ran at 0.34 to 0.48 images a second. On 80 photos the colour jitter changes the mean `L*` of a
  photo by 2.4 of 100 in the median (10.0 at the 90th percentile) and the chroma by 4.3 (8.0); building a record takes 1.20 s with it against 1.03 s without. How much it helps training is not measured.

## 7. Pitfalls

Things that work as written and still surprise.

### `--init` is not a resume

`--init last.pt` (or `best.pt`) loads the **weights** and nothing else. A run started with it makes a fresh optimizer (the moments of Adam or Muon
are gone although `last.pt` stores them), starts the learning-rate schedule from step 1 (warmup again, the decay over the whole `train.steps`), counts
`step`, `seen_samples` and the best validation loss from zero, and seeds the shuffle of the data by `train.seed` again, so with the same seed it starts the same order (change the seed
when you train on the same dataset a second time). The weights are loaded with `strict=False`: a key that the config does not have, or that the checkpoint lacks, is skipped
without an error, so check the config of the new run against `config.json` of the old one. There is no exact resume of a run yet. For a fine-tune (what `--init` is for)
this behaviour is the useful one: a lower `lr` and a short `warmup` in the new run.

### The networks around the denoiser

The VAE (FLUX.2, `vae.name: flux2`) and C-RADIO (`radio.name`) are frozen and are not part of any checkpoint, so a model is tied to the exact
VAE it was trained with: its latents (the BatchNorm statistics included) are what the trunk learned to predict. A *checkpoint* (`best.pt`) does not hold them: it records where the
run kept them (`args.json`), and `edit_img.py`, `chat.py`, `serve.py` and `--evaluate` open them from there when that path is still there. A *full bundle* (what `pack.py` writes
by default) holds their files: `vae/` and `radio/` (C-RADIO with the code of its repository), about 1.8 GB, with the sha256 of every file in `meta.json`. Opening it unpacks them
once into `$V0ID_IMG_CACHE` (default `~/.cache/v0id-img/networks/`, a folder named by the hashes, shared by every bundle with the same files), after which a model needs
nothing downloaded. `pack.py --no-full` leaves them out; `--vae` and `--radio` of `pack.py` name the folders or hub ids to put in. Where a session gets them from, in this order:
the flag `--vae` / `--radio`, the files of the bundle, the paths the run recorded (a hub id, or a path that exists), the hub id of the default (`nvidia/C-RADIOv4-SO400M`, the VAE
of `black-forest-labs/FLUX.2-klein-4B`). The code of C-RADIO runs only with `--trust-remote-code` whatever the bundle says: a file never grants that itself. `python fetch.py train`
downloads both into `data/models/` and `python fetch.py --check` looks for the libraries they run on (`diffusers`, `transformers`, `timm`, `torchvision`, `setuptools`, ...) in the
interpreter it is run with; `requirements.txt` names them.
