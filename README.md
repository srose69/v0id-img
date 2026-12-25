# v0id-img

**Edit a picture with a sentence: a looped mixture-of-experts denoiser in the latent space of FLUX.2, trained on a YAML you write, run from one file on kernels built for exactly that model.**

v0id-img reads the source picture with a frozen VAE and C-RADIO and draws the result with a small denoiser made of v0id parts: mixture-of-experts layers, an n-gram memory that pulls different things for different
prompts, an inner loop of experts and an outer loop of the whole trunk. The first task is to reproduce a processing (a preset, a LUT, an exposure curve) from its name; after training the teacher is not needed.

**Train it on your own presets.** A preset is a command: ImageMagick, a LUT through ffmpeg, G'MIC, darktable, a script of yours, anything that makes one picture from another. Write what a person would say for it in
`<preset>_<backend>_phrases.txt` (one phrase a line) and the command in `<preset>_<backend>_command.txt`, build a dataset from your photos (`--make-dataset`), and the model learns to reproduce the look from a sentence,
blended with other presets, weakened, with a negation ("do not change the colors"). From then on the sentence is all you need. See [docs/guide.md](docs/guide.md).

> [!NOTE]
> **Status.** The whole path runs and is tested: the prompt, the trunk with its memories, the kernels (forward and backward), training, the `.srs` file, the server. None of the shipped configs has been trained to convergence.
> The mathematics is written out in [docs/math.md](docs/math.md).

## Highlights

- **A command is a sentence.** Four fields (scene, command, what not to do, details such as the strength) and statistics of the source go through a small causal transformer once per picture. Its vector
  enters the trunk three ways, so the command reaches the picture whatever attention picks from the prefix. English and Russian have the whole grammar of the teacher; every look also has phrases in Spanish, German and French.
- **Many looks, many programs.** Dozens of looks ship in `presets/`, made exactly on Lab or by ImageMagick, ffmpeg, G'MIC, darktable (film emulations among them) or a script; each is said in five languages and you add your own with two small text files.
- **The state is the picture.** The grid of 16 × 16-pixel latent tokens of FLUX.2; the source enters by position, as its latent plus its C-RADIO features. Flow matching with the sampler and the schedule of FLUX.2.
- **A looped trunk.** Blocks of attention (in some), depthwise convolutions, a shared expert and an inner loop of routed experts with an SSM state; an outer loop runs all blocks again with a head and a loss after every pass.
  *Effort* (`low` to `xhigh`) is the number of loops per step.
- **ToPE.** The noise level, the round and the iteration rotate the channels of the router's input in pairs, as RoPE does a position: which experts a token meets depends on the token and on when it is.
- **Two memories.** A text bank addressed by hashes of the n-grams of the command, and **VGRAM**, a visual bank addressed by the same n-grams crossed with codes of the source token: "this phrase on content like this".
- **A dataset without pairs on disk.** One `dataset.jsonl` and the photos in `data/` next to it, each under the hash of its bytes. The pairs are made while training, exactly, by a teacher of operations on Lab or by a command of yours.
- **Training.** AdamW, Muon, or `adamwqat`: NVFP4 weights trained in place with no master copy. Losses: flow matching on every outer pass, colour, a statistics head, an alignment of the routes with the command, and optionally
  **anchors** that hold the detail of the target. CUDA kernels with their own backward, a gradient equal to the autograd one, the same numbers on every run.
- **One file.** An `.srs` holds the config, the weights (fp32, fp16 or NVFP4), the tokenizer and the VAE and C-RADIO. A model with NVFP4 weights keeps its experts at 4 bits on the card and runs them on 4-bit GEMMs.
- **A page in the browser.** A local server: the source on the left, the result on the right, replaced every few steps of the sampler.

## Quick start

```bash
pip install -r requirements.txt
python fetch.py train                                     # the VAE and C-RADIO into data/models/, which the configs name; `python fetch.py --check` looks for what is missing

C=configs/v0id-img-ref.yaml                               # any model of configs/ (docs/config.md)
python train.py --config $C --make-dataset photos/ --out runs/dataset --stage sft --min-side 288      # runs/dataset/dataset.jsonl and the photos in runs/dataset/data/
python train.py --config $C --build-tokenizer --dataset runs/dataset --tokenizer runs/tok.json
python train.py --config $C --dataset runs/dataset --tokenizer runs/tok.json --out runs/img --trust-remote-code

python pack.py runs/img/best.pt                           # --dtype fp16 | nvfp4 | auto; --no-full leaves the VAE and C-RADIO out
python edit_img.py runs/img/best.srs in.png out.png --edit "apply vivid" --trust-remote-code
python chat.py runs/img/best.srs photo.png --out-dir edits --trust-remote-code
python serve.py runs/img/best.srs --web --open --trust-remote-code
```

`--trust-remote-code` lets the code of the C-RADIO repository run: read it first. It is needed by every command that runs C-RADIO (the editing scripts, training, `--evaluate`), and a file never says it for you.

> [!TIP]
> For 4-bit weights install two optional packages, each a wheel built for one torch and one CUDA: [nvfp4effma](https://github.com/srose69/nvfp4effma) (the NVFP4 GEMMs: experts at 4 bits at inference, `pack.py --dtype nvfp4`, QAT)
> and [mlops-optimizers](https://github.com/srose69/mlops) (`--optim adamwqat`, which needs nvfp4effma). Without them everything runs on dense weights.

> [!TIP]
> Batch size, steps, learning rate, the crop and the weights of the losses live in the `train:` section of the model YAML ([docs/config.md](docs/config.md#train-optional)); a flag overrides it.

## Documentation

| | |
|---|---|
| [docs/guide.md](docs/guide.md) | how it works and how to use it: training, presets, the bundle, the scripts, the kernels, pitfalls |
| [docs/config.md](docs/config.md) | every key of the YAML and its constraints; the shipped configs |
| [docs/math.md](docs/math.md) | the mathematics: the looped time-conditioned experts, the text bank, VGRAM, the residual families, the objective, ToPE, the start noise, the anchors, the initialisation |
| [docs/notes.md](docs/notes.md) | the implementation: the NVFP4 format, the grouped GEMM, the memory of a large picture, the stream of training samples |

The models are YAML files in `configs/`; each starts with a comment that says what it is.

## License

**Apache License 2.0 with Commons Clause 1.0**, see [LICENSE](LICENSE).

> [!NOTE]
> Source-available, not OSI open source.
> Commons Clause forbids selling a product or service whose value comes entirely or substantially from v0id-img, paid hosting and support included.
> Other commercial use is allowed. Keep the license and attribution notices, Commons Clause among them.

---

<details>
<summary><b>How it works, in short</b></summary>

**The task.** A picture and a sentence in, the edited picture out: `apply warm_sunset, then exposure +0.5`, `tint towards #ff8800 by 0.4`, `make it vivid`, with a negation field (`do not change the colors`) and a field for
details such as the strength. The model is a flow-matching denoiser in the latent space of the FLUX.2 VAE: the picture is a grid of 16 × 16-pixel tokens of 128 channels, the source enters **by position** (its latent and its
C-RADIO features are added to the noisy token of the same cell), and 28 Euler steps of the FLUX.2 schedule and the VAE decoder give the result.

**The command is a global signal.** Four fields and 100 tokens of statistics of the source (percentiles, Lab moments, histograms) plus 4 continuous statistics tokens go through a small causal transformer once per picture.
Its mean vector enters the trunk three ways: into the time embedding that modulates every sublayer, as a shift of the input of the shared expert of every block, and into the initial state next to the source. The blocks that have
attention read the whole prefix (the padding is masked), and two memories read the command's n-grams.

**The trunk is looped.** A block is attention (in some blocks), a depthwise convolution, a shared expert, an **inner loop** and a second convolution. The inner loop runs the same routed experts several times; the router of
every iteration sees the token and a low-rank **SSM state** of the previous one, must pick at least `min_new` experts that the previous iteration did not, and weighs the chosen ones by a softmax of its normalised logits, so no weight
saturates. The **outer loop** runs all blocks again with the same weights, with a head and a loss after each pass. **ToPE** turns the time into a rotation: the noise level, the round and the iteration rotate the channels of the
router's input in pairs, as RoPE does a position, so which experts a token meets depends on the token and on when it is. *Effort* (`low` to `xhigh`) is the number of loops per step; `train.effort_mix` trains the extra ones.

**Two memories.** A text bank addressed by hashes of the 2- and 3-grams of the command (the addressing of Engram), and **VGRAM**, a visual bank addressed by the same n-grams crossed with codes of the latent of the source token
(signs of its principal components, with its neighbours, with the code of the frame): "this phrase on content like this". Every block routes the candidate rows from its state and the time; the best ones enter the experts as an
addition to the value branch.

**Parts of the text model v0id.** Residual families `plain`, `gate`, `mhc` (several streams, a Sinkhorn mixing matrix) and the cheap `static`, chosen per block; per-layer embeddings; blocks that read the K/V of an earlier block;
SwiGLU and SwiMGLU (one weight, four binary masks) experts; routers balanced by a bias, with no auxiliary loss.

**A dataset without pairs on disk.** The target is made, not guessed: a teacher of operations on Lab, exact in numpy, or a command of yours. A dataset is one file, `dataset.jsonl`, and the photos in `data/` next to it, each under
the hash of its bytes; the file holds per record only the hash of a photo, the program (its presets by their hashes, defined in the first line with their phrases) and the phrasings. The pairs are made while training from a pool of
records in memory that slides over the data, all of it a function of the dataset and the seed. Commands come in several languages, with a built negation in English and Russian, and validation photos (chosen by their hash) never meet the training ones.

**Training.** Two stages: `base` (identity on any photos) and `sft` (pairs of the teacher). Losses: flow matching on every outer pass, colour at low noise, a statistics head, an alignment of the routes with the command, and
**anchors** (on in the shipped configs): the flow loss counts the tokens that hold the corners of letters, the eyes and the turns of contours more, and holds their colour and their place in the decoded result. The start noise is coloured like a
picture (`flow.noise.beta`, 1 by default). The experts can start from a SwiGLU mixture of experts (DSMoE). Optimizers: AdamW, Muon, and `adamwqat`, NVFP4 weights trained in place without a master copy.

**Kernels and the file.** CUDA kernels built for the card and for the sizes of the model, forward and backward, faster than PyTorch for a training step and for inference, with a gradient equal to the autograd one and the same numbers
on every run. An `.srs` file holds the config, the weights (fp32, fp16 or NVFP4), the tokenizer and the VAE and C-RADIO. A model with NVFP4 weights keeps its experts at 4 bits on the card and runs them on 4-bit GEMMs.

**Tested.** Every kernel and its backward, the whole model by the loss and the gradient of every parameter, the sampler against diffusers, the bank against the reference of Engram.

</details>

<details>
<summary><b>Features</b></summary>

**Prompt**

- Four fields: the scene, the command, what not to do, details such as the strength. Colours are written as hex codes (`tint towards #ff8800 by 0.4`).
- A block of 100 statistics tokens of the source (percentiles, Lab moments, white balance, histograms, 32 levels each) and 4 continuous statistics tokens.
- The special tokens of the prompt sit after the 33 of Qwen4 in one list ([training/chatml.py](training/chatml.py)); text in a field never produces one.
- The text part is a small causal transformer (grouped-query attention, SwiGLU of about 8/3 of the width, per-layer embeddings) with a transformer initialisation. It reads the prompt once per picture; the result is cached for
  every step of the sampler.
- The command is a global signal: its vector (the mean of the command tokens, normalised) enters the trunk three ways ([docs/math.md](docs/math.md) §1.3, §2). The padding of the prompt is masked in the attention to the prefix.

**Trunk**

- Blocks of attention (every third; a sink key, a sigmoid gate, a prefix that never sees the noisy tokens), a depthwise 3 × 3 convolution, a shared expert, the inner loop and a second convolution.
- adaLN modulation from the time, the command and the iteration number, with a gate on every sublayer that starts open (`init.gate_std`); the matrices of the exits start as small noise, not zeros, and every group of weights has
  its scale (the memory rows at unit rms, the text part as a transformer; [docs/math.md](docs/math.md) §13).
- Flow matching, the sampler and the schedule of FLUX.2; the start noise is coloured by default (`flow.noise.beta` 1: amplitude spectrum `f^-beta` over the grid of the latents, 0 is white, `--noise-beta`,
  [docs/math.md](docs/math.md) §11).

**Experts and memory**

- Routed experts, SwiGLU or SwiMGLU (one shared weight and four binary masks) per block; routers with aux-loss-free balancing, one per iteration; their logits are normalised over the experts and the chosen experts are weighed
  by a softmax of them, so no weight saturates.
- **ToPE**, the time as a rotation ([docs/math.md](docs/math.md) §10). The time cannot make the choice independent of the token.
- The rule of new experts: from the second iteration at least `min_new` of a token's experts were not in the previous set.
- An n-gram bank as a memory of the prompt: the hashes of the prompt's 2- and 3-grams give candidate slots, a router per block weighs them, the best four enter the experts as an addition to the value branch (`mem_proj`, so the
  memory can steer what passes the gate).
- A second, visual bank: slots addressed by the n-grams of the command crossed with codes of the latent of the source token, made once per picture. A block chooses which of the two memories it reads.
- A low-rank SSM state carries what an iteration learned to the next one: its read, normalised, goes to the router and, through a learned scale, into the residual.

**Loops and effort**

- An inner loop per block and an outer loop of the trunk, any number of iterations, `{train, infer}` for each; a head and a loss after every outer pass.
- Effort levels (`low`, `medium`, `high`, `xhigh` or your own) are numbers of loops per step: more effort, more iterations, more time. `train.effort_mix` trains with a random effort so that the extra iterations are trained and
  not extrapolated.

**From the text model v0id**

- Residual types: `plain`, `gate`, `mhc` (several streams, a Sinkhorn-normalized mixing matrix) and the cheap `static` (the same streams, learned constant mappings); a block may choose its own type, so dynamic `mhc` can sit in
  a few blocks and `static` in the rest.
- Per-layer embeddings (`ple`) in the text layers and in the blocks.
- `kv_from`: a block reads the K/V of an earlier one.

**Data**

- A teacher of operations on Lab (exposure, contrast, fade, saturation, hue, warmth, tint, split tone, vignette, grain, sharpness, and presets made of them), exact in numpy. The target is made, not guessed.
- Backends: a preset is made by `lab` (the operations above), or by a program: `imagemagick`, `ffmpeg`, `gmic`, `darktable`, `script`. The same look on two backends is two presets (`vivid_lab`, `vivid_imagemagick`), each with
  the phrases of its own file.
- Your own presets: `<preset>_<backend>_phrases.txt` (what a person would say for it, a `[de]` line starts another language) and `<preset>_<backend>_command.txt` (the command line; a `lab` preset has `_ops.txt` with its operations); it is sampled, blended and negated like the built-in ones, and a preset is known by
  the hash of what makes its picture ([docs/guide.md](docs/guide.md), "Presets").
- Commands from a grammar in English and Russian, with strength and a built negation: the named component of the target is fixed to the source's, and every source meets the same command with different negations.
- Photos are split into train and validation by the hash of their bytes before the programs and the crops are made; some combinations of commands are held out.

**Training**

- Two stages: `base` (the source is the target, any photos) and `sft` (pairs from the teacher).
- Losses: flow matching on every outer pass, colour (Lab, ΔE76, statistics) at low noise, a statistics head, an alignment of the routes with the command; the anchors (on in the shipped configs): the flow loss is heavier on the anchors of the target (its
  corners, letters, the turns of its contours) and holds their colour and their place in the decoded result (`train.loss.anchor`, `--anchor-weight`, `--anchor-color`, `--anchor-position`,
  [docs/math.md](docs/math.md) §12; `python -m training.imganchor PICTURE` shows them).
- Optimizers: AdamW, Muon (hidden matrices) with AdamW for the rest, `adamwqat` (NVFP4 weights trained in place without a master copy, `e4m3` or `ue5m3` scales; `train.qat_backward_chunk` bounds the memory of its backward).
  No weight decay on the shifts and scales, the embeddings of the time, the memory rows, the router weights and the offsets; the dense AdamW has `ε = 10⁻¹²`.
- Everything in one YAML: the blocks, the loops, the prompt, the bank and a `train:` section; a flag overrides it.
- A start from the experts of a SwiGLU mixture of experts (DSMoE): the width, the neurons and the output matrix are refitted on the tokens each expert got.
- Run directory with `best.pt`, `last.pt`, `train.log`, `history.jsonl`, `metrics.json`. `--init` starts from the weights of a checkpoint with a fresh optimizer and schedule; it is a fine-tune, not a resume
  ([docs/guide.md](docs/guide.md#--init-is-not-a-resume)).

**Model file**

- One `.srs` file: config, weights of the denoiser, tokenizer, and by default the files of the VAE and of C-RADIO (`pack.py --no-full` leaves them out). Weight formats `fp32`, `fp16`, `nvfp4`; the masks are one bit per weight.
- It loads without PyTorch's training stack, without `mlops` and without a GPU.

**Kernels**

- CUDA kernels for the trunk, forward and backward, built for the architecture of the card on first use and cached by the hash of their sources. Every load is 16 bytes wide; no atomic adds of floats, so a run gives the same
  numbers every time.
- Matrix products stay cuBLAS and the NVFP4 layers, so QAT, autocast and gradient checkpointing work.
- A block of inference is one generated call (the depthwise convolutions, the shared expert, every iteration of the inner loop with the text and the visual bank, the router, the experts, the SSM state; plain, static or
  dynamic mHC residual); the experts of a block are one grouped GEMM instead of a launch each.
- **NVFP4 experts at inference.** A bundle with NVFP4 weights keeps the experts at 4 bits on the card (`--fp4 auto`) and runs them on the GEMMs of NVFP4EffMA, in two modes (`--fp4-act exact` as the QAT of training
  computes, `int8` faster with a little noise). The format and the arithmetic: [docs/notes.md](docs/notes.md).

**Running**

- `edit_img.py` for one picture, with the estimates of the picture written at every few steps.
- `chat.py` for a conversation of edits: the result is the next source; `/not`, `/scene`, `/note`, `/effort`, `/undo`.
- `serve.py --web` for the page: the source and the fields on the left, the result on the right, a button to download it, Stop; the API behind it streams the stages.

**Tests**

- Every kernel and its backward against the autograd of the expression it replaces; the whole model by the loss and the gradient of every parameter.
- The sampler against diffusers, the bank against the reference of Engram, the VAE round trip on the real weights.
- Every shipped config builds, runs on the NVFP4 GEMMs and takes a training step; the server is tested over HTTP, with a dropped connection and a second request that waits.

</details>

<details>
<summary><b>Edit a picture</b></summary>

```bash
pip install -r requirements.txt
python fetch.py train              # the FLUX.2 VAE and C-RADIO into data/models/ (they are not in a checkpoint); `python fetch.py --check` says what this machine lacks

python edit_img.py runs/img/best.pt in.png out.png --edit "apply warm_sunset, then exposure +0.5" --not "do not change the colors" --trust-remote-code
python edit_img.py model.srs in.png out.png --edit "tint towards #ff8800 by 0.4" --effort high --stages stages --preview-every 4 --trust-remote-code
```

Without `--vae` and `--radio` the two networks come from the files of a full `.srs`, else from where the training run kept them (a checkpoint records that), else from the hub by id. Pass the folders `fetch.py` made to name
others: `--vae data/models/FLUX.2-klein-4B --radio data/models/C-RADIOv4-SO400M`. C-RADIO's code runs only with `--trust-remote-code`, also from a bundle.

The sides of the picture are cut to whole tokens (16 px). `--effort` is a level of the model; `--outer` and `--inner` set the iterations of the loops directly.

An `.srs` with NVFP4 weights keeps its experts at 4 bits per weight on the card when `nvfp4effma` is installed, and runs them on its GEMMs (`--fp4 off` decodes them to dense weights instead, `--fp4-act int8` trades a little
noise for speed).

> [!IMPORTANT]
> The vocabulary of v0id-img has 49 special tokens of its own after the 33 of Qwen4. A tokenizer or a checkpoint of the text v0id does not fit; build the vocabulary with `--build-tokenizer`.

</details>

<details>
<summary><b>Train it on your own photos</b></summary>

```bash
pip install -r requirements.txt && python fetch.py train
C=configs/v0id-img-ref.yaml            # any model of configs/; its train: section names the VAE and C-RADIO folders of fetch.py; set trust_remote_code: true there after reading C-RADIO's code
python train.py --config $C --make-dataset photos/ --out runs/dataset --stage sft --min-side 288      # runs/dataset/dataset.jsonl and the photos in runs/dataset/data/; a tenth of them (by hash) are validation
python train.py --config $C --build-tokenizer --dataset runs/dataset --tokenizer runs/tok.json
python train.py --config $C --dataset runs/dataset --tokenizer runs/tok.json --out runs/img --trust-remote-code
python train.py --config $C --evaluate runs/img/best.pt --dataset runs/dataset --out runs/report --trust-remote-code      # its validation photos, and the held-out combinations of commands
```

The paths of the models, of the dataset, of the tokenizer and of the run folder can be written in the `train:` section of your YAML (`vae`, `radio`, `trust_remote_code`, `dataset`, `tokenizer`, `out`) and then dropped from
the commands; a flag wins. The editing scripts (`edit_img.py`, `chat.py`, `serve.py`) read no YAML: they take `--vae` and `--radio`.

**Two stages.** A first run on any photos is the identity (`--stage base`: the source is the target, the command says there is nothing to do); the pairs of the teacher (`--stage sft`) continue from it. The stage of a run is
that of its data; `--init` takes the weights of the first run and starts a new optimizer and schedule (it is not a resume). Both stages are streamed the same way, from a dataset, and share one vocabulary (trained on the sft
dataset, which says more words):

```bash
python train.py --config $C --make-dataset photos/ --out runs/base --stage base --min-side 288
python train.py --config $C --make-dataset photos/ --out runs/sft --stage sft --min-side 288
python train.py --config $C --build-tokenizer --dataset runs/sft --tokenizer runs/tok.json
python train.py --config $C --dataset runs/base --tokenizer runs/tok.json --out runs/base-run --trust-remote-code
python train.py --config $C --dataset runs/sft --tokenizer runs/tok.json --init runs/base-run/best.pt --out runs/sft-run --trust-remote-code
```

**Nothing is made up front.** A dataset holds, per record, the hash of a photo, its split, the program of the teacher and several phrasings of its command; the pairs are made while training from a pool of records in memory
that slides over the dataset. All of it is a function of the dataset and `train.seed`, so a step can be repeated. The photos are any folder of `.png .jpg .jpeg .webp .avif .bmp .tif .tiff` (subfolders are searched, two files
of the same bytes are one photo); they are linked or copied into `data/` under the hash of their bytes, so the dataset is a folder that can be moved. Around it:

- the crop of a record sits at a drawn point of what the photo overflows it by (`train.random_crop`; the validation set is cut at the centre), and `--min-side` leaves out photos that the crop would have to scale up;
- a mild random change of the tone and colour of the source before the teacher makes the target (`train.source_jitter`: the label stays exact, and the model learns the operation rather than the photos);
- the way a command is typed (`train.prompt_noise`: case, punctuation, "please"); neither this nor the jitter touches validation;
- the prompts of the presets are written from what each preset does, not from its pictures; the vocabulary is trained on them, and `--init` carries a checkpoint made with another vocabulary over by the string of each token.

The details: [docs/guide.md](docs/guide.md).

**The flow and the loss.** The start noise of the flow is coloured like a picture by default (`flow: {noise: {beta: 1.0}}`, an amplitude spectrum `f^-1` over the latents); `beta: 0.0` in the model YAML or `--noise-beta 0` on the
command line makes it white again, `0.75` is in between. Training and the sampler use the same one, and a model keeps it ([docs/config.md](docs/config.md#flow)). The loss can hold the detail of the target (the corners of
letters, the eyes, the turns of contours) with `--anchor-weight 1 --anchor-color 1 --anchor-position 1`: a heavier flow loss on the tokens that have it, and its colour and its place in the decoded result
([docs/config.md](docs/config.md#trainlossanchor)). `python -m training.imganchor picture.png --out DIR` shows what the anchors of a picture are.

**From a donor.** The experts can start from a mixture of experts of SwiGLU experts (DSMoE) instead of from noise. `fetch.py` downloads the donor, the VAE it was trained with and its code; `--capture-donor` runs the donor over
your photos and writes the experts and the tokens each of them received; `--init-donor` turns that into the starting checkpoint, with every transplanted expert written for the unit-rms inputs of the trunk and brought to the
output range of a fresh one (the donor must be at least as wide as the model: DSMoE-B is 768 wide):

```bash
pip install -r requirements-donor.txt && python fetch.py donor-b donor
python train.py --config $C --capture-donor data/models/DSMoE-B-E16 --images photos/ --out runs/donor.pt
python train.py --config $C --init-donor runs/donor.pt --tokenizer runs/tok.json --out runs/init.pt --radio-dim 1152
python train.py --config $C --dataset runs/dataset --tokenizer runs/tok.json --init runs/init.pt --out runs/img
```

A long run goes in the background; the log of a run is `<out>/train.log`. A shell alias for `python` is not seen by `nohup`: give it the interpreter's path.

```bash
nohup /path/to/python train.py --config $C --dataset runs/dataset --tokenizer runs/tok.json --out runs/img > runs/stdout.log 2>&1 &
tail -f runs/img/train.log          # appears after the model is built and the first pool is made
```

How the examples are made:

- **Exact targets.** A pair is a photo, a command and what the teacher's program made of it; the target is not a guess.
- **A command and its negation.** The same photo meets the same command with and without a protected component, so the model must read the field.
- **Honest validation.** A photo is in train or in validation, never both, and some combinations of commands are only in validation.
- **A first stage without a teacher.** `--stage base` trains the identity on any photos before the pairs.

> [!TIP]
> `--trust-remote-code` lets the code of the C-RADIO repository run (it extracts the features of the source): read it first. It needs `timm` (and `setuptools` on Python 3.12), which `requirements.txt` names;
> `python fetch.py --check` looks for every library of the VAE and of C-RADIO in the interpreter you run it with.
> `--radio DIR` and `--vae DIR` take the folders `fetch.py` made (or a hub id). Without RADIO use a config with `radio: null`.
> For 4-bit weights trained as 4-bit set `optim: adamwqat` in the `train:` section (CUDA, `mlops-optimizers`).
> `train.effort_mix` trains with a random number of loops, so that `--effort high` is not an extrapolation.

</details>

<details>
<summary><b>In the browser</b></summary>

```bash
python pack.py runs/img/best.pt                       # -> runs/img/best.srs, with the VAE and C-RADIO inside (--no-full: without)
python serve.py runs/img/best.srs --web --open --trust-remote-code        # http://127.0.0.1:8000/
```

A black page with purple frames: on the left the source picture (choose, drop or paste), the four fields of the prompt with their token budgets, the effort and the settings; on the right the result. While the sampler runs
the picture is replaced by its estimate every few steps (you choose how often, 0 for the end only) and by the finished one at the end. **Download** saves what is shown, **Stop** ends the run.

The same server is an API without the page. `POST /api/edit` streams JSON lines (`queued`, `start`, `step`, `stage`, `done`, `error`); see the head of [serve.py](serve.py).

> [!WARNING]
> The server computes one picture at a time and listens on `127.0.0.1` unless you pass `--host`. Behind another address use `--api-key`.

</details>

<details>
<summary><b>Why this design</b></summary>

- **Compose, don't fork.** A different task needs a different net: change the YAML, not the code.
  - blocks with their own attention, experts, loops, SSM state and memory
  - residual types, per-layer embeddings, shared K/V between blocks
  - effort levels, from one outer pass to as many as you want to pay for
- **Exact data.** The teacher is a set of operations, so a target is made, not found; the negation field is built from the grammar.
- **Ship one file.** `pack.py` writes an `.srs`: config, the denoiser's weights (fp32, fp16 or NVFP4; masks at 1 bit per weight), tokenizer and the files of the frozen VAE and C-RADIO, so the one file is the whole pipeline
  (`--no-full`: the denoiser alone, the networks then come from the hub or from folders you name).
- **Kernels fitted to the model.** They are built for the card and the sizes, cached by the text of their sources and compared with PyTorch on every run of the tests.
- **A page, not a notebook.** `serve.py --web` is one command and one file of HTML; nothing leaves your machine.
- **Hackable at every level.** A kernel is a small file with its backward next to it in `primitives/cuda/train/`.

</details>

<details>
<summary><b>Make it yours, contributing, layout, tests</b></summary>

**Make it yours**

- **Tune a kernel.** Edit a file in `primitives/cuda/train/` or `primitives/cuda/img/`. The cache key includes their text, so the next run rebuilds. `pytest tests/test_img_fused.py` compares the result with PyTorch.
- **Add a kernel.** Write it with its backward, add its signature to `TRAIN` in `dynamik/cuda_img.py`, wrap it in an `autograd.Function` in `model/fused.py` and add its comparison to the test.
- **Add a block feature.** `model/` holds the PyTorch definition and `model/config.py` the config schema; the kernels take the resolved config.
- **Add a preset of your own.** `my_film_imagemagick_phrases.txt` (what a person says, a phrase a line, `[ru]`, `[de]`, ... for other languages) and `my_film_imagemagick_command.txt` (the command line) in a folder, next to the shipped `presets/`
  (all the shipped looks of every program: `--presets presets presets/*/`):
  `python train.py --config $C --make-dataset photos/ --out runs/dataset --presets presets my_presets`
  (check one with `python -m training.imgteacher my_presets my_film_imagemagick photo.png result.png`; [docs/guide.md](docs/guide.md)).
- **Add an operation to the teacher.** `training/imgteacher.py`: an operation on Lab, its text in English and Russian and the component it belongs to for the negation.

**Contributing.** Pull requests are welcome and get merged as fast as time allows. The bar is simple: it has to work and it has to be fast. A faster kernel, a new operation of the teacher, a block feature or a better sampler
all qualify when:

- `pytest tests` passes against the PyTorch model
- `python bench.py <config> --tokens 576` (inference) and `python bench.py <config> --train` (a step of training) are not slower than what it replaces; paste the tables in the pull request

**Layout**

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
configs/        the YAML of the models
presets/        the looks of the lab backend (<preset>_lab_phrases.txt and _ops.txt); in presets/imagemagick/, ffmpeg/, gmic/, darktable/, script/ the looks made by those programs (_phrases.txt and _command.txt)
kernels/        the generated kernels of a model with its sizes baked in (infer_*.cu, train_*.cu) and their libraries, one folder per model (v0id-img-ref's is kept)
training/       img*.py: the prompt, the codecs, flow matching and its start noise (imgflow.py), the losses, the anchors of a target (imganchor.py), the teacher and the texts of its presets,
                the data (imgdataset.py: the dataset; imgsft.py: the pool that streams it; imgdata.py: crops, splits, programs of a source), the bundle, the session, the downloads and the
                capture of a donor; QAT, optimizers, the log
requirements*.txt   the libraries: the model and its pipeline; + the capture of a donor; + the tests
dynamik/        the build of kernels (nvcc, the cache, a file lock) and cuda_img.py, the generator and the loader of the kernels of v0id-img
primitives/     cuda/img/ and cuda/train/: the kernels of the trunk
text/           the tables of special tokens for the C text layer (gen_specials.py) and the layer itself
tools/          dtstyle_to_preset.py: darktable styles (.dtstyle) into presets of the darktable backend
bench.py        the time of a pass of inference (PyTorch, the kernels, NVFP4) or of a step of training
docs/           guide.md (how it works), config.md (every key), math.md (the model end to end and its formulas), notes.md (the implementation: NVFP4, the grouped GEMM, memory, the stream of samples)
tests/          pytest
```

**Tests**

```bash
pip install -r requirements-dev.txt
pytest
pytest tests/test_img_fused.py tests/test_img_variants.py       # the kernels and the residual / PLE / kv_from variants
```

- `CUDA_VISIBLE_DEVICES=<gpu>` adds the kernels (`nvcc`), the NVFP4 experts of inference (`nvfp4effma`), and the NVFP4 QAT and the bundle of a QAT model (`mlops-optimizers` as well).
  Without `nvfp4effma` those tests are skipped and a bundle runs on dense weights.
- `python -m pytest tests/test_img_reference.py` compares the sampler, the VAE and the bank with diffusers and Engram; it needs diffusers, transformers and sympy, and the code of Engram
  (`python fetch.py tests`) and a test picture in `tests/reference/` (not in the repository; the tests that lack their reference are skipped).
- The capture of a donor is tested on a small donor built from the real code of the donor (`python fetch.py donor-code`); without it, or without diffusers and omegaconf, those tests are skipped.
- Kernel builds take a file lock (`dynamik/build.py`), so any number of workers may ask for the same kernels at once.

</details>
