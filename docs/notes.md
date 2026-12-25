# Notes on the implementation

What is not mathematics: how the weights are stored, how the experts are computed, how the memory of a large picture is kept and how the training samples are drawn. The model, its formulas and its
objective are in [math.md](math.md) (the section numbers below are its), the config keys in [config.md](config.md), the usage in [guide.md](guide.md).

## 1. NVFP4 weights

### 1.1 The format

A weight tensor `W ∈ R^{R×K}` is stored as

```
codes   c_{rk} ∈ {0..15}      E2M1: sign bit + {0, 0.5, 1, 1.5, 2, 3, 4, 6}, two per byte (column 2j in the low nibble)
scales  s_{r,⌊k/16⌋}          one byte per 16 values of a row: E4M3, or UE5M3 (unsigned, 5 exponent bits)
global  g_r = amax_r / (6 S)  S = 448 for E4M3 scales, 114688 for UE5M3;  amax_r the amax of the tensor the row belongs to
value   Ŵ_{rk} = e2m1(c_{rk}) · s_{r,⌊k/16⌋} · g_r
```

Quantization (the arithmetic of Transformer Engine, used by `nvfp4effma.quantize` and by `pack.py --dtype nvfp4`): `S_enc = min(6 S / amax, FLT_MAX)` and `S_dec = 1 / S_enc` (that is `g`), the
scale of a block is `s = RNE_sat(block_amax · S_enc / 6) = block_amax · S / amax` (at most `S`: the byte is a number in the range of the scale type, and the global brings it back), and a
value is `E2M1_RNE_sat(x / (s · S_dec))`. Then `s · g = block_amax / 6`: the largest value of a block is the code `6`, every block is quantized relative to its own maximum. A QAT checkpoint
already holds codes in this form, so loading it introduces no further rounding.

**Stacking.** The weights of the experts are separate tensors, each with its own `amax`. A stack has `E m` rows and one global per row (`g_r` repeated over the rows of a tensor), so experts
of different magnitude share one matrix and one launch. All tensors of a stack must have one scale type and one `S`; otherwise the block runs on dense weights.

**Bytes.** `1/2 + 1/16` per weight plus 4 per row: `≈ 0.5625`, against 4 for float32.

### 1.2 The masks of SwiMGLU stay on the grid

`(M ⊙ W)_{rk} = M_{rk} · Ŵ_{rk}` is again a value of the same format with the same scales and global, because zero is the code `0`: clearing the nibble where `M_{rk} = 0` gives the masked weight
exactly, with no new rounding. The four masked copies are four arrays of codes over one array of scales; the masks themselves are stored as one bit per weight (bit `k mod 8` of byte `⌊k/8⌋`) and expanded
on the device only while the stack is built. A SwiMGLU expert is `5 · 0.5 = 2.5` bytes per weight of `W` for the five code arrays (and `5/16` for their scales) against 20 for a dense stack, and no
`4 h d` float32 logits exist at inference.

### 1.3 Two ways to take the activations

The GEMMs are those of NVFP4EffMA; both decode the weights inside the product, so no dense copy exists.

**W4A16 (`exact`).** `acc ← fma(e2m1_{rk} · s_{r,blk}, x_{jk}, acc)` (the product `e2m1 · s` is exact in FP32), one FP32 fused multiply-add per product with the activation in its own type, and the
global factor once in the epilogue, `y = g_r · acc`. So it is the product with the decoded dense matrix `Ŵ` up to the order of the sums, and it is what the QAT of training computes (`act = exact`).

**W4A8 (`int8`).** The activations are quantized per block of 16 values of a row:

```
sb = max_{i∈block}|x_i| / 127          q_i = RNE(x_i / sb) ∈ [−127, 127]
y = Σ_blocks  g_r · ( Σ_i (2 e2m1_i) q_i ) · s_{r,blk} · sb_blk · ½              the inner sum is an exact integer: 2·e2m1 ∈ {0, 1, 2, 3, 4, 6, 8, 12}
```

an integer dot product of 16 terms on DP4A (sm_61 and up).

*The noise.* The rounding error of an activation is uniform in `±sb/2`, variance `sb²/12`. For a block of 16 values of rms `σ_x` the maximum is about `2σ_x`, so `sb ≈ σ_x/64` and the relative
error of one activation is `1/(64√12) ≈ 0.45%` of its rms; a dot product adds independent errors weighted by the weights, so an output has an error of the same order. It perturbs every activation, and two things follow: (1) the router
takes a top-`K` of scores, so a token whose scores are close may choose another expert, and its result differs by far more than the noise; (2) the model is trained with `exact`, so W4A8 is an approximation, a
switch and not a default.

## 2. The memory enters the experts as a separate product

A dense stack would carry the memory in the same matrix, with the input row `[x | r]` of width `d + d_r` and zero padding where a weight does not read a part:

```
SwiGLU : rows [G 0; U M]          multiply-adds per pair 2h(d + d_r),    zeros multiplied  h d_r
SwiMGLU: rows [W 0; M_m⊙W 0 (×4); 0 M]     6h(d + d_r),                  zeros multiplied  5 h d_r + h d
```

The NVFP4 path uses the identity `[x | r][A | B]ᵀ = x Aᵀ + r Bᵀ`: one product with `k = d` over the `2h` (gate, up) or `5h` (`W` and its four masked copies) rows, and one with `k = d_r` that is
accumulated into the up half (SwiGLU) or written into the `E` columns (SwiMGLU): `2hd + h d_r` and `5hd + h d_r` multiply-adds, no zero multiplied. `z` has `2h` columns (SwiGLU) or `5h`/`6h`
(SwiMGLU without/with memory), and the activation kernels read `F | G_1..G_4 | E` as the formulas of math.md §3; the four SiLU products are never stored.

## 3. The grouped GEMM

After the sort by expert the rows of expert `e` are `[o_e, o_{e+1})` (the prefix sums of the counts `n_e`, `Σ n_e = n`) and the product is `C_e = X_e W_eᵀ` for every `e`, `E` products of
heights that depend on the data. The host does not know the heights, so the work is cut into tiles of `BR` rows of one expert by 64 columns, and the schedule is made on the device:

```
t_e = ⌈n_e / BR⌉ row tiles,   T_e = Σ_{j<e} t_j  (written by the same pass that makes the offsets)
grid = ( ⌈n / BR⌉ + E ) · ⌈M / 64⌉ blocks  ≥  Σ_e t_e · ⌈M/64⌉              (a partial tile per expert is the most the split can make)
block β: column tile β mod ⌈M/64⌉, row tile ρ = ⌊β / ⌈M/64⌉⌋; ρ ≥ T_E → return;  e = the largest e with T_e ≤ ρ (binary search; experts without tiles repeat a start);
         first row o_e + (ρ − T_e) BR,  height min(BR, o_{e+1} − first)
```

Two tiles by the mean rows per expert: `128 × 64` and, under 64 rows per expert, `32 × 64`. The padding is `BR⌈n_e/BR⌉ − n_e < BR` rows per expert, about `BR/2` on average, so the wasted fraction is of
the order `BR / (2 n/E)`: large for a tall tile when experts get few rows, which is why the grouped product pays only under about 500 rows per expert, in float32, before Volta. Every output is one thread's sum over `k`
in a fixed order, so a run gives the same numbers every time.

## 4. Pieces of the tokens, and the memory of a large picture

**Tokens are independent.** For a token the result of the experts depends on its `u_i`, `r_i`, the chosen set and weights and on the weights of the experts, and on nothing of another token;
the sort only reorders the rows and the combine puts them back. So the experts of `N` tokens equal the experts of any split into pieces. The router, the state of math.md §4 and the memory reads are per
token too, except the normalisation of the read of the state (math.md §4), which takes one number per item, computed before the experts of the iteration run; the depthwise convolution and the attention are not
per token and are not cut. A piece is `max(1, ⌊ chunk_mb · 2^20 / (K (2d + d_r) b) ⌋)` tokens (`(2d + d_r) b` bytes per pair: the input row and the
output row; the other buffers are smaller multiples), whole items when the batch has several (the modulation is per item).

Arithmetic for `d = 2048`, `d_r = 128`, `K = 4` at 2K (9216 tokens), float32: 16.9 KB per pair, `192 MB` is 11.9 k pairs, 2,979 tokens, so 4 pieces of the 9216 tokens and the buffers of the experts
are a third of the size.

The buffers that grow with `N` at 2K, float32: the state `[N, S, d]` 300 MB; `u`, the mixed input, the branch `[N, d]` 3 × 75 MB; the experts without pieces `x`, `out`, `z`, `h` about
800 MB; the rows of the visual candidates 300 MB (not made, below); the scores of the text bank `[N, C]` up to 90 MB. In PyTorch the read of the per-layer embedding and the mixing of the streams make
temporaries of the size of the state, which is why those read the tokens in pieces (2048) and add in place.

**The visual bank.** The slots do not depend on `σ` or on the noisy tokens, so they are made once per sample (at inference once per edit, over all steps of the sampler). A matrix of the
rows of all candidates would be `N K d_h` numbers (`9216 · 128 · 64 · 4 B = 302 MB` for a 2K picture); the kernels of inference keep the slots (`N K` integers, 4.7 MB), the table
(`R d_h`, shared) and `ρ` over the table (`R`), and read `m_{σ(i,s)}` where it is needed: the scores kernel for every candidate, the weighted sum for the chosen ones. The result is the same
as with the matrix; the PyTorch path (training, and the blocks that cannot run on the kernels) makes the matrix once and keeps it.

**ToPE.** `R u` is `3d` multiplications and additions a token and an iteration (the pairs are independent), `P (ro_max + r_max)` learned angles in the model and no other parameter: the router is `2d × E`
weights per iteration, none of them reads `temb`. The cosines and sines of a pass are made once, `[B, P, 2]` per iteration, and the inference kernel turns `u` and the read to float with one elementwise
launch before the GEMM of the router.

## 5. The stream of training samples

The data of a run is a list of records `R = (r_1 … r_n)` of the training photos (a record is a photo, a program of the teacher and its phrasings; the combinations held out for the composition
test are not in it) and a seed `σ`. Nothing else is stored, and every quantity below is a function of `(R, σ)`.

**Order.** The sources (distinct photos) are ordered by their hash. In epoch `e` they are permuted by `rng(σ, 1, e)`, and the records of each source follow it in the order of the dataset, which
gives the sequence `π_e` of the `n` records. The infinite order puts epoch after epoch: the record at position `p` is `π_{⌊p/n⌋}[p mod n]`.

**Window.** With a pool of `K` records and a rotation `ρ`, batch `s` (0-based) sees the positions `W_s = [ρ s, ρ s + K)`: `ρ` records are replaced per batch. A batch of `B` samples takes
`B` distinct positions of `W_s` drawn by `rng(σ, 2, s)`, and for each a seed from the same generator, which decides the phrasing of the command (one of the phrasings the record has) and whether the
caption is dropped (with probability `empty_rate.scene`). A record stays in the window `K/ρ` batches, so it is drawn `B/ρ` times on average (2 for `B = 2, ρ = 1`), and `ρ/B` records are made per
sample drawn; `ρ > B` makes records that are never drawn. A run from batch `s_0` needs only the entries of `W_{s_0}`: the batches before it are not made.

**The crop.** The photo of size `(W, H)` is scaled by `max(w/W, h/H)` to `(W', H')` to cover the crop `(w, h)`, and the crop sits at `(⌊u (W' − w)⌋, ⌊v (H' − h)⌋)` with `(u, v) = rng(σ, 3, p)`
for the record at position `p` of the infinite order (`(½, ½)`, the centre, for the validation records and with `random_crop` off): a record that comes again in the next epoch has a
new `p`, so it shows another part. A photo with `W' = w` and `H' = h` (16:9 for 512 × 288) has nothing to choose. The encodings of the source (the VAE and C-RADIO) are shared by the records that have the same corner, so the cost is
that of one pass per distinct crop.

**The tone of the source and the way a command is typed.** With probability `p_j` (`source_jitter`), decided by `rng(σ, 4, p)`, the cut source `x` is replaced by `x' = Q(T_j(x))`, where `T_j` is a program of the
teacher with one to three distinct operations out of exposure `ev ∈ [−1, 1]`, contrast `∈ [−0.4, 0.4]`, saturation `∈ [−0.5, 0.5]`, warmth `∈ [−0.5, 0.5]` and tint `∈ [−0.4, 0.4]`, each value
uniform to two decimals, and `Q` the return to the 8-bit grid. Everything after is made from `x'`: the latents and the features, the statistics that enter the prompt, and the target `T_r(x')` of
the program `r` of the record, so the label is exact. With probability `p_t` (`prompt_noise`) the `edit` field is typed otherwise: a case (as written, lower, first letter up), a filler
opening with probability 0.4 (six per language), a closing full stop or exclamation mark (half of the draws none).

**What a record costs.** The entry holds the latents of the source and of the target (`2 · 576 · 128` half numbers: 0.28 MiB at 512 × 288), the target picture (`288 · 512 · 3` bytes, 0.42 MiB, the
colour loss compares against it), and the statistics, and shares the C-RADIO features of its source (`576 · 1152` half numbers, 1.27 MiB), which the records of one source (together in the
order) reuse: a pool of `K = 100` records over about 22 sources is 100 MiB. A record is built from one pass of C-RADIO and the VAE per source and one pass of the VAE per record, and `ρ = 1` makes four times fewer
records per sample drawn than `ρ = 4`.

**The cache of the first pool.** A record is a function of its position `p` alone (the record at `p`, the crop `rng(σ, 3, p)`, the jitter `rng(σ, 4, p)`), so what it holds can be kept: the records at the positions below `K` plus the
lookahead are written as `<p>.npz` (the arrays of the entry; the record itself is read from the dataset) into a folder named by the hash of the file of the dataset, `σ`, the crop, the two draws, the VAE and C-RADIO of the run, the type
C-RADIO computes in and the version of how an entry is made. A run with that key reads them instead of building them; a file that is missing or not whole is built and written again (written as a temporary file and renamed).

**Determinism.** The order, `W_s`, the draw and the phrasing are the arithmetic above; the picture of a record is the exact teacher on the 8-bit crop of the photo (numpy, no random state but the
seed of the grain that the program carries), encoded by the frozen VAE and C-RADIO. The batches are therefore the same at every run on the same photos up to the nondeterminism of the card's
convolutions (the latents differ in the last bits); the hash of a photo is checked when it is read, so a changed file stops the run instead of changing the data.

## 6. The size of a model in a name

A model of the ladder is named `total-Aactive`, the two numbers rounded to two digits. *Active* is what a token meets in one iteration of the inner loop: the blocks without experts, `K` of the `E` experts,
the router of one iteration, the layers that read and write the token; the tables of the banks, the embeddings and the prompt layers are not counted, nor is the reuse of the weights by the loops
(`python -m model.budget configs/*.yaml` counts both, and the FLOPs of a step of the sampler, from the config alone).

## 7. What the colour window and the anchors cost

The colour loss ([math.md](math.md) §9) decodes only the samples whose noise is small enough to count, and the decoder runs backward block by block: each up block of the VAE keeps its input and is run again alone, so a
window costs the activations of one block, not of the whole decoder. The two terms of the anchors (§12.3) use the window that is decoded anyway, so they add no pass of the decoder; they add the backward through the
score. At most 512 anchors of a window (the highest scores) take part. The score of the prediction is recomputed in the backward (a checkpoint) instead of keeping the eight shifts of its three scales.
The anchors of the target are made without gradient in a few operations over the batch, on the device of the step, so nothing is stored with the data; the weight on the tokens is a `[B, N]` map, and the error per token
is computed once for both the plain loss that is logged and the weighted one that is trained.

## 8. Optimizer settings that follow from the scales

The rows of the banks, the routers, the offsets of the experts, the shifts, scales and gates of the blocks, the embeddings of the round and of the iteration and the phases of ToPE are not decayed by the
optimizer (the groups are in [config.md](config.md)), and the dense AdamW has `ε = 10⁻¹²`: the gradient of the banks, of their readers and of `W_S` at the start is under `10⁻⁸` per element, and an `ε` of
`10⁻⁸` would make Adam a plain SGD with a tiny rate on them.
