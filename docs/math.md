# The mathematics of v0id-img

The model from end to end, with its formulas: the inputs and their encoders, the prefix, one evaluation of the trunk, the heads and the sampler that ends in the finished picture (§1); then what is
new in it: the looped trunk and its time-conditioned experts (the time turns the input of the router, ToPE, §16), the state that runs through the iterations, the two n-gram memories (the text bank and **VGRAM**, the visual one), the families of residual
connections, the per-layer embeddings and the objective (part I, §2–§10). Part II is the numerics of the implementation that are not obvious from the code: NVFP4 weights, the split of the memory
product, the grouped GEMM, the pieces of the tokens. The config keys are in [config.md](config.md), the usage in [guide.md](guide.md).

Numbers marked *measured* come from a GTX 1080 (sm_61) with random weights; numbers marked *estimate* are arithmetic on sizes, not measurements.

Notation. `y ∈ R^{N×d}` the state of the `N` tokens of the picture (`N = h·w` positions of the VAE grid), `d` the width of the trunk (`D` in part II), `P` the prefix of the prompt, `σ` the
noise level, `temb` the embedding of `σ`. `RMSNorm(x) = x / √(mean(x²) + ε)` without a weight. `SiLU(x) = x·sigmoid(x)`.

---

# Part I. The model

## 1. The whole model, from the picture and the command to the finished picture

The task: given a picture `x` and a command (a name of a processing, or words), produce the picture `y` that the processing makes of `x`. The model works in the latent space of a frozen VAE and
is a **denoiser in a flow-matching sampler**: it predicts the velocity that carries noise to the latent of the edited picture, conditioned on the source and the command. Everything that does not
depend on the noise level `σ` is made once per edit; the trunk is evaluated once per step of the sampler.

### 1.1 Encoding the inputs (once per edit)

**The picture.** The sides are cut to multiples of 16 (one token is 16 × 16 px). Two frozen encoders read it, fed on the same token grid of `N = (H/16)(W/16)` positions:

```
z_x = ( patchify_{2×2}( VAE_enc(x) ) − μ_bn ) / √(σ²_bn + ε)      ∈ R^{N×128}    the FLUX.2 VAE (32 latent channels at stride 8, 2×2 patches → 128), normalised by the BatchNorm statistics of its latents
f_x = RADIO(x)                                                     ∈ R^{N×D_f}    the dense features of C-RADIO (patch 16), tokens aligned 1 to 1 with z_x
```

**The statistics of the source** `stats(x)` (never of the target): percentiles (1, 5, 25, 50, 75, 95, 99) of the lightness `L` and of R, G, B (28 values), the mean and the spread of Lab (6),
the white balance by gray-world (2), three percentiles of the chroma (3), and 16-bin histograms of L, a, b (48): 87 values in 11 groups. They enter the model twice, as two paths to one information:

```
tokens:      each value u ∈ [0, 1] → round(31 u) → the token <|bin_k|> (32 levels), after the marker of its group:  <|vg_stats|> … <|vg_stats_end|>, 100 positions
continuous:  s(x) ∈ R^3815 = [ 39 scalars ; Lab histograms 3×64 ; a 3D Lab histogram 8×8×8 ; a 32×32 RGB thumbnail ]  →  S = reshape( W_S s(x), [K, d] )     K continuous tokens
```

The first is coarse, discrete and well conditioned; the second has what the first lacks (fine histograms, the 3D histogram, the thumbnail).

**The command** has four fields: the scene `p` (a caption, may be empty), the edit `q` (the command itself; a hex colour `#rrggbb` is written as it is), the negation `m` ("do not change the
brightness"; empty if nothing is excluded) and the note `n` (the strength and other parameters). They are tokenised (budgets of tokens per field) and laid out in a sequence of fixed length, so the
shapes are static:

```
position 0                 <|im_start|>
then                       <|vg_scene|> enc(p) <|vg_edit|> enc(q) <|vg_not|> enc(m) <|vg_note|> enc(n) <|im_end|>   padded with PAD up to the text length (156 in the reference config)
then 100 positions         the statistics block above                                                            total L = 256
```

From the same ids two sets of addresses are made on the CPU, which depend only on the text: the candidate slots of the text bank (§5) and the n-gram hashes `γ` of VGRAM (§6.1).

### 1.2 The prefix `P` (once per edit)

The text layers turn the sequence into vectors that attention can read:

```
original = W_up Emb[ids]                                         Emb: vocabulary → 128 (factorised), W_up: 128 → d;  the rows of the <|bin_k|> tokens start as a smooth function of the level k
T = RMSNorm_w( Readout( TextLayer_2( TextLayer_1(original) ) ) )   ∈ R^{L×d}                  RMSNorm_w: the final norm of the prompt, with a learned weight
TextLayer(x) = x + Attn_causal(RMSNorm x)  then  + SwiGLU(RMSNorm x),  each added by the residual of the config, then the read of the per-layer embedding of the token ids (§8)
P = [ T ; S ]                                                     ∈ R^{(L+K)×d}
```

The attention of a text layer is causal grouped-query attention with a 1-D RoPE, so the command tokens read earlier fields (`q` reads `p`, `m` reads `p` and `q`, ...), the block of statistics
reads the whole command (it mixes "what is there" with "what is asked"), and the text part does not depend on the picture at all. `S` is projected directly and has no attention among `P`.
A PAD position has its value zeroed and its key replaced by a learned `K_pad`, so it acts as a sink and no mask is needed. The keys and values of `P` for each attention block are made once and kept for
all steps of the sampler.

### 1.3 One evaluation of the trunk (once per step of the sampler)

Given the noisy tokens `X_σ` (the sampler's current state), the clean source `z_x`, the features `f_x` and the prefix:

```
y_0 = E_n(X_σ) + E_s(z_x) + W_r f_x                         E_n, E_s: 128 → d;  W_r: D_f → d.  The source enters by position, not as extra tokens
p_l = per-layer vectors of the blocks, a normalised projection of y_0 (§8)
y   = y_0 expanded to S identical streams (when the residual has streams, §7)
for ro = 1 … R_out:                                          outer iterations, the weights shared, the state y carried on
    temb_ro = temb(σ) + e_out[ro]
    for each block: the five steps of §2 (attention reading P, depthwise conv, shared expert, R_in iterations of the time-conditioned experts with their memories and state, depthwise conv)
    v̂_ro = head(y, temb_ro)                                  §1.4;  a head after every outer iteration in training, only after the last at inference
```

The source is only ever added to `y_0` and then lives in the residual; the prefix is read by the attention blocks and, through the memories, by the experts. The sequence the trunk processes is just
the `N` tokens of the picture.

### 1.4 The heads

There are three kinds of head, one for the sampler and two that exist only to shape the training.

**The velocity head** (what the sampler uses). After an outer iteration the streams are read out into one (a sigmoid mix for mhc/static, the identity otherwise), normalised with a modulation that
depends on the time, and projected to the 128 channels of a token:

```
(shift, scale) = Linear( SiLU(temb_ro) )                      d → 2d
v̂_ro = proj_out( RMSNorm(Readout(y)) ⊙ (1 + scale) + shift )  d → 128;  proj_out starts as weak noise
```

The same weights serve every outer iteration (the head knows the iteration through `temb_ro`). In training every iteration's output is a prediction (deep supervision, §9); at inference the
prediction is that of the last one, `v̂_{R_out}`.

**The statistics head `Ŝ`** (training only). A small network that predicts the statistics of the **target** picture from what the prefix holds:

```
Ŝ(x, q) = Linear( SiLU( Linear( [ mean_pool(T over the positions of the statistics block) ; mean(S) ] ) ) )       2d → d → 82
```

It has no role at inference. Its loss (`‖Ŝ − S(y)‖₁`) forces the prefix, which has seen the command and the statistics of the source, to carry the information about what the result will be:
the command acts on the numbers of the source, and this head can only be right if the prefix has them combined.

**The route-alignment head `MLP_a`** (training only). The signature of the routes of a sample, `g` = the mean router probability of every (block, inner iteration), concatenated
(`Σ_blocks R_in · E` numbers), goes through `Linear → SiLU → Linear` (to `d`) and is pulled toward the pooled embedding of the command (`1 − cos`, §9). It makes the routing depend on what is asked,
not only on the picture.

### 1.5 The sampler and the finished picture

```
σ_i = e^μ / ( e^μ + 1/s_i − 1 ),   s_i = linspace(1, 1/steps),   σ_steps = 0           the schedule of FLUX.2 with the empirical shift μ(N, steps); 28 steps by default
X ~ N(0, I)  ∈ R^{N×128}
for i = 0 … steps − 1:   X ← X + (σ_{i+1} − σ_i) · v̂(X, σ_i)                          Euler; v̂ = the velocity head of the last outer iteration
picture = clamp( ( VAE_dec( unpatchify( X · √(σ²_bn + ε) + μ_bn ) ) + 1 ) / 2, 0, 1 )
```

The one-step estimate of the target at any moment is `ẑ = X_σ − σ v̂` (it is what the losses and the previews of the server decode). The *effort* of an edit is the number of cycles per
step: `low` is one outer iteration, `medium` the trained numbers, `high` and `xhigh` one and two more iterations of both loops (iterations beyond the trained ones reuse the last trained
embedding, router and bias).

**In training** the same trunk is trained on triples `(x, command, y = F(x))` made by a teacher (operations in Lab, a grammar of programs, ImageMagick): `z_y` is the latent of the target,
`X_σ = (1 − σ) z_y + σ ε` with `ε ~ N(0, I)` and `σ ~ logit-normal(0, 1)`, and the target velocity is `v* = ε − z_y`.

## 2. The looped trunk and the modulation

`R_out` outer iterations of `L` blocks with shared weights; every block has an inner loop of `R_in` iterations of its experts. The time enters as an embedding that grows by the
iteration indices:

```
temb       = MLP( sinusoid_256(1000 σ) )
temb_ro    = temb + e_out[ro]                       outer iteration ro
temb_ro,r  = temb_ro + e_in[r]                      inner iteration r;  beyond the trained number the last embedding is used
e_out, e_in                                           learned, start as the sinusoidal features of the numbers 1, 2, ... at unit rms (periods 100 and 10000), so that the number of the round and of the iteration is as visible as σ
```

**Modulation.** One modulator for all blocks with a low-rank bottleneck makes, for the outer iteration, the sets of the block `l`:

```
m_{ro,l} = Linear_{128→21d}( Linear_{d→128}( SiLU(temb_ro) ) ) + δ_l           δ_l ∈ R^{21d} of the block
→ seven sets (shift, scale, gate) of width d for three inner iterations:  att, dw, sh, loop_1, loop_2, loop_3, dwo      (4 + R_in sets in general)
mod_x(y) = RMSNorm(y) ⊙ (1 + scale_x) + shift_x          (the input of a sublayer);        y ← y + gate_x ⊙ branch
```

The gates of the sublayers start as noise `N(0, 0.1²)` (`init.gate_std`), and the matrices of the exits (`proj_out`, the SSM's `W_B, W_C`, the value matrix of VGRAM, the output norm of the PLE read) as weak noise
`N(0, 0.02²)` (`init.weak_std`), not zeros: at zero, the product of two zero factors (the gate and the output of the branch) has zero gradient in both, so nothing would learn. With the weak noise, 50 times weaker than
the usual `1/√fan_in`, the exits are near zero and the gradient reaches the body at the first step; the gates are open far enough for a block to write from the first step, so what a block chooses and what the time says
reaches the loss early. What stays at zero are the balancing biases (counters, not weights) and the sink key.

**A block** on the outer iteration `ro`:

```
(1) if the block has attention:  y ← y + gate_att ⊙ Attn( mod_att(y), P )               GQA over the noisy tokens that reads the prefix; bidirectional, a sink key, a sigmoid gate on the output
(2)                              y ← y + gate_dw  ⊙ DW_in( mod_dw(y) )                  depthwise 3×3, dilation per block
(3)                              y ← y + gate_sh  ⊙ Shared( mod_sh(y) )                 the shared expert
(4) for r = 1..R_in:             y ← y + gate_{loop_r} ⊙ z_r                            the experts and the state of §3, §4
(5)                              y ← y + gate_dwo ⊙ DW_out( mod_dwo(y) )
```

After every outer iteration a head `proj_out(AdaLN(y, temb_ro))` predicts `v̂_ro` (deep supervision, §9). Blocks may differ in `R_in`, expert kind, width, memory and residual.

## 3. Time-conditioned experts

For iteration `r`, with `u_r = mod_{loop_r}(y)`:

**The router** knows the time and what the state of the previous iteration read:

```
l_{i,e} = [ R(t) u_i ; R(t) read_{r−1,i} ] · W_rt^{(r)}[:, e]                       W_rt^{(r)} ∈ R^{2d×E}, its own for every iteration, float32
s_{i,e} = l_{i,e} / sqrt( mean_{e'} l_{i,e'}² + 10⁻⁶ )                                the logits of a token normalised over the experts (RMSNorm, no weight)
score   = s + b_{r,e}                                                                b: selection bias, aux-loss-free, its own for (block, iteration)
```

`R(t)` is the rotation of the time of the pass, `t = (σ, ro, r)`: the noise level, the round of the outer loop and the number of the iteration of the inner loop (§16, **ToPE**). The experts are
conditioned on it through the router, and that is what they are: which experts a token meets is a function of how noisy the picture is and of how far into the loops it is, so the computation is
different at different times without being told what the time is, and the order of the iterations is part of what is chosen. The time acts on how the token is read and not as a term of its own, so
the choice is always a function of the token and the time together. The time embedding `temb_{ro,r} = temb(σ) + e_out[ro] + e_in[r]` conditions the rest of the block (the modulation, the SSM, the memory reads).

**At least `min_new` new experts.** For `r = 1`: the top-`K` of the score. For `r ≥ 2`, with `prev` the set of the previous iteration for this token:
`new` = the best `min_new` of the experts not in `prev`, `rest` = the best `K − min_new` of the others, `S_i = new ∪ rest`; the weights are the softmax of `s` over the set, times `K`:
`g_{i,e} = K exp(s_{i,e}) / Σ_{e'∈S_i} exp(s_{i,e'})`, so they sum to `K`. So an iteration cannot repeat the previous one, which is what makes extra iterations add capacity rather than recompute.
Needs `E ≥ K + min_new`.

**Why normalised logits.** The scale of the logits is fixed (`mean s² = 1`, so `|s| ≤ √E`), so the softmax over the chosen experts cannot saturate to 0 and 1 unless one `s` carries the whole budget. A chosen
expert whose weight is zero is computed and gets no gradient: the weight of an expert is the factor of the gradient of its matrices. Here every chosen expert keeps a weight, and the gradient reaches the logits of all
experts, also those not chosen, through the normalisation.

**The scale of a transplanted expert.** An expert initialised from a donor (`model/donor.py`) is written for inputs at unit rms and made to write at the rms of a freshly initialised one: the calibration tokens of the
donor have their own rms `s`, so the expert takes `G' = s G`, `U' = s U` and computes on a unit-rms input what the donor computes on `x` (a SwiGLU is quadratic in its input: with the weights as they are, the output is
`(1/s)²` times larger); and the output matrix `P` is multiplied by one factor so that the rms of its output on those tokens equals that of a fresh expert of the block on them. Without the second step the experts
that came from the donor write tens of times more than the ones that did not, the router learns to avoid them and only the experts that were not transplanted carry weight.

**Experts** take their input shifted by a per-expert offset (two vectors per expert, `2d` parameters) and read a memory `r_i ∈ R^{d_r}` (§5, §6; zero without one):

```
x_i^{(e)} = u_i ⊙ (1 + a_e) + c_e
SwiGLU : f_e = D_e ( SiLU(G_e x) ⊙ (U_e x + M_e r) )                                        G_e, U_e ∈ R^{h×d}, M_e ∈ R^{h×d_r}, D_e ∈ R^{d×h}
SwiMGLU: f_e = D_e Σ_{m=1..4} SiLU(G_m) ⊙ (F − G_m + M_e r),   F = W x,   G_m = (M_m ⊙ W) x          one W ∈ R^{h×d}, four binary masks M_m (straight-through)
z_i = Σ_{e∈S_i} g_{i,e} f_e(x_i^{(e)}, r_i)
```

In the SwiMGLU form `F − G_m = ((1 − M_m) ⊙ W) x`: the pair `(G_m, F − G_m)` is the gate and the value computed from the complementary halves of one weight. The memory enters the value
branch of both kinds (the product `M_e r` is added to the value, so it can steer what passes the gate). The shared expert is of the same kind, without memory and without offsets.

**Balancing without a loss.** After every optimizer step `b_{r,e} ← b_{r,e} + u · sign(mean load − load_{r,e})`, the load counted per iteration and `u` the key `router_bias_lr` of the block
(`10⁻³` in the reference config); an iteration that saw no tokens keeps its bias. The bias changes the choice but not the weights `g`.

## 4. The state that runs through the iterations

A low-rank state per token, in the style of a selective SSM, carries what an iteration did to the next one: its read goes into the router and into the residual:

```
p_i      = z_i P_down                                    P_down ∈ R^{d×ρ}
Δ_i      = softplus( W_Δ [u_i ; temb_{ro,r}] + b_Δ ) ∈ R^ρ          forgetting step, depends on the input and the time
B_i, C_i = W_B u_i, W_C u_i ∈ R^n,     A = −exp(A_log) ∈ R^{ρ×n}
s_r      = exp(Δ_i ⊙ A) ⊙ s_{r−1} + (Δ_i ⊙ p_i) ⊗ B_i             s ∈ R^{ρ×n},  s_0 = 0, reset at every pass of the block
read_r   = ( s_r · C_i ) P_up / rms_item(( s_r · C ) P_up) ∈ R^d unit rms over the tokens and the width of the item; into the router of iteration r + 1 and into the residual
y        ← y + gate_{r+1} ⊙ ( z_{r+1} + σ ⊙ read_r )              σ ∈ R^d, weak noise at the start, one vector per block with an SSM
```

`ρ n` numbers per token (96 × 4 = 384 in the reference config; the rank and the size are keys of every block).

**Why the read is normalised and written to the residual.** The state of an untrained block is tiny (`Δ ∈ [10⁻³, 10⁻¹]`, `W_B, W_C` weak noise), so its read is far below the `u` term of a router logit, and the gradient
of `P_down, P_up, W_Δ` through a product of weak factors that ends in the router only is below the `ε` of Adam: the path is a saddle at the start. The read at unit rms makes the path independent of the size of the state:
`σ` is the only weak factor, and the gradient of `P_up`, `W_C`, `W_B` is that of a branch of the residual.

**Per item, not per token.** In a block with two iterations the state makes one step, `s_1 = (Δ ⊙ p) ⊗ B`, and `read = ((Δ ⊙ p) P_up) · (B · C)`: the vector times the scalar `B·C` of the token. A normalisation per
token would divide that scalar out, and `W_B`, `W_C` would get no gradient. The statistic is taken over all tokens and the width of one item: the same independence from the size of the state, and the tokens keep
their relative gain `B·C`, which is what makes the state selective.

## 5. The text bank (Engram-style n-gram memory)

A table of learned rows addressed by hashes of n-grams of the **command**, shared by all blocks and samples. The addressing follows Engram (deepseek-ai/Engram, checked against it in
`tests/test_img_reference.py`):

```
compressed vocabulary:  ids whose texts coincide after NFKC, NFD, accent removal, lower case and collapsing of spaces get one id  cid
orders n = 2, 3;  8 heads per order;  every head has its own table of a prime number of rows, the primes distinct (the next prime after the previous one, from `table − 1` for each order)
mix_n(j) = XOR_{k=0..n−1} ( cid_{j−k} · a_k ),   a_k = 2 r_k + 1,  r_k drawn once from a seeded generator
slot(j, n, h) = offset_{n,h} + ( mix_n(j) mod p_{n,h} )
```

The windows are taken inside each of the four fields of the prompt (scene, edit, not, note) separately; a window with a special token is skipped; the candidates of a sample are the slots of all
its windows (up to 2400), and they depend only on the text. Every block reads them with a router of its own, in parallel with the router of the experts, with the time in the query:

```
k_s      = RMSNorm( W_k m_s ) ∈ R^d              keys of the candidate rows m_s (a row has width d_h, the keys live in the width of the trunk)
q_i      = RMSNorm(u_i) + W_tq · temb              the query of token i
a_{i,s}  = ⟨q_i, k_s⟩ / √d
α_{i,s}  = sigmoid( sign(a) · √max(|a|, 10⁻⁶) )   the gating of Engram
R_i      = top-k_m over the candidates of  α_{i,s} + b_s
r_i      = Σ_{s∈R_i} ( α_{i,s} / Σ_{R_i} α ) · W_v m_s ∈ R^{d_r}
```

The balancing bias `b_s` moves like the one of the experts, on the slots that were candidates in the batch. What the bank gives that attention does not: an exact lookup of what a phrase
means for processing (the row is what the loss made of "warm sunset"), not a computation.

## 6. VGRAM: the visual n-gram bank

The text bank knows the command; it cannot tell a dark frame from a light one. VGRAM keys a row by **the pair (an n-gram of the command, a code of the content of the source token)**: a hint
"for this phrase and content like this, do so". It is a separate table with its own router and its own read in the blocks that have `vmemory`; the experts of such a block read both,
`r = [r_text ; r_vis]` (the input width of `M_e` is the sum of the two widths).

### 6.1 The n-grams of the command

For each field `φ` with a quota `q_φ` in `vbank.fields`: the list of the whole field, then its bigrams, then its trigrams (compressed ids, windows with a special token skipped); the first
`q_φ` of them, missing places `−1`. A gram is a 63-bit hash

```
γ = mix( … mix( mix( mix(seed · 31 + φ_index + 1) ⊕ window_length ) ⊕ (cid_1 + 1) ) … ⊕ (cid_len + 1) ) ∧ (2^63 − 1)         mix = the finalizer of splitmix64
```

which depends on the field, the length and the compressed ids and on nothing else. `G = Σ_φ q_φ` grams per sample, computed once on the CPU.

### 6.2 The codes of the content of a token

`z_x ∈ R^{N×128}` is the latent of the source (never noisy: nothing here depends on `σ` or on the noisy tokens). A projection with mean `μ` and an orthonormal basis `V ∈ R^{B×128}`
(`B = fine_bits`), the principal components of `z_x` in decreasing variance, is fitted **once** at the start of training from the tokens of the first `train.vbank_fit` samples and kept in
the checkpoint as buffers (eigenvectors of the covariance of the centred tokens):

```
p_i = V (z_i − μ)                           bit_{ij} = [ p_{ij} > 0 ]            the signs of the components: the first carry the general (brightness, colour), the last the detail
c_i = bit_{i,1..coarse_bits}                  coarse code, 2^coarse_bits values
f_i = bit_{i,1..fine_bits}                    fine code
c→, c↓, c←, c↑                                coarse codes of the right, lower, left and upper neighbour on the grid (beyond the edge: 2^coarse_bits)
g   = signs of the first frame_bits components of  p̄ = mean_i p_i                   the code of the frame: general brightness and colour of the picture
```

### 6.3 The keys

Four kinds of key (`vbank.keys` picks the ones a config uses), each an integer built from the codes:

```
fine   : f                         the content of the token precisely: recurs rarely
ahead  : (c, c→, c↓)               the token and its right and lower neighbours, coarse: an edge or a border seen from one side
behind : (c, c←, c↑)               the same from the other side (one side alone cannot tell an edge from a gradient)
frame  : (c, g)                    the token in the picture: one phrase acts differently on a dark frame and on a light one
```

There is deliberately no key of the coarse code alone: it takes only `2^coarse_bits` values and recurs in all samples (100% on the toy data), so it would be the same as a text slot
without the content. *Measured on the toy set*: the coarse code repeats 100%, the code with the frame 70%, the fine code 24%, the neighbours 16%; the benefit of the bank on real photos is
not measured.

### 6.4 The slots

For a gram `γ`, a key kind `t` with the value `κ_t(i)`, and a head `h` (there are `H` heads per kind, each with its own table):

```
slot(i; γ, t, h) = off_{t,h} + ( mix( γ ⊕ mix( κ_t(i) + salt_{t,h} ) ) ∧ (2^63 − 1) ) mod p_{t,h}
```

`p_{t,h}` are distinct primes (the next prime after the previous one, starting after `table − 1`, over the pairs in the order key-major), `off` their running sum, `salt_{t,h}` drawn from the
seed and the **name** of the key (so adding or removing another key does not change the salts of the rest). All integer arithmetic runs on the device on `z_x` and `γ`. A token has

```
K = G · |keys| · H          candidate slots, in the order [gram][key][head];  an empty gram gives −1
```

(128 in the 2K config: 16 grams × 4 keys × 2 heads), and the table has `Σ p ≈ |keys| · H · table` rows of width `d_h`. Two different (gram, content) pairs may meet in a slot (a hash
collision); the heads are independent hashes so that a pair lost in one is usually alone in another.

### 6.5 The read

In a block with `vmemory`, at every iteration `r` (the same table rows for all blocks and iterations; the query changes with `u` and the time):

```
q_i       = W_q RMSNorm(u_i) + W_tq · temb_{ro,r}                         d → d_h   (the time enters the query at the width of a row)
k_s       = m_s / rms(m_s)                                                no parameters; ρ_s = 1/rms(m_s)
a_{i,s}   = ⟨q_i, k_{σ(i,s)}⟩ / √d_h
α_{i,s}   = sigmoid( sign(a) · √max(|a|, 10⁻⁶) )
R_i       = top-k_v over the valid candidates of  α_{i,s} + b_{σ(i,s)}
r_i^vis   = W_v ( Σ_{s∈R_i} α_{i,s} m_{σ(i,s)} / Σ_{R_i} α )              d_h → d_v
```

`σ(i,s)` is the slot of candidate `s` of token `i` (`−1`: none, never chosen). The rows start as `N(0, 0.02²)` and `W_v` as weak noise: a slot that was never trained (most of them on a small
set: 83% in an early experiment) reads as nearly zero into the experts and not as a random vector. Balancing as in §5, on the slots that were candidates in the batch.

**Cost and cache.** The slots do not depend on `σ` or on the noisy tokens, so they are made once per sample (at inference once per edit, over all steps of the sampler). A matrix of the
rows of all candidates would be `N K d_h` numbers (`9216 · 128 · 64 · 4 B = 302 MB` for a 2K picture); the kernels of inference keep the slots (`N K` integers, 4.7 MB), the table
(`R d_h`, shared) and `ρ` over the table (`R`), and read `m_{σ(i,s)}` where it is needed: the scores kernel for every candidate, the weighted sum for the chosen ones. The result is the same
as with the matrix; the PyTorch path (training, and the blocks that cannot run on the kernels) makes the matrix once and keeps it.

## 7. Residual connections: four families, one per block

The state is `y ∈ R^{N×d}` (plain, gate) or `[N, S, d]` with `S` streams (mhc, static). A block's residual type is chosen among those with the same state layout (`mhc`↔`static`, `plain`↔`gate`),
so a trunk can use the cheap one almost everywhere and the dynamic one in a few blocks. Writing `b = gate ⊙ branch`:

```
plain :  y ← y + b
gate  :  y ← y + sigmoid(W y + β) ⊙ b            W ∈ R^{d×d} weak noise, β = −2: the connection starts nearly closed
mhc   :  input u_in = Σ_s pre_s x_s ;   x'_o = Σ_i H_{io} x_i + post_o · b      the maps are made from the state before the sublayer (below)
static:  the same with pre, post, H learned constants of the sublayer, independent of the state
```

**mhc** (DeepSeek, arXiv 2512.24880, eqs. 3, 7, 8). With the streams concatenated `x ∈ R^{S d}`:

```
x̃ = x · inv,    inv = ( ‖x‖² / (S d) + ε )^{−1/2}
dyn  = W_h x̃ ∈ R^{S(S+2)},          W_h ∈ R^{S(S+2) × S d}                       one row group for pre, one for post, S² for the mixing matrix
pre  = sigmoid( α_0 dyn_pre + b_pre ),   post = 2 sigmoid( α_1 dyn_post + b_post ),   H̃ = α_2 dyn_res + b_res  (S × S),   H = Sinkhorn(H̃)
Sinkhorn:  P = softmax_rows(H̃) + ε;  P ← P / (colsum P + ε);  repeat n − 1 times:  P ← P / (rowsum P + ε), P ← P / (colsum P + ε)
```

`H` is close to doubly stochastic: the streams are mixed without the total of the state growing or shrinking. The start is `b_pre = 3` (`pre ≈ 0.95`), `b_post = 0` (`post = 1`), `b_res = 3 I`,
`α = 0.01`, every stream starts as `y_0`; before the head and the norm of the text layers the streams are read by a sigmoid mix
`Σ_s sigmoid(α w_s · x̃ + b_s) x_s` (the same projection idea with `S` outputs). **static** is the same formulas with the dynamic part absent, so a sublayer costs no projection of the flattened
streams. That projection is `S(S+2)·S d` multiply-adds per token for every sublayer (`196,608` for `S = 4, d = 2048`), against `3 K h d` (`3.1 M`) for the experts of one iteration; it is paid at each of
the (`R_in` + 3) sublayers of a block, which is why most blocks of the large configs are static and only a few are dynamic.

The normalisation is a factor of the row, `W_h(x · inv) = inv · (W_h x)`, so implementations project the raw streams and scale the result, which avoids a normalised copy of the streams.

## 8. Per-layer embeddings for the blocks

A vector per layer (Gemma 3n), here for the blocks of the trunk and for the text layers of the prompt. After a block: `y ← y + RMSNorm( W_out( gelu(W_gate y) ⊙ p_l ) )`, applied to every stream.
The text layers take `p_l` from a table by token id and a projection of the embedding; a token of the picture has no id, so `p_l` of a block is a normalised projection of the initial state `y_0`
(`TrunkPLE`, no table), made once per pass. The output norm starts as weak noise. It is a different mechanism from the memories: those give "different for different prompts", this gives
"a different bias for each layer".

## 9. The objective

```
L_fm   = Σ_ro w_ro · mean( (v̂_ro − v*)² ),   w_ro = ro / Σ ro                  deep supervision: every outer iteration has a head, the later ones count more
L_col  = ω(σ) [ 0.5 ‖Lab(Dec ẑ) − Lab(y)‖₁ + 0.5 ΔE76(Dec ẑ, y) + 0.25 ‖S(Dec ẑ) − S(y)‖₁ ]        only the last iteration; ω(σ) = clamp(1 − σ/0.5, 0, 1)
L_stat = 0.1 ‖ Ŝ(x, q) − S(y) ‖₁                                              an auxiliary head on the statistics tokens
L_align= 0.1 ( 1 − cos( MLP_a(g), stopgrad(mean_pool(T[valid])) ) )           g: the mean routing probability of every (block, iteration), concatenated
L = L_fm + L_col + L_stat + L_align
```

`Lab` is sRGB → linear → XYZ → Lab, differentiable, divided by 100 so that the three channels have one scale; `ΔE76` the mean over pixels divided by 100; `S(·) ∈ R^82` the soft statistics of a
picture in the scales of the tokens of the prompt (28 percentiles of L, R, G, B, means and spreads of Lab, 3 × 16 soft histogram bins). The colour terms are computed on one random window of at
most 16 × 16 tokens: the decoded one-step estimate against the same window of the target (statistics of the window included), and `ω(σ)` per sample, so the colour is only learned at small noise.
Only the samples with `ω > 0` are decoded (the term is the sum over them divided by the whole batch, which is the mean with zeros for the others: the value and the gradients are the same), and
the decoder runs backward block by block (each up block of the VAE keeps its input and is run again alone), so a window costs the activations of one block. *Measured* (batch 2, a 256 × 256 px
window, GTX 1080): the memory above what the step holds fell from 3.2 GiB to 1.9 GiB when both samples count, and to that of the trunk alone (1.2 GiB) when one does; `crop_tokens` of 8 is 1.2 GiB.
`L_stat` compares `Ŝ` with `S(y)` of the whole target picture (cached once). `L_align` pulls the routing signature toward the pooled embedding of the command (stop-gradient on the embedding; `T` over the
text positions from `<|vg_scene|>` to `<|im_end|>`, which do not depend on the picture). The statistics of the **source** go into the prompt, never those of the target.

## 10. Sizes of the ladder

The ladder names a model `total-Aactive`. *Active* is what a token meets in one iteration of the inner loop: the blocks without experts, `K` of the `E` experts, the router of one iteration,
the layers that read and write the token; the tables of the banks, the embeddings and the prompt layers are not counted, nor is the reuse of the weights by the loops.

---

# Part II. Numerics of the implementation

## 11. NVFP4 weights

### 11.1 The format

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

**Bytes.** `1/2 + 1/16` per weight plus 4 per row: `≈ 0.5625`, against 4 for float32. The experts of the 2.5B ladder model take 1.2 GiB on the card this way (*measured*, the masked copies of
SwiMGLU included); the whole model is about 10 GB dense.

### 11.2 The masks of SwiMGLU stay on the grid

`(M ⊙ W)_{rk} = M_{rk} · Ŵ_{rk}` is again a value of the same format with the same scales and global, because zero is the code `0`: clearing the nibble where `M_{rk} = 0` gives the masked weight
exactly, with no new rounding. The four masked copies are four arrays of codes over one array of scales; the masks themselves are stored as one bit per weight (bit `k mod 8` of byte `⌊k/8⌋`) and expanded
on the device only while the stack is built. A SwiMGLU expert is `5 · 0.5 = 2.5` bytes per weight of `W` for the five code arrays (and `5/16` for their scales) against 20 for a dense stack, and no
`4 h d` float32 logits exist at inference.

### 11.3 Two ways to take the activations

The GEMMs are those of NVFP4EffMA; both decode the weights inside the product, so no dense copy exists.

**W4A16 (`exact`).** `acc ← fma(e2m1_{rk} · s_{r,blk}, x_{jk}, acc)` (the product `e2m1 · s` is exact in FP32), one FP32 fused multiply-add per product with the activation in its own type, and the
global factor once in the epilogue, `y = g_r · acc`. So it is the product with the decoded dense matrix `Ŵ` up to the order of the sums, and it is what the QAT of training computes (`act = exact`).
*Checked:* the whole model against the model with the decoded dense weights, max difference `2·10⁻⁴` of the largest velocity; one block with the choice of experts fixed, `10⁻⁴`.

**W4A8 (`int8`).** The activations are quantized per block of 16 values of a row:

```
sb = max_{i∈block}|x_i| / 127          q_i = RNE(x_i / sb) ∈ [−127, 127]
y = Σ_blocks  g_r · ( Σ_i (2 e2m1_i) q_i ) · s_{r,blk} · sb_blk · ½              the inner sum is an exact integer: 2·e2m1 ∈ {0, 1, 2, 3, 4, 6, 8, 12}
```

an integer dot product of 16 terms on DP4A (sm_61 and up). *Measured:* about 2 times faster than cuBLAS on the experts of `v0id-img-ref`, 1.4 times faster than W4A16 over a whole pass.

*The noise.* The rounding error of an activation is uniform in `±sb/2`, variance `sb²/12`. For a block of 16 values of rms `σ_x` the maximum is about `2σ_x`, so `sb ≈ σ_x/64` and the relative
error of one activation is `1/(64√12) ≈ 0.45%` of its rms; a dot product adds independent errors weighted by the weights, so an output has an error of the same order: *measured* `4.7–4.9·10⁻³` against the
exact GEMM on the same codes. It perturbs every activation, and two things follow: (1) the router takes a top-`K` of scores, so a token whose scores are close may choose another expert, and its result
differs by far more than the noise (which is why the end-to-end difference is bounded by its mean and the accuracy of the GEMM is checked at a fixed choice of experts); (2) the model was trained with
`exact`, so W4A8 is an approximation whose effect on the quality of a trained model has not been measured, and it is a switch, not a default.

## 12. The memory enters the experts as a separate product

A dense stack would carry the memory in the same matrix, with the input row `[x | r]` of width `d + d_r` and zero padding where a weight does not read a part:

```
SwiGLU : rows [G 0; U M]          multiply-adds per pair 2h(d + d_r),    zeros multiplied  h d_r
SwiMGLU: rows [W 0; M_m⊙W 0 (×4); 0 M]     6h(d + d_r),                  zeros multiplied  5 h d_r + h d
```

The NVFP4 path uses the identity `[x | r][A | B]ᵀ = x Aᵀ + r Bᵀ`: one product with `k = d` over the `2h` (gate, up) or `5h` (`W` and its four masked copies) rows, and one with `k = d_r` that is
accumulated into the up half (SwiGLU) or written into the `E` columns (SwiMGLU): `2hd + h d_r` and `5hd + h d_r` multiply-adds, no zero multiplied. `z` has `2h` columns (SwiGLU) or `5h`/`6h`
(SwiMGLU without/with memory), and the activation kernels read `F | G_1..G_4 | E` as the formulas of §3; the four SiLU products are never stored.

## 13. The grouped GEMM

After the sort by expert the rows of expert `e` are `[o_e, o_{e+1})` (the prefix sums of the counts `n_e`, `Σ n_e = n`) and the product is `C_e = X_e W_eᵀ` for every `e`, `E` products of
heights that depend on the data. The host does not know the heights, so the work is cut into tiles of `BR` rows of one expert by 64 columns, and the schedule is made on the device:

```
t_e = ⌈n_e / BR⌉ row tiles,   T_e = Σ_{j<e} t_j  (written by the same pass that makes the offsets)
grid = ( ⌈n / BR⌉ + E ) · ⌈M / 64⌉ blocks  ≥  Σ_e t_e · ⌈M/64⌉              (a partial tile per expert is the most the split can make)
block β: column tile β mod ⌈M/64⌉, row tile ρ = ⌊β / ⌈M/64⌉⌋; ρ ≥ T_E → return;  e = the largest e with T_e ≤ ρ (binary search; experts without tiles repeat a start);
         first row o_e + (ρ − T_e) BR,  height min(BR, o_{e+1} − first)
```

Two tiles by the mean rows per expert: `128 × 64` and, under 64 rows per expert, `32 × 64`. The padding is `BR⌈n_e/BR⌉ − n_e < BR` rows per expert, about `BR/2` on average, so the wasted fraction is of
the order `BR / (2 n/E)`: large for a tall tile when experts get few rows. Every output is one thread's sum over `k` in a fixed order, so a run gives the same numbers every time. *Measured*
(`v0id-img-ref`, a whole pass, cuBLAS per expert → grouped): 576 tokens 120 → 95 ms, 1152 tokens 173 → 164 ms, equal from about 500 rows per expert; float32 before Volta only.

## 14. Pieces of the tokens, and the memory of a large picture

**Tokens are independent.** For a token the result of the experts depends on its `u_i`, `r_i`, the chosen set and weights and on the weights of the experts, and on nothing of another token;
the sort only reorders the rows and the combine puts them back. So the experts of `N` tokens equal the experts of any split into pieces. The router, the state of §4 and the memory reads are per
token too, except the normalisation of the read of the state (§4), which takes one number per item, computed before the experts of the iteration run; the depthwise convolution and the attention are not
per token and are not cut. A piece is `max(1, ⌊ chunk_mb · 2^20 / (K (2d + d_r) b) ⌋)` tokens (`(2d + d_r) b` bytes per pair: the input row and the
output row; the other buffers are smaller multiples), whole items when the batch has several (the modulation is per item).

*Estimate* for the 2.5B model at 2K (`d = 2048`, `d_r = 128`, `K = 4`, float32): 16.9 KB per pair, `192 MB` is 11.9 k pairs, 2,979 tokens, so 4 pieces of the 9216 tokens and the buffers of the experts
are a third of the size.

The buffers that grow with `N` at 2K, float32 (*estimates*): the state `[N, S, d]` 300 MB; `u`, the mixed input, the branch `[N, d]` 3 × 75 MB; the experts without pieces `x`, `out`, `z`, `h` about
800 MB; the rows of the visual candidates 300 MB (not made any more, §6.5); the scores of the text bank `[N, C]` up to 90 MB; in PyTorch the read of the per-layer embedding and the mixing of the streams make
temporaries of the size of the state, which is why those read the tokens in pieces (2048) and add in place. *Measured* on the 2.5B ladder model at 9216 tokens: 1.83 GiB of dense weights and 1.2 GiB of
NVFP4 weights on the card, PyTorch peak 4.02 GiB, a pass 18.1 s (W4A16) and 15.3 s (W4A8); the GEMMs of the experts are a much smaller part of the time than at 576 tokens, and the rest has not been profiled.

## 15. The stream of training samples

The data of a run is a list of records `R = (r_1 … r_n)` of the training photos (a record is a photo, a program of the teacher and its phrasings; the combinations held out for the composition
test are not in it) and a seed `σ`. Nothing else is stored, and every quantity below is a function of `(R, σ)`.

**Order.** The sources (distinct photos) are ordered by their hash. In epoch `e` they are permuted by `rng(σ, 1, e)`, and the records of each source follow it in the order of the manifest, which
gives the sequence `π_e` of the `n` records. The infinite order puts epoch after epoch: the record at position `p` is `π_{⌊p/n⌋}[p mod n]`.

**Window.** With a pool of `K` records and a rotation `ρ`, batch `s` (0-based) sees the positions `W_s = [ρ s, ρ s + K)`: `ρ` records are replaced per batch. A batch of `B` samples takes
`B` distinct positions of `W_s` drawn by `rng(σ, 2, s)`, and for each a seed from the same generator, which decides the phrasing of the command (one of the 2 to 5 the record has) and whether the
caption is dropped (with probability `empty_rate.scene`). A record stays in the window `K/ρ` batches, so it is drawn `B/ρ` times on average (2 for `B = 2, ρ = 1`), and `ρ/B` records are made per
sample drawn; `ρ > B` makes records that are never drawn. A run from batch `s_0` needs only the entries of `W_{s_0}`: the batches before it are not made.

**The crop.** The photo of size `(W, H)` is scaled by `max(w/W, h/H)` to `(W', H')` to cover the crop `(w, h)`, and the crop sits at `(⌊u (W' − w)⌋, ⌊v (H' − h)⌋)` with `(u, v) = rng(σ, 3, p)`
for the record at position `p` of the infinite order (`(½, ½)`, the centre, for the validation records and with `random_crop` off): a record that comes again in the next epoch has a
new `p`, so it shows another part. A photo with `W' = w` and `H' = h` (16:9 for 512 × 288) has nothing to choose. *Measured* on the 319 training photos of the refs folder: 279 have more than 8 px
to choose from, the median overflow is 96 px and the largest 1224 px. The encodings of the source (the VAE and C-RADIO) are shared by the records that have the same corner, so the cost is
that of one pass per distinct crop: 40 records took 16 s with the centre (9 C-RADIO passes) and 42 s with a random crop (34 passes) on a Tesla P4. *Estimate*, not measured on the card of the
run: at `ρ = 1` the build is a few per cent of a step with the centre and about a seventh with a random crop, taken from the card in a thread beside the step.

**The tone of the source and the way a command is typed.** With probability `p_j` (`source_jitter`), decided by `rng(σ, 4, p)`, the cut source `x` is replaced by `x' = Q(T_j(x))`, where `T_j` is a program of the
teacher with one to three distinct operations out of exposure `ev ∈ [−1, 1]`, contrast `∈ [−0.4, 0.4]`, saturation `∈ [−0.5, 0.5]`, warmth `∈ [−0.5, 0.5]` and tint `∈ [−0.4, 0.4]`, each value
uniform to two decimals, and `Q` the return to the 8-bit grid. Everything after is made from `x'`: the latents and the features, the statistics that enter the prompt, and the target `T_r(x')` of
the program `r` of the record, so the label is as exact as before. With probability `p_t` (`prompt_noise`) the `edit` field is typed otherwise: a case (as written, lower, first letter up), a filler
opening with probability 0.4 (six per language), a closing full stop or exclamation mark (half of the draws none). *Measured* on 80 training photos of the refs folder with the ranges above: the
median of the mean change of `L*` of a photo is 2.4 of 100 (the 90th percentile 10.0), of the chroma 4.3 (8.0), and the share of clipped pixels goes from 15.0% to 16.0%; the spread of the mean
`L*` between photos (27) does not change, because that folder is not tonally narrow to begin with (screenshots, cut-outs on white), so *how much this helps training has not been measured*. Building a
record takes 1.20 s with it against 1.03 s without (the random crop on in both), on a Tesla P4.

**What a record costs.** The entry holds the latents of the source and of the target (`2 · 576 · 128` half numbers: 0.28 MiB at 512 × 288), the target picture (`288 · 512 · 3` bytes, 0.42 MiB, the
colour loss compares against it), and the statistics, and shares the C-RADIO features of its source (`576 · 1152` half numbers, 1.27 MiB), which the records of one source (together in the
order) reuse. *Estimate*, `K = 100` over about 22 sources: 100 MiB. *Measured*: a pool of 100 fills in about a minute on a GTX 1080 (C-RADIO and one VAE pass per source, the teacher and one VAE
pass per record), and with `ρ = 4, B = 2` the steps ran at 0.34 to 0.48 images a second against about 0.6 with a cache, the build taking its share of the card. *Estimate* (arithmetic, not measured):
`ρ = 1` makes four times fewer records per sample drawn than `ρ = 4`, and the slowdown should shrink with them.

**Determinism.** The order, `W_s`, the draw and the phrasing are the arithmetic above; the picture of a record is the exact teacher on the 8-bit crop of the photo (numpy, no random state but the
seed of the grain that the program carries), encoded by the frozen VAE and C-RADIO. The batches are therefore the same at every run on the same photos up to the nondeterminism of the card's
convolutions (the latents differ in the last bits); the hash of a photo is checked when it is read, so a changed file stops the run instead of changing the data.

## 16. ToPE: the time as a rotation

**ToPE** (temporal positional encoding) is to the time of a pass what RoPE is to the position of a token: the time is not added to a vector, it turns it. A pass has three coordinates of time, the noise
level `σ ∈ (0, 1)`, the round of the outer loop `ro` and the iteration of the inner loop `r`; they enter the router (§3) as one rotation of the channels in pairs.

**The group.** The `d` channels of a vector `x` are read as `P = d/2` complex numbers, `z_i = x_{2i} + i x_{2i+1}` (the pair `(2i, 2i+1)` is a point of the plane `R² ≅ C`). A rotation of the plane by `θ` is the element
`e^{iθ}` of `SO(2)`, the matrix `[[cos θ, −sin θ], [sin θ, cos θ]]`; the time is an element of the product of `P` such groups, a torus, written as a block-diagonal matrix of `P` rotations:

```
R(θ) = diag( rot(θ_1), …, rot(θ_P) ),   (R(θ) x)_{2i, 2i+1} = rot(θ_i) (x_{2i}, x_{2i+1})
θ_i(σ, ro, r) = ω_i σ + φ^out_{ro,i} + φ^in_{r,i}                                       ω_i = π · 64^{ i / (P−1) } rad per unit of σ
```

`ω` is fixed and geometric, from half a turn over the whole range of `σ` (the slowest pair) to 32 turns (the fastest): the slow pairs tell the coarse noise level, the fast ones tell a small difference of it, as the
frequencies of RoPE do for positions. `φ^out` (a row per round) and `φ^in` (a row per iteration) are learned phases of `P` angles each, started uniformly on `[0, 2π)`, so that the rounds and the iterations are turned
apart from the first step; beyond the trained numbers the last row is used. The group is abelian: `R(θ) R(θ') = R(θ + θ')`, so the three coordinates of the time compose by adding their angles, in any
order, and `R(σ, ro, r) = R(σ) R(ro) R(r)`: the time of a pass is a product of three rotations, and a step in time is a rotation by a fixed angle, whatever the time it is made at.

**In the router.** With `z_i` the pair of the token, `w_{e,i}` the pair of the column of the expert `e` in `W_u` (the read of the state has its own columns and is turned by the same `R`):

```
l_e = Σ_i Re( conj(w_{e,i}) e^{iθ_i} z_i ) + (the same for read)  =  Σ_i |w_{e,i}| |z_i| cos( θ_i + arg z_i − arg w_{e,i} )
```

or, as RoPE writes a score, `⟨R(θ) u, w_e⟩ = ⟨u, R(−θ) w_e⟩`: the expert keeps its phases `arg w_{e,i}` and the time turns the token against them. A pair fires an expert when the phase of the token, shifted by
the time, meets the phase of the expert, so the experts take places on the circle and the time moves the token along it; which experts a token meets at a noise level is where its phases fall, and a difference `Δσ` moves
the pair `i` by `ω_i Δσ`. Nothing in `R` depends on the token, and nothing in the token on the time.

**What it does that an added term does not.** (1) `|R x| = |x|`: the time changes the direction in which the token is read and not how large it is. (2) `l` stays linear in `u`: for `u = 0` the logits are zero at every
time, so the time can not make the choice independent of the token, and the part of a logit that the time can change is at most `|w_e||u|`, the size of the token's own part. An added term `temb · W_t` is the same for all the
tokens of a picture, its gradient is the sum over them with one sign, and an optimizer that moves every weight by about the same step raises it far faster than the token's part (Adam), until it alone decides the
choice. (3) The gradient is that of an isometry: through `R` it keeps its norm, to the weights `W` and to the phases `φ` alike (`∂l_e/∂φ_i = ⟨J R u, w_e⟩`, `J` the quarter turn of the pair).

**Where it is not used.** The time embedding `temb` (`MLP(σ)` plus `e_out`, `e_in`) still conditions the modulation of every sublayer, the step `Δ` of the SSM and the queries of the memory reads: those scale and shift
features. ToPE is where a choice is made. The experts themselves are not turned: the same expert on the same input gives the same output at every time, and what changes is which experts the token meets.

**Cost.** `R u` is `3d` multiplications and additions a token and an iteration (the pairs are independent), `P (ro_max + r_max)` learned angles in the model and no other parameter: the router is `2d × E` weights per iteration, none of them reads `temb`. The cosines and sines of a pass are made once, `[B, P, 2]` per iteration, and the inference kernel turns `u` and the read to float with one elementwise launch before the GEMM of the router.
