# The mathematics of v0id-img

The model from end to end, with its formulas: the inputs and their encoders, the prefix, one evaluation of the trunk, the heads and the sampler that ends in the finished picture (§1). Then the parts that are particular to it:
the looped trunk (§2), the time-conditioned experts (§3), the state that runs through the iterations (§4), the two n-gram memories, the text bank (§5) and **VGRAM**, the visual one (§6), the families of residual connections (§7),
the per-layer embeddings (§8), the objective (§9), ToPE, the time that turns the input of the router (§10), the spectrum of the start noise (§11), the anchors of the target (§12) and the initialisation (§13).

Only the mathematics is here. How the weights are stored (NVFP4), how the experts are computed, how the memory of a large picture is kept and how the training samples are drawn: [notes.md](notes.md). The config keys are in
[config.md](config.md), the usage in [guide.md](guide.md).

Notation. `y ∈ R^{N×d}` the state of the `N` tokens of the picture (`N = h·w` positions of the VAE grid), `d` the width of the trunk, `P` the prefix of the prompt, `σ` the
noise level, `temb` the embedding of `σ`. `RMSNorm(x) = x / √(mean(x²) + ε)` without a weight. `SiLU(x) = x·sigmoid(x)`.

---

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
c = RMSNorm( mean of T over the text from the first field marker to <|im_end|> )     ∈ R^d        the command as one vector (the same for every step of the sampler)
```

**The text part is a small transformer and starts as one, on one scale.** A word is a unit-rms vector (`Emb ~ N(0, 1)`; the rows of the bins of the statistics are at 0.7), `W_up ~ N(0, 1/128)` keeps it at unit
rms, the weights of a layer are `N(0, 0.02²)` and those that write into the stream (the output of the attention and of the mlp) are `N(0, (0.02 / √(2 L_text))²)`, as in GPT and LLaMA, so that a layer adds a few per cent of the
stream and the identity of a token is not drowned by the first layer. `W_S` is `N(0, 1/‖s‖²)` with ‖s‖ = 13.2 the norm of the vector of the statistics of a photograph, so that `S` is at unit rms like `T`. The mlp of a layer is
about `8/3 d` wide and the ladder has 4 to 6 layers: the vocabulary is the part of the model with the most distinct inputs, and the commands come in several languages.

The attention of a text layer is causal grouped-query attention with a 1-D RoPE, so the command tokens read earlier fields (`q` reads `p`, `m` reads `p` and `q`, ...), the block of statistics
reads the whole command (it mixes "what is there" with "what is asked"), and the text part does not depend on the picture at all. `S` is projected directly and has no attention among `P`.
A PAD position is masked out of the attention to the prefix (its score is −∞), so the command is attended over its words and not over the padding. The keys and values of `P` for each attention block are made once and kept for
all steps of the sampler.

### 1.3 One evaluation of the trunk (once per step of the sampler)

Given the noisy tokens `X_σ` (the sampler's current state), the clean source `z_x`, the features `f_x` and the prefix:

```
y_0 = E_n(X_σ) + E_s(z_x) + W_r f_x + W_t c                E_n, E_s: 128 → d;  W_r: D_f → d;  W_t: d → d, N(0, 0.02²).  The source enters by position, not as extra tokens; the command c (§1.2) is added to every token
p_l = per-layer vectors of the blocks, a normalised projection of y_0 (§8)
y   = y_0 expanded to S identical streams (when the residual has streams, §7)
for ro = 1 … R_out:                                          outer iterations, the weights shared, the state y carried on
    temb_ro = temb(σ) + e_out[ro]
    for each block: the five steps of §2 (attention reading P, depthwise conv, shared expert, R_in iterations of the time-conditioned experts with their memories and state, depthwise conv)
    v̂_ro = head(y, temb_ro)                                  §1.4;  a head after every outer iteration in training, only after the last at inference
```

The source and the command are only ever added to `y_0` and then live in the residual (every stream of it); the prefix is read by the attention blocks and, through the memories, by the experts, and the command also
modulates every sublayer (§2) and shifts the input of the shared experts. The sequence the trunk processes is just the `N` tokens of the picture.

### 1.4 The heads

There are three kinds of head, one for the sampler and two that exist only to shape the training.

**The velocity head** (what the sampler uses). After an outer iteration the streams are read out into one (a sigmoid mix for mhc/static, the identity otherwise), normalised with a modulation that
depends on the time, and projected to the 128 channels of a token:

```
(shift, scale) = Linear( SiLU(temb_ro) )                      d → 2d
v̂_ro = proj_out( RMSNorm(Readout(y)) ⊙ (1 + scale) + shift )  d → 128;  proj_out is weak noise at the start (§13)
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
X = ε  ∈ R^{N×128}      white, N(0, I), or coloured by `flow.noise.beta` (§11)
for i = 0 … steps − 1:   X ← X + (σ_{i+1} − σ_i) · v̂(X, σ_i)                          Euler; v̂ = the velocity head of the last outer iteration
picture = clamp( ( VAE_dec( unpatchify( X · √(σ²_bn + ε) + μ_bn ) ) + 1 ) / 2, 0, 1 )
```

The one-step estimate of the target at any moment is `ẑ = X_σ − σ v̂` (it is what the losses and the previews of the server decode). The *effort* of an edit is the number of cycles per
step: `low` is one outer iteration, `medium` the trained numbers, `high` and `xhigh` one and two more iterations of both loops (iterations beyond the trained ones reuse the last trained
embedding, router and bias).

**In training** the same trunk is trained on triples `(x, command, y = F(x))` made by a teacher (operations in Lab, a grammar of programs, ImageMagick): `z_y` is the latent of the target,
`X_σ = (1 − σ) z_y + σ ε` with `ε` the start noise (`N(0, I)`, or the coloured one of §11) and `σ ~ logit-normal(0, 1)`, and the target velocity is `v* = ε − z_y`.

## 2. The looped trunk and the modulation

`R_out` outer iterations of `L` blocks with shared weights; every block has an inner loop of `R_in` iterations of its experts. The time enters as an embedding that grows by the
iteration indices:

```
temb       = MLP( sinusoid_256(1000 σ) ) + W_c c               c: the command as one vector (§1.2), W_c: d × d, N(0, 0.02²)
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

The gates of the sublayers start as noise `N(0, 0.1²)` (`init.gate_std`), and the weights that write out of a part are never zeros: at zero, the product of two zero factors (the gate and the output of the branch) has zero
gradient in both, so nothing would learn. The weights that carry the modulation and the command into the trunk (the modulator's `up`, `W_c`, `W_t`) are `N(0, 0.02²)` (`init.weak_std`, as in GPT), so that the sublayers hear them from the
first step. The exits of what should not change the stream at the start (the head `proj_out`, the SSM's `W_B, W_C, W_Δ`, the offsets of the experts, the output norm of the PLE read) are weak noise, `N(0, (0.02 / √fan_in)²)`. The gates are open
far enough for a block to write from the first step, so what a block chooses and what the time says reaches the loss early. What stays at zero are the balancing biases (counters, not weights), the shift and the scale of a block (`δ`) and the sink
key. §13 has all the scales.

**A block** on the outer iteration `ro`:

```
(1) if the block has attention:  y ← y + gate_att ⊙ Attn( mod_att(y), P )               GQA over the noisy tokens that reads the prefix; bidirectional, a sink key, PAD masked, a sigmoid gate on the output
(2)                              y ← y + gate_dw  ⊙ DW_in( mod_dw(y) )                  depthwise 3×3, dilation per block
(3)                              y ← y + gate_sh  ⊙ Shared( mod_sh(y) + W_s c )         the shared expert: the command shifts its input (W_s: d × d, at 0.1 rms at the start), before the router of the loop that follows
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

`R(t)` is the rotation of the time of the pass, `t = (σ, ro, r)`: the noise level, the round of the outer loop and the number of the iteration of the inner loop (§10, **ToPE**). The experts are
conditioned on the time through the router: which experts a token meets is a function of how noisy the picture is and of how far into the loops it is, so the computation differs at different times and the order of the
iterations is part of what is chosen. The time acts on how the token is read and not as a term of its own, so the choice is always a function of the token and the time together. The embedding
`temb_{ro,r} = temb(σ) + e_out[ro] + e_in[r]` conditions the rest of the block (the modulation, the SSM, the memory reads). The command reaches the router through the state: the shared expert that precedes the loop reads it
(§2, step 3), and so do the modulation, the attention to the prefix and the memories.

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

The balancing bias `b_s` moves like the one of the experts, on the slots that were candidates in the batch. The rows start as `N(0, 1)` and `W_k, W_v` as linear layers (§13). What the bank gives that attention does not:
an exact lookup of what a phrase means for processing (the row is what the loss made of "warm sunset"), not a computation.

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

There is deliberately no key of the coarse code alone: it takes only `2^coarse_bits` values and recurs in all samples, so it would be the same as a text slot without the content. The finer the key, the less often it
recurs: the code with the frame, the fine code and the codes with the neighbours are the ones that tell a place apart, and they need data to repeat.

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

`σ(i,s)` is the slot of candidate `s` of token `i` (`−1`: none, never chosen). The rows start as `N(0, 1)` and `W_v` at the scale of a linear layer, so that the read is at the scale the experts can use from the first step (§13).
Balancing as in §5, on the slots that were candidates in the batch.

The slots do not depend on `σ` or on the noisy tokens, so they are made once per sample. How they are kept for a large picture: [notes.md](notes.md) §4.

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
The term is the sum over the samples with `ω > 0` divided by the whole batch, which is the mean with zeros for the others. `L_stat` compares `Ŝ` with `S(y)` of the whole target picture (made once with the record). `L_align` pulls the routing signature toward the pooled embedding of the command (stop-gradient on the embedding; `T` over the
text positions from `<|vg_scene|>` to `<|im_end|>`, which do not depend on the picture). The statistics of the **source** go into the prompt, never those of the target.

## 10. ToPE: the time as a rotation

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

**Where it is not used.** The time embedding `temb` (`MLP(σ)`, the command, `e_out`, `e_in`) conditions the modulation of every sublayer, the step `Δ` of the SSM and the queries of the memory reads: those scale and shift
features. ToPE is where a choice is made. The experts themselves are not turned: the same expert on the same input gives the same output at every time, and what changes is which experts the token meets.

**Parameters.** `P (ro_max + r_max)` learned angles and no other: the router is `2d × E` weights per iteration, none of them reads `temb`. What `R u` costs: [notes.md](notes.md) §4.

## 11. The spectrum of the start noise

The flow carries a start noise `ε` to the latent `z_y`: `X_σ = (1 − σ) z_y + σ ε`, `v* = ε − z_y`. White noise has no spatial structure: a pixel of it says nothing about its neighbour, while a picture has most of its energy at the
low frequencies (the power spectrum of a photograph falls as `f^-2`). `flow.noise.beta` (1 by default; 0 is white) gives `ε` the amplitude spectrum `f^-β` over the grid of the latents of the VAE (the latent has `H' × W'` pixels, `H' = 2h`, `W' = 2w`
for a grid of `h × w` tokens):

```
ε_c = Re F⁻¹( A ⊙ F(w_c) ),   w_c ~ N(0, I) of size H' × W',   A(f) = f^-β / s,   f = |(f_y, f_x)| in cycles per latent pixel,   s² = mean over the grid of f^-2β
```

a field for every one of the 32 latent channels on its own (the channels are independent), then cut into tokens as the latents are (patchify, pack). `F` is the orthonormal transform, so `s` is exactly what makes the variance of `ε`
equal to that of the white noise it filters: unit. The zero frequency takes the amplitude of the lowest non-zero one, so a field keeps a mean of its own. `ε` stays Gaussian (a linear filter of a Gaussian), `β = 0` is `torch.randn`
itself, and the target `v* = ε − z_y` uses the same realisation of `ε` that `X_σ` was made of. The sampler starts from `ε` of the same law, drawn the same way; the law is a key of the model and is stored with it.

The correlation of a latent pixel with its neighbour grows with `β` (0 for white noise), and the log-log slope of the power spectrum is `−2β`.

## 12. Anchors: the loss holds the detail of the target

The flow loss is a mean over all tokens, so a token of sky counts as much as one with the letters of a sign. The **anchors** of the target picture are the points that hold its detail: the corners of letters, the eyes, the
turns of contours. `train.loss.anchor` makes the loss answer for them in three ways, each with a coefficient of its own (0 is off):

| term | key | acts on | what it asks |
|---|---|---|---|
| weight | `weight` (`λ_w`) | the flow loss of every token, at every noise level | a token that holds anchors counts more |
| colour | `color` (`λ_c`) | the decoded window of the colour loss, at small noise | the colour of the result at an anchor is the colour of the target there |
| position | `position` (`λ_p`) | the same window | the detail near an anchor is at the same place, and as strong, as in the target |

Only the anchors of the **target** are used (not of the source, not of the prediction), and they are made without gradient. Notation of this section: `I` is the
target picture (RGB in `[0, 1]`, a pixel is `(x, y)`), `P = 16` the pixels of a token, `κ = per_token` (6).

### 12.1 The anchors of a picture

`A(I) ∈ R^{K×6}`, a row `(x, y, R, G, B, α)` per anchor: its pixel, the colour of `I` there, `α = 1`; `K` is what the picture has. A point is an anchor where a window of the picture is unlike every shifted copy of itself
(the Moravec measure). At a scale `(r, s)` (the radius of the window and the step of the shifts, in pixels), with the eight shifts `δ ∈ s·{(0,1), (1,0), (1,1), (1,−1), (1,2), (2,1), (1,−2), (2,−1)}`:

```
m_{r,s}(p) = min_δ  box_r( ‖I(·) − I(· + δ)‖² )(p)                      the least change of the window round the pixel p under a shift
score(p)   = Σ_{(r,s) ∈ {(1,1), (3,2), (7,4)}}  clip( m_{r,s}(p) / max(q99(m_{r,s}), φ), 0, 4 )                 q99: the 99th percentile over the picture; φ = 3 (4/255)²
```

Along a plain edge one shift changes nothing, so an edge alone scores low, and its ends and turns score high. The division by `q99` makes the score a number of the same size in every picture; `φ`, the contrast of 4 levels of 8 bits,
keeps a flat picture with a little noise from being scaled up. The score is 0 in the margin of the picture that a shift reaches over.

**Choosing the anchors.** The score is cut into cells of 4 × 4 pixels. The pixel of the highest score of a cell is a candidate `c` with the weight `w_c = score(c)²`, if `score(c) > max(0.1 q99(score), 0.25)` (so a picture with no detail has
no candidates: the ripple of one level of 8 bits scores 0.15, the `q99` of a photograph is about 2.7). Anchors are chosen in rounds until the candidates within `R` pixels of an anchor (`R = radius`, 4) hold the share
`γ = coverage` (0.98) of `Σ w_c`. A round takes the uncovered candidates that are the heaviest in their 3 × 3 cells and over half of the heaviest one that is left, then marks the candidates within `R` of them as covered: the
heaviest first, a level at a time, so that the set does not overshoot `γ` by a whole round.

### 12.2 The weight on the tokens

An anchor at the pixel `(x, y)` gives its unit of mass to the four token centres nearest to it, bilinearly (the centre of token `j` is at `(j + ½)P`), so an anchor on the border of two tokens loads both. With `n_i` the mass that
token `i` got (the number of anchors in it):

```
W_i  = min( n_i / κ, 1 )                                                                   the density of the anchors on token i, at most 1: κ anchors a token is as much as it counts
L_fm = Σ_ro w_ro · mean_{b,i}( (1 + λ_w W_{b,i}) · e_{ro,b,i} ),      e_{ro,b,i} = mean over the channels of (v̂_{ro,b,i} − v*_{b,i})²
```

`W` has no gradient and is not divided by `K`: more detail in a picture puts more weight on it in all; `κ` and `λ_w` set how much. The gradient of the loss in a token is that of the plain one times `1 + λ_w W_i`. The plain mean (`λ_w = 0`) is what the log, the validation and the choice of
the best checkpoint follow, so a run with anchors and a run without are compared on one number.

### 12.3 Colour and position in the decoded window

The colour loss of §9 decodes a window `Ω` of at most 16 × 16 tokens from the one-step estimate `ẑ = X_σ − σ v̂`, for the samples whose noise is small (`ω(σ) > 0`), and the gradient goes back through the frozen decoder to the
latents, block by block. The two terms below use that same decoded window `Î` (so they add no pass of the decoder) and the target `I` cut to it. `S_Ω` is the set of anchors of `I` that lie in `Ω`; `Cap = (tokens of Ω) · κ` is the
capacity of the window; `ω` is the weight of the sample of §9. Nothing is divided by the number of anchors, only by `Cap`: a window with more detail weighs more, as the weight of §12.2 does.

**Colour.** The colour of the prediction at the pixel of an anchor is the colour of the target there; the mean over the 3 × 3 pixels round it keeps one pixel from deciding:

```
L_c = ω Σ_{a ∈ S_Ω}  mean_{3×3 pixels round a} | Lab(Î) − Lab(I) | / 100 / Cap
```

**Position.** Where is the detail near an anchor `a`? Read the score of §12.1 in a search window `N_a` of ±`2τ` pixels round `a` (`τ = tolerance`, 16: one token), in the target and in the prediction. The score of the prediction is
made with the divisors `q99` of the target (constants), so that the two are on one scale, and it is a differentiable function of the pixels of `Î`. A picture is learned through a **smooth score**, the same function for the target and
for the prediction: the least change over the eight shifts is a soft minimum (`−0.2 · log mean exp(−m_δ / 0.2)` in the units of the divisor, so that the gradient reaches all eight shifts and not the one that is the least), the clip at 4 is
`4 tanh(x / 4)` (it does not cut the gradient where the prediction has more detail than the target), and the window is continued by its border pixels before the shifts, so that the score is there up to the border. Turn the
score `s` of each picture into a soft argmax over `N_a`:

```
π(q) ∝ exp( s(q) / 0.5 ),   q ∈ N_a                      a distribution over the pixels of the window
m = Σ_q π(q) (q − a)         e = Σ_q π(q) s(q)             where the detail is (an offset from a), and how strong it is
```

With `(m_I, e_I)` taken from the score of the target and `(m_Î, e_Î)` from that of the prediction:

```
L_p = ω Σ_{a ∈ S_Ω}  huber( ‖m_Î − m_I‖ / τ ) / Cap              the detail is at the same place as in the target, to within a tolerance τ
L_e = ω Σ_{a ∈ S_Ω}  | e_Î − e_I | / (4 Cap)                      and as strong: a flat prediction has hardly a displacement to speak of, only a level
```

`huber(d) = d²/2` for `d < 1`, `d − ½` beyond: quadratic inside one tolerance, so the pull is gentle near the place and constant far from it. The total is `L = L_fm(weighted) + … + λ_c L_c + λ_p (L_p + L_e)`.

**Why the comparison is with the score of the target.** The anchors of the prediction would need an extractor, which is not differentiable, and a matching of two sets of points. Here the target says where the anchors are, and the same
differentiable score is read at the same places in both pictures, so for the target itself all three terms are 0, whatever else is near an anchor.

**Limits.** The search window must lie inside the decoded window: an anchor nearer than `2τ` pixels to the border of `Ω` has no position term (192 × 192 pixels of a 256 × 256 window remain at `τ = 16`; 64 × 64 of
a 128 × 128 one at `τ = 16` and 96 × 96 at `τ = 8`). The smooth score near the border sees the picture continued by its edge pixels, the same in the target and in the prediction, so it is a little lower there than with the
real context. The soft argmax reads the strongest detail of the window and does not place a detail to the pixel; a smaller `tolerance` tightens it. What the terms cost: [notes.md](notes.md) §7.

The measure takes a fine texture (sand, brush strokes, grain of a few levels) for detail, as it cannot tell it from one at a single scale; such a picture gets dense anchors all over and a weight that saturates.

## 13. Initialisation

Every weight starts from a zero-mean normal; the table gives the standard deviation. Three rules decide it. A weight that is read by a sum over many inputs is scaled so that its output keeps the size of its input (transformer-style).
A weight that leaves a block into the residual path starts small, so that a fresh model is close to the identity and the first steps change it gently. And nothing starts at exactly zero where a gradient has to reach it: a weak noise
stands in for the zero.

| Weights | Start | Why |
|---|---|---|
| word embedding of the text part | `N(0, 1)` (the bins of the statistics tokens `0.7`) | unit rms in, `RMSNorm` before every sublayer |
| `W_up` (embedding to `d`) | `N(0, 1/embedding_dim)` | keeps the rms of the embedding |
| weights of the text layers (attention, MLP) | `N(0, 0.02²)` | the transformer default |
| output projections of the text layers | `0.02 / √(2L)`, `L` the layers of the text part | a sum of `2L` residual branches keeps its size |
| `W_S` (the statistics of the prompt into `S`) | `1 / 13.2` | the statistics tokens have the scale of the words |
| gates of the sublayers (`init.gate_std`) | `N(0, 0.1²)` | the gates start open, so a block writes from the first step |
| weights of the residual families (`static`, `mhc`) | `N(0, 1/width)` (`1/(streams·d)` for the dynamic mixing) | the mixing keeps the size of the streams |
| `modulator.up`, `W_c` (command into `temb`), `W_t` (command into `y₀`) | `N(0, 0.02²)`, absolute | an exit of the modulation, small whatever its fan-in |
| `W_s` (command into the shift of the shared expert) | rms `0.1` of the shifted input | |
| `proj_out`, the `b`, `c`, `Δ` of the SSM, the offsets, the norm weights of PLE | `N(0, (0.02/√fan_in)²)` (*weak*) | a fresh model predicts a small velocity; a stronger head makes the first steps worse |
| rows of the text bank and of VGRAM | `N(0, 1)` | the read is a sum of `top_k` rows, so a row has the size of an activation |
| `W_k`, `W_v` of the readers, `mem_proj` | the default linear init, `U(±1/√fan_in)` | the read has a standard deviation near 0.3 at the start |
| shift and scale `δ` of the modulation | `0` | the block starts unmodulated |
| key of the sink of the attention | `N(0, 0.02²)` | |
| `e_in`, `e_out` | sinusoidal features of the iteration and of the round, at the scale of the time embedding | learned from there |
| phases of ToPE (`rot_in`, `rot_out`) | `U[0, 2π)` | the rotation of the router input starts spread over the circle |

The router weights and the rows of the banks, the offsets and `δ` are not decayed by the optimiser (the groups are in [config.md](config.md)), and the dense AdamW has `ε = 10⁻¹²`, so the families whose gradient is small
still move.
