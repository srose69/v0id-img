// out = y + gate * conv3x3(u) with the taps w[9, D] (the layout of dw_gate in img/dw.cuh), gate = m[b, 2] + delta[2]; y may be null: the branch alone (the
// residual connections that do not add to the state, gate and mHC, merge it themselves). The backward gives du, the gradient of the
// taps and of the gate; dy is dout. A thread owns four channels. The taps and the gate are summed over the pixels in two steps (partial [chunks, 10, D]: nine
// taps and the gate; a chunk is kChunk consecutive pixels of one item).
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Dc = 0, int Ic = 0>
__global__ void dw_fwd_k(const float* y, const float* u, const float* w, const float* m, const float* delta, float* out, int B, int H, int W, int D_, int dil_) {
  const int D = Dc ? Dc : D_, dil = Ic ? Ic : dil_;
  const int G = D / 4;
  const size_t total = size_t(B) * H * W * G;
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += size_t(gridDim.x) * blockDim.x) {
    const int g = int(idx % G);
    const size_t pix = idx / G;
    const int x = int(pix % W), h = int((pix / W) % H), b = int(pix / (size_t(W) * H));
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, wv[4], uv[4], gate[4], dg[4], yv[4];
    for (int ky = 0; ky < 3; ++ky) {
      const int yy = h + (ky - 1) * dil;
      if (yy < 0 || yy >= H) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int xx = x + (kx - 1) * dil;
        if (xx < 0 || xx >= W) continue;
        ldv<float>(w + size_t(ky * 3 + kx) * D + 4 * g, wv);
        ldv<float>(u + ((size_t(b) * H + yy) * W + xx) * D + 4 * g, uv);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += wv[i] * uv[i];
      }
    }
    ldv<float>(m + size_t(b) * 3 * D + 2 * D + 4 * g, gate);
    ldv_or_zero<float>(delta ? delta + 2 * D + 4 * g : nullptr, dg);
    ldv_or_zero<float>(y ? y + pix * D + 4 * g : nullptr, yv);
#pragma unroll
    for (int i = 0; i < 4; ++i) yv[i] += (gate[i] + dg[i]) * acc[i];
    stv<float>(out + pix * D + 4 * g, yv);
  }
}
// du[q] = gate sum_taps w[tap] dout[q - offset(tap)]
template <int Dc = 0, int Ic = 0>
__global__ void dw_du_k(const float* dout, const float* w, const float* m, const float* delta, float* du, int B, int H, int W, int D_, int dil_) {
  const int D = Dc ? Dc : D_, dil = Ic ? Ic : dil_;
  const int G = D / 4;
  const size_t total = size_t(B) * H * W * G;
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += size_t(gridDim.x) * blockDim.x) {
    const int g = int(idx % G);
    const size_t pix = idx / G;
    const int x = int(pix % W), h = int((pix / W) % H), b = int(pix / (size_t(W) * H));
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, wv[4], gv[4], gate[4], dg[4];
    for (int ky = 0; ky < 3; ++ky) {
      const int yy = h - (ky - 1) * dil;
      if (yy < 0 || yy >= H) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int xx = x - (kx - 1) * dil;
        if (xx < 0 || xx >= W) continue;
        ldv<float>(w + size_t(ky * 3 + kx) * D + 4 * g, wv);
        ldv<float>(dout + ((size_t(b) * H + yy) * W + xx) * D + 4 * g, gv);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += wv[i] * gv[i];
      }
    }
    ldv<float>(m + size_t(b) * 3 * D + 2 * D + 4 * g, gate);
    ldv_or_zero<float>(delta ? delta + 2 * D + 4 * g : nullptr, dg);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] *= gate[i] + dg[i];
    stv<float>(du + pix * D + 4 * g, acc);
  }
}
// partial[chunk, tap, :] = sum over the chunk of gate dout[p] u[p + offset(tap)] (tap 0..8), partial[chunk, 9, :] = sum of dout[p] conv(u)[p].
template <int Dc = 0, int Ic = 0>
__global__ void dw_cols_k(const float* dout, const float* u, const float* w, const float* m, const float* delta, float* partial, int H, int W, int D_, int dil_) {
  const int D = Dc ? Dc : D_, dil = Ic ? Ic : dil_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= D / 4) return;
  const int hw = H * W, cpi = (hw + kChunk - 1) / kChunk, b = blockIdx.y / cpi, c = blockIdx.y % cpi;
  const int p0 = c * kChunk, p1 = min(p0 + kChunk, hw);
  float acc[9][4], dgate[4] = {0.f, 0.f, 0.f, 0.f}, gate[4], dg[4], go[4], uv[4], wv[4];
  for (int t = 0; t < 9; ++t) for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
  ldv<float>(m + size_t(b) * 3 * D + 2 * D + 4 * g, gate);
  ldv_or_zero<float>(delta ? delta + 2 * D + 4 * g : nullptr, dg);
  for (int p = p0; p < p1; ++p) {
    const int x = p % W, h = p / W;
    ldv<float>(dout + (size_t(b) * hw + p) * D + 4 * g, go);
    float conv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ky = 0; ky < 3; ++ky) {
      const int yy = h + (ky - 1) * dil;
      if (yy < 0 || yy >= H) continue;
      for (int kx = 0; kx < 3; ++kx) {
        const int xx = x + (kx - 1) * dil;
        if (xx < 0 || xx >= W) continue;
        ldv<float>(u + (size_t(b) * hw + yy * W + xx) * D + 4 * g, uv);
        ldv<float>(w + size_t(ky * 3 + kx) * D + 4 * g, wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[ky * 3 + kx][i] += (gate[i] + dg[i]) * go[i] * uv[i]; conv[i] += wv[i] * uv[i]; }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dgate[i] += go[i] * conv[i];
  }
  float* out = partial + size_t(blockIdx.y) * 10 * D + 4 * g;
  for (int t = 0; t < 9; ++t) stv<float>(out + size_t(t) * D, acc[t]);
  stv<float>(out + size_t(9) * D, dgate);
}
template <int Dc = 0, int Ic = 0>
void dw_forward(cudaStream_t s, const float* y, const float* u, const float* w, const float* m, const float* delta, float* out, int B, int H, int W, int D, int dil) {
  dw_fwd_k<Dc, Ic><<<blocks_for(size_t(B) * H * W * ((Dc ? Dc : D) / 4)), kThreads, 0, s>>>(y, u, w, m, delta, out, B, H, W, D, dil);
}
// dwt [9, D] is written, dm [B, 3, D] receives the gradient of the gate (added); partial is scratch of B * ceil(H W / kChunk) * 10 * D floats.
template <int Dc = 0, int Ic = 0>
void dw_backward(cudaStream_t s, const float* dout, const float* u, const float* w, const float* m, const float* delta, float* du, float* dwt, float* dm, float* partial,
                 int B, int H, int W, int D_, int dil) {
  const int D = Dc ? Dc : D_;
  const int cpi = (H * W + kChunk - 1) / kChunk;
  dw_du_k<Dc, Ic><<<blocks_for(size_t(B) * H * W * (D / 4)), kThreads, 0, s>>>(dout, w, m, delta, du, B, H, W, D, dil);
  dw_cols_k<Dc, Ic><<<dim3((D / 4 + kGroup - 1) / kGroup, B * cpi), kGroup, 0, s>>>(dout, u, w, m, delta, partial, H, W, D, dil);
  sum_all<Dc>(s, partial, dwt, B * cpi, 10, 0, 9, D);
  sum_items<Dc>(s, partial, dm, B, cpi, 10, 9, D, 2, 3 * D);
}

}  // namespace tr
}  // namespace v0
