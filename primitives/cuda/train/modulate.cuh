// out = rms(x) (1 + scale) + shift, scale = m[b, 1] + delta[1], shift = m[b, 0] + delta[0]. The forward keeps inv[row] = 1 / rms(x) and nothing else (the
// normalised input is recomputed in the backward). The backward: dx = inv (dout (1 + scale) - xhat mean(dout (1 + scale) xhat)), xhat = x inv; the gradients of
// shift and scale are the sums of dout and of dout xhat over the rows of the item (two-step sums, partial [chunks, 2, D]).
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Dc = 0>
__global__ void modulate_fwd_k(const float* x, const float* m, const float* delta, float* out, float* inv_out, int D_, int rpi, float eps) {
  __shared__ float red[32];
  const int D = Dc ? Dc : D_;
  const int row = blockIdx.x, b = row / rpi, G = D / 4;
  const float* xr = x + size_t(row) * D;
  float ss = 0.f, v[4], sh[4], sc[4], ds[4], dc[4];
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    ldv<float>(xr + 4 * g, v);
    ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  }
  const float inv = rsqrtf(block_sum(ss, red) / D + eps);
  if (threadIdx.x == 0) inv_out[row] = inv;
  const float* mb = m + size_t(b) * 3 * D;
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    ldv<float>(xr + 4 * g, v);
    ldv<float>(mb + 4 * g, sh);
    ldv<float>(mb + D + 4 * g, sc);
    ldv_or_zero<float>(delta ? delta + 4 * g : nullptr, ds);
    ldv_or_zero<float>(delta ? delta + D + 4 * g : nullptr, dc);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * inv * (1.f + sc[i] + dc[i]) + sh[i] + ds[i];
    stv<float>(out + size_t(row) * D + 4 * g, v);
  }
}
template <int Dc = 0>
__global__ void modulate_dx_k(const float* dout, const float* x, const float* inv, const float* m, const float* delta, float* dx, int D_, int rpi) {
  __shared__ float red[32];
  const int D = Dc ? Dc : D_;
  const int row = blockIdx.x, b = row / rpi, G = D / 4;
  const float iv = inv[row];
  const float* mb = m + size_t(b) * 3 * D;
  float go[4], xv[4], sc[4], dc[4], dot = 0.f;
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    ldv<float>(dout + size_t(row) * D + 4 * g, go);
    ldv<float>(x + size_t(row) * D + 4 * g, xv);
    ldv<float>(mb + D + 4 * g, sc);
    ldv_or_zero<float>(delta ? delta + D + 4 * g : nullptr, dc);
#pragma unroll
    for (int i = 0; i < 4; ++i) dot += go[i] * (1.f + sc[i] + dc[i]) * xv[i] * iv;
  }
  dot = block_sum(dot, red) / D;
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    ldv<float>(dout + size_t(row) * D + 4 * g, go);
    ldv<float>(x + size_t(row) * D + 4 * g, xv);
    ldv<float>(mb + D + 4 * g, sc);
    ldv_or_zero<float>(delta ? delta + D + 4 * g : nullptr, dc);
#pragma unroll
    for (int i = 0; i < 4; ++i) xv[i] = iv * (go[i] * (1.f + sc[i] + dc[i]) - xv[i] * iv * dot);
    stv<float>(dx + size_t(row) * D + 4 * g, xv);
  }
}
// partial[chunk, 0, :] = sum of dout over the chunk, partial[chunk, 1, :] = sum of dout * x * inv.
template <int Dc = 0>
__global__ void modulate_cols_k(const float* dout, const float* x, const float* inv, float* partial, int D_, int rpi) {
  const int D = Dc ? Dc : D_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= D / 4) return;
  const int cpi = chunks_per_item(rpi), b = blockIdx.y / cpi, c = blockIdx.y % cpi;
  const int r0 = b * rpi + c * kChunk, r1 = min(r0 + kChunk, (b + 1) * rpi);
  float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f}, go[4], xv[4];
  for (int r = r0; r < r1; ++r) {
    ldv<float>(dout + size_t(r) * D + 4 * g, go);
    ldv<float>(x + size_t(r) * D + 4 * g, xv);
#pragma unroll
    for (int i = 0; i < 4; ++i) { s0[i] += go[i]; s1[i] += go[i] * xv[i] * inv[r]; }
  }
  stv<float>(partial + size_t(blockIdx.y) * 2 * D + 4 * g, s0);
  stv<float>(partial + size_t(blockIdx.y) * 2 * D + D + 4 * g, s1);
}
template <int Dc = 0>
void modulate_forward(cudaStream_t s, const float* x, const float* m, const float* delta, float* out, float* inv, int rows, int D, int rpi, float eps) {
  modulate_fwd_k<Dc><<<rows, row_threads((Dc ? Dc : D) / 4), 0, s>>>(x, m, delta, out, inv, D, rpi, eps);
}
// dm [B, 3, D] receives the gradients of shift and scale (added); partial is scratch of items * chunks_per_item * 2 * D floats.
template <int Dc = 0>
void modulate_backward(cudaStream_t s, const float* dout, const float* x, const float* inv, const float* m, const float* delta, float* dx, float* dm, float* partial,
                       int rows, int D_, int rpi) {
  const int D = Dc ? Dc : D_;
  const int items = rows / rpi;
  modulate_dx_k<Dc><<<rows, row_threads(D / 4), 0, s>>>(dout, x, inv, m, delta, dx, D, rpi);
  modulate_cols_k<Dc><<<column_grid(D, items, rpi), kGroup, 0, s>>>(dout, x, inv, partial, D, rpi);
  sum_items<Dc>(s, partial, dm, items, chunks_per_item(rpi), 2, 0, D, 0, 3 * D);
  sum_items<Dc>(s, partial, dm, items, chunks_per_item(rpi), 2, 1, D, 1, 3 * D);
}

}  // namespace tr
}  // namespace v0
