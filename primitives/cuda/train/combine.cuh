// The weighed sum of the experts and the gated residual, with the gradient. Forward: z[row] = sum_k wgt[row, k] Y[pos_of[row, k]], y_out = y + gate z with
// gate = m[b, 2] + delta[2] (y may be null: the branch alone, see dw.cuh); z is kept (the backward and the SSM need it). Backward: dz = gate dy_out + dz_extra
// (dz_extra: the gradient that reaches z through the SSM), dY[pos_k] = wgt_k dz (every position belongs to one row: no sum), dwgt[row, k] = dz . Y[pos_k] (a block sum), and the gradient of the gate is the sum of
// dy_out z over the rows of the item (two-step sums, partial [chunks, 1, D]).
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Dc = 0, int Kc = 0>
__global__ void combine_fwd_k(const float* Y, const int* pos_of, const float* wgt, const float* y, float* y_out, float* z_out, const float* m, const float* delta, int D_,
                              int K_, int rpi) {
  const int D = Dc ? Dc : D_, K = Kc ? Kc : K_;
  const int row = blockIdx.x, b = row / rpi;
  float acc[4], v[4], gate[4], dg[4], yv[4];
  for (int g = threadIdx.x; g < D / 4; g += blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.f;
    for (int k = 0; k < K; ++k) {
      ldv<float>(Y + size_t(pos_of[size_t(row) * K + k]) * D + 4 * g, v);
      const float w = wgt[size_t(row) * K + k];
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += w * v[i];
    }
    stv<float>(z_out + size_t(row) * D + 4 * g, acc);
    ldv<float>(m + size_t(b) * 3 * D + 2 * D + 4 * g, gate);
    ldv_or_zero<float>(delta ? delta + 2 * D + 4 * g : nullptr, dg);
    ldv_or_zero<float>(y ? y + size_t(row) * D + 4 * g : nullptr, yv);
#pragma unroll
    for (int i = 0; i < 4; ++i) yv[i] += (gate[i] + dg[i]) * acc[i];
    stv<float>(y_out + size_t(row) * D + 4 * g, yv);
  }
}
template <int Dc = 0, int Kc = 0>
__global__ void combine_bwd_k(const float* dy_out, const float* dz_extra, const float* Y, const int* pos_of, const float* wgt, const float* m, const float* delta,
                              float* dY, float* dwgt, int D_, int K_, int rpi) {
  __shared__ float red[32];
  const int D = Dc ? Dc : D_, K = Kc ? Kc : K_;
  const int row = blockIdx.x, b = row / rpi;
  float part[kMaxTop], gate[4], dg[4], dz[4], ex[4], v[4], out[4];
  for (int k = 0; k < K; ++k) part[k] = 0.f;
  for (int g = threadIdx.x; g < D / 4; g += blockDim.x) {
    ldv<float>(m + size_t(b) * 3 * D + 2 * D + 4 * g, gate);
    ldv_or_zero<float>(delta ? delta + 2 * D + 4 * g : nullptr, dg);
    ldv<float>(dy_out + size_t(row) * D + 4 * g, dz);
    ldv_or_zero<float>(dz_extra ? dz_extra + size_t(row) * D + 4 * g : nullptr, ex);
#pragma unroll
    for (int i = 0; i < 4; ++i) dz[i] = (gate[i] + dg[i]) * dz[i] + ex[i];
    for (int k = 0; k < K; ++k) {
      const size_t p = pos_of[size_t(row) * K + k];
      const float w = wgt[size_t(row) * K + k];
      ldv<float>(Y + p * D + 4 * g, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) { out[i] = w * dz[i]; part[k] += dz[i] * v[i]; }
      stv<float>(dY + p * D + 4 * g, out);
    }
  }
  for (int k = 0; k < K; ++k) {
    const float total = block_sum(part[k], red);
    if (threadIdx.x == 0) dwgt[size_t(row) * K + k] = total;
  }
}
// partial[chunk, 0, :] = sum over the chunk of dy_out * z.
template <int Dc = 0>
__global__ void combine_cols_k(const float* dy_out, const float* z, float* partial, int D_, int rpi) {
  const int D = Dc ? Dc : D_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= D / 4) return;
  const int cpi = chunks_per_item(rpi), b = blockIdx.y / cpi, c = blockIdx.y % cpi;
  const int r0 = b * rpi + c * kChunk, r1 = min(r0 + kChunk, (b + 1) * rpi);
  float s[4] = {0.f, 0.f, 0.f, 0.f}, go[4], zv[4];
  for (int r = r0; r < r1; ++r) {
    ldv<float>(dy_out + size_t(r) * D + 4 * g, go);
    ldv<float>(z + size_t(r) * D + 4 * g, zv);
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] += go[i] * zv[i];
  }
  stv<float>(partial + size_t(blockIdx.y) * D + 4 * g, s);
}
template <int Dc = 0, int Kc = 0>
void combine_forward(cudaStream_t s, const float* Y, const int* pos_of, const float* wgt, const float* y, float* y_out, float* z_out, const float* m, const float* delta,
                     int rows, int D, int K, int rpi) {
  combine_fwd_k<Dc, Kc><<<rows, row_threads((Dc ? Dc : D) / 4), 0, s>>>(Y, pos_of, wgt, y, y_out, z_out, m, delta, D, K, rpi);
}
// dm [B, 3, D] receives the gradient of the gate (added); partial is scratch of items * chunks_per_item * D floats.
template <int Dc = 0, int Kc = 0>
void combine_backward(cudaStream_t s, const float* dy_out, const float* dz_extra, const float* Y, const float* z, const int* pos_of, const float* wgt, const float* m,
                      const float* delta, float* dY, float* dwgt, float* dm, float* partial, int rows, int D_, int K, int rpi) {
  const int D = Dc ? Dc : D_;
  combine_bwd_k<Dc, Kc><<<rows, row_threads(D / 4), 0, s>>>(dy_out, dz_extra, Y, pos_of, wgt, m, delta, dY, dwgt, D, K, rpi);
  const int items = rows / rpi;
  combine_cols_k<Dc><<<column_grid(D, items, rpi), kGroup, 0, s>>>(dy_out, z, partial, D, rpi);
  sum_items<Dc>(s, partial, dm, items, chunks_per_item(rpi), 1, 0, D, 2, 3 * D);
}

}  // namespace tr
}  // namespace v0
