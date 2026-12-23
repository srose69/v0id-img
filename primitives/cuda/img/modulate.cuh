// out = RMSNorm(x) * (1 + scale) + shift with shift = m[b, 0] + delta[0], scale = m[b, 1] + delta[1]; row r belongs to item r / rows_per_item. D % W == 0.
#pragma once
#include "img/common.cuh"

namespace v0 {

// A size template parameter (Dc here, and in every kernel of this folder) is the size of a model baked into the kernel (dynamik/cuda_img.py generates the
// instances of a model); 0 takes the size from the argument.
template <class T, int Dc = 0>
__global__ void modulate_k(const T* x, const T* m, const T* delta, T* out, int D_, int rows_per_item, float eps) {
  constexpr int W = VecOf<T>::W;
  __shared__ float red[32];
  const int D = Dc ? Dc : D_;
  const int row = blockIdx.x, b = row / rows_per_item, G = D / W;
  const T* xr = x + size_t(row) * D;
  float ss = 0.f, v[W];
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    ldv<T>(xr + g * W, v);
#pragma unroll
    for (int i = 0; i < W; ++i) ss += v[i] * v[i];
  }
  const float inv = rsqrtf(block_sum(ss, red) / D + eps);
  const T* mb = m + size_t(b) * 3 * D;
  for (int g = threadIdx.x; g < G; g += blockDim.x) {
    float shift[W], scale[W], ds[W], dc[W];
    ldv<T>(xr + g * W, v);
    ldv<T>(mb + g * W, shift);
    ldv<T>(mb + D + g * W, scale);
    ldv_or_zero<T>(delta ? delta + g * W : nullptr, ds);
    ldv_or_zero<T>(delta ? delta + D + g * W : nullptr, dc);
#pragma unroll
    for (int i = 0; i < W; ++i) v[i] = v[i] * inv * (1.f + scale[i] + dc[i]) + shift[i] + ds[i];
    stv<T>(out + size_t(row) * D + g * W, v);
  }
}
template <class T, int Dc = 0>
void modulate(cudaStream_t s, const T* x, const T* m, const T* delta, T* out, int rows, int D, int rows_per_item, float eps) {
  modulate_k<T, Dc><<<rows, row_threads((Dc ? Dc : D) / VecOf<T>::W), 0, s>>>(x, m, delta, out, D, rows_per_item, eps);
}

}  // namespace v0
