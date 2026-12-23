// The activations of the experts. SwiGLU: Z[n, ldz] holds the gate in the columns [0, h) and the up projection (the memory already added by the GEMM) in [h, 2h).
// SwiMGLU: Z holds F in [0, h), the four gate projections G_m in [h, 5h) and, when with_mem, the memory term in [5h, 6h): out = sum_m SiLU(G_m) * (F - G_m + mem).
// h and ldz are multiples of W: every group of W columns is one aligned 16-byte load.
#pragma once
#include "img/common.cuh"

namespace v0 {

template <class T, int Hc = 0>
__global__ void swiglu_act_k(const T* Z, int ldz, int h_, size_t n, T* out) {
  constexpr int W = VecOf<T>::W;
  const int h = Hc ? Hc : h_;
  const int G = h / W;
  float gv[W], uv[W];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int g = int(i % G);
    ldv<T>(Z + r * ldz + g * W, gv);
    ldv<T>(Z + r * ldz + h + g * W, uv);
#pragma unroll
    for (int k = 0; k < W; ++k) gv[k] = siluf_(gv[k]) * uv[k];
    stv<T>(out + r * h + g * W, gv);
  }
}
template <class T, int Hc = 0>
__global__ void swimglu_act_k(const T* Z, int ldz, int h_, size_t n, T* out, int with_mem) {
  constexpr int W = VecOf<T>::W;
  const int h = Hc ? Hc : h_;
  const int G = h / W;
  float f[W], g[W], e[W], total[W];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int c = int(i % G) * W;
    const T* z = Z + r * ldz;
    ldv<T>(z + c, f);
    ldv_or_zero<T>(with_mem ? z + 5 * h + c : nullptr, e);
#pragma unroll
    for (int k = 0; k < W; ++k) total[k] = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      ldv<T>(z + (1 + m) * h + c, g);
#pragma unroll
      for (int k = 0; k < W; ++k) total[k] += siluf_(g[k]) * (f[k] - g[k] + e[k]);
    }
    stv<T>(out + r * h + c, total);
  }
}
template <class T, int Hc = 0> void swiglu_act(cudaStream_t s, const T* Z, int ldz, int h, int n, T* out) {
  swiglu_act_k<T, Hc><<<blocks_for(size_t(n) * ((Hc ? Hc : h) / VecOf<T>::W)), kThreads, 0, s>>>(Z, ldz, h, size_t(n), out);
}
template <class T, int Hc = 0> void swimglu_act(cudaStream_t s, const T* Z, int ldz, int h, int n, T* out, int with_mem) {
  swimglu_act_k<T, Hc><<<blocks_for(size_t(n) * ((Hc ? Hc : h) / VecOf<T>::W)), kThreads, 0, s>>>(Z, ldz, h, size_t(n), out, with_mem);
}

}  // namespace v0
