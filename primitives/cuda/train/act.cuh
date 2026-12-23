// The activations of the experts with their gradients. The forward keeps only its inputs; the backward recomputes the products from them in registers, so the
// four SiLU products of a SwiMGLU and the sum never exist as tensors.
// SwiGLU: out = SiLU(g) (v + e) (e, the memory term, may be absent); the backward gives dg and dv (the gradient of e is dv).
// SwiMGLU: Z [n, 5h] = [F | G_1 .. G_4], out = sum_m SiLU(G_m) (F - G_m + E); the backward gives dZ and dE (= dF).
// h is a multiple of 4: four columns at a time.
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

__global__ void swiglu_fwd_k(const float* g, const float* v, const float* e, float* out, size_t n4) {
  float a[4], b[4], c[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x) {
    ldv<float>(g + 4 * i, a);
    ldv<float>(v + 4 * i, b);
    ldv_or_zero<float>(e ? e + 4 * i : nullptr, c);
#pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = siluf_(a[k]) * (b[k] + c[k]);
    stv<float>(out + 4 * i, a);
  }
}
__global__ void swiglu_bwd_k(const float* dout, const float* g, const float* v, const float* e, float* dg, float* dv, size_t n4) {
  float go[4], a[4], b[4], c[4], da[4], db[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x) {
    ldv<float>(dout + 4 * i, go);
    ldv<float>(g + 4 * i, a);
    ldv<float>(v + 4 * i, b);
    ldv_or_zero<float>(e ? e + 4 * i : nullptr, c);
#pragma unroll
    for (int k = 0; k < 4; ++k) { da[k] = go[k] * (b[k] + c[k]) * silu_grad(a[k]); db[k] = go[k] * siluf_(a[k]); }
    stv<float>(dg + 4 * i, da);
    stv<float>(dv + 4 * i, db);
  }
}
template <int Hc = 0>
__global__ void swimglu_fwd_k(const float* Z, const float* E, float* out, int h_, size_t rows) {
  const int h = Hc ? Hc : h_;
  const int G = h / 4;
  float f[4], g[4], e[4], total[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int c = int(i % G) * 4;
    const float* z = Z + r * 5 * h;
    ldv<float>(z + c, f);
    ldv_or_zero<float>(E ? E + r * h + c : nullptr, e);
#pragma unroll
    for (int k = 0; k < 4; ++k) total[k] = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      ldv<float>(z + (1 + m) * h + c, g);
#pragma unroll
      for (int k = 0; k < 4; ++k) total[k] += siluf_(g[k]) * (f[k] - g[k] + e[k]);
    }
    stv<float>(out + r * h + c, total);
  }
}
template <int Hc = 0>
__global__ void swimglu_bwd_k(const float* dout, const float* Z, const float* E, float* dZ, float* dE, int h_, size_t rows) {
  const int h = Hc ? Hc : h_;
  const int G = h / 4;
  float go[4], f[4], g[4], e[4], sum[4], dg[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int c = int(i % G) * 4;
    const float* z = Z + r * 5 * h;
    float* dz = dZ + r * 5 * h;
    ldv<float>(dout + r * h + c, go);
    ldv<float>(z + c, f);
    ldv_or_zero<float>(E ? E + r * h + c : nullptr, e);
#pragma unroll
    for (int k = 0; k < 4; ++k) sum[k] = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      ldv<float>(z + (1 + m) * h + c, g);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float sg = siluf_(g[k]);
        sum[k] += sg;
        dg[k] = go[k] * (silu_grad(g[k]) * (f[k] - g[k] + e[k]) - sg);
      }
      stv<float>(dz + (1 + m) * h + c, dg);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) sum[k] *= go[k];
    stv<float>(dz + c, sum);
    if (dE) stv<float>(dE + r * h + c, sum);
  }
}
inline void swiglu_forward(cudaStream_t s, const float* g, const float* v, const float* e, float* out, size_t n) {
  swiglu_fwd_k<<<blocks_for(n / 4), kThreads, 0, s>>>(g, v, e, out, n / 4);
}
inline void swiglu_backward(cudaStream_t s, const float* dout, const float* g, const float* v, const float* e, float* dg, float* dv, size_t n) {
  swiglu_bwd_k<<<blocks_for(n / 4), kThreads, 0, s>>>(dout, g, v, e, dg, dv, n / 4);
}
template <int Hc = 0>
void swimglu_forward(cudaStream_t s, const float* Z, const float* E, float* out, int h, size_t rows) {
  swimglu_fwd_k<Hc><<<blocks_for(rows * ((Hc ? Hc : h) / 4)), kThreads, 0, s>>>(Z, E, out, h, rows);
}
template <int Hc = 0>
void swimglu_backward(cudaStream_t s, const float* dout, const float* Z, const float* E, float* dZ, float* dE, int h, size_t rows) {
  swimglu_bwd_k<Hc><<<blocks_for(rows * ((Hc ? Hc : h) / 4)), kThreads, 0, s>>>(dout, Z, E, dZ, dE, h, rows);
}

}  // namespace tr
}  // namespace v0
