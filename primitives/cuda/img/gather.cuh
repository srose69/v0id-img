// Around the expert GEMMs. gather: X[row(p)] = [ u[token] * (1 + a[e]) + c[e] | mem[token] ] for the sorted positions p (the memory is the last Dr columns).
// row(p) = p, or with cap > 0 the padded layout [E, cap] of a batched GEMM: expert * cap + (p - offsets[expert]).
// combine: z[row] = sum_k wgt[row, k] * Y[row(pos_of[row, k])], z_out is written when given, and y[row] += gate * z[row] with gate = m[b, 2] + delta[2]
// of the iteration: the sum of the experts and the gated residual in one pass. D and Dr are multiples of W, so every row starts on a 16-byte boundary.
#pragma once
#include "img/common.cuh"

namespace v0 {

__device__ __forceinline__ size_t padded_row(int p, int e, const int* offsets, int cap) { return cap > 0 ? size_t(e) * cap + (p - offsets[e]) : size_t(p); }

template <class T, int Dc = 0, int Rc = 0, int Kc = 0>
__global__ void gather_k(const T* u, const T* mem, const T* a, const T* c, const int* order, const int* expert_of, const int* offsets, int cap, T* X, int D_, int Dr_, int K_) {
  constexpr int W = VecOf<T>::W;
  const int D = Dc ? Dc : D_, Dr = Rc ? Rc : Dr_, K = Kc ? Kc : K_;
  const int p = blockIdx.x, tok = order[p] / K, e = expert_of[p];
  T* xr = X + padded_row(p, e, offsets, cap) * (D + Dr);
  float v[W], av[W], cv[W];
  for (int g = threadIdx.x; g < D / W; g += blockDim.x) {
    ldv<T>(u + size_t(tok) * D + g * W, v);
    ldv<T>(a + size_t(e) * D + g * W, av);
    ldv<T>(c + size_t(e) * D + g * W, cv);
#pragma unroll
    for (int i = 0; i < W; ++i) v[i] = v[i] * (1.f + av[i]) + cv[i];
    stv<T>(xr + g * W, v);
  }
  for (int g = threadIdx.x; g < Dr / W; g += blockDim.x) {
    ldv_or_zero<T>(mem ? mem + size_t(tok) * Dr + g * W : nullptr, v);
    stv<T>(xr + D + g * W, v);
  }
}
template <class T, int Dc = 0, int Rc = 0, int Kc = 0>
void gather(cudaStream_t s, const T* u, const T* mem, const T* a, const T* c, const int* order, const int* expert_of, const int* offsets, int cap, T* X, int n, int D,
            int Dr, int K) {
  gather_k<T, Dc, Rc, Kc><<<n, row_threads(std::max(Dc ? Dc : D, Rc ? Rc : Dr) / VecOf<T>::W), 0, s>>>(u, mem, a, c, order, expert_of, offsets, cap, X, D, Dr, K);
}

template <class T, int Dc = 0, int Kc = 0>
__global__ void combine_k(const T* Y, const int* pos_of, const int* expert_of, const int* offsets, int cap, const float* wgt, T* y, T* z_out, const T* m, const T* delta,
                          int D_, int K_, int rows_per_item) {
  constexpr int W = VecOf<T>::W;
  const int D = Dc ? Dc : D_, K = Kc ? Kc : K_;
  const int row = blockIdx.x, b = row / rows_per_item;
  float acc[W], yv[W], gate[W], dg[W], v[W];
  for (int g = threadIdx.x; g < D / W; g += blockDim.x) {
#pragma unroll
    for (int i = 0; i < W; ++i) acc[i] = 0.f;
    for (int k = 0; k < K; ++k) {
      const int p = pos_of[size_t(row) * K + k];
      const float w = wgt[size_t(row) * K + k];
      ldv<T>(Y + padded_row(p, expert_of[p], offsets, cap) * D + g * W, v);
#pragma unroll
      for (int i = 0; i < W; ++i) acc[i] += w * v[i];
    }
    if (z_out) stv<T>(z_out + size_t(row) * D + g * W, acc);
    ldv<T>(m + size_t(b) * 3 * D + 2 * D + g * W, gate);
    ldv_or_zero<T>(delta ? delta + 2 * D + g * W : nullptr, dg);
    ldv<T>(y + size_t(row) * D + g * W, yv);
#pragma unroll
    for (int i = 0; i < W; ++i) yv[i] += (gate[i] + dg[i]) * acc[i];
    stv<T>(y + size_t(row) * D + g * W, yv);
  }
}
template <class T, int Dc = 0, int Kc = 0>
void combine(cudaStream_t s, const T* Y, const int* pos_of, const int* expert_of, const int* offsets, int cap, const float* wgt, T* y, T* z_out, const T* m, const T* delta,
             int rows, int D, int K, int rows_per_item) {
  combine_k<T, Dc, Kc><<<rows, row_threads((Dc ? Dc : D) / VecOf<T>::W), 0, s>>>(Y, pos_of, expert_of, offsets, cap, wgt, y, z_out, m, delta, D, K, rows_per_item);
}

}  // namespace v0
