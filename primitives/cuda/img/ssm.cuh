// The SSM step along the iterations of the inner loop: delta = softplus(pre); s = (first ? 0 : exp(delta A) s) + (delta * p) (x) B; out = s . C.
// state [rows, rho, n] float, pre and p [rows, rho] (T), Bv and Cv [rows, n] float, A [rho, n] float (negative). rho % W == 0 and n % 4 == 0 (n <= kMaxState):
// a thread owns W consecutive channels of a row; every state, B, C and A row of n floats is read and written as float4.
#pragma once
#include "img/common.cuh"

namespace v0 {

constexpr int kMaxState = 16;

template <class T, int Rc = 0, int Nc = 0>
__global__ void ssm_k(float* state, const T* pre, const T* p, const float* Bv, const float* Cv, const float* A, T* out, int rho_, int n_, size_t rows, int first) {
  constexpr int W = VecOf<T>::W;
  const int rho = Rc ? Rc : rho_, n = Nc ? Nc : n_;
  const int G = rho / W;
  float xv[W], pv[W], res[W], bv[kMaxState], cv[kMaxState], sv[4], av[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int j0 = int(i % G) * W;
    ldv<T>(pre + r * rho + j0, xv);
    ldv<T>(p + r * rho + j0, pv);
    for (int k = 0; k < n; k += 4) { ldv<float>(Bv + r * n + k, bv + k); ldv<float>(Cv + r * n + k, cv + k); }
#pragma unroll
    for (int q = 0; q < W; ++q) {
      const int j = j0 + q;
      const float delta = xv[q] > 20.f ? xv[q] : log1pf(__expf(xv[q])), write = delta * pv[q];
      float acc = 0.f;
      float* s_row = state + (r * rho + j) * n;
      for (int k = 0; k < n; k += 4) {
        if (first) { sv[0] = sv[1] = sv[2] = sv[3] = 0.f; }
        else {
          ldv<float>(s_row + k, sv);
          ldv<float>(A + size_t(j) * n + k, av);
#pragma unroll
          for (int t = 0; t < 4; ++t) sv[t] *= __expf(delta * av[t]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) { sv[t] += write * bv[k + t]; acc += sv[t] * cv[k + t]; }
        stv<float>(s_row + k, sv);
      }
      res[q] = acc;
    }
    stv<T>(out + r * rho + j0, res);
  }
}
template <class T, int Rc = 0, int Nc = 0>
void ssm_step(cudaStream_t s, float* state, const T* pre, const T* p, const float* Bv, const float* Cv, const float* A, T* out, int rho, int n, int rows, int first) {
  ssm_k<T, Rc, Nc><<<blocks_for(size_t(rows) * ((Rc ? Rc : rho) / VecOf<T>::W)), kThreads, 0, s>>>(state, pre, p, Bv, Cv, A, out, rho, n, size_t(rows), first);
}

}  // namespace v0
