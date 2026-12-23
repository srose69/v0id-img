// The SSM step along the iterations of the inner loop, with the gradient: delta = softplus(pre); s = (sp ? exp(delta A) sp : 0) + (delta p) (x) B; out = s . C.
// state tensors [rows, rho, n] float, pre, p, out [rows, rho], B and C [rows, n], A [rho, n]; rho % 4 == 0 and n % 4 == 0 (n <= kMaxState). The forward writes the
// new state s (kept for the backward and as the previous state of the next iteration). The backward gets dout and the gradient dsn that the next iteration sends
// to this state and gives dpre, dp, dB, dC, dA and the gradient of the previous state.
// One warp owns a row: the lanes split the channels, so the sums of dB and dC over the channels are warp shuffles; dA is a sum over the rows and is made in two
// steps (partial [chunks, rho * n]).
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Rc = 0, int Nc = 0>
__global__ void ssm_fwd_k(const float* sp, const float* pre, const float* p, const float* Bv, const float* Cv, const float* A, float* s_out, float* out, int rho_, int n_,
                          size_t rows) {
  const int rho = Rc ? Rc : rho_, n = Nc ? Nc : n_;
  const int G = rho / 4;
  float xv[4], pv[4], res[4], bv[kMaxState], cv[kMaxState], sv[4], pr[4], av[4];
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * G; i += size_t(gridDim.x) * blockDim.x) {
    const size_t r = i / G;
    const int j0 = int(i % G) * 4;
    ldv<float>(pre + r * rho + j0, xv);
    ldv<float>(p + r * rho + j0, pv);
    for (int k = 0; k < n; k += 4) { ldv<float>(Bv + r * n + k, bv + k); ldv<float>(Cv + r * n + k, cv + k); }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = j0 + q;
      const float delta = xv[q] > 20.f ? xv[q] : log1pf(__expf(xv[q])), write = delta * pv[q];
      const size_t row_j = (r * rho + j) * n;
      float acc = 0.f;
      for (int k = 0; k < n; k += 4) {
        if (sp) {
          ldv<float>(sp + row_j + k, pr);
          ldv<float>(A + size_t(j) * n + k, av);
#pragma unroll
          for (int t = 0; t < 4; ++t) sv[t] = __expf(delta * av[t]) * pr[t];
        } else {
          sv[0] = sv[1] = sv[2] = sv[3] = 0.f;
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) { sv[t] += write * bv[k + t]; acc += sv[t] * cv[k + t]; }
        stv<float>(s_out + row_j + k, sv);
      }
      res[q] = acc;
    }
    stv<float>(out + r * rho + j0, res);
  }
}
template <int Rc = 0, int Nc = 0>
__global__ void ssm_bwd_k(const float* sp, const float* s_new, const float* pre, const float* p, const float* Bv, const float* Cv, const float* A, const float* dout,
                          const float* dsn, float* dpre, float* dp, float* dB, float* dC, float* dsp, int rho_, int n_, int rows) {
  const int rho = Rc ? Rc : rho_, n = Nc ? Nc : n_;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  float bv[kMaxState], cv[kMaxState], db[kMaxState], dc[kMaxState];
  float xv[4], pv[4], go[4], dpv[4], dprev[4], sn[4], pr[4], av[4], dv[4], dsv[4];
  for (int k = 0; k < n; k += 4) {
    ldv<float>(Bv + size_t(row) * n + k, bv + k);
    ldv<float>(Cv + size_t(row) * n + k, cv + k);
  }
  for (int k = 0; k < n; ++k) db[k] = dc[k] = 0.f;
  for (int g = lane; g < rho / 4; g += 32) {
    const int j0 = 4 * g;
    ldv<float>(pre + size_t(row) * rho + j0, xv);
    ldv<float>(p + size_t(row) * rho + j0, pv);
    ldv<float>(dout + size_t(row) * rho + j0, go);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = j0 + q;
      const float delta = xv[q] > 20.f ? xv[q] : log1pf(__expf(xv[q])), pj = pv[q], gq = go[q];
      const size_t row_j = (size_t(row) * rho + j) * n;
      float ddelta = 0.f, dpj = 0.f;
      for (int k = 0; k < n; k += 4) {
        ldv<float>(s_new + row_j + k, sn);
        ldv_or_zero<float>(dsn ? dsn + row_j + k : nullptr, dv);
        if (sp) {
          ldv<float>(sp + row_j + k, pr);
          ldv<float>(A + size_t(j) * n + k, av);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kk = k + t;
          const float ds = dv[t] + gq * cv[kk];
          dc[kk] += gq * sn[t];
          dpj += delta * bv[kk] * ds;
          db[kk] += delta * pj * ds;
          ddelta += pj * bv[kk] * ds;
          if (sp) {
            const float e = __expf(delta * av[t]);
            ddelta += ds * pr[t] * e * av[t];
            dsv[t] = ds * e;
          }
        }
        if (sp) stv<float>(dsp + row_j + k, dsv);
      }
      dpv[q] = dpj;
      dprev[q] = ddelta * sigmoidf_(xv[q]);
    }
    stv<float>(dpre + size_t(row) * rho + j0, dprev);
    stv<float>(dp + size_t(row) * rho + j0, dpv);
  }
  for (int k = 0; k < n; ++k) { db[k] = warp_sum(db[k]); dc[k] = warp_sum(dc[k]); }
  if (lane == 0)
    for (int k = 0; k < n; k += 4) {
      stv<float>(dB + size_t(row) * n + k, db + k);
      stv<float>(dC + size_t(row) * n + k, dc + k);
    }
}
// partial[chunk, j * n + k] = sum over the rows of the chunk of (dsn + dout C) sp exp(delta A) delta: the gradient of A (iterations after the first).
template <int Rc = 0, int Nc = 0>
__global__ void ssm_dA_k(const float* sp, const float* pre, const float* Cv, const float* A, const float* dout, const float* dsn, float* partial, int rho_, int n_, int rows) {
  const int rho = Rc ? Rc : rho_, n = Nc ? Nc : n_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= rho * n / 4) return;
  const int j = 4 * g / n, k0 = 4 * g % n, r0 = blockIdx.y * kChunk, r1 = min(r0 + kChunk, rows);
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, av[4], pr[4], cv[4], dv[4];
  ldv<float>(A + 4 * size_t(g), av);
  for (int r = r0; r < r1; ++r) {
    const float x = pre[size_t(r) * rho + j], delta = x > 20.f ? x : log1pf(__expf(x)), gq = dout[size_t(r) * rho + j];
    const size_t at = (size_t(r) * rho + j) * n + k0;
    ldv<float>(sp + at, pr);
    ldv<float>(Cv + size_t(r) * n + k0, cv);
    ldv_or_zero<float>(dsn ? dsn + at : nullptr, dv);
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t] += (dv[t] + gq * cv[t]) * pr[t] * __expf(delta * av[t]) * delta;
  }
  stv<float>(partial + size_t(blockIdx.y) * rho * n + 4 * size_t(g), acc);
}
template <int Rc = 0, int Nc = 0>
void ssm_forward(cudaStream_t s, const float* sp, const float* pre, const float* p, const float* Bv, const float* Cv, const float* A, float* s_out, float* out,
                 int rho, int n, int rows) {
  ssm_fwd_k<Rc, Nc><<<blocks_for(size_t(rows) * ((Rc ? Rc : rho) / 4)), kThreads, 0, s>>>(sp, pre, p, Bv, Cv, A, s_out, out, rho, n, size_t(rows));
}
// dsp is written when sp is given; so is dA [rho * n] (partial: ceil(rows / kChunk) * rho * n floats of scratch). dsn may be null (nothing flows into the state).
template <int Rc = 0, int Nc = 0>
void ssm_backward(cudaStream_t s, const float* sp, const float* s_new, const float* pre, const float* p, const float* Bv, const float* Cv, const float* A,
                  const float* dout, const float* dsn, float* dpre, float* dp, float* dB, float* dC, float* dA, float* dsp, float* partial, int rho_, int n_, int rows) {
  const int rho = Rc ? Rc : rho_, n = Nc ? Nc : n_;
  const int warps = 4;
  ssm_bwd_k<Rc, Nc><<<(rows + warps - 1) / warps, warps * 32, 0, s>>>(sp, s_new, pre, p, Bv, Cv, A, dout, dsn, dpre, dp, dB, dC, dsp, rho, n, rows);
  if (!sp) return;
  const int chunks = (rows + kChunk - 1) / kChunk;
  ssm_dA_k<Rc, Nc><<<dim3((rho * n / 4 + kGroup - 1) / kGroup, chunks), kGroup, 0, s>>>(sp, pre, Cv, A, dout, dsn, partial, rho, n, rows);
  sum_all<(Rc && Nc) ? Rc * Nc : 0>(s, partial, dA, chunks, 1, 0, 1, rho * n);
}

}  // namespace tr
}  // namespace v0
