// Routing, one warp per token. s = logits[r, E] / sqrt(mean(logits^2) + 1e-6) (over the E experts), score = s + bias. first (prev == nullptr): the K best scores.
// Otherwise the best `min_new` among the experts that are not in prev[r, K] (the set of the previous iteration), then the best K - min_new of all the rest. The
// weights are the softmax of the s of the chosen experts, multiplied by K. E <= 256, K <= 16.
// The logits and the bias are read as float4: a row has ld floats (E rounded up to a multiple of 4, the padding is never chosen), a lane owns the four
// experts 4 * (32 i + lane) .. +3 for i = 0, 1.
#pragma once
#include "img/common.cuh"

namespace v0 {

__device__ __forceinline__ void warp_argmax(float& v, int& e) {
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oe = __shfl_xor_sync(0xffffffffu, e, o);
    if (ov > v || (ov == v && oe < e)) { v = ov; e = oe; }
  }
}
template <int Ec = 0, int Kc = 0, int Mc = 0>
__global__ void route_k(const float* logits, int ld, const float* bias, const int* prev, int* idx, float* wgt, int E_, int K_, int min_new_, int rows) {
  const int E = Ec ? Ec : E_, K = Kc ? Kc : K_, min_new = Mc ? Mc : min_new_;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int S = kMaxExperts / 32;          // slots of a lane: slot 4 i + j is the expert 4 (32 i + lane) + j
  float rho[S], score[S], bs[S];               // rho: the normalised logit s of the expert
  bool taken[S], chosen[S];
  int pv[kMaxTop];
  if (prev) for (int k = 0; k < K; ++k) pv[k] = prev[size_t(row) * K + k];
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < S / 4; ++i) {
    const int e0 = 4 * (32 * i + lane);
    float lv[4] = {0.f, 0.f, 0.f, 0.f}, bv[4] = {0.f, 0.f, 0.f, 0.f};
    if (e0 < ld) { ldv<float>(logits + size_t(row) * ld + e0, lv); ldv<float>(bias + e0, bv); }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = e0 + j, s = 4 * i + j;
      chosen[s] = taken[s] = false;
      rho[s] = 0.f;
      bs[s] = 0.f;
      score[s] = -INFINITY;
      if (e < E) {
        rho[s] = lv[j];
        bs[s] = bv[j];
        squares += lv[j] * lv[j];
        if (prev) for (int k = 0; k < K; ++k) taken[s] |= (pv[k] == e);
      }
    }
  }
  const float inv = rsqrtf(warp_sum(squares) / E + 1e-6f);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const int e = 4 * (32 * (s / 4) + lane) + (s & 3);
    if (e < E) { rho[s] *= inv; score[s] = rho[s] + bs[s]; }
  }
  float picked[kMaxTop];
  int order[kMaxTop];
  for (int k = 0; k < K; ++k) {
    const bool want_new = prev && k < min_new;
    float best = -INFINITY;
    int be = 0x7fffffff;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const int e = 4 * (32 * (s / 4) + lane) + (s & 3);
      if (e < E && !chosen[s] && !(want_new && taken[s]) && score[s] > best) { best = score[s]; be = e; }
    }
    warp_argmax(best, be);
    if (be >= E) be = 0;
    const int owner = (be >> 2) & 31, slot = 4 * (be >> 7) + (be & 3);
    float mine = 0.f;
    if (lane == owner) { mine = rho[slot]; chosen[slot] = true; }
    picked[k] = __shfl_sync(0xffffffffu, mine, owner);
    order[k] = be;
  }
  float top = picked[0];
  for (int k = 1; k < K; ++k) top = fmaxf(top, picked[k]);
  float sum = 0.f;
  for (int k = 0; k < K; ++k) sum += expf(picked[k] - top);
  if (lane < K) {
    idx[size_t(row) * K + lane] = order[lane];
    wgt[size_t(row) * K + lane] = expf(picked[lane] - top) / sum * K;
  }
}
template <int Ec = 0, int Kc = 0, int Mc = 0>
void route(cudaStream_t s, const float* logits, int ld, const float* bias, const int* prev, int* idx, float* wgt, int rows, int E, int K, int min_new) {
  const int warps = 4;
  route_k<Ec, Kc, Mc><<<(rows + warps - 1) / warps, warps * 32, 0, s>>>(logits, ld, bias, prev, idx, wgt, E, K, min_new, rows);
}

}  // namespace v0
