// The memory of the bank. For every token (a block): alpha = sigmoid(sign(a) sqrt(max(|a|, 1e-6))) of the scores a[row, C] against the candidate slots of its
// item, the best `topk` of alpha + bias among the valid slots, and out = sum alpha / sum(alpha) * V[slot], V [B, C, Dr].
// C is a multiple of 16 (the caller pads the slots with invalid ones) and Dr a multiple of W: scores and biases are read as float4, the validity of four slots as
// one 32-bit word, the values as 16-byte groups. chosen_out [rows, topk] (optional) receives the chosen slots, -1 for none: what the backward needs.
#pragma once
#include "img/common.cuh"

namespace v0 {

constexpr int kMemoryThreads = 128;

__device__ __forceinline__ float alpha_of(float a) {
  const float s = a > 0.f ? 1.f : (a < 0.f ? -1.f : 0.f);
  return sigmoidf_(s * sqrtf(fmaxf(fabsf(a), 1e-6f)));
}
// The best slot of the row among the valid ones that are not yet chosen: every thread scans its groups of four, then a tree reduction (ties go to the lower index).
__device__ __forceinline__ int pick_slot(const float* ar, const float* br, const uint8_t* vr, int C, const int* chosen, int k, float* sv, int* si) {
  const int t = threadIdx.x;
  float best = -INFINITY, av[4], bv[4];
  int bi = -1;
  for (int c = 4 * t; c < C; c += 4 * kMemoryThreads) {
    ldv<float>(ar + c, av);
    ldv<float>(br + c, bv);
    const unsigned ok = *reinterpret_cast<const unsigned*>(vr + c);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      bool used = false;
      for (int q = 0; q < k; ++q) used |= (chosen[q] == c + j);
      if (!((ok >> (8 * j)) & 0xffu) || used) continue;
      const float score = alpha_of(av[j]) + bv[j];
      if (score > best) { best = score; bi = c + j; }
    }
  }
  sv[t] = best;
  si[t] = bi;
  __syncthreads();
  for (int o = kMemoryThreads / 2; o > 0; o >>= 1) {
    if (t < o && (sv[t + o] > sv[t] || (sv[t + o] == sv[t] && si[t + o] >= 0 && (si[t] < 0 || si[t + o] < si[t])))) { sv[t] = sv[t + o]; si[t] = si[t + o]; }
    __syncthreads();
  }
  return si[0];
}
template <class T, int Rc = 0, int Tc = 0>
__global__ void memory_k(const float* a, const float* bias, const uint8_t* valid, const T* V, T* out, int C, int Dr_, int topk_, int rows_per_item, int* chosen_out,
                         int ldo_, const int* slot_of) {
  constexpr int W = VecOf<T>::W;
  const int Dr = Rc ? Rc : Dr_, topk = Tc ? Tc : topk_, ldo = ldo_ ? ldo_ : Dr;
  __shared__ float sv[kMemoryThreads];
  __shared__ int si[kMemoryThreads];
  __shared__ int chosen[kMaxTop];
  __shared__ float weight[kMaxTop];
  const int row = blockIdx.x, b = row / rows_per_item, t = threadIdx.x;
  const float* ar = a + size_t(row) * C;
  for (int k = 0; k < topk; ++k) {
    const int c = pick_slot(ar, bias + size_t(b) * C, valid + size_t(b) * C, C, chosen, k, sv, si);
    if (t == 0) {
      chosen[k] = c;
      weight[k] = c >= 0 ? alpha_of(ar[c]) : 0.f;
      if (chosen_out) chosen_out[size_t(row) * topk + k] = c;
    }
    __syncthreads();
  }
  float sum = 0.f;
  for (int k = 0; k < topk; ++k) sum += weight[k];
  sum = fmaxf(sum, 1e-9f);
  float acc[W], v[W];
  for (int g = t; g < Dr / W; g += kMemoryThreads) {
#pragma unroll
    for (int i = 0; i < W; ++i) acc[i] = 0.f;
    for (int k = 0; k < topk; ++k) {
      if (chosen[k] < 0) continue;
      ldv<T>(V + (slot_of ? size_t(slot_of[size_t(row) * C + chosen[k]]) : size_t(b) * C + chosen[k]) * Dr + g * W, v);
#pragma unroll
      for (int i = 0; i < W; ++i) acc[i] += weight[k] / sum * v[i];
    }
    stv<T>(out + size_t(row) * ldo + g * W, acc);
  }
}
// ldo: the distance between the rows of ``out`` (0: Dr), so that the read can fill a block of columns of a wider matrix (out at the first of them, a multiple of W elements).
// slot_of [rows, C] (or null): V is a table of rows and candidate c of a token is its row slot_of[token, c], not the row c of the item's own candidates (img/vmemory.cuh).
template <class T, int Rc = 0, int Tc = 0>
void memory_read(cudaStream_t s, const float* a, const float* bias, const uint8_t* valid, const T* V, T* out, int rows, int C, int Dr, int topk, int rows_per_item,
                 int* chosen_out = nullptr, int ldo = 0, const int* slot_of = nullptr) {
  memory_k<T, Rc, Tc><<<rows, kMemoryThreads, 0, s>>>(a, bias, valid, V, out, C, Dr, topk, rows_per_item, chosen_out, ldo, slot_of);
}

}  // namespace v0
