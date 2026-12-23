// Shared pieces of the training kernels of v0id-img. float32 tensors, contiguous, every load and store 16 bytes wide and aligned (float4), so the sizes along a
// row are multiples of 4; the kernels of an operation live in a file of their own and train/kernels.cuh includes them all.
//
// The gradients of the modulation, the gates and the taps are sums over many rows. They are made without atomic adds of floats, so that a run gives the same
// numbers every time: stage one sums a chunk of kChunk consecutive rows of one item in registers and writes the chunk to partial[chunk, q, D]; stage two adds
// the chunks of an item (sum_items) or all the chunks (sum_all) in a fixed order. Only integer counters are shared between threads anywhere in the kernels.
#pragma once
#include "img/kernels.cuh"

namespace v0 {
namespace tr {

constexpr int kChunk = 32;
constexpr int kGroup = 128;      // threads along the channels in a launch of a column kernel

__device__ __forceinline__ float silu_grad(float g) {
  const float s = sigmoidf_(g);
  return s * (1.f + g * (1.f - s));
}
__host__ __device__ inline int chunks_per_item(int rows_per_item) { return (rows_per_item + kChunk - 1) / kChunk; }
inline dim3 column_grid(int D, int items, int rows_per_item) { return dim3((D / 4 + kGroup - 1) / kGroup, items * chunks_per_item(rows_per_item)); }

// partial[(b * cpi + c), Q, D] summed over the chunks c of every item b: out[b * stride + slot * D + d] += the sum of quantity q.
// Like the kernels of img/, every kernel of this folder has size template parameters (Dc, ...): the size of a model baked in, 0 takes it from the argument.
template <int Dc = 0>
__global__ void sum_items_k(const float* partial, float* out, int cpi, int Q, int q, int D_, int slot, int stride) {
  const int D = Dc ? Dc : D_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
  if (g >= D / 4) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, v[4], o[4];
  for (int c = 0; c < cpi; ++c) {
    ldv<float>(partial + (size_t(b) * cpi + c) * Q * D + size_t(q) * D + 4 * g, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += v[i];
  }
  float* dst = out + size_t(b) * stride + size_t(slot) * D + 4 * g;
  ldv<float>(dst, o);
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] += acc[i];
  stv<float>(dst, o);
}
// out[(q - q0) * D + d] = the sum over all chunks of quantity q, for q in [q0, q0 + count).
template <int Dc = 0>
__global__ void sum_all_k(const float* partial, float* out, int chunks, int Q, int q0, int D_) {
  const int D = Dc ? Dc : D_;
  const int g = blockIdx.x * blockDim.x + threadIdx.x, q = q0 + blockIdx.y;
  if (g >= D / 4) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, v[4];
  for (int c = 0; c < chunks; ++c) {
    ldv<float>(partial + size_t(c) * Q * D + size_t(q) * D + 4 * g, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += v[i];
  }
  stv<float>(out + size_t(q - q0) * D + 4 * g, acc);
}
template <int Dc = 0>
void sum_items(cudaStream_t s, const float* partial, float* out, int items, int cpi, int Q, int q, int D, int slot, int stride) {
  sum_items_k<Dc><<<dim3(((Dc ? Dc : D) / 4 + kGroup - 1) / kGroup, items), kGroup, 0, s>>>(partial, out, cpi, Q, q, D, slot, stride);
}
template <int Dc = 0>
void sum_all(cudaStream_t s, const float* partial, float* out, int chunks, int Q, int q0, int count, int D) {
  sum_all_k<Dc><<<dim3(((Dc ? Dc : D) / 4 + kGroup - 1) / kGroup, count), kGroup, 0, s>>>(partial, out, chunks, Q, q0, D);
}

}  // namespace tr
}  // namespace v0
