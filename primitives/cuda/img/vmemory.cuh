// The scores of the visual bank. A token has its own candidate slots (those of its latent code and of the n-grams of the command, model/vbank.py): slots [rows, C] int32
// (-1: none) into the table [R, DH] of rows, which is never gathered into a matrix of the candidates of every token (that is N C DH numbers: 300 MB for a 2K picture); inv [R]
// is the inverse rms of every row of the table. scores[row, s] = <q[row], table[slot]> inv[slot] scale, scale = 1 / sqrt(DH). The top k of alpha(score) + bias and the weighted
// sum of the chosen rows are memory_read of img/memory.cuh with every token an item of its own (rows_per_item = 1) and the slots given (it reads the rows from the table too).
// A candidate is read by DH / W consecutive lanes of a warp (W = 4 floats or 8 halves per 16-byte load), so DH / W must be 1, 2, 4, 8, 16 or 32; the lanes add their
// parts with shuffles, a block of kVMemoryThreads threads takes C candidates of one token in turns.
#pragma once
#include "img/common.cuh"

namespace v0 {

constexpr int kVMemoryThreads = 128;

// the widths of a row the kernel takes: for both float and half, DH / W is a power of two up to 32
inline bool vmemory_width_ok(int dh) { return dh == 8 || dh == 16 || dh == 32 || dh == 64 || dh == 128; }

template <class T, int Dc = 0>
__global__ void vscores_k(const T* q, const T* table, const int* slots, const float* inv, float* scores, int DH_, int C, float scale) {
  constexpr int W = VecOf<T>::W;
  const int DH = Dc ? Dc : DH_, lanes = DH / W, group = threadIdx.x / lanes, groups = blockDim.x / lanes, lane = threadIdx.x % lanes;
  const int row = blockIdx.x;
  float qv[W], rv[W];
  ldv<T>(q + size_t(row) * DH + lane * W, qv);
  for (int base = 0; base < C; base += groups) {                 // every thread runs the same number of rounds: the shuffles need the whole warp
    const int s = base + group;
    const int slot = s < C ? slots[size_t(row) * C + s] : -1;
    float dot = 0.f;
    if (slot >= 0) {
      ldv<T>(table + size_t(slot) * DH + lane * W, rv);
#pragma unroll
      for (int i = 0; i < W; ++i) dot += qv[i] * rv[i];
    }
    for (int o = lanes / 2; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0 && s < C) scores[size_t(row) * C + s] = slot >= 0 ? dot * inv[slot] * scale : 0.f;       // a slot that is not there is never chosen: the validity says so
  }
}
template <class T, int Dc = 0>
void vscores(cudaStream_t s, const T* q, const T* table, const int* slots, const float* inv, float* scores, int rows, int DH, int C) {
  vscores_k<T, Dc><<<rows, kVMemoryThreads, 0, s>>>(q, table, slots, inv, scores, DH, C, 1.f / sqrtf(float(DH)));
}

}  // namespace v0
