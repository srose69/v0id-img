// The pairs (token, slot) sorted by the expert they go to, stably: inside an expert the pairs keep the order of their index, so the result and every sum over
// the rows of an expert are the same on every run. Only integer counters are shared between threads (a histogram in shared memory); there is no atomic add of floats.
//   order[p] = token * K + slot of position p of the sorted list, pos_of[i] its inverse, expert_of[p] the expert of position p,
//   counts[E] and offsets[E + 1] the rows of every expert (the counts go back to the host to size the expert GEMMs), and, when tile_start[E + 1] is given, the tiles
//   of tile_rows rows that the experts make: tile_start[e] = the tiles of the experts before e (the schedule of img/ggemm.cuh, which needs no counts on the host).
// The scratch holds 2 * chunks * E ints (chunks = ceil(n / 256)): the counts of every chunk and the offset of every chunk inside its expert.
#pragma once
#include "img/common.cuh"

namespace v0 {

constexpr int kBucketChunk = 256;

template <int Ec = 0>
__global__ void bucket_hist_k(const int* idx, int n, int E_, int* chunk_counts) {
  extern __shared__ int hist[];
  const int E = Ec ? Ec : E_;
  for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
  __syncthreads();
  const int i = blockIdx.x * kBucketChunk + threadIdx.x;
  if (i < n) atomicAdd(&hist[idx[i]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) chunk_counts[size_t(blockIdx.x) * E + e] = hist[e];
}
template <int Ec = 0>
__global__ void bucket_scan_k(const int* chunk_counts, int chunks, int E_, int* chunk_offsets, int* counts, int* offsets, int* tile_start, int tile_rows) {
  const int E = Ec ? Ec : E_;
  const int e = threadIdx.x;
  if (e < E) {
    int run = 0;
    for (int c = 0; c < chunks; ++c) { chunk_offsets[size_t(c) * E + e] = run; run += chunk_counts[size_t(c) * E + e]; }
    counts[e] = run;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int run = 0, tiles = 0;
    for (int k = 0; k < E; ++k) {
      offsets[k] = run;
      run += counts[k];
      if (tile_start) { tile_start[k] = tiles; tiles += (counts[k] + tile_rows - 1) / tile_rows; }
    }
    offsets[E] = run;
    if (tile_start) tile_start[E] = tiles;
  }
}
template <int Ec = 0>
__global__ void bucket_place_k(const int* idx, int n, int E_, const int* chunk_offsets, const int* offsets, int* order, int* pos_of, int* expert_of) {
  __shared__ int seen[kBucketChunk];
  const int E = Ec ? Ec : E_;
  const int i = blockIdx.x * kBucketChunk + threadIdx.x;
  const int e = i < n ? idx[i] : -1;
  seen[threadIdx.x] = e;
  __syncthreads();
  if (i >= n) return;
  int rank = 0;
  for (int t = 0; t < int(threadIdx.x); ++t) rank += (seen[t] == e);
  const int p = offsets[e] + chunk_offsets[size_t(blockIdx.x) * E + e] + rank;
  order[p] = i;
  pos_of[i] = p;
  expert_of[p] = e;
}
inline int bucket_chunks(int n) { return (n + kBucketChunk - 1) / kBucketChunk; }
template <int Ec = 0>
void bucket(cudaStream_t s, const int* idx, int n, int E_, int* counts, int* offsets, int* scratch, int* order, int* pos_of, int* expert_of, int* tile_start = nullptr,
            int tile_rows = 1) {
  const int E = Ec ? Ec : E_;
  const int chunks = bucket_chunks(n);
  int* chunk_counts = scratch;
  int* chunk_offsets = scratch + size_t(chunks) * E;
  bucket_hist_k<Ec><<<chunks, kBucketChunk, E * sizeof(int), s>>>(idx, n, E, chunk_counts);
  bucket_scan_k<Ec><<<1, kMaxExperts, 0, s>>>(chunk_counts, chunks, E, chunk_offsets, counts, offsets, tile_start, tile_rows);
  bucket_place_k<Ec><<<chunks, kBucketChunk, 0, s>>>(idx, n, E, chunk_offsets, offsets, order, pos_of, expert_of);
}

}  // namespace v0
