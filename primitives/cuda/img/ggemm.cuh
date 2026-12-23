// A grouped GEMM over the experts of a block, one launch for all of them: C[rows of e, M] = X[rows of e, K] W_e[M, K]^T for every expert e, float32. The rows of the
// experts are consecutive (the sorted order of img/bucket.cuh, offsets[E + 1]); W [E, M, K] is the stack of the experts. M and K are the sizes of the model (template
// constants), so the loops over k and the tile counts are known to the compiler.
// The work is cut into tiles of BR rows of one expert by kGemmCols columns of C. Which tile belongs to which expert is found on the device, from the tile starts that
// bucket_scan_k wrote (tile_start[e] = the tiles of the experts before e): the grid is sized for the most tiles any split of the rows can make (a partial tile per
// expert), a block outside of the real tiles returns at once. The host never learns how many rows an expert got, so the experts need no synchronisation with it and no
// launch per expert. Every element of C is one thread's sum over k in a fixed order: the result is the same on every run.
// Two tiles, chosen by the mean rows per expert: 128 x 64 with 8 x 4 elements per thread, and 32 x 64 with 4 x 4 when the experts get few rows (a 128-row tile would
// compute mostly padding). k goes in steps of 16 through shared memory (two buffers, the next step is loaded into registers while the current is multiplied).
// Measured on a GTX 1080 against cuBLAS per expert, the whole pass of v0id-img-ref (min of alternating runs): 36 rows per expert (144 tokens) 50.1 ms against 50.1 (the
// large tile alone was 20% slower there: it computes padding), 144 rows (576 tokens) 95 against 120 ms, 288 rows (1152 tokens) 164 against 173 ms; from about 500 rows
// per expert (2304 tokens, 3600 tokens) the two are the same or cuBLAS is ahead, so the caller takes this kernel under 400 rows per expert. M % 4 == 0 and K % 4 == 0.
#pragma once
#include "img/common.cuh"

namespace v0 {

constexpr int kGemmCols = 64, kGemmK = 16, kGemmTC = 4;
constexpr int kGemmRowsBig = 128, kGemmRowsSmall = 32;       // the rows of a tile
constexpr int kGemmSmallBelow = 64;                          // the mean rows per expert under which the small tile is used

inline int gemm_tile_rows(double rows_per_expert) { return rows_per_expert < kGemmSmallBelow ? kGemmRowsSmall : kGemmRowsBig; }

// the tile that blockIdx.x of ggemm_k works on: the expert, its first row (absolute), the rows of the tile and the first column; false when the block has none
template <int BR>
__device__ __forceinline__ bool gemm_tile(const int* offsets, const int* tile_start, int E, int col_tiles, int& e, int& r0, int& nr, int& c0) {
  const int rt = blockIdx.x / col_tiles;
  c0 = (blockIdx.x % col_tiles) * kGemmCols;
  if (rt >= tile_start[E]) return false;
  int lo = 0, hi = E;                                  // the last expert with tile_start <= rt: experts without tiles share their start with the next one
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (tile_start[mid] <= rt) lo = mid;
    else hi = mid;
  }
  e = lo;
  r0 = offsets[e] + (rt - tile_start[e]) * BR;
  nr = min(BR, offsets[e + 1] - r0);
  return true;
}

template <int M, int K, int BR, int TR>
__global__ void __launch_bounds__((BR / TR) * (kGemmCols / kGemmTC)) ggemm_k(const float* W, const float* X, float* C, const int* offsets, const int* tile_start, int E) {
  static_assert(M % 4 == 0 && K % 4 == 0, "the GEMM reads and writes 16 bytes at a time");
  constexpr int BC = kGemmCols, BK = kGemmK, TC = kGemmTC;
  constexpr int TX = BC / TC, NT = (BR / TR) * TX, KV = BK / 4;            // KV: groups of four along k in a row of a tile
  constexpr int ALOAD = (BR * KV + NT - 1) / NT, BLOAD = (BC * KV + NT - 1) / NT;
  int e, r0, nr, c0;
  if (!gemm_tile<BR>(offsets, tile_start, E, (M + BC - 1) / BC, e, r0, nr, c0)) return;
  __shared__ float As[2][BK][BR + 4];
  __shared__ float Bs[2][BK][BC + 4];
  const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
  const float* We = W + size_t(e) * M * K;
  float acc[TR][TC], ra[ALOAD][4], rb[BLOAD][4];
#pragma unroll
  for (int i = 0; i < TR; ++i)
#pragma unroll
    for (int j = 0; j < TC; ++j) acc[i][j] = 0.f;
  auto load = [&](int k0) {                              // the rows of X (A) and of W (B) for k0 .. k0 + BK: zeros outside of the tile and of the matrix
#pragma unroll
    for (int l = 0; l < ALOAD; ++l) {
      const int idx = tid + l * NT, r = idx / KV, kk = (idx % KV) * 4;
      if (idx < BR * KV && r < nr && k0 + kk < K) ldv<float>(X + size_t(r0 + r) * K + k0 + kk, ra[l]);
      else ra[l][0] = ra[l][1] = ra[l][2] = ra[l][3] = 0.f;
    }
#pragma unroll
    for (int l = 0; l < BLOAD; ++l) {
      const int idx = tid + l * NT, c = idx / KV, kk = (idx % KV) * 4;
      if (idx < BC * KV && c0 + c < M && k0 + kk < K) ldv<float>(We + size_t(c0 + c) * K + k0 + kk, rb[l]);
      else rb[l][0] = rb[l][1] = rb[l][2] = rb[l][3] = 0.f;
    }
  };
  auto store = [&](int buf) {                            // transposed: a thread of the product reads a column of the tile along k
#pragma unroll
    for (int l = 0; l < ALOAD; ++l) {
      const int idx = tid + l * NT, r = idx / KV, kk = (idx % KV) * 4;
      if (idx < BR * KV)
#pragma unroll
        for (int q = 0; q < 4; ++q) As[buf][kk + q][r] = ra[l][q];
    }
#pragma unroll
    for (int l = 0; l < BLOAD; ++l) {
      const int idx = tid + l * NT, c = idx / KV, kk = (idx % KV) * 4;
      if (idx < BC * KV)
#pragma unroll
        for (int q = 0; q < 4; ++q) Bs[buf][kk + q][c] = rb[l][q];
    }
  };
  load(0);
  store(0);
  __syncthreads();
  int buf = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    if (k0 + BK < K) load(k0 + BK);
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a[TR], b[TC];
#pragma unroll
      for (int i = 0; i < TR; ++i) a[i] = As[buf][k][ty * TR + i];
#pragma unroll
      for (int j = 0; j < TC; ++j) b[j] = Bs[buf][k][tx * TC + j];
#pragma unroll
      for (int i = 0; i < TR; ++i)
#pragma unroll
        for (int j = 0; j < TC; ++j) acc[i][j] += a[i] * b[j];
    }
    if (k0 + BK < K) store(buf ^ 1);
    __syncthreads();
    buf ^= 1;
  }
#pragma unroll
  for (int i = 0; i < TR; ++i) {
    const int r = ty * TR + i, c = c0 + tx * TC;
    if (r < nr && c < M) stv<float>(C + size_t(r0 + r) * M + c, acc[i]);
  }
}

template <int M, int K, int BR, int TR>
void ggemm_launch(cudaStream_t s, const float* W, const float* X, float* C, const int* offsets, const int* tile_start, int E, int rows) {
  constexpr int col_tiles = (M + kGemmCols - 1) / kGemmCols;
  const int row_tiles = (rows + BR - 1) / BR + E;                          // the most any split of the rows can make: a partial tile for each expert
  ggemm_k<M, K, BR, TR><<<row_tiles * col_tiles, (BR / TR) * (kGemmCols / kGemmTC), 0, s>>>(W, X, C, offsets, tile_start, E);
}
// tile_rows: gemm_tile_rows of the same rows per expert as the tile starts were made with (bucket_scan_k).
template <int M, int K>
void ggemm(cudaStream_t s, const float* W, const float* X, float* C, const int* offsets, const int* tile_start, int E, int rows, int tile_rows) {
  if (tile_rows == kGemmRowsBig) ggemm_launch<M, K, kGemmRowsBig, 8>(s, W, X, C, offsets, tile_start, E, rows);
  else ggemm_launch<M, K, kGemmRowsSmall, 4>(s, W, X, C, offsets, tile_start, E, rows);
}

}  // namespace v0
