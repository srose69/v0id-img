// The experts of a block for the tokens of an iteration, from the choice of the router to the gated residual: sort the (token, slot) pairs by expert (bucket), gather the
// inputs [u (1 + a) + c | mem], the up GEMM, the activation, the down GEMM, the weighted sum and the gated residual (combine). The GEMMs are cuBLAS calls of the shapes of
// the model (the sizes are template constants in the instance of a model, see dynamik/cuda_img.py): per expert on its rows, or, when an expert gets fewer than
// ``padded_below`` rows on the mean, two batched GEMMs over the padded layout [experts, capacity]. The workspace (the sorted inputs, the activations, the index
// arrays) belongs to this file and grows to what a call needs. The counts of the rows of the experts go to the host (the shapes of the cuBLAS calls depend on them),
// except with the grouped GEMM, which finds its tiles on the device.
//   kind 1: SwiGLU, up [2h, D + Dr] = [gate; up and memory], kind 2: SwiMGLU, up [5h or 6h (with memory), D + Dr]; down [D, h]; a, c [E, D].
// Size template parameters: 0 takes the size from the argument (see img/modulate.cuh).
#pragma once
#include <cublas_v2.h>

#include <algorithm>
#include <type_traits>

#include "img/act.cuh"
#include "img/bucket.cuh"
#include "img/gather.cuh"
#include "img/fp4.cuh"
#include "img/ggemm.cuh"

namespace v0 {

inline cublasHandle_t blas() {
  static cublasHandle_t handle = [] { cublasHandle_t h; cublasCreate(&h); return h; }();
  return handle;
}
template <class T> struct BlasType;
template <> struct BlasType<float> { static constexpr cudaDataType_t value = CUDA_R_32F; };
template <> struct BlasType<__half> { static constexpr cudaDataType_t value = CUDA_R_16F; };

// C[N, M] = X[N, K] W[M, K]^T (row-major): the column-major product C^T = W X^T. Float accumulation for both types.
template <class T>
inline void gemm_nt(cudaStream_t s, int M, int N, int K, const T* W, const T* X, T* C) {
  const float one = 1.f, zero = 0.f;
  cublasSetStream(blas(), s);
  cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one, W, BlasType<T>::value, K, X, BlasType<T>::value, K, &zero, C, BlasType<T>::value, M, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT);
}
// the same for every expert of a batch: W [E, M, K], X [E, N, K], C [E, N, M]
template <class T>
inline void gemm_nt_batched(cudaStream_t s, int batch, int M, int N, int K, const T* W, const T* X, T* C) {
  const float one = 1.f, zero = 0.f;
  cublasSetStream(blas(), s);
  cublasGemmStridedBatchedEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one, W, BlasType<T>::value, K, (long long)M * K, X, BlasType<T>::value, K, (long long)N * K, &zero, C,
                             BlasType<T>::value, M, (long long)N * M, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

// The buffers of the kernels are made on demand and kept (a buffer that is too small is made again, larger). A framework that caches the memory of the card (PyTorch) may have all
// of it by then: the host gives ``oom_hook`` (``v0img_set_oom_hook``), which gives the cache back, and a buffer that cannot be made after that is a WorkspaceError, which the entry
// points of the library return as cudaErrorMemoryAllocation (2), not a null pointer that a kernel would write to.
using OomHook = void (*)();
inline OomHook& oom_hook() {
  static OomHook hook = nullptr;
  return hook;
}
struct WorkspaceError {
  size_t bytes;
};
struct Scratch {
  void* p = nullptr;
  size_t bytes = 0;
  void* get(size_t n) {
    if (n > bytes) {
      if (p) cudaFree(p);
      p = nullptr, bytes = 0;
      cudaError_t status = cudaMalloc(&p, n);
      if (status != cudaSuccess && oom_hook()) {
        cudaGetLastError();
        oom_hook()();
        status = cudaMalloc(&p, n);
      }
      if (status != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
        throw WorkspaceError{n};
      }
      bytes = n;
    }
    return p;
  }
};
struct RoutedWork {
  Scratch x, z, h, out, counts, offsets, tiles, scratch, order, pos_of, expert_of;
  Scratch xq, xs, hq, hs;                                                         // the activations quantized to int8 and their scales (W4A8)
  int host_counts[kMaxExperts];
};
inline RoutedWork& routed_work() {
  static RoutedWork w;
  return w;
}

// With fewer than ``grouped_below`` rows per expert on the mean (float, an instance with the sizes of a model) the GEMMs are the grouped GEMM of img/ggemm.cuh, one launch
// for all the experts, and the host never reads the counts of the rows, so nothing waits for it. Otherwise cuBLAS: per expert, or, under ``padded_below``, batched.
template <class T, int Nc = 0, int Dc = 0, int Hc = 0, int Ec = 0, int Kc = 0, int Rc = 0>
int routed_part(cudaStream_t s, const T* u, const T* mem, const int* idx, const float* wgt, T* y, T* z_out, const T* lm, const T* delta_r, const T* up, const T* down, const T* a,
                const T* c, int rows, int rpi, float padded_below, float grouped_below, int kind_, int D_, int H_, int E_, int K_, int Dr_, const Fp4Experts* fp4) {
  const int kind = Nc ? Nc : kind_, D = Dc ? Dc : D_, H = Hc ? Hc : H_, E = Ec ? Ec : E_, K = Kc ? Kc : K_, Dr = Rc ? Rc : Dr_;
  const int KX = D + Dr, Wd = kind == 1 ? 2 * H : (Dr ? 6 : 5) * H, n = rows * K;
  const bool nvfp4 = fp4 != nullptr && fp4->up.data != nullptr;                    // the weights are NVFP4 (up, down, mem are null then)
  constexpr bool can_group = std::is_same<T, float>::value && Nc && Dc && Hc;
  const bool group = !nvfp4 && can_group && double(n) / E < grouped_below;
  const int tile_rows = gemm_tile_rows(double(n) / E);
  RoutedWork& w = routed_work();
  int* counts = static_cast<int*>(w.counts.get(E * sizeof(int)));
  int* offsets = static_cast<int*>(w.offsets.get((E + 1) * sizeof(int)));
  int* tile_start = group ? static_cast<int*>(w.tiles.get((E + 1) * sizeof(int))) : nullptr;
  int* scratch = static_cast<int*>(w.scratch.get(size_t(2) * bucket_chunks(n) * E * sizeof(int)));
  int* order = static_cast<int*>(w.order.get(n * sizeof(int)));
  int* pos_of = static_cast<int*>(w.pos_of.get(n * sizeof(int)));
  int* expert_of = static_cast<int*>(w.expert_of.get(n * sizeof(int)));
  bucket<Ec>(s, idx, n, E, counts, offsets, scratch, order, pos_of, expert_of, tile_start, tile_rows);
  bool padded = false;
  int cap = 0;
  if (!group && !nvfp4) {
    cudaMemcpyAsync(w.host_counts, counts, E * sizeof(int), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    int most = 0;
    for (int e = 0; e < E; ++e) most = w.host_counts[e] > most ? w.host_counts[e] : most;
    padded = double(n) / E < padded_below;
    cap = padded ? (most + 7) / 8 * 8 : 0;
  }
  const size_t xr = padded ? size_t(E) * cap : size_t(n);
  T* x = static_cast<T*>(w.x.get(xr * KX * sizeof(T)));
  T* z = static_cast<T*>(w.z.get(xr * Wd * sizeof(T)));
  T* h = static_cast<T*>(w.h.get(xr * H * sizeof(T)));
  T* out = static_cast<T*>(w.out.get(xr * D * sizeof(T)));
  if (padded) cudaMemsetAsync(x, 0, xr * KX * sizeof(T), s);                      // the padding rows are zeros
  gather<T, Dc, Rc, Kc>(s, u, mem, a, c, order, expert_of, offsets, cap, x, n, D, Dr, K);
  auto activate = [&] {
    if (kind == 1) swiglu_act<T, Hc>(s, z, Wd, H, int(xr), h);
    else swimglu_act<T, Hc>(s, z, Wd, H, int(xr), h, Dr > 0);
  };
  int bad = 0;
  if (nvfp4) {                                                          // the GEMMs of NVFP4EffMA: one launch per matrix for all the experts, the rows of an expert from offsets
    const Fp4Act<T> xa = fp4_activation<T>(s, x, n, KX, fp4->act, w.xq, w.xs);
    bad |= fp4_grouped<T>(s, E, kind == 1 ? 2 * H : 5 * H, D, n, fp4->up, xa, 0, z, Wd, 0.f, offsets);
    if (Dr > 0) bad |= fp4_grouped<T>(s, E, H, Dr, n, fp4->mem, xa, D, z + (kind == 1 ? H : 5 * H), Wd, kind == 1 ? 1.f : 0.f, offsets);   // the memory: into the up half, or the E term
    activate();
    const Fp4Act<T> ha = fp4_activation<T>(s, h, n, H, fp4->act, w.hq, w.hs);
    bad |= fp4_grouped<T>(s, E, D, H, n, fp4->down, ha, 0, out, D, 0.f, offsets);
  } else if (group) {
    if constexpr (can_group) {
      constexpr int Wc = Nc == 1 ? 2 * Hc : (Rc ? 6 : 5) * Hc;
      ggemm<Wc, Dc + Rc>(s, up, x, z, offsets, tile_start, E, n, tile_rows);
      activate();
      ggemm<Dc, Hc>(s, down, h, out, offsets, tile_start, E, n, tile_rows);
    }
  } else if (padded) {
    gemm_nt_batched<T>(s, E, Wd, cap, KX, up, x, z);
    activate();
    gemm_nt_batched<T>(s, E, D, cap, H, down, h, out);
  } else {
    int start = 0;
    for (int e = 0; e < E; ++e) {
      const int rows_e = w.host_counts[e];
      if (rows_e) gemm_nt<T>(s, Wd, rows_e, KX, up + size_t(e) * Wd * KX, x + size_t(start) * KX, z + size_t(start) * Wd);
      start += rows_e;
    }
    activate();
    start = 0;
    for (int e = 0; e < E; ++e) {
      const int rows_e = w.host_counts[e];
      if (rows_e) gemm_nt<T>(s, D, rows_e, H, down + size_t(e) * D * H, h + size_t(start) * H, out + size_t(start) * D);
      start += rows_e;
    }
  }
  combine<T, Dc, Kc>(s, out, pos_of, expert_of, offsets, cap, wgt, y, z_out, lm, delta_r, rows, D, K, rpi);
  const int launched = int(cudaGetLastError());
  return bad ? 2000 + bad : launched;                                   // 2000 + the status of NVFP4EffMA (1 invalid value, 2 not supported, 3 CUDA error)
}

// The experts for ``rows`` tokens, in pieces of the tokens whose (token, slot) pairs, with their inputs and outputs, take about ``chunk_mb`` of memory: the buffers of a call
// (x, z, h, out, the int8 copies) grow with the pairs, so a 2K picture would need a few hundred MB for each. The tokens are independent, so the pieces give what one call
// gives. A piece is a number of tokens, whole items of the batch when there are several (the modulation is per item, lm [B, 3, D]).
template <class T, int Nc = 0, int Dc = 0, int Hc = 0, int Ec = 0, int Kc = 0, int Rc = 0>
int routed(cudaStream_t s, const T* u, const T* mem, const int* idx, const float* wgt, T* y, T* z_out, const T* lm, const T* delta_r, const T* up, const T* down, const T* a,
           const T* c, int rows, int rpi, float padded_below, float grouped_below, int kind_, int D_, int H_, int E_, int K_, int Dr_, const Fp4Experts* fp4 = nullptr,
           float chunk_mb = 0.f) {
  const int D = Dc ? Dc : D_, K = Kc ? Kc : K_, Dr = Rc ? Rc : Dr_;
  int piece = rows;
  if (chunk_mb > 0.f) {
    const double pair_bytes = double(D + Dr + D) * sizeof(T);                      // an input row of the experts, [u | mem], and an output row
    piece = int(std::max(1.0, double(chunk_mb) * 1048576.0 / pair_bytes / K));
    if (rows > rpi) piece = std::max(rpi, piece / rpi * rpi);                       // several items: whole ones
  }
  if (piece >= rows) {
    return routed_part<T, Nc, Dc, Hc, Ec, Kc, Rc>(s, u, mem, idx, wgt, y, z_out, lm, delta_r, up, down, a, c, rows, rpi, padded_below, grouped_below, kind_, D_, H_, E_, K_, Dr_,
                                                  fp4);
  }
  int status = 0;
  for (int r0 = 0; r0 < rows; r0 += piece) {
    const int n = std::min(piece, rows - r0);
    status |= routed_part<T, Nc, Dc, Hc, Ec, Kc, Rc>(s, u + size_t(r0) * D, mem ? mem + size_t(r0) * Dr : nullptr, idx + size_t(r0) * K, wgt + size_t(r0) * K,
                                                     y + size_t(r0) * D, z_out ? z_out + size_t(r0) * D : nullptr, lm + size_t(r0 / rpi) * 3 * D, delta_r, up, down, a, c, n,
                                                     rpi, padded_below, grouped_below, kind_, D_, H_, E_, K_, Dr_, fp4);
  }
  return status;
}

}  // namespace v0
