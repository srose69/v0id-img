// A block of v0id-img from the first depthwise convolution to the last, in one call: DW in -> the shared expert -> the iterations of the inner loop (the modulation, the
// read of the text bank and of the visual bank, the router, the experts, the SSM state) -> DW out. The attention, which opens a block, and the read of the per-layer
// embedding, which closes it, are done by the caller. The residual is plain (the state [B, N, D], every sublayer adds its gated branch to it), static (the state
// [B, N, S, D], mixed by constants that the caller computed: ``res_pre``, ``res_post``, ``res_mix`` per sublayer) or mhc (the same state, the mappings made from it
// before every sublayer: ``mhc_w``, ``mhc_alpha``, ``mhc_bias``).
// Everything the call needs is in BlockArgs, a plain struct that model/kernels.py mirrors: the weights are set once, the state and the modulation at every call.
// The sizes of the block are template parameters (0: from the argument, see img/modulate.cuh): kind (1 SwiGLU, 2 SwiMGLU), D, h of the experts, h of the shared expert
// (0: none), the experts E, the chosen K and min_new, the width of the memory the experts read (0: none) of which the text bank gives the first ``mt`` columns and the
// visual bank the last ``mv`` (its rows are ``dv`` wide), the rank and the state of the SSM (0: none), the dilation, the streams (0: plain), mhc (1: dynamic mappings).
#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>

#include "img/dw.cuh"
#include "img/memory.cuh"
#include "img/modulate.cuh"
#include "img/route.cuh"
#include "img/routed.cuh"
#include "img/ssm.cuh"
#include "img/vmemory.cuh"

namespace v0 {

constexpr int kMaxIterations = 16;

struct BlockArgs {
  void* y;                                   // the state [B, H, W, D] (plain) or [B, H, W, S, D] (static); written in place
  int B, H, W;
  const void* sets;                          // the modulation of the pass [sets, B, 3, D]
  const void* delta;                         // the deltas of the block [sets, 3, D]
  int slot_dw, slot_sh, slot_loop0, slot_last, max_loops;
  int loops;                                 // the iterations of this call
  const void* loop_mod[kMaxIterations];      // [B, 3, D] of every iteration
  const float* loop_temb[kMaxIterations];    // [B, D] float of every iteration
  const float* loop_rot[kMaxIterations];     // [B, D / 2, 2] float of every iteration: cos, sin of the angle by which the router turns every pair of channels
  const void* dw_in; const void* dw_out;     // the taps [9, D]
  const void* sh_up; const void* sh_down;    // the shared expert [rows, D], [D, h]
  const float* router_w;                     // [iterations, 3 D, E]
  const float* router_bias;                  // [iterations, E rounded up to 4]
  int iterations;
  const void* up; const void* down; const void* off_a; const void* off_c;           // the experts, see img/routed.cuh
  const void* ssm_down; const void* ssm_up; const void* ssm_b; const void* ssm_c; const void* ssm_du; const void* ssm_dt; const void* ssm_db;
  const float* ssm_A;
  const float* ssm_scale;                    // [D] float: the read of the state enters the residual as gate * scale * read
  const float* time_proj;                   // the time projection of the reader of the bank [D, D]
  const float* mem_k;                        // the candidates of the bank [B, C, D] float, [B, C, d_r], valid [B, C], bias [B, C] float; C a multiple of 16, 0: none
  const void* mem_v; const unsigned char* mem_valid; const float* mem_bias;
  int mem_c, mem_topk;
  const void* vq_w; const void* vt_w; const void* vv_w;                             // the reader of the visual bank: the query [dv, D], the time [dv, D], the value [mv, dv]
  const void* v_table; const int* v_slots; const float* v_inv; const float* v_bias; const unsigned char* v_valid;   // the table [R, dv] of the bank, the slots of every token [B N, C],
                                             // the 1 / rms of every row of the table [R], the bias and the validity of the candidates [B N, C]
  int v_c, v_topk;                           // C a multiple of 16
  const void* mhc_w; const float* mhc_alpha; const float* mhc_bias;                 // mhc: [sets, S (S + 2), S D] in T, [sets, 3], [sets, S (S + 2)]
  int sinkhorn; float mhc_eps;
  const float* res_pre; const float* res_post; const float* res_mix;               // static: [sets, S], [sets, S], [sets, S, S]
  Fp4Experts fp4;                            // the experts in NVFP4 (img/fp4.cuh): when fp4.up.data is set, ``up``, ``down`` are not read
  Fp4Mat fp4_sh_up, fp4_sh_down;             // the shared expert in NVFP4: when fp4_sh_up.data is set, sh_up and sh_down are not read
  float eps, padded_below;
  float grouped_below;                       // the experts take the grouped GEMM of img/ggemm.cuh under this many rows per expert (img/routed.cuh)
  float routed_chunk_mb;                     // the experts run on pieces of the tokens whose buffers take about this many MB (0: all at once)
};

// ---------------------------------------------------------------------------------------------------------------------------------- small kernels
template <class A, class B>
__global__ void cast_k(const A* x, B* out, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) out[i] = B(float(x[i]));
}
template <class A, class B>
inline void cast(cudaStream_t s, const A* x, B* out, size_t n) { cast_k<A, B><<<blocks_for(n), kThreads, 0, s>>>(x, out, n); }

// The read of the SSM state, normalised to unit rms over the tokens and the width of every item (in place), and scaled[row] = scale * x, what it adds to the residual.
// Three launches, all in a fixed order of summation (no atomics): the sum of squares of every row, the sum of the rows of an item, the scaling.
template <class T>
__global__ void row_squares_k(const T* x, float* sums, int D, size_t rows) {            // one warp per row
  const size_t row = size_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float squares = 0.f;
  for (int j = lane; j < D; j += 32) squares += float(x[row * D + j]) * float(x[row * D + j]);
  squares = warp_sum(squares);
  if (lane == 0) sums[row] = squares;
}
__global__ void item_inv_rms_k(const float* sums, float* inv, int N, int D) {           // one block of 256 threads per item
  __shared__ float red[32];
  float total = 0.f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) total += sums[size_t(blockIdx.x) * N + i];
  total = block_sum(total, red);
  if (threadIdx.x == 0) inv[blockIdx.x] = rsqrtf(total / (float(N) * D) + 1e-30f);
}
template <class T>
__global__ void scale_read_k(T* x, T* scaled, const float* scale, const float* inv, int D, int N, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D; i += size_t(gridDim.x) * blockDim.x) {
    const float v = float(x[i]) * inv[(i / D) / N];
    x[i] = T(v);
    scaled[i] = T(scale[i % D] * v);
  }
}

// out[row, 2p], out[row, 2p + 1] = the pair (x[row, 2p], x[row, 2p + 1]) turned by the angle of its pair p at the item of the row: cs[b, p] = (cos, sin). To float.
template <class T>
__global__ void spin_k(const T* x, const float* cs, float* out, int D, int N, size_t rows) {
  const size_t pairs = rows * (D / 2);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / (D / 2);
    const int p = int(i % (D / 2));
    const float* angle = cs + ((row / N) * (D / 2) + p) * 2;
    const float even = float(x[row * D + 2 * p]), odd = float(x[row * D + 2 * p + 1]);
    out[row * D + 2 * p] = angle[0] * even - angle[1] * odd;
    out[row * D + 2 * p + 1] = angle[1] * even + angle[0] * odd;
  }
}

// y[row] += (m[b, 2] + delta[2]) * branch[row]
template <class T>
__global__ void gated_add_k(T* y, const T* branch, const T* m, const T* delta, int D, int rpi, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / D;
    const int j = int(i % D);
    const float gate = float(m[(row / rpi) * 3 * D + 2 * D + j]) + float(delta[2 * D + j]);
    y[i] = T(float(y[i]) + gate * float(branch[i]));
  }
}
// the residual with streams (static and mhc): the input of a sublayer sum_s pre_s x_s, and the merge x'_o = sum_i mix[i][o] x_i + post_o branch. The mappings of a row
// are at pre + row * pre_stride (and the same for post and mix): the constants of a static sublayer have stride 0, the mappings of mhc (mhc_maps_k) one set per row.
template <class T>
__global__ void streams_mix_k(const T* x, const float* pre, int pre_stride, T* out, int S, int D, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / D;
    const int j = int(i % D);
    const float* p = pre + row * pre_stride;
    float acc = 0.f;
    for (int t = 0; t < S; ++t) acc += p[t] * float(x[(row * S + t) * D + j]);
    out[i] = T(acc);
  }
}
template <class T>
__global__ void streams_merge_k(T* x, const T* branch, const float* post, int post_stride, const float* mix, int mix_stride, int S, int D, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * D; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / D;
    const int j = int(i % D);
    const float* po = post + row * post_stride;
    const float* mx = mix + row * mix_stride;
    float v[16], b = float(branch[i]);
    for (int t = 0; t < S; ++t) v[t] = float(x[(row * S + t) * D + j]);
    for (int o = 0; o < S; ++o) {
      float acc = po[o] * b;
      for (int t = 0; t < S; ++t) acc += mx[t * S + o] * v[t];
      x[(row * S + o) * D + j] = T(acc);
    }
  }
}
// The mappings of the dynamic mhc (ManifoldHyperConnection.mappings) of every row of the state x [rows, S, D]: dyn [rows, S (S + 2)] is the projection of the flattened
// streams (a GEMM, without the normalisation, which is a factor of the row: inv = 1 / rms of the S D values). pre = sigmoid(alpha_0 dyn inv + b), post = 2 sigmoid(...),
// and the S x S matrix goes through the stabilised Sinkhorn normalisation (softmax of the rows, then columns and rows alternately, `iters` rounds). A block is a row: all
// threads sum the squares, thread 0 does the small rest. S <= 16.
template <class T>
__global__ void mhc_maps_k(const T* x, const float* dyn, const float* alpha, const float* bias, float* pre, float* post, float* mix, int S, int D, int iters, float eps) {
  __shared__ float red[32];
  const int row = blockIdx.x, width = S * D, n = S * (S + 2);
  float ss = 0.f;
  for (int j = threadIdx.x; j < width; j += blockDim.x) { const float v = float(x[size_t(row) * width + j]); ss += v * v; }
  const float inv = rsqrtf(block_sum(ss, red) / width + eps);
  if (threadIdx.x != 0) return;
  const float* d = dyn + size_t(row) * n;
  for (int t = 0; t < S; ++t) {
    pre[size_t(row) * S + t] = sigmoidf_(alpha[0] * d[t] * inv + bias[t]);
    post[size_t(row) * S + t] = 2.f * sigmoidf_(alpha[1] * d[S + t] * inv + bias[S + t]);
  }
  float m[256];
  for (int i = 0; i < S; ++i) {
    float top = -INFINITY, sum = 0.f;
    for (int t = 0; t < S; ++t) { m[i * S + t] = alpha[2] * d[2 * S + i * S + t] * inv + bias[2 * S + i * S + t]; top = fmaxf(top, m[i * S + t]); }
    for (int t = 0; t < S; ++t) { m[i * S + t] = expf(m[i * S + t] - top); sum += m[i * S + t]; }
    for (int t = 0; t < S; ++t) m[i * S + t] = m[i * S + t] / sum + 1e-6f;
  }
  for (int round = 0; round < iters; ++round) {
    if (round > 0)
      for (int i = 0; i < S; ++i) {
        float sum = 0.f;
        for (int t = 0; t < S; ++t) sum += m[i * S + t];
        for (int t = 0; t < S; ++t) m[i * S + t] /= sum + 1e-6f;
      }
    for (int t = 0; t < S; ++t) {
      float sum = 0.f;
      for (int i = 0; i < S; ++i) sum += m[i * S + t];
      for (int i = 0; i < S; ++i) m[i * S + t] /= sum + 1e-6f;
    }
  }
  for (int i = 0; i < S * S; ++i) mix[size_t(row) * S * S + i] = m[i];
}
// q[row] = rms(u[row]) + t[b]   (float)
template <class T>
__global__ void rms_add_k(const T* u, const float* t, float* q, int D, int rpi, float eps) {
  __shared__ float red[32];
  const int row = blockIdx.x;
  float ss = 0.f;
  for (int j = threadIdx.x; j < D; j += blockDim.x) { const float v = float(u[size_t(row) * D + j]); ss += v * v; }
  const float inv = rsqrtf(block_sum(ss, red) / D + eps);
  for (int j = threadIdx.x; j < D; j += blockDim.x) q[size_t(row) * D + j] = float(u[size_t(row) * D + j]) * inv + t[size_t(row / rpi) * D + j];
}
// out[row] = u[row] / rms(u[row])   (the RMSNorm without a weight, in T)
template <class T>
__global__ void rms_k(const T* u, T* out, int D, float eps) {
  constexpr int W = VecOf<T>::W;
  __shared__ float red[32];
  const int row = blockIdx.x;
  float ss = 0.f, v[W];
  for (int g = threadIdx.x; g < D / W; g += blockDim.x) {
    ldv<T>(u + size_t(row) * D + g * W, v);
#pragma unroll
    for (int i = 0; i < W; ++i) ss += v[i] * v[i];
  }
  const float inv = rsqrtf(block_sum(ss, red) / D + eps);
  for (int g = threadIdx.x; g < D / W; g += blockDim.x) {
    ldv<T>(u + size_t(row) * D + g * W, v);
#pragma unroll
    for (int i = 0; i < W; ++i) v[i] *= inv;
    stv<T>(out + size_t(row) * D + g * W, v);
  }
}
// x[row, j] += t[row / rpi, j]
template <class T>
__global__ void add_item_rows_k(T* x, const T* t, int cols, int rpi, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * cols; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / cols;
    x[i] = T(float(x[i]) + float(t[(row / rpi) * cols + i % cols]));
  }
}
// x[row, j] += t[b, j] for j < cols (x has ld columns)
__global__ void add_rows_k(float* x, const float* t, int ld, int cols, int rpi, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * cols; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / cols;
    const int j = int(i % cols);
    x[row * ld + j] += t[(row / rpi) * cols + j];
  }
}
// x[row, j] += t[b, j] + bias[j]
template <class T>
__global__ void add_bias_rows_k(T* x, const T* t, const T* bias, int cols, int rpi, size_t rows) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * cols; i += size_t(gridDim.x) * blockDim.x) {
    const size_t row = i / cols;
    const int j = int(i % cols);
    x[i] = T(float(x[i]) + float(t[(row / rpi) * cols + j]) + float(bias[j]));
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------- GEMMs
// C[N, M] (ldc) = alpha X[N, K] W[M, K]^T + beta C, the types of W and X TA, of C TC
template <class TA, class TC>
inline void gemm_nt_ex(cudaStream_t s, int M, int N, int K, const TA* W, const TA* X, TC* C, int ldc, float alpha = 1.f, float beta = 0.f) {
  cublasSetStream(blas(), s);
  cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, BlasType<TA>::value, K, X, BlasType<TA>::value, K, &beta, C, BlasType<TC>::value, ldc, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT);
}
// float: C[N, M] (ldc) = X[N, K] W[K, M] (ldw) + beta C, W row-major [K, M]
inline void gemm_nn_f32(cudaStream_t s, int M, int N, int K, const float* W, int ldw, const float* X, float* C, int ldc, float beta) {
  const float one = 1.f;
  cublasSetStream(blas(), s);
  cublasGemmEx(blas(), CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, W, CUDA_R_32F, ldw, X, CUDA_R_32F, K, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}
// per item b: C[b][N, M] = alpha X[b][N, K] W[b][M, K]^T, all float
inline void gemm_nt_batched_f32(cudaStream_t s, int batch, int M, int N, int K, const float* W, const float* X, float* C, float alpha) {
  const float zero = 0.f;
  cublasSetStream(blas(), s);
  cublasGemmStridedBatchedEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, CUDA_R_32F, K, (long long)M * K, X, CUDA_R_32F, K, (long long)N * K, &zero, C, CUDA_R_32F, M,
                             (long long)N * M, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

struct BodyWork {
  Scratch u, branch, mix, sh_z, sh_h, sh_o, ufloat, logits, idx, wgt, z, read, p, pre, tb_ssm, temb_t, bv, cv, state, ssm_out, read_w, read_sums, mem, q, tb_mem, scores, tb_router, read_float;
  Scratch vx, vq, vtt, vtq, vscores, vmixed;                                              // the read of the visual bank
  Scratch mhc_dyn, mhc_pre, mhc_post, mhc_mix;                                            // the mappings of the dynamic mhc
  Scratch xq, xs, hq, hs;                                                                 // the activations of the shared expert quantized to int8 and their scales (W4A8)
};
inline BodyWork& body_work() {
  static BodyWork w;
  return w;
}

// ---------------------------------------------------------------------------------------------------------------------------------- the block
template <class T, int Kd = 0, int Dc = 0, int Hc = 0, int Sc = 0, int Ec = 0, int Kc = 0, int Mc = 0, int Rc = 0, int Qc = 0, int Vc = 0, int Uc = 0, int Pc = 0, int Nc = 0,
          int Ic = 0, int Tc = 0, int Xc = 0>
int body(cudaStream_t s, const BlockArgs* args, int kind_, int D_, int H_, int Hs_, int E_, int K_, int min_new_, int mem_, int mt_, int dv_, int mv_, int rho_, int n_, int dil_,
         int streams_, int mhc_) {
  const BlockArgs& a = *args;
  const int kind = Kd ? Kd : kind_, D = Dc ? Dc : D_, H = Hc ? Hc : H_, Hs = Sc ? Sc : Hs_, E = Ec ? Ec : E_, K = Kc ? Kc : K_, min_new = Mc ? Mc : min_new_;
  const int mem_w = Rc ? Rc : mem_, mem_t = Qc ? Qc : mt_, dv = Vc ? Vc : dv_, mem_v = Uc ? Uc : mv_;
  const int rho = Pc ? Pc : rho_, state_n = Nc ? Nc : n_, dil = Ic ? Ic : dil_, S = Tc ? Tc : streams_;
  const bool mhc = Xc ? Xc : mhc_;
  const int B = a.B, N = a.H * a.W, E4 = (E + 3) / 4 * 4;
  const size_t rows = size_t(B) * N;
  BodyWork& w = body_work();
  int failed = 0;                                                                              // the first failing GEMM of NVFP4EffMA or launch of the experts
  T* y = static_cast<T*>(a.y);
  const T* sets = static_cast<const T*>(a.sets);
  const T* delta = static_cast<const T*>(a.delta);
  const size_t set_size = size_t(B) * 3 * D;
  T* u = static_cast<T*>(w.u.get(rows * D * sizeof(T)));
  T* branch = nullptr;

  // The mappings of the sublayer that is open: the constants of a static one, or those that mhc_maps_k made from the state before the sublayer (the state is not touched
  // until finish: the sublayer adds its branch to zeros).
  const float *cur_pre = nullptr, *cur_post = nullptr, *cur_mix = nullptr;
  int st_pre = 0, st_post = 0, st_mix = 0;
  auto enter = [&](int slot, const T* m) {                                                   // the input of a sublayer: the residual reads the state, then the modulation
    if (S == 0) {
      modulate<T, Dc>(s, y, m, delta + size_t(slot) * 3 * D, u, int(rows), D, N, a.eps);
    } else {
      if (mhc) {
        const int nm = S * (S + 2);
        float* dyn = static_cast<float*>(w.mhc_dyn.get(rows * nm * sizeof(float)));
        float* pre = static_cast<float*>(w.mhc_pre.get(rows * S * sizeof(float)));
        float* post = static_cast<float*>(w.mhc_post.get(rows * S * sizeof(float)));
        float* mix = static_cast<float*>(w.mhc_mix.get(rows * S * S * sizeof(float)));
        gemm_nt_ex<T, float>(s, nm, int(rows), S * D, static_cast<const T*>(a.mhc_w) + size_t(slot) * nm * S * D, y, dyn, nm);
        mhc_maps_k<T><<<int(rows), 256, 0, s>>>(y, dyn, a.mhc_alpha + slot * 3, a.mhc_bias + size_t(slot) * nm, pre, post, mix, S, D, a.sinkhorn, a.mhc_eps);
        cur_pre = pre, cur_post = post, cur_mix = mix, st_pre = S, st_post = S, st_mix = S * S;
      } else {
        cur_pre = a.res_pre + size_t(slot) * S, cur_post = a.res_post + size_t(slot) * S, cur_mix = a.res_mix + size_t(slot) * S * S;
      }
      T* mixed = static_cast<T*>(w.mix.get(rows * D * sizeof(T)));
      streams_mix_k<T><<<blocks_for(rows * D), kThreads, 0, s>>>(y, cur_pre, st_pre, mixed, S, D, rows);
      modulate<T, Dc>(s, mixed, m, delta + size_t(slot) * 3 * D, u, int(rows), D, N, a.eps);
    }
  };
  auto target = [&]() -> T* {                                                                // where a sublayer adds its branch: the state itself, or zeros to be mixed in
    if (S == 0) return y;
    branch = static_cast<T*>(w.branch.get(rows * D * sizeof(T)));
    cudaMemsetAsync(branch, 0, rows * D * sizeof(T), s);
    return branch;
  };
  auto finish = [&](int slot, T* t) {
    if (S) streams_merge_k<T><<<blocks_for(rows * D), kThreads, 0, s>>>(y, t, cur_post, st_post, cur_mix, st_mix, S, D, rows);
  };
  auto convolve = [&](int slot, const void* taps) {
    T* t = target();
    dw_gate<T, Dc, Ic>(s, t, u, static_cast<const T*>(taps), sets + size_t(slot) * set_size, delta + size_t(slot) * 3 * D, B, a.H, a.W, D, dil);
    finish(slot, t);
  };

  // ---- the first depthwise convolution
  enter(a.slot_dw, sets + size_t(a.slot_dw) * set_size);
  convolve(a.slot_dw, a.dw_in);

  // ---- the shared expert
  if (Hs > 0) {
    const int Wsh = kind == 1 ? 2 * Hs : 5 * Hs;
    enter(a.slot_sh, sets + size_t(a.slot_sh) * set_size);
    T* z = static_cast<T*>(w.sh_z.get(rows * Wsh * sizeof(T)));
    T* h = static_cast<T*>(w.sh_h.get(rows * Hs * sizeof(T)));
    T* o = static_cast<T*>(w.sh_o.get(rows * D * sizeof(T)));
    const bool nvfp4 = a.fp4_sh_up.data != nullptr;                                           // the shared expert in NVFP4 (img/fp4.cuh)
    if (nvfp4) failed |= fp4_linear<T>(s, Wsh, D, int(rows), a.fp4_sh_up, fp4_activation<T>(s, u, int(rows), D, a.fp4.act, w.xq, w.xs), z, Wsh);
    else gemm_nt_ex<T, T>(s, Wsh, int(rows), D, static_cast<const T*>(a.sh_up), u, z, Wsh);
    if (kind == 1) swiglu_act<T, Sc>(s, z, Wsh, Hs, int(rows), h);
    else swimglu_act<T, Sc>(s, z, Wsh, Hs, int(rows), h, 0);
    if (nvfp4) failed |= fp4_linear<T>(s, D, Hs, int(rows), a.fp4_sh_down, fp4_activation<T>(s, h, int(rows), Hs, a.fp4.act, w.hq, w.hs), o, D);
    else gemm_nt_ex<T, T>(s, D, int(rows), Hs, static_cast<const T*>(a.sh_down), h, o, D);
    T* t = target();
    gated_add_k<T><<<blocks_for(rows * D), kThreads, 0, s>>>(t, o, sets + size_t(a.slot_sh) * set_size, delta + size_t(a.slot_sh) * 3 * D, D, N, rows);
    finish(a.slot_sh, t);
  }

  // ---- the inner loop
  int* idx = static_cast<int*>(w.idx.get(rows * K * sizeof(int) * 2));
  int* prev = idx + rows * K;                                                                  // the experts of the previous iteration
  float* wgt = static_cast<float*>(w.wgt.get(rows * K * sizeof(float)));
  float* logits = static_cast<float*>(w.logits.get(rows * E4 * sizeof(float)));
  float* ufloat = static_cast<float*>(w.ufloat.get(rows * D * sizeof(float)));                 // the input of the router: the tokens turned by the rotation of the time
  float* state = rho ? static_cast<float*>(w.state.get(rows * rho * state_n * sizeof(float))) : nullptr;
  for (int r = 1; r <= a.loops; ++r) {
    const int slot = a.slot_loop0 + std::min(r, a.max_loops) - 1;
    const T* lm = static_cast<const T*>(a.loop_mod[r - 1]);
    const float* temb = a.loop_temb[r - 1];
    const bool need_z = rho > 0 && r < a.loops;
    enter(slot, lm);
    // what the experts read: the text bank in the first mt columns of mem, the visual bank in the last mv
    T* mem = nullptr;
    if (mem_w > 0) {
      mem = static_cast<T*>(w.mem.get(rows * mem_w * sizeof(T)));
      if (mem_t > 0) {
        if (a.mem_c == 0) {
          cudaMemset2DAsync(mem, mem_w * sizeof(T), 0, mem_t * sizeof(T), rows, s);
        } else {
          float* tb = static_cast<float*>(w.tb_mem.get(size_t(B) * D * sizeof(float)));
          float* q = static_cast<float*>(w.q.get(rows * D * sizeof(float)));
          float* scores = static_cast<float*>(w.scores.get(rows * a.mem_c * sizeof(float)));
          gemm_nt_ex<float, float>(s, D, B, D, a.time_proj, temb, tb, D);
          rms_add_k<T><<<int(rows), row_threads(D), 0, s>>>(u, tb, q, D, N, 1e-6f);
          gemm_nt_batched_f32(s, B, a.mem_c, N, D, a.mem_k, q, scores, 1.f / std::sqrt(float(D)));
          memory_read<T, Qc>(s, scores, a.mem_bias, a.mem_valid, static_cast<const T*>(a.mem_v), mem, int(rows), a.mem_c, mem_t, a.mem_topk, N, nullptr, mem_w);
        }
      }
      if (mem_v > 0) {                                                                         // q = W_q rms(u) + W_t temb, a token's candidates are its own items
        T* xn = static_cast<T*>(w.vx.get(rows * D * sizeof(T)));
        T* q = static_cast<T*>(w.vq.get(rows * dv * sizeof(T)));
        T* tt = static_cast<T*>(w.vtt.get(size_t(B) * D * sizeof(T)));
        T* tq = static_cast<T*>(w.vtq.get(size_t(B) * dv * sizeof(T)));
        float* scores = static_cast<float*>(w.vscores.get(rows * a.v_c * sizeof(float)));
        T* mixed = static_cast<T*>(w.vmixed.get(rows * dv * sizeof(T)));
        rms_k<T><<<int(rows), row_threads(D / VecOf<T>::W), 0, s>>>(u, xn, D, 1e-6f);
        gemm_nt_ex<T, T>(s, dv, int(rows), D, static_cast<const T*>(a.vq_w), xn, q, dv);
        cast<float, T>(s, temb, tt, size_t(B) * D);
        gemm_nt_ex<T, T>(s, dv, B, D, static_cast<const T*>(a.vt_w), tt, tq, dv);
        add_item_rows_k<T><<<blocks_for(rows * dv), kThreads, 0, s>>>(q, tq, dv, N, rows);
        vscores<T, Vc>(s, q, static_cast<const T*>(a.v_table), a.v_slots, a.v_inv, scores, int(rows), dv, a.v_c);
        memory_read<T, Vc>(s, scores, a.v_bias, a.v_valid, static_cast<const T*>(a.v_table), mixed, int(rows), a.v_c, dv, a.v_topk, 1, nullptr, 0, a.v_slots);
        gemm_nt_ex<T, T>(s, mem_v, int(rows), dv, static_cast<const T*>(a.vv_w), mixed, mem + mem_t, mem_w);
      }
    }
    // the router
    const int slot_r = std::min(r, a.iterations) - 1;
    const float* rw = a.router_w + size_t(slot_r) * 2 * D * E;
    spin_k<T><<<blocks_for(rows * (D / 2)), kThreads, 0, s>>>(u, a.loop_rot[r - 1], ufloat, D, N, rows);
    gemm_nn_f32(s, E, int(rows), D, rw, E, ufloat, logits, E4, 0.f);
    if (r > 1 && rho > 0) {
      float* rf = static_cast<float*>(w.read_float.get(rows * D * sizeof(float)));
      spin_k<T><<<blocks_for(rows * (D / 2)), kThreads, 0, s>>>(static_cast<const T*>(w.read.get(rows * D * sizeof(T))), a.loop_rot[r - 1], rf, D, N, rows);
      gemm_nn_f32(s, E, int(rows), D, rw + size_t(D) * E, E, rf, logits, E4, 1.f);
    }
    route<Ec, Kc, Mc>(s, logits, E4, a.router_bias + size_t(slot_r) * E4, r == 1 ? nullptr : prev, idx, wgt, int(rows), E, K, min_new);
    // the experts and the gated residual
    T* z = need_z ? static_cast<T*>(w.z.get(rows * D * sizeof(T))) : nullptr;
    T* t = target();
    if (r > 1 && rho > 0)                                                                      // the read of the state of the previous iteration goes into the residual too
      gated_add_k<T><<<blocks_for(rows * D), kThreads, 0, s>>>(t, static_cast<const T*>(w.read_w.get(rows * D * sizeof(T))), lm, delta + size_t(slot) * 3 * D, D, N, rows);
    failed |= routed<T, Kd, Dc, Hc, Ec, Kc, Rc>(s, u, mem, idx, wgt, t, z, lm, delta + size_t(slot) * 3 * D, static_cast<const T*>(a.up), static_cast<const T*>(a.down),
                                                static_cast<const T*>(a.off_a), static_cast<const T*>(a.off_c), int(rows), N, a.padded_below, a.grouped_below, kind, D, H, E,
                                                K, mem_w, &a.fp4, a.routed_chunk_mb);
    finish(slot, t);
    // the SSM state: written with the result of the iteration, read by the router of the next
    if (need_z) {
      T* p = static_cast<T*>(w.p.get(rows * rho * sizeof(T)));
      T* pre = static_cast<T*>(w.pre.get(rows * rho * sizeof(T)));
      T* tbs = static_cast<T*>(w.tb_ssm.get(size_t(B) * rho * sizeof(T)));
      T* tt = static_cast<T*>(w.temb_t.get(size_t(B) * D * sizeof(T)));
      float* bv = static_cast<float*>(w.bv.get(rows * state_n * sizeof(float)));
      float* cv = static_cast<float*>(w.cv.get(rows * state_n * sizeof(float)));
      T* out = static_cast<T*>(w.ssm_out.get(rows * rho * sizeof(T)));
      T* read = static_cast<T*>(w.read.get(rows * D * sizeof(T)));
      gemm_nt_ex<T, T>(s, rho, int(rows), D, static_cast<const T*>(a.ssm_down), z, p, rho);
      gemm_nt_ex<T, T>(s, rho, int(rows), D, static_cast<const T*>(a.ssm_du), u, pre, rho);
      cast<float, T>(s, temb, tt, size_t(B) * D);
      gemm_nt_ex<T, T>(s, rho, B, D, static_cast<const T*>(a.ssm_dt), tt, tbs, rho);
      add_bias_rows_k<T><<<blocks_for(rows * rho), kThreads, 0, s>>>(pre, tbs, static_cast<const T*>(a.ssm_db), rho, N, rows);
      gemm_nt_ex<T, float>(s, state_n, int(rows), D, static_cast<const T*>(a.ssm_b), u, bv, state_n);
      gemm_nt_ex<T, float>(s, state_n, int(rows), D, static_cast<const T*>(a.ssm_c), u, cv, state_n);
      ssm_step<T, Pc, Nc>(s, state, pre, p, bv, cv, a.ssm_A, out, rho, state_n, int(rows), r == 1);
      gemm_nt_ex<T, T>(s, D, int(rows), rho, static_cast<const T*>(a.ssm_up), out, read, D);
      float* sums = static_cast<float*>(w.read_sums.get((rows + B) * sizeof(float)));
      row_squares_k<T><<<int((rows + 3) / 4), 128, 0, s>>>(read, sums, D, rows);
      item_inv_rms_k<<<B, 256, 0, s>>>(sums, sums + rows, N, D);
      scale_read_k<T><<<blocks_for(rows * D), kThreads, 0, s>>>(read, static_cast<T*>(w.read_w.get(rows * D * sizeof(T))), a.ssm_scale, sums + rows, D, N, rows);
    }
    std::swap(idx, prev);                                                                      // the two halves of the buffer exchange their roles
  }

  // ---- the second depthwise convolution
  enter(a.slot_last, sets + size_t(a.slot_last) * set_size);
  convolve(a.slot_last, a.dw_out);
  const int launched = int(cudaGetLastError());
  return failed ? failed : launched;
}

}  // namespace v0
