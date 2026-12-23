// Weights in NVFP4 on the device, read by the GEMMs of NVFP4EffMA (the package nvfp4effma: its C API nvfp4a_*, from its _C.so, which dynamik/cuda_img.py loads before the
// libraries of a model). An expert weight stays 4 bits (two E2M1 values per byte, one 8-bit block scale per 16 values along a row, a global factor per row) in memory and
// is decoded inside the GEMM, so a model of 2.5B parameters is 1.4 GB and not 10 GB; no dense copy exists.
//   Fp4Mat: a matrix [rows, cols] (cols a multiple of 64): the stack of the same weight of all experts, E * m rows, or a single weight (the shared expert).
//   Fp4Experts: the three matrices of the experts of a block and how the activations enter the GEMM:
//     act 0, W4A16 (``exact``): the activations as they are (float or half), one FP32 FMA per product: the arithmetic of the QAT of training;
//     act 1, W4A8: the activations are quantized to int8 with a scale per 16 values and the GEMM runs on DP4A (sm_61 and up); about twice as fast on a GTX 1080,
//          and the int8 activations add noise of about 0.5% of the result.
//   up: SwiGLU [gate; up] of every expert (2h rows each), SwiMGLU [W; W M_1 .. W M_4] (5h rows each; the masks are applied to the codes); mem: [h, d_r] of every expert,
//   or none (rows 0); down: [d, h] of every expert.
// Built only when V0_NVFP4 is defined (the build finds the package); without it the calls return an error.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#ifdef V0_NVFP4
#include "nvfp4effma.h"
#endif

#include "img/common.cuh"

namespace v0 {

struct Fp4Mat {
  const void* data;                          // uint8 [rows, cols / 2]
  const void* scales;                        // uint8 [rows, cols / 16]
  const float* g;                            // float [rows]: the amax of the tensor of the row (the flag GLOBAL_AMAX)
  unsigned flags;                            // the NVFP4A_* flags of the tensor (UE5M3 scales, the amax as the global, one global per row)
  int scale_max;
  int rows, cols;
};
struct Fp4Experts {
  Fp4Mat up, mem, down;
  int act;                                   // 0: W4A16, 1: W4A8
};

#ifdef V0_NVFP4

inline nvfp4a_tensor fp4_tensor(const Fp4Mat& m) {
  nvfp4a_tensor t{};
  t.data = const_cast<void*>(m.data);
  t.dtype = NVFP4A_NVFP4;
  t.block_scale = const_cast<void*>(m.scales);
  t.ld_scale = m.cols / 16;
  t.global_scale = m.g;
  t.flags = m.flags;
  t.scale_max = m.scale_max;
  return t;
}
template <class T> struct Fp4Type;
template <> struct Fp4Type<float> { static constexpr nvfp4a_dtype value = NVFP4A_FP32; };
template <> struct Fp4Type<__half> { static constexpr nvfp4a_dtype value = NVFP4A_FP16; };

template <class T>
inline nvfp4a_tensor fp4_dense(const T* p) {
  nvfp4a_tensor t{};
  t.data = const_cast<T*>(p);
  t.dtype = Fp4Type<T>::value;
  return t;
}

// An activation matrix [rows, ld] as the B operand of a GEMM: the matrix itself, or its int8 quantization (data and the float scales of every 16 values).
template <class T>
struct Fp4Act {
  const T* x;
  const int8_t* q;
  const float* sc;
  int ld;
  nvfp4a_tensor operand(int col0) const {                    // the columns from col0 (a multiple of 64) on
    if (!q) return fp4_dense<T>(x + col0);
    nvfp4a_tensor t{};
    t.data = const_cast<int8_t*>(q + col0);
    t.dtype = NVFP4A_INT8;
    t.block_scale = const_cast<float*>(sc + col0 / 16);
    t.ld_scale = ld / 16;
    return t;
  }
};
// act 1: quantize x [rows, ld] into the scratch buffers (the int8 values and the scales)
template <class T, class Scratch>
inline Fp4Act<T> fp4_activation(cudaStream_t s, const T* x, int rows, int ld, int act, Scratch& values, Scratch& scales) {
  Fp4Act<T> a{x, nullptr, nullptr, ld};
  if (act != 1) return a;
  int8_t* q = static_cast<int8_t*>(values.get(size_t(rows) * ld));
  float* sc = static_cast<float*>(scales.get(size_t(rows) * (ld / 16) * sizeof(float)));
  const nvfp4a_tensor src = fp4_dense<T>(x);
  nvfp4a_tensor dst{};
  dst.data = q;
  dst.dtype = NVFP4A_INT8;
  dst.block_scale = sc;
  dst.ld_scale = ld / 16;
  nvfp4a_quantize(&src, ld, &dst, ld, rows, ld, s);
  a.q = q;
  a.sc = sc;
  return a;
}
// D[rows, ldd] (the columns from the pointer on) = A_g B_g^T for the experts g (seg[E + 1] on the device: the rows of an expert), or += with beta = 1
template <class T>
inline int fp4_grouped(cudaStream_t s, int groups, int m, int k, int rows, const Fp4Mat& A, const Fp4Act<T>& B, int col0, T* D, int ldd, float beta, const int* seg) {
  const nvfp4a_tensor a = fp4_tensor(A), b = B.operand(col0), d = fp4_dense<T>(D);
  return int(nvfp4a_gemm_grouped(groups, m, k, rows, 1.f, &a, A.cols, &b, B.ld, beta, nullptr, 0, &d, ldd, nullptr, seg, s));
}
// the same for one weight (the shared expert): D[rows, ldd] = X W^T
template <class T>
inline int fp4_linear(cudaStream_t s, int m, int k, int rows, const Fp4Mat& A, const Fp4Act<T>& B, T* D, int ldd) {
  const nvfp4a_tensor a = fp4_tensor(A), b = B.operand(0), d = fp4_dense<T>(D);
  return int(nvfp4a_gemm(m, rows, k, 1.f, &a, A.cols, &b, B.ld, 0.f, nullptr, 0, &d, ldd, nullptr, s));
}

#else

template <class T> struct Fp4Act { int ld; };
template <class T, class Scratch>
inline Fp4Act<T> fp4_activation(cudaStream_t, const T*, int, int ld, int, Scratch&, Scratch&) { return {ld}; }
template <class T>
inline int fp4_grouped(cudaStream_t, int, int, int, int, const Fp4Mat&, const Fp4Act<T>&, int, T*, int, float, const int*) { return 2; }
template <class T>
inline int fp4_linear(cudaStream_t, int, int, int, const Fp4Mat&, const Fp4Act<T>&, T*, int) { return 2; }

#endif

}  // namespace v0
