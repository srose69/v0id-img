// Shared pieces of the v0id-img kernels. Every load and store of data is 16 bytes wide and aligned: a float4 of four floats, a uint4 of eight halves (the group
// of a type T is W = VecOf<T>::W elements). The caller guarantees what that needs: tensors start on a 16-byte boundary (torch allocations do) and the sizes along
// a row are multiples of W (dynamik/cuda_img.py checks it and models/img/fast.py pads the few sizes that are not: the experts of the router, the slots of the bank).
// Every sum, norm and recurrence runs in float. The kernels of an operation live in a file of their own; img/kernels.cuh includes them all.
#pragma once
#include <algorithm>

#include "base.cuh"

namespace v0 {

template <class T> struct VecOf;
template <> struct VecOf<float> { static constexpr int W = 4; };
template <> struct VecOf<__half> { static constexpr int W = 8; };

// W elements at p (16-byte aligned) <-> W floats.
template <class T> __device__ __forceinline__ void ldv(const T* p, float* v);
template <> __device__ __forceinline__ void ldv<float>(const float* p, float* v) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}
template <> __device__ __forceinline__ void ldv<__half>(const __half* p, float* v) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
template <class T> __device__ __forceinline__ void stv(T* p, const float* v);
template <> __device__ __forceinline__ void stv<float>(float* p, const float* v) { *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]); }
template <> __device__ __forceinline__ void stv<__half>(__half* p, const float* v) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
// the same for a pointer that may be null: zeros when it is
template <class T> __device__ __forceinline__ void ldv_or_zero(const T* p, float* v) {
  if (p) ldv<T>(p, v);
  else {
#pragma unroll
    for (int i = 0; i < VecOf<T>::W; ++i) v[i] = 0.f;
  }
}

constexpr int kMaxExperts = 256;
constexpr int kMaxTop = 16;
constexpr int kThreads = 256;

inline int blocks_for(size_t n, int threads = kThreads) { return int(std::min<size_t>((n + threads - 1) / threads, 1u << 20)); }
inline int row_threads(int n) { return std::min(1024, ((n + 31) / 32) * 32); }

}  // namespace v0
