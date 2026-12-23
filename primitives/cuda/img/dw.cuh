// y += gate * conv3x3(u) (dilation dil, zero padding, weights w[9, D]: the taps are rows, so a thread reads a group of channels of a tap as one vector) with
// gate = m[b, 2] + delta[2]; y and u are [B, H, W, D]. D % W == 0. A thread owns a group of W channels of a pixel.
#pragma once
#include "img/common.cuh"

namespace v0 {

template <class T, int Dc = 0, int Ic = 0>
__global__ void dw_gate_k(T* y, const T* u, const T* w, const T* m, const T* delta, int B, int H, int W, int D_, int dil_) {
  constexpr int V = VecOf<T>::W;
  const int D = Dc ? Dc : D_, dil = Ic ? Ic : dil_;
  const int G = D / V;
  const size_t total = size_t(B) * H * W * G;
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += size_t(gridDim.x) * blockDim.x) {
    const int g = int(idx % G);
    const size_t pix = idx / G;
    const int x = int(pix % W), h = int((pix / W) % H), b = int(pix / (size_t(W) * H));
    float acc[V], wv[V], uv[V];
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int yy = h + (ky - 1) * dil;
      if (yy < 0 || yy >= H) continue;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int xx = x + (kx - 1) * dil;
        if (xx < 0 || xx >= W) continue;
        ldv<T>(w + size_t(ky * 3 + kx) * D + g * V, wv);
        ldv<T>(u + ((size_t(b) * H + yy) * W + xx) * D + g * V, uv);
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] += wv[i] * uv[i];
      }
    }
    float gate[V], dg[V], yv[V];
    ldv<T>(m + size_t(b) * 3 * D + 2 * D + g * V, gate);
    ldv_or_zero<T>(delta ? delta + 2 * D + g * V : nullptr, dg);
    T* yp = y + pix * D + g * V;
    ldv<T>(yp, yv);
#pragma unroll
    for (int i = 0; i < V; ++i) yv[i] += (gate[i] + dg[i]) * acc[i];
    stv<T>(yp, yv);
  }
}
template <class T, int Dc = 0, int Ic = 0>
void dw_gate(cudaStream_t s, T* y, const T* u, const T* w, const T* m, const T* delta, int B, int H, int W, int D, int dil) {
  dw_gate_k<T, Dc, Ic><<<blocks_for(size_t(B) * H * W * ((Dc ? Dc : D) / VecOf<T>::W)), kThreads, 0, s>>>(y, u, w, m, delta, B, H, W, D, dil);
}

}  // namespace v0
