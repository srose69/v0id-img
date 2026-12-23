// The gradient of the routing. The choice of the experts has none; the weights w_k = K softmax_k(s_chosen) do, with s = l / sqrt(mean_e(l^2) + 1e-6) the logits
// normalised over the E experts. With p the softmax of the chosen and ds_k = K p_k (dw_k - sum_j dw_j p_j) the gradient into s (zero outside the chosen), the normalisation
// gives dl_i = (ds_i - s_i sum_j ds_j s_j / E) / r for every expert i (r the root), written into all E columns of dlogits[rows, ld] (the padding stays as the caller
// cleared it). The forward is route() of img/route.cuh.
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Kc = 0>
__global__ void route_bwd_k(const float* logits, int ld, const int* idx, const float* dwgt, float* dlogits, int rows, int K_, int E) {
  const int K = Kc ? Kc : K_;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* l = logits + size_t(row) * ld;
  float squares = 0.f;
  for (int e = 0; e < E; ++e) squares += l[e] * l[e];
  const float inv = rsqrtf(squares / E + 1e-6f);
  float s[kMaxTop], p[kMaxTop], ds[kMaxTop], top = -INFINITY, sum = 0.f, dot = 0.f, proj = 0.f;
  for (int k = 0; k < K; ++k) {
    s[k] = l[idx[size_t(row) * K + k]] * inv;
    top = fmaxf(top, s[k]);
  }
  for (int k = 0; k < K; ++k) {
    p[k] = expf(s[k] - top);
    sum += p[k];
  }
  for (int k = 0; k < K; ++k) {
    p[k] /= sum;
    dot += dwgt[size_t(row) * K + k] * p[k];
  }
  for (int k = 0; k < K; ++k) {
    ds[k] = K * p[k] * (dwgt[size_t(row) * K + k] - dot);
    proj += ds[k] * s[k];
  }
  for (int e = 0; e < E; ++e) {
    float d = 0.f;
    for (int k = 0; k < K; ++k) d += (idx[size_t(row) * K + k] == e) ? ds[k] : 0.f;
    dlogits[size_t(row) * ld + e] = inv * (d - l[e] * inv * proj / E);
  }
}
template <int Kc = 0>
void route_backward(cudaStream_t s, const float* logits, int ld, const int* idx, const float* dwgt, float* dlogits, int rows, int K, int E) {
  route_bwd_k<Kc><<<(rows + 127) / 128, 128, 0, s>>>(logits, ld, idx, dwgt, dlogits, rows, K, E);
}

}  // namespace tr
}  // namespace v0
