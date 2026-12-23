// The gradient of the routing. The choice of the experts has none; the weights w_k = rho_k / S K (S = sum of the rho of the chosen experts, rho = sigmoid(logit)) do:
// dlogit_j = K (dw_j S - sum_k dw_k rho_k) / S^2 rho_j (1 - rho_j), written into the columns of the chosen experts of dlogits[rows, ld] (zeros elsewhere, the caller
// clears it). The forward is route() of img/route.cuh.
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Kc = 0>
__global__ void route_bwd_k(const float* logits, int ld, const int* idx, const float* dwgt, float* dlogits, int rows, int K_) {
  const int K = Kc ? Kc : K_;
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float rho[kMaxTop], sum = 0.f, dot = 0.f;
  for (int k = 0; k < K; ++k) {
    rho[k] = sigmoidf_(logits[size_t(row) * ld + idx[size_t(row) * K + k]]);
    sum += rho[k];
    dot += dwgt[size_t(row) * K + k] * rho[k];
  }
  sum = fmaxf(sum, 1e-9f);
  for (int k = 0; k < K; ++k) {
    const float drho = K * (dwgt[size_t(row) * K + k] * sum - dot) / (sum * sum);
    dlogits[size_t(row) * ld + idx[size_t(row) * K + k]] = drho * rho[k] * (1.f - rho[k]);
  }
}
template <int Kc = 0>
void route_backward(cudaStream_t s, const float* logits, int ld, const int* idx, const float* dwgt, float* dlogits, int rows, int K) {
  route_bwd_k<Kc><<<(rows + 127) / 128, 128, 0, s>>>(logits, ld, idx, dwgt, dlogits, rows, K);
}

}  // namespace tr
}  // namespace v0
