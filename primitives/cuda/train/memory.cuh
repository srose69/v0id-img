// The gradient of the memory of the bank (the forward is memory_read of img/memory.cuh with chosen_out). With S = sum alpha_k and w_k = alpha_k / S:
// dw_k = dout . V[c_k], dalpha_k = (dw_k - sum_j dw_j w_j) / S, da = dalpha alpha (1 - alpha) d(sign(a) sqrt|a|)/da. The gradient of the values is
// dV[b] = Wd[b]^T dout[b] with the weights Wd [rows, C] (w_k at the chosen slots, zeros elsewhere): this kernel writes Wd and da, the product with the
// tokens is a batched GEMM, which sums the tokens of a slot in a fixed order and needs no atomic adds. The caller clears Wd and da.
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Rc = 0, int Tc = 0>
__global__ void memory_bwd_k(const float* dout, const float* a, const int* chosen, const float* V, float* wd, float* da, int C, int Dr_, int topk_, int rpi) {
  __shared__ float red[32];
  const int Dr = Rc ? Rc : Dr_, topk = Tc ? Tc : topk_;
  const int row = blockIdx.x, b = row / rpi;
  float alpha[kMaxTop], dw[kMaxTop], w[kMaxTop], go[4], vv[4];
  float S = 0.f;
  for (int k = 0; k < topk; ++k) {
    const int c = chosen[size_t(row) * topk + k];
    alpha[k] = c >= 0 ? alpha_of(a[size_t(row) * C + c]) : 0.f;
    S += alpha[k];
  }
  S = fmaxf(S, 1e-9f);
  for (int k = 0; k < topk; ++k) {
    const int c = chosen[size_t(row) * topk + k];
    float part = 0.f;
    if (c >= 0)
      for (int g = threadIdx.x; g < Dr / 4; g += blockDim.x) {
        ldv<float>(dout + size_t(row) * Dr + 4 * g, go);
        ldv<float>(V + (size_t(b) * C + c) * Dr + 4 * g, vv);
        part += go[0] * vv[0] + go[1] * vv[1] + go[2] * vv[2] + go[3] * vv[3];
      }
    dw[k] = block_sum(part, red);
    w[k] = alpha[k] / S;
  }
  float mean = 0.f;
  for (int k = 0; k < topk; ++k) mean += dw[k] * w[k];
  if (threadIdx.x != 0) return;
  for (int k = 0; k < topk; ++k) {
    const int c = chosen[size_t(row) * topk + k];
    if (c < 0) continue;
    const float av = a[size_t(row) * C + c], dalpha = (dw[k] - mean) / S;
    const float dgda = fabsf(av) > 1e-6f ? 0.5f * rsqrtf(fabsf(av)) : 0.f;
    wd[size_t(row) * C + c] = w[k];
    da[size_t(row) * C + c] = dalpha * alpha[k] * (1.f - alpha[k]) * dgda;
  }
}
template <int Rc = 0, int Tc = 0>
void memory_backward(cudaStream_t s, const float* dout, const float* a, const int* chosen, const float* V, float* wd, float* da, int rows, int C, int Dr, int topk,
                     int rpi) {
  memory_bwd_k<Rc, Tc><<<rows, 128, 0, s>>>(dout, a, chosen, V, wd, da, C, Dr, topk, rpi);
}

}  // namespace tr
}  // namespace v0
