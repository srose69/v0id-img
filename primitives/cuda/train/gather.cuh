// The tokens of every expert, with the gradient. The pairs are sorted by expert by bucket() of img/bucket.cuh (order, pos_of, expert_of, offsets).
// Forward: Xu[p] = u[token] (1 + a[e]) + c[e] and Xm[p] = mem[token] for the sorted positions p.
// Backward: du[token] = sum over its K slots of dXu[pos] (1 + a[e]) and dmem[token] = the sum of dXm[pos], by token (a thread sums a token's slots in the order of
// the slots); da[e] and dc[e] are the sums of dXu u[token] and of dXu over the positions of expert e in the order of the positions, which is the order of the
// token indices: no atomic adds, the same result on every run.
#pragma once
#include "train/common.cuh"

namespace v0 {
namespace tr {

template <int Dc = 0, int Rc = 0, int Kc = 0>
__global__ void gather_fwd_k(const float* u, const float* mem, const float* a, const float* c, const int* order, const int* expert_of, float* Xu, float* Xm, int D_,
                             int Dr_, int K_) {
  const int D = Dc ? Dc : D_, Dr = Rc ? Rc : Dr_, K = Kc ? Kc : K_;
  const int p = blockIdx.x, tok = order[p] / K, e = expert_of[p];
  float v[4], av[4], cv[4];
  for (int g = threadIdx.x; g < D / 4; g += blockDim.x) {
    ldv<float>(u + size_t(tok) * D + 4 * g, v);
    ldv<float>(a + size_t(e) * D + 4 * g, av);
    ldv<float>(c + size_t(e) * D + 4 * g, cv);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * (1.f + av[i]) + cv[i];
    stv<float>(Xu + size_t(p) * D + 4 * g, v);
  }
  if (mem) for (int g = threadIdx.x; g < Dr / 4; g += blockDim.x) {
    ldv<float>(mem + size_t(tok) * Dr + 4 * g, v);
    stv<float>(Xm + size_t(p) * Dr + 4 * g, v);
  }
}
template <int Dc = 0, int Rc = 0, int Kc = 0>
__global__ void gather_du_k(const float* dXu, const float* dXm, const float* a, const int* pos_of, const int* expert_of, float* du, float* dmem, int D_, int Dr_, int K_) {
  const int D = Dc ? Dc : D_, Dr = Rc ? Rc : Dr_, K = Kc ? Kc : K_;
  const int row = blockIdx.x;
  float acc[4], v[4], av[4];
  for (int g = threadIdx.x; g < D / 4; g += blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.f;
    for (int k = 0; k < K; ++k) {
      const int p = pos_of[size_t(row) * K + k];
      ldv<float>(dXu + size_t(p) * D + 4 * g, v);
      ldv<float>(a + size_t(expert_of[p]) * D + 4 * g, av);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += v[i] * (1.f + av[i]);
    }
    stv<float>(du + size_t(row) * D + 4 * g, acc);
  }
  if (dmem) for (int g = threadIdx.x; g < Dr / 4; g += blockDim.x) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.f;
    for (int k = 0; k < K; ++k) {
      ldv<float>(dXm + size_t(pos_of[size_t(row) * K + k]) * Dr + 4 * g, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += v[i];
    }
    stv<float>(dmem + size_t(row) * Dr + 4 * g, acc);
  }
}
template <int Dc = 0, int Kc = 0>
__global__ void gather_dac_k(const float* dXu, const float* u, const int* order, const int* offsets, float* da, float* dc, int D_, int K_) {
  const int D = Dc ? Dc : D_, K = Kc ? Kc : K_;
  const int e = blockIdx.x, g = blockIdx.y * blockDim.x + threadIdx.x;
  if (g >= D / 4) return;
  float sa[4] = {0.f, 0.f, 0.f, 0.f}, sc[4] = {0.f, 0.f, 0.f, 0.f}, gv[4], uv[4];
  for (int p = offsets[e]; p < offsets[e + 1]; ++p) {
    ldv<float>(dXu + size_t(p) * D + 4 * g, gv);
    ldv<float>(u + size_t(order[p] / K) * D + 4 * g, uv);
#pragma unroll
    for (int i = 0; i < 4; ++i) { sa[i] += gv[i] * uv[i]; sc[i] += gv[i]; }
  }
  stv<float>(da + size_t(e) * D + 4 * g, sa);
  stv<float>(dc + size_t(e) * D + 4 * g, sc);
}
template <int Dc = 0, int Rc = 0, int Kc = 0>
void gather_forward(cudaStream_t s, const float* u, const float* mem, const float* a, const float* c, const int* order, const int* expert_of, float* Xu, float* Xm,
                    int n, int D, int Dr, int K) {
  gather_fwd_k<Dc, Rc, Kc><<<n, row_threads(std::max(Dc ? Dc : D, Rc ? Rc : Dr) / 4), 0, s>>>(u, mem, a, c, order, expert_of, Xu, Xm, D, Dr, K);
}
template <int Dc = 0, int Rc = 0, int Kc = 0>
void gather_backward(cudaStream_t s, const float* dXu, const float* dXm, const float* u, const float* a, const int* order, const int* pos_of, const int* expert_of,
                     const int* offsets, float* du, float* dmem, float* da, float* dc, int rows, int E, int D_, int Dr_, int K) {
  const int D = Dc ? Dc : D_, Dr = Rc ? Rc : Dr_;
  gather_du_k<Dc, Rc, Kc><<<rows, row_threads(std::max(D, Dr) / 4), 0, s>>>(dXu, dXm, a, pos_of, expert_of, du, dmem, D, Dr, K);
  gather_dac_k<Dc, Kc><<<dim3(E, (D / 4 + kGroup - 1) / kGroup), kGroup, 0, s>>>(dXu, u, order, offsets, da, dc, D, K);
}

}  // namespace tr
}  // namespace v0
