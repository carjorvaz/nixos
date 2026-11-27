// sm75_rmsnorm_rope.cu - Turing sm_75 RMSNorm + RoPE + SwiGLU kernels for ti-cuda PTX loading.
// Compile to PTX on tiberius:
//   nvcc -O3 -arch=sm_75 -ptx sm75_rmsnorm_rope.cu -o sm75_rmsnorm_rope.ptx
//
// Strictly sm_75 compatible (zero sm_80 instructions, zero bf16, zero cp.async).

#include <math.h>
#include <stdint.h>

extern "C" __global__ void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        sum_sq = fmaf(v, v, sum_sq);
    }

    for (int off = 16; off >= 1; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float warp_sums[32];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        total = (lane < nwarps) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off >= 1; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// NeoX split-half RoPE rotation over [n_heads, head_dim] where rotary_dim <= head_dim.
extern "C" __global__ void k_rope_neox_f32(
    float* __restrict__ x,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ pos,
    float theta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = rotary_dim >> 1;
    const int total = n_tokens * n_heads * half;
    if (idx >= total) return;

    const int pair = idx % half;
    const int rem = idx / half;
    const int head = rem % n_heads;
    const int tok = rem / n_heads;

    const float p = (float)pos[tok];
    const float freq = powf(theta, -2.0f * (float)pair / (float)rotary_dim);
    const float ang = p * freq;
    float s, c;
    sincosf(ang, &s, &c);

    float* base = x + ((size_t)tok * n_heads + head) * head_dim;
    const float x0 = base[pair];
    const float x1 = base[pair + half];
    base[pair] = fmaf(x0, c, -x1 * s);
    base[pair + half] = fmaf(x0, s, x1 * c);
}
