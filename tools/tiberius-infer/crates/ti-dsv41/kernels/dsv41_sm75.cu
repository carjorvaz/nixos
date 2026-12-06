#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

extern "C" {

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void get_scale_min_k4_u32(
    int j, uint32_t s0, uint32_t s1, uint32_t s2, uint8_t* sc, uint8_t* m
) {
    if (j < 4) {
        *sc = (uint8_t)((s0 >> (8 * j)) & 63u);
        *m  = (uint8_t)((s1 >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const uint32_t b8 = (s2 >> (8 * k)) & 0xffu;
        *sc = (uint8_t)((b8 & 0x0fu) | (((s0 >> (8 * k)) & 0xc0u) >> 2));
        *m  = (uint8_t)((b8 >> 4)    | (((s1 >> (8 * k)) & 0xc0u) >> 2));
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__global__ void k_gemv_q5_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row = W + (size_t)n * row_bytes;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const half d_h = *reinterpret_cast<const half*>(blk);
        const half dm_h = *reinterpret_cast<const half*>(blk + 2);
        const float d = __half2float(d_h);
        const float dmin = __half2float(dm_h);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;

        const float* xb = x_row + b * 256;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0;
            const float dm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1;
            const float dm2 = dmin * (float)m1;

            const uint8_t u1 = (uint8_t)(1u << (2 * j));
            const uint8_t u2 = (uint8_t)(2u << (2 * j));
            const uint8_t qval = qs[j * 32 + lane];
            const uint8_t hval = qh[lane];

            const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
            const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));

            const float x_lo = xb[j * 64 + lane];
            const float x_hi = xb[j * 64 + 32 + lane];
            acc += (d1 * q_lo - dm1) * x_lo + (d2 * q_hi - dm2) * x_hi;
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_grouped_gemv_q5_k_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    const int m = blockIdx.y;
    if (out_idx >= total_out || m >= M) return;

    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const size_t group_w_bytes = (size_t)out_per_group * row_bytes;

    const uint8_t* w_row = W + (size_t)g * group_w_bytes + (size_t)row_in_g * row_bytes;
    const float* x_row = X + ((size_t)m * n_groups + g) * in_per_group;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const float dmin = __half2float(*reinterpret_cast<const half*>(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x_row + b * 256;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0;
            const float dm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1;
            const float dm2 = dmin * (float)m1;

            const uint8_t u1 = (uint8_t)(1u << (2 * j));
            const uint8_t u2 = (uint8_t)(2u << (2 * j));
            const uint8_t qval = qs[j * 32 + lane];
            const uint8_t hval = qh[lane];

            const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
            const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));
            acc += (d1 * q_lo - dm1) * xb[j * 64 + lane]
                 + (d2 * q_hi - dm2) * xb[j * 64 + 32 + lane];
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * total_out + out_idx] = acc;
    }
}

__global__ void k_dequant_q5_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    const int total_blocks = N * nb;
    if (blk_idx >= total_blocks) return;

    const int n = blk_idx / nb;
    const int b = blk_idx - n * nb;
    const uint8_t* blk = W + ((size_t)blk_idx) * 176;
    const __half2 dm_h2 = __ldg(reinterpret_cast<const __half2*>(blk));
    const float2 dm_f2 = __half22float2(dm_h2);
    const float d = dm_f2.x;
    const float dmin = dm_f2.y;

    const uint32_t s0 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
    const uint32_t s1 = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
    const uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
    const uint8_t hval = __ldg(blk + 16 + lane);
    const uint8_t* qs = blk + 48;
    __half* out = dst + ((size_t)n * K + b * 256);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(2 * j,     s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(2 * j + 1, s0, s1, s2, &sc1, &m1);
        const float d1 = d * (float)sc0;
        const float dm1 = dmin * (float)m0;
        const float d2 = d * (float)sc1;
        const float dm2 = dmin * (float)m1;

        const uint8_t u1 = (uint8_t)(1u << (2 * j));
        const uint8_t u2 = (uint8_t)(2u << (2 * j));
        const uint8_t qval = __ldg(qs + j * 32 + lane);

        const float q_lo = (float)((qval & 0x0f) + ((hval & u1) ? 16 : 0));
        const float q_hi = (float)((qval >> 4)   + ((hval & u2) ? 16 : 0));
        out[j * 64 + lane]      = __float2half(d1 * q_lo - dm1);
        out[j * 64 + 32 + lane] = __float2half(d2 * q_hi - dm2);
    }
}

__global__ void k_gemv_q8_0_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const int8_t q = *reinterpret_cast<const int8_t*>(blk + 2 + lane);
        acc += (d * (float)q) * x_row[b * 32 + lane];
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_dequant_q8_0_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 34;
    const float d = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
    const int8_t q = __ldg(reinterpret_cast<const int8_t*>(blk + 2 + lane));
    dst[(size_t)blk_idx * 32 + lane] = __float2half(d * (float)q);
}

__global__ void k_gemv_bf16_f32(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint16_t* w_row = W + (size_t)n * K;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += bf16_to_f32(w_row[k]) * x_row[k];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_gemv_bf16_f32_vec(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[2][8][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 2;
    const int w_in_row = warp & 3;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (n < N) {
        const int k8 = K >> 3;
        const int k4 = K >> 2;
        const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        for (int idx = w_in_row * 32 + lane; idx < k8; idx += 128) {
            const uint4 wv = __ldg(w8 + idx);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xffff0000u);

            const int x_idx = idx << 1;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);
                    const float4 xa = __ldg(x4 + x_idx);
                    const float4 xb = __ldg(x4 + x_idx + 1);
                    acc[m] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                            + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
                }
            }
        }
        (void)k4;
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[row_in_blk][m][w_in_row] = s;
        }
    }
    __syncthreads();

    if (w_in_row == 0 && n < N) {
        for (int m = 0; m < M; ++m) {
            float v = (lane < 4) ? smem[row_in_blk][m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

__global__ void k_gemv_bf16_f32_m1_vec(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 2;
    const int w_in_row = warp & 3;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int k8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (int idx = w_in_row * 32 + lane; idx < k8; idx += 128) {
            const uint4 wv = __ldg(w8 + idx);
            const float4 xa = __ldg(x4 + (idx << 1));
            const float4 xb = __ldg(x4 + (idx << 1) + 1);
            acc += __uint_as_float(wv.x << 16)         * xa.x
                 + __uint_as_float(wv.x & 0xffff0000u) * xa.y
                 + __uint_as_float(wv.y << 16)         * xa.z
                 + __uint_as_float(wv.y & 0xffff0000u) * xa.w
                 + __uint_as_float(wv.z << 16)         * xb.x
                 + __uint_as_float(wv.z & 0xffff0000u) * xb.y
                 + __uint_as_float(wv.w << 16)         * xb.z
                 + __uint_as_float(wv.w & 0xffff0000u) * xb.w;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[row_in_blk][w_in_row] = acc;
    __syncthreads();
    if (w_in_row == 0 && n < N) {
        float v = (lane < 4) ? smem[row_in_blk][lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) Y[n] = v;
    }
}

__global__ void k_dequant_bf16_f16(
    const uint16_t* __restrict__ W,
    __half* __restrict__ dst,
    int total_elems
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < total_elems) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(W) + i4);
        const float f0 = bf16_to_f32((uint16_t)(v.x & 0xffffu));
        const float f1 = bf16_to_f32((uint16_t)(v.x >> 16));
        const float f2 = bf16_to_f32((uint16_t)(v.y & 0xffffu));
        const float f3 = bf16_to_f32((uint16_t)(v.y >> 16));
        const __half2 h01 = __floats2half2_rn(f0, f1);
        const __half2 h23 = __floats2half2_rn(f2, f3);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst)[i4] = out;
    } else {
        for (int k = base; k < total_elems && k < base + 4; ++k) {
            dst[k] = __float2half(bf16_to_f32(W[k]));
        }
    }
}

__global__ void k_gemv_f32_f32_splitk4_rmsnorm(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ partials,
    int N, int K
) {
    __shared__ float smem[8];
    __shared__ float smem_ss[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int s = blockIdx.y;
    const int splits = gridDim.y;
    if (n >= N) return;

    const int k4 = K >> 2;
    const int chunk = (k4 + splits - 1) / splits;
    const int i0 = s * chunk;
    const int i1 = min(k4, i0 + chunk);

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float acc = 0.0f;
    if (n == 0) {
        float ss = 0.0f;
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            const float4 xv = __ldg(x4 + idx);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            ss  += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        ss  = warp_reduce_sum(ss);
        if (lane == 0) {
            smem[warp] = acc;
            smem_ss[warp] = ss;
        }
        __syncthreads();
        if (warp == 0) {
            float v  = (lane < 8) ? smem[lane] : 0.0f;
            float vs = (lane < 8) ? smem_ss[lane] : 0.0f;
            v  += __shfl_xor_sync(0xffffffffu, v, 4);
            vs += __shfl_xor_sync(0xffffffffu, vs, 4);
            v  += __shfl_xor_sync(0xffffffffu, v, 2);
            vs += __shfl_xor_sync(0xffffffffu, vs, 2);
            v  += __shfl_xor_sync(0xffffffffu, v, 1);
            vs += __shfl_xor_sync(0xffffffffu, vs, 1);
            if (lane == 0) {
                partials[s] = v;
                partials[N * splits + s] = vs;
            }
        }
    } else {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            const float4 xv = __ldg(x4 + idx);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) partials[n * splits + s] = v;
        }
    }
}

__global__ void k_reduce_splitk_rmsnorm_f32(
    const float* __restrict__ partials,
    float* __restrict__ Y,
    int N, int K, int splits, float eps
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) {
        ss += partials[N * splits + i];
    }
    const float scale = rsqrtf(ss / (float)K + eps);
    float s = 0.0f;
    for (int i = 0; i < splits; ++i) {
        s += partials[n * splits + i];
    }
    Y[n] = s * scale;
}

__global__ void k_reduce_splitk_rmsnorm_hc_mix_m1(
    const float* __restrict__ partials,
    const float* __restrict__ scale_w,
    const float* __restrict__ base_w,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int K, int splits, float rms_eps, int sinkhorn_iters, float hc_eps
) {
    const int lane = threadIdx.x;
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) {
        ss += partials[24 * splits + i];
    }
    const float rms_scale = rsqrtf(ss / (float)K + rms_eps);

    float mx_val = 0.0f;
    if (lane < 24) {
        float s = 0.0f;
        for (int i = 0; i < splits; ++i) {
            s += partials[lane * splits + i];
        }
        mx_val = s * rms_scale;
    }

    const float s_pre = scale_w[0];
    const float s_post = scale_w[1];
    const float s_comb = scale_w[2];

    if (lane < 4) {
        const float ap = mx_val * s_pre + base_w[lane];
        pre_out[lane] = (1.0f / (1.0f + expf(-ap))) + hc_eps;
    } else if (lane < 8) {
        const float ao = mx_val * s_post + base_w[lane];
        post_out[lane - 4] = 2.0f / (1.0f + expf(-ao));
    }

    const float comb_in = __shfl_sync(0xffffffffu, mx_val, (lane < 16) ? (lane + 8) : 0);
    const float b_comb = (lane < 16) ? base_w[8 + lane] : 0.0f;
    float cv = comb_in * s_comb + b_comb;

    float rmax = fmaxf(cv, __shfl_xor_sync(0xffffffffu, cv, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    cv = expf(cv - rmax);
    float rsum = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    cv = cv / rsum + hc_eps;

    float csum = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    cv /= (csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        cv /= (rs + hc_eps);

        float cs = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        cv /= (cs + hc_eps);
    }

    if (lane < 16) {
        comb_out[lane] = cv;
    }
}

__global__ void k_gemv_f32_f32_splitk_rmsnorm_mt(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ partials,
    int M, int N, int K
) {
    __shared__ float smem[8][8];
    __shared__ float smem_ss[8][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int s = blockIdx.y;
    const int splits = gridDim.y;
    if (n >= N) return;

    const int k4 = K >> 2;
    const int chunk = (k4 + splits - 1) / splits;
    const int i0 = s * chunk;
    const int i1 = min(k4, i0 + chunk);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    const int stride_m = (N + 1) * splits;

    float acc[8];
    float ss[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
        ss[m] = 0.0f;
    }

    if (n == 0) {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
                    acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    ss[m]  += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float a = warp_reduce_sum(acc[m]);
                const float b = warp_reduce_sum(ss[m]);
                if (lane == 0) {
                    smem[m][warp] = a;
                    smem_ss[m][warp] = b;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int m = 0; m < M; ++m) {
                float v  = (lane < 8) ? smem[m][lane] : 0.0f;
                float vs = (lane < 8) ? smem_ss[m][lane] : 0.0f;
                v  += __shfl_xor_sync(0xffffffffu, v, 4);
                vs += __shfl_xor_sync(0xffffffffu, vs, 4);
                v  += __shfl_xor_sync(0xffffffffu, v, 2);
                vs += __shfl_xor_sync(0xffffffffu, vs, 2);
                v  += __shfl_xor_sync(0xffffffffu, v, 1);
                vs += __shfl_xor_sync(0xffffffffu, vs, 1);
                if (lane == 0) {
                    partials[m * stride_m + s] = v;
                    partials[m * stride_m + N * splits + s] = vs;
                }
            }
        }
    } else {
        for (int idx = i0 + threadIdx.x; idx < i1; idx += blockDim.x) {
            const float4 wv = __ldg(w4 + idx);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
                    acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float a = warp_reduce_sum(acc[m]);
                if (lane == 0) smem[m][warp] = a;
            }
        }
        __syncthreads();
        if (warp == 0) {
            for (int m = 0; m < M; ++m) {
                float v = (lane < 8) ? smem[m][lane] : 0.0f;
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) partials[m * stride_m + n * splits + s] = v;
            }
        }
    }
}

__global__ void k_reduce_splitk_rmsnorm_hc_mix_mt(
    const float* __restrict__ partials,
    const float* __restrict__ scale_w,
    const float* __restrict__ base_w,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int M, int K, int splits, float rms_eps, int sinkhorn_iters, float hc_eps
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const float* pm = partials + (size_t)m * (25 * splits);
    float ss = 0.0f;
    for (int i = 0; i < splits; ++i) ss += pm[24 * splits + i];
    const float rms_scale = rsqrtf(ss / (float)K + rms_eps);

    float mx_val = 0.0f;
    if (lane < 24) {
        float s = 0.0f;
        for (int i = 0; i < splits; ++i) s += pm[lane * splits + i];
        mx_val = s * rms_scale;
    }

    const float s_pre = scale_w[0];
    const float s_post = scale_w[1];
    const float s_comb = scale_w[2];

    if (lane < 4) {
        const float ap = mx_val * s_pre + base_w[lane];
        pre_out[m * 4 + lane] = (1.0f / (1.0f + expf(-ap))) + hc_eps;
    } else if (lane < 8) {
        const float ao = mx_val * s_post + base_w[lane];
        post_out[m * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-ao));
    }

    const float comb_in = __shfl_sync(0xffffffffu, mx_val, (lane < 16) ? (lane + 8) : 0);
    const float b_comb = (lane < 16) ? base_w[8 + lane] : 0.0f;
    float cv = comb_in * s_comb + b_comb;

    float rmax = fmaxf(cv, __shfl_xor_sync(0xffffffffu, cv, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    cv = expf(cv - rmax);
    float rsum = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    cv = cv / rsum + hc_eps;

    float csum = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    cv /= (csum + hc_eps);

    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = cv + __shfl_xor_sync(0xffffffffu, cv, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        cv /= (rs + hc_eps);

        float cs = cv + __shfl_xor_sync(0xffffffffu, cv, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        cv /= (cs + hc_eps);
    }

    if (lane < 16) {
        comb_out[m * 16 + lane] = cv;
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_f32_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    float (&smem)[8][8],
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int idx = threadIdx.x; idx < k4; idx += blockDim.x) {
        const float4 wv = __ldg(w4 + idx);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + idx);
            acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 8) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

extern "C" {

__global__ void k_gemv_f32_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][8];
    if ((int)blockIdx.x >= N) return;
    switch (M) {
        case 1: gemv_f32_f32_impl<1>(W, X, Y, smem, N, K); break;
        case 2: gemv_f32_f32_impl<2>(W, X, Y, smem, N, K); break;
        case 3: gemv_f32_f32_impl<3>(W, X, Y, smem, N, K); break;
        case 4: gemv_f32_f32_impl<4>(W, X, Y, smem, N, K); break;
        case 5: gemv_f32_f32_impl<5>(W, X, Y, smem, N, K); break;
        case 6: gemv_f32_f32_impl<6>(W, X, Y, smem, N, K); break;
        case 7: gemv_f32_f32_impl<7>(W, X, Y, smem, N, K); break;
        case 8: gemv_f32_f32_impl<8>(W, X, Y, smem, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_f32_f32_batched(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const float* w_row = W + (size_t)n * K;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int idx = lane; idx < k4; idx += 32) {
            const float4 wv = w4[idx];
            const float4 xv = x4[idx];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += w_row[k] * x_row[k];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
        const __half2 h01 = __floats2half2_rn(v.x, v.y);
        const __half2 h23 = __floats2half2_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst)[i4] = out;
    } else {
        for (int k = base; k < n && k < base + 4; ++k) {
            dst[k] = __float2half(src[k]);
        }
    }
}

__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int r = blockIdx.x;
    if (r >= rows) return;

    const float* xr = x + (size_t)r * dim;
    float* yr = y + (size_t)r * dim;
    const int nw = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        if (dim4 <= 5 * blockDim.x) {
            float4 cached[5];
            float ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int d = threadIdx.x + k * blockDim.x;
                if (d < dim4) {
                    const float4 v = __ldg(x4 + d);
                    cached[k] = v;
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) s_sum[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < nw) ? s_sum[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) {
                    s_scale = rsqrtf(v / (float)dim + eps);
                }
            }
            __syncthreads();
            const float scale = s_scale;
            if (w != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(w);
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int d = threadIdx.x + k * blockDim.x;
                    if (d < dim4) {
                        const float4 vx = cached[k];
                        const float4 vw = __ldg(w4 + d);
                        y4[d] = make_float4(vx.x * scale * vw.x, vx.y * scale * vw.y, vx.z * scale * vw.z, vx.w * scale * vw.w);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int d = threadIdx.x + k * blockDim.x;
                    if (d < dim4) {
                        const float4 vx = cached[k];
                        y4[d] = make_float4(vx.x * scale, vx.y * scale, vx.z * scale, vx.w * scale);
                    }
                }
            }
            return;
        }

        float ss = 0.0f;
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            const float4 v = __ldg(x4 + d);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_sum[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nw) ? s_sum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                s_scale = rsqrtf(v / (float)dim + eps);
            }
        }
        __syncthreads();
        const float scale = s_scale;
        if (w != nullptr) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
                const float4 vx = __ldg(x4 + d);
                const float4 vw = __ldg(w4 + d);
                y4[d] = make_float4(vx.x * scale * vw.x, vx.y * scale * vw.y, vx.z * scale * vw.z, vx.w * scale * vw.w);
            }
        } else {
            for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
                const float4 vx = __ldg(x4 + d);
                y4[d] = make_float4(vx.x * scale, vx.y * scale, vx.z * scale, vx.w * scale);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nw) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            s_scale = rsqrtf(v / (float)dim + eps);
        }
    }
    __syncthreads();
    const float scale = s_scale;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float wt = (w != nullptr) ? w[d] : 1.0f;
        yr[d] = xr[d] * scale * wt;
    }
}

__device__ __forceinline__ void dsv41_rope_cs(
    int pair, int pos_t, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign,
    float* out_c, float* out_s
) {
    const int i0 = pair * 2;
    const double theta_scale = exp(-((double)i0 / (double)n_rot) * log((double)freq_base));
    const double theta_extrap = (double)pos_t * theta_scale;
    const double theta_interp = (double)freq_scale * theta_extrap;
    double theta = theta_interp;
    float mscale = attn_factor;

    if (ext_factor != 0.0f) {
        const float two_pi = 6.28318530717958647692f;
        const float log_base = logf(freq_base);
        const float low_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_fast * two_pi)) / (2.0f * log_base);
        const float high_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_slow * two_pi)) / (2.0f * log_base);
        const float low = fmaxf(0.0f, floorf(low_raw));
        const float high = fminf((float)(n_rot - 1), ceilf(high_raw));
        const float y = ((float)pair - low) / fmaxf(0.001f, high - low);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const double ramp_mix = (double)(ramp * ext_factor);
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const double k = rint(theta * 0.159154943091895335768883763372514362);
    const float theta_red = (float)fma(k, -6.283185307179586231995926937088370323, theta);
    float sn, cs;
    sincosf(theta_red, &sn, &cs);
    *out_c = cs * mscale;
    *out_s = sn * mscale * sin_sign;
}

__global__ void k_rope_dsv41(
    float* __restrict__ x,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pair = threadIdx.x;
    if (h >= n_heads || t >= n_tokens || pair >= (n_rot >> 1)) return;

    const int i0 = pair * 2;
    float c, s;
    dsv41_rope_cs(
        pair, pos[t], n_rot,
        freq_base, freq_scale, ext_factor, attn_factor,
        n_ctx_orig, beta_fast, beta_slow, sin_sign,
        &c, &s
    );

    float* ptr = x + ((size_t)t * n_heads + h) * head_dim + n_nope + i0;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = x0 * c - x1 * s;
    ptr[1] = x0 * s + x1 * c;
}

__global__ void k_rope_dsv41_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads || t >= n_tokens) return;
    const size_t base = ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    const float4* s4 = reinterpret_cast<const float4*>(src + base);
    uint2* d4_out = reinterpret_cast<uint2*>(dst + base);
    const int hd4 = head_dim >> 2;
    const int nope4 = n_nope >> 2;
    const int rot_end4 = (n_nope + n_rot) >> 2;
    const int pos_t = pos[t];

    for (int d4 = threadIdx.x; d4 < hd4; d4 += blockDim.x) {
        const float4 v = __ldg(s4 + d4);
        __half2 h01, h23;
        if (d4 >= nope4 && d4 < rot_end4) {
            const int pair0 = (d4 - nope4) << 1;
            float c0, s0, c1, s1;
            dsv41_rope_cs(
                pair0, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c0, &s0
            );
            dsv41_rope_cs(
                pair0 + 1, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c1, &s1
            );
            h01 = __floats2half2_rn(v.x * c0 - v.y * s0, v.x * s0 + v.y * c0);
            h23 = __floats2half2_rn(v.z * c1 - v.w * s1, v.z * s1 + v.w * c1);
        } else {
            h01 = __floats2half2_rn(v.x, v.y);
            h23 = __floats2half2_rn(v.z, v.w);
        }
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        d4_out[d4] = pack;
    }
}

__global__ void k_rope_q_kv_write_raw_f16(
    float* __restrict__ q,
    float* __restrict__ kv,
    __half* __restrict__ ring,
    const int32_t* __restrict__ pos,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot, int raw_ring_size,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens || b > n_heads) return;

    const int pos_t = pos[t];
    const int half_rot = n_rot >> 1;

    if (b < n_heads) {
        const int pair = threadIdx.x;
        if (pair >= half_rot) return;
        float c, s;
        dsv41_rope_cs(
            pair, pos_t, n_rot,
            freq_base, freq_scale, ext_factor, attn_factor,
            n_ctx_orig, beta_fast, beta_slow, 1.0f,
            &c, &s
        );
        float* ptr = q + ((size_t)t * n_heads + b) * head_dim + n_nope + pair * 2;
        const float x0 = ptr[0];
        const float x1 = ptr[1];
        ptr[0] = x0 * c - x1 * s;
        ptr[1] = x0 * s + x1 * c;
    } else {
        float* kv_t = kv + (size_t)t * head_dim;
        if (threadIdx.x < half_rot) {
            const int pair = threadIdx.x;
            float c, s;
            dsv41_rope_cs(
                pair, pos_t, n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, 1.0f,
                &c, &s
            );
            float* ptr = kv_t + n_nope + pair * 2;
            const float x0 = ptr[0];
            const float x1 = ptr[1];
            ptr[0] = x0 * c - x1 * s;
            ptr[1] = x0 * s + x1 * c;
        }
        __syncthreads();
        const int slot = pos_t % raw_ring_size;
        __half* dst = ring + (size_t)slot * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = __float2half(kv_t[d]);
        }
    }
}

__global__ void k_hc_init(
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * hc * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / ((size_t)hc * dim));
    out[idx] = x[(size_t)t * dim + d];
}

__global__ void k_hc_take0(
    const float* __restrict__ x,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / dim);
    out[idx] = x[((size_t)t * hc) * dim + d];
}

__global__ void k_hc_mix_sinkhorn(
    const float* __restrict__ mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int nt, int sinkhorn_iters, float hc_eps
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nt) return;

    const float* mx = mixes + (size_t)t * 24;
    const float s_pre = scale[0];
    const float s_post = scale[1];
    const float s_comb = scale[2];

    for (int h = 0; h < 4; ++h) {
        const float ap = mx[h] * s_pre + base[h];
        pre_out[t * 4 + h] = (1.0f / (1.0f + expf(-ap))) + hc_eps;

        const float ao = mx[4 + h] * s_post + base[4 + h];
        post_out[t * 4 + h] = 2.0f / (1.0f + expf(-ao));
    }

    float c[16];
    for (int src = 0; src < 4; ++src) {
        float row_max = -1e30f;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            const float v = mx[8 + k] * s_comb + base[8 + k];
            c[k] = v;
            row_max = fmaxf(row_max, v);
        }
        float row_sum = 0.0f;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            c[k] = expf(c[k] - row_max);
            row_sum += c[k];
        }
        const float inv = 1.0f / row_sum;
        for (int dst = 0; dst < 4; ++dst) {
            const int k = src * 4 + dst;
            c[k] = c[k] * inv + hc_eps;
        }
    }

    for (int dst = 0; dst < 4; ++dst) {
        float col_sum = hc_eps;
        for (int src = 0; src < 4; ++src) col_sum += c[src * 4 + dst];
        const float inv = 1.0f / col_sum;
        for (int src = 0; src < 4; ++src) c[src * 4 + dst] *= inv;
    }

    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int src = 0; src < 4; ++src) {
            float row_sum = hc_eps;
            for (int dst = 0; dst < 4; ++dst) row_sum += c[src * 4 + dst];
            const float inv = 1.0f / row_sum;
            for (int dst = 0; dst < 4; ++dst) c[src * 4 + dst] *= inv;
        }
        for (int dst = 0; dst < 4; ++dst) {
            float col_sum = hc_eps;
            for (int src = 0; src < 4; ++src) col_sum += c[src * 4 + dst];
            const float inv = 1.0f / col_sum;
            for (int src = 0; src < 4; ++src) c[src * 4 + dst] *= inv;
        }
    }

    for (int k = 0; k < 16; ++k) {
        comb_out[t * 16 + k] = c[k];
    }
}

__global__ void k_hc_pre(
    const float* __restrict__ x,
    const float* __restrict__ pre,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const int t = (int)(idx / dim);
    float acc = 0.0f;
    for (int h = 0; h < hc; ++h) {
        acc += pre[t * hc + h] * x[((size_t)t * hc + h) * dim + d];
    }
    out[idx] = acc;
}

__global__ void k_hc_post(
    const float* __restrict__ cur,
    const float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ out,
    int nt, int hc, int dim
) {
    const size_t total = (size_t)nt * hc * dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % dim);
    const size_t rem = idx / dim;
    const int dst = (int)(rem % hc);
    const int t = (int)(rem / hc);

    float acc = post[t * hc + dst] * cur[(size_t)t * dim + d];
    for (int src = 0; src < hc; ++src) {
        acc += comb[(t * hc + src) * hc + dst] * residual[((size_t)t * hc + src) * dim + d];
    }
    out[idx] = acc;
}

__global__ void k_hc_post_inplace(
    const float* __restrict__ cur,
    float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int nt, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)nt * dim4;
    if (idx >= total) return;
    const int t = (int)(idx / dim4);
    const int d4 = (int)(idx - (size_t)t * dim4);

    const float4 c = __ldg(reinterpret_cast<const float4*>(cur) + idx);
    float4* res4 = reinterpret_cast<float4*>(residual) + ((size_t)t * 4) * dim4 + d4;
    const float4 r0 = res4[0 * dim4];
    const float4 r1 = res4[1 * dim4];
    const float4 r2 = res4[2 * dim4];
    const float4 r3 = res4[3 * dim4];

    const float* p = post + (size_t)t * 4;
    const float* cb = comb + (size_t)t * 16;
    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        const float pd = p[dst];
        const float c0 = cb[0 * 4 + dst];
        const float c1 = cb[1 * 4 + dst];
        const float c2 = cb[2 * 4 + dst];
        const float c3 = cb[3 * 4 + dst];
        float4 o;
        o.x = pd * c.x + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x;
        o.y = pd * c.y + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y;
        o.z = pd * c.z + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z;
        o.w = pd * c.w + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w;
        res4[dst * dim4] = o;
    }
}

__global__ void k_engram_apply(
    float* __restrict__ x,
    const float* __restrict__ kv_proj,
    const float* __restrict__ egate,
    int nt, int hc, int dim, float rms_eps
) {
    __shared__ float s_x[8], s_k[8], s_dot[8], s_gate;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= hc || t >= nt) return;

    float* xh = x + ((size_t)t * hc + h) * dim;
    const float* kh = kv_proj + ((size_t)t * (hc + 1) + h) * dim;
    const float* val = kv_proj + ((size_t)t * (hc + 1) + hc) * dim;
    const float* eg = egate + (size_t)h * dim;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;

    if ((dim & 3) == 0 && (dim >> 2) <= 5 * (int)blockDim.x) {
        const int dim4 = dim >> 2;
        float4* xh4 = reinterpret_cast<float4*>(xh);
        const float4* kh4 = reinterpret_cast<const float4*>(kh);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* eg4 = reinterpret_cast<const float4*>(eg);

        float4 cached_x[5];
        float sx = 0.0f, sk = 0.0f, sdot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int d = threadIdx.x + k * blockDim.x;
            if (d < dim4) {
                const float4 xv = xh4[d];
                const float4 kv = __ldg(kh4 + d);
                const float4 ev = __ldg(eg4 + d);
                cached_x[k] = xv;
                sx   += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                sk   += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
                sdot += xv.x * kv.x * ev.x + xv.y * kv.y * ev.y + xv.z * kv.z * ev.z + xv.w * kv.w * ev.w;
            }
        }
        sx = warp_reduce_sum(sx);
        sk = warp_reduce_sum(sk);
        sdot = warp_reduce_sum(sdot);
        if (lane == 0) {
            s_x[warp] = sx;
            s_k[warp] = sk;
            s_dot[warp] = sdot;
        }
        __syncthreads();
        if (warp == 0) {
            float vx = warp_reduce_sum(lane < nw ? s_x[lane] : 0.0f);
            float vk = warp_reduce_sum(lane < nw ? s_k[lane] : 0.0f);
            float vd = warp_reduce_sum(lane < nw ? s_dot[lane] : 0.0f);
            if (lane == 0) {
                const float inv_x = rsqrtf(vx / (float)dim + rms_eps);
                const float inv_k = rsqrtf(vk / (float)dim + rms_eps);
                const float dot = vd * inv_x * inv_k / sqrtf((float)dim);
                const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
                const float signed_mag = (dot < 0.0f) ? -mag : mag;
                s_gate = 1.0f / (1.0f + expf(-signed_mag));
            }
        }
        __syncthreads();
        const float gate = s_gate;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int d = threadIdx.x + k * blockDim.x;
            if (d < dim4) {
                const float4 xv = cached_x[k];
                const float4 vv = __ldg(val4 + d);
                xh4[d] = make_float4(xv.x + vv.x * gate, xv.y + vv.y * gate, xv.z + vv.z * gate, xv.w + vv.w * gate);
            }
        }
        return;
    }

    float sx = 0.0f, sk = 0.0f, sdot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float xv = xh[d];
        const float kv = kh[d];
        sx += xv * xv;
        sk += kv * kv;
        sdot += xv * kv * eg[d];
    }
    sx = warp_reduce_sum(sx);
    sk = warp_reduce_sum(sk);
    sdot = warp_reduce_sum(sdot);
    if (lane == 0) {
        s_x[warp] = sx;
        s_k[warp] = sk;
        s_dot[warp] = sdot;
    }
    __syncthreads();

    if (warp == 0) {
        float vx = warp_reduce_sum(lane < nw ? s_x[lane] : 0.0f);
        float vk = warp_reduce_sum(lane < nw ? s_k[lane] : 0.0f);
        float vd = warp_reduce_sum(lane < nw ? s_dot[lane] : 0.0f);
        if (lane == 0) {
            const float inv_x = rsqrtf(vx / (float)dim + rms_eps);
            const float inv_k = rsqrtf(vk / (float)dim + rms_eps);
            const float dot = vd * inv_x * inv_k / sqrtf((float)dim);
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float signed_mag = (dot < 0.0f) ? -mag : mag;
            s_gate = 1.0f / (1.0f + expf(-signed_mag));
        }
    }
    __syncthreads();
    const float gate = s_gate;

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        xh[d] += val[d] * gate;
    }
}

__global__ void k_swiglu_clamp(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n, float limit
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float silu = fminf(g / (1.0f + expf(-g)), limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    out[i] = silu * u;
}

__global__ void k_swiglu_clamp_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out,
    int n, float limit
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = i4 << 2;
    if (base + 3 < n) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(gate) + i4);
        const float4 u = __ldg(reinterpret_cast<const float4*>(up) + i4);
        const float r0 = fminf(g.x / (1.0f + expf(-g.x)), limit) * fminf(fmaxf(u.x, -limit), limit);
        const float r1 = fminf(g.y / (1.0f + expf(-g.y)), limit) * fminf(fmaxf(u.y, -limit), limit);
        const float r2 = fminf(g.z / (1.0f + expf(-g.z)), limit) * fminf(fmaxf(u.z, -limit), limit);
        const float r3 = fminf(g.w / (1.0f + expf(-g.w)), limit) * fminf(fmaxf(u.w, -limit), limit);
        const __half2 h01 = __floats2half2_rn(r0, r1);
        const __half2 h23 = __floats2half2_rn(r2, r3);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(out)[i4] = pack;
    } else {
        for (int i = base; i < n && i < base + 4; ++i) {
            const float g = gate[i];
            const float silu = fminf(g / (1.0f + expf(-g)), limit);
            const float u = fminf(fmaxf(up[i], -limit), limit);
            out[i] = __float2half(silu * u);
        }
    }
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= s;
}

__global__ void k_moe_route(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= nt) return;

    const float* row = logits + (size_t)t * n_exp;
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    __shared__ uint32_t s_ids[16];
    __shared__ float s_wts[16];

    for (int e = lane; e < n_exp; e += 32) {
        const float lv = row[e];
        const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
        const float pr = sqrtf(sp);
        s_probs[e] = pr;
        s_sel[e] = pr + ((bias != nullptr) ? bias[e] : 0.0f);
    }
    __syncwarp();

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = 0x7fffffff;
        for (int e = lane; e < n_exp; e += 32) {
            const float v = s_sel[e];
            if (v > best_v) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_sel[best_e] = -1e38f;
            s_ids[k] = (uint32_t)best_e;
            const float pr = s_probs[best_e];
            s_wts[k] = pr;
            w_sum += pr;
        }
        __syncwarp();
    }
    if (lane == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[t * top_k + k] = s_ids[k];
            out_weights[t * top_k + k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

__global__ void k_moe_route_fast(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int nt, int n_exp, int top_k, float w_scale
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + (size_t)t * n_exp;
    float pr[4], sel[4];
    int eidx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 128;
        eidx[i] = e;
        if (e < n_exp) {
            const float lv = __ldg(row + e);
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            const float p = sqrtf(sp);
            pr[i] = p;
            sel[i] = p + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
        } else {
            pr[i] = 0.0f;
            sel[i] = -1e38f;
        }
    }

    __shared__ float s_wv[4];
    __shared__ int s_we[4];
    __shared__ float s_wp[4];
    __shared__ int s_best_e;
    __shared__ uint32_t s_ids[16];
    __shared__ float s_wts[16];

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = sel[0];
        int best_e = eidx[0];
        float best_p = pr[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sel[i] > best_v) {
                best_v = sel[i];
                best_e = eidx[i];
                best_p = pr[i];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_wv[warp] = best_v;
            s_we[warp] = best_e;
            s_wp[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0];
            int ge = s_we[0];
            float gp = s_wp[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_we[w] < ge)) {
                    gv = s_wv[w];
                    ge = s_we[w];
                    gp = s_wp[w];
                }
            }
            s_best_e = ge;
            s_ids[k] = (uint32_t)ge;
            s_wts[k] = gp;
            w_sum += gp;
        }
        __syncthreads();
        const int picked = s_best_e;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eidx[i] == picked) sel[i] = -1e38f;
        }
    }
    if (tid == 0) {
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[t * top_k + k] = s_ids[k];
            out_weights[t * top_k + k] = (s_wts[k] / denom) * w_scale;
        }
    }
}

__global__ void k_kv_write_raw_f16(
    const float* __restrict__ kv,
    __half* __restrict__ ring,
    const int32_t* __restrict__ pos,
    int nt, int head_dim, int ring_size
) {
    const size_t total = (size_t)nt * head_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % head_dim);
    const int t = (int)(idx / head_dim);
    const int slot = pos[t] % ring_size;
    ring[(size_t)slot * head_dim + d] = __float2half(kv[idx]);
}

__global__ void k_compress_r2_finish(
    const float* __restrict__ state_kv,
    const float* __restrict__ state_score,
    const float* __restrict__ chunk_kv,
    const float* __restrict__ chunk_score,
    const float* __restrict__ comp_norm,
    float* __restrict__ out_latent,
    int start_pos, int nt, int head_dim, float rms_eps
) {
    __shared__ float s_sum[8];
    const int out_idx = blockIdx.x;
    const int t1 = (start_pos % 2 == 0) ? (2 * out_idx + 1) : (2 * out_idx);
    if (t1 >= nt) return;
    const int t0 = t1 - 1;

    const float* kv0 = (t0 >= 0) ? (chunk_kv + (size_t)t0 * head_dim)
                                 : (state_kv + (size_t)((start_pos - 1) & 1) * head_dim);
    const float* sc0 = (t0 >= 0) ? (chunk_score + (size_t)t0 * head_dim)
                                 : (state_score + (size_t)((start_pos - 1) & 1) * head_dim);
    const float* kv1 = chunk_kv + (size_t)t1 * head_dim;
    const float* sc1 = chunk_score + (size_t)t1 * head_dim;
    float* dst = out_latent + (size_t)out_idx * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float s0 = sc0[d], s1 = sc1[d];
        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
        const float inv = 1.0f / (e0 + e1);
        const float v = kv0[d] * (e0 * inv) + kv1[d] * (e1 * inv);
        dst[d] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = warp_reduce_sum(lane < (blockDim.x >> 5) ? s_sum[lane] : 0.0f);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)head_dim + rms_eps);
    }
    __syncthreads();
    const float scale = s_sum[0];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = dst[d] * scale * comp_norm[d];
    }
}

__global__ void k_pack_comp_cache_f16(
    const float* __restrict__ comp,
    const float* __restrict__ ik,
    __half* __restrict__ comp_cache,
    int first_row, int n_blocks, int head_dim, int idx_dim, int stride
) {
    const int total = n_blocks * stride;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int b = idx / stride;
    const int col = idx - b * stride;
    const float v = (col < head_dim)
        ? comp[(size_t)b * head_dim + col]
        : ik[(size_t)b * idx_dim + (col - head_dim)];
    comp_cache[(size_t)(first_row + b) * stride + col] = __float2half(v);
}

__global__ void k_lightning_indexer_score(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int idx_dim, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    bool active = (j < max_n_comp) && (j < n_visible[t]);
    if (active && cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int* cb = cand_blocks + (size_t)t * n_cand_blocks;
        bool ok = false;
        for (int b = 0; b < n_cand_blocks; ++b) {
            if (cb[b] == blk) {
                ok = true;
                break;
            }
        }
        if (!ok) active = false;
    }

    const float* iq_t = iq + (size_t)t * n_ih * idx_dim;
    const float* iw_t = iw + (size_t)t * n_ih;

    if (n_ih <= 32 && idx_dim == 128) {
        __shared__ float s_iq[32][64];
        __shared__ float s_iw[32];
        if (threadIdx.x < 32) {
            s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw_t[threadIdx.x] : 0.0f;
        }
        float dp[32];
        #pragma unroll
        for (int h = 0; h < 32; ++h) dp[h] = 0.0f;

        for (int pass = 0; pass < 2; ++pass) {
            const int d0 = pass * 64;
            for (int h = 0; h < n_ih; ++h) {
                s_iq[h][threadIdx.x] = iq_t[(size_t)h * 128 + d0 + threadIdx.x];
            }
            for (int h = n_ih; h < 32; ++h) {
                s_iq[h][threadIdx.x] = 0.0f;
            }
            __syncthreads();
            if (active) {
                const __half2* ik2 = reinterpret_cast<const __half2*>(
                    comp_cache + (size_t)j * comp_stride + head_dim + d0
                );
                #pragma unroll 1
                for (int u = 0; u < 32; ++u) {
                    const float2 kf = __half22float2(ik2[u]);
                    const int d = u * 2;
                    #pragma unroll
                    for (int h = 0; h < 32; ++h) {
                        dp[h] += s_iq[h][d] * kf.x + s_iq[h][d + 1] * kf.y;
                    }
                }
            }
            if (pass == 0) __syncthreads();
        }

        if (j < max_n_comp) {
            if (!active) {
                scores[(size_t)t * max_n_comp + j] = -INFINITY;
            } else {
                float s = 0.0f;
                #pragma unroll
                for (int h = 0; h < 32; ++h) {
                    if (dp[h] > 0.0f) s += dp[h] * s_iw[h];
                }
                scores[(size_t)t * max_n_comp + j] = s;
            }
        }
        return;
    }

    if (j >= max_n_comp) return;
    if (!active) {
        scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }
    const __half* ik = comp_cache + (size_t)j * comp_stride + head_dim;
    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float* qh = iq_t + h * idx_dim;
        float dp = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < idx_dim; ++d) {
            dp += qh[d] * __half2float(ik[d]);
        }
        if (dp > 0.0f) {
            s += dp * iw_t[h];
        }
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_fill_neg_inf(float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = -INFINITY;
}

__global__ void k_indexer_reduce_relu_w(
    const float* __restrict__ dots,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int c0, int tile_n
) {
    __shared__ float s_iw[32];
    __shared__ uint32_t s_blk_mask[64];
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int blk0 = (cand_bs > 0) ? (c0 / cand_bs) : 0;
    if (threadIdx.x < 32) {
        s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw[(size_t)t * n_ih + threadIdx.x] : 0.0f;
    }
    if (cand_blocks != nullptr) {
        s_blk_mask[threadIdx.x] = 0u;
    }
    __syncthreads();
    if (cand_blocks != nullptr) {
        const int32_t* cb = cand_blocks + (size_t)t * n_cand_blocks;
        for (int b = threadIdx.x; b < n_cand_blocks; b += 64) {
            const int blk = cb[b];
            const int rel = blk - blk0;
            if (blk >= 0 && rel >= 0 && rel < 2048) {
                atomicOr(&s_blk_mask[rel >> 5], 1u << (rel & 31));
            }
        }
        __syncthreads();
    }

    const int cj = blockIdx.x * blockDim.x + threadIdx.x;
    if (cj >= tile_n) return;
    const int j = c0 + cj;
    if (j >= n_visible[t]) {
        scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }
    if (cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int rel = blk - blk0;
        bool ok = false;
        if (rel >= 0 && rel < 2048) {
            ok = ((s_blk_mask[rel >> 5] >> (rel & 31)) & 1u) != 0u;
        } else {
            const int32_t* cb = cand_blocks + (size_t)t * n_cand_blocks;
            for (int b = 0; b < n_cand_blocks; ++b) {
                if (cb[b] == blk) {
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            scores[(size_t)t * max_n_comp + j] = -INFINITY;
            return;
        }
    }

    const float* base = dots + (size_t)t * n_ih * tile_n + cj;
    float s = 0.0f;
    #pragma unroll 4
    for (int h = 0; h < n_ih; ++h) {
        const float d = __ldg(base + (size_t)h * tile_n);
        if (d > 0.0f) s += d * s_iw[h];
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_lightning_indexer_score_cand(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int idx_dim, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int c_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_cand = n_cand_blocks * cand_bs;

    int j = -1;
    if (c_idx < total_cand) {
        const int b_slot = c_idx / cand_bs;
        const int b_off = c_idx - b_slot * cand_bs;
        const int blk = cand_blocks[(size_t)t * n_cand_blocks + b_slot];
        if (blk >= 0) {
            const int jj = blk * cand_bs + b_off;
            if (jj < max_n_comp && jj < n_visible[t]) {
                j = jj;
            }
        }
    }

    const float* iq_t = iq + (size_t)t * n_ih * idx_dim;
    const float* iw_t = iw + (size_t)t * n_ih;

    if (n_ih <= 32 && idx_dim == 128) {
        __shared__ float s_iq[32][64];
        __shared__ float s_iw[32];
        if (threadIdx.x < 32) {
            s_iw[threadIdx.x] = (threadIdx.x < n_ih) ? iw_t[threadIdx.x] : 0.0f;
        }
        float dp[32];
        #pragma unroll
        for (int h = 0; h < 32; ++h) dp[h] = 0.0f;

        for (int pass = 0; pass < 2; ++pass) {
            const int d0 = pass * 64;
            for (int h = 0; h < n_ih; ++h) {
                s_iq[h][threadIdx.x] = iq_t[(size_t)h * 128 + d0 + threadIdx.x];
            }
            for (int h = n_ih; h < 32; ++h) {
                s_iq[h][threadIdx.x] = 0.0f;
            }
            __syncthreads();
            if (j >= 0) {
                const __half2* ik2 = reinterpret_cast<const __half2*>(
                    comp_cache + (size_t)j * comp_stride + head_dim + d0
                );
                #pragma unroll 1
                for (int u = 0; u < 32; ++u) {
                    const float2 kf = __half22float2(ik2[u]);
                    const int d = u * 2;
                    #pragma unroll
                    for (int h = 0; h < 32; ++h) {
                        dp[h] += s_iq[h][d] * kf.x + s_iq[h][d + 1] * kf.y;
                    }
                }
            }
            if (pass == 0) __syncthreads();
        }

        if (j >= 0) {
            float s = 0.0f;
            #pragma unroll
            for (int h = 0; h < 32; ++h) {
                if (dp[h] > 0.0f) s += dp[h] * s_iw[h];
            }
            scores[(size_t)t * max_n_comp + j] = s;
        }
        return;
    }

    if (j < 0) return;
    const __half* ik = comp_cache + (size_t)j * comp_stride + head_dim;
    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float* qh = iq_t + h * idx_dim;
        float dp = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < idx_dim; ++d) {
            dp += qh[d] * __half2float(ik[d]);
        }
        if (dp > 0.0f) {
            s += dp * iw_t[h];
        }
    }
    scores[(size_t)t * max_n_comp + j] = s;
}

__global__ void k_lightning_indexer_score_fast(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= max_n_comp) return;

    bool active = (j < n_visible[t]);
    if (active && cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int* cb = cand_blocks + (size_t)t * n_cand_blocks;
        bool ok = false;
        for (int b = 0; b < n_cand_blocks; ++b) {
            if (cb[b] == blk) {
                ok = true;
                break;
            }
        }
        if (!ok) active = false;
    }
    if (!active) {
        if (lane == 0) scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }

    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(comp_cache + (size_t)j * comp_stride + head_dim) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t)t * n_ih * 128);
    const float* iw_t = iw + (size_t)t * n_ih;

    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float4 qv = __ldg(iq4 + (size_t)h * 32 + lane);
        const float dp = warp_reduce_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y);
        if (lane == 0 && dp > 0.0f) {
            s += dp * __ldg(iw_t + h);
        }
    }
    if (lane == 0) {
        scores[(size_t)t * max_n_comp + j] = s;
    }
}

__global__ void k_lightning_indexer_score_cand_fast(
    const float* __restrict__ iq,
    const __half* __restrict__ comp_cache,
    const float* __restrict__ iw,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ cand_blocks,
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,
    int nt, int max_n_comp, int n_ih, int comp_stride, int head_dim
) {
    const int t = blockIdx.y;
    if (t >= nt) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_idx = blockIdx.x * 4 + warp;
    const int total_cand = n_cand_blocks * cand_bs;
    if (c_idx >= total_cand) return;

    const int b_slot = c_idx / cand_bs;
    const int b_off = c_idx - b_slot * cand_bs;
    const int blk = cand_blocks[(size_t)t * n_cand_blocks + b_slot];
    if (blk < 0) return;
    const int j = blk * cand_bs + b_off;
    if (j >= max_n_comp || j >= n_visible[t]) return;

    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(comp_cache + (size_t)j * comp_stride + head_dim) + lane);
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t)t * n_ih * 128);
    const float* iw_t = iw + (size_t)t * n_ih;

    float s = 0.0f;
    for (int h = 0; h < n_ih; ++h) {
        const float4 qv = __ldg(iq4 + (size_t)h * 32 + lane);
        const float dp = warp_reduce_sum(qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y);
        if (lane == 0 && dp > 0.0f) {
            s += dp * __ldg(iw_t + h);
        }
    }
    if (lane == 0) {
        scores[(size_t)t * max_n_comp + j] = s;
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__global__ void k_cand_pool_topk(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_visible,
    float* __restrict__ bmax_buf,
    int32_t* __restrict__ cand_blocks_out,
    int nt, int max_n_comp, int bs, int top_k_blocks, int n_cand_out
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int nv = n_visible[t];
    const int n_blk_vis = (nv > 0) ? ((nv - 1) / bs + 1) : 0;
    const int k_keep = min(top_k_blocks, n_blk_vis);
    const int n_blk_max = (max_n_comp + bs - 1) / bs;

    int32_t* out = cand_blocks_out + (size_t)t * n_cand_out;
    if (n_blk_vis <= top_k_blocks) {
        for (int b = threadIdx.x; b < n_cand_out; b += blockDim.x) {
            out[b] = (b < n_blk_vis) ? b : -1;
        }
        return;
    }

    float* bmax = bmax_buf + (size_t)t * n_blk_max;

    for (int b = threadIdx.x; b < n_blk_max; b += blockDim.x) {
        if (b >= n_blk_vis) {
            bmax[b] = -INFINITY;
        } else {
            float m = -INFINITY;
            const int end = min((b + 1) * bs, nv);
            for (int j = b * bs; j < end; ++j) {
                m = fmaxf(m, scores[(size_t)t * max_n_comp + j]);
            }
            if (b == (nv - 1) / bs) {
                m += 1e30f;
            }
            bmax[b] = m;
        }
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt_gt;
    __shared__ uint32_t s_eq_off[256];

    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)k_keep;
        s_cnt_gt = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t match_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int b = threadIdx.x; b < n_blk_vis; b += blockDim.x) {
            const uint32_t key = f32_to_sortable_u32(bmax[b]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint32_t cnt = 0u;
            const uint32_t rem = s_rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t h = s_hist[bucket];
                if (cnt + h >= rem) {
                    s_prefix = prefix | ((uint32_t)bucket << shift);
                    s_rem = rem - cnt;
                    break;
                }
                cnt += h;
            }
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    const int tid = threadIdx.x;
    const int chunk = (n_blk_vis + 255) >> 8;
    const int b0 = tid * chunk;
    const int b1 = min(n_blk_vis, b0 + chunk);

    uint32_t my_eq = 0u;
    for (int b = b0; b < b1; ++b) {
        const uint32_t key = f32_to_sortable_u32(bmax[b]);
        if (key > pivot) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if ((int)pos < k_keep) out[pos] = b;
        } else if (key == pivot) {
            ++my_eq;
        }
    }
    s_eq_off[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t c = s_eq_off[i];
            s_eq_off[i] = sum;
            sum += c;
        }
    }
    __syncthreads();

    const int cnt_gt = (int)s_cnt_gt;
    const int rem_ties = k_keep - cnt_gt;
    if (rem_ties > 0) {
        uint32_t off = s_eq_off[tid];
        for (int b = b0; b < b1; ++b) {
            if (f32_to_sortable_u32(bmax[b]) == pivot) {
                if ((int)off < rem_ties) {
                    out[cnt_gt + (int)off] = b;
                }
                ++off;
            }
        }
    }
    for (int k = k_keep + tid; k < n_cand_out; k += blockDim.x) {
        out[k] = -1;
    }
}

__global__ void k_indexer_topk_sort(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_visible,
    int32_t* __restrict__ topk_out,
    int nt, int max_n_comp, int top_k
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int nv = min(n_visible[t], max_n_comp);
    const int k_sel = min(top_k, max_n_comp);
    int32_t* out = topk_out + (size_t)t * top_k;

    if (nv <= k_sel) {
        for (int i = threadIdx.x; i < k_sel; i += blockDim.x) {
            out[i] = (i < nv) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt_gt;
    __shared__ uint32_t s_eq_off[256];
    __shared__ int32_t s_picked[512];

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)k_sel;
        s_cnt_gt = 0u;
    }
    for (int i = tid; i < 512; i += 256) {
        s_picked[i] = 0x7fffffff;
    }
    __syncthreads();

    const float* sc = scores + (size_t)t * max_n_comp;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t match_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < nv; j += 256) {
            const uint32_t key = f32_to_sortable_u32(sc[j]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cnt = 0u;
            const uint32_t rem = s_rem;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t h = s_hist[bucket];
                if (cnt + h >= rem) {
                    s_prefix = prefix | ((uint32_t)bucket << shift);
                    s_rem = rem - cnt;
                    break;
                }
                cnt += h;
            }
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    const int chunk = (nv + 255) >> 8;
    const int j0 = tid * chunk;
    const int j1 = min(nv, j0 + chunk);

    uint32_t my_eq = 0u;
    for (int j = j0; j < j1; ++j) {
        const uint32_t key = f32_to_sortable_u32(sc[j]);
        if (key > pivot) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if ((int)pos < k_sel) s_picked[pos] = j;
        } else if (key == pivot) {
            ++my_eq;
        }
    }
    s_eq_off[tid] = my_eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0u;
        for (int i = 0; i < 256; ++i) {
            const uint32_t c = s_eq_off[i];
            s_eq_off[i] = sum;
            sum += c;
        }
    }
    __syncthreads();

    const int cnt_gt = (int)s_cnt_gt;
    const int rem_ties = k_sel - cnt_gt;
    if (rem_ties > 0) {
        uint32_t off = s_eq_off[tid];
        for (int j = j0; j < j1; ++j) {
            if (f32_to_sortable_u32(sc[j]) == pivot) {
                if ((int)off < rem_ties) {
                    s_picked[cnt_gt + (int)off] = j;
                }
                ++off;
            }
        }
    }
    __syncthreads();

    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = 2 * tid - (tid & (stride - 1));
            const int j = i + stride;
            const bool dir = ((i & size) == 0);
            const int32_t a = s_picked[i];
            const int32_t b = s_picked[j];
            if ((a > b) == dir) {
                s_picked[i] = b;
                s_picked[j] = a;
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_sel; i += 256) {
        out[i] = s_picked[i];
    }
}

__global__ void k_gather_attn_kv_f16(
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    __half* __restrict__ kv_dst,
    int B, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, int stride_k
) {
    const int j = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= B || j >= stride_k) return;

    const int cur_pos = pos[b];
    const int raw_start = max(0, cur_pos - swa_window + 1);
    const int n_raw = cur_pos - raw_start + 1;

    const __half* src = nullptr;
    if (j < n_raw) {
        const int slot = (raw_start + j) % raw_ring_size;
        src = raw_ring + (size_t)slot * head_dim;
    } else if (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr) {
        const int c_idx = j - n_raw;
        const int lim = min(n_visible[b], k_sel);
        if (c_idx < lim) {
            const int row = topk_ids[(size_t)b * k_sel + c_idx];
            if (row >= 0) {
                src = comp_cache + (size_t)row * comp_stride;
            }
        }
    }

    uint4* dst4 = reinterpret_cast<uint4*>(kv_dst + ((size_t)b * stride_k + j) * head_dim);
    const int d8 = head_dim >> 3;
    if (src != nullptr) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = z;
        }
    }
}

__global__ void k_attn_softmax_sinks_f16(
    const float* __restrict__ scores,
    const float* __restrict__ attn_sinks,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    __half* __restrict__ probs_f16,
    int B, int n_head, int swa_window, int k_sel, int stride_k, int has_comp
) {
    __shared__ float s_tmp[4];
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || b >= B) return;

    const int cur_pos = pos[b];
    const int raw_start = max(0, cur_pos - swa_window + 1);
    const int n_raw = cur_pos - raw_start + 1;
    const int lim = (has_comp && topk_ids != nullptr && n_visible != nullptr) ? min(n_visible[b], k_sel) : 0;
    const int n_tot = n_raw + lim;
    const int32_t* row_ids = (lim > 0) ? (topk_ids + (size_t)b * k_sel) : nullptr;

    const float* s_row = scores + ((size_t)b * n_head + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t)b * n_head + h) * stride_k;
    const float sink = attn_sinks[h];

    float mx = sink;
    for (int j = threadIdx.x; j < n_tot; j += blockDim.x) {
        bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
        if (valid) {
            mx = fmaxf(mx, s_row[j]);
        }
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_tmp[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_tmp[0] = v;
    }
    __syncthreads();
    const float m_max = s_tmp[0];

    float l_sum = 0.0f;
    for (int j = threadIdx.x; j < n_tot; j += blockDim.x) {
        bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
        if (valid) {
            l_sum += expf(s_row[j] - m_max);
        }
    }
    l_sum = warp_reduce_sum(l_sum);
    if (lane == 0) s_tmp[warp] = l_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_tmp[0] = 1.0f / (v + expf(sink - m_max));
    }
    __syncthreads();
    const float inv_l = s_tmp[0];

    for (int j = threadIdx.x; j < stride_k; j += blockDim.x) {
        float pv = 0.0f;
        if (j < n_tot) {
            bool valid = (j < n_raw) || (row_ids[j - n_raw] >= 0);
            if (valid) {
                pv = expf(s_row[j] - m_max) * inv_l;
            }
        }
        p_row[j] = __float2half(pv);
    }
}

__global__ void k_gather_raw_span_f16(
    const __half* __restrict__ raw_ring,
    __half* __restrict__ kv_dst,
    int span_start, int span_len, int stride_k, int head_dim, int raw_ring_size
) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    if (j >= stride_k) return;

    uint4* dst4 = reinterpret_cast<uint4*>(kv_dst + (size_t)j * head_dim);
    const int d8 = head_dim >> 3;
    if (j < span_len) {
        const int slot = (span_start + j) % raw_ring_size;
        const uint4* src4 = reinterpret_cast<const uint4*>(raw_ring + (size_t)slot * head_dim);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < d8; i += blockDim.x) {
            dst4[i] = z;
        }
    }
}

__global__ void k_attn_softmax_sinks_swa_f16(
    const float* __restrict__ scores,
    const float* __restrict__ attn_sinks,
    const int32_t* __restrict__ pos,
    __half* __restrict__ probs_f16,
    int B, int n_head, int swa_window, int span_start, int span_len, int stride_k
) {
    __shared__ float s_tmp[4];
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || b >= B) return;

    const int cur_pos = pos[b];
    const int raw_start = max(0, cur_pos - swa_window + 1);
    const int j_lo = max(0, raw_start - span_start);
    const int j_hi = min(span_len - 1, cur_pos - span_start);

    const float* s_row = scores + ((size_t)b * n_head + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t)b * n_head + h) * stride_k;
    const float sink = attn_sinks[h];

    float mx = sink;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        mx = fmaxf(mx, s_row[j]);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_tmp[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_tmp[0] = v;
    }
    __syncthreads();
    const float m_max = s_tmp[0];

    float l_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        l_sum += expf(s_row[j] - m_max);
    }
    l_sum = warp_reduce_sum(l_sum);
    if (lane == 0) s_tmp[warp] = l_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? s_tmp[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_tmp[0] = 1.0f / (v + expf(sink - m_max));
    }
    __syncthreads();
    const float inv_l = s_tmp[0];

    for (int j = threadIdx.x; j < stride_k; j += blockDim.x) {
        float pv = 0.0f;
        if (j >= j_lo && j <= j_hi) {
            pv = expf(s_row[j] - m_max) * inv_l;
        }
        p_row[j] = __float2half(pv);
    }
}

__global__ void k_dsv41_attn_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][512];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_warps = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || t >= nt) return;

    const float* q_ptr = q + ((size_t)t * n_head + h) * head_dim;
    float q_r[16];
    float acc[16];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        q_r[2 * u]     = q_ptr[d];
        q_r[2 * u + 1] = q_ptr[d + 1];
        acc[2 * u]     = 0.0f;
        acc[2 * u + 1] = 0.0f;
    }

    float m = (warp == 0) ? attn_sinks[h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;

    const int cur_pos = pos[t];
    const int raw_start = max(0, cur_pos - swa_window + 1);

    for (int p = raw_start + warp; p <= cur_pos; p += n_warps) {
        const __half2* k2 = reinterpret_cast<const __half2*>(raw_ring + (size_t)(p % raw_ring_size) * head_dim);
        float k_r[16];
        float dp = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
            k_r[2 * u]     = kf.x;
            k_r[2 * u + 1] = kf.y;
            dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
        }
        const float score = warp_reduce_sum(dp) * kq_scale;
        const float m_new = fmaxf(m, score);
        const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float exp_s = expf(score - m_new);
        l = l * exp_m + exp_s;
        m = m_new;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
        }
    }

    if (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr) {
        const int nv = n_visible[t];
        const int lim = min(nv, k_sel);
        const int32_t* row_ids = topk_ids + (size_t)t * k_sel;
        for (int idx = warp; idx < lim; idx += n_warps) {
            const int row = row_ids[idx];
            if (row < 0) continue;
            const __half2* k2 = reinterpret_cast<const __half2*>(comp_cache + (size_t)row * comp_stride);
            float k_r[16];
            float dp = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
            const float score = warp_reduce_sum(dp) * kq_scale;
            const float m_new = fmaxf(m, score);
            const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float exp_s = expf(score - m_new);
            l = l * exp_m + exp_s;
            m = m_new;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
            }
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        s_acc[warp][d]     = acc[2 * u];
        s_acc[warp][d + 1] = acc[2 * u + 1];
    }
    __syncthreads();

    float m_g = s_m[0];
    for (int w = 1; w < n_warps; ++w) m_g = fmaxf(m_g, s_m[w]);
    float ew[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        ew[w] = (w < n_warps && s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
        l_tot += (w < n_warps) ? (ew[w] * s_l[w]) : 0.0f;
    }
    const float inv_l = 1.0f / l_tot;

    float* out_ptr = out + ((size_t)t * n_head + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < n_warps; ++w) v += ew[w] * s_acc[w][d];
        out_ptr[d] = v * inv_l;
    }
}

struct __align__(8) block_q8_1_dsv {
    float2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ uint16_t load_u16_aligned2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t load_u32_aligned2(const uint8_t* p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ int apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t msb = ones << 7;
    const uint32_t mask = (msb - ones) | msb;
    return (int)((g ^ mask) + ones);
}

__global__ void k_quantize_q8_1(
    const float* __restrict__ x,
    uint8_t* __restrict__ q8_1_out,
    int rows, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) return;

    const float v = x[(size_t)blk_idx * 32 + lane];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);

    block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_hc_pre_rms_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ pre,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int nt, int dim, float eps, int take0
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int t = blockIdx.x;
    if (t >= nt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* x0 = x + ((size_t)t * 4 + 0) * dim;
    const float* x1 = x0 + dim;
    const float* x2 = x1 + dim;
    const float* x3 = x2 + dim;
    float p0 = 1.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (!take0) {
        p0 = pre[t * 4 + 0];
        p1 = pre[t * 4 + 1];
        p2 = pre[t * 4 + 2];
        p3 = pre[t * 4 + 3];
    }

    float vals[10];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            float v;
            if (take0) {
                v = __ldg(x0 + d);
            } else {
                v = p0 * __ldg(x0 + d) + p1 * __ldg(x1 + d) + p2 * __ldg(x2 + d) + p3 * __ldg(x3 + d);
            }
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)t * dim) : nullptr;
    block_q8_1_dsv* yq_row = (y_q8_1 != nullptr) ? (reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)t * nb32) : nullptr;

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * __ldg(w + d);
            if (yf_row != nullptr) yf_row[d] = yv;
            if (yq_row != nullptr) {
                const float amax = warp_reduce_max(fabsf(yv));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(yv * id);
                q = max(-127, min(127, q));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_dsv* out = yq_row + blk;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
        }
    }
}

__global__ void k_rms_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_scale;
    const int r = blockIdx.x;
    if (r >= rows) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* xr = x + (size_t)r * dim;
    float vals[5];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const float v = __ldg(xr + blk * 32 + lane);
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)r * dim) : nullptr;
    block_q8_1_dsv* yq_row = reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)r * nb32;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int blk = warp + k * 8;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * ((w != nullptr) ? __ldg(w + d) : 1.0f);
            if (yf_row != nullptr) yf_row[d] = yv;
            const float amax = warp_reduce_max(fabsf(yv));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(yv * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = yq_row + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
    }
}

__global__ void k_rope_dsv41_to_q8_1(
    const float* __restrict__ x,
    const int32_t* __restrict__ pos,
    uint8_t* __restrict__ q8_1_out,
    int n_tokens, int n_heads, int head_dim, int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float sin_sign
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int blks_per_head = head_dim >> 5;
    const int total_blks = n_tokens * n_heads * blks_per_head;
    if (blk_idx >= total_blks) return;

    float v = __ldg(x + (size_t)blk_idx * 32 + lane);
    const int b_in_head = blk_idx % blks_per_head;
    const int nope_blks = n_nope >> 5;
    if (b_in_head >= nope_blks) {
        const int ht = blk_idx / blks_per_head;
        const int t = ht / n_heads;
        const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
        if (pair < (n_rot >> 1)) {
            float c, s;
            dsv41_rope_cs(
                pair, pos[t], n_rot,
                freq_base, freq_scale, ext_factor, attn_factor,
                n_ctx_orig, beta_fast, beta_slow, sin_sign,
                &c, &s
            );
            const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
            v = ((lane & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        }
    }

    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);

    block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_attn_mqa_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale, int split_kv
) {
    __shared__ __half s_kv[8][512];
    __shared__ uint8_t s_valid[8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + warp;
    const int split_id = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= nt) return;

    const int cur_pos = pos[t];
    const int raw_start = max(0, cur_pos - swa_window + 1);
    const int n_raw = cur_pos - raw_start + 1;
    const int n_comp = (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr)
        ? min(n_visible[t], k_sel)
        : 0;
    const int n_total = n_raw + n_comp;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* row_ids = (n_comp > 0) ? (topk_ids + (size_t)t * k_sel) : nullptr;

    float q_r[16];
    float acc[16];
    if (h < n_head) {
        const float2* q2 = reinterpret_cast<const float2*>(q + ((size_t)t * n_head + h) * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 qv = __ldg(q2 + u * 32 + lane);
            q_r[2 * u]     = qv.x;
            q_r[2 * u + 1] = qv.y;
            acc[2 * u]     = 0.0f;
            acc[2 * u + 1] = 0.0f;
        }
    }

    float m = (split_id == 0 && h < n_head) ? attn_sinks[h] : -INFINITY;
    float l = (split_id == 0 && h < n_head) ? 1.0f : 0.0f;

    const int load_r = warp;
    const int load_c = lane;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (load_r < k_cnt) {
            const int k_idx = k0 + load_r;
            const __half* src = nullptr;
            if (k_idx < n_raw) {
                src = raw_ring + (size_t)((raw_start + k_idx) % raw_ring_size) * head_dim;
            } else {
                const int row = row_ids[k_idx - n_raw];
                if (row >= 0) {
                    src = comp_cache + (size_t)row * comp_stride;
                }
            }
            if (load_c == 0) s_valid[load_r] = (src != nullptr) ? 1u : 0u;
            if (src != nullptr) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                uint4* d4 = reinterpret_cast<uint4*>(&s_kv[load_r][0]);
                d4[load_c]      = __ldg(s4 + load_c);
                d4[load_c + 32] = __ldg(s4 + load_c + 32);
            }
        }
        __syncthreads();

        if (h < n_head) {
            for (int r = 0; r < k_cnt; ++r) {
                if (!s_valid[r]) continue;
                const __half2* k2 = reinterpret_cast<const __half2*>(&s_kv[r][0]);
                float dp = 0.0f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 kf = __half22float2(k2[u * 32 + lane]);
                    dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
                }
                const float score = warp_reduce_sum(dp) * kq_scale;
                const float m_new = fmaxf(m, score);
                const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float exp_s = expf(score - m_new);
                l = l * exp_m + exp_s;
                m = m_new;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 kf = __half22float2(k2[u * 32 + lane]);
                    acc[2 * u]     = acc[2 * u] * exp_m + kf.x * exp_s;
                    acc[2 * u + 1] = acc[2 * u + 1] * exp_m + kf.y * exp_s;
                }
            }
        }
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (h >= n_head) return;

    if (split_kv == 1) {
        const float inv_l = 1.0f / l;
        float2* out2 = reinterpret_cast<float2*>(part_acc + ((size_t)t * n_head + h) * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            out2[u * 32 + lane] = make_float2(acc[2 * u] * inv_l, acc[2 * u + 1] * inv_l);
        }
    } else {
        const size_t slot = ((size_t)t * n_head + h) * (size_t)split_kv + (size_t)split_id;
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        float2* dst2 = reinterpret_cast<float2*>(part_acc + slot * head_dim);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            dst2[u * 32 + lane] = make_float2(acc[2 * u], acc[2 * u + 1]);
        }
    }
}

__global__ void k_dsv41_attn_split_reduce(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const int32_t* __restrict__ pos,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int nt, int n_head, int head_dim, int split_kv,
    int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    __shared__ float s_ew[16];
    __shared__ float s_inv_l;

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= nt) return;

    const size_t base_slot = ((size_t)t * n_head + h) * (size_t)split_kv;
    if (threadIdx.x == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            m_g = fmaxf(m_g, part_m[base_slot + s]);
        }
        float l_tot = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float ls = part_l[base_slot + s];
            const float w = (ls > 0.0f) ? expf(part_m[base_slot + s] - m_g) : 0.0f;
            s_ew[s] = w;
            l_tot += w * ls;
        }
        s_inv_l = 1.0f / l_tot;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nope_blks = n_nope >> 5;
    const int blks_per_head = head_dim >> 5;
    const int pos_t = (out_q8_1 != nullptr) ? pos[t] : 0;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int b_in_head = warp * 2 + p;
        const int d = b_in_head * 32 + lane;
        float v = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float w = s_ew[s];
            if (w != 0.0f) {
                v += w * __ldg(part_acc + (base_slot + (size_t)s) * head_dim + d);
            }
        }
        v *= inv_l;

        if (out_q8_1 != nullptr) {
            if (b_in_head >= nope_blks) {
                const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
                if (pair < (n_rot >> 1)) {
                    float c, s_val;
                    dsv41_rope_cs(
                        pair, pos_t, n_rot,
                        freq_base, freq_scale, ext_factor, attn_factor,
                        n_ctx_orig, beta_fast, beta_slow, -1.0f,
                        &c, &s_val
                    );
                    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
                    v = ((lane & 1) == 0) ? (v * c - partner * s_val) : (partner * s_val + v * c);
                }
            }
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(out_q8_1)
                + ((size_t)t * n_head + h) * blks_per_head + b_in_head;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        } else {
            out_f32[((size_t)t * n_head + h) * head_dim + d] = v;
        }
    }
}

__device__ __forceinline__ void q5k_unpack_scales_fast(
    uint4 hdr, int j, float* d_sc0, float* d_sc1, float* dm_m0, float* dm_m1
) {
    const float2 dm = __half22float2(__halves2half2(
        __ushort_as_half((uint16_t)(hdr.x & 0xffffu)),
        __ushort_as_half((uint16_t)(hdr.x >> 16))
    ));
    uint32_t sc0, m0, sc1, m1;
    if (j < 2) {
        const int sh = j << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        sc0 = y_s & 63u;
        sc1 = (y_s >> 8) & 63u;
        m0  = z_s & 63u;
        m1  = (z_s >> 8) & 63u;
    } else {
        const int sh = (j - 2) << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        const uint32_t w_s = hdr.w >> sh;
        const uint32_t b0 = w_s & 0xffu;
        const uint32_t b1 = (w_s >> 8) & 0xffu;
        sc0 = (b0 & 0x0fu) | ((y_s & 0xc0u) >> 2);
        m0  = (b0 >> 4)    | ((z_s & 0xc0u) >> 2);
        sc1 = (b1 & 0x0fu) | (((y_s >> 8) & 0xc0u) >> 2);
        m1  = (b1 >> 4)    | (((z_s >> 8) & 0xc0u) >> 2);
    }
    *d_sc0 = dm.x * (float)sc0;
    *d_sc1 = dm.x * (float)sc1;
    *dm_m0 = dm.y * (float)m0;
    *dm_m1 = dm.y * (float)m1;
}

}

template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] = fmaf(d_sc0 * ds_lo.x, (float)dp_lo, fmaf(d_sc1 * ds_hi.x, (float)dp_hi, acc[m]));
            if (q8_off == 0) {
                acc[m] = fmaf(-dm_m0, ds_lo.y, fmaf(-dm_m1, ds_hi.y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q5_k_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q5_k_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q5_k_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q5_k_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q5_k_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q5_k_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q5_k_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q5_k_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
            const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
            const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_2rows_halfk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = warp >> 1;
    const int w_in_pair = warp & 1;
    const int n0 = (blockIdx.x * 2 + pair_in_blk) * 2;
    const bool has0 = n0 < N;
    const bool has1 = (n0 + 1) < N;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has0) {
        const int nb = K >> 8;
        const int half_nb = nb >> 1;
        const int b_start = (w_in_pair == 0) ? 0 : half_nb;
        const int b_end   = (w_in_pair == 0) ? half_nb : nb;
        const size_t row_bytes = (size_t)nb * 176;
        const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
        const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w_row0 + (size_t)b * 176;
            const uint8_t* blk1 = w_row1 + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
            const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

            const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
            const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
            const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
                const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
                const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
    }
    if (lane == 0) {
        smem[pair_in_blk][w_in_pair][0] = acc0;
        smem[pair_in_blk][w_in_pair][1] = acc1;
    }
    __syncthreads();
    if (w_in_pair == 0 && lane == 0 && has0) {
        Y[n0] = smem[pair_in_blk][0][0] + smem[pair_in_blk][1][0];
        if (has1) Y[n0 + 1] = smem[pair_in_blk][0][1] + smem[pair_in_blk][1][1];
    }
}

__global__ void k_q5_k_gate_up_swiglu_m1(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ out,
    int N, int K, float clamp
) {
    __shared__ float smem[2][2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (n < N) {
        const int nb = K >> 8;
        const int half_nb = nb >> 1;
        const int b_start = (w_in_row == 0) ? 0 : half_nb;
        const int b_end   = (w_in_row == 0) ? half_nb : nb;
        const size_t row_bytes = (size_t)nb * 176;
        const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
        const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blkg = wg_row + (size_t)b * 176;
            const uint8_t* blku = wu_row + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
            const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
            const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);

            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdrg.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdrg.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdrg.y, hdrg.z, hdrg.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdrg.y, hdrg.z, hdrg.w, &sc1, &m1);
                const int q5_lo = (int)((qsg & 0x0f0f0f0fu) | (((qhg >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qsg >> 4) & 0x0f0f0f0fu) | (((qhg >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc_g += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc_g -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
            const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
            const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
            const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);
            {
                const float d = __half2float(__ushort_as_half((uint16_t)(hdru.x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdru.x >> 16)));
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u32(sb_lo, hdru.y, hdru.z, hdru.w, &sc0, &m0);
                get_scale_min_k4_u32(sb_hi, hdru.y, hdru.z, hdru.w, &sc1, &m1);
                const int q5_lo = (int)((qsu & 0x0f0f0f0fu) | (((qhu >> (2 * j))     & 0x01010101u) << 4));
                const int q5_hi = (int)(((qsu >> 4) & 0x0f0f0f0fu) | (((qhu >> (2 * j + 1)) & 0x01010101u) << 4));
                const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
                const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
                acc_u += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
                if (q8_off == 0) acc_u -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    }
    if (lane == 0) {
        smem[row_in_blk][w_in_row][0] = acc_g;
        smem[row_in_blk][w_in_row][1] = acc_u;
    }
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        const float g = smem[row_in_blk][0][0] + smem[row_in_blk][1][0];
        const float u = smem[row_in_blk][0][1] + smem[row_in_blk][1][1];
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        out[n] = silu * uc;
    }
}

__global__ void k_q5_k_gate_up_swiglu_q8_mt(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    int M, int N, int K, float clamp
) {
    __shared__ float s_mid[4][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk32 = blockIdx.x;
    const int m0 = blockIdx.y * 4;
    const int m_cnt = min(4, M - m0);
    if (m_cnt <= 0) return;

    const int n0 = blk32 * 32 + warp * 2;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const int nb32_out = N >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)m0 * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int n = n0 + r;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (n < N) {
            const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
            const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blkg = wg_row + (size_t)b * 176;
                const uint8_t* blku = wu_row + (size_t)b * 176;

                const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
                const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
                const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);
                const float dg = __half2float(__ushort_as_half((uint16_t)(hdrg.x & 0xffffu)));
                const float dmg = __half2float(__ushort_as_half((uint16_t)(hdrg.x >> 16)));
                uint8_t scg0, mg0, scg1, mg1;
                get_scale_min_k4_u32(sb_lo, hdrg.y, hdrg.z, hdrg.w, &scg0, &mg0);
                get_scale_min_k4_u32(sb_hi, hdrg.y, hdrg.z, hdrg.w, &scg1, &mg1);
                const int q5g_lo = (int)((qsg & 0x0f0f0f0fu) | (((qhg >> (2 * j))     & 0x01010101u) << 4));
                const int q5g_hi = (int)(((qsg >> 4) & 0x0f0f0f0fu) | (((qhg >> (2 * j + 1)) & 0x01010101u) << 4));

                const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
                const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
                const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);
                const float du = __half2float(__ushort_as_half((uint16_t)(hdru.x & 0xffffu)));
                const float dmu = __half2float(__ushort_as_half((uint16_t)(hdru.x >> 16)));
                uint8_t scu0, mu0, scu1, mu1;
                get_scale_min_k4_u32(sb_lo, hdru.y, hdru.z, hdru.w, &scu0, &mu0);
                get_scale_min_k4_u32(sb_hi, hdru.y, hdru.z, hdru.w, &scu1, &mu1);
                const int q5u_lo = (int)((qsu & 0x0f0f0f0fu) | (((qhu >> (2 * j))     & 0x01010101u) << 4));
                const int q5u_hi = (int)(((qsu >> 4) & 0x0f0f0f0fu) | (((qhu >> (2 * j + 1)) & 0x01010101u) << 4));

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
                        const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
                        const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
                        const float2 ds_lo = __ldg(&y_lo->ds);
                        const float2 ds_hi = __ldg(&y_hi->ds);
                        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
                        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

                        ag[m] += dg * ((float)scg0 * ds_lo.x * (float)__dp4a(q5g_lo, q8_lo, 0)
                                     + (float)scg1 * ds_hi.x * (float)__dp4a(q5g_hi, q8_hi, 0));
                        au[m] += du * ((float)scu0 * ds_lo.x * (float)__dp4a(q5u_lo, q8_lo, 0)
                                     + (float)scu1 * ds_hi.x * (float)__dp4a(q5u_hi, q8_hi, 0));
                        if (q8_off == 0) {
                            ag[m] -= dmg * ((float)mg0 * ds_lo.y + (float)mg1 * ds_hi.y);
                            au[m] -= dmu * ((float)mu0 * ds_lo.y + (float)mu1 * ds_hi.y);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]);
                const float u = warp_reduce_sum(au[m]);
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp * 2 + r] = (n < N) ? (silu * uc) : 0.0f;
                }
            }
        }
    }
    __syncthreads();

    if (warp < m_cnt) {
        const float v = s_mid[warp][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
            + (size_t)(m0 + warp) * nb32_out + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

__global__ void k_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 8;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc = 0.0f;
    #pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdr = (lane == 0) ? __ldg(reinterpret_cast<const uint4*>(blk)) : make_uint4(0, 0, 0, 0);
        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t s0 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, hdr.z, 0);
        const uint32_t s2 = __shfl_sync(0xffffffffu, hdr.w, 0);
        const float d = __half2float(__ushort_as_half((uint16_t)(h0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t)(h0 >> 16)));
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(sb_lo, s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(sb_hi, s0, s1, s2, &sc1, &m1);

        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));
        const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
        const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
        acc += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
        if (q8_off == 0) {
            acc -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = acc;
    }
}

__global__ void k_gemv_q5_k_q8_1_m1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int nb = K >> 8;
        const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        #pragma unroll 2
        for (int b = w_in_row; b < nb; b += 2) {
            const uint8_t* blk = w_row + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
            const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr.y, hdr.z, hdr.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr.y, hdr.z, hdr.w, &sc1, &m1);

            const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) {
                acc -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) {
        smem[row_in_blk][w_in_row] = acc;
    }
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        Y[n] = smem[row_in_blk][0] + smem[row_in_blk][1];
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_splitk_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    float (&smem)[8][4],
    int n, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = warp; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] = fmaf(d_sc0 * ds_lo.x, (float)dp_lo, fmaf(d_sc1 * ds_hi.x, (float)dp_hi, acc[m]));
            if (q8_off == 0) {
                acc[m] = fmaf(-dm_m0, ds_lo.y, fmaf(-dm_m1, ds_hi.y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row = W + ((size_t)g * out_per_group + row_in_g) * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        float d_sc0, d_sc1, dm_m0, dm_m1;
        q5k_unpack_scales_fast(hdr, j, &d_sc0, &d_sc1, &dm_m0, &dm_m1);

        const uint32_t qs_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 48) + lane);
        const uint32_t qh_q = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + ((size_t)m * n_groups + g) * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] = fmaf(d_sc0 * ds_lo.x, (float)dp_lo, fmaf(d_sc1 * ds_hi.x, (float)dp_hi, acc[m]));
            if (q8_off == 0) {
                acc[m] = fmaf(-dm_m0, ds_lo.y, fmaf(-dm_m1, ds_hi.y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out_idx] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q5_k_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int n = blockIdx.x;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q5_k_q8_1_splitk_impl<1>(W, X_q8_1, Y, smem, n, N, K); break;
        case 2: gemv_q5_k_q8_1_splitk_impl<2>(W, X_q8_1, Y, smem, n, N, K); break;
        case 3: gemv_q5_k_q8_1_splitk_impl<3>(W, X_q8_1, Y, smem, n, N, K); break;
        case 4: gemv_q5_k_q8_1_splitk_impl<4>(W, X_q8_1, Y, smem, n, N, K); break;
        case 5: gemv_q5_k_q8_1_splitk_impl<5>(W, X_q8_1, Y, smem, n, N, K); break;
        case 6: gemv_q5_k_q8_1_splitk_impl<6>(W, X_q8_1, Y, smem, n, N, K); break;
        case 7: gemv_q5_k_q8_1_splitk_impl<7>(W, X_q8_1, Y, smem, n, N, K); break;
        case 8: gemv_q5_k_q8_1_splitk_impl<8>(W, X_q8_1, Y, smem, n, N, K); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    if (out_idx >= total_out) return;
    switch (M) {
        case 1: grouped_gemv_q5_k_q8_1_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q5_k_q8_1_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q5_k_q8_1_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q5_k_q8_1_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q5_k_q8_1_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q5_k_q8_1_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q5_k_q8_1_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q5_k_q8_1_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void k_grouped_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs_per_group = (out_per_group + 1) >> 1;
    const int pair_idx = blockIdx.x * 4 + warp;
    if (pair_idx >= n_groups * pairs_per_group) return;

    const int g = pair_idx / pairs_per_group;
    const int row0_in_g = (pair_idx - g * pairs_per_group) * 2;
    const bool has1 = (row0_in_g + 1) < out_per_group;
    const int out_idx0 = g * out_per_group + row0_in_g;

    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)out_idx0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)g * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_row + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_row + b * 8 + sb_hi;

        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr0.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr0.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr0.y, hdr0.z, hdr0.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr0.y, hdr0.z, hdr0.w, &sc1, &m1);
            const int q5_lo = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc0 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc0 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
        {
            const float d = __half2float(__ushort_as_half((uint16_t)(hdr1.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr1.x >> 16)));
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_u32(sb_lo, hdr1.y, hdr1.z, hdr1.w, &sc0, &m0);
            get_scale_min_k4_u32(sb_hi, hdr1.y, hdr1.z, hdr1.w, &sc1, &m1);
            const int q5_lo = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j))     & 0x01010101u) << 4));
            const int q5_hi = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));
            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc1 += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) acc1 -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[out_idx0] = acc0;
        if (has1) Y[out_idx0 + 1] = acc1;
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_q8_1_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q8_0_q8_1_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q8_0_q8_1_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q8_0_q8_1_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q8_0_q8_1_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q8_0_q8_1_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q8_0_q8_1_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q8_0_q8_1_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc = 0.0f;
    #pragma unroll 2
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
        acc += d_w * d_y * (float)__dp4a(w4, y4, 0);
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[n] = v;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 34;
        const uint8_t* blk1 = w_row1 + (size_t)b * 34;
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);

        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(blk0)));
        const uint16_t lo0 = __ldg(reinterpret_cast<const uint16_t*>(blk0 + 2 + q_off * 4));
        const uint16_t hi0 = __ldg(reinterpret_cast<const uint16_t*>(blk0 + 4 + q_off * 4));
        const int w4_0 = (int)(((uint32_t)lo0) | (((uint32_t)hi0) << 16));
        acc0 += dw0 * d_y * (float)__dp4a(w4_0, y4, 0);

        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(blk1)));
        const uint16_t lo1 = __ldg(reinterpret_cast<const uint16_t*>(blk1 + 2 + q_off * 4));
        const uint16_t hi1 = __ldg(reinterpret_cast<const uint16_t*>(blk1 + 4 + q_off * 4));
        const int w4_1 = (int)(((uint32_t)lo1) | (((uint32_t)hi1) << 16));
        acc1 += dw1 * d_y * (float)__dp4a(w4_1, y4, 0);
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void k_gemv_q8_0_q8_1_m1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc = 0.0f;
    for (int b = warp * 4 + b_off; b < nb; b += 16) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        const block_q8_1_dsv* yb = y_base + b;
        const float d_y = __ldg(&yb->ds.x);
        const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
        acc += d_w * d_y * (float)__dp4a(w4, y4, 0);
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) smem[warp] = v;
    __syncthreads();

    if (warp == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) Y[n] = s;
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_splitk_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    float (&smem)[8][4],
    int n, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = warp * 4 + b_off; b < nb; b += 16) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t w_lo = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q_off * 4));
        const uint16_t w_hi = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q_off * 4));
        const int w4 = (int)(((uint32_t)w_lo) | (((uint32_t)w_hi) << 16));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] = fmaf(d_w * d_y, (float)__dp4a(w4, y4, 0), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_iq2_xxs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 66;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 66;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint8_t gidx = __ldg(blk + g_off);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + a1_off);
        const uint32_t aux1 = ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
        const uint8_t signs = s_ksigns[(aux1 >> sign_shift) & 127u];
        const float d_w_ls = d_w * (float)(int)(2u * (aux1 >> 28) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_iq2_xs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 74;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 74;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
        const uint32_t gidx = q & 511u;
        const uint8_t signs = s_ksigns[q >> 9];
        const uint8_t sc_b = __ldg(blk + 66 + ib32);
        const float d_w_ls = d_w * (float)(int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void k_gemv_q8_0_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int n = blockIdx.x;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_q8_1_splitk_impl<1>(W, X_q8_1, Y, smem, n, N, K); break;
        case 2: gemv_q8_0_q8_1_splitk_impl<2>(W, X_q8_1, Y, smem, n, N, K); break;
        case 3: gemv_q8_0_q8_1_splitk_impl<3>(W, X_q8_1, Y, smem, n, N, K); break;
        case 4: gemv_q8_0_q8_1_splitk_impl<4>(W, X_q8_1, Y, smem, n, N, K); break;
        case 5: gemv_q8_0_q8_1_splitk_impl<5>(W, X_q8_1, Y, smem, n, N, K); break;
        case 6: gemv_q8_0_q8_1_splitk_impl<6>(W, X_q8_1, Y, smem, n, N, K); break;
        case 7: gemv_q8_0_q8_1_splitk_impl<7>(W, X_q8_1, Y, smem, n, N, K); break;
        case 8: gemv_q8_0_q8_1_splitk_impl<8>(W, X_q8_1, Y, smem, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq2_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_xxs_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 2: gemv_iq2_xxs_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 3: gemv_iq2_xxs_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 4: gemv_iq2_xxs_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 5: gemv_iq2_xxs_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 6: gemv_iq2_xxs_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 7: gemv_iq2_xxs_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 8: gemv_iq2_xxs_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq2_xs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_xs_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 2: gemv_iq2_xs_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 3: gemv_iq2_xs_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 4: gemv_iq2_xs_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 5: gemv_iq2_xs_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 6: gemv_iq2_xs_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 7: gemv_iq2_xs_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        case 8: gemv_iq2_xs_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, s_ksigns, n, N, K); break;
        default: break;
    }
}

__device__ __forceinline__ uint32_t iq1m_scale8_u32(uint32_t g) {
    return (g << 3) & 0xf8f8f8f8u;
}

__device__ __forceinline__ int iq1m_g8_apply_delta(uint32_t g8, bool neg_delta) {
    const uint32_t pos = g8 | 0x01010101u;
    const uint32_t neg = (g8 ^ 0x0f0f0f0fu) + (((~g8) & 0x08080808u) * 30u);
    return (int)(neg_delta ? neg : pos);
}

}

template <int MT>
__device__ __forceinline__ void gemv_iq1_m_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 56;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 56;
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
        const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
        const float d_w = __half2float(__ushort_as_half(su16));

        const uint8_t qs_v = __ldg(blk + lane);
        const uint8_t qh_v = __ldg(blk + qh_off);
        const uint32_t g_idx = (uint32_t)qs_v | (((uint32_t)qh_v << qh_shift) & 0x700u);
        const bool neg_delta = (qh_v & delta_mask) != 0;
        const int w_lo = iq1m_g8_apply_delta(s_lo[g_idx], neg_delta);
        const int w_hi = iq1m_g8_apply_delta(s_hi[g_idx], neg_delta);
        const uint32_t sc_word = sc_hi ? sc.y : sc.x;
        const int ls = (int)(2u * ((sc_word >> shift_sc) & 7u) + 1u);
        const float d_w_ls = d_w * (float)ls;

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp8 = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp8, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(512, 2) k_gemv_iq1_m_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 16 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq1_m_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 2: gemv_iq1_m_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 3: gemv_iq1_m_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 4: gemv_iq1_m_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 5: gemv_iq1_m_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 6: gemv_iq1_m_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 7: gemv_iq1_m_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 8: gemv_iq1_m_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        default: break;
    }
}

#define PICK6(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__device__ __forceinline__ uint32_t load_u32_ldg_aligned2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
}

__device__ __forceinline__ uint32_t parity_sign8(uint32_t idx7) {
    return idx7 | ((__popc(idx7) & 1u) << 7);
}

__device__ __forceinline__ float iq2xxs_dp_term(
    float dw, uint32_t lo, uint32_t hi, uint32_t a1, int sign_shift, int2 q8, float dy
) {
    const uint32_t signs = parity_sign8((a1 >> sign_shift) & 127u);
    const int ls = (int)(2u * (a1 >> 28) + 1u);
    const int w_lo = apply_sign4_i8(lo, signs & 0x0fu);
    const int w_hi = apply_sign4_i8(hi, (signs >> 4) & 0x0fu);
    const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
    return (dw * dy) * (float)(ls * dp);
}

__device__ __forceinline__ float iq2xs_dp_term(
    float dw, uint32_t lo, uint32_t hi, uint16_t q, uint8_t sc_b, int l, int2 q8, float dy
) {
    const uint32_t signs = parity_sign8(q >> 9);
    const int ls = (int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
    const int w_lo = apply_sign4_i8(lo, signs & 0x0fu);
    const int w_hi = apply_sign4_i8(hi, (signs >> 4) & 0x0fu);
    const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
    return (dw * dy) * (float)(ls * dp);
}

__device__ __forceinline__ float iq1m_dp_term(
    uint2 sc, uint8_t qh, uint32_t g_lo, uint32_t g_hi, bool sc_hi, int shift_sc, uint32_t delta_mask,
    int2 q8, int sum_q8, float dy
) {
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) |
                                     ((sc.y >> 4) & 0x0f00u)  | ((sc.y >> 16) & 0xf000u));
    const int ls = (int)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
    const int dp = __dp4a((int)g_lo, q8.x, __dp4a((int)g_hi, q8.y, 0));
    const int dterm = (qh & delta_mask) ? -sum_q8 : sum_q8;
    return (__half2float(__ushort_as_half(su16)) * dy) * (float)(ls * (8 * dp + dterm));
}

__device__ __forceinline__ float iq1m_dp8_term(
    uint2 sc, uint8_t qh, uint32_t g8_lo, uint32_t g8_hi, bool sc_hi, int shift_sc, uint32_t delta_mask,
    int2 q8, int sum_q8, float dy
) {
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) |
                                     ((sc.y >> 4) & 0x0f00u)  | ((sc.y >> 16) & 0xf000u));
    const int ls = (int)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
    const int dterm = (qh & delta_mask) ? -sum_q8 : sum_q8;
    const int dp8 = __dp4a((int)g8_lo, q8.x, __dp4a((int)g8_hi, q8.y, dterm));
    return (__half2float(__ushort_as_half(su16)) * dy) * (float)(ls * dp8);
}

__global__ void k_moe6_iq2_xxs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 66;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* bg0 = wg_row + (size_t)b * 66;
        const uint8_t* bu0 = wu_row + (size_t)b * 66;
        const uint8_t* bg1 = bg0 + 66;
        const uint8_t* bu1 = bu0 + 66;

        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint8_t gg0 = __ldg(bg0 + g_off);
        const uint32_t ag0 = load_u32_ldg_aligned2(bg0 + a1_off);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint8_t gu0 = __ldg(bu0 + g_off);
        const uint32_t au0 = load_u32_ldg_aligned2(bu0 + a1_off);

        const float dwg1 = __half2float(__ldg(reinterpret_cast<const half*>(bg1)));
        const uint8_t gg1 = __ldg(bg1 + g_off);
        const uint32_t ag1 = load_u32_ldg_aligned2(bg1 + a1_off);
        const float dwu1 = __half2float(__ldg(reinterpret_cast<const half*>(bu1)));
        const uint8_t gu1 = __ldg(bu1 + g_off);
        const uint32_t au1 = load_u32_ldg_aligned2(bu1 + a1_off);

        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);

        acc_g += iq2xxs_dp_term(dwg0, s_lo[gg0], s_hi[gg0], ag0, sign_shift, q8_0, dy0);
        acc_u += iq2xxs_dp_term(dwu0, s_lo[gu0], s_hi[gu0], au0, sign_shift, q8_0, dy0);
        acc_g += iq2xxs_dp_term(dwg1, s_lo[gg1], s_hi[gg1], ag1, sign_shift, q8_1, dy1);
        acc_u += iq2xxs_dp_term(dwu1, s_lo[gu1], s_hi[gu1], au1, sign_shift, q8_1, dy1);
    }
    if (b < nb) {
        const uint8_t* bg0 = wg_row + (size_t)b * 66;
        const uint8_t* bu0 = wu_row + (size_t)b * 66;
        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint8_t gg0 = __ldg(bg0 + g_off);
        const uint32_t ag0 = load_u32_ldg_aligned2(bg0 + a1_off);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint8_t gu0 = __ldg(bu0 + g_off);
        const uint32_t au0 = load_u32_ldg_aligned2(bu0 + a1_off);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        acc_g += iq2xxs_dp_term(dwg0, s_lo[gg0], s_hi[gg0], ag0, sign_shift, q8_0, dy0);
        acc_u += iq2xxs_dp_term(dwu0, s_lo[gu0], s_hi[gu0], au0, sign_shift, q8_0, dy0);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_xxs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 66;
        const uint8_t* p1 = wd1 + (size_t)b * 66;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const uint8_t* q0 = p0 + k * 66;
            const uint8_t* q1 = p1 + k * 66;
            const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(q0)));
            const uint8_t g0_ = __ldg(q0 + g_off);
            const uint32_t ax0 = load_u32_ldg_aligned2(q0 + a1_off);
            const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(q1)));
            const uint8_t g1_ = __ldg(q1 + g_off);
            const uint32_t ax1 = load_u32_ldg_aligned2(q1 + a1_off);
            a0 += iq2xxs_dp_term(dw0, s_lo[g0_], s_hi[g0_], ax0, sign_shift, q8, dy);
            a1 += iq2xxs_dp_term(dw1, s_lo[g1_], s_hi[g1_], ax1, sign_shift, q8, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* q0 = wd0 + (size_t)b * 66;
        const uint8_t* q1 = wd1 + (size_t)b * 66;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(q0)));
        const uint8_t g0_ = __ldg(q0 + g_off);
        const uint32_t ax0 = load_u32_ldg_aligned2(q0 + a1_off);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(q1)));
        const uint8_t g1_ = __ldg(q1 + g_off);
        const uint32_t ax1 = load_u32_ldg_aligned2(q1 + a1_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq2xxs_dp_term(dw0, s_lo[g0_], s_hi[g0_], ax0, sign_shift, q8, dy);
        a1 += iq2xxs_dp_term(dw1, s_lo[g1_], s_hi[g1_], ax1, sign_shift, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void k_moe6_iq2_xs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 74;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float acc_g = 0.0f, acc_u = 0.0f;

    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* bg0 = wg_row + (size_t)b * 74;
        const uint8_t* bu0 = wu_row + (size_t)b * 74;
        const uint8_t* bg1 = bg0 + 74;
        const uint8_t* bu1 = bu0 + 74;

        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint16_t qg0 = __ldg(reinterpret_cast<const uint16_t*>(bg0 + 2) + lane);
        const uint8_t scg0 = __ldg(bg0 + 66 + ib32);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint16_t qu0 = __ldg(reinterpret_cast<const uint16_t*>(bu0 + 2) + lane);
        const uint8_t scu0 = __ldg(bu0 + 66 + ib32);

        const float dwg1 = __half2float(__ldg(reinterpret_cast<const half*>(bg1)));
        const uint16_t qg1 = __ldg(reinterpret_cast<const uint16_t*>(bg1 + 2) + lane);
        const uint8_t scg1 = __ldg(bg1 + 66 + ib32);
        const float dwu1 = __half2float(__ldg(reinterpret_cast<const half*>(bu1)));
        const uint16_t qu1 = __ldg(reinterpret_cast<const uint16_t*>(bu1 + 2) + lane);
        const uint8_t scu1 = __ldg(bu1 + 66 + ib32);

        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);

        const uint32_t ig0 = qg0 & 511u, iu0 = qu0 & 511u;
        const uint32_t ig1 = qg1 & 511u, iu1 = qu1 & 511u;
        acc_g += iq2xs_dp_term(dwg0, s_lo[ig0], s_hi[ig0], qg0, scg0, l, q8_0, dy0);
        acc_u += iq2xs_dp_term(dwu0, s_lo[iu0], s_hi[iu0], qu0, scu0, l, q8_0, dy0);
        acc_g += iq2xs_dp_term(dwg1, s_lo[ig1], s_hi[ig1], qg1, scg1, l, q8_1, dy1);
        acc_u += iq2xs_dp_term(dwu1, s_lo[iu1], s_hi[iu1], qu1, scu1, l, q8_1, dy1);
    }
    if (b < nb) {
        const uint8_t* bg0 = wg_row + (size_t)b * 74;
        const uint8_t* bu0 = wu_row + (size_t)b * 74;
        const float dwg0 = __half2float(__ldg(reinterpret_cast<const half*>(bg0)));
        const uint16_t qg0 = __ldg(reinterpret_cast<const uint16_t*>(bg0 + 2) + lane);
        const uint8_t scg0 = __ldg(bg0 + 66 + ib32);
        const float dwu0 = __half2float(__ldg(reinterpret_cast<const half*>(bu0)));
        const uint16_t qu0 = __ldg(reinterpret_cast<const uint16_t*>(bu0 + 2) + lane);
        const uint8_t scu0 = __ldg(bu0 + 66 + ib32);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const uint32_t ig0 = qg0 & 511u, iu0 = qu0 & 511u;
        acc_g += iq2xs_dp_term(dwg0, s_lo[ig0], s_hi[ig0], qg0, scg0, l, q8_0, dy0);
        acc_u += iq2xs_dp_term(dwu0, s_lo[iu0], s_hi[iu0], qu0, scu0, l, q8_0, dy0);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_xs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 74;
        const uint8_t* p1 = wd1 + (size_t)b * 74;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib32;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const uint8_t* b0 = p0 + k * 74;
            const uint8_t* b1 = p1 + k * 74;
            const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
            const uint16_t q0_ = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2) + lane);
            const uint8_t sc0 = __ldg(b0 + 66 + ib32);
            const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
            const uint16_t q1_ = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2) + lane);
            const uint8_t sc1 = __ldg(b1 + 66 + ib32);
            const uint32_t i0 = q0_ & 511u, i1 = q1_ & 511u;
            a0 += iq2xs_dp_term(dw0, s_lo[i0], s_hi[i0], q0_, sc0, l, q8, dy);
            a1 += iq2xs_dp_term(dw1, s_lo[i1], s_hi[i1], q1_, sc1, l, q8, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 74;
        const uint8_t* b1 = wd1 + (size_t)b * 74;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint16_t q0_ = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2) + lane);
        const uint8_t sc0 = __ldg(b0 + 66 + ib32);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint16_t q1_ = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2) + lane);
        const uint8_t sc1 = __ldg(b1 + 66 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        const uint32_t i0 = q0_ & 511u, i1 = q1_ & 511u;
        a0 += iq2xs_dp_term(dw0, s_lo[i0], s_hi[i0], q0_, sc0, l, q8, dy);
        a1 += iq2xs_dp_term(dw1, s_lo[i1], s_hi[i1], q1_, sc1, l, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 16 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= ff_exp) return;
    const bool has1 = (n0 + 1) < ff_exp;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
    const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
    const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
    const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 56;
        const uint8_t* bg0 = wg0 + boff;
        const uint8_t* bu0 = wu0 + boff;
        const uint8_t* bg1 = wg1 + boff;
        const uint8_t* bu1 = wu1 + boff;

        const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
        const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
        const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
        const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
        const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
        const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
        const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
        const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

        const block_q8_1_dsv* yb = y_row + b * 8 + ib;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

        const uint32_t ig0 = (uint32_t)qsg0 | (((uint32_t)qhg0 << qh_shift) & 0x700u);
        const uint32_t iu0 = (uint32_t)qsu0 | (((uint32_t)qhu0 << qh_shift) & 0x700u);
        const uint32_t ig1 = (uint32_t)qsg1 | (((uint32_t)qhg1 << qh_shift) & 0x700u);
        const uint32_t iu1 = (uint32_t)qsu1 | (((uint32_t)qhu1 << qh_shift) & 0x700u);

        ag0 += iq1m_dp_term(scg0, qhg0, s_lo[ig0], s_hi[ig0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        au0 += iq1m_dp_term(scu0, qhu0, s_lo[iu0], s_hi[iu0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        ag1 += iq1m_dp_term(scg1, qhg1, s_lo[ig1], s_hi[ig1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        au1 += iq1m_dp_term(scu1, qhu1, s_lo[iu1], s_hi[iu1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
    }

    const float g0v = warp_reduce_sum(ag0) * 0.125f;
    const float u0v = warp_reduce_sum(au0) * 0.125f;
    const float g1v = warp_reduce_sum(ag1) * 0.125f;
    const float u1v = warp_reduce_sum(au1) * 0.125f;
    if (lane == 0) {
        const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
        const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n0] = silu0 * uc0;
        if (has1) {
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            mid_f32[(size_t)h * ff_exp + n0 + 1] = silu1 * uc1;
        }
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 16 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;
    float a0 = 0.0f, a1 = 0.0f;

    int b = 0;
    for (; b + 2 < nb; b += 3) {
        const uint8_t* p0 = wd0 + (size_t)b * 56;
        const uint8_t* p1 = wd1 + (size_t)b * 56;
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
        const float dy0 = __ldg(&yb0->ds.x);
        const float dy1 = __ldg(&yb0[8].ds.x);
        const float dy2 = __ldg(&yb0[16].ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int2 q8_1 = __ldg(reinterpret_cast<const int2*>(yb0[8].qs) + l);
        const int2 q8_2 = __ldg(reinterpret_cast<const int2*>(yb0[16].qs) + l);
        const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
        const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
        const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float dy = (k == 0) ? dy0 : (k == 1) ? dy1 : dy2;
            const int2 q8 = (k == 0) ? q8_0 : (k == 1) ? q8_1 : q8_2;
            const int sq = (k == 0) ? sq0 : (k == 1) ? sq1 : sq2;
            const uint8_t* q0 = p0 + k * 56;
            const uint8_t* q1 = p1 + k * 56;
            const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
            const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
            const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
            const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
            const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
            const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
            a0 += iq1m_dp_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
            a1 += iq1m_dp_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* q0 = wd0 + (size_t)b * 56;
        const uint8_t* q1 = wd1 + (size_t)b * 56;
        const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
        const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
        const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
        const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
        const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
        const float dy0 = __ldg(&yb0->ds.x);
        const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
        const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
        const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
        const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
        a0 += iq1m_dp_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
        a1 += iq1m_dp_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t saved_lo = (warp == 0) ? s_lo[lane] : 0u;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk32 = tile - h * n_tiles_h;
        const int n0 = blk32 * 32 + warp * 2;
        const bool has0 = n0 < ff_exp;
        const bool has1 = (n0 + 1) < ff_exp;

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (has0) {
            const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
            const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
            const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
            const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;

            for (int b = 0; b < nb; ++b) {
                const size_t boff = (size_t)b * 56;
                const uint8_t* bg0 = wg0 + boff;
                const uint8_t* bu0 = wu0 + boff;
                const uint8_t* bg1 = wg1 + boff;
                const uint8_t* bu1 = wu1 + boff;

                const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
                const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
                const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
                const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
                const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
                const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
                const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
                const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

                const block_q8_1_dsv* yb = y_row + b * 8 + ib;
                const float dy = __ldg(&yb->ds.x);
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

                const uint32_t ig0 = (uint32_t)qsg0 | (((uint32_t)qhg0 << qh_shift) & 0x700u);
                const uint32_t iu0 = (uint32_t)qsu0 | (((uint32_t)qhu0 << qh_shift) & 0x700u);
                const uint32_t ig1 = (uint32_t)qsg1 | (((uint32_t)qhg1 << qh_shift) & 0x700u);
                const uint32_t iu1 = (uint32_t)qsu1 | (((uint32_t)qhu1 << qh_shift) & 0x700u);

                ag0 += iq1m_dp8_term(scg0, qhg0, s_lo[ig0], s_hi[ig0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                au0 += iq1m_dp8_term(scu0, qhu0, s_lo[iu0], s_hi[iu0], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                ag1 += iq1m_dp8_term(scg1, qhg1, s_lo[ig1], s_hi[ig1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
                au1 += iq1m_dp8_term(scu1, qhu1, s_lo[iu1], s_hi[iu1], sc_hi, shift_sc, delta_mask, q8, sq, dy);
            }
        }

        const float g0v = warp_reduce_sum(ag0) * 0.125f;
        const float u0v = warp_reduce_sum(au0) * 0.125f;
        const float g1v = warp_reduce_sum(ag1) * 0.125f;
        const float u1v = warp_reduce_sum(au1) * 0.125f;

        __syncthreads();
        if (lane == 0) {
            const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
            const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
            s_lo[warp * 2] = __float_as_uint(has0 ? (silu0 * uc0) : 0.0f);
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            s_lo[warp * 2 + 1] = __float_as_uint(has1 ? (silu1 * uc1) : 0.0f);
        }
        __syncthreads();
        if (warp == 0) {
            const float v = __uint_as_float(s_lo[lane]);
            s_lo[lane] = saved_lo;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1) + (size_t)h * n_tiles_h + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_add_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 63) >> 6;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 16 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 56;
            const block_q8_1_dsv* yb0 = y_row + b * 8 + ib;
            const float dy0 = __ldg(&yb0->ds.x);
            const int2 q8_0 = __ldg(reinterpret_cast<const int2*>(yb0->qs) + l);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
                const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
                const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
                const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
                const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
                const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
                a0 += iq1m_dp8_term(sc0, qh0, s_lo[i0], s_hi[i0], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
                a1 += iq1m_dp8_term(sc1, qh1, s_lo[i1], s_hi[i1], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(q2 + 48));
                const uint8_t qs2 = __ldg(q2 + lane), qh2 = __ldg(q2 + qh_off);
                const uint2 sc3 = __ldg(reinterpret_cast<const uint2*>(q3 + 48));
                const uint8_t qs3 = __ldg(q3 + lane), qh3 = __ldg(q3 + qh_off);
                const uint32_t i2 = (uint32_t)qs2 | (((uint32_t)qh2 << qh_shift) & 0x700u);
                const uint32_t i3 = (uint32_t)qs3 | (((uint32_t)qh3 << qh_shift) & 0x700u);
                a2 += iq1m_dp8_term(sc2, qh2, s_lo[i2], s_hi[i2], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
                a3 += iq1m_dp8_term(sc3, qh3, s_lo[i3], s_hi[i3], sc_hi, shift_sc, delta_mask, q8_0, sq0, dy0);
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__global__ void k_moe6_reduce_add(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    int n_hits, int N
) {
    const int n4 = N >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    float4* d4 = reinterpret_cast<float4*>(dst_cur);
    const float4* t4 = reinterpret_cast<const float4*>(tmp_down);
    float4 acc = d4[idx];
    for (int h = 0; h < n_hits; ++h) {
        const float4 v = __ldg(t4 + (size_t)h * n4 + idx);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    d4[idx] = acc;
}

struct __align__(16) MoeGroupDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t  m_cnt;
    int32_t  mid_base;
    int32_t  tok_ids[4];
    float    weights[4];
};

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq1_m_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    __shared__ float s_mid[4][32];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 1024) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 56;
                const uint8_t* bu = wu_row + (size_t)b * 56;

                const uint2 scg = __ldg(reinterpret_cast<const uint2*>(bg + 48));
                const uint16_t sug = (uint16_t)(((scg.x >> 12) & 0x000fu) | ((scg.x >> 24) & 0x00f0u) | ((scg.y >> 4) & 0x0f00u) | ((scg.y >> 16) & 0xf000u));
                const float dwg_ls = __half2float(__ushort_as_half(sug)) * (float)(2u * (((sc_hi ? scg.y : scg.x) >> shift_sc) & 7u) + 1u);
                const uint8_t qsg = __ldg(bg + lane), qhg = __ldg(bg + qh_off);
                const uint32_t ig = (uint32_t)qsg | (((uint32_t)qhg << qh_shift) & 0x700u);
                const bool negg = (qhg & delta_mask) != 0;
                const int wg_lo = iq1m_g8_apply_delta(s_lo[ig], negg);
                const int wg_hi = iq1m_g8_apply_delta(s_hi[ig], negg);

                const uint2 scu = __ldg(reinterpret_cast<const uint2*>(bu + 48));
                const uint16_t suu = (uint16_t)(((scu.x >> 12) & 0x000fu) | ((scu.x >> 24) & 0x00f0u) | ((scu.y >> 4) & 0x0f00u) | ((scu.y >> 16) & 0xf000u));
                const float dwu_ls = __half2float(__ushort_as_half(suu)) * (float)(2u * (((sc_hi ? scu.y : scu.x) >> shift_sc) & 7u) + 1u);
                const uint8_t qsu = __ldg(bu + lane), qhu = __ldg(bu + qh_off);
                const uint32_t iu = (uint32_t)qsu | (((uint32_t)qhu << qh_shift) & 0x700u);
                const bool negu = (qhu & delta_mask) != 0;
                const int wu_lo = iq1m_g8_apply_delta(s_lo[iu], negu);
                const int wu_hi = iq1m_g8_apply_delta(s_hi[iu], negu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe_grouped_iq1_m_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 15) >> 4;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 16 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 56;
            const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
            const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
            const float dw_ls = __half2float(__ushort_as_half(su16)) * (float)(2u * (((sc_hi ? sc.y : sc.x) >> shift_sc) & 7u) + 1u);
            const uint8_t qsv = __ldg(blk + lane), qhv = __ldg(blk + qh_off);
            const uint32_t idx = (uint32_t)qsv | (((uint32_t)qhv << qh_shift) & 0x700u);
            const bool neg = (qhv & delta_mask) != 0;
            const int w_lo = iq1m_g8_apply_delta(s_lo[idx], neg);
            const int w_hi = iq1m_g8_apply_delta(s_hi[idx], neg);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_xxs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 256) {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_lo[threadIdx.x] = (uint32_t)ge;
        s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 66;
                const uint8_t* bu = wu_row + (size_t)b * 66;

                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint8_t gg = __ldg(bg + g_off);
                const uint32_t a1g = load_u32_ldg_aligned2(bg + a1_off);
                const uint32_t sg = parity_sign8((a1g >> sign_shift) & 127u);
                const float dwg_ls = dwg * (float)(2u * (a1g >> 28) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[gg], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[gg], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint8_t gu = __ldg(bu + g_off);
                const uint32_t a1u = load_u32_ldg_aligned2(bu + a1_off);
                const uint32_t su = parity_sign8((a1u >> sign_shift) & 127u);
                const float dwu_ls = dwu * (float)(2u * (a1u >> 28) + 1u);
                const int wu_lo = apply_sign4_i8(s_lo[gu], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_hi[gu], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq2_xxs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 66;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint8_t gidx = __ldg(blk + g_off);
            const uint32_t a1 = load_u32_ldg_aligned2(blk + a1_off);
            const uint32_t s = parity_sign8((a1 >> sign_shift) & 127u);
            const float dw_ls = dw * (float)(2u * (a1 >> 28) + 1u);
            const int w_lo = apply_sign4_i8(s_lo[gidx], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_hi[gidx], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_xs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 512) {
        const uint64_t ge = __ldg(iq2xs_grid + threadIdx.x);
        s_lo[threadIdx.x] = (uint32_t)ge;
        s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 74;
                const uint8_t* bu = wu_row + (size_t)b * 74;

                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint16_t qg = __ldg(reinterpret_cast<const uint16_t*>(bg + 2) + lane);
                const uint8_t scg = __ldg(bg + 66 + ib32);
                const uint32_t ig = qg & 511u;
                const uint32_t sg = parity_sign8(qg >> 9);
                const float dwg_ls = dwg * (float)(2u * ((l < 2) ? (scg & 0x0fu) : (scg >> 4)) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[ig], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[ig], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint16_t qu = __ldg(reinterpret_cast<const uint16_t*>(bu + 2) + lane);
                const uint8_t scu = __ldg(bu + 66 + ib32);
                const uint32_t iu = qu & 511u;
                const uint32_t su = parity_sign8(qu >> 9);
                const float dwu_ls = dwu * (float)(2u * ((l < 2) ? (scu & 0x0fu) : (scu >> 4)) + 1u);
                const int wu_lo = apply_sign4_i8(s_lo[iu], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_hi[iu], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq2_xs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 74;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
            const uint8_t sc = __ldg(blk + 66 + ib32);
            const uint32_t idx = q & 511u;
            const uint32_t s = parity_sign8(q >> 9);
            const float dw_ls = dw * (float)(2u * ((l < 2) ? (sc & 0x0fu) : (sc >> 4)) + 1u);
            const int w_lo = apply_sign4_i8(s_lo[idx], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_hi[idx], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

#undef PICK6

__global__ void k_dequant_iq2_xxs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 66;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t gidx = __ldg(blk + 2 + ib32 * 8 + l);
    const uint32_t aux1 = load_u32_ldg_aligned2(blk + 6 + ib32 * 8);
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t signs = s_ksigns[(aux1 >> (7 * l)) & 127u];
    const float db = d_w * (0.5f + (float)(aux1 >> 28));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + ib32 * 32 + l * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_dequant_iq2_xs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    __shared__ uint8_t s_ksigns[128];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 74;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
    const uint32_t gidx = q & 511u;
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t signs = s_ksigns[q >> 9];
    const uint8_t sc_b = __ldg(blk + 66 + ib32);
    const float db = d_w * (0.5f + (float)((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(512, 2) k_dequant_iq1_m_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 16 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 56;
    const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
    const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
    const float d_w = __half2float(__ushort_as_half(su16));

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const uint8_t qs_v = __ldg(blk + lane);
    const uint8_t qh_v = __ldg(blk + qh_off);
    const uint32_t g_idx = (l & 1) == 0
        ? ((uint32_t)qs_v | (((uint32_t)qh_v << 8) & 0x700u))
        : ((uint32_t)qs_v | (((uint32_t)qh_v << 4) & 0x700u));
    const uint32_t g_lo = s_lo[g_idx];
    const uint32_t g_hi = s_hi[g_idx];
    const float delta = ((l & 1) == 0 ? ((qh_v & 0x08u) != 0) : ((qh_v & 0x80u) != 0)) ? -0.125f : 0.125f;
    const uint32_t sc_word = (ib & 4) ? sc.y : sc.x;
    const float dl = d_w * (float)(2u * ((sc_word >> shift_sc) & 7u) + 1u);

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(dl * ((float)(int8_t)(g_lo & 0xffu) + delta), dl * ((float)(int8_t)((g_lo >> 8) & 0xffu) + delta));
    p[1] = __floats2half2_rn(dl * ((float)(int8_t)((g_lo >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((g_lo >> 24) & 0xffu) + delta));
    p[2] = __floats2half2_rn(dl * ((float)(int8_t)(g_hi & 0xffu) + delta), dl * ((float)(int8_t)((g_hi >> 8) & 0xffu) + delta));
    p[3] = __floats2half2_rn(dl * ((float)(int8_t)((g_hi >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((g_hi >> 24) & 0xffu) + delta));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_gather_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ row_idxs,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    d4[idx] = __ldg(s4 + (size_t)row_idxs[row] * dim4 + col4);
}

__global__ void k_gather_rows_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    const int32_t* __restrict__ row_idxs,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + (size_t)row_idxs[row] * dim4 + col4);
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    uint2 pack;
    pack.x = *reinterpret_cast<const uint32_t*>(&h01);
    pack.y = *reinterpret_cast<const uint32_t*>(&h23);
    reinterpret_cast<uint2*>(dst)[idx] = pack;
}

__global__ void k_weighted_add_rows(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idxs,
    const float* __restrict__ weights,
    int m, int dim
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)m * dim4;
    if (idx >= total) return;
    const int row = (int)(idx / dim4);
    const int col4 = (int)(idx - (size_t)row * dim4);
    const float w = weights[row];
    const float4 s = reinterpret_cast<const float4*>(src)[idx];
    float4* d4 = reinterpret_cast<float4*>(dst) + (size_t)tok_idxs[row] * dim4 + col4;
    float4 cur = *d4;
    cur.x += w * s.x;
    cur.y += w * s.y;
    cur.z += w * s.z;
    cur.w += w * s.w;
    *d4 = cur;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    const uint16_t lo = __half_as_ushort(__low2half(h2));
    const uint16_t hi = __half_as_ushort(__high2half(h2));
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ uint32_t pack_h16x2_to_u32(__half a, __half b) {
    const uint16_t lo = __half_as_ushort(a);
    const uint16_t hi = __half_as_ushort(b);
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__global__ void k_dequant_q8_0_soa_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int row_off, int N_total, int n_sub, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if ((size_t)blk_idx >= (size_t)n_sub * (size_t)nb) return;

    const size_t total_blks = (size_t)N_total * (size_t)nb;
    const size_t src_blk = (size_t)row_off * (size_t)nb + (size_t)blk_idx;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(W);
    const __half* d_base = reinterpret_cast<const __half*>(W + total_blks * 32);
    const float d = __half2float(__ldg(d_base + src_blk));
    const int8_t q = __ldg(qs_base + src_blk * 32 + lane);
    dst[(size_t)blk_idx * 32 + lane] = __float2half(d * (float)q);
}

__global__ void k_gemv_q8_0_soa_f32(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int8_t* qs_row = reinterpret_cast<const int8_t*>(W) + (size_t)n * (size_t)nb * 32;
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const float* x_row = X + (size_t)m * K;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(__ldg(d_row + b));
        const int8_t q = __ldg(qs_row + (size_t)b * 32 + lane);
        acc += (d * (float)q) * __ldg(x_row + b * 32 + lane);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)m * N + n] = acc;
    }
}

__global__ void k_gemv_q8_0_soa_q8_1_m1_sk2(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp >> 1;
    const int w_in_row = warp & 1;
    const int n = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (n < N) {
        const int nb = K >> 5;
        const size_t total_blks = (size_t)N * (size_t)nb;
        const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
        const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int b_off = lane >> 1;
        const int half_b = lane & 1;
        for (int b = w_in_row * 16 + b_off; b < nb; b += 32) {
            const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
            const float dw = __half2float(__ldg(d_row + b));
            const block_q8_1_dsv* yb = y_base + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc += (dw * dy) * (float)dp;
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) smem[row_in_blk][w_in_row] = acc;
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        Y[n] = smem[row_in_blk][0] + smem[row_in_blk][1];
    }
}

__global__ void k_gemv_q8_0_soa_q8_1_m1_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs0 = reinterpret_cast<const int4*>(W + (size_t)n0 * (size_t)nb * 32);
    const int4* qs1 = has1 ? (qs0 + (size_t)nb * 2) : qs0;
    const __half* d0 = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n0 * nb;
    const __half* d1 = has1 ? (d0 + nb) : d0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_off; b < nb; b += 16) {
        const block_q8_1_dsv* yb = y_base + b;
        const float dy = __ldg(&yb->ds.x);
        const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
        const int2 y_lo = __ldg(y2);
        const int2 y_hi = __ldg(y2 + 1);

        const int4 w0 = __ldg(qs0 + b * 2 + half_b);
        const int4 w1 = __ldg(qs1 + b * 2 + half_b);
        const float2 dw01 = __half22float2(__halves2half2(__ldg(d0 + b), __ldg(d1 + b)));
        const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
        const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
        acc0 += (dw01.x * dy) * (float)dp0;
        acc1 += (dw01.y * dy) * (float)dp1;
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}

__global__ void k_gemv_q8_0_soa_pair_m1(
    const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y1,
    float* __restrict__ Y2,
    int N1, int N2, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N1 + N2) return;

    const bool is_w1 = (row < N1);
    const int n = is_w1 ? row : (row - N1);
    const int N_sel = is_w1 ? N1 : N2;
    const uint8_t* W = is_w1 ? W1 : W2;
    float* Y = is_w1 ? Y1 : Y2;

    const int nb = K >> 5;
    const size_t total_blks = (size_t)N_sel * (size_t)nb;
    const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc = 0.0f;
    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        const block_q8_1_dsv* yb = y_base + b;
        const float dy = __ldg(&yb->ds.x);
        const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
        const int2 y_lo = __ldg(y2);
        const int2 y_hi = __ldg(y2 + 1);
        const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
        acc += (dw * dy) * (float)dp;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[n] = acc;
}

}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_mt_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs_row4 = reinterpret_cast<const int4*>(W + (size_t)n * (size_t)nb * 32);
    const __half* d_row = reinterpret_cast<const __half*>(W + total_blks * 32) + (size_t)n * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

__global__ void k_gemv_q8_0_soa_q8_1_mt(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_q8_0_soa_q8_1_mt_impl<1>(W, X_q8_1, Y, n, N, K); break;
        case 2: gemv_q8_0_soa_q8_1_mt_impl<2>(W, X_q8_1, Y, n, N, K); break;
        case 3: gemv_q8_0_soa_q8_1_mt_impl<3>(W, X_q8_1, Y, n, N, K); break;
        case 4: gemv_q8_0_soa_q8_1_mt_impl<4>(W, X_q8_1, Y, n, N, K); break;
        case 5: gemv_q8_0_soa_q8_1_mt_impl<5>(W, X_q8_1, Y, n, N, K); break;
        case 6: gemv_q8_0_soa_q8_1_mt_impl<6>(W, X_q8_1, Y, n, N, K); break;
        case 7: gemv_q8_0_soa_q8_1_mt_impl<7>(W, X_q8_1, Y, n, N, K); break;
        case 8: gemv_q8_0_soa_q8_1_mt_impl<8>(W, X_q8_1, Y, n, N, K); break;
        default: break;
    }
}

}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q8_0_soa_q8_1_mt_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out_idx, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out_idx / out_per_group;
    const int row_in_g = out_idx - g * out_per_group;
    const int nb = in_per_group >> 5;
    const size_t n_blks_g = (size_t)out_per_group * (size_t)nb;
    const size_t grp_bytes = n_blks_g * 34;
    const uint8_t* wg = W + (size_t)g * grp_bytes;
    const int4* qs_row4 = reinterpret_cast<const int4*>(wg) + (size_t)row_in_g * (size_t)(nb << 1);
    const __half* d_row = reinterpret_cast<const __half*>(wg + n_blks_g * 32) + (size_t)row_in_g * (size_t)nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 16) {
        const int4 w16 = __ldg(qs_row4 + b * 2 + half_b);
        const float dw = __half2float(__ldg(d_row + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + ((size_t)m * n_groups + g) * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp = __dp4a(w16.x, y_lo.x, __dp4a(w16.y, y_lo.y, __dp4a(w16.z, y_hi.x, __dp4a(w16.w, y_hi.y, 0))));
            acc[m] = fmaf(dw * dy, (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * total_out + out_idx] = v;
    }
}

extern "C" {

__global__ void k_grouped_gemv_q8_0_soa_q8_1_mt(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    if (out_idx >= total_out) return;
    switch (M) {
        case 1: grouped_gemv_q8_0_soa_q8_1_mt_impl<1>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 2: grouped_gemv_q8_0_soa_q8_1_mt_impl<2>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q8_0_soa_q8_1_mt_impl<3>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q8_0_soa_q8_1_mt_impl<4>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q8_0_soa_q8_1_mt_impl<5>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 6: grouped_gemv_q8_0_soa_q8_1_mt_impl<6>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 7: grouped_gemv_q8_0_soa_q8_1_mt_impl<7>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        case 8: grouped_gemv_q8_0_soa_q8_1_mt_impl<8>(W, X_q8_1, Y, out_idx, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__device__ __forceinline__ float q5k_dp_block_fast(
    uint4 hdr, uint32_t qs, uint32_t qh, int j, int q8_off,
    float2 ds_lo, float2 ds_hi, int q8_lo, int q8_hi
) {
    const float2 dm = __half22float2(__halves2half2(
        __ushort_as_half((uint16_t)(hdr.x & 0xffffu)),
        __ushort_as_half((uint16_t)(hdr.x >> 16))
    ));
    uint32_t sc0, m0, sc1, m1;
    if (j < 2) {
        const int sh = j << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        sc0 = y_s & 63u;
        sc1 = (y_s >> 8) & 63u;
        m0  = z_s & 63u;
        m1  = (z_s >> 8) & 63u;
    } else {
        const int sh = (j - 2) << 4;
        const uint32_t y_s = hdr.y >> sh;
        const uint32_t z_s = hdr.z >> sh;
        const uint32_t w_s = hdr.w >> sh;
        const uint32_t b0 = w_s & 0xffu;
        const uint32_t b1 = (w_s >> 8) & 0xffu;
        sc0 = (b0 & 0x0fu) | ((y_s & 0xc0u) >> 2);
        m0  = (b0 >> 4)    | ((z_s & 0xc0u) >> 2);
        sc1 = (b1 & 0x0fu) | (((y_s >> 8) & 0xc0u) >> 2);
        m1  = (b1 >> 4)    | (((z_s >> 8) & 0xc0u) >> 2);
    }
    const int q5_lo = (int)((qs & 0x0f0f0f0fu) | (((qh >> (2 * j))     & 0x01010101u) << 4));
    const int q5_hi = (int)(((qs >> 4) & 0x0f0f0f0fu) | (((qh >> (2 * j + 1)) & 0x01010101u) << 4));
    const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
    const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
    float res = dm.x * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
    if (q8_off == 0) {
        res -= dm.y * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
    }
    return res;
}

__global__ void __launch_bounds__(160, 6) k_q5_k_gate_up_swiglu_m1_sk5(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ out,
    int N, int K, float clamp
) {
    __shared__ float smem[5][2];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int nb = K >> 8;
    const int b_per_w = nb / 5;
    const int b_start = warp * b_per_w;
    const int b_end = b_start + b_per_w;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* wg_row = Wg + (size_t)n * row_bytes;
    const uint8_t* wu_row = Wu + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blkg = wg_row + (size_t)b * 176;
        const uint8_t* blku = wu_row + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(blkg));
        const uint32_t qsg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 48) + lane);
        const uint32_t qhg = __ldg(reinterpret_cast<const uint32_t*>(blkg + 16) + q8_off);

        const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
        const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
        const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc_g += q5k_dp_block_fast(hdrg, qsg, qhg, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc_u += q5k_dp_block_fast(hdru, qsu, qhu, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        smem[warp][0] = acc_g;
        smem[warp][1] = acc_u;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const float g = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0] + smem[4][0];
        const float u = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1] + smem[4][1];
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        out[n] = silu * uc;
    }
}

__global__ void __launch_bounds__(192, 5) k_gemv_q5_k_q8_1_m1_2rows_sk3(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][3][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair_in_blk = (warp >= 3) ? 1 : 0;
    const int w_in_pair = warp - pair_in_blk * 3;
    const int n0 = (blockIdx.x * 2 + pair_in_blk) * 2;
    const bool has0 = n0 < N;
    const bool has1 = (n0 + 1) < N;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (has0) {
        const int nb = K >> 8;
        const int b_per_w = nb / 3;
        const int b_start = w_in_pair * b_per_w;
        const int b_end = b_start + b_per_w;
        const size_t row_bytes = (size_t)nb * 176;
        const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
        const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
        const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

        const int j = lane >> 3;
        const int q8_off = lane & 7;
        const int sb_lo = 2 * j;
        const int sb_hi = 2 * j + 1;

        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w_row0 + (size_t)b * 176;
            const uint8_t* blk1 = w_row1 + (size_t)b * 176;
            const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

            const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
            const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
            const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

            const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
            const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
            const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
            acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
    }
    if (lane == 0) {
        smem[pair_in_blk][w_in_pair][0] = acc0;
        smem[pair_in_blk][w_in_pair][1] = acc1;
    }
    __syncthreads();
    if (w_in_pair == 0 && lane == 0 && has0) {
        Y[n0] = smem[pair_in_blk][0][0] + smem[pair_in_blk][1][0] + smem[pair_in_blk][2][0];
        if (has1) Y[n0 + 1] = smem[pair_in_blk][0][1] + smem[pair_in_blk][1][1] + smem[pair_in_blk][2][1];
    }
}

__global__ void __launch_bounds__(128, 8) k_gemv_q5_k_q8_1_m1_2rows_sk4(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[4][2];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int b_per_w = nb >> 2;
    const int b_start = warp * b_per_w;
    const int b_end = b_start + b_per_w;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const block_q8_1_dsv* y_lo = y_base + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_base + b * 8 + sb_hi;

        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        smem[warp][0] = acc0;
        smem[warp][1] = acc1;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        Y[n0] = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0];
        if (has1) Y[n0 + 1] = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1];
    }
}

__global__ void __launch_bounds__(512, 2) k_grouped_gemv_q5_k_q8_1_m1_q8out(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ Y_q8_1,
    int n_groups, int out_per_group, int in_per_group
) {
    __shared__ float s_out[32];

    const int blk32 = blockIdx.x;
    const int blk32_per_g = out_per_group >> 5;
    if (blk32 >= n_groups * blk32_per_g) return;
    const int g = blk32 / blk32_per_g;
    const int row_base = (blk32 - g * blk32_per_g) << 5;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx0 = g * out_per_group + row_base + warp * 2;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)out_idx0 * row_bytes;
    const uint8_t* w_row1 = w_row0 + row_bytes;
    const block_q8_1_dsv* y_g = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1) + (size_t)g * nb32;

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);

        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);

        const block_q8_1_dsv* y_lo = y_g + b * 8 + sb_lo;
        const block_q8_1_dsv* y_hi = y_g + b * 8 + sb_hi;
        const float2 ds_lo = __ldg(&y_lo->ds);
        const float2 ds_hi = __ldg(&y_hi->ds);
        const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
        const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

        acc0 += q5k_dp_block_fast(hdr0, qs0, qh0, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
        acc1 += q5k_dp_block_fast(hdr1, qs1, qh1, j, q8_off, ds_lo, ds_hi, q8_lo, q8_hi);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        s_out[warp * 2] = acc0;
        s_out[warp * 2 + 1] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const float v = s_out[lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(Y_q8_1) + blk32;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

__global__ void k_hc_post_inplace_pre_rms_norm_q8_1(
    const float* __restrict__ cur,
    float* __restrict__ residual,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    const float* __restrict__ pre_attn,
    const float* __restrict__ norm_w,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8_1,
    int nt, int dim, float eps
) {
    __shared__ float s_sum[16];
    __shared__ float s_scale;
    const int t = blockIdx.x;
    if (t >= nt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;

    const float* c_row = cur + (size_t)t * dim;
    float* r0_row = residual + ((size_t)t * 4 + 0) * dim;
    float* r1_row = r0_row + dim;
    float* r2_row = r1_row + dim;
    float* r3_row = r2_row + dim;

    const float* p = post + (size_t)t * 4;
    const float* cb = comb + (size_t)t * 16;
    const float* pr = pre_attn + (size_t)t * 4;

    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];

    float vals[10];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float cv = __ldg(c_row + d);
            const float r0 = r0_row[d];
            const float r1 = r1_row[d];
            const float r2 = r2_row[d];
            const float r3 = r3_row[d];

            const float o0 = p0 * cv + cb[0] * r0 + cb[4] * r1 + cb[8]  * r2 + cb[12] * r3;
            const float o1 = p1 * cv + cb[1] * r0 + cb[5] * r1 + cb[9]  * r2 + cb[13] * r3;
            const float o2 = p2 * cv + cb[2] * r0 + cb[6] * r1 + cb[10] * r2 + cb[14] * r3;
            const float o3 = p3 * cv + cb[3] * r0 + cb[7] * r1 + cb[11] * r2 + cb[15] * r3;

            r0_row[d] = o0;
            r1_row[d] = o1;
            r2_row[d] = o2;
            r3_row[d] = o3;

            const float v = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3;
            vals[k] = v;
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_scale = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    float* yf_row = (y_f32 != nullptr) ? (y_f32 + (size_t)t * dim) : nullptr;
    block_q8_1_dsv* yq_row = (y_q8_1 != nullptr) ? (reinterpret_cast<block_q8_1_dsv*>(y_q8_1) + (size_t)t * nb32) : nullptr;

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int blk = warp + k * 16;
        if (blk < nb32) {
            const int d = blk * 32 + lane;
            const float yv = vals[k] * scale * __ldg(norm_w + d);
            if (yf_row != nullptr) yf_row[d] = yv;
            if (yq_row != nullptr) {
                const float amax = warp_reduce_max(fabsf(yv));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(yv * id);
                q = max(-127, min(127, q));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_dsv* out = yq_row + blk;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
        }
    }
}

__global__ void k_gemv_bf16_f32_m1_3rows(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[3][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 3;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const bool has2 = (n0 + 2) < N;

    const int k8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)n0 * K);
    const uint4* w1 = has1 ? (w0 + k8) : w0;
    const uint4* w2 = has2 ? (w0 + 2 * (size_t)k8) : w0;
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int idx = threadIdx.x; idx < k8; idx += 256) {
        const float4 xa = __ldg(x4 + (idx << 1));
        const float4 xb = __ldg(x4 + (idx << 1) + 1);
        const uint4 v0 = __ldg(w0 + idx);
        const uint4 v1 = __ldg(w1 + idx);
        const uint4 v2 = __ldg(w2 + idx);
        a0 += __uint_as_float(v0.x << 16) * xa.x + __uint_as_float(v0.x & 0xffff0000u) * xa.y
            + __uint_as_float(v0.y << 16) * xa.z + __uint_as_float(v0.y & 0xffff0000u) * xa.w
            + __uint_as_float(v0.z << 16) * xb.x + __uint_as_float(v0.z & 0xffff0000u) * xb.y
            + __uint_as_float(v0.w << 16) * xb.z + __uint_as_float(v0.w & 0xffff0000u) * xb.w;
        a1 += __uint_as_float(v1.x << 16) * xa.x + __uint_as_float(v1.x & 0xffff0000u) * xa.y
            + __uint_as_float(v1.y << 16) * xa.z + __uint_as_float(v1.y & 0xffff0000u) * xa.w
            + __uint_as_float(v1.z << 16) * xb.x + __uint_as_float(v1.z & 0xffff0000u) * xb.y
            + __uint_as_float(v1.w << 16) * xb.z + __uint_as_float(v1.w & 0xffff0000u) * xb.w;
        a2 += __uint_as_float(v2.x << 16) * xa.x + __uint_as_float(v2.x & 0xffff0000u) * xa.y
            + __uint_as_float(v2.y << 16) * xa.z + __uint_as_float(v2.y & 0xffff0000u) * xa.w
            + __uint_as_float(v2.z << 16) * xb.x + __uint_as_float(v2.z & 0xffff0000u) * xb.y
            + __uint_as_float(v2.w << 16) * xb.z + __uint_as_float(v2.w & 0xffff0000u) * xb.w;
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    if (lane == 0) {
        smem[0][warp] = a0;
        smem[1][warp] = a1;
        smem[2][warp] = a2;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (n0 + r < N) {
                float v = (lane < 8) ? smem[r][lane] : 0.0f;
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) Y[n0 + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_dsv41_attn_mqa_tc_f16(
    const float* __restrict__ q,
    const __half* __restrict__ raw_ring,
    const __half* __restrict__ comp_cache,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ n_visible,
    const int32_t* __restrict__ pos,
    const float* __restrict__ attn_sinks,
    __half* __restrict__ part_acc_f16,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int nt, int n_head, int head_dim, int swa_window, int raw_ring_size,
    int comp_stride, int k_sel, float kq_scale, int split_kv
) {
    __shared__ __half s_kv[8][520];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= nt) return;

    const int cur_pos = pos[t];
    const int raw_start = max(0, cur_pos - swa_window + 1);
    const int n_raw = cur_pos - raw_start + 1;
    const int n_comp = (comp_cache != nullptr && topk_ids != nullptr && n_visible != nullptr)
        ? min(n_visible[t], k_sel)
        : 0;
    const int n_total = n_raw + n_comp;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* row_ids = (n_comp > 0) ? (topk_ids + (size_t)t * k_sel) : nullptr;

    const int d_base = warp * 64;
    uint32_t q_frag[8][2];
    float acc[8][4];
    const float* q_t = q + (size_t)t * n_head * head_dim;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < n_head) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_t + (size_t)h0 * head_dim + col));
            q_frag[u][0] = pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < n_head) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_t + (size_t)h1 * head_dim + col));
            q_frag[u][1] = pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }

    float m0 = (split_id == 0 && h0 < n_head) ? attn_sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < n_head) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < n_head) ? attn_sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < n_head) ? 1.0f : 0.0f;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int k_idx = k0 + warp;
            const __half* src = nullptr;
            if (k_idx < n_raw) {
                src = raw_ring + (size_t)((raw_start + k_idx) % raw_ring_size) * head_dim;
            } else {
                const int row = row_ids[k_idx - n_raw];
                if (row >= 0) src = comp_cache + (size_t)row * comp_stride;
            }
            if (lane == 0) s_valid[warp] = (src != nullptr) ? 1u : 0u;
            uint4* d4 = reinterpret_cast<uint4*>(&s_kv[warp][0]);
            if (src != nullptr) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                d4[lane]      = __ldg(s4 + lane);
                d4[lane + 32] = __ldg(s4 + lane + 32);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                d4[lane] = z;
                d4[lane + 32] = z;
            }
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            uint4* d4 = reinterpret_cast<uint4*>(&s_kv[warp][0]);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            d4[lane] = z;
            d4[lane + 32] = z;
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][d_base + u * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[u][0]), "r"(q_frag[u][1]), "r"(b0)
            );
        }

        s_scores[warp][groupID][tid * 2]     = s0;
        s_scores[warp][groupID][tid * 2 + 1] = s1;
        s_scores[warp][groupID + 8][tid * 2]     = s2;
        s_scores[warp][groupID + 8][tid * 2 + 1] = s3;
        __syncthreads();

        float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ts0 += s_scores[w][groupID][tid * 2];
            ts1 += s_scores[w][groupID][tid * 2 + 1];
            ts2 += s_scores[w][groupID + 8][tid * 2];
            ts3 += s_scores[w][groupID + 8][tid * 2 + 1];
        }
        const bool v_even = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
        const bool v_odd  = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
        ts0 = v_even ? (ts0 * kq_scale) : -INFINITY;
        ts1 = v_odd  ? (ts1 * kq_scale) : -INFINITY;
        ts2 = v_even ? (ts2 * kq_scale) : -INFINITY;
        ts3 = v_odd  ? (ts3 * kq_scale) : -INFINITY;

        float tm0 = fmaxf(ts0, ts1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        const float m0_new = fmaxf(m0, tm0);
        const float exp_m0 = (l0 > 0.0f && m0_new > -1e30f) ? expf(m0 - m0_new) : 0.0f;
        const float p0 = (v_even && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
        const float p1 = (v_odd  && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
        float tl0 = p0 + p1;
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        l0 = l0 * exp_m0 + tl0;
        m0 = m0_new;

        float tm1 = fmaxf(ts2, ts3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float m1_new = fmaxf(m1, tm1);
        const float exp_m1 = (l1 > 0.0f && m1_new > -1e30f) ? expf(m1 - m1_new) : 0.0f;
        const float p2 = (v_even && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
        const float p3 = (v_odd  && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
        float tl1 = p2 + p3;
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l1 = l1 * exp_m1 + tl1;
        m1 = m1_new;

        const uint32_t a0 = pack_f32x2_to_h2_u32(p0, p1);
        const uint32_t a1 = pack_f32x2_to_h2_u32(p2, p3);

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u][0] *= exp_m0;
            acc[u][1] *= exp_m0;
            acc[u][2] *= exp_m1;
            acc[u][3] *= exp_m1;
            const int col_v = d_base + u * 8 + groupID;
            const uint32_t b0 = pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (h0 < n_head) {
        const size_t slot0 = ((size_t)t * n_head + h0) * (size_t)split_kv + (size_t)split_id;
        if (warp == 0 && tid == 0) {
            part_m[slot0] = m0;
            part_l[slot0] = l0;
        }
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __half* dst0 = part_acc_f16 + slot0 * head_dim;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(acc[u][0] * inv_l0, acc[u][1] * inv_l0);
        }
    }
    if (h1 < n_head) {
        const size_t slot1 = ((size_t)t * n_head + h1) * (size_t)split_kv + (size_t)split_id;
        if (warp == 0 && tid == 0) {
            part_m[slot1] = m1;
            part_l[slot1] = l1;
        }
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __half* dst1 = part_acc_f16 + slot1 * head_dim;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            *reinterpret_cast<__half2*>(dst1 + col) = __floats2half2_rn(acc[u][2] * inv_l1, acc[u][3] * inv_l1);
        }
    }
}

__global__ void k_dsv41_attn_split_reduce_f16(
    const __half* __restrict__ part_acc_f16,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const int32_t* __restrict__ pos,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int nt, int n_head, int head_dim, int split_kv,
    int n_nope, int n_rot,
    float freq_base, float freq_scale, float ext_factor, float attn_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    __shared__ float s_w[16];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= nt) return;

    const size_t base_slot = ((size_t)t * n_head + h) * (size_t)split_kv;
    if (threadIdx.x == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            m_g = fmaxf(m_g, part_m[base_slot + s]);
        }
        float l_tot = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float ls = part_l[base_slot + s];
            const float w = (ls > 0.0f) ? (expf(part_m[base_slot + s] - m_g) * ls) : 0.0f;
            s_w[s] = w;
            l_tot += w;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            s_w[s] *= inv_l;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nope_blks = n_nope >> 5;
    const int blks_per_head = head_dim >> 5;
    const int pos_t = (out_q8_1 != nullptr) ? pos[t] : 0;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int b_in_head = warp * 2 + p;
        const int d = b_in_head * 32 + lane;
        float v = 0.0f;
        for (int s = 0; s < split_kv; ++s) {
            const float w = s_w[s];
            if (w != 0.0f) {
                v += w * __half2float(__ldg(part_acc_f16 + (base_slot + (size_t)s) * head_dim + d));
            }
        }

        if (out_q8_1 != nullptr) {
            if (b_in_head >= nope_blks) {
                const int pair = ((b_in_head - nope_blks) << 4) + (lane >> 1);
                if (pair < (n_rot >> 1)) {
                    float c, s_val;
                    dsv41_rope_cs(
                        pair, pos_t, n_rot,
                        freq_base, freq_scale, ext_factor, attn_factor,
                        n_ctx_orig, beta_fast, beta_slow, -1.0f,
                        &c, &s_val
                    );
                    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
                    v = ((lane & 1) == 0) ? (v * c - partner * s_val) : (partner * s_val + v * c);
                }
            }
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(out_q8_1)
                + ((size_t)t * n_head + h) * blks_per_head + b_in_head;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        } else {
            out_f32[((size_t)t * n_head + h) * head_dim + d] = v;
        }
    }
}

#define PICK6(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__device__ __forceinline__ float2 iq1m_dp8_pair_direct(
    uint2 sc0, uint8_t qs0, uint8_t qh0,
    uint2 sc1, uint8_t qs1, uint8_t qh1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    bool sc_hi, int shift_sc, int qh_shift, uint32_t delta_mask,
    int2 q8, int sq, float dy
) {
    const uint16_t su0 = (uint16_t)(((sc0.x >> 12) & 0x000fu) | ((sc0.x >> 24) & 0x00f0u) | ((sc0.y >> 4) & 0x0f00u) | ((sc0.y >> 16) & 0xf000u));
    const uint16_t su1 = (uint16_t)(((sc1.x >> 12) & 0x000fu) | ((sc1.x >> 24) & 0x00f0u) | ((sc1.y >> 4) & 0x0f00u) | ((sc1.y >> 16) & 0xf000u));
    const float2 dw = __half22float2(__halves2half2(__ushort_as_half(su0), __ushort_as_half(su1)));
    const uint32_t i0 = (uint32_t)qs0 | (((uint32_t)qh0 << qh_shift) & 0x700u);
    const uint32_t i1 = (uint32_t)qs1 | (((uint32_t)qh1 << qh_shift) & 0x700u);
    const int ls0 = (int)(2u * (((sc_hi ? sc0.y : sc0.x) >> shift_sc) & 7u) + 1u);
    const int ls1 = (int)(2u * (((sc_hi ? sc1.y : sc1.x) >> shift_sc) & 7u) + 1u);
    const int dt0 = (qh0 & delta_mask) ? -sq : sq;
    const int dt1 = (qh1 & delta_mask) ? -sq : sq;
    const int dp0 = __dp4a((int)s_lo[i0], q8.x, __dp4a((int)s_hi[i0], q8.y, dt0));
    const int dp1 = __dp4a((int)s_lo[i1], q8.x, __dp4a((int)s_hi[i1], q8.y, dt1));
    return make_float2((dw.x * dy) * (float)(ls0 * dp0), (dw.y * dy) * (float)(ls1 * dp1));
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_gate_up_swiglu_q8_r2(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t saved_lo = (warp == 0) ? s_lo[lane] : 0u;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk32 = tile - h * n_tiles_h;
        const int n0 = blk32 * 32 + warp * 2;
        const bool has0 = n0 < ff_exp;
        const bool has1 = (n0 + 1) < ff_exp;

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (has0) {
            const uint8_t* wg0 = reinterpret_cast<const uint8_t*>(PICK6(h, g0, g1, g2, g3, g4, g5)) + (size_t)n0 * row_bytes;
            const uint8_t* wu0 = reinterpret_cast<const uint8_t*>(PICK6(h, u0, u1, u2, u3, u4, u5)) + (size_t)n0 * row_bytes;
            const uint8_t* wg1 = has1 ? (wg0 + row_bytes) : wg0;
            const uint8_t* wu1 = has1 ? (wu0 + row_bytes) : wu0;

            for (int b = 0; b < nb; ++b) {
                const size_t boff = (size_t)b * 56;
                const uint8_t* bg0 = wg0 + boff;
                const uint8_t* bu0 = wu0 + boff;
                const uint8_t* bg1 = wg1 + boff;
                const uint8_t* bu1 = wu1 + boff;

                const block_q8_1_dsv* yb = y_row + b * 8 + ib;
                const float dy = __ldg(&yb->ds.x);
                const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

                const uint2 scg0 = __ldg(reinterpret_cast<const uint2*>(bg0 + 48));
                const uint8_t qsg0 = __ldg(bg0 + lane), qhg0 = __ldg(bg0 + qh_off);
                const uint2 scg1 = __ldg(reinterpret_cast<const uint2*>(bg1 + 48));
                const uint8_t qsg1 = __ldg(bg1 + lane), qhg1 = __ldg(bg1 + qh_off);
                const uint2 scu0 = __ldg(reinterpret_cast<const uint2*>(bu0 + 48));
                const uint8_t qsu0 = __ldg(bu0 + lane), qhu0 = __ldg(bu0 + qh_off);
                const uint2 scu1 = __ldg(reinterpret_cast<const uint2*>(bu1 + 48));
                const uint8_t qsu1 = __ldg(bu1 + lane), qhu1 = __ldg(bu1 + qh_off);

                const float2 tg = iq1m_dp8_pair_direct(
                    scg0, qsg0, qhg0, scg1, qsg1, qhg1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                const float2 tu = iq1m_dp8_pair_direct(
                    scu0, qsu0, qhu0, scu1, qsu1, qhu1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                ag0 += tg.x;
                ag1 += tg.y;
                au0 += tu.x;
                au1 += tu.y;
            }
        }

        const float g0v = warp_reduce_sum(ag0) * 0.125f;
        const float u0v = warp_reduce_sum(au0) * 0.125f;
        const float g1v = warp_reduce_sum(ag1) * 0.125f;
        const float u1v = warp_reduce_sum(au1) * 0.125f;

        __syncthreads();
        if (lane == 0) {
            const float silu0 = fminf(g0v / (1.0f + expf(-g0v)), clamp);
            const float uc0 = fminf(fmaxf(u0v, -clamp), clamp);
            s_lo[warp * 2] = __float_as_uint(has0 ? (silu0 * uc0) : 0.0f);
            const float silu1 = fminf(g1v / (1.0f + expf(-g1v)), clamp);
            const float uc1 = fminf(fmaxf(u1v, -clamp), clamp);
            s_lo[warp * 2 + 1] = __float_as_uint(has1 ? (silu1 * uc1) : 0.0f);
        }
        __syncthreads();
        if (warp == 0) {
            const float v = __uint_as_float(s_lo[lane]);
            s_lo[lane] = saved_lo;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1) + (size_t)h * n_tiles_h + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2) k_moe6_iq1_m_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[2048];
    __shared__ uint32_t s_hi[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_lo[i] = iq1m_scale8_u32((uint32_t)ge);
        s_hi[i] = iq1m_scale8_u32((uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 56;
    const int n_tiles_n = (N + 63) >> 6;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib = lane >> 2;
    const int l = lane & 3;
    const int qh_off = 32 + ib * 2 + (l >> 1);
    const int shift_sc = 6 * (ib & 1) + 3 * (l >> 1) + ((ib & 2) ? 16 : 0);
    const int qh_shift = (l & 1) ? 4 : 8;
    const uint32_t delta_mask = (l & 1) ? 0x80u : 0x08u;
    const bool sc_hi = (ib & 4) != 0;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 16 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 56;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const uint2 sc0 = __ldg(reinterpret_cast<const uint2*>(q0 + 48));
                const uint8_t qs0 = __ldg(q0 + lane), qh0 = __ldg(q0 + qh_off);
                const uint2 sc1 = __ldg(reinterpret_cast<const uint2*>(q1 + 48));
                const uint8_t qs1 = __ldg(q1 + lane), qh1 = __ldg(q1 + qh_off);
                const float2 t01 = iq1m_dp8_pair_direct(
                    sc0, qs0, qh0, sc1, qs1, qh1,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const uint2 sc2 = __ldg(reinterpret_cast<const uint2*>(q2 + 48));
                const uint8_t qs2 = __ldg(q2 + lane), qh2 = __ldg(q2 + qh_off);
                const uint2 sc3 = __ldg(reinterpret_cast<const uint2*>(q3 + 48));
                const uint8_t qs3 = __ldg(q3 + lane), qh3 = __ldg(q3 + qh_off);
                const float2 t23 = iq1m_dp8_pair_direct(
                    sc2, qs2, qh2, sc3, qs3, qh3,
                    s_lo, s_hi, sc_hi, shift_sc, qh_shift, delta_mask, q8, sq, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__device__ __forceinline__ float2 iq2xxs_dp_pair_direct(
    __half d0, uint8_t g0, uint32_t a1_0,
    __half d1, uint8_t g1, uint32_t a1_1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    int sign_shift, int2 q8, float dy
) {
    const float2 dw = __half22float2(__halves2half2(d0, d1));
    return make_float2(
        iq2xxs_dp_term(dw.x, s_lo[g0], s_hi[g0], a1_0, sign_shift, q8, dy),
        iq2xxs_dp_term(dw.y, s_lo[g1], s_hi[g1], a1_1, sign_shift, q8, dy)
    );
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 66;
    const int n_tiles_n = (N + 31) >> 5;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 8 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 66;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const __half dh0 = __ldg(reinterpret_cast<const __half*>(q0));
                const __half dh1 = __ldg(reinterpret_cast<const __half*>(q1));
                const uint8_t gi0 = __ldg(q0 + g_off), gi1 = __ldg(q1 + g_off);
                const uint32_t au0 = load_u32_ldg_aligned2(q0 + a1_off);
                const uint32_t au1 = load_u32_ldg_aligned2(q1 + a1_off);
                const float2 t01 = iq2xxs_dp_pair_direct(
                    dh0, gi0, au0, dh1, gi1, au1, s_lo, s_hi, sign_shift, q8, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const __half dh2 = __ldg(reinterpret_cast<const __half*>(q2));
                const __half dh3 = __ldg(reinterpret_cast<const __half*>(q3));
                const uint8_t gi2 = __ldg(q2 + g_off), gi3 = __ldg(q3 + g_off);
                const uint32_t au2 = load_u32_ldg_aligned2(q2 + a1_off);
                const uint32_t au3 = load_u32_ldg_aligned2(q3 + a1_off);
                const float2 t23 = iq2xxs_dp_pair_direct(
                    dh2, gi2, au2, dh3, gi3, au3, s_lo, s_hi, sign_shift, q8, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

__device__ __forceinline__ float2 iq2xs_dp_pair_direct(
    __half d0, uint16_t q0, uint8_t sc0,
    __half d1, uint16_t q1, uint8_t sc1,
    const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    int l, int2 q8, float dy
) {
    const float2 dw = __half22float2(__halves2half2(d0, d1));
    const uint32_t i0 = q0 & 511u, i1 = q1 & 511u;
    return make_float2(
        iq2xs_dp_term(dw.x, s_lo[i0], s_hi[i0], q0, sc0, l, q8, dy),
        iq2xs_dp_term(dw.y, s_lo[i1], s_hi[i1], q1, sc1, l, q8, dy)
    );
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_down_p4_r2(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint64_t ge0 = __ldg(iq2xs_grid + threadIdx.x);
    const uint64_t ge1 = __ldg(iq2xs_grid + threadIdx.x + 256);
    s_lo[threadIdx.x] = (uint32_t)ge0;
    s_hi[threadIdx.x] = (uint32_t)(ge0 >> 32);
    s_lo[threadIdx.x + 256] = (uint32_t)ge1;
    s_hi[threadIdx.x + 256] = (uint32_t)(ge1 >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 74;
    const int n_tiles_n = (N + 31) >> 5;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int blk_n = tile - h * n_tiles_n;
        const int n0 = (blk_n * 8 + warp) * 4;
        if (n0 >= N) continue;
        const bool has1 = (n0 + 1) < N;
        const bool has2 = (n0 + 2) < N;
        const bool has3 = (n0 + 3) < N;

        const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
        const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
        const uint8_t* wd2 = has2 ? (wd0 + 2 * row_bytes) : wd0;
        const uint8_t* wd3 = has3 ? (wd0 + 3 * row_bytes) : wd0;
        const float wt = PICK6(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 74;
            const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
            const float dy = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);

            {
                const uint8_t* q0 = wd0 + boff;
                const uint8_t* q1 = wd1 + boff;
                const __half dh0 = __ldg(reinterpret_cast<const __half*>(q0));
                const __half dh1 = __ldg(reinterpret_cast<const __half*>(q1));
                const uint16_t qi0 = __ldg(reinterpret_cast<const uint16_t*>(q0 + 2) + lane);
                const uint16_t qi1 = __ldg(reinterpret_cast<const uint16_t*>(q1 + 2) + lane);
                const uint8_t sc0 = __ldg(q0 + 66 + ib32), sc1 = __ldg(q1 + 66 + ib32);
                const float2 t01 = iq2xs_dp_pair_direct(
                    dh0, qi0, sc0, dh1, qi1, sc1, s_lo, s_hi, l, q8, dy
                );
                a0 += t01.x;
                a1 += t01.y;
            }
            {
                const uint8_t* q2 = wd2 + boff;
                const uint8_t* q3 = wd3 + boff;
                const __half dh2 = __ldg(reinterpret_cast<const __half*>(q2));
                const __half dh3 = __ldg(reinterpret_cast<const __half*>(q3));
                const uint16_t qi2 = __ldg(reinterpret_cast<const uint16_t*>(q2 + 2) + lane);
                const uint16_t qi3 = __ldg(reinterpret_cast<const uint16_t*>(q3 + 2) + lane);
                const uint8_t sc2 = __ldg(q2 + 66 + ib32), sc3 = __ldg(q3 + 66 + ib32);
                const float2 t23 = iq2xs_dp_pair_direct(
                    dh2, qi2, sc2, dh3, qi3, sc3, s_lo, s_hi, l, q8, dy
                );
                a2 += t23.x;
                a3 += t23.y;
            }
        }

        const float t0 = warp_reduce_sum(a0) * wt;
        const float t1 = warp_reduce_sum(a1) * wt;
        const float t2 = warp_reduce_sum(a2) * wt;
        const float t3 = warp_reduce_sum(a3) * wt;
        if (lane == 0) {
            float* out_h = tmp_down + (size_t)h * N;
            if (has3 && ((N & 3) == 0)) {
                *reinterpret_cast<float4*>(out_h + n0) = make_float4(t0, t1, t2, t3);
            } else {
                out_h[n0] = t0;
                if (has1) out_h[n0 + 1] = t1;
                if (has2) out_h[n0 + 2] = t2;
                if (has3) out_h[n0 + 3] = t3;
            }
        }
    }
}

#undef PICK6

__global__ void k_pool_mhc_mean(
    const float* __restrict__ inp,
    float* __restrict__ dst,
    int nt, int dim, int slot_idx
) {
    const int dim4 = dim >> 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)nt * (size_t)dim4;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)dim4);
    const int d4 = (int)(idx - (size_t)t * (size_t)dim4);

    const float4* s4 = reinterpret_cast<const float4*>(inp) + ((size_t)t * 4) * dim4 + d4;
    const float4 v0 = __ldg(s4 + 0 * dim4);
    const float4 v1 = __ldg(s4 + 1 * dim4);
    const float4 v2 = __ldg(s4 + 2 * dim4);
    const float4 v3 = __ldg(s4 + 3 * dim4);

    float4* dst4 = reinterpret_cast<float4*>(dst) + ((size_t)t * 3 + (size_t)slot_idx) * dim4 + d4;
    *dst4 = make_float4(
        0.25f * (v0.x + v1.x + v2.x + v3.x),
        0.25f * (v0.y + v1.y + v2.y + v3.y),
        0.25f * (v0.z + v1.z + v2.z + v3.z),
        0.25f * (v0.w + v1.w + v2.w + v3.w)
    );
}

__global__ void k_dspark_attn_bidir_swa(
    const float* __restrict__ q,
    const __half* __restrict__ mtp_ring,
    const float* __restrict__ kv_blk_f32,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    int nt, int n_head, int head_dim, int swa_window, int committed_len, float kq_scale
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][512];

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int n_warps = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (h >= n_head || t >= nt) return;

    const float2* q2 = reinterpret_cast<const float2*>(q + ((size_t)t * n_head + h) * head_dim);
    float q_r[16];
    float acc[16];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float2 qv = __ldg(q2 + u * 32 + lane);
        q_r[2 * u]     = qv.x;
        q_r[2 * u + 1] = qv.y;
        acc[2 * u]     = 0.0f;
        acc[2 * u + 1] = 0.0f;
    }

    float m = (warp == 0) ? attn_sinks[h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;

    const int ring_start = max(0, committed_len - swa_window);
    const int n_ring = committed_len - ring_start;
    const int n_total = n_ring + nt;

    for (int j = warp; j < n_total; j += n_warps) {
        float k_r[16];
        float dp = 0.0f;
        if (j < n_ring) {
            const int slot = (ring_start + j) % swa_window;
            const __half2* k2 = reinterpret_cast<const __half2*>(mtp_ring + (size_t)slot * head_dim);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __half22float2(__ldg(k2 + u * 32 + lane));
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
        } else {
            const int bj = j - n_ring;
            const float2* k2 = reinterpret_cast<const float2*>(kv_blk_f32 + (size_t)bj * head_dim);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __ldg(k2 + u * 32 + lane);
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
        }
        const float score = warp_reduce_sum(dp) * kq_scale;
        const float m_new = fmaxf(m, score);
        const float exp_m = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float exp_s = expf(score - m_new);
        l = l * exp_m + exp_s;
        m = m_new;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
        }
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        s_acc[warp][d]     = acc[2 * u];
        s_acc[warp][d + 1] = acc[2 * u + 1];
    }
    __syncthreads();

    float m_g = s_m[0];
    for (int w = 1; w < n_warps; ++w) m_g = fmaxf(m_g, s_m[w]);
    float ew[8];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        ew[w] = (w < n_warps && s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
        l_tot += (w < n_warps) ? (ew[w] * s_l[w]) : 0.0f;
    }
    const float inv_l = 1.0f / l_tot;

    float* out_ptr = out + ((size_t)t * n_head + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < n_warps; ++w) v += ew[w] * s_acc[w][d];
        out_ptr[d] = v * inv_l;
    }
}

__device__ __forceinline__ float warp_reduce_sum8(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ int apply_sign4_i8_v2(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return (int)((g ^ mask) + ones);
}

__device__ __forceinline__ int dp8_iq2_s7(uint2 gv, uint32_t s7, int2 q8, int acc) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    return __dp4a(apply_sign4_i8_v2(gv.x, s_lo), q8.x,
           __dp4a(apply_sign4_i8_v2(gv.y, s_hi), q8.y, acc));
}

__device__ __forceinline__ void iq1m_soa16_v2_dp32_row(
    int R,
    const uint4 qs4, const uint2 qh4, const uint32_t sc24,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh  = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;

    int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
    {
        const uint32_t i0 = ((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8);
        const uint2 g0 = s_grid[i0];
        dp_lo = __dp4a((int)g0.x, q8_0.x, __dp4a((int)g0.y, q8_0.y, dp_lo));
    }
    {
        const uint32_t i1 = ((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8);
        const uint2 g1 = s_grid[i1];
        dp_lo = __dp4a((int)g1.x, q8_1.x, __dp4a((int)g1.y, q8_1.y, dp_lo));
    }
    int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
    {
        const uint32_t i2 = ((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8);
        const uint2 g2 = s_grid[i2];
        dp_hi = __dp4a((int)g2.x, q8_2.x, __dp4a((int)g2.y, q8_2.y, dp_hi));
    }
    {
        const uint32_t i3 = ((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8);
        const uint2 g3 = s_grid[i3];
        dp_hi = __dp4a((int)g3.x, q8_3.x, __dp4a((int)g3.y, q8_3.y, dp_hi));
    }
    const int ls_lo = (int)((((sc24 >> (R * 6)) & 7u) << 1) | 1u);
    const int ls_hi = (int)((((sc24 >> (R * 6 + 3)) & 7u) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq1m_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g, int sc_w0, int sc_w1, int sc_bsh,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(blk_base + 768) + g);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(blk_base + 800 + g * 24);
    const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq1m_soa16_v2_dp32_row(0, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
    iq1m_soa16_v2_dp32_row(1, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
    iq1m_soa16_v2_dp32_row(2, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
    iq1m_soa16_v2_dp32_row(3, qs4, qh4, sc24, s_grid, q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2xxs_soa16_v2_dp32_row(
    int R,
    const uint4 qs4, const uint32_t a1,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh = R * 8;
    int dp = dp8_iq2_s7(s_grid[(qs4.x >> qs_sh) & 0xffu], a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(s_grid[(qs4.y >> qs_sh) & 0xffu], (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(s_grid[(qs4.z >> qs_sh) & 0xffu], (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(s_grid[(qs4.w >> qs_sh) & 0xffu], (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq2xxs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(blk_base + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2xxs_soa16_v2_dp32_row(0, qs4, a4.x, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2xxs_soa16_v2_dp32_row(1, qs4, a4.y, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2xxs_soa16_v2_dp32_row(2, qs4, a4.z, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2xxs_soa16_v2_dp32_row(3, qs4, a4.w, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2xs_soa16_v2_dp32_row(
    int R,
    const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
    const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
    const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
    const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
    int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, q8_0, 0);
    dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, q8_1, dp_lo);
    int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, q8_2, 0);
    dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, q8_3, dp_hi);
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2xs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 1152) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2xs_soa16_v2_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2xs_soa16_v2_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2xs_soa16_v2_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2xs_soa16_v2_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__global__ void k_repack_iq1_m_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 56;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = ib * 4;
    const int qh_off0 = 32 + ib * 2;
    const int sc_w16 = ib >> 1;
    const int sc_sh6 = (ib & 1) ? 6 : 0;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 896;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 56;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 56;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 56;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 56;

        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = q_base + l;
            ql[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8)
                  | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint32_t b0_0 = r0[qh_off0],     b0_1 = r1[qh_off0],     b0_2 = r2[qh_off0],     b0_3 = r3[qh_off0];
        const uint32_t b1_0 = r0[qh_off0 + 1], b1_1 = r1[qh_off0 + 1], b1_2 = r2[qh_off0 + 1], b1_3 = r3[qh_off0 + 1];
        const uint32_t h0 = (b0_0 & 0xfu) | ((b0_1 & 0xfu) << 4) | ((b0_2 & 0xfu) << 8) | ((b0_3 & 0xfu) << 12);
        const uint32_t h1 = (b0_0 >> 4)   | ((b0_1 >> 4) << 4)   | ((b0_2 >> 4) << 8)   | ((b0_3 >> 4) << 12);
        const uint32_t h2 = (b1_0 & 0xfu) | ((b1_1 & 0xfu) << 4) | ((b1_2 & 0xfu) << 8) | ((b1_3 & 0xfu) << 12);
        const uint32_t h3 = (b1_0 >> 4)   | ((b1_1 >> 4) << 4)   | ((b1_2 >> 4) << 8)   | ((b1_3 >> 4) << 12);
        reinterpret_cast<uint2*>(blk_dst + 512)[lane] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));

        if (ib == 0) {
            auto ext_d = [](const uint8_t* rk) -> uint32_t {
                const uint2 sc = *reinterpret_cast<const uint2*>(rk + 48);
                return ((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u)
                     | ((sc.y >> 4)  & 0x0f00u) | ((sc.y >> 16) & 0xf000u);
            };
            const uint32_t d01 = ext_d(r0) | (ext_d(r1) << 16);
            const uint32_t d23 = ext_d(r2) | (ext_d(r3) << 16);
            reinterpret_cast<uint2*>(blk_dst + 768)[g] = make_uint2(d01, d23);
        }

        const uint32_t s0_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r0 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s1_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r1 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s2_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r2 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t s3_6 = ((uint32_t)reinterpret_cast<const uint16_t*>(r3 + 48)[sc_w16] >> sc_sh6) & 0x3fu;
        const uint32_t sc24 = s0_6 | (s1_6 << 6) | (s2_6 << 12) | (s3_6 << 18);

        const uint32_t sc_next = __shfl_sync(0xffffffffu, sc24, (g << 3) | ((ib + 1) & 7));
        uint32_t* sc_dst = reinterpret_cast<uint32_t*>(blk_dst + 800 + g * 24);
        if (ib == 0)      sc_dst[0] = sc24 | (sc_next << 24);
        else if (ib == 1) sc_dst[1] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 2) sc_dst[2] = (sc24 >> 16) | (sc_next << 8);
        else if (ib == 4) sc_dst[3] = sc24 | (sc_next << 24);
        else if (ib == 5) sc_dst[4] = (sc24 >> 8) | (sc_next << 16);
        else if (ib == 6) sc_dst[5] = (sc24 >> 16) | (sc_next << 8);
    }
}

__global__ void k_repack_iq2_xxs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 66;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int g_base = 2 + ib * 8;
    const int a_off = 6 + ib * 8;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1056;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 66;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 66;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 66;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 66;

        uint32_t ql[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = g_base + l;
            ql[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8)
                  | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);

        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16),
            (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16),
            (uint32_t)p3[0] | ((uint32_t)p3[1] << 16)
        );

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1024)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq2_xs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 74;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1184;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 74;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 74;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 74;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 74;

        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r0 + 2) + q_base;
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r1 + 2) + q_base;
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r2 + 2) + q_base;
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r3 + 2) + q_base;

        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(
            (uint32_t)q0[0] | ((uint32_t)q1[0] << 16),
            (uint32_t)q2[0] | ((uint32_t)q3[0] << 16),
            (uint32_t)q0[1] | ((uint32_t)q1[1] << 16),
            (uint32_t)q2[1] | ((uint32_t)q3[1] << 16)
        );
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(
            (uint32_t)q0[2] | ((uint32_t)q1[2] << 16),
            (uint32_t)q2[2] | ((uint32_t)q3[2] << 16),
            (uint32_t)q0[3] | ((uint32_t)q1[3] << 16),
            (uint32_t)q2[3] | ((uint32_t)q3[3] << 16)
        );
        const uint32_t sc4 = (uint32_t)r0[66 + ib]
                           | ((uint32_t)r1[66 + ib] << 8)
                           | ((uint32_t)r2[66 + ib] << 16)
                           | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = sc4;

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1152)[g] = make_uint2(d01, d23);
        }
    }
}

#define PICK6_SOA(h, p0, p1, p2, p3, p4, p5) \
    ((h) == 0 ? (p0) : (h) == 1 ? (p1) : (h) == 2 ? (p2) : (h) == 3 ? (p3) : (h) == 4 ? (p4) : (p5))

__global__ void __launch_bounds__(256, 4) k_moe6_iq1_m_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const uint2 saved_g = (threadIdx.x < 64) ? s_grid[threadIdx.x] : make_uint2(0u, 0u);
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q8_0 = __ldg(qp + 0);
            const int2 q8_1 = __ldg(qp + 1);
            const int2 q8_2 = __ldg(qp + 2);
            const int2 q8_3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
            const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
            const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
            const int sq3 = __dp4a(0x01010101, q8_3.x, __dp4a(0x01010101, q8_3.y, 0));
            iq1m_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 896, lane, g, sc_w0, sc_w1, sc_bsh, s_grid,
                q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(s_grid);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) {
            __syncthreads();
            if (threadIdx.x < 64) s_grid[threadIdx.x] = saved_g;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq1_m_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq1s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 q8_0 = __ldg(qp + 0);
            const int2 q8_1 = __ldg(qp + 1);
            const int2 q8_2 = __ldg(qp + 2);
            const int2 q8_3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, q8_0.x, __dp4a(0x01010101, q8_0.y, 0));
            const int sq1 = __dp4a(0x01010101, q8_1.x, __dp4a(0x01010101, q8_1.y, 0));
            const int sq2 = __dp4a(0x01010101, q8_2.x, __dp4a(0x01010101, q8_2.y, 0));
            const int sq3 = __dp4a(0x01010101, q8_3.x, __dp4a(0x01010101, q8_3.y, 0));
            iq1m_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 896, lane, g, sc_w0, sc_w1, sc_bsh, s_grid,
                q8_0, q8_1, q8_2, q8_3, sq0, sq1, sq2, sq3, dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1056, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xxs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1056, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1184, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_xs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2xs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1184, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__device__ __forceinline__ void iq1m_soa16_v2_grouped_row(
    int R,
    const uint4 qs4, const uint2 qh4, const uint32_t sc24, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int qs_sh  = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    const int ls_lo = (int)((((sc24 >> (R * 6)) & 7u) << 1) | 1u);
    const int ls_hi = (int)((((sc24 >> (R * 6 + 3)) & 7u) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp_lo = 0;
            {
                const int2 q0 = __ldg(qp + 0);
                const int sq0 = __dp4a(0x01010101, q0.x, __dp4a(0x01010101, q0.y, 0));
                const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
                dp_lo = __dp4a((int)g0.x, q0.x, __dp4a((int)g0.y, q0.y, (qh4.x & sgn0) ? -sq0 : sq0));
            }
            {
                const int2 q1 = __ldg(qp + 1);
                const int sq1 = __dp4a(0x01010101, q1.x, __dp4a(0x01010101, q1.y, 0));
                const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
                dp_lo = __dp4a((int)g1.x, q1.x, __dp4a((int)g1.y, q1.y, dp_lo + ((qh4.x & sgn1) ? -sq1 : sq1)));
            }
            int dp_hi = 0;
            {
                const int2 q2 = __ldg(qp + 2);
                const int sq2 = __dp4a(0x01010101, q2.x, __dp4a(0x01010101, q2.y, 0));
                const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
                dp_hi = __dp4a((int)g2.x, q2.x, __dp4a((int)g2.y, q2.y, (qh4.y & sgn0) ? -sq2 : sq2));
            }
            {
                const int2 q3 = __ldg(qp + 3);
                const int sq3 = __dp4a(0x01010101, q3.x, __dp4a(0x01010101, q3.y, 0));
                const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
                dp_hi = __dp4a((int)g3.x, q3.x, __dp4a((int)g3.y, q3.y, dp_hi + ((qh4.y & sgn1) ? -sq3 : sq3)));
            }
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xxs_soa16_v2_grouped_row(
    int R,
    const uint4 qs4, const uint32_t a1, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int qs_sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(s_grid[(qs4.x >> qs_sh) & 0xffu], a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(s_grid[(qs4.y >> qs_sh) & 0xffu], (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(s_grid[(qs4.z >> qs_sh) & 0xffu], (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(s_grid[(qs4.w >> qs_sh) & 0xffu], (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xs_soa16_v2_grouped_row(
    int R,
    const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t q0 = (((R < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
            const uint32_t q1 = (((R < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
            const uint32_t q2 = (((R < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
            const uint32_t q3 = (((R < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
            int dp_lo = dp8_iq2_s7(s_grid[q0 & 511u], q0 >> 9, __ldg(qp + 0), 0);
            dp_lo = dp8_iq2_s7(s_grid[q1 & 511u], q1 >> 9, __ldg(qp + 1), dp_lo);
            int dp_hi = dp8_iq2_s7(s_grid[q2 & 511u], q2 >> 9, __ldg(qp + 2), 0);
            dp_hi = dp8_iq2_s7(s_grid[q3 & 511u], q3 >> 9, __ldg(qp + 3), dp_hi);
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq1_m_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const uint2 saved_g = s_grid[threadIdx.x];
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        __syncthreads();
        float* s_gu = reinterpret_cast<float*>(s_grid);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) {
            __syncthreads();
            s_grid[threadIdx.x] = saved_g;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq1_m_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq1s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 896;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[512];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1056;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2xs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1184;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq1_m_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2(iq1m_scale8_u32((uint32_t)ge), iq1m_scale8_u32((uint32_t)(ge >> 32)));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 896;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
            const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq1m_soa16_v2_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq1m_soa16_v2_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq1m_soa16_v2_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq1m_soa16_v2_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_xxs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1056;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_v2_grouped_row(0, qs4, a4.x, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2xxs_soa16_v2_grouped_row(1, qs4, a4.y, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2xxs_soa16_v2_grouped_row(2, qs4, a4.z, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2xxs_soa16_v2_grouped_row(3, qs4, a4.w, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_xs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1184;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_v2_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2xs_soa16_v2_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2xs_soa16_v2_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2xs_soa16_v2_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__device__ __forceinline__ void store_dequant8_f16_iq1m(
    __half* dst, uint2 gv, float dl, float delta
) {
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(dl * ((float)(int8_t)(gv.x & 0xffu) + delta),       dl * ((float)(int8_t)((gv.x >> 8) & 0xffu) + delta));
    p[1] = __floats2half2_rn(dl * ((float)(int8_t)((gv.x >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((gv.x >> 24) & 0xffu) + delta));
    p[2] = __floats2half2_rn(dl * ((float)(int8_t)(gv.y & 0xffu) + delta),       dl * ((float)(int8_t)((gv.y >> 8) & 0xffu) + delta));
    p[3] = __floats2half2_rn(dl * ((float)(int8_t)((gv.y >> 16) & 0xffu) + delta), dl * ((float)(int8_t)((gv.y >> 24) & 0xffu) + delta));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_dequant8_f16_iq2(
    __half* dst, uint2 gv, uint32_t s7, float db
) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    const uint32_t w0 = (uint32_t)apply_sign4_i8_v2(gv.x, s_lo);
    const uint32_t w1 = (uint32_t)apply_sign4_i8_v2(gv.y, s_hi);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu),       db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu),       db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq1_m_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq1s_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int sc_w0 = (ib * 3) >> 2;
    const int sc_w1 = (sc_w0 < 5) ? (sc_w0 + 1) : 5;
    const int sc_bsh = ((ib * 3) & 3) * 8;

    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 896 + (size_t)b * 896;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 768) + g);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(bp + 800 + g * 24);
    const uint32_t sc24 = __funnelshift_r(__ldg(sp + sc_w0), __ldg(sp + sc_w1), sc_bsh);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const float dl_lo = dw * (float)((((sc24 >> (r * 6)) & 7u) << 1) | 1u);
        const float dl_hi = dw * (float)((((sc24 >> (r * 6 + 3)) & 7u) << 1) | 1u);
        const int qs_sh = r * 8, qh_sh0 = r * 4, qh_sh1 = 16 + r * 4;
        const uint32_t sgn0 = 8u << qh_sh0, sgn1 = 8u << qh_sh1;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq1m(out +  0, s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)], dl_lo, (qh4.x & sgn0) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out +  8, s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)], dl_lo, (qh4.x & sgn1) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out + 16, s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)], dl_hi, (qh4.y & sgn0) ? -0.125f : 0.125f);
        store_dequant8_f16_iq1m(out + 24, s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)], dl_hi, (qh4.y & sgn1) ? -0.125f : 0.125f);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xxs_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[256];
    {
        const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
        s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 a4  = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint2 d4  = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t a1 = (r == 0) ? a4.x : (r == 1) ? a4.y : (r == 2) ? a4.z : a4.w;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const float db = dw * (0.125f * (float)(((a1 >> 28) << 1) | 1u));
        const int qs_sh = r * 8;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2(out +  0, s_grid[(qs4.x >> qs_sh) & 0xffu], a1 & 127u,         db);
        store_dequant8_f16_iq2(out +  8, s_grid[(qs4.y >> qs_sh) & 0xffu], (a1 >> 7) & 127u,  db);
        store_dequant8_f16_iq2(out + 16, s_grid[(qs4.z >> qs_sh) & 0xffu], (a1 >> 14) & 127u, db);
        store_dequant8_f16_iq2(out + 24, s_grid[(qs4.w >> qs_sh) & 0xffu], (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2xs_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1184 + (size_t)b * 1184;
    const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> (r * 8)) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const int q_sh = (r & 1) * 16;
        const uint32_t q0 = (((r < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
        const uint32_t q1 = (((r < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
        const uint32_t q2 = (((r < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
        const uint32_t q3 = (((r < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2(out +  0, s_grid[q0 & 511u], q0 >> 9, db_lo);
        store_dequant8_f16_iq2(out +  8, s_grid[q1 & 511u], q1 >> 9, db_lo);
        store_dequant8_f16_iq2(out + 16, s_grid[q2 & 511u], q2 >> 9, db_hi);
        store_dequant8_f16_iq2(out + 24, s_grid[q3 & 511u], q3 >> 9, db_hi);
    }
}

__global__ void k_dspark_logits_max_f32(
    float* __restrict__ logits,
    const float* __restrict__ delta,
    float* __restrict__ block_max,
    uint32_t* __restrict__ block_idx,
    uint32_t* __restrict__ out_cnt,
    int N
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 0 && tid == 0 && out_cnt != nullptr) {
        *out_cnt = 0u;
    }

    float best_v = __uint_as_float(0xff800000u);
    uint32_t best_i = 0xffffffffu;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < N; idx += stride) {
        float v = logits[idx];
        if (delta != nullptr) {
            v += delta[idx];
            logits[idx] = v;
        }
        if (v > best_v || (v == best_v && (uint32_t)idx < best_i)) {
            best_v = v;
            best_i = (uint32_t)idx;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : __uint_as_float(0xff800000u);
        uint32_t bi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            block_max[blockIdx.x] = bv;
            block_idx[blockIdx.x] = bi;
        }
    }
}

__global__ void k_dspark_logits_argmax_finalize(
    const float* __restrict__ block_max,
    const uint32_t* __restrict__ block_idx,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_argmax,
    int n_blocks
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = (tid < n_blocks) ? block_max[tid] : __uint_as_float(0xff800000u);
    uint32_t best_i = (tid < n_blocks) ? block_idx[tid] : 0xffffffffu;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : __uint_as_float(0xff800000u);
        uint32_t bi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            *out_max = bv;
            *out_argmax = (bi == 0xffffffffu) ? 0u : bi;
        }
    }
}

__global__ void k_dspark_logits_filter_cutoff(
    const float* __restrict__ logits,
    const float* __restrict__ max_val_ptr,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_cnt,
    int N,
    float margin,
    int max_out
) {
    const float max_v = *max_val_ptr;
    if (!isfinite(max_v)) return;
    const float cutoff = max_v - margin;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const int stride = gridDim.x * blockDim.x;
    for (int base_idx = blockIdx.x * blockDim.x; base_idx < N; base_idx += stride) {
        const int idx = base_idx + tid;
        const float v = (idx < N) ? __ldg(logits + idx) : __uint_as_float(0xff800000u);
        const bool hit = (idx < N) && (v >= cutoff);
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            const int w_cnt = __popc(mask);
            uint32_t pos_base = 0u;
            if (lane == leader) {
                pos_base = atomicAdd(out_cnt, (uint32_t)w_cnt);
            }
            pos_base = __shfl_sync(0xffffffffu, pos_base, leader);
            if (hit) {
                const uint32_t pos = pos_base + (uint32_t)__popc(mask & lane_mask_lt);
                if ((int)pos < max_out) {
                    out_ids[pos] = (uint32_t)idx;
                    out_vals[pos] = v;
                }
            }
        }
    }
}

}

template <int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n0, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const bool has1 = (n0 + 1) < N;
    const int n1 = has1 ? (n0 + 1) : n0;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_row0 = W + (size_t)n0 * row_bytes;
    const uint8_t* w_row1 = W + (size_t)n1 * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        float d_sc0_a, d_sc1_a, dm_m0_a, dm_m1_a;
        float d_sc0_b, d_sc1_b, dm_m0_b, dm_m1_b;
        q5k_unpack_scales_fast(hdr0, j, &d_sc0_a, &d_sc1_a, &dm_m0_a, &dm_m1_a);
        q5k_unpack_scales_fast(hdr1, j, &d_sc0_b, &d_sc1_b, &dm_m0_b, &dm_m1_b);

        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);
        const int q5_lo_a = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_a = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));

        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);
        const int q5_lo_b = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_b = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo_a = __dp4a(q5_lo_a, q8_lo, 0);
            const int dp_hi_a = __dp4a(q5_hi_a, q8_hi, 0);
            acc0[m] = fmaf(d_sc0_a * ds_lo.x, (float)dp_lo_a, fmaf(d_sc1_a * ds_hi.x, (float)dp_hi_a, acc0[m]));

            const int dp_lo_b = __dp4a(q5_lo_b, q8_lo, 0);
            const int dp_hi_b = __dp4a(q5_hi_b, q8_hi, 0);
            acc1[m] = fmaf(d_sc0_b * ds_lo.x, (float)dp_lo_b, fmaf(d_sc1_b * ds_hi.x, (float)dp_hi_b, acc1[m]));

            if (q8_off == 0) {
                acc0[m] = fmaf(-dm_m0_a, ds_lo.y, fmaf(-dm_m1_a, ds_hi.y, acc0[m]));
                acc1[m] = fmaf(-dm_m0_b, ds_lo.y, fmaf(-dm_m1_b, ds_hi.y, acc1[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n0] = v0;
            if (has1) Y[(size_t)m * N + n1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int n0, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const bool has1 = (n0 + 1) < N;
    const int n1 = has1 ? (n0 + 1) : n0;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int4* qs_row4_0 = reinterpret_cast<const int4*>(W + (size_t)n0 * (size_t)nb * 32);
    const int4* qs_row4_1 = reinterpret_cast<const int4*>(W + (size_t)n1 * (size_t)nb * 32);
    const __half* d_base = reinterpret_cast<const __half*>(W + total_blks * 32);
    const __half* d_row0 = d_base + (size_t)n0 * nb;
    const __half* d_row1 = d_base + (size_t)n1 * nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;
    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = b_off; b < nb; b += 16) {
        const int4 w0 = __ldg(qs_row4_0 + b * 2 + half_b);
        const float dw0 = __half2float(__ldg(d_row0 + b));
        const int4 w1 = __ldg(qs_row4_1 + b * 2 + half_b);
        const float dw1 = __half2float(__ldg(d_row1 + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
            const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
            acc0[m] = fmaf(dw0 * dy, (float)dp0, acc0[m]);
            acc1[m] = fmaf(dw1 * dy, (float)dp1, acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n0] = v0;
            if (has1) Y[(size_t)m * N + n1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q5_k_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out0, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out0 / out_per_group;
    const int row0 = out0 - g * out_per_group;
    const int row1 = row0 + 1;
    const int nb = in_per_group >> 8;
    const int nb32 = in_per_group >> 5;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* w_grp = W + (size_t)g * (size_t)out_per_group * row_bytes;
    const uint8_t* w_row0 = w_grp + (size_t)row0 * row_bytes;
    const uint8_t* w_row1 = w_grp + (size_t)row1 * row_bytes;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk0 = w_row0 + (size_t)b * 176;
        const uint8_t* blk1 = w_row1 + (size_t)b * 176;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
        float d_sc0_a, d_sc1_a, dm_m0_a, dm_m1_a;
        float d_sc0_b, d_sc1_b, dm_m0_b, dm_m1_b;
        q5k_unpack_scales_fast(hdr0, j, &d_sc0_a, &d_sc1_a, &dm_m0_a, &dm_m1_a);
        q5k_unpack_scales_fast(hdr1, j, &d_sc0_b, &d_sc1_b, &dm_m0_b, &dm_m1_b);

        const uint32_t qs0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 48) + lane);
        const uint32_t qh0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16) + q8_off);
        const int q5_lo_a = (int)((qs0 & 0x0f0f0f0fu) | (((qh0 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_a = (int)(((qs0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> (2 * j + 1)) & 0x01010101u) << 4));

        const uint32_t qs1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 48) + lane);
        const uint32_t qh1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16) + q8_off);
        const int q5_lo_b = (int)((qs1 & 0x0f0f0f0fu) | (((qh1 >> (2 * j)) & 0x01010101u) << 4));
        const int q5_hi_b = (int)(((qs1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> (2 * j + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* ym = y_base + ((size_t)m * n_groups + g) * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo_a = __dp4a(q5_lo_a, q8_lo, 0);
            const int dp_hi_a = __dp4a(q5_hi_a, q8_hi, 0);
            acc0[m] = fmaf(d_sc0_a * ds_lo.x, (float)dp_lo_a, fmaf(d_sc1_a * ds_hi.x, (float)dp_hi_a, acc0[m]));

            const int dp_lo_b = __dp4a(q5_lo_b, q8_lo, 0);
            const int dp_hi_b = __dp4a(q5_hi_b, q8_hi, 0);
            acc1[m] = fmaf(d_sc0_b * ds_lo.x, (float)dp_lo_b, fmaf(d_sc1_b * ds_hi.x, (float)dp_hi_b, acc1[m]));

            if (q8_off == 0) {
                acc0[m] = fmaf(-dm_m0_a, ds_lo.y, fmaf(-dm_m1_a, ds_hi.y, acc0[m]));
                acc1[m] = fmaf(-dm_m0_b, ds_lo.y, fmaf(-dm_m1_b, ds_hi.y, acc1[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out0] = v0;
            Y[(size_t)m * total_out + out0 + 1] = v1;
        }
    }
}

template <int MT>
__device__ __forceinline__ void grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int out0, int total_out, int n_groups, int out_per_group, int in_per_group
) {
    const int lane = threadIdx.x & 31;
    const int g = out0 / out_per_group;
    const int row0 = out0 - g * out_per_group;
    const int row1 = row0 + 1;
    const int nb = in_per_group >> 5;
    const size_t n_blks_g = (size_t)out_per_group * (size_t)nb;
    const size_t grp_bytes = n_blks_g * 34;
    const uint8_t* wg = W + (size_t)g * grp_bytes;
    const int4* qs_base = reinterpret_cast<const int4*>(wg);
    const int4* qs_row4_0 = qs_base + (size_t)row0 * (size_t)(nb << 1);
    const int4* qs_row4_1 = qs_base + (size_t)row1 * (size_t)(nb << 1);
    const __half* d_base = reinterpret_cast<const __half*>(wg + n_blks_g * 32);
    const __half* d_row0 = d_base + (size_t)row0 * (size_t)nb;
    const __half* d_row1 = d_base + (size_t)row1 * (size_t)nb;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 1;
    const int half_b = lane & 1;

    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int b = b_off; b < nb; b += 16) {
        const int4 w0 = __ldg(qs_row4_0 + b * 2 + half_b);
        const float dw0 = __half2float(__ldg(d_row0 + b));
        const int4 w1 = __ldg(qs_row4_1 + b * 2 + half_b);
        const float dw1 = __half2float(__ldg(d_row1 + b));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + ((size_t)m * n_groups + g) * nb + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* y2 = reinterpret_cast<const int2*>(yb->qs) + (half_b << 1);
            const int2 y_lo = __ldg(y2);
            const int2 y_hi = __ldg(y2 + 1);
            const int dp0 = __dp4a(w0.x, y_lo.x, __dp4a(w0.y, y_lo.y, __dp4a(w0.z, y_hi.x, __dp4a(w0.w, y_hi.y, 0))));
            const int dp1 = __dp4a(w1.x, y_lo.x, __dp4a(w1.y, y_lo.y, __dp4a(w1.z, y_hi.x, __dp4a(w1.w, y_hi.y, 0))));
            acc0[m] = fmaf(dw0 * dy, (float)dp0, acc0[m]);
            acc1[m] = fmaf(dw1 * dy, (float)dp1, acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v0 = warp_reduce_sum(acc0[m]);
        const float v1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out0] = v0;
            Y[(size_t)m * total_out + out0 + 1] = v1;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128, 4) k_gemv_q5_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    switch (M) {
        case 2: gemv_q5_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, n0, N, K); break;
        case 3: gemv_q5_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, n0, N, K); break;
        case 4: gemv_q5_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, n0, N, K); break;
        case 5: gemv_q5_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, n0, N, K); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_gemv_q8_0_soa_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;
    switch (M) {
        case 2: gemv_q8_0_soa_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, n0, N, K); break;
        case 3: gemv_q8_0_soa_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, n0, N, K); break;
        case 4: gemv_q8_0_soa_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, n0, N, K); break;
        case 5: gemv_q8_0_soa_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, n0, N, K); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q5_k_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out0 = (blockIdx.x * 4 + warp) * 2;
    const int total_out = n_groups * out_per_group;
    if (out0 >= total_out) return;
    switch (M) {
        case 2: grouped_gemv_q5_k_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q5_k_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q5_k_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q5_k_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q8_0_soa_q8_1_mt_2rows(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int out0 = (blockIdx.x * 4 + warp) * 2;
    const int total_out = n_groups * out_per_group;
    if (out0 >= total_out) return;
    switch (M) {
        case 2: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<2>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 3: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<3>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 4: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<4>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        case 5: grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<5>(W, X_q8_1, Y, out0, total_out, n_groups, out_per_group, in_per_group); break;
        default: break;
    }
}

}

template<int MT>
__device__ __forceinline__ void gemv_iq2_s_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_lo,
    const uint32_t* s_hi,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 82;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 82;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t signs = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib32);
        const uint32_t gidx = ql | (((qh >> qh_sh) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib32);
        const float d_w_ls = d_w * (float)(int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_xxs_q8_1_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* s_grid,
    const uint8_t* s_ksigns,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 98;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 98;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint8_t g0 = __ldg(blk + q_off);
        const uint8_t g1 = __ldg(blk + q_off + 1);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + a_off);
        const uint8_t signs = s_ksigns[(aux1 >> sign_shift) & 127u];
        const float d_w_ls = d_w * (float)(int)(2u * (aux1 >> 28) + 1u);

        const int w_lo = apply_sign4_i8(s_grid[g0], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[g1], (signs >> 4) & 0x0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(d_w_ls * d_y, (float)dp, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.25f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

extern "C" {

__device__ __forceinline__ int dp8_iq2_s8(uint2 gv, uint32_t s8, int2 q8, int acc) {
    return __dp4a(apply_sign4_i8_v2(gv.x, s8 & 0x0fu), q8.x,
           __dp4a(apply_sign4_i8_v2(gv.y, (s8 >> 4) & 0x0fu), q8.y, acc));
}

__device__ __forceinline__ void store_dequant8_f16_iq2_s8(
    __half* dst, uint2 gv, uint32_t s8, float db
) {
    const uint32_t w0 = (uint32_t)apply_sign4_i8_v2(gv.x, s8 & 0x0fu);
    const uint32_t w1 = (uint32_t)apply_sign4_i8_v2(gv.y, (s8 >> 4) & 0x0fu);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu),       db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu),       db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ float iq2s_dp_term(
    float dw, uint32_t g_lo, uint32_t g_hi, uint32_t s8, uint8_t sc_b, int l, int2 q8, float dy
) {
    const float dw_ls = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
    const int w_lo = apply_sign4_i8(g_lo, s8 & 0x0fu);
    const int w_hi = apply_sign4_i8(g_hi, (s8 >> 4) & 0x0fu);
    return (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
}

__device__ __forceinline__ float iq3xxs_dp_term(
    float dw, uint32_t g0, uint32_t g1, uint32_t aux1, int sign_shift, int2 q8, float dy
) {
    const uint32_t s = parity_sign8((aux1 >> sign_shift) & 127u);
    const float dw_ls = dw * (float)(2u * (aux1 >> 28) + 1u);
    const int w_lo = apply_sign4_i8(g0, s & 0x0fu);
    const int w_hi = apply_sign4_i8(g1, (s >> 4) & 0x0fu);
    return (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
}

__device__ __forceinline__ void iq2s_soa16_v2_dp32_row(
    int R,
    const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;
    const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
    const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
    const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
    const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
    int dp_lo = dp8_iq2_s8(s_grid[i0], (sgn4.x >> sh) & 0xffu, q8_0, 0);
    dp_lo = dp8_iq2_s8(s_grid[i1], (sgn4.y >> sh) & 0xffu, q8_1, dp_lo);
    int dp_hi = dp8_iq2_s8(s_grid[i2], (sgn4.z >> sh) & 0xffu, q8_2, 0);
    dp_hi = dp8_iq2_s8(s_grid[i3], (sgn4.w >> sh) & 0xffu, q8_3, dp_hi);
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    const float dwy = dw * dy;
    acc = fmaf(dwy, (float)(ls_lo * dp_lo), acc);
    acc = fmaf(dwy, (float)(ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2s_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1024) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(blk_base + 1152) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(blk_base + 1280) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq2s_soa16_v2_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq2s_soa16_v2_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq2s_soa16_v2_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq2s_soa16_v2_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq2s_soa16_v2_grouped_row(
    int R,
    const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, const float dw,
    const uint2* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t qh_r = (qh4 >> sh) & 0xffu;
            const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
            const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
            const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
            const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
            int dp_lo = dp8_iq2_s8(s_grid[i0], (sgn4.x >> sh) & 0xffu, __ldg(qp + 0), 0);
            dp_lo = dp8_iq2_s8(s_grid[i1], (sgn4.y >> sh) & 0xffu, __ldg(qp + 1), dp_lo);
            int dp_hi = dp8_iq2_s8(s_grid[i2], (sgn4.z >> sh) & 0xffu, __ldg(qp + 2), 0);
            dp_hi = dp8_iq2_s8(s_grid[i3], (sgn4.w >> sh) & 0xffu, __ldg(qp + 3), dp_hi);
            const float dwy = dw * dy;
            acc[m] = fmaf(dwy, (float)(ls_lo * dp_lo), acc[m]);
            acc[m] = fmaf(dwy, (float)(ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq3xxs_soa16_v2_dp32_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    int dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq3xxs_soa16_v2_dp32_4rows(
    const uint8_t* __restrict__ blk_base,
    int lane, int g,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy,
    float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(blk_base) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(blk_base + 512) + lane);
    const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(blk_base + 1024) + lane);
    const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(blk_base + 1536) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq3xxs_soa16_v2_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq3xxs_soa16_v2_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq3xxs_soa16_v2_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq3xxs_soa16_v2_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq3xxs_soa16_v2_grouped_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1, const float dw,
    const uint32_t* __restrict__ s_grid,
    const block_q8_1_dsv* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3,
    float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__global__ void k_repack_iq2_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 82;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 4;
    const int s_base = 34 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1312;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 82;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 82;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 82;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 82;

        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int oq = q_base + l;
            const int os = s_base + l;
            ql[l] = (uint32_t)r0[oq] | ((uint32_t)r1[oq] << 8)
                  | ((uint32_t)r2[oq] << 16) | ((uint32_t)r3[oq] << 24);
            sg[l] = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8)
                  | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);

        const uint32_t qh4 = (uint32_t)r0[66 + ib]
                           | ((uint32_t)r1[66 + ib] << 8)
                           | ((uint32_t)r2[66 + ib] << 16)
                           | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1024)[lane] = qh4;

        const uint32_t sc4 = (uint32_t)r0[74 + ib]
                           | ((uint32_t)r1[74 + ib] << 8)
                           | ((uint32_t)r2[74 + ib] << 16)
                           | ((uint32_t)r3[74 + ib] << 24);
        reinterpret_cast<uint32_t*>(blk_dst + 1152)[lane] = sc4;

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1280)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq3_xxs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 98;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;

    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        s_u4[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 8;
    const int a_off = 66 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* blk_dst = tile_ptr + (size_t)b * 1568;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 98;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 98;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 98;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 98;

        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = q_base + l;
            const int o1 = q_base + 4 + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8)
                   | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8)
                   | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
        }
        reinterpret_cast<uint4*>(blk_dst)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(blk_dst + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);

        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(blk_dst + 1024)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16),
            (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16),
            (uint32_t)p3[0] | ((uint32_t)p3[1] << 16)
        );

        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(blk_dst + 1536)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_s_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1312;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1312, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.125f;
        const float v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f;
        const float v3 = warp_reduce_sum8(a3) * 0.125f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq2_s_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq2s_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1312, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_s_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_s_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1312;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq2_s_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1312;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2s_soa16_v2_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq2s_soa16_v2_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq2s_soa16_v2_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq2s_soa16_v2_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2s_grid,
    int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1312 + (size_t)b * 1312;
    const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> sh) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const uint32_t qh_r = (qh4 >> sh) & 0xffu;
        const uint32_t i0 = ((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8);
        const uint32_t i1 = ((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8);
        const uint32_t i2 = ((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8);
        const uint32_t i3 = ((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8);
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2_s8(out +  0, s_grid[i0], (sgn4.x >> sh) & 0xffu, db_lo);
        store_dequant8_f16_iq2_s8(out +  8, s_grid[i1], (sgn4.y >> sh) & 0xffu, db_lo);
        store_dequant8_f16_iq2_s8(out + 16, s_grid[i2], (sgn4.z >> sh) & 0xffu, db_hi);
        store_dequant8_f16_iq2_s8(out + 24, s_grid[i3], (sgn4.w >> sh) & 0xffu, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_xxs_soa16_gate_up_swiglu_q8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;

    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1568;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up
            ? PICK6_SOA(h, u0, u1, u2, u3, u4, u5)
            : PICK6_SOA(h, g0, g1, g2, g3, g4, g5);
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1568, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * 0.25f;
        const float v1 = warp_reduce_sum8(a1) * 0.25f;
        const float v2 = warp_reduce_sum8(a2) * 0.25f;
        const float v3 = warp_reduce_sum8(a3) * 0.25f;

        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0;
            s_gu[base + 1] = v1;
            s_gu[base + 2] = v2;
            s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float gv = s_gu[r_idx];
            const float uv = s_gu[64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe6_iq3_xxs_soa16_down_p4(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ tmp_down,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const uint64_t d_ptr = PICK6_SOA(h, d0, d1, d2, d3, d4, d5);
        const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.25f;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(d_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;
        const block_q8_1_dsv* y_row = mid_base + (size_t)h * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_dsv* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3xxs_soa16_v2_dp32_4rows(
                w_tile + (size_t)b * 1568, lane, g, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3
            );
        }

        const float v0 = warp_reduce_sum8(a0) * wt;
        const float v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt;
        const float v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) {
            *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) =
                make_float4(v0, v1, v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[512];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_d;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint64_t mat_ptr = is_up ? dp->up_ptr : dp->gate_ptr;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr)
            + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
                if (ib == 0) {
                    const int base = (m * 2 + is_up) * 64 + w_sub * 16 + g * 4;
                    s_gu[base + 0] = v0;
                    s_gu[base + 1] = v1;
                    s_gu[base + 2] = v2;
                    s_gu[base + 3] = v3;
                }
            }
        }
        __syncthreads();
        const int m_q = warp >> 1;
        const int h_q = warp & 1;
        if (m_q < m_cnt) {
            const int r_idx = h_q * 32 + lane;
            const float gv = s_gu[(m_q * 2 + 0) * 64 + r_idx];
            const float uv = s_gu[(m_q * 2 + 1) * 64 + r_idx];
            const float silu = fminf(gv / (1.0f + expf(-gv)), clamp);
            const float uc = fminf(fmaxf(uv, -clamp), clamp);
            const float v = silu * uc;
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(dp->mid_base + m_q) * n_q8_d + blk64 * 2 + h_q;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_xxs_soa16_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1568;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr)
            + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int mb = dp->mid_base;
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }

        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.25f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt;
                const float v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt;
                const float v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0);
                    atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2);
                    atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq3_xxs_soa16_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 8 + warp;
    const int row_base = tile * 16;
    if (row_base >= N) return;

    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_tile = W + (size_t)tile * (size_t)nb * 1568;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = min(4, M - m0);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f};
        float acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_v2_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc0);
            iq3xxs_soa16_v2_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc1);
            iq3xxs_soa16_v2_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc2);
            iq3xxs_soa16_v2_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32, b_ib, mc, m0, m0+1, m0+2, m0+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mc) {
                const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f;
                const float v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
                const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f;
                const float v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
                if (ib == 0) {
                    *reinterpret_cast<float4*>(Y + (size_t)(m0 + m) * N + r0) =
                        make_float4(v0, v1, v2, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_soa16_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3xxs_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;

    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 aux4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint2 d4    = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t a1 = (r == 0) ? aux4.x : (r == 1) ? aux4.y : (r == 2) ? aux4.z : aux4.w;
        const float db = dw * (0.25f * (float)(((a1 >> 28) << 1) | 1u));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_iq2(out +  0, make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, db);
        store_dequant8_f16_iq2(out +  8, make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, db);
        store_dequant8_f16_iq2(out + 16, make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, db);
        store_dequant8_f16_iq2(out + 24, make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, db);
    }
}

__global__ void k_gemv_iq2_s_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid,
    int M, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq2_s_q8_1_impl<1>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 2: gemv_iq2_s_q8_1_impl<2>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 3: gemv_iq2_s_q8_1_impl<3>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 4: gemv_iq2_s_q8_1_impl<4>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 5: gemv_iq2_s_q8_1_impl<5>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 6: gemv_iq2_s_q8_1_impl<6>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 7: gemv_iq2_s_q8_1_impl<7>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        case 8: gemv_iq2_s_q8_1_impl<8>(W, X_q8_1, Y, s_lo, s_hi, n, N, K); break;
        default: break;
    }
}

__global__ void k_gemv_iq3_xxs_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    switch (M) {
        case 1: gemv_iq3_xxs_q8_1_impl<1>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 2: gemv_iq3_xxs_q8_1_impl<2>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 3: gemv_iq3_xxs_q8_1_impl<3>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 4: gemv_iq3_xxs_q8_1_impl<4>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 5: gemv_iq3_xxs_q8_1_impl<5>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 6: gemv_iq3_xxs_q8_1_impl<6>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 7: gemv_iq3_xxs_q8_1_impl<7>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        case 8: gemv_iq3_xxs_q8_1_impl<8>(W, X_q8_1, Y, s_grid, s_ksigns, n, N, K); break;
        default: break;
    }
}

__global__ void k_dequant_iq2_s_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint64_t* __restrict__ iq2s_grid,
    int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 82;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.25f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint32_t ql = __ldg(blk + 2 + lane);
    const uint32_t signs = __ldg(blk + 34 + lane);
    const uint32_t qh = __ldg(blk + 66 + ib32);
    const uint32_t gidx = ql | (((qh >> (2 * l)) & 3u) << 8);
    const uint32_t g_lo = s_lo[gidx];
    const uint32_t g_hi = s_hi[gidx];
    const uint8_t sc_b = __ldg(blk + 74 + ib32);
    const float db = d_w * (0.5f + (float)((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_dequant_iq3_xxs_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    const uint32_t* __restrict__ iq3xxs_grid,
    const uint8_t* __restrict__ ksigns_iq2xs,
    int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_ksigns[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) s_ksigns[threadIdx.x] = __ldg(ksigns_iq2xs + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 98;
    const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk))) * 0.5f;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t g0 = __ldg(blk + 2 + ib32 * 8 + l * 2);
    const uint8_t g1 = __ldg(blk + 2 + ib32 * 8 + l * 2 + 1);
    const uint32_t aux1 = load_u32_ldg_aligned2(blk + 66 + ib32 * 4);
    const uint32_t g_lo = s_grid[g0];
    const uint32_t g_hi = s_grid[g1];
    const uint8_t signs = s_ksigns[(aux1 >> (7 * l)) & 127u];
    const float db = d_w * (0.5f + (float)(aux1 >> 28));

    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn((float)(g_lo & 0xffu) * ((signs & 1u) ? -db : db), (float)((g_lo >> 8) & 0xffu) * ((signs & 2u) ? -db : db));
    p[1] = __floats2half2_rn((float)((g_lo >> 16) & 0xffu) * ((signs & 4u) ? -db : db), (float)((g_lo >> 24) & 0xffu) * ((signs & 8u) ? -db : db));
    p[2] = __floats2half2_rn((float)(g_hi & 0xffu) * ((signs & 16u) ? -db : db), (float)((g_hi >> 8) & 0xffu) * ((signs & 32u) ? -db : db));
    p[3] = __floats2half2_rn((float)((g_hi >> 16) & 0xffu) * ((signs & 64u) ? -db : db), (float)((g_hi >> 24) & 0xffu) * ((signs & 128u) ? -db : db));
    __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(p);
}

__global__ void k_moe6_iq2_s_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 82;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 82;
        const uint8_t* bu = wu_row + (size_t)b * 82;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const uint32_t ig = (uint32_t)__ldg(bg + 2 + lane) | (((uint32_t)__ldg(bg + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t sg = __ldg(bg + 34 + lane);
        const uint8_t scg = __ldg(bg + 74 + ib32);
        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint32_t iu = (uint32_t)__ldg(bu + 2 + lane) | (((uint32_t)__ldg(bu + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t su = __ldg(bu + 34 + lane);
        const uint8_t scu = __ldg(bu + 74 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += iq2s_dp_term(dwg, s_lo[ig], s_hi[ig], sg, scg, l, q8, dy);
        acc_u += iq2s_dp_term(dwu, s_lo[iu], s_hi[iu], su, scu, l, q8, dy);
    }

    const float g = warp_reduce_sum(acc_g) * 0.125f;
    const float u = warp_reduce_sum(acc_u) * 0.125f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq2_s_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.125f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 82;
        const uint8_t* b1 = wd1 + (size_t)b * 82;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint32_t i0 = (uint32_t)__ldg(b0 + 2 + lane) | (((uint32_t)__ldg(b0 + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t s0 = __ldg(b0 + 34 + lane);
        const uint8_t sc0 = __ldg(b0 + 74 + ib32);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint32_t i1 = (uint32_t)__ldg(b1 + 2 + lane) | (((uint32_t)__ldg(b1 + 66 + ib32) >> qh_sh & 3u) << 8);
        const uint32_t s1 = __ldg(b1 + 34 + lane);
        const uint8_t sc1 = __ldg(b1 + 74 + ib32);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq2s_dp_term(dw0, s_lo[i0], s_hi[i0], s0, sc0, l, q8, dy);
        a1 += iq2s_dp_term(dw1, s_lo[i1], s_hi[i1], s1, sc1, l, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void k_moe6_iq3_xxs_gate_up_swiglu(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3, uint64_t g4, uint64_t g5,
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, uint64_t u4, uint64_t u5,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ mid_f32,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= n_hits || n >= ff_exp) return;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 98;
    const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, g0, g1, g2, g3, g4, g5)) + (size_t)n * row_bytes;
    const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, u0, u1, u2, u3, u4, u5)) + (size_t)n * row_bytes;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;
    float acc_g = 0.0f, acc_u = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 98;
        const uint8_t* bu = wu_row + (size_t)b * 98;
        const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
        const uint8_t gg0 = __ldg(bg + q_off), gg1 = __ldg(bg + q_off + 1);
        const uint32_t ag = load_u32_ldg_aligned2(bg + a_off);
        const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
        const uint8_t gu0 = __ldg(bu + q_off), gu1 = __ldg(bu + q_off + 1);
        const uint32_t au = load_u32_ldg_aligned2(bu + a_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        acc_g += iq3xxs_dp_term(dwg, s_grid[gg0], s_grid[gg1], ag, sign_shift, q8, dy);
        acc_u += iq3xxs_dp_term(dwu, s_grid[gu0], s_grid[gu1], au, sign_shift, q8, dy);
    }

    const float g = warp_reduce_sum(acc_g) * 0.25f;
    const float u = warp_reduce_sum(acc_u) * 0.25f;
    if (lane == 0) {
        const float silu = fminf(g / (1.0f + expf(-g)), clamp);
        const float uc = fminf(fmaxf(u, -clamp), clamp);
        mid_f32[(size_t)h * ff_exp + n] = silu * uc;
    }
}

__global__ void k_moe6_iq3_xxs_down_add(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t d4, uint64_t d5,
    float w0, float w1, float w2, float w3, float w4, float w5,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_hits, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    const int h = blockIdx.y;
    if (h >= n_hits || n0 >= N) return;
    const bool has1 = (n0 + 1) < N;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const uint8_t* wd0 = reinterpret_cast<const uint8_t*>(PICK6_SOA(h, d0, d1, d2, d3, d4, d5)) + (size_t)n0 * row_bytes;
    const uint8_t* wd1 = has1 ? (wd0 + row_bytes) : wd0;
    const float wt = PICK6_SOA(h, w0, w1, w2, w3, w4, w5) * 0.25f;
    const block_q8_1_dsv* y_row = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1) + (size_t)h * nb32;

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;
    float a0 = 0.0f, a1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = wd0 + (size_t)b * 98;
        const uint8_t* b1 = wd1 + (size_t)b * 98;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const half*>(b0)));
        const uint8_t g00 = __ldg(b0 + q_off), g01 = __ldg(b0 + q_off + 1);
        const uint32_t ax0 = load_u32_ldg_aligned2(b0 + a_off);
        const float dw1 = __half2float(__ldg(reinterpret_cast<const half*>(b1)));
        const uint8_t g10 = __ldg(b1 + q_off), g11 = __ldg(b1 + q_off + 1);
        const uint32_t ax1 = load_u32_ldg_aligned2(b1 + a_off);
        const block_q8_1_dsv* yb = y_row + b * 8 + ib32;
        const float dy = __ldg(&yb->ds.x);
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
        a0 += iq3xxs_dp_term(dw0, s_grid[g00], s_grid[g01], ax0, sign_shift, q8, dy);
        a1 += iq3xxs_dp_term(dw1, s_grid[g10], s_grid[g11], ax1, sign_shift, q8, dy);
    }

    const float t0 = warp_reduce_sum(a0) * wt;
    const float t1 = warp_reduce_sum(a1) * wt;
    if (lane == 0) {
        atomicAdd(&dst_cur[n0], t0);
        if (has1) atomicAdd(&dst_cur[n0 + 1], t1);
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq2_s_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    __shared__ float s_mid[4][32];
    const uint64_t ge = __ldg(iq2s_grid + threadIdx.x);
    s_lo[threadIdx.x] = (uint32_t)ge;
    s_hi[threadIdx.x] = (uint32_t)(ge >> 32);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 82;
                const uint8_t* bu = wu_row + (size_t)b * 82;
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint32_t ig = (uint32_t)__ldg(bg + 2 + lane) | (((uint32_t)__ldg(bg + 66 + ib32) >> qh_sh & 3u) << 8);
                const uint32_t sg = __ldg(bg + 34 + lane);
                const uint8_t scg = __ldg(bg + 74 + ib32);
                const float dwg_ls = dwg * (float)(2u * ((l < 2) ? (scg & 0x0fu) : (scg >> 4)) + 1u);
                const int wg_lo = apply_sign4_i8(s_lo[ig], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_hi[ig], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint32_t iu = (uint32_t)__ldg(bu + 2 + lane) | (((uint32_t)__ldg(bu + 66 + ib32) >> qh_sh & 3u) << 8);
                const uint32_t su = __ldg(bu + 34 + lane);
                const uint8_t scu = __ldg(bu + 74 + ib32);
                const float dwu_ls = dwu * (float)(2u * ((l < 2) ? (scu & 0x0fu) : (scu >> 4)) + 1u);
                const int wu_lo = apply_sign4_i8(s_lo[iu], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_hi[iu], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.125f;
                const float u = warp_reduce_sum(au[m]) * 0.125f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq2_s_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint64_t* __restrict__ iq2s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_lo[1024];
    __shared__ uint32_t s_hi[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 82;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int qh_sh = 2 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 82;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint32_t idx = (uint32_t)__ldg(blk + 2 + lane) | (((uint32_t)__ldg(blk + 66 + ib32) >> qh_sh & 3u) << 8);
            const uint32_t s = __ldg(blk + 34 + lane);
            const uint8_t sc = __ldg(blk + 74 + ib32);
            const float dw_ls = dw * (float)(2u * ((l < 2) ? (sc & 0x0fu) : (sc >> 4)) + 1u);
            const int w_lo = apply_sign4_i8(s_lo[idx], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_hi[idx], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.125f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(1024, 1) k_moe_grouped_iq3_xxs_gate_up_swiglu_q8(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ X_q8_1,
    uint8_t* __restrict__ mid_q8_1,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int ff_exp, int K, float clamp
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_mid[4][32];
    if (threadIdx.x < 256) {
        s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const int n_tiles_e = ff_exp >> 5;
    const int total_tiles = n_descs * n_tiles_e;
    const block_q8_1_dsv* x_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_e;
        const int blk32 = tile - di * n_tiles_e;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base = __ldg(&dp->mid_base);
        const int t0 = __ldg(&dp->tok_ids[0]);
        const int t1 = __ldg(&dp->tok_ids[1]);
        const int t2 = __ldg(&dp->tok_ids[2]);
        const int t3 = __ldg(&dp->tok_ids[3]);
        const int n = blk32 * 32 + warp;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (n < ff_exp) {
            const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->gate_ptr)) + (size_t)n * row_bytes;
            const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(__ldg(&dp->up_ptr)) + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bg = wg_row + (size_t)b * 98;
                const uint8_t* bu = wu_row + (size_t)b * 98;
                const float dwg = __half2float(__ldg(reinterpret_cast<const half*>(bg)));
                const uint8_t gg0 = __ldg(bg + q_off), gg1 = __ldg(bg + q_off + 1);
                const uint32_t auxg = load_u32_ldg_aligned2(bg + a_off);
                const uint32_t sg = parity_sign8((auxg >> sign_shift) & 127u);
                const float dwg_ls = dwg * (float)(2u * (auxg >> 28) + 1u);
                const int wg_lo = apply_sign4_i8(s_grid[gg0], sg & 0x0fu);
                const int wg_hi = apply_sign4_i8(s_grid[gg1], (sg >> 4) & 0x0fu);

                const float dwu = __half2float(__ldg(reinterpret_cast<const half*>(bu)));
                const uint8_t gu0 = __ldg(bu + q_off), gu1 = __ldg(bu + q_off + 1);
                const uint32_t auxu = load_u32_ldg_aligned2(bu + a_off);
                const uint32_t su = parity_sign8((auxu >> sign_shift) & 127u);
                const float dwu_ls = dwu * (float)(2u * (auxu >> 28) + 1u);
                const int wu_lo = apply_sign4_i8(s_grid[gu0], su & 0x0fu);
                const int wu_hi = apply_sign4_i8(s_grid[gu1], (su >> 4) & 0x0fu);

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_cnt) {
                        const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
                        const block_q8_1_dsv* yb = x_base + (size_t)tid_m * nb32_x + b * 8 + ib32;
                        const float dy = __ldg(&yb->ds.x);
                        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                        ag[m] += (dwg_ls * dy) * (float)__dp4a(wg_lo, q8.x, __dp4a(wg_hi, q8.y, 0));
                        au[m] += (dwu_ls * dy) * (float)__dp4a(wu_lo, q8.x, __dp4a(wu_hi, q8.y, 0));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float g = warp_reduce_sum(ag[m]) * 0.25f;
                const float u = warp_reduce_sum(au[m]) * 0.25f;
                if (lane == 0) {
                    const float silu = fminf(g / (1.0f + expf(-g)), clamp);
                    const float uc = fminf(fmaxf(u, -clamp), clamp);
                    s_mid[m][warp] = (n < ff_exp) ? (silu * uc) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (warp < m_cnt) {
            const float v = s_mid[warp][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_dsv* out = reinterpret_cast<block_q8_1_dsv*>(mid_q8_1)
                + (size_t)(mid_base + warp) * n_tiles_e + blk32;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void k_moe_grouped_iq3_xxs_down_scatter_add(
    const MoeGroupDesc* __restrict__ descs,
    const uint8_t* __restrict__ mid_q8_1,
    float* __restrict__ dst_cur,
    const uint32_t* __restrict__ iq3xxs_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nb * 98;
    const int n_tiles_n = (N + 7) >> 3;
    const int total_tiles = n_descs * n_tiles_n;
    const block_q8_1_dsv* mid_base = reinterpret_cast<const block_q8_1_dsv*>(mid_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int q_off = 2 + ib32 * 8 + l * 2;
    const int a_off = 66 + ib32 * 4;
    const int sign_shift = 7 * l;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int blk_n = tile - di * n_tiles_n;
        const int n = blk_n * 8 + warp;
        if (n >= N) continue;

        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = __ldg(&dp->m_cnt);
        const int mid_base_i = __ldg(&dp->mid_base);
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(__ldg(&dp->down_ptr)) + (size_t)n * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd + (size_t)b * 98;
            const float dw = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
            const uint8_t g0 = __ldg(blk + q_off), g1 = __ldg(blk + q_off + 1);
            const uint32_t aux1 = load_u32_ldg_aligned2(blk + a_off);
            const uint32_t s = parity_sign8((aux1 >> sign_shift) & 127u);
            const float dw_ls = dw * (float)(2u * (aux1 >> 28) + 1u);
            const int w_lo = apply_sign4_i8(s_grid[g0], s & 0x0fu);
            const int w_hi = apply_sign4_i8(s_grid[g1], (s >> 4) & 0x0fu);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_dsv* yb = mid_base + (size_t)(mid_base_i + m) * nb32 + b * 8 + ib32;
                    const float dy = __ldg(&yb->ds.x);
                    const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
                    acc[m] += (dw_ls * dy) * (float)__dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float v = warp_reduce_sum(acc[m]) * (0.25f * __ldg(&dp->weights[m]));
                if (lane == 0) {
                    atomicAdd(&dst_cur[(size_t)__ldg(&dp->tok_ids[m]) * N + n], v);
                }
            }
        }
    }
}

}
