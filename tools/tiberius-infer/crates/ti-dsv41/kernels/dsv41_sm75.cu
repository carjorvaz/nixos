#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

extern "C" {

// -----------------------------------------------------------------------------
// Quantization / Format Helpers (strictly sm_75, zero sm_80/bf16 opcodes)
// -----------------------------------------------------------------------------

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

// -----------------------------------------------------------------------------
// Quantized GEMV (4 warps/block = 128 threads) & FP16 Dequant for cuBLAS
// -----------------------------------------------------------------------------

// block_q5_K: 2B d, 2B dmin, 12B scales, 32B qh, 128B qs = 176 B / 256 elems.
// Grid: (div_ceil(N, 4), M), Block: 128.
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

    const int nb = K >> 8; // K / 256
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
        // 256 elements = 4 chunks of 64 elements (8 sub-blocks of 32).
        // Each lane handles 1 element in each 32-element sub-block = 8 elements/block.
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

// Grid: ((N * nb + 7) / 8), Block: 256 (8 warps/block, each warp dequantizes one 256-elem block).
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

// block_q8_0: 2B d (f16), 32B qs (i8) = 34 B / 32 elems.
// Grid: (div_ceil(N, 4), M), Block: 128.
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

    const int nb = K >> 5; // K / 32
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

// Grid: ((N * nb + 7) / 8), Block: 256 (8 warps/block).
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

// BF16 weights stored raw as uint16_t. Grid: (div_ceil(N, 4), M), Block: 128.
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

// Vectorized 4-elems/thread BF16 -> FP16. Grid: div_ceil(div_ceil(total_elems, 4), 256), Block: 256.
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

// Fused RMSNorm(no weight) + Split-K F32 GEMV for M == 1, small N (hc_attn_fn/hc_ffn_fn N=24, K=20480).
// Eliminates separate k_rms_norm_f32(20480) + hc_flat R/W completely!
// Grid: (N, splits, 1), Block: 256.
// partials layout: [0..N*splits) = W.X partials, [N*splits..N*splits+splits) = sum(X^2) partials.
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

// Grid: (div_ceil(N, 32), 1, 1), Block: 32.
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

// 8-warp float4 split-K F32 GEMV for M <= 8, K % 4 == 0. Grid: (N, 1, 1), Block: 256.
__global__ void k_gemv_f32_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)n * K);
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int idx = threadIdx.x; idx < k4; idx += blockDim.x) {
        const float4 wv = w4[idx];
        for (int m = 0; m < M; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(X + (size_t)m * K)[idx];
            acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }

    for (int m = 0; m < M; ++m) {
        const float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        for (int m = 0; m < M; ++m) {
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

// Batched fallback F32 GEMV for M > 8 (or non-divisible-by-4 K). Grid: (div_ceil(N, 4), M), Block: 128.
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

// Vectorized 4-elems/thread F32 -> FP16. Grid: div_ceil(div_ceil(n, 4), 256), Block: 256.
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

// -----------------------------------------------------------------------------
// RMSNorm, RoPE (YaRN NORM), mHC, Engram, SwiGLU-clamp, MoE Router
// -----------------------------------------------------------------------------

// Grid: (rows), Block: 128/256/512 (vectorized float4 FP32 tree reduction + single-pass register cache for dim <= 5*4*blockDim.x).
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

// LLAMA_ROPE_TYPE_NORM (interleaved consecutive pairs (2j, 2j+1)) starting at n_nope.
// Grid: (n_heads, n_tokens), Block: 32 (one warp = n_rot/2 <= 32 pairs).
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
    const float theta_scale = powf(freq_base, -((float)i0) / (float)n_rot);
    const float theta_extrap = (float)pos[t] * theta_scale;
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;

    if (ext_factor != 0.0f) {
        const float two_pi = 6.28318530717958647692f;
        const float log_base = logf(freq_base);
        const float low_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_fast * two_pi)) / (2.0f * log_base);
        const float high_raw = (float)n_rot * logf((float)n_ctx_orig / (beta_slow * two_pi)) / (2.0f * log_base);
        const float low = fmaxf(0.0f, floorf(low_raw));
        const float high = fminf((float)(n_rot - 1), ceilf(high_raw));
        const float y = ((float)(i0 / 2) - low) / fmaxf(0.001f, high - low);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const float ramp_mix = ramp * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const float c = cosf(theta) * mscale;
    const float s = sinf(theta) * mscale * sin_sign;

    float* ptr = x + ((size_t)t * n_heads + h) * head_dim + n_nope + i0;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = x0 * c - x1 * s;
    ptr[1] = x0 * s + x1 * c;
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

// 1 thread per token (nt <= few hundred); hc=4 fixed.
__global__ void k_hc_mix_sinkhorn(
    const float* __restrict__ mixes, // [nt, 24]
    const float* __restrict__ scale, // [3]
    const float* __restrict__ base,  // [24]
    float* __restrict__ pre_out,     // [nt, 4]
    float* __restrict__ post_out,    // [nt, 4]
    float* __restrict__ comb_out,    // [nt, 16] (src * 4 + dst)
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

    // Initial column normalization, then (iters - 1) alternating row/col normalizations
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
    const float* __restrict__ x,   // [nt, hc, dim]
    const float* __restrict__ pre, // [nt, hc]
    float* __restrict__ out,       // [nt, dim]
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
    const float* __restrict__ cur,      // [nt, dim]
    const float* __restrict__ residual, // [nt, hc, dim]
    const float* __restrict__ post,     // [nt, hc]
    const float* __restrict__ comb,     // [nt, hc, hc] (src * hc + dst)
    float* __restrict__ out,            // [nt, hc, dim]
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

// Vectorized float4 in-place hc_post for hc == 4, dim % 4 == 0 (eliminates sub_inp_tmp + DtoD memcpy!).
// Grid: (div_ceil(nt * (dim / 4), 256), 1, 1), Block: 256.
__global__ void k_hc_post_inplace(
    const float* __restrict__ cur,   // [nt, dim]
    float* __restrict__ residual,    // [nt, 4, dim] (in-place!)
    const float* __restrict__ post,  // [nt, 4]
    const float* __restrict__ comb,  // [nt, 4, 4] (src * 4 + dst)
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

// Grid: (hc, nt), Block: 256.
// x: [nt, hc, dim], kv_proj: [nt, (hc + 1) * dim], egate: [hc, dim].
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
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_x[warp] = sx;
        s_k[warp] = sk;
        s_dot[warp] = sdot;
    }
    __syncthreads();

    if (warp == 0) {
        const int nw = blockDim.x >> 5;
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

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= s;
}

// Grid: (nt), Block: 32 (one warp per token; n_exp <= 512).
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

// -----------------------------------------------------------------------------
// KV Cache, Compressor, Lightning Indexer, Candidate Pool & Sparse+SWA Attention
// -----------------------------------------------------------------------------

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

// Reduce r=2 pending window pair or pass r=1, applying attn_comp_norm -> out_latent[n_out, head_dim].
// out_pos[n_out] holds the starting token position of each completed block.
// Grid: (n_out), Block: 256.
__global__ void k_compress_r2_finish(
    const float* __restrict__ state_kv,    // [2, head_dim] pending before chunk (ratio=2)
    const float* __restrict__ state_score, // [2, head_dim]
    const float* __restrict__ chunk_kv,    // [nt, head_dim]
    const float* __restrict__ chunk_score, // [nt, head_dim]
    const float* __restrict__ comp_norm,   // [head_dim]
    float* __restrict__ out_latent,        // [n_out, head_dim]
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
    const float* __restrict__ comp, // [n_blocks, head_dim=512]
    const float* __restrict__ ik,   // [n_blocks, idx_dim=128]
    __half* __restrict__ comp_cache, // [max_rows, 640]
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

// Compute Lightning Indexer scores: scores[t, j] = sum_{h=0..n_ih-1} relu(dot(iq[t, h], ik[j])) * iw[t, h].
// Loop-flipped shared-memory tiling for n_ih <= 32, idx_dim == 128 (reads ik ONCE per key row!).
// Grid: (div_ceil(max_n_comp, 64), nt), Block: 64.
__global__ void k_lightning_indexer_score(
    const float* __restrict__ iq,         // [nt, n_ih, idx_dim]
    const __half* __restrict__ comp_cache,// [max_rows, comp_stride], ik at +512
    const float* __restrict__ iw,         // [nt, n_ih]
    const int32_t* __restrict__ n_visible,// [nt]
    const int32_t* __restrict__ cand_blocks, // [nt, n_cand_blocks] or nullptr
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,           // [nt, max_n_comp]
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

// Reduce Tensor-Core Lightning Indexer dot products [nt, n_ih, tile_n] -> scores[nt, max_n_comp] at c0..c0+tile_n.
// Coalesced 128B reads across tile_n, skips causal invisible keys & non-candidate blocks via 256B SMEM bitmap.
// Grid: (div_ceil(tile_n, 64), nt, 1), Block: 64.
__global__ void k_indexer_reduce_relu_w(
    const float* __restrict__ dots,          // [nt, n_ih, tile_n]
    const float* __restrict__ iw,            // [nt, n_ih]
    const int32_t* __restrict__ n_visible,   // [nt]
    const int32_t* __restrict__ cand_blocks, // [nt, n_cand_blocks] or nullptr
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,              // [nt, max_n_comp]
    int nt, int max_n_comp, int n_ih, int c0, int tile_n
) {
    __shared__ float s_iw[32];
    __shared__ uint32_t s_blk_mask[64]; // 2048 candidate block bits
    const int t = blockIdx.y;
    if (t >= nt) return;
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
            if (blk >= 0 && blk < 2048) {
                atomicOr(&s_blk_mask[blk >> 5], 1u << (blk & 31));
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
        bool ok = false;
        if (blk < 2048) {
            ok = ((s_blk_mask[blk >> 5] >> (blk & 31)) & 1u) != 0u;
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

// Sparse candidate-only Lightning Indexer score for layers 24..39 (16x fewer blocks at 32K!).
// Caller first fills scores[0..nt*max_n_comp] with -INFINITY via k_fill_neg_inf.
// Grid: (div_ceil(n_cand_blocks * cand_bs, 64), nt), Block: 64.
__global__ void k_lightning_indexer_score_cand(
    const float* __restrict__ iq,           // [nt, n_ih, idx_dim]
    const __half* __restrict__ comp_cache,  // [max_rows, comp_stride], ik at +512
    const float* __restrict__ iw,           // [nt, n_ih]
    const int32_t* __restrict__ n_visible,  // [nt]
    const int32_t* __restrict__ cand_blocks,// [nt, n_cand_blocks]
    int n_cand_blocks, int cand_bs,
    float* __restrict__ scores,             // [nt, max_n_comp]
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

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// Level-1 candidate block selection (layer 20): 256-thread 4-pass MSB radix select (O(N)).
// Grid: (nt), Block: 256. Dynamic SMEM: n_blk_max * 4 bytes (for bmax[]).
__global__ void k_cand_pool_topk(
    const float* __restrict__ scores,    // [nt, max_n_comp]
    const int32_t* __restrict__ n_visible,
    int32_t* __restrict__ cand_blocks_out, // [nt, n_cand_out]
    int nt, int max_n_comp, int bs, int top_k_blocks, int n_cand_out
) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int nv = n_visible[t];
    const int n_blk_vis = (nv > 0) ? ((nv - 1) / bs + 1) : 0;
    const int k_keep = min(top_k_blocks, n_blk_vis);
    const int n_blk_max = (max_n_comp + bs - 1) / bs;

    extern __shared__ float smem[];
    float* bmax = smem;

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
                m += 1e30f; // pin newest block (deepseek41.cpp:354)
            }
            bmax[b] = m;
        }
    }
    __syncthreads();

    int32_t* out = cand_blocks_out + (size_t)t * n_cand_out;
    if (n_blk_vis <= top_k_blocks) {
        for (int b = threadIdx.x; b < n_cand_out; b += blockDim.x) {
            out[b] = (b < n_blk_vis) ? b : -1;
        }
        return;
    }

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

// Select top-k sorted ascending per token from scores[t, 0..max_n_comp].
// 256-thread 4-pass MSB radix select + 512-element parallel bitonic sort (O(nv)).
// Grid: (nt), Block: 256.
__global__ void k_indexer_topk_sort(
    const float* __restrict__ scores,      // [nt, max_n_comp]
    const int32_t* __restrict__ n_visible, // [nt]
    int32_t* __restrict__ topk_out,        // [nt, top_k]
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

    // Parallel bitonic sort of 512 slots (pad sentinels >= k_sel are 0x7fffffff).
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

// Grid: (stride_k, B, 1), Block: 64 (each thread copies 1 uint4 = 8 FP16 = 16 B -> coalesced 1024 B/row for head_dim=512).
__global__ void k_gather_attn_kv_f16(
    const __half* __restrict__ raw_ring,   // [raw_ring_size, 512]
    const __half* __restrict__ comp_cache, // [max_comp, comp_stride] or nullptr
    const int32_t* __restrict__ topk_ids,  // [B, k_sel] or nullptr
    const int32_t* __restrict__ n_visible, // [B] or nullptr
    const int32_t* __restrict__ pos,       // [B]
    __half* __restrict__ kv_dst,           // [B, stride_k, 512]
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
    const int d8 = head_dim >> 3; // 512 / 8 = 64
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

// Row-wise softmax with attn_sinks over [B, n_head, stride_k] FP32 scores -> FP16 probabilities.
// Grid: (n_head, B, 1), Block: 128 (4 warps).
__global__ void k_attn_softmax_sinks_f16(
    const float* __restrict__ scores,      // [B, n_head, stride_k] (already scaled by kq_scale)
    const float* __restrict__ attn_sinks,  // [n_head]
    const int32_t* __restrict__ topk_ids,  // [B, k_sel] or nullptr
    const int32_t* __restrict__ n_visible, // [B] or nullptr
    const int32_t* __restrict__ pos,       // [B]
    __half* __restrict__ probs_f16,        // [B, n_head, stride_k]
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

// Unified SWA + sparse compressed K==V attention with attn_sinks.
// Adaptive 4 or 8 warps/block (128 or 256 threads) splitting SWA & sparse KV across warps.
// Grid: (n_head, nt), Block: 128 or 256.
__global__ void k_dsv41_attn_f16(
    const float* __restrict__ q,          // [nt, n_head, 512]
    const __half* __restrict__ raw_ring,  // [raw_ring_size, 512]
    const __half* __restrict__ comp_cache,// [max_comp, 640] or nullptr
    const int32_t* __restrict__ topk_ids, // [nt, k_sel] or nullptr
    const int32_t* __restrict__ n_visible,// [nt] or nullptr
    const int32_t* __restrict__ pos,      // [nt]
    const float* __restrict__ attn_sinks, // [n_head]
    float* __restrict__ out,              // [nt, n_head, 512]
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

// -----------------------------------------------------------------------------
// Q8_1 Activation Quantizer & sm_75 __dp4a GEMV (Q5_K, Q8_0, IQ2_XXS, IQ2_XS, IQ1_M)
// -----------------------------------------------------------------------------

struct __align__(8) block_q8_1_dsv {
    float2 ds; // ds.x = d, ds.y = s (= sum * d)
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

// Exact two's-complement byte negation for 4 packed positive bytes (all IQ2XXS/IQ2XS grid bytes are in {8, 25, 43} >= 1, so zero inter-byte carry).
__device__ __forceinline__ int apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 0xffu;
    return (int)((g ^ mask) + ones);
}

// Quantize F32 [rows, K] -> block_q8_1_dsv [rows, K/32].
// Grid: (div_ceil(rows * (K / 32), 4), 1, 1), Block: 128.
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

// Multi-token (M <= 8) Q5_K x Q8_1 __dp4a GEMV (4 warps/block = 128 threads, 1 warp/row).
// Grid: (div_ceil(N, 4), 1, 1), Block: 128.
__global__ void k_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = (lane == 0) ? __ldg(reinterpret_cast<const uint4*>(blk)) : make_uint4(0, 0, 0, 0);
        const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t s0 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, hdr.z, 0);
        const uint32_t s2 = __shfl_sync(0xffffffffu, hdr.w, 0);
        const float d = __half2float(__ushort_as_half((uint16_t)(h0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t)(h0 >> 16)));
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(sb_lo, s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(sb_hi, s0, s1, s2, &sc1, &m1);

        const uint32_t qs_q = __ldg(qs32 + lane);
        const uint32_t qh_q = __ldg(qh32 + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) {
                acc[m] -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// Specialized zero-spill zero-shuffle M == 1 Q5_K x Q8_1 __dp4a GEMV (2 rows/warp, 8 rows/block).
// Grid: (div_ceil(N, 8), 1, 1), Block: 128.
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

        // Uniform __ldg(uint4*) header broadcast: ZERO __shfl_syncs!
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

// Contiguous half-K split 2-row Q5_K x Q8_1 GEMV for medium N (1024..=8192, kills 68-SM wave tail!).
// 2 warps/row-pair x 2 row-pairs/block = 4 rows/block. Grid: (div_ceil(N, 4), 1, 1), Block: 128.
__global__ void k_gemv_q5_k_q8_1_m1_2rows_halfk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ float smem[2][2][2]; // [pair_in_blk][w_in_pair][row_in_pair]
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

// Fused M == 1 Q5_K gate + up + SwiGLU-clamp (contiguous half-K split, 2 warps/row x 2 rows/block -> kills 68-SM wave tail!).
// Grid: (div_ceil(N, 2), 1, 1), Block: 128.
__global__ void k_q5_k_gate_up_swiglu_m1(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ out,
    int N, int K, float clamp
) {
    __shared__ float smem[2][2][2]; // [row_in_blk][w_in_row][0=g, 1=u]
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

            const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(blku));
            const uint32_t qsu = __ldg(reinterpret_cast<const uint32_t*>(blku + 48) + lane);
            const uint32_t qhu = __ldg(reinterpret_cast<const uint32_t*>(blku + 16) + q8_off);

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

// Specialized zero-spill M == 1 Q5_K x Q8_1 __dp4a GEMV (load-before-shuffle).
// Grid: (div_ceil(N, 4), 1, 1), Block: 128.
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

// 2 warps/row, 2 rows/block Q5_K x Q8_1 __dp4a GEMV for M == 1, small N (< 1024).
// Grid: (div_ceil(N, 2), 1, 1), Block: 128.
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
    }
    if (lane == 0) {
        smem[row_in_blk][w_in_row] = acc;
    }
    __syncthreads();
    if (w_in_row == 0 && lane == 0 && n < N) {
        Y[n] = smem[row_in_blk][0] + smem[row_in_blk][1];
    }
}

// 4-warp split-K Q5_K x Q8_1 __dp4a GEMV for small N (<= 2048), M <= 8.
// Grid: (N, 1, 1), Block: 128.
__global__ void k_gemv_q5_k_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int j = lane >> 3;
    const int q8_off = lane & 7;
    const int sb_lo = 2 * j;
    const int sb_hi = 2 * j + 1;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = warp; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const float d = __half2float(*reinterpret_cast<const half*>(blk));
        const float dmin = __half2float(*reinterpret_cast<const half*>(blk + 2));
        const uint32_t* sc32 = reinterpret_cast<const uint32_t*>(blk + 4);
        const uint32_t s0 = sc32[0], s1 = sc32[1], s2 = sc32[2];
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(sb_lo, s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(sb_hi, s0, s1, s2, &sc1, &m1);

        const uint32_t qs_q = qs32[lane];
        const uint32_t qh_q = qh32[q8_off];
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* ym = y_base + (size_t)m * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) {
                acc[m] -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        for (int m = 0; m < M; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

__global__ void k_grouped_gemv_q5_k_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int n_groups, int out_per_group, int in_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_idx = blockIdx.x * 4 + warp;
    const int total_out = n_groups * out_per_group;
    if (out_idx >= total_out) return;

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

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176;
        const uint4 hdr = (lane == 0) ? __ldg(reinterpret_cast<const uint4*>(blk)) : make_uint4(0, 0, 0, 0);
        const uint32_t h0 = __shfl_sync(0xffffffffu, hdr.x, 0);
        const uint32_t s0 = __shfl_sync(0xffffffffu, hdr.y, 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, hdr.z, 0);
        const uint32_t s2 = __shfl_sync(0xffffffffu, hdr.w, 0);
        const float d = __half2float(__ushort_as_half((uint16_t)(h0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t)(h0 >> 16)));
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(sb_lo, s0, s1, s2, &sc0, &m0);
        get_scale_min_k4_u32(sb_hi, s0, s1, s2, &sc1, &m1);

        const uint32_t qs_q = __ldg(qs32 + lane);
        const uint32_t qh_q = __ldg(qh32 + q8_off);
        const int q5_lo = (int)((qs_q & 0x0f0f0f0fu) | (((qh_q >> (2 * j))     & 0x01010101u) << 4));
        const int q5_hi = (int)(((qs_q >> 4) & 0x0f0f0f0fu) | (((qh_q >> (2 * j + 1)) & 0x01010101u) << 4));

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* ym = y_base + ((size_t)m * n_groups + g) * nb32;
            const block_q8_1_dsv* y_lo = ym + b * 8 + sb_lo;
            const block_q8_1_dsv* y_hi = ym + b * 8 + sb_hi;
            const float2 ds_lo = __ldg(&y_lo->ds);
            const float2 ds_hi = __ldg(&y_hi->ds);
            const int q8_lo = __ldg(reinterpret_cast<const int*>(y_lo->qs) + q8_off);
            const int q8_hi = __ldg(reinterpret_cast<const int*>(y_hi->qs) + q8_off);

            const int dp_lo = __dp4a(q5_lo, q8_lo, 0);
            const int dp_hi = __dp4a(q5_hi, q8_hi, 0);
            acc[m] += d * ((float)sc0 * ds_lo.x * (float)dp_lo + (float)sc1 * ds_hi.x * (float)dp_hi);
            if (q8_off == 0) {
                acc[m] -= dmin * ((float)m0 * ds_lo.y + (float)m1 * ds_hi.y);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * total_out + out_idx] = v;
        }
    }
}

// 2 rows/warp grouped Q5_K x Q8_1 GEMV for M == 1 (load-before-shuffle, shared X_q8_1 per group).
// Grid: (div_ceil(n_groups * ((out_per_group + 1) / 2), 4), 1, 1), Block: 128.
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

// Q8_0 x Q8_1 __dp4a GEMV (M <= 8). Grid: (div_ceil(N, 4), 1, 1), Block: 128.
__global__ void k_gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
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

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = b_off; b < nb; b += 4) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(*reinterpret_cast<const half*>(blk));
        const int w4 = (int)load_u32_aligned2(blk + 2 + q_off * 4);
        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] += d_w * d_y * (float)__dp4a(w4, y4, 0);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// Specialized zero-spill M == 1 Q8_0 x Q8_1 __dp4a GEMV for large N (> 2048).
// Grid: (div_ceil(N, 4), 1, 1), Block: 128.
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

// Specialized zero-spill 4-warp split-K Q8_0 x Q8_1 GEMV for M == 1, N <= 2048.
// Grid: (N, 1, 1), Block: 128.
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

// 4-warp split-K Q8_0 x Q8_1 __dp4a GEMV for small N (<= 2048), M <= 8.
// Grid: (N, 1, 1), Block: 128.
__global__ void k_gemv_q8_0_q8_1_splitk(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8_1,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ float smem[8][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int nb = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int b_off = lane >> 3;
    const int q_off = lane & 7;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = warp * 4 + b_off; b < nb; b += 16) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        const float d_w = __half2float(*reinterpret_cast<const half*>(blk));
        const int w4 = (int)load_u32_aligned2(blk + 2 + q_off * 4);
        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb + b;
            const float d_y = __ldg(&yb->ds.x);
            const int y4 = __ldg(reinterpret_cast<const int*>(yb->qs) + q_off);
            acc[m] += d_w * d_y * (float)__dp4a(w4, y4, 0);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        for (int m = 0; m < M; ++m) {
            float v = (lane < 4) ? smem[m][lane] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                Y[(size_t)m * N + n] = v;
            }
        }
    }
}

// IQ2_XXS (66 B / 256 elems) x Q8_1 __dp4a GEMV (M <= 8, SMEM 32-bank LUTs, zero shuffles, zero stack).
// Grid: (div_ceil(N, 8), 1, 1), Block: 256.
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
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 66;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int g_off = 2 + ib32 * 8 + l;
    const int a1_off = 6 + ib32 * 8;
    const int sign_shift = 7 * l;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 66;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint8_t gidx = __ldg(blk + g_off);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + a1_off);
        const uint32_t aux1 = ((uint32_t)__ldg(p16)) | (((uint32_t)__ldg(p16 + 1)) << 16);
        const uint8_t signs = s_ksigns[(aux1 >> sign_shift) & 127u];
        const int ls = (int)(2u * (aux1 >> 28) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] += (d_w * d_y) * (float)(ls * dp);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// IQ2_XS (74 B / 256 elems) x Q8_1 __dp4a GEMV (M <= 8, SMEM 32-bank LUTs, zero shuffles).
// Grid: (div_ceil(N, 8), 1, 1), Block: 256.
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
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* w_row = W + (size_t)n * (size_t)nb * 74;
    const block_q8_1_dsv* y_base = reinterpret_cast<const block_q8_1_dsv*>(X_q8_1);

    const int ib32 = lane >> 2;
    const int l = lane & 3;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 74;
        const float d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t q = __ldg(reinterpret_cast<const uint16_t*>(blk + 2) + lane);
        const uint32_t gidx = q & 511u;
        const uint8_t signs = s_ksigns[q >> 9];
        const uint8_t sc_b = __ldg(blk + 66 + ib32);
        const int ls = (int)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);

        const int w_lo = apply_sign4_i8(s_lo[gidx], signs & 0x0fu);
        const int w_hi = apply_sign4_i8(s_hi[gidx], (signs >> 4) & 0x0fu);

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib32;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] += (d_w * d_y) * (float)(ls * dp);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// IQ1_M (56 B / 256 elems) x Q8_1 __dp4a GEMV (M <= 8, exact 16 KB SMEM 32-bank LUTs, Block=512 -> 100% occ).
// Grid: (div_ceil(N, 16), 1, 1), Block: 512.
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
        s_lo[i] = (uint32_t)ge;
        s_hi[i] = (uint32_t)(ge >> 32);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 16 + warp;
    if (n >= N) return;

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

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 56;
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(blk + 48));
        const uint16_t su16 = (uint16_t)(((sc.x >> 12) & 0x000fu) | ((sc.x >> 24) & 0x00f0u) | ((sc.y >> 4) & 0x0f00u) | ((sc.y >> 16) & 0xf000u));
        const float d_w = __half2float(__ushort_as_half(su16));

        const uint8_t qs_v = __ldg(blk + lane);
        const uint8_t qh_v = __ldg(blk + qh_off);
        const uint32_t g_idx = (uint32_t)qs_v | (((uint32_t)qh_v << qh_shift) & 0x700u);
        const int g_lo = (int)s_lo[g_idx];
        const int g_hi = (int)s_hi[g_idx];
        const bool neg_delta = (qh_v & delta_mask) != 0;
        const uint32_t sc_word = sc_hi ? sc.y : sc.x;
        const int ls = (int)(2u * ((sc_word >> shift_sc) & 7u) + 1u);

        for (int m = 0; m < M; ++m) {
            const block_q8_1_dsv* yb = y_base + (size_t)m * nb32 + b * 8 + ib;
            const float d_y = __ldg(&yb->ds.x);
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(g_lo, q8.x, __dp4a(g_hi, q8.y, 0));
            const int sum_q8 = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
            const int dterm = neg_delta ? -sum_q8 : sum_q8;
            acc[m] += (d_w * d_y) * (float)(ls * (8 * dp + dterm));
        }
    }

    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) {
            Y[(size_t)m * N + n] = v;
        }
    }
}

// -----------------------------------------------------------------------------
// Fused M=1 Multi-Expert GPU MoE Kernels (SMEM 32-Bank LUTs + __popc Parity + Pipelined 2D)
// -----------------------------------------------------------------------------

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

// Grid: (div_ceil(ff_exp, 8), n_hits, 1), Block: 256 (8 warps/block, 2KB SMEM LUT, __popc parity, 2-block pipeline).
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

// Grid: (div_ceil(N, 16), n_hits, 1), Block: 256 (8 warps = 16 rows/block, 2KB SMEM LUT, __popc parity, 3-block Q8 pipeline).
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

// Grid: (div_ceil(ff_exp, 8), n_hits, 1), Block: 256 (8 warps/block, 4KB SMEM LUT, __popc parity, 2-block pipeline).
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

// Grid: (div_ceil(N, 16), n_hits, 1), Block: 256 (8 warps = 16 rows/block, 4KB SMEM LUT, __popc parity, 3-block Q8 pipeline).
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

// Grid: (div_ceil(ff_exp, 32), n_hits, 1), Block: 512 (16 warps = 32 rows/block, exact 16KB SMEM LUT, 2 CTAs/SM = 100% occ).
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

// Grid: (div_ceil(N, 32), n_hits, 1), Block: 512 (16 warps = 32 rows/block, exact 16KB SMEM LUT, 3-block Q8 pipeline).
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

#undef PICK6

// Dequant IQ2_XXS -> FP16 for cuBLAS batched prefill (8 warps/block, SMEM 32-bank LUTs, uint4 vectorized stores).
// Grid: (div_ceil(N * nb, 8), 1, 1), Block: 256.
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

// Grid: (div_ceil(N * nb, 8), 1, 1), Block: 256.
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

// Grid: (div_ceil(N * nb, 16), 1, 1), Block: 512 (exact 16 KB SMEM -> 2 CTAs/SM = 32 warps/SM = 100% occ).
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

// Vectorized float4 row gather (caller passes div_ceil(m * (dim / 4), 256) threads).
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

// Vectorized float4 weighted scatter-add (caller passes div_ceil(m * (dim / 4), 256) threads).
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

} // extern "C"
