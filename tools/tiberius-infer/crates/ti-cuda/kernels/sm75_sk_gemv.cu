// Phase 2 `sm_75` (RTX 2080 Ti, TU102) `__dp4a` trunk GEMV/GEMM kernels for Hy4-Flash.
// Strictly sm_75 compatible: zero m16n8k16, zero bf16, zero cp.async, SMEM <= 17.5 KiB/CTA.

#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* ap = reinterpret_cast<const int8_t*>(&a);
    const int8_t* bp = reinterpret_cast<const int8_t*>(&b);
    return c + (int)ap[0] * (int)bp[0] + (int)ap[1] * (int)bp[1]
             + (int)ap[2] * (int)bp[2] + (int)ap[3] * (int)bp[3];
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Quantize X [M, K] (K % 64 == 0) into Q8_1_G64 blocks + optional second residual term (hi=1).
// Grid: (K / 64, M), Block: 32 (1 warp per 64-element block: 2 elements per lane).
// qs layout: [M, K / 4] packed int32_t (int8x4); d/s layout: [M, K / 64].
extern "C" __global__ void k_quantize_q8_1_g64(
    const float* __restrict__ X,
    int32_t* __restrict__ qs1,
    float* __restrict__ d1,
    float* __restrict__ s1,
    int32_t* __restrict__ qs2,
    float* __restrict__ d2,
    float* __restrict__ s2,
    int K,
    int M,
    int hi
) {
    const int b = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (m >= M || b * 64 >= K) return;

    const int nb = K >> 6;
    const float* xb = X + (size_t)m * K + b * 64;

    float v0 = xb[2 * lane];
    float v1 = xb[2 * lane + 1];
    float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = warp_reduce_sum_i32(q0 + q1);

    // Pack pairs across even/odd lanes: lane 2k has (q0, q1), lane 2k+1 has (q2, q3)
    int pair_lo = (q0 & 0xFF) | ((q1 & 0xFF) << 8);
    int pair_hi = __shfl_down_sync(0xFFFFFFFFu, pair_lo, 1);
    if ((lane & 1) == 0) {
        qs1[(size_t)m * (K >> 2) + b * 16 + (lane >> 1)] = pair_lo | (pair_hi << 16);
    }
    if (lane == 0) {
        d1[(size_t)m * nb + b] = d;
        s1[(size_t)m * nb + b] = d * (float)qsum;
    }

    if (hi) {
        float r0 = v0 - d * (float)q0;
        float r1 = v1 - d * (float)q1;
        float rmax = warp_reduce_max(fmaxf(fabsf(r0), fabsf(r1)));
        float dr = rmax / 127.0f;
        float invr = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = warp_reduce_sum_i32(rq0 + rq1);
        int rp_lo = (rq0 & 0xFF) | ((rq1 & 0xFF) << 8);
        int rp_hi = __shfl_down_sync(0xFFFFFFFFu, rp_lo, 1);
        if ((lane & 1) == 0) {
            qs2[(size_t)m * (K >> 2) + b * 16 + (lane >> 1)] = rp_lo | (rp_hi << 16);
        }
        if (lane == 0) {
            d2[(size_t)m * nb + b] = dr;
            s2[(size_t)m * nb + b] = dr * (float)rsum;
        }
    }
}

__device__ __forceinline__ uint32_t read_u32_unaligned(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ int unpack_2nibbles_to_i8x4(uint32_t p2) {
    return (int)((p2 & 0x000Fu)
               | ((p2 & 0x00F0u) << 4)
               | ((p2 & 0x0F00u) << 8)
               | ((p2 & 0xF000u) << 12));
}

// 4 warps (128 threads) per block, 1 warp per output row. Grid: ((N + 3) / 4, 1).
// Handles M <= 8 simultaneously in registers to amortize weight reads across batch tokens.
template <int CODE>
__device__ __forceinline__ void sk_gemv_row_warp(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const float* __restrict__ s1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    const float* __restrict__ s2,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k4_stride = K >> 2;
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;      // 0..3 sub-group of 64 weights
    const int l = lane & 7;       // 0..7 -> 8 weights (2 x int32_t)

    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * sb_bytes;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] / 255.0f);
        const uint8_t* pl = blk + 6;

        int w_lo = 0, w_hi = 0;
        if (CODE == 8) {
            w_lo = (int)read_u32_unaligned(pl + g * 64 + l * 8);
            w_hi = (int)read_u32_unaligned(pl + g * 64 + l * 8 + 4);
        } else if (CODE == 3) {
            uint8_t b0 = pl[g * 16 + l * 2];
            uint8_t b1 = pl[g * 16 + l * 2 + 1];
            uint8_t hm = pl[64 + g * 8 + l];
            w_lo = (int)(((uint32_t)(b0 & 3u))
                       | (((uint32_t)((b0 >> 2) & 3u)) << 8)
                       | (((uint32_t)((b0 >> 4) & 3u)) << 16)
                       | (((uint32_t)((b0 >> 6) & 3u)) << 24)
                       | (((uint32_t)(hm & 1u)) << 2)
                       | (((uint32_t)((hm >> 1) & 1u)) << 10)
                       | (((uint32_t)((hm >> 2) & 1u)) << 18)
                       | (((uint32_t)((hm >> 3) & 1u)) << 26));
            w_hi = (int)(((uint32_t)(b1 & 3u))
                       | (((uint32_t)((b1 >> 2) & 3u)) << 8)
                       | (((uint32_t)((b1 >> 4) & 3u)) << 16)
                       | (((uint32_t)((b1 >> 6) & 3u)) << 24)
                       | (((uint32_t)((hm >> 4) & 1u)) << 2)
                       | (((uint32_t)((hm >> 5) & 1u)) << 10)
                       | (((uint32_t)((hm >> 6) & 1u)) << 18)
                       | (((uint32_t)((hm >> 7) & 1u)) << 26));
        } else {
            uint32_t nib4 = read_u32_unaligned(pl + g * 32 + l * 4);
            w_lo = unpack_2nibbles_to_i8x4(nib4 & 0xFFFFu);
            w_hi = unpack_2nibbles_to_i8x4(nib4 >> 16);
            if (CODE == 5) {
                uint8_t hm = pl[128 + g * 8 + l];
                int hi_lo = (int)((((uint32_t)(hm & 1u)) << 4)
                                | (((uint32_t)((hm >> 1) & 1u)) << 12)
                                | (((uint32_t)((hm >> 2) & 1u)) << 20)
                                | (((uint32_t)((hm >> 3) & 1u)) << 28));
                int hi_hi = (int)((((uint32_t)((hm >> 4) & 1u)) << 4)
                                | (((uint32_t)((hm >> 5) & 1u)) << 12)
                                | (((uint32_t)((hm >> 6) & 1u)) << 20)
                                | (((uint32_t)((hm >> 7) & 1u)) << 28));
                w_lo |= hi_lo;
                w_hi |= hi_hi;
            } else if (CODE == 6) {
                uint16_t hi2 = (uint16_t)pl[128 + g * 16 + l * 2]
                             | ((uint16_t)pl[128 + g * 16 + l * 2 + 1] << 8);
                int hi_lo = (int)(((hi2 & 0x0003u) << 4)
                                | ((hi2 & 0x000Cu) << 10)
                                | ((hi2 & 0x0030u) << 16)
                                | ((hi2 & 0x00C0u) << 22));
                int hi_hi = (int)((((hi2 >> 8) & 0x0003u) << 4)
                                | (((hi2 >> 8) & 0x000Cu) << 10)
                                | (((hi2 >> 8) & 0x0030u) << 16)
                                | (((hi2 >> 8) & 0x00C0u) << 22));
                w_lo |= hi_lo;
                w_hi |= hi_hi;
            }
        }

        const int b = s * 4 + g;
        const int x_off = b * 16 + l * 2;
        for (int m = 0; m < M; ++m) {
            int x_lo = qs1[(size_t)m * k4_stride + x_off];
            int x_hi = qs1[(size_t)m * k4_stride + x_off + 1];
            int isum = dp4a_s32(w_lo, x_lo, dp4a_s32(w_hi, x_hi, 0));
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);

            float d1v = d1[(size_t)m * nb + b];
            float term = d1v * (float)isum;
            if (CODE != 8) {
                term -= half_bias * s1[(size_t)m * nb + b];
            }
            if (hi) {
                int x2_lo = qs2[(size_t)m * k4_stride + x_off];
                int x2_hi = qs2[(size_t)m * k4_stride + x_off + 1];
                int isum2 = dp4a_s32(w_lo, x2_lo, dp4a_s32(w_hi, x2_hi, 0));
                isum2 += __shfl_xor_sync(0xFFFFFFFFu, isum2, 4);
                isum2 += __shfl_xor_sync(0xFFFFFFFFu, isum2, 2);
                isum2 += __shfl_xor_sync(0xFFFFFFFFu, isum2, 1);
                term += d2[(size_t)m * nb + b] * (float)isum2;
                if (CODE != 8) {
                    term -= half_bias * s2[(size_t)m * nb + b];
                }
            }
            if (l == 0) {
                acc[m] += eff * term;
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = (l == 0) ? acc[m] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        if (lane == 0) {
            Y[(size_t)m * N + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void k_gemv_s3k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<3>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128) void k_gemv_s4k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<4>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128) void k_gemv_s5k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<5>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128) void k_gemv_s6k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<6>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128) void k_gemv_s8k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<8>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

// Q8_ROW GEMV: W = [N * f32 scales] | [N * K * int8], K % 64 == 0, uses Q8_1_G64 quantized activations.
extern "C" __global__ __launch_bounds__(128) void k_gemv_q8row_dp4a(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* q_base = reinterpret_cast<const int8_t*>(W + (size_t)N * 4) + (size_t)row * K;
    const float sc_w = scales[row];
    const int k4 = K >> 2;
    const int nb = K >> 6;

    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int k4_idx = lane; k4_idx < k4; k4_idx += 32) {
        int w4 = (int)read_u32_unaligned(reinterpret_cast<const uint8_t*>(q_base + k4_idx * 4));
        int b = k4_idx >> 4;
        for (int m = 0; m < M; ++m) {
            int x4 = qs1[(size_t)m * k4 + k4_idx];
            int p = dp4a_s32(w4, x4, 0);
            float t = d1[(size_t)m * nb + b] * (float)p;
            if (hi) {
                int x4b = qs2[(size_t)m * k4 + k4_idx];
                int p2 = dp4a_s32(w4, x4b, 0);
                t += d2[(size_t)m * nb + b] * (float)p2;
            }
            acc[m] += t;
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            Y[(size_t)m * N + row] = v * sc_w;
        }
    }
}

// F32 GEMV for small dense matrices (router gate.weight [512, 3072], head_weight_projection [16, 3072]).
extern "C" __global__ __launch_bounds__(128) void k_gemv_f32_row(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* wr = W + (size_t)row * K;
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float w = wr[k];
        for (int m = 0; m < M; ++m) {
            acc[m] += w * X[(size_t)m * K + k];
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            Y[(size_t)m * N + row] = v;
        }
    }
}
