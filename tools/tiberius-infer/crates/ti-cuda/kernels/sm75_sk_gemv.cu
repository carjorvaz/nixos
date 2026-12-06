#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float expf_poly_cpu(float x) {
    float t = fminf(88.0f, fmaxf(-88.0f, x));
    float k = rintf(t * 1.4426950408889634f);
    float f = fmaf(-k, 1.4286068203094172e-6f, fmaf(-k, 0.693145751953125f, t));
    float p = fmaf(1.9875691500e-4f, f, 1.3981999507e-3f);
    p = fmaf(p, f, 8.3334519073e-3f);
    p = fmaf(p, f, 4.1665795894e-2f);
    p = fmaf(p, f, 1.6666665459e-1f);
    p = fmaf(p, f, 0.5f);
    p = fmaf(p, f * f, 1.0f + f);
    int ki = __float2int_rn(k);
    float sc2 = (ki <= -127) ? 0.0f : __int_as_float((ki + 127) << 23);
    return p * sc2;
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

__device__ __forceinline__ void quantize_q8_1_warp(
    float v0,
    float v1,
    int32_t* __restrict__ qs1_row,
    float* __restrict__ d1_ptr,
    float* __restrict__ s1_ptr,
    int32_t* __restrict__ qs2_row,
    float* __restrict__ d2_ptr,
    float* __restrict__ s2_ptr,
    int lane,
    int hi
) {
    float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = warp_reduce_sum_i32(q0 + q1);

    int pair_lo = (q0 & 0xFF) | ((q1 & 0xFF) << 8);
    int pair_hi = __shfl_down_sync(0xFFFFFFFFu, pair_lo, 1);
    if ((lane & 1) == 0) {
        qs1_row[lane >> 1] = pair_lo | (pair_hi << 16);
    }
    if (lane == 0) {
        *d1_ptr = d;
        *s1_ptr = d * (float)qsum;
    }

    if (hi) {
        float r0 = v0 - d * (float)q0;
        float r1 = v1 - d * (float)q1;
        float rmax = warp_reduce_max(fmaxf(fabsf(r0), fabsf(r1)));
        float dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = warp_reduce_sum_i32(rq0 + rq1);
        int rp_lo = (rq0 & 0xFF) | ((rq1 & 0xFF) << 8);
        int rp_hi = __shfl_down_sync(0xFFFFFFFFu, rp_lo, 1);
        if ((lane & 1) == 0) {
            qs2_row[lane >> 1] = rp_lo | (rp_hi << 16);
        }
        if (lane == 0) {
            *d2_ptr = dr;
            *s2_ptr = dr * (float)rsum;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_quantize_q8_1_g64(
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
    const float2 v = __ldg(reinterpret_cast<const float2*>(xb) + lane);
    const size_t qoff = (size_t)m * (K >> 2) + b * 16;
    const size_t doff = (size_t)m * nb + b;

    quantize_q8_1_warp(
        v.x,
        v.y,
        qs1 + qoff,
        d1 + doff,
        s1 + doff,
        qs2 + qoff,
        d2 + doff,
        s2 + doff,
        lane,
        hi
    );
}

template <int CODE, bool ALIGNED>
__device__ __forceinline__ void load_sk_sb_weights_aligned(
    const uint8_t* __restrict__ pl,
    int lane,
    int &w_lo,
    int &w_hi
) {
    if (CODE == 8) {
        if (ALIGNED) {
            const uint32_t* p4 = reinterpret_cast<const uint32_t*>(pl);
            w_lo = (int)__ldg(p4 + lane * 2);
            w_hi = (int)__ldg(p4 + lane * 2 + 1);
        } else {
            const uint32_t* p4 = reinterpret_cast<const uint32_t*>(pl - 2);
            uint32_t a0 = __ldg(p4 + lane * 2);
            uint32_t a1 = __ldg(p4 + lane * 2 + 1);
            uint32_t a2 = __shfl_down_sync(0xFFFFFFFFu, a0, 1);
            if (lane == 31) {
                a2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 254));
            }
            w_lo = (int)__funnelshift_r(a0, a1, 16);
            w_hi = (int)__funnelshift_r(a1, a2, 16);
        }
    } else if (CODE == 3) {
        uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl) + lane);
        uint32_t hm = (uint32_t)__ldg(pl + 64 + lane);
        uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        uint32_t lo = __byte_perm(a, b, 0x6420u);
        uint32_t hi = __byte_perm(a, b, 0x7531u);
        lo |= ((hm << 2) & 0x00000004u)
            | ((hm << 9) & 0x00000400u)
            | ((hm << 16) & 0x00040000u)
            | ((hm << 23) & 0x04000000u);
        hi |= ((hm >> 2) & 0x00000004u)
            | ((hm << 5) & 0x00000400u)
            | ((hm << 12) & 0x00040000u)
            | ((hm << 19) & 0x04000000u);
        w_lo = (int)lo;
        w_hi = (int)hi;
    } else {
        uint32_t nib4;
        if (ALIGNED) {
            nib4 = __ldg(reinterpret_cast<const uint32_t*>(pl) + lane);
        } else {
            const uint32_t* p4 = reinterpret_cast<const uint32_t*>(pl - 2);
            uint32_t a0 = __ldg(p4 + lane);
            uint32_t a1 = __shfl_down_sync(0xFFFFFFFFu, a0, 1);
            if (lane == 31) {
                a1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 126));
            }
            nib4 = __funnelshift_r(a0, a1, 16);
        }
        uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
        if (CODE == 5) {
            uint32_t hm = (uint32_t)__ldg(pl + 128 + lane);
            w_lo |= (int)(((hm << 4) & 0x00000010u)
                        | ((hm << 11) & 0x00001000u)
                        | ((hm << 18) & 0x00100000u)
                        | ((hm << 25) & 0x10000000u));
            w_hi |= (int)((hm & 0x00000010u)
                        | ((hm << 7) & 0x00001000u)
                        | ((hm << 14) & 0x00100000u)
                        | ((hm << 21) & 0x10000000u));
        } else if (CODE == 6) {
            uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 128) + lane);
            uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
            w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_weights(
    int w_lo,
    int w_hi,
    float eff,
    float sb_neg,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const float* __restrict__ s1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    const float* __restrict__ s2,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k4_stride,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 16 + l * 2;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const int x_row = INDIRECT
                ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                : (m + (int)tok_lo);
            const size_t x_idx = (size_t)x_row * k4_stride + x_off;
            const size_t d_idx = (size_t)x_row * nb + b;
            const int2 x1 = __ldg(reinterpret_cast<const int2*>(qs1 + x_idx));
            int isum = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
            float term = __ldg(d1 + d_idx) * (float)isum;
            if (HI) {
                const int2 x2 = __ldg(reinterpret_cast<const int2*>(qs2 + x_idx));
                int isum2 = dp4a_s32(w_lo, x2.x, dp4a_s32(w_hi, x2.y, 0));
                term = fmaf(__ldg(d2 + d_idx), (float)isum2, term);
            }
            acc[m] = fmaf(eff, term, acc[m]);
        }
    }
    if (CODE != 8 && l == 0) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const int x_row = INDIRECT
                    ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                    : (m + (int)tok_lo);
                const size_t d_idx = (size_t)x_row * nb + b;
                float st = __ldg(s1 + d_idx);
                if (HI) st += __ldg(s2 + d_idx);
                acc[m] = fmaf(sb_neg, st, acc[m]);
            }
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool ALIGNED, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_sb(
    const uint8_t* __restrict__ blk,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const float* __restrict__ s1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    const float* __restrict__ s2,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int lane,
    int nb,
    int k4_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

    int w_lo, w_hi;
    load_sk_sb_weights_aligned<CODE, ALIGNED>(blk + 6, lane, w_lo, w_hi);
    sk_gemv_accum_weights<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
        w_lo, w_hi, eff, sb_neg,
        qs1, d1, s1, qs2, d2, s2, acc,
        s, g, l, nb, k4_stride, M, tok_lo, tok_hi
    );
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_row_warp_core(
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
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = threadIdx.x & 31;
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
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    const int start_unaligned = ((reinterpret_cast<uintptr_t>(row_ptr + 6) & 2u) != 0u) ? 1 : 0;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        if (CODE == 3 || (((s ^ start_unaligned) & 1) == 0)) {
            load_sk_sb_weights_aligned<CODE, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            load_sk_sb_weights_aligned<CODE, false>(blk + 6, lane, w_lo, w_hi);
        }
        sk_gemv_accum_weights<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
            w_lo, w_hi, eff, sb_neg,
            qs1, d1, s1, qs2, d2, s2, acc,
            s, g, l, nb, k4_stride, M, tok_lo, tok_hi
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_warp_dispatch_m(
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
    int row
) {
    if (M == 1) {
        sk_gemv_row_warp_core<CODE, 1, 1, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, 0u, 0u);
    } else if (M == 4) {
        sk_gemv_row_warp_core<CODE, 4, 4, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 4, row, 0u, 0u);
    } else if (M == 8) {
        sk_gemv_row_warp_core<CODE, 8, 8, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 8, row, 0u, 0u);
    } else if (M == 5) {
        sk_gemv_row_warp_core<CODE, 5, 5, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 5, row, 0u, 0u);
    } else if (M == 2) {
        sk_gemv_row_warp_core<CODE, 2, 2, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 2, row, 0u, 0u);
    } else if (M == 3) {
        sk_gemv_row_warp_core<CODE, 3, 3, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 3, row, 0u, 0u);
    } else {
        sk_gemv_row_warp_core<CODE, 0, 8, HI, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row, 0u, 0u);
    }
}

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
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_warp_dispatch_m<CODE, true>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row);
    } else {
        sk_gemv_row_warp_dispatch_m<CODE, false>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<3>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<4>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<5>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<6>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp<8>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_core(
    float sh[4][8],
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
    int row
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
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
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if (CODE == 3 || (reinterpret_cast<uintptr_t>(row_ptr + (size_t)warp * sb_bytes + 6) & 2u) == 0u) {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb<CODE, M_EXACT, M_CAP, HI, true, false>(
                row_ptr + (size_t)s * sb_bytes,
                qs1, d1, s1, qs2, d2, s2, acc,
                s, g, l, lane, nb, k4_stride, M, half_bias, 0u, 0u
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb<CODE, M_EXACT, M_CAP, HI, false, false>(
                row_ptr + (size_t)s * sb_bytes,
                qs1, d1, s1, qs2, d2, s2, acc,
                s, g, l, lane, nb, k4_stride, M, half_bias, 0u, 0u
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                sh[warp][m] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M_CAP) {
        if (M_EXACT > 0 || lane < M) {
            Y[(size_t)lane * N + row] = sh[0][lane] + sh[1][lane] + sh[2][lane] + sh[3][lane];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_dispatch_m(
    float sh[4][8],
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
    int row
) {
    if (M == 1) {
        sk_gemv_row_4w_core<CODE, 1, 1, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row);
    } else if (M == 4) {
        sk_gemv_row_4w_core<CODE, 4, 4, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 4, row);
    } else if (M == 8) {
        sk_gemv_row_4w_core<CODE, 8, 8, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 8, row);
    } else if (M == 5) {
        sk_gemv_row_4w_core<CODE, 5, 5, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 5, row);
    } else if (M == 2) {
        sk_gemv_row_4w_core<CODE, 2, 2, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 2, row);
    } else if (M == 3) {
        sk_gemv_row_4w_core<CODE, 3, 3, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 3, row);
    } else {
        sk_gemv_row_4w_core<CODE, 0, 8, HI>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_row_4w(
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
    __shared__ float sh[4][8];
    const int row = (int)blockIdx.x;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_4w_dispatch_m<CODE, true>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row);
    } else {
        sk_gemv_row_4w_dispatch_m<CODE, false>(sh, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_4w_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w<3>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_4w_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w<4>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_4w_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w<5>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_4w_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w<6>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_4w_dp4a(
    const uint8_t* W, const int32_t* qs1, const float* d1, const float* s1,
    const int32_t* qs2, const float* d2, const float* s2,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w<8>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi);
}

struct GpuMoeTask {
    uint64_t w_gu;
    uint64_t w_dn;
    uint64_t sq_fp16;
    int32_t  gu_code;
    int32_t  dn_code;
    int32_t  mg;
    int32_t  p_off;
    uint32_t tok_lo;
    uint32_t tok_hi;
};

template <int M_EXACT, int M_CAP, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dyn_core(
    int code,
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
    int hi,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k4_stride = K >> 2;
    const int sb_bytes = (code == 3) ? 102
                       : (code == 4) ? 134
                       : (code == 5) ? 166
                       : (code == 6) ? 198
                       : 262;
    const float half_bias = (code == 3) ? 3.5f
                          : (code == 4) ? 7.5f
                          : (code == 5) ? 15.5f
                          : (code == 6) ? 31.5f
                          : 0.0f;

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (code != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        const bool al = ((reinterpret_cast<uintptr_t>(blk + 6) & 2u) == 0u);
        if (code == 4) {
            if (al) load_sk_sb_weights_aligned<4, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<4, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 5) {
            if (al) load_sk_sb_weights_aligned<5, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<5, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 6) {
            if (al) load_sk_sb_weights_aligned<6, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<6, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 3) {
            load_sk_sb_weights_aligned<3, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            if (al) load_sk_sb_weights_aligned<8, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<8, false>(blk + 6, lane, w_lo, w_hi);
        }

        const int b = s * 4 + g;
        const int x_off = b * 16 + l * 2;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const int x_row = INDIRECT
                    ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                    : (m + (int)tok_lo);
                const size_t x_idx = (size_t)x_row * k4_stride + x_off;
                const size_t d_idx = (size_t)x_row * nb + b;
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(qs1 + x_idx));
                int isum = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
                float term = __ldg(d1 + d_idx) * (float)isum;
                if (hi) {
                    const int2 x2 = __ldg(reinterpret_cast<const int2*>(qs2 + x_idx));
                    int isum2 = dp4a_s32(w_lo, x2.x, dp4a_s32(w_hi, x2.y, 0));
                    term = fmaf(__ldg(d2 + d_idx), (float)isum2, term);
                }
                acc[m] = fmaf(eff, term, acc[m]);
                if (code != 8) {
                    float st = __ldg(s1 + d_idx);
                    if (hi) st += __ldg(s2 + d_idx);
                    acc[m] = fmaf(sb_neg, st, acc[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

template <bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch(
    int code,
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
    int hi,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (M == 1 && hi) {
        if (code == 4) {
            sk_gemv_row_warp_core<4, 1, 1, true, INDIRECT>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (code == 5) {
            sk_gemv_row_warp_core<5, 1, 1, true, INDIRECT>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (code == 6) {
            sk_gemv_row_warp_core<6, 1, 1, true, INDIRECT>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (code == 3) {
            sk_gemv_row_warp_core<3, 1, 1, true, INDIRECT>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, tok_lo, tok_hi);
        } else {
            sk_gemv_row_warp_core<8, 1, 1, true, INDIRECT>(W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, row, tok_lo, tok_hi);
        }
    } else if (M == 1) {
        sk_moe_dyn_core<1, 1, INDIRECT>(code, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 1, hi, row, tok_lo, tok_hi);
    } else if (M == 2) {
        sk_moe_dyn_core<2, 2, INDIRECT>(code, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, 2, hi, row, tok_lo, tok_hi);
    } else if (M <= 4) {
        sk_moe_dyn_core<0, 4, INDIRECT>(code, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi, row, tok_lo, tok_hi);
    } else {
        sk_moe_dyn_core<0, 8, INDIRECT>(code, W, qs1, d1, s1, qs2, d2, s2, Y, N, K, M, hi, row, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_gu(
    const GpuMoeTask* __restrict__ tasks,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const float* __restrict__ s1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    const float* __restrict__ s2,
    float* __restrict__ y_gu,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (ti >= n_tasks || row >= 2 * D) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_gu);
    float* Y = y_gu + (size_t)t.p_off * (2 * D);
    sk_moe_dispatch<true>(t.gu_code, W, qs1, d1, s1, qs2, d2, s2, Y, 2 * D, D, t.mg, hi, row, t.tok_lo, t.tok_hi);
}

extern "C" __global__ __launch_bounds__(32) void k_moe_batched_swiglu_q8(
    const float* __restrict__ y_gu,
    const int32_t* __restrict__ pair_task_idx,
    const GpuMoeTask* __restrict__ tasks,
    int32_t* __restrict__ qs1,
    float* __restrict__ d1,
    float* __restrict__ s1,
    int32_t* __restrict__ qs2,
    float* __restrict__ d2,
    float* __restrict__ s2,
    int D,
    int total_pairs,
    float limit,
    int hi
) {
    const int b = (int)blockIdx.x;
    const int p = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (p >= total_pairs || b * 64 >= D) return;

    const int ti = pair_task_idx[p];
    const uint16_t* sq = reinterpret_cast<const uint16_t*>(tasks[ti].sq_fp16);
    const float* g_row = y_gu + (size_t)p * (2 * D) + b * 64;
    const float* u_row = g_row + D;

    const float2 gv = __ldg(reinterpret_cast<const float2*>(g_row) + lane);
    const float2 uv = __ldg(reinterpret_cast<const float2*>(u_row) + lane);
    const uint32_t sq2 = __ldg(reinterpret_cast<const uint32_t*>(sq + b * 64) + lane);
    const float sq0 = fp16_bits_to_f32((uint16_t)(sq2 & 0xFFFFu));
    const float sq1 = fp16_bits_to_f32((uint16_t)(sq2 >> 16));

    float si0 = fminf(__fdiv_rn(gv.x, 1.0f + expf_poly_cpu(-gv.x)), limit);
    float si1 = fminf(__fdiv_rn(gv.y, 1.0f + expf_poly_cpu(-gv.y)), limit);
    float uc0 = fmaxf(-limit, fminf(limit, uv.x));
    float uc1 = fmaxf(-limit, fminf(limit, uv.y));
    float v0 = __fdiv_rn(si0 * uc0, sq0);
    float v1 = __fdiv_rn(si1 * uc1, sq1);

    const int nb = D >> 6;
    const size_t qoff = (size_t)p * (D >> 2) + b * 16;
    const size_t doff = (size_t)p * nb + b;
    quantize_q8_1_warp(
        v0,
        v1,
        qs1 + qoff,
        d1 + doff,
        s1 + doff,
        qs2 + qoff,
        d2 + doff,
        s2 + doff,
        lane,
        hi
    );
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_dn(
    const GpuMoeTask* __restrict__ tasks,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const float* __restrict__ s1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    const float* __restrict__ s2,
    float* __restrict__ y_pairs,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (ti >= n_tasks || row >= D) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_dn);
    float* Y = y_pairs + (size_t)t.p_off * D;
    sk_moe_dispatch<false>(t.dn_code, W, qs1, d1, s1, qs2, d2, s2, Y, D, D, t.mg, hi, row, (uint32_t)t.p_off, 0u);
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void q8row_gemv_spec(
    const int32_t* __restrict__ q_base4,
    const int32_t* __restrict__ qs1,
    const float* __restrict__ d1,
    const int32_t* __restrict__ qs2,
    const float* __restrict__ d2,
    float* __restrict__ Y,
    float sc_w,
    int N,
    int k4,
    int nb,
    int M,
    int row
) {
    const int lane = threadIdx.x & 31;
    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int k4_idx = lane; k4_idx < k4; k4_idx += 32) {
        int w4 = __ldg(q_base4 + k4_idx);
        int b = k4_idx >> 4;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                int x4 = __ldg(qs1 + (size_t)m * k4 + k4_idx);
                int p = dp4a_s32(w4, x4, 0);
                float t = __ldg(d1 + (size_t)m * nb + b) * (float)p;
                if (HI) {
                    int x4b = __ldg(qs2 + (size_t)m * k4 + k4_idx);
                    int p2 = dp4a_s32(w4, x4b, 0);
                    t = fmaf(__ldg(d2 + (size_t)m * nb + b), (float)p2, t);
                }
                acc[m] += t;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_q8row_dp4a(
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
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* scales = reinterpret_cast<const float*>(W);
    const int32_t* q_base4 = reinterpret_cast<const int32_t*>(W + (size_t)N * 4 + (size_t)row * K);
    const float sc_w = __ldg(scales + row);
    const int k4 = K >> 2;
    const int nb = K >> 6;

    if (hi) {
        if (M == 1) {
            q8row_gemv_spec<1, 1, true>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_spec<4, 4, true>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_spec<8, 8, true>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_spec<0, 4, true>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, M, row);
        } else {
            q8row_gemv_spec<0, 8, true>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, M, row);
        }
    } else {
        if (M == 1) {
            q8row_gemv_spec<1, 1, false>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_spec<4, 4, false>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_spec<8, 8, false>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_spec<0, 4, false>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, M, row);
        } else {
            q8row_gemv_spec<0, 8, false>(q_base4, qs1, d1, qs2, d2, Y, sc_w, N, k4, nb, M, row);
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void f32_row_gemv_spec(
    const float* __restrict__ wr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    const int lane = threadIdx.x & 31;
    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if ((K & 3) == 0) {
        const int k4 = K >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int i = lane; i < k4; i += 32) {
            const float4 w = __ldg(wr4 + i);
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float4 x = __ldg(reinterpret_cast<const float4*>(X + (size_t)m * K) + i);
                    acc[m] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float w = __ldg(wr + k);
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    acc[m] += w * __ldg(X + (size_t)m * K + k);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_f32_row(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M
) {
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* wr = W + (size_t)row * K;
    if (M == 1) {
        f32_row_gemv_spec<1, 1>(wr, X, Y, N, K, 1, row);
    } else if (M == 4) {
        f32_row_gemv_spec<4, 4>(wr, X, Y, N, K, 4, row);
    } else if (M == 8) {
        f32_row_gemv_spec<8, 8>(wr, X, Y, N, K, 8, row);
    } else if (M == 5) {
        f32_row_gemv_spec<5, 5>(wr, X, Y, N, K, 5, row);
    } else if (M <= 4) {
        f32_row_gemv_spec<0, 4>(wr, X, Y, N, K, M, row);
    } else {
        f32_row_gemv_spec<0, 8>(wr, X, Y, N, K, M, row);
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void f32_row_gemv_4w_spec(
    float sh[4][8],
    const float* __restrict__ wr,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k4 = K >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

#pragma unroll 1
    for (int i = tid; i < k4; i += 128) {
        const float4 w = __ldg(wr4 + i);
        const float4* xi = x4 + i;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const float4 x = __ldg(xi + (size_t)m * k4);
                acc[m] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                sh[warp][m] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M_CAP) {
        if (M_EXACT > 0 || lane < M) {
            Y[(size_t)lane * N + row] = sh[0][lane] + sh[1][lane] + sh[2][lane] + sh[3][lane];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_f32_row_4w(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M
) {
    __shared__ float sh[4][8];
    const int row = (int)blockIdx.x;
    if (row >= N) return;

    const float* wr = W + (size_t)row * K;
    if (M == 1) {
        f32_row_gemv_4w_spec<1, 1>(sh, wr, X, Y, N, K, 1, row);
    } else if (M == 4) {
        f32_row_gemv_4w_spec<4, 4>(sh, wr, X, Y, N, K, 4, row);
    } else if (M == 8) {
        f32_row_gemv_4w_spec<8, 8>(sh, wr, X, Y, N, K, 8, row);
    } else if (M == 5) {
        f32_row_gemv_4w_spec<5, 5>(sh, wr, X, Y, N, K, 5, row);
    } else if (M == 2) {
        f32_row_gemv_4w_spec<2, 2>(sh, wr, X, Y, N, K, 2, row);
    } else if (M == 3) {
        f32_row_gemv_4w_spec<3, 3>(sh, wr, X, Y, N, K, 3, row);
    } else {
        f32_row_gemv_4w_spec<0, 8>(sh, wr, X, Y, N, K, M, row);
    }
}

__device__ __forceinline__ void quantize_q8_1_warp_p(
    float v0,
    float v1,
    int4* __restrict__ q12_row,
    float4* __restrict__ ds4_ptr,
    int lane,
    int hi
) {
    float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = warp_reduce_sum_i32(q0 + q1);

    int pair1_lo = (q0 & 0xFF) | ((q1 & 0xFF) << 8);
    int pair1_hi = __shfl_down_sync(0xFFFFFFFFu, pair1_lo, 1);
    int w1_0 = pair1_lo | (pair1_hi << 16);
    int w1_1 = __shfl_down_sync(0xFFFFFFFFu, w1_0, 2);

    float s1 = d * (float)qsum;
    int w2_0 = 0;
    int w2_1 = 0;
    float dr = 0.0f;
    float s_tot = s1;

    if (hi) {
        float r0 = v0 - d * (float)q0;
        float r1 = v1 - d * (float)q1;
        float rmax = warp_reduce_max(fmaxf(fabsf(r0), fabsf(r1)));
        dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = warp_reduce_sum_i32(rq0 + rq1);
        int pair2_lo = (rq0 & 0xFF) | ((rq1 & 0xFF) << 8);
        int pair2_hi = __shfl_down_sync(0xFFFFFFFFu, pair2_lo, 1);
        w2_0 = pair2_lo | (pair2_hi << 16);
        w2_1 = __shfl_down_sync(0xFFFFFFFFu, w2_0, 2);
        s_tot = s1 + dr * (float)rsum;
    }

    if ((lane & 3) == 0) {
        q12_row[lane >> 2] = make_int4(w1_0, w1_1, w2_0, w2_1);
    }
    if (lane == 0) {
        *ds4_ptr = make_float4(d, dr, s_tot, 0.0f);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_quantize_q8_1_g64_p(
    const float* __restrict__ X,
    int4* __restrict__ q12,
    float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int m = (int)blockIdx.y;
    if (m >= M || b * 64 >= K) return;

    const int nb = K >> 6;
    const float* xb = X + (size_t)m * K + b * 64;
    const float2 v = __ldg(reinterpret_cast<const float2*>(xb) + lane);
    const size_t qoff = (size_t)m * (K >> 3) + b * 8;
    const size_t doff = (size_t)m * nb + b;

    quantize_q8_1_warp_p(v.x, v.y, q12 + qoff, ds4 + doff, lane, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_weights_p(
    int w_lo,
    int w_hi,
    float eff,
    float sb_neg,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll 4
    for (int m = 0; m < n_m; ++m) {
        const int x_row = INDIRECT
            ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
            : (m + (int)tok_lo);
        const size_t d_idx = (size_t)x_row * nb + b;
        const float4 ds = __ldg(ds4 + d_idx);
        if (CODE != 8) {
            acc[m] = fmaf(sb_neg, ds.z, acc[m]);
        }
        const size_t x_idx = (size_t)x_row * k8_stride + x_off;
        float term;
        if (HI) {
            const int4 x12 = __ldg(q12 + x_idx);
            int isum1 = dp4a_s32(w_lo, x12.x, dp4a_s32(w_hi, x12.y, 0));
            int isum2 = dp4a_s32(w_lo, x12.z, dp4a_s32(w_hi, x12.w, 0));
            term = fmaf(ds.y, (float)isum2, ds.x * (float)isum1);
        } else {
            const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
            int isum1 = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
            term = ds.x * (float)isum1;
        }
        acc[m] = fmaf(eff, term, acc[m]);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool ALIGNED, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_accum_sb_p(
    const uint8_t* __restrict__ blk,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc[M_CAP],
    int s,
    int g,
    int l,
    int lane,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

    int w_lo, w_hi;
    load_sk_sb_weights_aligned<CODE, ALIGNED>(blk + 6, lane, w_lo, w_hi);
    sk_gemv_accum_weights_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
        w_lo, w_hi, eff, sb_neg,
        q12, ds4, acc,
        s, g, l, nb, k8_stride, M, tok_lo, tok_hi
    );
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_gemv_row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    const int start_unaligned = ((reinterpret_cast<uintptr_t>(row_ptr + 6) & 2u) != 0u) ? 1 : 0;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (CODE != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        if (CODE == 3 || (((s ^ start_unaligned) & 1) == 0)) {
            load_sk_sb_weights_aligned<CODE, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            load_sk_sb_weights_aligned<CODE, false>(blk + 6, lane, w_lo, w_hi);
        }
        sk_gemv_accum_weights_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
            w_lo, w_hi, eff, sb_neg,
            q12, ds4, acc,
            s, g, l, nb, k8_stride, M, tok_lo, tok_hi
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    if (M == 1) {
        sk_gemv_row_warp_core_p<CODE, 1, 1, HI, false>(W, q12, ds4, Y, N, K, 1, row, 0u, 0u);
    } else if (M == 4) {
        sk_gemv_row_warp_core_p<CODE, 4, 4, HI, false>(W, q12, ds4, Y, N, K, 4, row, 0u, 0u);
    } else if (M == 8) {
        sk_gemv_row_warp_core_p<CODE, 8, 8, HI, false>(W, q12, ds4, Y, N, K, 8, row, 0u, 0u);
    } else if (M == 5) {
        sk_gemv_row_warp_core_p<CODE, 5, 5, HI, false>(W, q12, ds4, Y, N, K, 5, row, 0u, 0u);
    } else if (M == 2) {
        sk_gemv_row_warp_core_p<CODE, 2, 2, HI, false>(W, q12, ds4, Y, N, K, 2, row, 0u, 0u);
    } else if (M == 3) {
        sk_gemv_row_warp_core_p<CODE, 3, 3, HI, false>(W, q12, ds4, Y, N, K, 3, row, 0u, 0u);
    } else {
        sk_gemv_row_warp_core_p<CODE, 0, 8, HI, false>(W, q12, ds4, Y, N, K, M, row, 0u, 0u);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_row_warp_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row);
    } else {
        sk_gemv_row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_p_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_core_p(
    float sh[4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if (CODE == 3 || (reinterpret_cast<uintptr_t>(row_ptr + (size_t)warp * sb_bytes + 6) & 2u) == 0u) {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb_p<CODE, M_EXACT, M_CAP, HI, true, false>(
                row_ptr + (size_t)s * sb_bytes,
                q12, ds4, acc,
                s, g, l, lane, nb, k8_stride, M, half_bias, 0u, 0u
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            sk_gemv_accum_sb_p<CODE, M_EXACT, M_CAP, HI, false, false>(
                row_ptr + (size_t)s * sb_bytes,
                q12, ds4, acc,
                s, g, l, lane, nb, k8_stride, M, half_bias, 0u, 0u
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                sh[warp][m] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M_CAP) {
        if (M_EXACT > 0 || lane < M) {
            Y[(size_t)lane * N + row] = sh[0][lane] + sh[1][lane] + sh[2][lane] + sh[3][lane];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_row_4w_dispatch_m_p(
    float sh[4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row
) {
    if (M == 1) {
        sk_gemv_row_4w_core_p<CODE, 1, 1, HI>(sh, W, q12, ds4, Y, N, K, 1, row);
    } else if (M == 4) {
        sk_gemv_row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row);
    } else if (M == 8) {
        sk_gemv_row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row);
    } else if (M == 5) {
        sk_gemv_row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row);
    } else if (M == 2) {
        sk_gemv_row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row);
    } else if (M == 3) {
        sk_gemv_row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row);
    } else {
        sk_gemv_row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_row_4w_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][8];
    const int row = (int)blockIdx.x;
    if (row >= N) return;

    if (hi) {
        sk_gemv_row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row);
    } else {
        sk_gemv_row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s3k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s4k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s5k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s6k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_s8k_p_4w_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void q8row_gemv_p_spec(
    const int32_t* __restrict__ q_base4,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    float sc_w,
    int N,
    int k8,
    int nb,
    int M,
    int row
) {
    const int lane = threadIdx.x & 31;
    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int k8_idx = lane; k8_idx < k8; k8_idx += 32) {
        int w0 = __ldg(q_base4 + k8_idx * 2);
        int w1 = __ldg(q_base4 + k8_idx * 2 + 1);
        int b = k8_idx >> 3;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
                if (HI) {
                    const int4 x12 = __ldg(q12 + (size_t)m * k8 + k8_idx);
                    int p1 = dp4a_s32(w0, x12.x, dp4a_s32(w1, x12.y, 0));
                    int p2 = dp4a_s32(w0, x12.z, dp4a_s32(w1, x12.w, 0));
                    acc[m] += fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + (size_t)m * k8 + k8_idx));
                    int p1 = dp4a_s32(w0, x1.x, dp4a_s32(w1, x1.y, 0));
                    acc[m] += ds.x * (float)p1;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

extern "C" __global__ __launch_bounds__(128, 8) void k_gemv_q8row_p_dp4a(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* scales = reinterpret_cast<const float*>(W);
    const int32_t* q_base4 = reinterpret_cast<const int32_t*>(W + (size_t)N * 4 + (size_t)row * K);
    const float sc_w = __ldg(scales + row);
    const int k8 = K >> 3;
    const int nb = K >> 6;

    if (hi) {
        if (M == 1) {
            q8row_gemv_p_spec<1, 1, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_p_spec<4, 4, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_p_spec<8, 8, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_p_spec<0, 4, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        } else {
            q8row_gemv_p_spec<0, 8, true>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        }
    } else {
        if (M == 1) {
            q8row_gemv_p_spec<1, 1, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 1, row);
        } else if (M == 4) {
            q8row_gemv_p_spec<4, 4, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 4, row);
        } else if (M == 8) {
            q8row_gemv_p_spec<8, 8, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, 8, row);
        } else if (M <= 4) {
            q8row_gemv_p_spec<0, 4, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        } else {
            q8row_gemv_p_spec<0, 8, false>(q_base4, q12, ds4, Y, sc_w, N, k8, nb, M, row);
        }
    }
}

template <int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dyn_core_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb_bytes = (code == 3) ? 102
                       : (code == 4) ? 134
                       : (code == 5) ? 166
                       : (code == 6) ? 198
                       : 262;
    const float half_bias = (code == 3) ? 3.5f
                          : (code == 4) ? 7.5f
                          : (code == 5) ? 15.5f
                          : (code == 6) ? 31.5f
                          : 0.0f;

    const uint8_t* row_ptr = W + (size_t)row * n_sb * sb_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    const int start_unaligned = ((reinterpret_cast<uintptr_t>(row_ptr + 6) & 2u) != 0u) ? 1 : 0;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (size_t)s * sb_bytes;
        uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        float sb_neg = (code != 8 && l == 0) ? (-eff * half_bias) : 0.0f;

        int w_lo, w_hi;
        const bool al = (((s ^ start_unaligned) & 1) == 0);
        if (code == 4) {
            if (al) load_sk_sb_weights_aligned<4, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<4, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 5) {
            if (al) load_sk_sb_weights_aligned<5, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<5, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 6) {
            if (al) load_sk_sb_weights_aligned<6, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<6, false>(blk + 6, lane, w_lo, w_hi);
        } else if (code == 3) {
            load_sk_sb_weights_aligned<3, true>(blk + 6, lane, w_lo, w_hi);
        } else {
            if (al) load_sk_sb_weights_aligned<8, true>(blk + 6, lane, w_lo, w_hi);
            else load_sk_sb_weights_aligned<8, false>(blk + 6, lane, w_lo, w_hi);
        }

        const int b = s * 4 + g;
        const int x_off = b * 8 + l;
        const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll 1
        for (int m = 0; m < n_m; ++m) {
            const int x_row = INDIRECT
                ? (int)((((m < 4) ? tok_lo : tok_hi) >> ((m & 3) * 8)) & 0xFFu)
                : (m + (int)tok_lo);
            const size_t d_idx = (size_t)x_row * nb + b;
            const float4 ds = __ldg(ds4 + d_idx);
            if (code != 8) {
                acc[m] = fmaf(sb_neg, ds.z, acc[m]);
            }
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            float term;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int isum1 = dp4a_s32(w_lo, x12.x, dp4a_s32(w_hi, x12.y, 0));
                int isum2 = dp4a_s32(w_lo, x12.z, dp4a_s32(w_hi, x12.w, 0));
                term = fmaf(ds.y, (float)isum2, ds.x * (float)isum1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                int isum1 = dp4a_s32(w_lo, x1.x, dp4a_s32(w_hi, x1.y, 0));
                term = ds.x * (float)isum1;
            }
            acc[m] = fmaf(eff, term, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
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
}

template <int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch_code_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (code == 4) {
        sk_gemv_row_warp_core_p<4, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 5) {
        sk_gemv_row_warp_core_p<5, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 6) {
        sk_gemv_row_warp_core_p<6, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 3) {
        sk_gemv_row_warp_core_p<3, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_gemv_row_warp_core_p<8, M_EXACT, M_CAP, HI, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    }
}

template <bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch_p(
    int code,
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi,
    int row,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (hi) {
        if (M == 1) {
            sk_moe_dispatch_code_p<1, 1, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (M == 2) {
            sk_moe_dispatch_code_p<2, 2, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 2, row, tok_lo, tok_hi);
        } else if (M == 3) {
            sk_moe_dispatch_code_p<3, 3, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 3, row, tok_lo, tok_hi);
        } else if (M == 4) {
            sk_moe_dispatch_code_p<4, 4, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 4, row, tok_lo, tok_hi);
        } else if (M == 8) {
            sk_moe_dispatch_code_p<8, 8, true, INDIRECT>(code, W, q12, ds4, Y, N, K, 8, row, tok_lo, tok_hi);
        } else {
            sk_moe_dispatch_code_p<0, 8, true, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
        }
    } else if (M == 1) {
        sk_moe_dispatch_code_p<1, 1, false, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
    } else if (M <= 4) {
        sk_moe_dispatch_code_p<0, 4, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_moe_dispatch_code_p<0, 8, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_moe_batched_gu_p(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ y_gu,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (ti >= n_tasks || row >= 2 * D) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_gu);
    float* Y = y_gu + (size_t)t.p_off * (2 * D);
    sk_moe_dispatch_p<true>(t.gu_code, W, q12, ds4, Y, 2 * D, D, t.mg, hi, row, t.tok_lo, t.tok_hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_swiglu_q8_p(
    const float* __restrict__ y_gu,
    const int32_t* __restrict__ pair_task_idx,
    const GpuMoeTask* __restrict__ tasks,
    int4* __restrict__ q12,
    float4* __restrict__ ds4,
    int D,
    int total_pairs,
    float limit,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int p = (int)blockIdx.y;
    if (p >= total_pairs || b * 64 >= D) return;

    const int ti = pair_task_idx[p];
    const uint16_t* sq = reinterpret_cast<const uint16_t*>(tasks[ti].sq_fp16);
    const float* g_row = y_gu + (size_t)p * (2 * D) + b * 64;
    const float* u_row = g_row + D;

    const float2 gv = __ldg(reinterpret_cast<const float2*>(g_row) + lane);
    const float2 uv = __ldg(reinterpret_cast<const float2*>(u_row) + lane);
    const uint32_t sq2 = __ldg(reinterpret_cast<const uint32_t*>(sq + b * 64) + lane);
    const float sq0 = fp16_bits_to_f32((uint16_t)(sq2 & 0xFFFFu));
    const float sq1 = fp16_bits_to_f32((uint16_t)(sq2 >> 16));

    float si0 = fminf(__fdiv_rn(gv.x, 1.0f + expf_poly_cpu(-gv.x)), limit);
    float si1 = fminf(__fdiv_rn(gv.y, 1.0f + expf_poly_cpu(-gv.y)), limit);
    float uc0 = fmaxf(-limit, fminf(limit, uv.x));
    float uc1 = fmaxf(-limit, fminf(limit, uv.y));
    float v0 = __fdiv_rn(si0 * uc0, sq0);
    float v1 = __fdiv_rn(si1 * uc1, sq1);

    const int nb = D >> 6;
    const size_t qoff = (size_t)p * (D >> 3) + b * 8;
    const size_t doff = (size_t)p * nb + b;
    quantize_q8_1_warp_p(v0, v1, q12 + qoff, ds4 + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_dn_p(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ y_pairs,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 4 + warp;
    if (ti >= n_tasks || row >= D) return;
    const GpuMoeTask t = tasks[ti];
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_dn);
    float* Y = y_pairs + (size_t)t.p_off * D;
    sk_moe_dispatch_p<false>(t.dn_code, W, q12, ds4, Y, D, D, t.mg, hi, row, (uint32_t)t.p_off, 0u);
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void f32_row_gemv_4w_r2_spec(
    float sh[4][2][8],
    const float* __restrict__ wr0,
    const float* __restrict__ wr1,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k4 = K >> 2;
    const float4* w0_4 = reinterpret_cast<const float4*>(wr0);
    const float4* w1_4 = reinterpret_cast<const float4*>(wr1);
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

#pragma unroll 1
    for (int i = tid; i < k4; i += 128) {
        const float4 w0 = __ldg(w0_4 + i);
        const float4 w1 = __ldg(w1_4 + i);
        const float4* xi = x4 + i;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                const float4 x = __ldg(xi + (size_t)m * k4);
                acc0[m] += w0.x * x.x + w0.y * x.y + w0.z * x.z + w0.w * x.w;
                acc1[m] += w1.x * x.x + w1.y * x.y + w1.z * x.z + w1.w * x.w;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_f32_row_4w_r2(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int M
) {
    __shared__ float sh[4][2][8];
    const int row0 = (int)blockIdx.x * 2;
    if (row0 + 1 >= N) return;

    const float* wr0 = W + (size_t)row0 * K;
    const float* wr1 = wr0 + K;
    if (M == 4) {
        f32_row_gemv_4w_r2_spec<4, 4>(sh, wr0, wr1, X, Y, N, K, 4, row0);
    } else if (M == 8) {
        f32_row_gemv_4w_r2_spec<8, 8>(sh, wr0, wr1, X, Y, N, K, 8, row0);
    } else if (M == 2) {
        f32_row_gemv_4w_r2_spec<2, 2>(sh, wr0, wr1, X, Y, N, K, 2, row0);
    } else if (M == 3) {
        f32_row_gemv_4w_r2_spec<3, 3>(sh, wr0, wr1, X, Y, N, K, 3, row0);
    } else if (M == 5) {
        f32_row_gemv_4w_r2_spec<5, 5>(sh, wr0, wr1, X, Y, N, K, 5, row0);
    } else if (M <= 4) {
        f32_row_gemv_4w_r2_spec<0, 4>(sh, wr0, wr1, X, Y, N, K, M, row0);
    } else {
        f32_row_gemv_4w_r2_spec<0, 8>(sh, wr0, wr1, X, Y, N, K, M, row0);
    }
}

template <int CODE, bool ALIGNED>
__device__ __forceinline__ void sk_load_row_sb_aligned(
    const uint8_t* __restrict__ blk,
    int g,
    int lane,
    int &w_lo,
    int &w_hi,
    float &eff
) {
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    load_sk_sb_weights_aligned<CODE, ALIGNED>(blk + 6, lane, w_lo, w_hi);
}

template <int CODE>
__device__ __forceinline__ void sk_load_row_sb_dyn(
    const uint8_t* __restrict__ blk,
    int g,
    int lane,
    bool aligned,
    int &w_lo,
    int &w_hi,
    float &eff
) {
    if (CODE == 3 || aligned) {
        sk_load_row_sb_aligned<CODE, true>(blk, g, lane, w_lo, w_hi, eff);
    } else {
        sk_load_row_sb_aligned<CODE, false>(blk, g, lane, w_lo, w_hi, eff);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_accum_2row_p(
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            if (CODE != 8 && l == 0) {
                acc0[m] = fmaf(-eff0 * half_bias, ds.z, acc0[m]);
                acc1[m] = fmaf(-eff1 * half_bias, ds.z, acc1[m]);
            }
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            float t0, t1;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int a1 = dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0));
                int a2 = dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0));
                t0 = fmaf(ds.y, (float)a2, ds.x * (float)a1);
                int b1 = dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0));
                int b2 = dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0));
                t1 = fmaf(ds.y, (float)b2, ds.x * (float)b1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                int a1 = dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                t0 = ds.x * (float)a1;
                int b1 = dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                t1 = ds.x * (float)b1;
            }
            acc0[m] = fmaf(eff0, t0, acc0[m]);
            acc1[m] = fmaf(eff1, t1, acc1[m]);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_accum_4row_p(
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
    int w2_lo,
    int w2_hi,
    float eff2,
    int w3_lo,
    int w3_hi,
    float eff3,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    float acc2[M_CAP],
    float acc3[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            if (CODE != 8 && l == 0) {
                acc0[m] = fmaf(-eff0 * half_bias, ds.z, acc0[m]);
                acc1[m] = fmaf(-eff1 * half_bias, ds.z, acc1[m]);
                acc2[m] = fmaf(-eff2 * half_bias, ds.z, acc2[m]);
                acc3[m] = fmaf(-eff3 * half_bias, ds.z, acc3[m]);
            }
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            float t0, t1, t2, t3;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                int a1 = dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0));
                int a2 = dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0));
                t0 = fmaf(ds.y, (float)a2, ds.x * (float)a1);
                int b1 = dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0));
                int b2 = dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0));
                t1 = fmaf(ds.y, (float)b2, ds.x * (float)b1);
                int c1 = dp4a_s32(w2_lo, x12.x, dp4a_s32(w2_hi, x12.y, 0));
                int c2 = dp4a_s32(w2_lo, x12.z, dp4a_s32(w2_hi, x12.w, 0));
                t2 = fmaf(ds.y, (float)c2, ds.x * (float)c1);
                int d1 = dp4a_s32(w3_lo, x12.x, dp4a_s32(w3_hi, x12.y, 0));
                int d2 = dp4a_s32(w3_lo, x12.z, dp4a_s32(w3_hi, x12.w, 0));
                t3 = fmaf(ds.y, (float)d2, ds.x * (float)d1);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                t0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                t1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                t2 = ds.x * (float)dp4a_s32(w2_lo, x1.x, dp4a_s32(w2_hi, x1.y, 0));
                t3 = ds.x * (float)dp4a_s32(w3_lo, x1.x, dp4a_s32(w3_hi, x1.y, 0));
            }
            acc0[m] = fmaf(eff0, t0, acc0[m]);
            acc1[m] = fmaf(eff1, t1, acc1[m]);
            acc2[m] = fmaf(eff2, t2, acc2[m]);
            acc3[m] = fmaf(eff3, t3, acc3[m]);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_2row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int start_unaligned0 = ((reinterpret_cast<uintptr_t>(rp0 + 6) & 2u) != 0u) ? 1 : 0;
    const bool same_parity = ((row_bytes & 2u) == 0u);
    for (int s = 0; s < n_sb; ++s) {
        const size_t soff = (size_t)s * sb_bytes;
        const bool al0 = (((s ^ start_unaligned0) & 1) == 0);
        const bool al1 = same_parity ? al0 : !al0;
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
        sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
        sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + row0] = v0;
                Y[(size_t)m * N + row0 + 1] = v1;
            }
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_2row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 1) {
        sk_gemv_2row_warp_core_p<CODE, 1, 1, HI>(W, q12, ds4, Y, N, K, 1, row0);
    } else if (M == 4) {
        sk_gemv_2row_warp_core_p<CODE, 4, 4, HI>(W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_2row_warp_core_p<CODE, 8, 8, HI>(W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 5) {
        sk_gemv_2row_warp_core_p<CODE, 5, 5, HI>(W, q12, ds4, Y, N, K, 5, row0);
    } else if (M == 2) {
        sk_gemv_2row_warp_core_p<CODE, 2, 2, HI>(W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_2row_warp_core_p<CODE, 3, 3, HI>(W, q12, ds4, Y, N, K, 3, row0);
    } else {
        sk_gemv_2row_warp_core_p<CODE, 0, 8, HI>(W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_2row_warp_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row0 = ((int)blockIdx.x * 4 + warp) * 2;
    if (row0 + 1 >= N) return;

    if (hi) {
        sk_gemv_2row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_2row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s3k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s4k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s5k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s6k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s8k_p_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_4row_warp_core_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const uint8_t* rp2 = rp1 + row_bytes;
    const uint8_t* rp3 = rp2 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
    float acc2[M_CAP];
    float acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    const int start_unaligned0 = ((reinterpret_cast<uintptr_t>(rp0 + 6) & 2u) != 0u) ? 1 : 0;
    const bool same_parity = ((row_bytes & 2u) == 0u);
    for (int s = 0; s < n_sb; ++s) {
        const size_t soff = (size_t)s * sb_bytes;
        const bool al0 = (((s ^ start_unaligned0) & 1) == 0);
        const bool al1 = same_parity ? al0 : !al0;
        int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
        float eff0, eff1, eff2, eff3;
        sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
        sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
        sk_load_row_sb_dyn<CODE>(rp2 + soff, g, lane, al0, w2_lo, w2_hi, eff2);
        sk_load_row_sb_dyn<CODE>(rp3 + soff, g, lane, al1, w3_lo, w3_hi, eff3);
        sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
            w0_lo, w0_hi, eff0,
            w1_lo, w1_hi, eff1,
            w2_lo, w2_hi, eff2,
            w3_lo, w3_hi, eff3,
            q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            float v2 = acc2[m];
            float v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                float* ym = Y + (size_t)m * N + row0;
                ym[0] = v0;
                ym[1] = v1;
                ym[2] = v2;
                ym[3] = v3;
            }
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_4row_warp_dispatch_m_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 4) {
        sk_gemv_4row_warp_core_p<CODE, 4, 4, HI>(W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_4row_warp_core_p<CODE, 8, 8, HI>(W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 2) {
        sk_gemv_4row_warp_core_p<CODE, 2, 2, HI>(W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_4row_warp_core_p<CODE, 3, 3, HI>(W, q12, ds4, Y, N, K, 3, row0);
    } else if (M == 5) {
        sk_gemv_4row_warp_core_p<CODE, 5, 5, HI>(W, q12, ds4, Y, N, K, 5, row0);
    } else if (M <= 4) {
        sk_gemv_4row_warp_core_p<CODE, 0, 4, HI>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_warp_core_p<CODE, 0, 8, HI>(W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_4row_warp_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = threadIdx.x >> 5;
    const int row0 = ((int)blockIdx.x * 4 + warp) * 4;
    if (row0 + 3 >= N) return;

    if (hi) {
        sk_gemv_4row_warp_dispatch_m_p<CODE, true>(W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_warp_dispatch_m_p<CODE, false>(W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_p_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_warp_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_2row_4w_core_p(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const bool al0 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp0 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    const bool al1 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp1 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    if (al0 && al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_aligned<CODE, true>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, true>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else if (!al0 && !al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_aligned<CODE, false>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, false>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi;
            float eff0, eff1;
            sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
            sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
            sk_gemv_accum_2row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
                q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_2row_4w_dispatch_m_p(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 1) {
        sk_gemv_2row_4w_core_p<CODE, 1, 1, HI>(sh, W, q12, ds4, Y, N, K, 1, row0);
    } else if (M == 4) {
        sk_gemv_2row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_2row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 5) {
        sk_gemv_2row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row0);
    } else if (M == 2) {
        sk_gemv_2row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_2row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row0);
    } else {
        sk_gemv_2row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_2row_4w_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][2][8];
    const int row0 = (int)blockIdx.x * 2;
    if (row0 + 1 >= N) return;

    if (hi) {
        sk_gemv_2row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_2row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s3k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s4k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s5k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s6k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 6) void k_gemv_s8k_p_4w_r2_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_2row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_gemv_4row_4w_core_p(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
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
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const uint8_t* rp0 = W + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = rp0 + row_bytes;
    const uint8_t* rp2 = rp1 + row_bytes;
    const uint8_t* rp3 = rp2 + row_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP];
    float acc1[M_CAP];
    float acc2[M_CAP];
    float acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    const bool al0 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp0 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    const bool al1 = (CODE == 3)
        || ((reinterpret_cast<uintptr_t>(rp1 + (size_t)warp * sb_bytes + 6) & 2u) == 0u);
    if (al0 && al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_aligned<CODE, true>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, true>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_load_row_sb_aligned<CODE, true>(rp2 + soff, g, lane, w2_lo, w2_hi, eff2);
            sk_load_row_sb_aligned<CODE, true>(rp3 + soff, g, lane, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else if (!al0 && !al1) {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_aligned<CODE, false>(rp0 + soff, g, lane, w0_lo, w0_hi, eff0);
            sk_load_row_sb_aligned<CODE, false>(rp1 + soff, g, lane, w1_lo, w1_hi, eff1);
            sk_load_row_sb_aligned<CODE, false>(rp2 + soff, g, lane, w2_lo, w2_hi, eff2);
            sk_load_row_sb_aligned<CODE, false>(rp3 + soff, g, lane, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, M, half_bias
            );
        }
    } else {
        for (int s = warp; s < n_sb; s += 4) {
            const size_t soff = (size_t)s * sb_bytes;
            int w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
            float eff0, eff1, eff2, eff3;
            sk_load_row_sb_dyn<CODE>(rp0 + soff, g, lane, al0, w0_lo, w0_hi, eff0);
            sk_load_row_sb_dyn<CODE>(rp1 + soff, g, lane, al1, w1_lo, w1_hi, eff1);
            sk_load_row_sb_dyn<CODE>(rp2 + soff, g, lane, al0, w2_lo, w2_hi, eff2);
            sk_load_row_sb_dyn<CODE>(rp3 + soff, g, lane, al1, w3_lo, w3_hi, eff3);
            sk_gemv_accum_4row_p<CODE, M_EXACT, M_CAP, HI>(
                w0_lo, w0_hi, eff0,
                w1_lo, w1_hi, eff1,
                w2_lo, w2_hi, eff2,
                w3_lo, w3_hi, eff3,
                q12, ds4, acc0, acc1, acc2, acc3,
                s, g, l, nb, k8_stride, M, half_bias
            );
        }
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            float v2 = acc2[m];
            float v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, bool HI>
__device__ __forceinline__ void sk_gemv_4row_4w_dispatch_m_p(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int row0
) {
    if (M == 4) {
        sk_gemv_4row_4w_core_p<CODE, 4, 4, HI>(sh, W, q12, ds4, Y, N, K, 4, row0);
    } else if (M == 8) {
        sk_gemv_4row_4w_core_p<CODE, 8, 8, HI>(sh, W, q12, ds4, Y, N, K, 8, row0);
    } else if (M == 2) {
        sk_gemv_4row_4w_core_p<CODE, 2, 2, HI>(sh, W, q12, ds4, Y, N, K, 2, row0);
    } else if (M == 3) {
        sk_gemv_4row_4w_core_p<CODE, 3, 3, HI>(sh, W, q12, ds4, Y, N, K, 3, row0);
    } else if (M == 5) {
        sk_gemv_4row_4w_core_p<CODE, 5, 5, HI>(sh, W, q12, ds4, Y, N, K, 5, row0);
    } else if (M <= 4) {
        sk_gemv_4row_4w_core_p<CODE, 0, 4, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_4w_core_p<CODE, 0, 8, HI>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_gemv_4row_4w_p(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int row0 = (int)blockIdx.x * 4;
    if (row0 + 3 >= N) return;

    if (hi) {
        sk_gemv_4row_4w_dispatch_m_p<CODE, true>(sh, W, q12, ds4, Y, N, K, M, row0);
    } else {
        sk_gemv_4row_4w_dispatch_m_p<CODE, false>(sh, W, q12, ds4, Y, N, K, M, row0);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_p_4w_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<3>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_p_4w_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<4>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_p_4w_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<5>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_p_4w_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<6>(W, q12, ds4, Y, N, K, M, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_p_4w_r4_dp4a(
    const uint8_t* W, const int4* q12, const float4* ds4,
    float* Y, int N, int K, int M, int hi
) {
    sk_gemv_4row_4w_p<8>(W, q12, ds4, Y, N, K, M, hi);
}

__device__ __forceinline__ uint32_t load_u32_a2_any(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

__device__ __forceinline__ int sk_soa8_sb_bytes_dyn(int code) {
    return (code == 3) ? 816
         : (code == 4) ? 1072
         : (code == 5) ? 1328
         : (code == 6) ? 1584
         : 2096;
}

template <int CODE>
__device__ __forceinline__ void sk_repack_sb_soa8_q(
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (lane == 0) {
        const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
        const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
        reinterpret_cast<uint2*>(dst_sb)[q] = make_uint2(d01, d23);
    }
    if (lane < 4) {
        const uint32_t sc4 = (uint32_t)r0[2 + lane]
                           | ((uint32_t)r1[2 + lane] << 8)
                           | ((uint32_t)r2[2 + lane] << 16)
                           | ((uint32_t)r3[2 + lane] << 24);
        reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
    }
    const uint8_t* p0 = r0 + 6;
    const uint8_t* p1 = r1 + 6;
    const uint8_t* p2 = r2 + 6;
    const uint8_t* p3 = r3 + 6;
    if (CODE == 8) {
        const int off = lane * 8;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = make_uint4(
            load_u32_a2_any(p0 + off),
            load_u32_a2_any(p0 + off + 4),
            load_u32_a2_any(p1 + off),
            load_u32_a2_any(p1 + off + 4)
        );
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = make_uint4(
            load_u32_a2_any(p2 + off),
            load_u32_a2_any(p2 + off + 4),
            load_u32_a2_any(p3 + off),
            load_u32_a2_any(p3 + off + 4)
        );
    } else if (CODE == 3) {
        const int off = lane * 2;
        const uint32_t q01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p0 + off))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p1 + off)) << 16);
        const uint32_t q23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p2 + off))
                           | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p3 + off)) << 16);
        reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = make_uint2(q01, q23);
        const uint32_t hb4 = (uint32_t)p0[64 + lane]
                           | ((uint32_t)p1[64 + lane] << 8)
                           | ((uint32_t)p2[64 + lane] << 16)
                           | ((uint32_t)p3[64 + lane] << 24);
        reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
    } else {
        const int off = lane * 4;
        reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = make_uint4(
            load_u32_a2_any(p0 + off),
            load_u32_a2_any(p1 + off),
            load_u32_a2_any(p2 + off),
            load_u32_a2_any(p3 + off)
        );
        if (CODE == 5) {
            const uint32_t hb4 = (uint32_t)p0[128 + lane]
                               | ((uint32_t)p1[128 + lane] << 8)
                               | ((uint32_t)p2[128 + lane] << 16)
                               | ((uint32_t)p3[128 + lane] << 24);
            reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
        } else if (CODE == 6) {
            const int hoff = 128 + lane * 2;
            const uint32_t h01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p0 + hoff))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p1 + hoff)) << 16);
            const uint32_t h23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(p2 + hoff))
                               | ((uint32_t)(*reinterpret_cast<const uint16_t*>(p3 + hoff)) << 16);
            reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = make_uint2(h01, h23);
        }
    }
}

__device__ __forceinline__ void sk_repack_sb_soa8_q_dyn(
    int code_id,
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (code_id == 4) {
        sk_repack_sb_soa8_q<4>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 5) {
        sk_repack_sb_soa8_q<5>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 6) {
        sk_repack_sb_soa8_q<6>(r0, r1, r2, r3, dst_sb, q, lane);
    } else if (code_id == 3) {
        sk_repack_sb_soa8_q<3>(r0, r1, r2, r3, dst_sb, q, lane);
    } else {
        sk_repack_sb_soa8_q<8>(r0, r1, r2, r3, dst_sb, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_repack_sk_soa8_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const size_t tile_bytes = (size_t)8 * row_bytes;
    const uint8_t* s_tile = src + (size_t)tile * tile_bytes + (size_t)s * sb_bytes;
    const uint8_t* r0 = s_tile + (size_t)(q * 4 + 0) * row_bytes;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;
    uint8_t* dst_sb = dst + (size_t)tile * tile_bytes + (size_t)s * (size_t)(sb_bytes * 8);
    sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_repack_sk_soa8_inplace(
    uint8_t* __restrict__ W,
    int N,
    int K,
    int code_id
) {
    __shared__ uint4 s_tile[786];
    const int tile = (int)blockIdx.x;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || n_sb > 6) return;
    const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
    const size_t row_bytes = (size_t)n_sb * sb_bytes;
    const size_t tile_bytes = (size_t)8 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * tile_bytes;

    const int n_u4 = (int)(tile_bytes >> 4);
    uint4* g_u4 = reinterpret_cast<uint4*>(tile_ptr);
    for (int i = (int)threadIdx.x; i < n_u4; i += 128) {
        s_tile[i] = g_u4[i];
    }
    __syncthreads();

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* s_raw = reinterpret_cast<const uint8_t*>(s_tile);
    const int total_q = n_sb * 2;
    for (int sq = warp; sq < total_q; sq += 4) {
        const int s = sq >> 1;
        const int q = sq & 1;
        const uint8_t* sb_base = s_raw + (size_t)s * sb_bytes;
        const uint8_t* r0 = sb_base + (size_t)(q * 4 + 0) * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        uint8_t* dst_sb = tile_ptr + (size_t)s * (size_t)(sb_bytes * 8);
        sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
    }
}

__device__ __forceinline__ void unpack_nib4_to_w(uint32_t nib4, int& w_lo, int& w_hi) {
    const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
    const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
    w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
    w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
}

__device__ __forceinline__ void apply_s5k_hb(uint32_t hm, int& w_lo, int& w_hi) {
    w_lo |= (int)(((hm << 4) & 0x00000010u)
                | ((hm << 11) & 0x00001000u)
                | ((hm << 18) & 0x00100000u)
                | ((hm << 25) & 0x10000000u));
    w_hi |= (int)((hm & 0x00000010u)
                | ((hm << 7) & 0x00001000u)
                | ((hm << 14) & 0x00100000u)
                | ((hm << 21) & 0x10000000u));
}

__device__ __forceinline__ void apply_s6k_hi2(uint32_t hi2, int& w_lo, int& w_hi) {
    const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
    const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
    w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
    w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
}

__device__ __forceinline__ void unpack_s3k_to_w(uint32_t x, uint32_t hm, int& w_lo, int& w_hi) {
    const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
    const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
    uint32_t lo = __byte_perm(a, b, 0x6420u);
    uint32_t hi = __byte_perm(a, b, 0x7531u);
    lo |= ((hm << 2) & 0x00000004u)
        | ((hm << 9) & 0x00000400u)
        | ((hm << 16) & 0x00040000u)
        | ((hm << 23) & 0x04000000u);
    hi |= ((hm >> 2) & 0x00000004u)
        | ((hm << 5) & 0x00000400u)
        | ((hm << 12) & 0x00040000u)
        | ((hm << 19) & 0x04000000u);
    w_lo = (int)lo;
    w_hi = (int)hi;
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_load_4rows(
    const uint8_t* __restrict__ sb,
    int q,
    int g,
    int lane,
    int w_lo[4],
    int w_hi[4],
    float eff[4]
) {
    const uint2 dh4 = __ldg(reinterpret_cast<const uint2*>(sb) + q);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&dh4.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&dh4.y));
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 16 + q * 16) + g);
    eff[0] = d01.x * ((float)(sc4 & 0xFFu) * (1.0f / 255.0f));
    eff[1] = d01.y * ((float)((sc4 >> 8) & 0xFFu) * (1.0f / 255.0f));
    eff[2] = d23.x * ((float)((sc4 >> 16) & 0xFFu) * (1.0f / 255.0f));
    eff[3] = d23.y * ((float)(sc4 >> 24) * (1.0f / 255.0f));

    if (CODE == 8) {
        const uint4 u01 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2) * 512) + lane);
        const uint4 u23 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + 1) * 512) + lane);
        w_lo[0] = (int)u01.x; w_hi[0] = (int)u01.y;
        w_lo[1] = (int)u01.z; w_hi[1] = (int)u01.w;
        w_lo[2] = (int)u23.x; w_hi[2] = (int)u23.y;
        w_lo[3] = (int)u23.z; w_hi[3] = (int)u23.w;
    } else if (CODE == 3) {
        const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 256) + lane);
        const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 560 + q * 128) + lane);
        unpack_s3k_to_w(q4.x & 0xFFFFu, hb4 & 0xFFu, w_lo[0], w_hi[0]);
        unpack_s3k_to_w(q4.x >> 16, (hb4 >> 8) & 0xFFu, w_lo[1], w_hi[1]);
        unpack_s3k_to_w(q4.y & 0xFFFFu, (hb4 >> 16) & 0xFFu, w_lo[2], w_hi[2]);
        unpack_s3k_to_w(q4.y >> 16, hb4 >> 24, w_lo[3], w_hi[3]);
    } else {
        const uint4 n4 = __ldg(reinterpret_cast<const uint4*>(sb + 48 + q * 512) + lane);
        unpack_nib4_to_w(n4.x, w_lo[0], w_hi[0]);
        unpack_nib4_to_w(n4.y, w_lo[1], w_hi[1]);
        unpack_nib4_to_w(n4.z, w_lo[2], w_hi[2]);
        unpack_nib4_to_w(n4.w, w_lo[3], w_hi[3]);
        if (CODE == 5) {
            const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 1072 + q * 128) + lane);
            apply_s5k_hb(hb4 & 0xFFu, w_lo[0], w_hi[0]);
            apply_s5k_hb((hb4 >> 8) & 0xFFu, w_lo[1], w_hi[1]);
            apply_s5k_hb((hb4 >> 16) & 0xFFu, w_lo[2], w_hi[2]);
            apply_s5k_hb(hb4 >> 24, w_lo[3], w_hi[3]);
        } else if (CODE == 6) {
            const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(sb + 1072 + q * 256) + lane);
            apply_s6k_hi2(h4.x & 0xFFFFu, w_lo[0], w_hi[0]);
            apply_s6k_hi2(h4.x >> 16, w_lo[1], w_hi[1]);
            apply_s6k_hi2(h4.y & 0xFFFFu, w_lo[2], w_hi[2]);
            apply_s6k_hi2(h4.y >> 16, w_lo[3], w_hi[3]);
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_load_2rows(
    const uint8_t* __restrict__ sb,
    int q,
    int half,
    int g,
    int lane,
    int& w0_lo,
    int& w0_hi,
    int& w1_lo,
    int& w1_hi,
    float& eff0,
    float& eff1
) {
    const uint32_t dh2 = __ldg(reinterpret_cast<const uint32_t*>(sb) + q * 2 + half);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&dh2));
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 16 + q * 16) + g);
    const uint32_t sc2 = (half == 0) ? sc4 : (sc4 >> 16);
    eff0 = d01.x * ((float)(sc2 & 0xFFu) * (1.0f / 255.0f));
    eff1 = d01.y * ((float)((sc2 >> 8) & 0xFFu) * (1.0f / 255.0f));

    if (CODE == 8) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + half) * 512) + lane);
        w0_lo = (int)u.x; w0_hi = (int)u.y;
        w1_lo = (int)u.z; w1_hi = (int)u.w;
    } else if (CODE == 3) {
        const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 256) + lane);
        const uint32_t q2 = (half == 0) ? q4.x : q4.y;
        const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 560 + q * 128) + lane);
        const uint32_t hb2 = (half == 0) ? hb4 : (hb4 >> 16);
        unpack_s3k_to_w(q2 & 0xFFFFu, hb2 & 0xFFu, w0_lo, w0_hi);
        unpack_s3k_to_w(q2 >> 16, (hb2 >> 8) & 0xFFu, w1_lo, w1_hi);
    } else {
        const uint2 n2 = __ldg(reinterpret_cast<const uint2*>(sb + 48 + q * 512) + lane * 2 + half);
        unpack_nib4_to_w(n2.x, w0_lo, w0_hi);
        unpack_nib4_to_w(n2.y, w1_lo, w1_hi);
        if (CODE == 5) {
            const uint32_t hb4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 1072 + q * 128) + lane);
            const uint32_t hb2 = (half == 0) ? hb4 : (hb4 >> 16);
            apply_s5k_hb(hb2 & 0xFFu, w0_lo, w0_hi);
            apply_s5k_hb((hb2 >> 8) & 0xFFu, w1_lo, w1_hi);
        } else if (CODE == 6) {
            const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(sb + 1072 + q * 256) + lane);
            const uint32_t h2 = (half == 0) ? h4.x : h4.y;
            apply_s6k_hi2(h2 & 0xFFFFu, w0_lo, w0_hi);
            apply_s6k_hi2(h2 >> 16, w1_lo, w1_hi);
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_accum_4rows_p(
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    float acc2[M_CAP],
    float acc3[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < n_m) {
            const int x_row = INDIRECT
                ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                : (m + (int)tok_lo);
            const float4 ds = __ldg(ds4 + (size_t)x_row * nb + b);
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (CODE != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_accum_2rows_p(
    int w0_lo, int w0_hi, float eff0,
    int w1_lo, int w1_hi, float eff1,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
    const int n_m = (M_EXACT > 0) ? M_EXACT : M;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < n_m) {
            const int x_row = INDIRECT
                ? (int)((m < 4) ? ((tok_lo >> (m * 8)) & 0xFFu) : ((tok_hi >> ((m - 4) * 8)) & 0xFFu))
                : (m + (int)tok_lo);
            const float4 ds = __ldg(ds4 + (size_t)x_row * nb + b);
            const size_t x_idx = (size_t)x_row * k8_stride + x_off;
            if (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0)));
                acc0[m] = fmaf(eff0, t0, acc0[m]);
                acc1[m] = fmaf(eff1, t1, acc1[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                acc0[m] = fmaf(eff0, d0, acc0[m]);
                acc1[m] = fmaf(eff1, d1, acc1[m]);
            }
            if (CODE != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff0, neg_s, acc0[m]);
                acc1[m] = fmaf(eff1, neg_s, acc1[m]);
            }
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_r4_core(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int s = 0; s < n_sb; ++s) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r4_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 1) sk_soa8_r4_core<CODE, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_r4_core<CODE, 4, 4, true>(W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_r4_core<CODE, 2, 2, true>(W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_r4_core<CODE, 3, 3, true>(W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_r4_core<CODE, 0, 4, true>(W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 1) sk_soa8_r4_core<CODE, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_r4_core<CODE, 4, 4, false>(W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_r4_core<CODE, 2, 2, false>(W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_r4_core<CODE, 3, 3, false>(W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_r4_core<CODE, 0, 4, false>(W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_r2_core(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q,
    int half
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int s = 0; s < n_sb; ++s) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows<CODE>(
            tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float2*>(Y + (size_t)m * N + row0) = make_float2(v0, v1);
            }
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r2_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_pair = (int)blockIdx.x * 4 + warp;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;
    if (hi) {
        if (M == 8) sk_soa8_r2_core<CODE, 8, 8, true>(W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_r2_core<CODE, 6, 6, true>(W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_r2_core<CODE, 5, 5, true>(W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_r2_core<CODE, 7, 7, true>(W, q12, ds4, Y, N, K, 7, tile, q, half);
        else if (M == 4) sk_soa8_r2_core<CODE, 4, 4, true>(W, q12, ds4, Y, N, K, 4, tile, q, half);
        else sk_soa8_r2_core<CODE, 0, 8, true>(W, q12, ds4, Y, N, K, M, tile, q, half);
    } else {
        if (M == 8) sk_soa8_r2_core<CODE, 8, 8, false>(W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_r2_core<CODE, 6, 6, false>(W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_r2_core<CODE, 5, 5, false>(W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_r2_core<CODE, 7, 7, false>(W, q12, ds4, Y, N, K, 7, tile, q, half);
        else if (M == 4) sk_soa8_r2_core<CODE, 4, 4, false>(W, q12, ds4, Y, N, K, 4, tile, q, half);
        else sk_soa8_r2_core<CODE, 0, 8, false>(W, q12, ds4, Y, N, K, M, tile, q, half);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r2_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, bool HI>
__device__ __forceinline__ void sk_soa8_m1_sk3_core(
    float sh[2][3][4],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int tile
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = (warp >= 3) ? 1 : 0;
    const int w3 = warp - q * 3;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float a0[1] = {0.0f}, a1[1] = {0.0f}, a2[1] = {0.0f}, a3[1] = {0.0f};
    for (int s = w3; s < n_sb; s += 3) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, 1, 1, HI, false>(
            w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
            s, g, l, nb, k8_stride, 1, half_bias, 0u, 0u
        );
    }

    float v0 = a0[0], v1 = a1[0], v2 = a2[0], v3 = a3[0];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    if (lane == 0) {
        sh[q][w3][0] = v0;
        sh[q][w3][1] = v1;
        sh[q][w3][2] = v2;
        sh[q][w3][3] = v3;
    }
    __syncthreads();
    if (w3 == 0 && lane == 0) {
        const int row0 = tile * 8 + q * 4;
        if (row0 + 3 < N) {
            *reinterpret_cast<float4*>(Y + row0) = make_float4(
                sh[q][0][0] + sh[q][1][0] + sh[q][2][0],
                sh[q][0][1] + sh[q][1][1] + sh[q][2][1],
                sh[q][0][2] + sh[q][1][2] + sh[q][2][2],
                sh[q][0][3] + sh[q][1][3] + sh[q][2][3]
            );
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_m1_sk3_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int hi
) {
    __shared__ float sh[2][3][4];
    const int tile = (int)blockIdx.x;
    if (tile * 8 >= N) return;
    if (hi) sk_soa8_m1_sk3_core<CODE, true>(sh, W, q12, ds4, Y, N, K, tile);
    else sk_soa8_m1_sk3_core<CODE, false>(sh, W, q12, ds4, Y, N, K, tile);
}

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s3k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<3>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s4k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<4>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s5k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<5>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s6k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<6>(W, q12, ds4, Y, N, K, hi); }

extern "C" __global__ __launch_bounds__(192, 4) void k_gemv_s8k_soa8_m1_sk3(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int hi
) { sk_soa8_m1_sk3_entry<8>(W, q12, ds4, Y, N, K, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_core(
    float sh[4][4][4],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 2;
        const int m = lane & 3;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][4];
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 1) sk_soa8_sk4_core<CODE, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_sk4_core<CODE, 4, 4, true>(sh, W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_sk4_core<CODE, 2, 2, true>(sh, W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_sk4_core<CODE, 3, 3, true>(sh, W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_sk4_core<CODE, 0, 4, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 1) sk_soa8_sk4_core<CODE, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (M == 4) sk_soa8_sk4_core<CODE, 4, 4, false>(sh, W, q12, ds4, Y, N, K, 4, tile, q);
        else if (M == 2) sk_soa8_sk4_core<CODE, 2, 2, false>(sh, W, q12, ds4, Y, N, K, 2, tile, q);
        else if (M == 3) sk_soa8_sk4_core<CODE, 3, 3, false>(sh, W, q12, ds4, Y, N, K, 3, tile, q);
        else sk_soa8_sk4_core<CODE, 0, 4, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_sk4(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_r2_core(
    float sh[4][2][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q,
    int half
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows<CODE>(
            tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4 + half * 2;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_r2_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][2][8];
    const int g_pair = (int)blockIdx.x;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;
    if (hi) {
        if (M == 8) sk_soa8_sk4_r2_core<CODE, 8, 8, true>(sh, W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_sk4_r2_core<CODE, 6, 6, true>(sh, W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_sk4_r2_core<CODE, 5, 5, true>(sh, W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_sk4_r2_core<CODE, 7, 7, true>(sh, W, q12, ds4, Y, N, K, 7, tile, q, half);
        else sk_soa8_sk4_r2_core<CODE, 0, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q, half);
    } else {
        if (M == 8) sk_soa8_sk4_r2_core<CODE, 8, 8, false>(sh, W, q12, ds4, Y, N, K, 8, tile, q, half);
        else if (M == 6) sk_soa8_sk4_r2_core<CODE, 6, 6, false>(sh, W, q12, ds4, Y, N, K, 6, tile, q, half);
        else if (M == 5) sk_soa8_sk4_r2_core<CODE, 5, 5, false>(sh, W, q12, ds4, Y, N, K, 5, tile, q, half);
        else if (M == 7) sk_soa8_sk4_r2_core<CODE, 7, 7, false>(sh, W, q12, ds4, Y, N, K, 7, tile, q, half);
        else sk_soa8_sk4_r2_core<CODE, 0, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q, half);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s3k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s4k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s5k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s6k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_sk4_r2(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_r2_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

__device__ __forceinline__ float sk_soa8_half_bias_dyn(int code) {
    if (code == 3) return 3.5f;
    if (code == 4) return 7.5f;
    if (code == 5) return 15.5f;
    if (code == 6) return 31.5f;
    return 0.0f;
}

__device__ __forceinline__ void sk_soa8_load_4rows_dyn(
    int code,
    const uint8_t* __restrict__ sb,
    int q,
    int g,
    int lane,
    int w_lo[4],
    int w_hi[4],
    float eff[4]
) {
    if (code == 4) sk_soa8_load_4rows<4>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 3) sk_soa8_load_4rows<3>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 6) sk_soa8_load_4rows<6>(sb, q, g, lane, w_lo, w_hi, eff);
    else if (code == 5) sk_soa8_load_4rows<5>(sb, q, g, lane, w_lo, w_hi, eff);
    else sk_soa8_load_4rows<8>(sb, q, g, lane, w_lo, w_hi, eff);
}

__device__ __forceinline__ void sk_soa8_load_2rows_dyn(
    int code,
    const uint8_t* __restrict__ sb,
    int q,
    int half,
    int g,
    int lane,
    int& w0_lo,
    int& w0_hi,
    int& w1_lo,
    int& w1_hi,
    float& eff0,
    float& eff1
) {
    if (code == 4) sk_soa8_load_2rows<4>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 3) sk_soa8_load_2rows<3>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 6) sk_soa8_load_2rows<6>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else if (code == 5) sk_soa8_load_2rows<5>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
    else sk_soa8_load_2rows<8>(sb, q, half, g, lane, w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1);
}

__device__ __forceinline__ void sk_soa8_accum_4rows_dyn4(
    int code,
    int hi,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[4],
    float acc1[4],
    float acc2[4],
    float acc3[4],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_accum_4rows_dyn_m(
    int code,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[M_CAP],
    float acc1[M_CAP],
    float acc2[M_CAP],
    float acc3[M_CAP],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if constexpr (HI) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float dz = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], dz, acc0[m]);
                acc1[m] = fmaf(eff[1], dz, acc1[m]);
                acc2[m] = fmaf(eff[2], dz, acc2[m]);
                acc3[m] = fmaf(eff[3], dz, acc3[m]);
            }
        }
    }
}

__device__ __forceinline__ void sk_soa8_accum_4rows_dyn8(
    int code,
    int hi,
    const int w_lo[4],
    const int w_hi[4],
    const float eff[4],
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[8],
    float acc1[8],
    float acc2[8],
    float acc3[8],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w_lo[0], x12.z, dp4a_s32(w_hi[0], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[0], x12.x, dp4a_s32(w_hi[0], x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w_lo[1], x12.z, dp4a_s32(w_hi[1], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[1], x12.x, dp4a_s32(w_hi[1], x12.y, 0)));
                const float t2 = fmaf(ds.y, (float)dp4a_s32(w_lo[2], x12.z, dp4a_s32(w_hi[2], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[2], x12.x, dp4a_s32(w_hi[2], x12.y, 0)));
                const float t3 = fmaf(ds.y, (float)dp4a_s32(w_lo[3], x12.z, dp4a_s32(w_hi[3], x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w_lo[3], x12.x, dp4a_s32(w_hi[3], x12.y, 0)));
                acc0[m] = fmaf(eff[0], t0, acc0[m]);
                acc1[m] = fmaf(eff[1], t1, acc1[m]);
                acc2[m] = fmaf(eff[2], t2, acc2[m]);
                acc3[m] = fmaf(eff[3], t3, acc3[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w_lo[0], x1.x, dp4a_s32(w_hi[0], x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w_lo[1], x1.x, dp4a_s32(w_hi[1], x1.y, 0));
                const float d2 = ds.x * (float)dp4a_s32(w_lo[2], x1.x, dp4a_s32(w_hi[2], x1.y, 0));
                const float d3 = ds.x * (float)dp4a_s32(w_lo[3], x1.x, dp4a_s32(w_hi[3], x1.y, 0));
                acc0[m] = fmaf(eff[0], d0, acc0[m]);
                acc1[m] = fmaf(eff[1], d1, acc1[m]);
                acc2[m] = fmaf(eff[2], d2, acc2[m]);
                acc3[m] = fmaf(eff[3], d3, acc3[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff[0], neg_s, acc0[m]);
                acc1[m] = fmaf(eff[1], neg_s, acc1[m]);
                acc2[m] = fmaf(eff[2], neg_s, acc2[m]);
                acc3[m] = fmaf(eff[3], neg_s, acc3[m]);
            }
        }
    }
}

__device__ __forceinline__ void sk_soa8_accum_2rows_dyn8(
    int code,
    int hi,
    int w0_lo,
    int w0_hi,
    float eff0,
    int w1_lo,
    int w1_hi,
    float eff1,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float acc0[8],
    float acc1[8],
    int s,
    int g,
    int l,
    int nb,
    int k8_stride,
    int M,
    float half_bias
) {
    const int b = s * 4 + g;
    const int x_off = b * 8 + l;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            const float4 ds = __ldg(ds4 + (size_t)m * nb + b);
            const size_t x_idx = (size_t)m * k8_stride + x_off;
            if (hi) {
                const int4 x12 = __ldg(q12 + x_idx);
                const float t0 = fmaf(ds.y, (float)dp4a_s32(w0_lo, x12.z, dp4a_s32(w0_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w0_lo, x12.x, dp4a_s32(w0_hi, x12.y, 0)));
                const float t1 = fmaf(ds.y, (float)dp4a_s32(w1_lo, x12.z, dp4a_s32(w1_hi, x12.w, 0)),
                                      ds.x * (float)dp4a_s32(w1_lo, x12.x, dp4a_s32(w1_hi, x12.y, 0)));
                acc0[m] = fmaf(eff0, t0, acc0[m]);
                acc1[m] = fmaf(eff1, t1, acc1[m]);
            } else {
                const int2 x1 = __ldg(reinterpret_cast<const int2*>(q12 + x_idx));
                const float d0 = ds.x * (float)dp4a_s32(w0_lo, x1.x, dp4a_s32(w0_hi, x1.y, 0));
                const float d1 = ds.x * (float)dp4a_s32(w1_lo, x1.x, dp4a_s32(w1_hi, x1.y, 0));
                acc0[m] = fmaf(eff0, d0, acc0[m]);
                acc1[m] = fmaf(eff1, d1, acc1[m]);
            }
            if (code != 8 && l == 0) {
                const float neg_s = -half_bias * ds.z;
                acc0[m] = fmaf(eff0, neg_s, acc0[m]);
                acc1[m] = fmaf(eff1, neg_s, acc1[m]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_m4(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][4][4];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 2;
    const int b_kva = N_kva >> 2;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_half = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn4(
            code, hi, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                    sh[warp][2][m] = v2;
                    sh[warp][3][m] = v3;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0 && lane < 16) {
            const int r = lane >> 2;
            const int m = lane & 3;
            if (m < M) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_m8(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][2][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 1;
    const int b_kva = N_kva >> 1;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_pair = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    float acc0[8], acc1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows_dyn(
            code, tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_dyn8(
            code, hi, w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float2*>(Y + (size_t)m * N + row0) = make_float2(v0, v1);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0 && lane < 16) {
            const int r = lane >> 3;
            const int m = lane & 7;
            if (m < M) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_m4(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][4];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 2;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_half = is_rd ? (bx - b_rg) : bx;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn4(
            code, hi, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 2;
        const int m = lane & 3;
        if (m < M) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_m8(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][2][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 1;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_pair = is_rd ? (bx - b_rg) : bx;
    const int tile = g_pair >> 2;
    const int q = (g_pair >> 1) & 1;
    const int half = g_pair & 1;
    if (g_pair * 2 + 1 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[8], acc1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w0_lo, w0_hi, w1_lo, w1_hi;
        float eff0, eff1;
        sk_soa8_load_2rows_dyn(
            code, tile_ptr + (size_t)s * sb8_bytes, q, half, g, lane,
            w0_lo, w0_hi, w1_lo, w1_hi, eff0, eff1
        );
        sk_soa8_accum_2rows_dyn8(
            code, hi, w0_lo, w0_hi, eff0, w1_lo, w1_hi, eff1,
            q12, ds4, acc0, acc1, s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4 + half * 2;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float v0 = acc0[m], v1 = acc1[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (m < M) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_tile8_to_smem(
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float s_out[8][64],
    int warp,
    int K,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int q = 0; q < 2; ++q) {
        float a0[M_CAP], a1[M_CAP], a2[M_CAP], a3[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
        }
        for (int s = 0; s < n_sb; ++s) {
            int w_lo[4], w_hi[4];
            float eff[4];
            sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
            sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, INDIRECT>(
                w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
                s, g, l, nb, k8_stride, M, half_bias, tok_lo, tok_hi
            );
        }
        const int rbase = warp * 8 + q * 4;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                }
                if (lane == 0) {
                    s_out[m][rbase + 0] = v0;
                    s_out[m][rbase + 1] = v1;
                    s_out[m][rbase + 2] = v2;
                    s_out[m][rbase + 3] = v3;
                }
            }
        }
    }
}

template <bool HI, bool INDIRECT>
__device__ __forceinline__ void sk_soa8_tile8_dispatch(
    int code,
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float s_out[8][64],
    int warp,
    int K,
    int M,
    uint32_t tok_lo,
    uint32_t tok_hi
) {
    if (M == 1) {
        if (code == 4) sk_soa8_tile8_to_smem<4, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 1, 1, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, 1, tok_lo, tok_hi);
    } else if (M <= 4) {
        if (code == 4) sk_soa8_tile8_to_smem<4, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 0, 4, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
    } else {
        if (code == 4) sk_soa8_tile8_to_smem<4, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 5) sk_soa8_tile8_to_smem<5, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 6) sk_soa8_tile8_to_smem<6, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else if (code == 3) sk_soa8_tile8_to_smem<3, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
        else sk_soa8_tile8_to_smem<8, 0, 8, HI, INDIRECT>(tile_ptr, q12, ds4, s_out, warp, K, M, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_moe_batched_gu_swiglu_q8_soa8(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_mid,
    float4* __restrict__ ds4_mid,
    int D,
    int n_tasks,
    float limit,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    const int blk64 = (int)blockIdx.x;
    const int ti = (int)blockIdx.y;
    if (ti >= n_tasks || blk64 * 64 >= D) return;

    const GpuMoeTask t = tasks[ti];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = D >> 8;
    const size_t tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(t.gu_code);
    const int tile_g = blk64 * 8 + warp;
    const int tile_u = tile_g + (D >> 3);
    const uint8_t* W = reinterpret_cast<const uint8_t*>(t.w_gu);

    if (hi) {
        sk_soa8_tile8_dispatch<true, true>(
            t.gu_code, W + (size_t)tile_g * tile_bytes, q12_in, ds4_in, s_g,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
        sk_soa8_tile8_dispatch<true, true>(
            t.gu_code, W + (size_t)tile_u * tile_bytes, q12_in, ds4_in, s_u,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
    } else {
        sk_soa8_tile8_dispatch<false, true>(
            t.gu_code, W + (size_t)tile_g * tile_bytes, q12_in, ds4_in, s_g,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
        sk_soa8_tile8_dispatch<false, true>(
            t.gu_code, W + (size_t)tile_u * tile_bytes, q12_in, ds4_in, s_u,
            warp, D, t.mg, t.tok_lo, t.tok_hi
        );
    }
    __syncthreads();

    if (warp < t.mg) {
        const uint16_t* sq = reinterpret_cast<const uint16_t*>(t.sq_fp16);
        const uint32_t sq2 = __ldg(reinterpret_cast<const uint32_t*>(sq + blk64 * 64) + lane);
        const float sq0 = fp16_bits_to_f32((uint16_t)(sq2 & 0xFFFFu));
        const float sq1 = fp16_bits_to_f32((uint16_t)(sq2 >> 16));
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];

        const float si0 = fminf(__fdiv_rn(g0, 1.0f + expf_poly_cpu(-g0)), limit);
        const float si1 = fminf(__fdiv_rn(g1, 1.0f + expf_poly_cpu(-g1)), limit);
        const float uc0 = fmaxf(-limit, fminf(limit, u0));
        const float uc1 = fmaxf(-limit, fminf(limit, u1));
        const float v0 = __fdiv_rn(si0 * uc0, sq0);
        const float v1 = __fdiv_rn(si1 * uc1, sq1);

        const int p = t.p_off + warp;
        const int nb = D >> 6;
        const size_t qoff = (size_t)p * (D >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)p * nb + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_mid + qoff, ds4_mid + doff, lane, hi);
    }
}

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_moe_dn_soa8_core(
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int D,
    int M,
    int q,
    int row0,
    uint32_t p_off
) {
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = D >> 8;
    const int nb = D >> 6;
    const int k8_stride = D >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const int g = lane >> 3;
    const int l = lane & 7;

    float a0[M_CAP], a1[M_CAP], a2[M_CAP], a3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
    }
    for (int s = 0; s < n_sb; ++s) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, a0, a1, a2, a3,
            s, g, l, nb, k8_stride, M, half_bias, p_off, 0u
        );
    }
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                *reinterpret_cast<float4*>(Y + (size_t)m * D + row0) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

template <bool HI>
__device__ __forceinline__ void sk_moe_dn_soa8_dispatch(
    int code,
    const uint8_t* __restrict__ tile_ptr,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int D,
    int M,
    int q,
    int row0,
    uint32_t p_off
) {
    if (M == 1) {
        if (code == 4) sk_moe_dn_soa8_core<4, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 1, 1, HI>(tile_ptr, q12, ds4, Y, D, 1, q, row0, p_off);
    } else if (M <= 4) {
        if (code == 4) sk_moe_dn_soa8_core<4, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 0, 4, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
    } else {
        if (code == 4) sk_moe_dn_soa8_core<4, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 5) sk_moe_dn_soa8_core<5, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 6) sk_moe_dn_soa8_core<6, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else if (code == 3) sk_moe_dn_soa8_core<3, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
        else sk_moe_dn_soa8_core<8, 0, 8, HI>(tile_ptr, q12, ds4, Y, D, M, q, row0, p_off);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_moe_batched_dn_soa8(
    const GpuMoeTask* __restrict__ tasks,
    const int4* __restrict__ q12_mid,
    const float4* __restrict__ ds4_mid,
    float* __restrict__ y_pairs,
    int D,
    int n_tasks,
    int hi
) {
    const int ti = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    const int row0 = tile * 8 + q * 4;
    if (ti >= n_tasks || row0 + 3 >= D) return;

    const GpuMoeTask t = tasks[ti];
    const int n_sb = D >> 8;
    const size_t tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(t.dn_code);
    const uint8_t* tile_ptr = reinterpret_cast<const uint8_t*>(t.w_dn) + (size_t)tile * tile_bytes;
    float* Y = y_pairs + (size_t)t.p_off * D;
    if (hi) {
        sk_moe_dn_soa8_dispatch<true>(t.dn_code, tile_ptr, q12_mid, ds4_mid, Y, D, t.mg, q, row0, (uint32_t)t.p_off);
    } else {
        sk_moe_dn_soa8_dispatch<false>(t.dn_code, tile_ptr, q12_mid, ds4_mid, Y, D, t.mg, q, row0, (uint32_t)t.p_off);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_swiglu_q8_soa8(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    const int blk64 = (int)blockIdx.x;
    if (blk64 * 64 >= N || M <= 0 || M > 8) return;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t g_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(g_code);
    const size_t u_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(u_code);
    const int tile = blk64 * 8 + warp;

    if (hi) {
        sk_soa8_tile8_dispatch<true, false>(
            g_code, Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, M, 0u, 0u
        );
        sk_soa8_tile8_dispatch<true, false>(
            u_code, Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, M, 0u, 0u
        );
    } else {
        sk_soa8_tile8_dispatch<false, false>(
            g_code, Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, M, 0u, 0u
        );
        sk_soa8_tile8_dispatch<false, false>(
            u_code, Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, M, 0u, 0u
        );
    }
    __syncthreads();

    if (warp < M) {
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        const int nb_out = N >> 6;
        const size_t qoff = (size_t)warp * (N >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)warp * nb_out + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_expert_accum_q8(
    const float* __restrict__ y_pairs,
    const int32_t* __restrict__ pos_of,
    const float* __restrict__ weights,
    const float* __restrict__ cpu_add_opt,
    const int32_t* __restrict__ has_cpu_flag_opt,
    float* __restrict__ z_out_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int M,
    int top_k,
    int D,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int b = (int)blockIdx.x * 4 + warp;
    const int m = (int)blockIdx.y;
    if (m >= M || b * 64 >= D) return;

    const int d2 = b * 32 + lane;
    const int d_half = D >> 1;
    const bool use_cpu = (cpu_add_opt != nullptr)
        && (has_cpu_flag_opt == nullptr || __ldg(has_cpu_flag_opt) != 0);
    float2 acc = use_cpu
        ? __ldg(reinterpret_cast<const float2*>(cpu_add_opt) + (size_t)m * d_half + d2)
        : make_float2(0.0f, 0.0f);

    const int32_t* pos_m = pos_of + (size_t)m * top_k;
    const float* w_m = weights + (size_t)m * top_k;
    const float2* yp2 = reinterpret_cast<const float2*>(y_pairs);
    for (int s = 0; s < top_k; ++s) {
        const int p = __ldg(pos_m + s);
        if (p >= 0) {
            const float w = __ldg(w_m + s);
            const float2 yv = __ldg(yp2 + (size_t)p * d_half + d2);
            acc.x = fmaf(w, yv.x, acc.x);
            acc.y = fmaf(w, yv.y, acc.y);
        }
    }
    if (z_out_opt != nullptr) {
        reinterpret_cast<float2*>(z_out_opt)[(size_t)m * d_half + d2] = acc;
    }
    const int nb = D >> 6;
    const size_t qoff = (size_t)m * (D >> 3) + (size_t)b * 8;
    const size_t doff = (size_t)m * nb + b;
    quantize_q8_1_warp_p(acc.x, acc.y, q12_out + qoff, ds4_out + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_sk4_part_soa8(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    float* __restrict__ part_buf,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    const int blk64 = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 * 64 >= N || sp >= 4 || M <= 0 || M > 8) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int tile = blk64 * 8 + warp;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int is_up = 0; is_up < 2; ++is_up) {
        const uint8_t* W = is_up ? Wu : Wg;
        const int code = is_up ? u_code : g_code;
        const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
        const float half_bias = sk_soa8_half_bias_dyn(code);
        const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
        float* dst_sp = part_buf + (size_t)(is_up * 4 + sp) * (size_t)M * (size_t)N;

        if (M <= 4) {
            for (int q = 0; q < 2; ++q) {
                float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn4(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        } else {
            for (int q = 0; q < 2; ++q) {
                float a0[8], a1[8], a2[8], a3[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn8(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void k_sh_gate_up_sk4_finish_q8(
    const float* __restrict__ part_buf,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int N,
    int M,
    int hi
) {
    const int blk64 = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (blk64 * 64 >= N || m >= M) return;

    const size_t stride_sp = (size_t)M * (size_t)N;
    const size_t row_off = (size_t)m * (size_t)N + (size_t)blk64 * 64;
    const float2* g0p = reinterpret_cast<const float2*>(part_buf + 0 * stride_sp + row_off);
    const float2* g1p = reinterpret_cast<const float2*>(part_buf + 1 * stride_sp + row_off);
    const float2* g2p = reinterpret_cast<const float2*>(part_buf + 2 * stride_sp + row_off);
    const float2* g3p = reinterpret_cast<const float2*>(part_buf + 3 * stride_sp + row_off);
    const float2* u0p = reinterpret_cast<const float2*>(part_buf + 4 * stride_sp + row_off);
    const float2* u1p = reinterpret_cast<const float2*>(part_buf + 5 * stride_sp + row_off);
    const float2* u2p = reinterpret_cast<const float2*>(part_buf + 6 * stride_sp + row_off);
    const float2* u3p = reinterpret_cast<const float2*>(part_buf + 7 * stride_sp + row_off);

    const float2 ga = __ldg(g0p + lane);
    const float2 gb = __ldg(g1p + lane);
    const float2 gc = __ldg(g2p + lane);
    const float2 gd = __ldg(g3p + lane);
    const float g0 = ((ga.x + gb.x) + gc.x) + gd.x;
    const float g1 = ((ga.y + gb.y) + gc.y) + gd.y;

    const float2 ua = __ldg(u0p + lane);
    const float2 ub = __ldg(u1p + lane);
    const float2 uc = __ldg(u2p + lane);
    const float2 ud = __ldg(u3p + lane);
    const float u0 = ((ua.x + ub.x) + uc.x) + ud.x;
    const float u1 = ((ua.y + ub.y) + uc.y) + ud.y;

    const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
    const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
    const int nb_out = N >> 6;
    const size_t qoff = (size_t)m * (N >> 3) + (size_t)blk64 * 8;
    const size_t doff = (size_t)m * nb_out + blk64;
    quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_repack_expert_soa8_inplace(
    uint8_t* __restrict__ w_gu,
    uint8_t* __restrict__ w_dn,
    int D,
    int gu_code,
    int dn_code
) {
    extern __shared__ uint4 s_tile[];
    const int n_tiles_gu = (2 * D) >> 3;
    const int n_tiles_total = n_tiles_gu + (D >> 3);
    const int n_sb = D >> 8;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const uint8_t* s_raw = reinterpret_cast<const uint8_t*>(s_tile);
    const int total_q = n_sb * 2;

    for (int bx = (int)blockIdx.x; bx < n_tiles_total; bx += (int)gridDim.x) {
        const bool is_dn = (bx >= n_tiles_gu);
        const int tile = is_dn ? (bx - n_tiles_gu) : bx;
        uint8_t* W = is_dn ? w_dn : w_gu;
        const int code_id = is_dn ? dn_code : gu_code;
        const int sb_bytes = sk_soa8_sb_bytes_dyn(code_id) >> 3;
        const size_t row_bytes = (size_t)n_sb * (size_t)sb_bytes;
        const size_t tile_bytes = (size_t)8 * row_bytes;
        uint8_t* tile_ptr = W + (size_t)tile * tile_bytes;

        const int n_u4 = (int)(tile_bytes >> 4);
        uint4* g_u4 = reinterpret_cast<uint4*>(tile_ptr);
        for (int i = (int)threadIdx.x; i < n_u4; i += 128) {
            s_tile[i] = g_u4[i];
        }
        __syncthreads();

        for (int sq = warp; sq < total_q; sq += 4) {
            const int s = sq >> 1;
            const int q = sq & 1;
            const uint8_t* sb_base = s_raw + (size_t)s * (size_t)sb_bytes;
            const uint8_t* r0 = sb_base + (size_t)(q * 4 + 0) * row_bytes;
            const uint8_t* r1 = r0 + row_bytes;
            const uint8_t* r2 = r1 + row_bytes;
            const uint8_t* r3 = r2 + row_bytes;
            uint8_t* dst_sb = tile_ptr + (size_t)s * (size_t)(sb_bytes * 8);
            sk_repack_sb_soa8_q_dyn(code_id, r0, r1, r2, r3, dst_sb, q, lane);
        }
        if (bx + (int)gridDim.x < n_tiles_total) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t sk_r4_qh_byte_plain(
    const uint8_t* __restrict__ qh_row,
    int lane
) {
    const int w = lane >> 4;
    const int sh = (lane & 15) * 2;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(qh_row);
    const uint32_t m0 = (qp[0 + w] >> sh) & 3u;
    const uint32_t m1 = (qp[2 + w] >> sh) & 3u;
    const uint32_t m2 = (qp[4 + w] >> sh) & 3u;
    const uint32_t m3 = (qp[6 + w] >> sh) & 3u;
    return (m0 & 1u)
         | ((m1 & 1u) << 1)
         | ((m2 & 1u) << 2)
         | ((m3 & 1u) << 3)
         | ((m0 & 2u) << 3)
         | ((m1 & 2u) << 4)
         | ((m2 & 2u) << 5)
         | ((m3 & 2u) << 6);
}

template <int CODE, bool INPLACE>
__device__ __forceinline__ void sk_repack_r4_sb_to_soa8(
    const uint8_t* src_sb,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    const int sb_bytes = (CODE == 3) ? 102
                       : (CODE == 4) ? 134
                       : (CODE == 5) ? 166
                       : (CODE == 6) ? 198
                       : 262;
    const uint8_t* quad = src_sb + (size_t)q * (size_t)(sb_bytes * 4);

    uint2 dh4 = make_uint2(0u, 0u);
    if (lane == 0) {
        dh4 = *reinterpret_cast<const uint2*>(quad);
    }
    uint32_t sc4 = 0u;
    if (lane < 4) {
        sc4 = reinterpret_cast<const uint32_t*>(quad + 8)[lane];
    }

    if (CODE == 8) {
        uint32_t w_lo[4];
        uint32_t w_hi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t p0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (0 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (1 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (2 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + (3 * 4 + k) * 64)[lane] ^ 0x8080u;
            const uint32_t p01 = __byte_perm(p0, p1, 0x5140u);
            const uint32_t p23 = __byte_perm(p2, p3, 0x5140u);
            w_lo[k] = __byte_perm(p01, p23, 0x5410u);
            w_hi[k] = __byte_perm(p01, p23, 0x7632u);
        }
        const uint4 u01 = make_uint4(w_lo[0], w_hi[0], w_lo[1], w_hi[1]);
        const uint4 u23 = make_uint4(w_lo[2], w_hi[2], w_lo[3], w_hi[3]);
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = u01;
        reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = u23;
    } else if (CODE == 3) {
        const uint32_t q0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 0 * 64)[lane];
        const uint32_t q1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 1 * 64)[lane];
        const uint32_t q2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 2 * 64)[lane];
        const uint32_t q3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + 3 * 64)[lane];
        const uint2 q0123 = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
        const uint32_t hb4 = sk_r4_qh_byte_plain(quad + 280 + 0 * 32, lane)
                           | (sk_r4_qh_byte_plain(quad + 280 + 1 * 32, lane) << 8)
                           | (sk_r4_qh_byte_plain(quad + 280 + 2 * 32, lane) << 16)
                           | (sk_r4_qh_byte_plain(quad + 280 + 3 * 32, lane) << 24);
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = q0123;
        reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
    } else {
        uint32_t nv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t e = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + k * 128)[lane];
            const uint32_t o = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 24 + k * 128 + 64)[lane];
            nv[k] = __byte_perm(e, o, 0x5140u);
        }
        const uint4 n4 = make_uint4(nv[0], nv[1], nv[2], nv[3]);
        uint32_t hb4 = 0u;
        uint2 h0123 = make_uint2(0u, 0u);
        if (CODE == 5) {
            hb4 = sk_r4_qh_byte_plain(quad + 536 + 0 * 32, lane)
                | (sk_r4_qh_byte_plain(quad + 536 + 1 * 32, lane) << 8)
                | (sk_r4_qh_byte_plain(quad + 536 + 2 * 32, lane) << 16)
                | (sk_r4_qh_byte_plain(quad + 536 + 3 * 32, lane) << 24);
        } else if (CODE == 6) {
            const uint32_t h0 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 0 * 64)[lane];
            const uint32_t h1 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 1 * 64)[lane];
            const uint32_t h2 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 2 * 64)[lane];
            const uint32_t h3 = (uint32_t)reinterpret_cast<const uint16_t*>(quad + 536 + 3 * 64)[lane];
            h0123 = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        }
        if (INPLACE) __syncthreads();
        if (lane == 0) reinterpret_cast<uint2*>(dst_sb)[q] = dh4;
        if (lane < 4) reinterpret_cast<uint32_t*>(dst_sb + 16 + q * 16)[lane] = sc4;
        reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = n4;
        if (CODE == 5) {
            reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
        } else if (CODE == 6) {
            reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = h0123;
        }
    }
}

template <bool INPLACE>
__device__ __forceinline__ void sk_repack_r4_sb_to_soa8_dyn(
    int code_id,
    const uint8_t* src_sb,
    uint8_t* dst_sb,
    int q,
    int lane
) {
    if (code_id == 4) {
        sk_repack_r4_sb_to_soa8<4, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 5) {
        sk_repack_r4_sb_to_soa8<5, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 6) {
        sk_repack_r4_sb_to_soa8<6, INPLACE>(src_sb, dst_sb, q, lane);
    } else if (code_id == 3) {
        sk_repack_r4_sb_to_soa8<3, INPLACE>(src_sb, dst_sb, q, lane);
    } else {
        sk_repack_r4_sb_to_soa8<8, INPLACE>(src_sb, dst_sb, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_sk_r4_to_soa8_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t sb8_bytes = (size_t)sk_soa8_sb_bytes_dyn(code_id);
    const size_t sb_off = ((size_t)tile * (size_t)n_sb + (size_t)s) * sb8_bytes;
    sk_repack_r4_sb_to_soa8_dyn<false>(code_id, src + sb_off, dst + sb_off, q, lane);
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_sk_r4_to_soa8_inplace(
    uint8_t* __restrict__ W,
    int N,
    int K,
    int code_id
) {
    const int tile = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int n_sb = K >> 8;
    if (tile >= (N >> 3) || s >= n_sb) return;
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t sb8_bytes = (size_t)sk_soa8_sb_bytes_dyn(code_id);
    uint8_t* sb_ptr = W + ((size_t)tile * (size_t)n_sb + (size_t)s) * sb8_bytes;
    sk_repack_r4_sb_to_soa8_dyn<true>(code_id, sb_ptr, sb_ptr, q, lane);
}

extern "C" __global__ __launch_bounds__(64, 16) void k_repack_expert_r4_to_soa8_inplace(
    uint8_t* __restrict__ w_gu,
    uint8_t* __restrict__ w_dn,
    int D,
    int gu_code,
    int dn_code
) {
    const int n_sb = D >> 8;
    const int n_gu_sbs = ((2 * D) >> 3) * n_sb;
    const int n_total_sbs = n_gu_sbs + ((D >> 3) * n_sb);
    const int q = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t gu_sb8 = (size_t)sk_soa8_sb_bytes_dyn(gu_code);
    const size_t dn_sb8 = (size_t)sk_soa8_sb_bytes_dyn(dn_code);

    for (int bx = (int)blockIdx.x; bx < n_total_sbs; bx += (int)gridDim.x) {
        const bool is_dn = (bx >= n_gu_sbs);
        const int idx = is_dn ? (bx - n_gu_sbs) : bx;
        uint8_t* sb_ptr = is_dn ? (w_dn + (size_t)idx * dn_sb8) : (w_gu + (size_t)idx * gu_sb8);
        const int code_id = is_dn ? dn_code : gu_code;
        sk_repack_r4_sb_to_soa8_dyn<true>(code_id, sb_ptr, sb_ptr, q, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_swiglu_q8_soa8_guarded(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    __shared__ float s_g[8][64];
    __shared__ float s_u[8][64];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    if (blk64 * 64 >= N || M != 1) return;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t g_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(g_code);
    const size_t u_tile_bytes = (size_t)n_sb * (size_t)sk_soa8_sb_bytes_dyn(u_code);
    const int tile = blk64 * 8 + warp;

    if (hi) {
        if (g_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, true, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        if (u_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, true, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
    } else {
        if (g_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else if (g_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, false, false>(Wg + (size_t)tile * g_tile_bytes, q12_in, ds4_in, s_g, warp, K, 1, 0u, 0u);
        if (u_code == 4) sk_soa8_tile8_to_smem<4, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 5) sk_soa8_tile8_to_smem<5, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 6) sk_soa8_tile8_to_smem<6, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else if (u_code == 3) sk_soa8_tile8_to_smem<3, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
        else sk_soa8_tile8_to_smem<8, 1, 1, false, false>(Wu + (size_t)tile * u_tile_bytes, q12_in, ds4_in, s_u, warp, K, 1, 0u, 0u);
    }
    __syncthreads();

    if (warp < M) {
        const float g0 = s_g[warp][lane * 2];
        const float g1 = s_g[warp][lane * 2 + 1];
        const float u0 = s_u[warp][lane * 2];
        const float u1 = s_u[warp][lane * 2 + 1];
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        const int nb_out = N >> 6;
        const size_t qoff = (size_t)warp * (N >> 3) + (size_t)blk64 * 8;
        const size_t doff = (size_t)warp * nb_out + blk64;
        quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_sh_gate_up_sk4_part_soa8_guarded(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int4* __restrict__ q12_in,
    const float4* __restrict__ ds4_in,
    float* __restrict__ part_buf,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int M,
    int g_code,
    int u_code,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 * 64 >= N || sp >= 4 || M <= 0 || M > 8) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int tile = blk64 * 8 + warp;
    const int g = lane >> 3;
    const int l = lane & 7;

    for (int is_up = 0; is_up < 2; ++is_up) {
        const uint8_t* W = is_up ? Wu : Wg;
        const int code = is_up ? u_code : g_code;
        const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
        const float half_bias = sk_soa8_half_bias_dyn(code);
        const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
        float* dst_sp = part_buf + (size_t)(is_up * 4 + sp) * (size_t)M * (size_t)N;

        if (M <= 4) {
            for (int q = 0; q < 2; ++q) {
                float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn4(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        } else {
            for (int q = 0; q < 2; ++q) {
                float a0[8], a1[8], a2[8], a3[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
                }
                for (int s = sp; s < n_sb; s += 4) {
                    int w_lo[4], w_hi[4];
                    float eff[4];
                    sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
                    sk_soa8_accum_4rows_dyn8(
                        code, hi, w_lo, w_hi, eff, q12_in, ds4_in, a0, a1, a2, a3,
                        s, g, l, nb, k8_stride, M, half_bias
                    );
                }
                const int row0 = tile * 8 + q * 4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        float v0 = a0[m], v1 = a1[m], v2 = a2[m], v3 = a3[m];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
                        }
                        if (lane == 0) {
                            *reinterpret_cast<float4*>(dst_sp + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void k_sh_gate_up_sk4_finish_q8_guarded(
    const float* __restrict__ part_buf,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int M,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int blk64 = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (blk64 * 64 >= N || m >= M) return;

    const size_t stride_sp = (size_t)M * (size_t)N;
    const size_t row_off = (size_t)m * (size_t)N + (size_t)blk64 * 64;
    const float2* g0p = reinterpret_cast<const float2*>(part_buf + 0 * stride_sp + row_off);
    const float2* g1p = reinterpret_cast<const float2*>(part_buf + 1 * stride_sp + row_off);
    const float2* g2p = reinterpret_cast<const float2*>(part_buf + 2 * stride_sp + row_off);
    const float2* g3p = reinterpret_cast<const float2*>(part_buf + 3 * stride_sp + row_off);
    const float2* u0p = reinterpret_cast<const float2*>(part_buf + 4 * stride_sp + row_off);
    const float2* u1p = reinterpret_cast<const float2*>(part_buf + 5 * stride_sp + row_off);
    const float2* u2p = reinterpret_cast<const float2*>(part_buf + 6 * stride_sp + row_off);
    const float2* u3p = reinterpret_cast<const float2*>(part_buf + 7 * stride_sp + row_off);

    const float2 ga = __ldg(g0p + lane);
    const float2 gb = __ldg(g1p + lane);
    const float2 gc = __ldg(g2p + lane);
    const float2 gd = __ldg(g3p + lane);
    const float g0 = ((ga.x + gb.x) + gc.x) + gd.x;
    const float g1 = ((ga.y + gb.y) + gc.y) + gd.y;

    const float2 ua = __ldg(u0p + lane);
    const float2 ub = __ldg(u1p + lane);
    const float2 uc = __ldg(u2p + lane);
    const float2 ud = __ldg(u3p + lane);
    const float u0 = ((ua.x + ub.x) + uc.x) + ud.x;
    const float u1 = ((ua.y + ub.y) + uc.y) + ud.y;

    const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
    const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
    const int nb_out = N >> 6;
    const size_t qoff = (size_t)m * (N >> 3) + (size_t)blk64 * 8;
    const size_t doff = (size_t)m * nb_out + blk64;
    quantize_q8_1_warp_p(v0, v1, q12_out + qoff, ds4_out + doff, lane, hi);
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_soa8_m1_r4_guarded(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int code_id,
    int hi
) {
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (code_id == 4) sk_soa8_r4_core<4, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_r4_core<5, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_r4_core<6, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_r4_core<3, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_r4_core<8, 1, 1, true>(W, q12, ds4, Y, N, K, 1, tile, q);
    } else {
        if (code_id == 4) sk_soa8_r4_core<4, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_r4_core<5, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_r4_core<6, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_r4_core<3, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_r4_core<8, 1, 1, false>(W, q12, ds4, Y, N, K, 1, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_soa8_m1_sk4_guarded(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int K,
    int code_id,
    int hi
) {
    __shared__ float sh[4][4][4];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (code_id == 4) sk_soa8_sk4_core<4, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_sk4_core<5, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_sk4_core<6, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_sk4_core<3, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_sk4_core<8, 1, 1, true>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
    } else {
        if (code_id == 4) sk_soa8_sk4_core<4, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 5) sk_soa8_sk4_core<5, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 6) sk_soa8_sk4_core<6, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else if (code_id == 3) sk_soa8_sk4_core<3, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
        else sk_soa8_sk4_core<8, 1, 1, false>(sh, W, q12, ds4, Y, N, K, 1, tile, q);
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_r4_m8_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    const int warp = (int)threadIdx.x >> 5;
    const int g_half = (int)blockIdx.x * 4 + warp;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 5) sk_soa8_r4_core<CODE, 5, 5, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_r4_core<CODE, 6, 6, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_r4_core<CODE, 8, 8, true>(W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_r4_core<CODE, 0, 8, true>(W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 5) sk_soa8_r4_core<CODE, 5, 5, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_r4_core<CODE, 6, 6, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_r4_core<CODE, 8, 8, false>(W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_r4_core<CODE, 0, 8, false>(W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s3k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s4k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s5k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s6k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 4) void k_gemv_s8k_soa8_r4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_r4_m8_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int CODE, int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void sk_soa8_sk4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int tile,
    int q
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = (CODE == 3) ? 816
                        : (CODE == 4) ? 1072
                        : (CODE == 5) ? 1328
                        : (CODE == 6) ? 1584
                        : 2096;
    const float half_bias = (CODE == 3) ? 3.5f
                          : (CODE == 4) ? 7.5f
                          : (CODE == 5) ? 15.5f
                          : (CODE == 6) ? 31.5f
                          : 0.0f;
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows<CODE>(tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_p<CODE, M_EXACT, M_CAP, HI, false>(
            w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias, 0u, 0u
        );
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            const int row0 = tile * 8 + q * 4;
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

template <int CODE>
__device__ __forceinline__ void sk_soa8_sk4_m8_entry(
    const uint8_t* __restrict__ W,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    float* __restrict__ Y,
    int N,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int g_half = (int)blockIdx.x;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;
    if (hi) {
        if (M == 5) sk_soa8_sk4_m8_core<CODE, 5, 5, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_sk4_m8_core<CODE, 6, 6, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_sk4_m8_core<CODE, 8, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_sk4_m8_core<CODE, 0, 8, true>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    } else {
        if (M == 5) sk_soa8_sk4_m8_core<CODE, 5, 5, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 6) sk_soa8_sk4_m8_core<CODE, 6, 6, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else if (M == 8) sk_soa8_sk4_m8_core<CODE, 8, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
        else sk_soa8_sk4_m8_core<CODE, 0, 8, false>(sh, W, q12, ds4, Y, N, K, M, tile, q);
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s3k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<3>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s4k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<4>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s5k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<5>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s6k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<6>(W, q12, ds4, Y, N, K, M, hi); }

extern "C" __global__ __launch_bounds__(128, 5) void k_gemv_s8k_soa8_sk4_m8(
    const uint8_t* W, const int4* q12, const float4* ds4, float* Y, int N, int K, int M, int hi
) { sk_soa8_sk4_m8_entry<8>(W, q12, ds4, Y, N, K, M, hi); }

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void attn_qkvg_soa8_r4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ tile_ptr,
    float* __restrict__ Y,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int N,
    int code,
    int sb8_bytes,
    float half_bias,
    int n_sb,
    int nb,
    int k8_stride,
    int M,
    int tile,
    int q,
    int warp,
    int lane,
    int g,
    int l,
    bool is_gate
) {
    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    const int s0 = is_gate ? 0 : warp;
    const int s_step = is_gate ? 1 : 4;
    for (int s = s0; s < n_sb; s += s_step) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn_m<M_EXACT, M_CAP, HI>(
            code, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                if (is_gate) {
                    *reinterpret_cast<float4*>(Y + (size_t)m * N + row0) = make_float4(v0, v1, v2, v3);
                } else {
                    sh[warp][0][m] = v0;
                    sh[warp][1][m] = v1;
                    sh[warp][2][m] = v2;
                    sh[warp][3][m] = v3;
                }
            }
        }
    }
    if (!is_gate) {
        __syncthreads();
        if (warp == 0) {
            const int r = lane >> 3;
            const int m = lane & 7;
            if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
                Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_attn_qkvg_soa8_r4_m8(
    const uint8_t* __restrict__ W_qa,
    float* __restrict__ Y_qa,
    int N_qa,
    int c_qa,
    const uint8_t* __restrict__ W_kva,
    float* __restrict__ Y_kva,
    int N_kva,
    int c_kva,
    const uint8_t* __restrict__ W_g,
    float* __restrict__ Y_g,
    int N_g,
    int c_g,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi_qkv
) {
    __shared__ float sh[4][4][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_qa = N_qa >> 2;
    const int b_kva = N_kva >> 2;
    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int g = lane >> 3;
    const int l = lane & 7;

    const bool is_gate = (bx >= b_qa + b_kva);
    const uint8_t* W = is_gate ? W_g : ((bx < b_qa) ? W_qa : W_kva);
    float* Y = is_gate ? Y_g : ((bx < b_qa) ? Y_qa : Y_kva);
    const int N = is_gate ? N_g : ((bx < b_qa) ? N_qa : N_kva);
    const int code = is_gate ? c_g : ((bx < b_qa) ? c_qa : c_kva);
    const int hi = is_gate ? 0 : hi_qkv;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);

    const int g_half = is_gate
        ? ((bx - b_qa - b_kva) * 4 + warp)
        : ((bx < b_qa) ? bx : (bx - b_qa));
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    if (hi) {
        if (M == 5) attn_qkvg_soa8_r4_m8_core<5, 5, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 6) attn_qkvg_soa8_r4_m8_core<6, 6, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 8) attn_qkvg_soa8_r4_m8_core<8, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else attn_qkvg_soa8_r4_m8_core<0, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
    } else {
        if (M == 5) attn_qkvg_soa8_r4_m8_core<5, 5, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 6) attn_qkvg_soa8_r4_m8_core<6, 6, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else if (M == 8) attn_qkvg_soa8_r4_m8_core<8, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
        else attn_qkvg_soa8_r4_m8_core<0, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l, is_gate);
    }
}

template <int M_EXACT, int M_CAP, bool HI>
__device__ __forceinline__ void mlp_rg_rd_soa8_r4_m8_core(
    float sh[4][4][8],
    const uint8_t* __restrict__ tile_ptr,
    float* __restrict__ Y,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int N,
    int code,
    int sb8_bytes,
    float half_bias,
    int n_sb,
    int nb,
    int k8_stride,
    int M,
    int tile,
    int q,
    int warp,
    int lane,
    int g,
    int l
) {
    float acc0[M_CAP], acc1[M_CAP], acc2[M_CAP], acc3[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    for (int s = warp; s < n_sb; s += 4) {
        int w_lo[4], w_hi[4];
        float eff[4];
        sk_soa8_load_4rows_dyn(code, tile_ptr + (size_t)s * sb8_bytes, q, g, lane, w_lo, w_hi, eff);
        sk_soa8_accum_4rows_dyn_m<M_EXACT, M_CAP, HI>(
            code, w_lo, w_hi, eff, q12, ds4, acc0, acc1, acc2, acc3,
            s, g, l, nb, k8_stride, M, half_bias
        );
    }

    const int row0 = tile * 8 + q * 4;
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            float v0 = acc0[m], v1 = acc1[m], v2 = acc2[m], v3 = acc3[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            }
            if (lane == 0) {
                sh[warp][0][m] = v0;
                sh[warp][1][m] = v1;
                sh[warp][2][m] = v2;
                sh[warp][3][m] = v3;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (M_EXACT > 0 ? (m < M_EXACT) : (m < M)) {
            Y[(size_t)m * N + row0 + r] = sh[0][r][m] + sh[1][r][m] + sh[2][r][m] + sh[3][r][m];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mlp_rg_rd_soa8_r4_m8(
    const uint8_t* __restrict__ W_rg,
    float* __restrict__ Y_rg,
    int N_rg,
    int c_rg,
    const uint8_t* __restrict__ W_rd,
    float* __restrict__ Y_rd,
    int N_rd,
    int c_rd,
    const int4* __restrict__ q12,
    const float4* __restrict__ ds4,
    int K,
    int M,
    int hi
) {
    __shared__ float sh[4][4][8];
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int bx = (int)blockIdx.x;
    const int b_rg = N_rg >> 2;
    const bool is_rd = (bx >= b_rg);
    const uint8_t* W = is_rd ? W_rd : W_rg;
    float* Y = is_rd ? Y_rd : Y_rg;
    const int N = is_rd ? N_rd : N_rg;
    const int code = is_rd ? c_rd : c_rg;
    const int g_half = is_rd ? (bx - b_rg) : bx;
    const int tile = g_half >> 1;
    const int q = g_half & 1;
    if (tile * 8 + q * 4 + 3 >= N) return;

    const int n_sb = K >> 8;
    const int nb = K >> 6;
    const int k8_stride = K >> 3;
    const int sb8_bytes = sk_soa8_sb_bytes_dyn(code);
    const float half_bias = sk_soa8_half_bias_dyn(code);
    const uint8_t* tile_ptr = W + (size_t)tile * (size_t)n_sb * (size_t)sb8_bytes;
    const int g = lane >> 3;
    const int l = lane & 7;

    if (hi) {
        if (M == 5) mlp_rg_rd_soa8_r4_m8_core<5, 5, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 6) mlp_rg_rd_soa8_r4_m8_core<6, 6, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 8) mlp_rg_rd_soa8_r4_m8_core<8, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else mlp_rg_rd_soa8_r4_m8_core<0, 8, true>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
    } else {
        if (M == 5) mlp_rg_rd_soa8_r4_m8_core<5, 5, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 6) mlp_rg_rd_soa8_r4_m8_core<6, 6, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else if (M == 8) mlp_rg_rd_soa8_r4_m8_core<8, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
        else mlp_rg_rd_soa8_r4_m8_core<0, 8, false>(sh, tile_ptr, Y, q12, ds4, N, code, sb8_bytes, half_bias, n_sb, nb, k8_stride, M, tile, q, warp, lane, g, l);
    }
}
