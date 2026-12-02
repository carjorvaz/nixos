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

template <int M_EXACT, int M_CAP, bool INDIRECT>
__device__ __forceinline__ void sk_moe_dispatch_code_hi_p(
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
        sk_gemv_row_warp_core_p<4, M_EXACT, M_CAP, true, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 5) {
        sk_gemv_row_warp_core_p<5, M_EXACT, M_CAP, true, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 6) {
        sk_gemv_row_warp_core_p<6, M_EXACT, M_CAP, true, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else if (code == 3) {
        sk_gemv_row_warp_core_p<3, M_EXACT, M_CAP, true, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_gemv_row_warp_core_p<8, M_EXACT, M_CAP, true, INDIRECT>(W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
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
            sk_moe_dispatch_code_hi_p<1, 1, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
        } else if (M == 2) {
            sk_moe_dispatch_code_hi_p<2, 2, INDIRECT>(code, W, q12, ds4, Y, N, K, 2, row, tok_lo, tok_hi);
        } else if (M == 3) {
            sk_moe_dispatch_code_hi_p<3, 3, INDIRECT>(code, W, q12, ds4, Y, N, K, 3, row, tok_lo, tok_hi);
        } else if (M == 4) {
            sk_moe_dispatch_code_hi_p<4, 4, INDIRECT>(code, W, q12, ds4, Y, N, K, 4, row, tok_lo, tok_hi);
        } else {
            sk_moe_dyn_core_p<0, 8, true, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
        }
    } else if (M == 1) {
        sk_moe_dyn_core_p<1, 1, false, INDIRECT>(code, W, q12, ds4, Y, N, K, 1, row, tok_lo, tok_hi);
    } else if (M <= 4) {
        sk_moe_dyn_core_p<0, 4, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    } else {
        sk_moe_dyn_core_p<0, 8, false, INDIRECT>(code, W, q12, ds4, Y, N, K, M, row, tok_lo, tok_hi);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void k_moe_batched_gu_p(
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
