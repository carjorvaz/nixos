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

__device__ __forceinline__ float warp_reduce_sum(float val) {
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

// Grid: ((N * nb + 3) / 4), Block: 128 (each warp dequantizes one 256-elem block).
__global__ void k_dequant_q5_k_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 8;
    const int total_blocks = N * nb;
    if (blk_idx >= total_blocks) return;

    const int n = blk_idx / nb;
    const int b = blk_idx - n * nb;
    const uint8_t* blk = W + ((size_t)blk_idx) * 176;
    const float d = __half2float(*reinterpret_cast<const half*>(blk));
    const float dmin = __half2float(*reinterpret_cast<const half*>(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    __half* out = dst + ((size_t)n * K + b * 256);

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

__global__ void k_dequant_q8_0_f16(
    const uint8_t* __restrict__ W,
    __half* __restrict__ dst,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;

    const uint8_t* blk = W + (size_t)blk_idx * 34;
    const float d = __half2float(*reinterpret_cast<const half*>(blk));
    const int8_t q = *reinterpret_cast<const int8_t*>(blk + 2 + lane);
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

__global__ void k_dequant_bf16_f16(
    const uint16_t* __restrict__ W,
    __half* __restrict__ dst,
    int total_elems
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        dst[idx] = __float2half(bf16_to_f32(W[idx]));
    }
}

__global__ void k_gemv_f32_f32(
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
    for (int k = lane; k < K; k += 32) {
        acc += w_row[k] * x_row[k];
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
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

// -----------------------------------------------------------------------------
// RMSNorm, RoPE (YaRN NORM), mHC, Engram, SwiGLU-clamp, MoE Router
// -----------------------------------------------------------------------------

// Grid: (rows), Block: 256.
__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[8];
    const int r = blockIdx.x;
    if (r >= rows) return;

    const float* xr = x + (size_t)r * dim;
    float* yr = y + (size_t)r * dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            s_sum[0] = rsqrtf(v / (float)dim + eps);
        }
    }
    __syncthreads();
    const float scale = s_sum[0];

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

    for (int e = lane; e < n_exp; e += 32) {
        const float lv = row[e];
        const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
        const float pr = sqrtf(sp);
        s_probs[e] = pr;
        s_sel[e] = pr + ((bias != nullptr) ? bias[e] : 0.0f);
    }
    __syncwarp();

    if (lane == 0) {
        float w_sum = 0.0f;
        uint32_t ids[16];
        float wts[16];
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < n_exp; ++e) {
                const float v = s_sel[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            s_sel[best_e] = -1e38f;
            ids[k] = (uint32_t)best_e;
            const float pr = s_probs[best_e];
            wts[k] = pr;
            w_sum += pr;
        }
        const float denom = w_sum + 1e-20f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[t * top_k + k] = ids[k];
            out_weights[t * top_k + k] = (wts[k] / denom) * w_scale;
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
// Supports optional cand_blocks filtering (cand_blocks != nullptr).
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
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= nt || j >= max_n_comp) return;

    if (j >= n_visible[t]) {
        scores[(size_t)t * max_n_comp + j] = -INFINITY;
        return;
    }

    if (cand_blocks != nullptr) {
        const int blk = j / cand_bs;
        const int* cb = cand_blocks + (size_t)t * n_cand_blocks;
        bool ok = false;
        for (int b = 0; b < n_cand_blocks; ++b) {
            if (cb[b] == blk) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            scores[(size_t)t * max_n_comp + j] = -INFINITY;
            return;
        }
    }

    const __half* ik = comp_cache + (size_t)j * comp_stride + head_dim;
    const float* iq_t = iq + (size_t)t * n_ih * idx_dim;
    const float* iw_t = iw + (size_t)t * n_ih;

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

// Level-1 candidate block selection (layer 20): 1 thread per token or 1 block per token.
// Grid: (nt), Block: 256.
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

    // For <= 32768 tokens / 8 = 4096 blocks, store block max scores in shared memory.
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

    // Thread 0 extracts k_keep top blocks (for <= 4096 blocks & <= 2048 keep, fast or bitonic; if n_blk_vis <= k_keep just emit 0..n_blk_vis-1).
    if (threadIdx.x == 0) {
        int32_t* out = cand_blocks_out + (size_t)t * n_cand_out;
        if (n_blk_vis <= top_k_blocks) {
            for (int b = 0; b < n_blk_vis; ++b) out[b] = b;
            for (int b = n_blk_vis; b < n_cand_out; ++b) out[b] = -1;
        } else {
            for (int k = 0; k < k_keep; ++k) {
                int best_b = -1;
                float best_v = -INFINITY;
                for (int b = 0; b < n_blk_vis; ++b) {
                    if (bmax[b] > best_v) {
                        best_v = bmax[b];
                        best_b = b;
                    }
                }
                if (best_b < 0) break;
                bmax[best_b] = -INFINITY;
                out[k] = best_b;
            }
            for (int k = k_keep; k < n_cand_out; ++k) out[k] = -1;
        }
    }
}

// Select top-k sorted ascending per token from scores[t, 0..max_n_comp].
// Parallel reduction across 256 threads per token (fast for max_n_comp <= 32K, top_k <= 512).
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

    __shared__ float s_best_v[8];
    __shared__ int32_t s_best_j[8];
    __shared__ int32_t s_picked[512];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Copy scores slice or read directly; mark picked in bitset? For nv <= 32768, 32768 bits = 4 KB!
    __shared__ uint32_t s_used[1024]; // supports up to 32768 compressed rows!
    const int n_words = (nv + 31) >> 5;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        s_used[w] = 0u;
    }
    __syncthreads();

    const float* sc = scores + (size_t)t * max_n_comp;
    for (int k = 0; k < k_sel; ++k) {
        float loc_v = -INFINITY;
        int32_t loc_j = -1;
        for (int j = threadIdx.x; j < nv; j += blockDim.x) {
            if (((s_used[j >> 5] >> (j & 31)) & 1u) == 0u) {
                const float v = sc[j];
                if (v > loc_v || (v == loc_v && (loc_j < 0 || j < loc_j))) {
                    loc_v = v;
                    loc_j = j;
                }
            }
        }
        // Warp max with smallest-index tiebreak
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, loc_v, off);
            const int32_t oj = __shfl_xor_sync(0xffffffffu, loc_j, off);
            if (ov > loc_v || (ov == loc_v && oj >= 0 && (loc_j < 0 || oj < loc_j))) {
                loc_v = ov;
                loc_j = oj;
            }
        }
        if (lane == 0) {
            s_best_v[warp] = loc_v;
            s_best_j[warp] = loc_j;
        }
        __syncthreads();

        if (warp == 0) {
            float v = (lane < 8) ? s_best_v[lane] : -INFINITY;
            int32_t j = (lane < 8) ? s_best_j[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, off);
                const int32_t oj = __shfl_xor_sync(0xffffffffu, j, off);
                if (ov > v || (ov == v && oj >= 0 && (j < 0 || oj < j))) {
                    v = ov;
                    j = oj;
                }
            }
            if (lane == 0) {
                s_best_j[0] = j;
                if (j >= 0) {
                    s_used[j >> 5] |= (1u << (j & 31));
                }
                s_picked[k] = j;
            }
        }
        __syncthreads();
    }

    // Sort s_picked[0..k_sel] ascending (parallel odd-even / insertion by thread 0 -> 512 elements take ~2 us; or bitonic!).
    // Extract sorted order directly from bitset s_used? Wait: only valid if > -inf! If -inf slots picked, filter >= 0:
    if (threadIdx.x == 0) {
        // Simple insertion sort of 512 elements in shared memory
        for (int i = 1; i < k_sel; ++i) {
            const int32_t key = s_picked[i];
            int j = i - 1;
            while (j >= 0 && s_picked[j] > key) {
                s_picked[j + 1] = s_picked[j];
                --j;
            }
            s_picked[j + 1] = key;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < k_sel; i += blockDim.x) {
        out[i] = s_picked[i];
    }
}

// Unified SWA + sparse compressed K==V attention with attn_sinks.
// 1 warp (32 threads) per (head, token). head_dim == 512 -> 16 floats/lane (8 x __half2).
// Grid: (n_head, nt), Block: 32.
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
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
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

    float m = attn_sinks[h];
    float l = 1.0f;

    const int cur_pos = pos[t];
    const int raw_start = max(0, cur_pos - swa_window + 1);

    for (int p = raw_start; p <= cur_pos; ++p) {
        const __half2* k2 = reinterpret_cast<const __half2*>(raw_ring + (size_t)(p % raw_ring_size) * head_dim);
        float k_r[16];
        float dp = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float2 kf = __half22float2(k2[u * 32 + lane]);
            k_r[2 * u]     = kf.x;
            k_r[2 * u + 1] = kf.y;
            dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
        }
        const float score = warp_reduce_sum(dp) * kq_scale;
        const float m_new = fmaxf(m, score);
        const float exp_m = expf(m - m_new);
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
        for (int idx = 0; idx < lim; ++idx) {
            const int row = row_ids[idx];
            if (row < 0) continue;
            const __half2* k2 = reinterpret_cast<const __half2*>(comp_cache + (size_t)row * comp_stride);
            float k_r[16];
            float dp = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 kf = __half22float2(k2[u * 32 + lane]);
                k_r[2 * u]     = kf.x;
                k_r[2 * u + 1] = kf.y;
                dp += q_r[2 * u] * kf.x + q_r[2 * u + 1] * kf.y;
            }
            const float score = warp_reduce_sum(dp) * kq_scale;
            const float m_new = fmaxf(m, score);
            const float exp_m = expf(m - m_new);
            const float exp_s = expf(score - m_new);
            l = l * exp_m + exp_s;
            m = m_new;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                acc[d] = acc[d] * exp_m + k_r[d] * exp_s;
            }
        }
    }

    const float inv_l = 1.0f / l;
    float* out_ptr = out + ((size_t)t * n_head + h) * head_dim;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int d = (u * 32 + lane) * 2;
        out_ptr[d]     = acc[2 * u] * inv_l;
        out_ptr[d + 1] = acc[2 * u + 1] * inv_l;
    }
}

} // extern "C"
