#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

struct __align__(8) block_q8_1_qw {
    float2 ds;
    int8_t qs[32];
};

struct __align__(8) MoeTopKDesc {
    uint64_t g_ptrs[16];
    uint64_t u_ptrs[16];
    uint64_t d_ptrs[16];
    float weights[16];
    int n_hits;
    int pad0;
};

struct __align__(8) MoeGroupDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int m_cnt;
    int mid_base;
    int tok_ids[4];
    float weights[4];
};

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum8(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_exact(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ uint32_t load_u32_ldg_aligned2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ int apply_sign4_i8(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return (int)((g ^ mask) + ones);
}

__device__ __forceinline__ uint32_t parity_sign8(uint32_t s7) {
    const uint32_t p = (0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u;
    return s7 | (p << 4);
}

__device__ __forceinline__ int dp8_iq2_s7(uint2 gv, uint32_t s7, int2 q8, int acc) {
    const uint32_t s_lo = s7 & 0x0fu;
    const uint32_t s_hi = (s7 >> 4) | ((0x34cb0u >> ((s7 ^ (s7 >> 4)) & 15u)) & 8u);
    return __dp4a(apply_sign4_i8(gv.x, s_lo), q8.x,
           __dp4a(apply_sign4_i8(gv.y, s_hi), q8.y, acc));
}

__device__ __forceinline__ int dp8_iq2_s8(uint2 gv, uint32_t s8, int2 q8, int acc) {
    return __dp4a(apply_sign4_i8(gv.x, s8 & 0x0fu), q8.x,
           __dp4a(apply_sign4_i8(gv.y, (s8 >> 4) & 0x0fu), q8.y, acc));
}

__device__ __forceinline__ void qwen4_rope_cs(int pos, int pair, int n_rot, float theta, float& c, float& s) {
    const double exp_arg = -2.0 * (double)pair / (double)n_rot;
    const double freq = pow((double)theta, exp_arg);
    const double two_pi = 6.283185307179586476925286766559;
    const double inv_two_pi = 0.15915494309189533576888376337251;
    const double angle_d = (double)pos * freq;
    const double turns = rint(angle_d * inv_two_pi);
    const float angle = (float)(angle_d - turns * two_pi);
    __sincosf(angle, &s, &c);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int pack_iq4nl_4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    const uint32_t w0 = (uint8_t)c_kvalues_iq4nl[b0];
    const uint32_t w1 = (uint8_t)c_kvalues_iq4nl[b1];
    const uint32_t w2 = (uint8_t)c_kvalues_iq4nl[b2];
    const uint32_t w3 = (uint8_t)c_kvalues_iq4nl[b3];
    return (int)(w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
}

__device__ __forceinline__ void store_dequant8_f16_s8(
    __half* dst, uint2 gv, uint32_t s8, float db
) {
    const uint32_t w0 = (uint32_t)apply_sign4_i8(gv.x, s8 & 0x0fu);
    const uint32_t w1 = (uint32_t)apply_sign4_i8(gv.y, (s8 >> 4) & 0x0fu);
    __align__(16) __half2 p[4];
    p[0] = __floats2half2_rn(db * (float)(int8_t)(w0 & 0xffu), db * (float)(int8_t)((w0 >> 8) & 0xffu));
    p[1] = __floats2half2_rn(db * (float)(int8_t)((w0 >> 16) & 0xffu), db * (float)(int8_t)((w0 >> 24) & 0xffu));
    p[2] = __floats2half2_rn(db * (float)(int8_t)(w1 & 0xffu), db * (float)(int8_t)((w1 >> 8) & 0xffu));
    p[3] = __floats2half2_rn(db * (float)(int8_t)((w1 >> 16) & 0xffu), db * (float)(int8_t)((w1 >> 24) & 0xffu));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void store_dequant8_f16_s7(
    __half* dst, uint2 gv, uint32_t s7, float db
) {
    store_dequant8_f16_s8(dst, gv, parity_sign8(s7), db);
}

extern "C" {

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

    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(q8_1_out) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        __align__(8) __half2 h[2];
        h[0] = __floats2half2_rn(v.x, v.y);
        h[1] = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int i = idx; i < n; ++i) dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void k_scale_inplace(float* __restrict__ dst, float scale, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] *= scale;
}

__global__ void k_split_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst_a,
    float* __restrict__ dst_b,
    int M, int cols_a, int cols_b
) {
    const int total = cols_a + cols_b;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * total) return;
    const int t = idx / total;
    const int c = idx - t * total;
    if (c < cols_a) {
        dst_a[(size_t)t * cols_a + c] = src[idx];
    } else {
        dst_b[(size_t)t * cols_b + (c - cols_a)] = src[idx];
    }
}

__global__ void k_gather_rows_f32_to_f16(
    const float* __restrict__ src_f32,
    const int* __restrict__ tok_ids,
    __half* __restrict__ dst_f16,
    int m_e, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= m_e * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = tok_ids[row];
    const float4 v = *reinterpret_cast<const float4*>(src_f32 + (size_t)t * D + (size_t)col4 * 4);
    __align__(8) __half2 h[2];
    h[0] = __floats2half2_rn(v.x, v.y);
    h[1] = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst_f16 + (size_t)row * D + (size_t)col4 * 4) =
        *reinterpret_cast<const uint2*>(h);
}

__global__ void k_scatter_add_rows_f32(
    const float* __restrict__ src_dn,
    const int* __restrict__ tok_ids,
    const float* __restrict__ wts,
    float* __restrict__ dst_accum,
    int m_e, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= m_e * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = tok_ids[row];
    const float w = (wts != nullptr) ? wts[row] : 1.0f;
    const float4 s = *reinterpret_cast<const float4*>(src_dn + (size_t)row * D + (size_t)col4 * 4);
    float4* dst_p = reinterpret_cast<float4*>(dst_accum + (size_t)t * D + (size_t)col4 * 4);
    float4 d = *dst_p;
    d.x = fmaf(s.x, w, d.x);
    d.y = fmaf(s.y, w, d.y);
    d.z = fmaf(s.z, w, d.z);
    d.w = fmaf(s.w, w, d.w);
    *dst_p = d;
}

__global__ void k_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out[idx] = siluf_fast(g) * up[idx];
    }
}

__global__ void k_swiglu_f32_to_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_f16,
    int n
) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = idx4 * 4;
    if (base + 3 < n) {
        const float4 g = *reinterpret_cast<const float4*>(gate + base);
        const float4 u = *reinterpret_cast<const float4*>(up + base);
        const __half2 h0 = __floats2half2_rn(siluf_fast(g.x) * u.x, siluf_fast(g.y) * u.y);
        const __half2 h1 = __floats2half2_rn(siluf_fast(g.z) * u.z, siluf_fast(g.w) * u.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(out_f16 + base) = packed;
    } else {
        for (int i = base; i < n && i < base + 4; ++i) {
            out_f16[i] = __float2half_rn(siluf_fast(gate[i]) * up[i]);
        }
    }
}

__global__ void k_swiglu_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint8_t* __restrict__ out_q8,
    int rows, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= rows * nb) return;

    const size_t idx = (size_t)blk_idx * 32 + lane;
    const float v = siluf_fast(gate[idx]) * up[idx];
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    const float sum_q = warp_reduce_sum((float)q);
    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int dim, float eps
) {
    __shared__ float s_sum[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
    }
}

__global__ void k_embed_repeat_hc4_f32(
    const float* __restrict__ src_emb,
    float* __restrict__ res_hc,
    int M, int D, int hc
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * hc * D;
    if (idx >= total) return;
    const int j = idx % D;
    const int t = idx / (hc * D);
    res_hc[idx] = src_emb[(size_t)t * D + j];
}

__global__ void k_hc_grouped_rmsnorm_q8_1(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    uint8_t* __restrict__ xn_q8,
    int M, int D, int hc, float eps
) {
    __shared__ float s_sum[8];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float* xr = res_hc + (size_t)tc * D;
    const float* wr = w_norm + (size_t)c * D;
    float* yr = xn_f32 + (size_t)tc * D;

    float ss = 0.0f;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 v = __ldg(xr4 + i);
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = xr[i];
            ss += v * v;
        }
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    const int nb32 = D >> 5;
    if (xn_q8 == nullptr) {
        if ((D & 3) == 0) {
            const int d4 = D >> 2;
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const float4* wr4 = reinterpret_cast<const float4*>(wr);
            float4* yr4 = reinterpret_cast<float4*>(yr);
            for (int i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 xv = __ldg(xr4 + i);
                const float4 wv = __ldg(wr4 + i);
                yr4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
            }
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                yr[i] = xr[i] * inv * wr[i];
            }
        }
        return;
    }
    block_q8_1_qw* qr = reinterpret_cast<block_q8_1_qw*>(xn_q8) + (size_t)tc * nb32;
    const int n_warps = blockDim.x >> 5;
    for (int blk = warp; blk < nb32; blk += n_warps) {
        const int i = blk * 32 + lane;
        const float v = xr[i] * inv * wr[i];
        yr[i] = v;
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = qr + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_hc_silu_scale_split(
    const float* __restrict__ raw,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int M, int hc_lr, int hc, int fused_stride
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M) return;
    const float inv_hc = 1.0f / (float)hc;
    if (i < hc_lr) {
        const float v = raw[(size_t)t * fused_stride + i] * inv_hc;
        lo_out[(size_t)t * hc_lr + i] = siluf_fast(v);
    } else if (inject_out != nullptr && i < hc_lr + hc) {
        const int c = i - hc_lr;
        inject_out[(size_t)t * hc + c] = raw[(size_t)t * fused_stride + i] * inv_hc;
    }
}

__global__ void k_hc_mix_q8_1(
    const float* __restrict__ xn_f32,
    const float* __restrict__ gate_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int M, int D, int hc
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb32 = D >> 5;
    if (blk_idx >= M * nb32) return;
    const int t = blk_idx / nb32;
    const int blk = blk_idx - t * nb32;
    const int j = blk * 32 + lane;
    const float inv_hc = 1.0f / (float)hc;
    float acc = 0.0f;
    const size_t base = (size_t)t * (size_t)hc * D + j;
    for (int c = 0; c < hc; ++c) {
        const size_t off = base + (size_t)c * D;
        acc += xn_f32[off] * sigmoidf_fast(gate_f32[off]);
    }
    const float v = acc * inv_hc;
    if (mixed_f32 != nullptr) mixed_f32[(size_t)t * D + j] = v;
    if (mixed_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk_idx;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_combine_inplace(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int M, int D, int hc
) {
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const float w = 2.0f * sigmoidf_fast(__ldg(inject + tc));
    float* rr = res_hc + (size_t)tc * D;
    const float* br = block_out + (size_t)t * D;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        float4* rr4 = reinterpret_cast<float4*>(rr);
        const float4* br4 = reinterpret_cast<const float4*>(br);
        for (int j4 = threadIdx.x; j4 < d4; j4 += blockDim.x) {
            float4 rv = rr4[j4];
            const float4 bv = __ldg(br4 + j4);
            rv.x = fmaf(w, bv.x, rv.x);
            rv.y = fmaf(w, bv.y, rv.y);
            rv.z = fmaf(w, bv.z, rv.z);
            rv.w = fmaf(w, bv.w, rv.w);
            rr4[j4] = rv;
        }
    } else {
        for (int j = threadIdx.x; j < D; j += blockDim.x) {
            rr[j] = fmaf(w, __ldg(br + j), rr[j]);
        }
    }
}

__global__ void k_hc_combine_grouped_rmsnorm_q8_1(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    uint8_t* __restrict__ xn_q8,
    int M, int D, int hc, float eps
) {
    __shared__ float s_sum[8];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float w_inj = 2.0f * sigmoidf_fast(inject[tc]);
    float* rr = res_hc + (size_t)tc * D;
    const float* br = block_out + (size_t)t * D;
    const float* wr = w_norm + (size_t)c * D;
    float* yr = xn_f32 + (size_t)tc * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = rr[i] + w_inj * br[i];
        rr[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    const int nb32 = D >> 5;
    if (xn_q8 == nullptr) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yr[i] = rr[i] * inv * wr[i];
        }
        return;
    }
    block_q8_1_qw* qr = reinterpret_cast<block_q8_1_qw*>(xn_q8) + (size_t)tc * nb32;
    const int n_warps = blockDim.x >> 5;
    for (int blk = warp; blk < nb32; blk += n_warps) {
        const int i = blk * 32 + lane;
        const float v = rr[i] * inv * wr[i];
        yr[i] = v;
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = qr + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_ple_norm_dot_gate(
    const float* __restrict__ ple_key_raw,
    const float* __restrict__ res_hc,
    const float* __restrict__ ple_val,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int M, int D, int hc, float eps
) {
    __shared__ float s_buf[3][8];
    const int tc = blockIdx.x;
    if (tc >= M * hc) return;
    const int t = tc / hc;
    const int c = tc - t * hc;
    const float* kr = ple_key_raw + (size_t)tc * D;
    const float* qr = res_hc + (size_t)tc * D;
    const float* vr = ple_val + (size_t)t * D;
    const float* wk = w_norm_key + (size_t)c * D;
    const float* wq = w_norm_query + (size_t)c * D;
    const float* wc = w_norm_conv + (size_t)c * D;
    float* go = gated_out + (size_t)tc * D;
    float* no = normed_out + (size_t)tc * D;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float kv = kr[i];
        const float qv = qr[i];
        const float vv = vr[i];
        sk += kv * kv;
        sq += qv * qv;
        sv += vv * vv;
    }
    sk = warp_reduce_sum(sk);
    sq = warp_reduce_sum(sq);
    sv = warp_reduce_sum(sv);
    if (lane == 0) {
        s_buf[0][warp] = sk;
        s_buf[1][warp] = sq;
        s_buf[2][warp] = sv;
    }
    __syncthreads();
    if (warp == 0) {
        float tk = (lane < n_warps) ? s_buf[0][lane] : 0.0f;
        float tq = (lane < n_warps) ? s_buf[1][lane] : 0.0f;
        float tv = (lane < n_warps) ? s_buf[2][lane] : 0.0f;
        tk = warp_reduce_sum(tk);
        tq = warp_reduce_sum(tq);
        tv = warp_reduce_sum(tv);
        if (lane == 0) {
            s_buf[0][0] = rsqrtf(tk / (float)D + eps);
            s_buf[1][0] = rsqrtf(tq / (float)D + eps);
            s_buf[2][0] = tv;
        }
    }
    __syncthreads();
    const float inv_k = s_buf[0][0];
    const float inv_q = s_buf[1][0];
    const float val_ss = s_buf[2][0];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float kn = kr[i] * inv_k * wk[i];
        const float qn = qr[i] * inv_q * wq[i];
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_buf[0][warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = (lane < n_warps) ? s_buf[0][lane] : 0.0f;
        td = warp_reduce_sum(td);
        if (lane == 0) {
            const float s_val = td * rsqrtf((float)D);
            const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
            const float g = sigmoidf_fast(sgn * sqrtf(fmaxf(fabsf(s_val), 1e-6f)));
            s_buf[0][0] = g;
            s_buf[1][0] = rsqrtf((val_ss * g * g) / (float)D + eps);
        }
    }
    __syncthreads();
    const float gate = s_buf[0][0];
    const float inv_g = s_buf[1][0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float gv = vr[i] * gate;
        go[i] = gv;
        no[i] = gv * inv_g * wc[i];
    }
}

__global__ void k_ple_dilated_conv_add(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    float* __restrict__ hist_state,
    float* __restrict__ res_hc,
    int M, int ch_total
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_total) return;
    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];

    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        h[k] = hist_state[(size_t)k * ch_total + ch];
    }

    for (int t = 0; t < M; ++t) {
        const size_t off = (size_t)t * ch_total + ch;
        const float cur = normed[off];
        const float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        res_hc[off] += gated[off] + siluf_fast(conv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = cur;
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        hist_state[(size_t)k * ch_total + ch] = h[k];
    }
}

__global__ void k_gdn_conv1d_silu(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    int M, int conv_ch
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch) return;
    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];
    float s0 = conv_state[(size_t)0 * conv_ch + ch];
    float s1 = conv_state[(size_t)1 * conv_ch + ch];
    float s2 = conv_state[(size_t)2 * conv_ch + ch];

    for (int t = 0; t < M; ++t) {
        const size_t off = (size_t)t * conv_ch + ch;
        const float x = qkv_in[off];
        const float c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[off] = siluf_fast(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    conv_state[(size_t)0 * conv_ch + ch] = s0;
    conv_state[(size_t)1 * conv_ch + ch] = s1;
    conv_state[(size_t)2 * conv_ch + ch] = s2;
}

__global__ void k_gdn_l2norm_qk_and_gates(
    float* __restrict__ qkv_silu,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int M, int H_k, int H_v, int conv_ch, float eps
) {
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;

    if (item < 2 * H_k) {
        const int is_k = item >= H_k ? 1 : 0;
        const int hk = is_k ? (item - H_k) : item;
        float* vec = qkv_silu + (size_t)t * conv_ch + (size_t)(is_k * H_k + hk) * 128;
        const float v = vec[tid];
        float ss = warp_reduce_sum(v * v);
        __shared__ float s_w[4];
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot + eps);
        }
        __syncthreads();
        vec[tid] = v * s_w[0];
    } else if (item == 2 * H_k && tid < H_v) {
        const int hv = tid;
        const size_t off = (size_t)t * H_v + hv;
        beta_out[off] = sigmoidf_fast(beta_raw[off]);
        const float a = alpha_raw[off] + dt_bias[hv];
        g_out[off] = softplusf_exact(a) * ssm_a[hv];
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_state_update_step(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int tok_idx, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];

    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const float* q_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)hk * 128;
    const float* k_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(H_k + hk) * 128;
    const float* v_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(2 * H_k + hv) * 128;

    if (threadIdx.x < 128) {
        s_q[threadIdx.x] = q_ptr[threadIdx.x];
        s_k[threadIdx.x] = k_ptr[threadIdx.x];
    }
    __syncthreads();

    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;
    const float decay = expf(g_arr[(size_t)tok_idx * H_v + hv]);
    const float beta = beta_arr[(size_t)tok_idx * H_v + hv];

    float* S_h = S_state + (size_t)hv * 16384;
    float s_reg[16];
    float sk_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        const float sv = S_h[(size_t)i * 128 + j] * decay;
        s_reg[r] = sv;
        sk_part = fmaf(sv, s_k[i], sk_part);
    }
    s_red[r_grp][j_loc] = sk_part;
    __syncthreads();

    if (r_grp == 0) {
        float sk = 0.0f;
        #pragma unroll
        for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
        s_red[0][j_loc] = (v_ptr[j] - sk) * beta;
    }
    __syncthreads();

    const float delta = s_red[0][j_loc];
    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        const float sv = fmaf(s_k[i], delta, s_reg[r]);
        S_h[(size_t)i * 128 + j] = sv;
        o_part = fmaf(sv, s_q[i], o_part);
    }
    s_red[r_grp][j_loc] = o_part;
    __syncthreads();

    if (r_grp == 0) {
        float ov = 0.0f;
        #pragma unroll
        for (int rg = 0; rg < 8; ++rg) ov += s_red[rg][j_loc];
        o_out[(size_t)tok_idx * (size_t)H_v * 128 + (size_t)hv * 128 + j] = ov * 0.08838834764831845f;
    }
}

__global__ void k_gdn_wy_prep_chunk(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ g_cs_out,
    __half* __restrict__ k_beta_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ q_f16,
    __half* __restrict__ v_beta_f16,
    int M, int chunk_start, int chunk_len, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);

    __shared__ float s_g[64];
    if (tid < 64) {
        const int t = chunk_start + tid;
        s_g[tid] = (tid < chunk_len && t < M) ? g_arr[(size_t)t * H_v + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            g_cs_out[(size_t)hv * 64 + i] = acc;
        }
    }
    __syncthreads();

    const size_t base = (size_t)hv * 64 * 128;
    for (int i = 0; i < 64; ++i) {
        const int t = chunk_start + i;
        const size_t dst = base + (size_t)i * 128 + tid;
        if (i < chunk_len && t < M) {
            const float b = beta_arr[(size_t)t * H_v + hv];
            const float kv = qkv_silu[(size_t)t * conv_ch + (size_t)(H_k + hk) * 128 + tid];
            const float qv = qkv_silu[(size_t)t * conv_ch + (size_t)hk * 128 + tid];
            const float vv = qkv_silu[(size_t)t * conv_ch + (size_t)(2 * H_k + hv) * 128 + tid];
            k_beta_f16[dst] = __float2half_rn(kv * b);
            k_f16[dst] = __float2half_rn(kv);
            q_f16[dst] = __float2half_rn(qv * 0.08838834764831845f);
            v_beta_f16[dst] = __float2half_rn(vv * b);
        } else {
            const __half z = __float2half_rn(0.0f);
            k_beta_f16[dst] = z;
            k_f16[dst] = z;
            q_f16[dst] = z;
            v_beta_f16[dst] = z;
        }
    }
}

__global__ void __launch_bounds__(64, 4) k_gdn_wy_tri_inv_64(
    const float* __restrict__ kk_raw,
    const float* __restrict__ g_cs,
    __half* __restrict__ T_f16,
    int H_v
) {
    __shared__ float s_T[64][65];
    const int hv = blockIdx.x;
    const int col = threadIdx.x;
    if (hv >= H_v) return;
    const float* kk = kk_raw + (size_t)hv * 4096;
    const float* gc = g_cs + (size_t)hv * 64;

    const float g_col = gc[col];
    for (int i = 0; i < 64; ++i) {
        if (i == col) {
            s_T[i][col] = 1.0f;
        } else if (i > col) {
            s_T[i][col] = kk[i * 64 + col] * expf(gc[i] - g_col);
        } else {
            s_T[i][col] = 0.0f;
        }
    }
    __syncthreads();

    for (int i = 1; i < 64; ++i) {
        float val = 0.0f;
        if (col < i) {
            val = -s_T[i][col];
            for (int m = col + 1; m < i; ++m) {
                val = fmaf(-s_T[i][m], s_T[m][col], val);
            }
        }
        __syncthreads();
        if (col < i) s_T[i][col] = val;
        __syncthreads();
    }

    __half* out = T_f16 + (size_t)hv * 4096;
    for (int i = 0; i < 64; ++i) {
        out[i * 64 + col] = __float2half_rn(s_T[i][col]);
    }
}

__global__ void k_gdn_wy_scale_for_state(
    const __half* __restrict__ k_beta_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ q_f16,
    const float* __restrict__ g_cs,
    __half* __restrict__ kb_exp_f16,
    __half* __restrict__ k_tail_exp_f16,
    __half* __restrict__ q_exp_f16,
    int H_v
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const float* gc = g_cs + (size_t)hv * 64;
    const float g_last = gc[63];
    const size_t base = (size_t)hv * 64 * 128;
    for (int i = 0; i < 64; ++i) {
        const float eg = expf(gc[i]);
        const float et = expf(g_last - gc[i]);
        const size_t off = base + (size_t)i * 128 + tid;
        kb_exp_f16[off] = __float2half_rn(__half2float(k_beta_f16[off]) * eg);
        k_tail_exp_f16[off] = __float2half_rn(__half2float(k_f16[off]) * et);
        q_exp_f16[off] = __float2half_rn(__half2float(q_f16[off]) * eg);
    }
}

__global__ void k_gdn_wy_mask_qk_decay(
    const float* __restrict__ qk_raw,
    const float* __restrict__ g_cs,
    __half* __restrict__ qk_masked_f16,
    int H_v
) {
    const int hv = blockIdx.x;
    const int idx = threadIdx.x;
    if (hv >= H_v) return;
    const float* gc = g_cs + (size_t)hv * 64;
    const float* src = qk_raw + (size_t)hv * 4096;
    __half* dst = qk_masked_f16 + (size_t)hv * 4096;
    for (int k = idx; k < 4096; k += blockDim.x) {
        const int i = k >> 6;
        const int j = k & 63;
        const float v = (i >= j) ? (src[k] * expf(gc[i] - gc[j])) : 0.0f;
        dst[k] = __float2half_rn(v);
    }
}

__global__ void k_gdn_wy_sub_to_f16(
    const float* __restrict__ u_f32,
    const float* __restrict__ ws_f32,
    __half* __restrict__ v_new_f16,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) v_new_f16[idx] = __float2half_rn(u_f32[idx] - ws_f32[idx]);
}

__global__ void k_gdn_wy_finish_chunk(
    const float* __restrict__ o_inter,
    const float* __restrict__ o_intra,
    float* __restrict__ o_out,
    const float* __restrict__ dS,
    const float* __restrict__ g_cs,
    float* __restrict__ S_state,
    int M, int chunk_start, int chunk_len, int H_v
) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    if (hv >= H_v) return;
    const float decay = expf(g_cs[(size_t)hv * 64 + 63]);
    float* S_h = S_state + (size_t)hv * 16384;
    const float* dS_h = dS + (size_t)hv * 16384;
    for (int k = tid; k < 16384; k += blockDim.x) {
        S_h[k] = fmaf(S_h[k], decay, dS_h[k]);
    }
    const float* oi_h = o_inter + (size_t)hv * 64 * 128;
    const float* oa_h = o_intra + (size_t)hv * 64 * 128;
    for (int k = tid; k < chunk_len * 128; k += blockDim.x) {
        const int i = k >> 7;
        const int j = k & 127;
        const int t = chunk_start + i;
        if (t < M) {
            o_out[(size_t)t * (size_t)H_v * 128 + (size_t)hv * 128 + j] = oi_h[k] + oa_h[k];
        }
    }
}

__global__ void k_gdn_gated_rmsnorm_q8_1(
    const float* __restrict__ o_in,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8,
    int M, int H_v, float eps
) {
    __shared__ float s_w[4];
    const int th = blockIdx.x;
    if (th >= M * H_v) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* orow = o_in + (size_t)th * 128;
    const float* zrow = z_in + (size_t)th * 128;
    const float ov = orow[tid];
    float ss = warp_reduce_sum(ov * ov);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
    }
    __syncthreads();
    const float v = ov * s_w[0] * ssm_norm[tid] * sigmoidf_fast(zrow[tid]);
    if (y_f32 != nullptr) y_f32[(size_t)th * 128 + tid] = v;
    if (y_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(y_q8) + (size_t)th * 4 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_qsa_prep_qkv_write_q8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ kv_q8_base,
    int M, int start_pos, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = start_pos + t;

    if (item < H_q) {
        const int h = item;
        const float* src = q_full + (size_t)t * (size_t)H_q * (size_t)(2 * head_dim) + (size_t)h * (size_t)(2 * head_dim);
        const float qv = src[tid];
        const float gv = src[head_dim + tid];
        gate_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = gv;
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = qv * s_w[0] * q_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (rope_neox != 0) {
            if (tid < n_rot) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair];
                const float x1 = s_vec[pair + half_rot];
                out_v = (tid < half_rot) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            if (tid < n_rot) {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair * 2];
                const float x1 = s_vec[pair * 2 + 1];
                out_v = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        }
        q_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = out_v;
    } else if (item < H_q + H_kv) {
        const int hkv = item - H_q;
        const size_t row_stride = (size_t)H_kv * 2 * 272;
        uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;

        const float* ks = k_in + (size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim;
        const float kv = ks[tid];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = kv * s_w[0] * k_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float k_rot = s_vec[tid];
        if (rope_neox != 0) {
            if (tid < n_rot) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair];
                const float x1 = s_vec[pair + half_rot];
                k_rot = (tid < half_rot) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            if (tid < n_rot) {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                const float x0 = s_vec[pair * 2];
                const float x1 = s_vec[pair * 2 + 1];
                k_rot = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        }
        {
            const float amax = warp_reduce_max(fabsf(k_rot));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(k_rot * id);
            q = max(-127, min(127, q));
            uint8_t* kdst = cell + (size_t)hkv * 272;
            kdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)q;
            if (lane == 0) *reinterpret_cast<__half*>(kdst + warp * 34) = __float2half_rn(d);
        }
        {
            const float vv = v_in[(size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim + tid];
            const float amax = warp_reduce_max(fabsf(vv));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(vv * id);
            q = max(-127, min(127, q));
            uint8_t* vdst = cell + (size_t)(H_kv + hkv) * 272;
            vdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)q;
            if (lane == 0) *reinterpret_cast<__half*>(vdst + warp * 34) = __float2half_rn(d);
        }
    }
}

__global__ void k_qsa_idx_prep_q_and_pool_k(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_out,
    float* __restrict__ q_idx_out,
    int M, int start_pos, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int pos = start_pos + t;

    if (item < 4) {
        const float v = q_idx_raw[(size_t)t * 512 + (size_t)item * 128 + tid];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
        __syncthreads();
        s_vec[tid] = v * s_w[0] * idx_q_norm[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        q_idx_out[(size_t)t * 512 + (size_t)item * 128 + tid] = out_v;
    } else if (item == 4 && t == 0) {
        for (int s_i = 0; s_i < M; ++s_i) {
            const int p = start_pos + s_i;
            const int slot = p & 3;
            k_raw_ring[(size_t)slot * 128 + tid] = k_idx_raw[(size_t)s_i * 128 + tid];
            __syncthreads();
            if (slot == 3) {
                const int b = p >> 2;
                const float mean_v = 0.25f * (
                    k_raw_ring[0 * 128 + tid] + k_raw_ring[1 * 128 + tid] +
                    k_raw_ring[2 * 128 + tid] + k_raw_ring[3 * 128 + tid]
                );
                float ss = warp_reduce_sum(mean_v * mean_v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
                }
                __syncthreads();
                s_vec[tid] = mean_v * s_w[0] * idx_k_norm[tid];
                __syncthreads();
                const int half_rot = n_rot >> 1;
                float out_v = s_vec[tid];
                if (tid < n_rot) {
                    if (rope_neox != 0) {
                        const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                                 : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
                    } else {
                        const int pair = tid >> 1;
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                                 : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
                    }
                }
                k_pool_out[(size_t)b * 128 + tid] = __float2half_rn(out_v);
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_blocks, int start_q_pos
) {
    __shared__ float s_q[4][128];
    const int qi = blockIdx.y;
    const float* qr = q_idx + (size_t)qi * 512;
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = qr[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;

    const int n_valid = (start_q_pos + qi + 1) >> 2;
    if (b >= n_valid) {
        if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = -1e30f;
        return;
    }

    const __half* kp = k_pool + (size_t)b * 128;
    float k0 = __half2float(__ldg(kp + lane));
    float k1 = __half2float(__ldg(kp + 32 + lane));
    float k2 = __half2float(__ldg(kp + 64 + lane));
    float k3 = __half2float(__ldg(kp + 96 + lane));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = s_q[h][lane] * k0 + s_q[h][32 + lane] * k1
                + s_q[h][64 + lane] * k2 + s_q[h][96 + lane] * k3;
        d = warp_reduce_sum(d);
        if (lane == 0) total += fmaxf(d, 0.0f);
    }
    if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = total;
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_pass1(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int n_in, int k_per_cta
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int tid = threadIdx.x;
    const int seg_start = blockIdx.x * 1024;
    for (int i = tid; i < 1024; i += 256) {
        const int g = seg_start + i;
        if (g < n_in) {
            s_sc[i] = in_scores[g];
            s_id[i] = (in_ids != nullptr) ? in_ids[g] : g;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int out_base = blockIdx.x * k_per_cta;
    for (int i = tid; i < k_per_cta; i += 256) {
        cand_scores[out_base + i] = s_sc[i];
        cand_ids[out_base + i] = s_id[i];
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_expand(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    int* __restrict__ out_cells,
    int n_in, int k_blk, int q_pos
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += 256) {
        if (i < n_in) {
            s_sc[i] = in_scores[i];
            s_id[i] = (in_ids != nullptr) ? in_ids[i] : i;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int base = 1024; base < n_in; base += 512) {
        for (int k = 2; k <= 1024; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < 1024; p += 256) {
                    const int ixj = p ^ j;
                    if (ixj > p) {
                        const bool dir = ((p & k) == 0);
                        const float va = s_sc[p], vb = s_sc[ixj];
                        const int ia = s_id[p], ib = s_id[ixj];
                        const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                                 : (va > vb || (va == vb && ia < ib));
                        if (swap_it) {
                            s_sc[p] = vb; s_id[p] = ib;
                            s_sc[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 512; i += 256) {
            const int src = base + i;
            if (src < n_in) {
                s_sc[512 + i] = in_scores[src];
                s_id[512 + i] = (in_ids != nullptr) ? in_ids[src] : src;
            } else {
                s_sc[512 + i] = -1e30f;
                s_id[512 + i] = -1;
            }
        }
        __syncthreads();
    }

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_blk; i += 256) {
        const int b = s_id[i];
        out_cells[i * 4 + 0] = (b >= 0) ? (b * 4 + 0) : -1;
        out_cells[i * 4 + 1] = (b >= 0) ? (b * 4 + 1) : -1;
        out_cells[i * 4 + 2] = (b >= 0) ? (b * 4 + 2) : -1;
        out_cells[i * 4 + 3] = (b >= 0) ? (b * 4 + 3) : -1;
    }
    const int tail_start = ((q_pos + 1) >> 2) << 2;
    const int tail_cnt = (q_pos + 1) - tail_start;
    if (tid < 3) {
        out_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_score_blocks_batch(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_q, int n_blocks, int start_q_pos
) {
    __shared__ float s_q[8][4][128];
    const int tid = threadIdx.x;
    const int tot_q = n_q * 512;
    for (int i = tid; i < tot_q; i += 256) {
        const int qi = i >> 9;
        const int rem = i & 511;
        s_q[qi][rem >> 7][rem & 127] = q_idx[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;

    const __half* kp = k_pool + (size_t)b * 128;
    const float k0 = __half2float(__ldg(kp + lane));
    const float k1 = __half2float(__ldg(kp + 32 + lane));
    const float k2 = __half2float(__ldg(kp + 64 + lane));
    const float k3 = __half2float(__ldg(kp + 96 + lane));

    for (int qi = 0; qi < n_q; ++qi) {
        const int n_valid = (start_q_pos + qi + 1) >> 2;
        if (b >= n_valid) {
            if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = -1e30f;
            continue;
        }
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = s_q[qi][h][lane] * k0 + s_q[qi][h][32 + lane] * k1
                    + s_q[qi][h][64 + lane] * k2 + s_q[qi][h][96 + lane] * k3;
            d = warp_reduce_sum(d);
            if (lane == 0) total += fmaxf(d, 0.0f);
        }
        if (lane == 0) scores_out[(size_t)qi * n_blocks + b] = total;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_pass1_batch(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int n_in, int in_stride, int k_per_cta, int out_stride
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    const float* qi_sc = in_scores + (size_t)qi * in_stride;
    const int* qi_id = (in_ids != nullptr) ? (in_ids + (size_t)qi * in_stride) : nullptr;
    const int seg_start = blockIdx.x * 1024;
    for (int i = tid; i < 1024; i += 256) {
        const int g = seg_start + i;
        if (g < n_in) {
            s_sc[i] = qi_sc[g];
            s_id[i] = (qi_id != nullptr) ? qi_id[g] : g;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = (size_t)qi * out_stride + (size_t)blockIdx.x * k_per_cta;
    for (int i = tid; i < k_per_cta; i += 256) {
        cand_scores[out_base + i] = s_sc[i];
        cand_ids[out_base + i] = s_id[i];
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_blks_batch(
    const float* __restrict__ in_scores,
    const int* __restrict__ in_ids,
    int* __restrict__ out_blks,
    int n_in, int in_stride, int k_blk
) {
    __shared__ float s_sc[1024];
    __shared__ int s_id[1024];
    const int qi = blockIdx.y;
    const int tid = threadIdx.x;
    const float* qi_sc = in_scores + (size_t)qi * in_stride;
    const int* qi_id = (in_ids != nullptr) ? (in_ids + (size_t)qi * in_stride) : nullptr;
    for (int i = tid; i < 1024; i += 256) {
        if (i < n_in) {
            s_sc[i] = qi_sc[i];
            s_id[i] = (qi_id != nullptr) ? qi_id[i] : i;
        } else {
            s_sc[i] = -1e30f;
            s_id[i] = -1;
        }
    }
    __syncthreads();

    for (int base = 1024; base < n_in; base += 512) {
        for (int k = 2; k <= 1024; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < 1024; p += 256) {
                    const int ixj = p ^ j;
                    if (ixj > p) {
                        const bool dir = ((p & k) == 0);
                        const float va = s_sc[p], vb = s_sc[ixj];
                        const int ia = s_id[p], ib = s_id[ixj];
                        const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                                 : (va > vb || (va == vb && ia < ib));
                        if (swap_it) {
                            s_sc[p] = vb; s_id[p] = ib;
                            s_sc[ixj] = va; s_id[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 512; i += 256) {
            const int src = base + i;
            if (src < n_in) {
                s_sc[512 + i] = qi_sc[src];
                s_id[512 + i] = (qi_id != nullptr) ? qi_id[src] : src;
            } else {
                s_sc[512 + i] = -1e30f;
                s_id[512 + i] = -1;
            }
        }
        __syncthreads();
    }

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 1024; p += 256) {
                const int ixj = p ^ j;
                if (ixj > p) {
                    const bool dir = ((p & k) == 0);
                    const float va = s_sc[p], vb = s_sc[ixj];
                    const int ia = s_id[p], ib = s_id[ixj];
                    const bool swap_it = dir ? (va < vb || (va == vb && ia > ib))
                                             : (va > vb || (va == vb && ia < ib));
                    if (swap_it) {
                        s_sc[p] = vb; s_id[p] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    int* dst = out_blks + (size_t)qi * k_blk;
    for (int i = tid; i < k_blk; i += 256) {
        dst[i] = (s_sc[i] > -1e29f) ? s_id[i] : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_splitk(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kv_q8_base,
    const int* __restrict__ cell_ids,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int H_q, int H_kv, int n_cells, int n_splits
) {
    __shared__ float s_q[256];
    __shared__ float s_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int hq = blockIdx.x;
    const int sp = blockIdx.y;
    if (hq >= H_q || sp >= n_splits) return;
    const int hkv = hq / (H_q / H_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_q[tid] = Q[(size_t)hq * 256 + tid] * 0.0625f;
    for (int w = 0; w < 8; ++w) s_o[w][tid] = 0.0f;
    __syncthreads();

    const int cells_per_split = (n_cells + n_splits - 1) / n_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int ci = c0 + warp; ci < c1; ci += 8) {
        const int pos = (cell_ids != nullptr) ? cell_ids[ci] : ci;
        if (pos < 0) continue;
        const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
        const uint8_t* kptr = cell + (size_t)hkv * 272;
        const uint8_t* vptr = cell + (size_t)(H_kv + hkv) * 272;

        float qk = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(kptr + b * 34)));
            const int8_t qk_b = (int8_t)__ldg(kptr + b * 34 + 2 + lane);
            qk = fmaf(s_q[b * 32 + lane], d * (float)qk_b, qk);
        }
        qk = warp_reduce_sum(qk);
        qk = __shfl_sync(0xffffffffu, qk, 0);

        const float m_new = fmaxf(m_w, qk);
        const float alpha = expf(m_w - m_new);
        const float p = expf(qk - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vptr + b * 34)));
            const int8_t vb = (int8_t)__ldg(vptr + b * 34 + 2 + lane);
            s_o[warp][b * 32 + lane] = fmaf(p, dv * (float)vb, s_o[warp][b * 32 + lane] * alpha);
        }
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    __syncthreads();

    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_tot = fmaxf(m_tot, s_m[w]);

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = s_l[w];
        if (lw > 0.0f) {
            const float sc = expf(s_m[w] - m_tot);
            l_tot += lw * sc;
            o_tot += s_o[w][tid] * sc;
        }
    }
    const size_t out_idx = ((size_t)hq * n_splits + sp);
    part_o[out_idx * 256 + tid] = o_tot;
    if (tid == 0) {
        part_ml[out_idx * 2 + 0] = m_tot;
        part_ml[out_idx * 2 + 1] = l_tot;
    }
}

__global__ void k_qsa_split_reduce_gate_q8(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8,
    int H_q, int n_splits
) {
    const int hq = blockIdx.x;
    if (hq >= H_q) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_tot = fmaxf(m_tot, part_ml[((size_t)hq * n_splits + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (size_t)hq * n_splits + sp;
        const float ls = part_ml[idx * 2 + 1];
        if (ls > 0.0f) {
            const float sc = expf(part_ml[idx * 2 + 0] - m_tot);
            l_tot += ls * sc;
            o_tot += part_o[idx * 256 + tid] * sc;
        }
    }
    const float base_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const float v = (gate != nullptr) ? (base_v * sigmoidf_fast(gate[(size_t)hq * 256 + tid])) : base_v;
    if (out_f32 != nullptr) out_f32[(size_t)hq * 256 + tid] = v;
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8) + (size_t)hq * 8 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void k_qsa_apply_gate_f32(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) attn_out[idx] *= sigmoidf_fast(gate[idx]);
}

__global__ void k_qsa_dequant_kv_tile_f16(
    const uint8_t* __restrict__ kv_q8_base,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int start_cell, int n_tile, int H_kv
) {
    const int ci = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    if (ci >= n_tile || hkv >= H_kv) return;
    const int pos = start_cell + ci;
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
    const int blk = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* kp = cell + (size_t)hkv * 272 + blk * 34;
    const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kp)));
    const float kv = dk * (float)(int8_t)__ldg(kp + 2 + lane);
    k_f16[((size_t)hkv * n_tile + ci) * 256 + tid] = __float2half_rn(kv);

    const uint8_t* vp = cell + (size_t)(H_kv + hkv) * 272 + blk * 34;
    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vp)));
    const float vv = dv * (float)(int8_t)__ldg(vp + 2 + lane);
    v_f16[((size_t)hkv * n_tile + ci) * 256 + tid] = __float2half_rn(vv);
}

__global__ void k_qsa_dequant_kv_indexed_f16(
    const uint8_t* __restrict__ kv_q8_base,
    const int* __restrict__ union_blks,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int u0, int n_tile, int H_kv, int max_kv_pos
) {
    const int ci = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    if (ci >= n_tile || hkv >= H_kv) return;
    const int blk_id = union_blks[u0 + (ci >> 2)];
    const int pos = (blk_id >= 0) ? (blk_id * 4 + (ci & 3)) : -1;
    const size_t dst_idx = ((size_t)hkv * n_tile + ci) * 256 + tid;
    if (pos < 0 || pos >= max_kv_pos) {
        const __half z = __float2half_rn(0.0f);
        k_f16[dst_idx] = z;
        v_f16[dst_idx] = z;
        return;
    }
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const uint8_t* cell = kv_q8_base + (size_t)pos * row_stride;
    const int blk = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* kp = cell + (size_t)hkv * 272 + blk * 34;
    const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kp)));
    const float kv = dk * (float)(int8_t)__ldg(kp + 2 + lane);
    k_f16[dst_idx] = __float2half_rn(kv);

    const uint8_t* vp = cell + (size_t)(H_kv + hkv) * 272 + blk * 34;
    const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vp)));
    const float vv = dv * (float)(int8_t)__ldg(vp + 2 + lane);
    v_f16[dst_idx] = __float2half_rn(vv);
}

__global__ void k_qsa_prefill_softmax_tile_masked(
    const float* __restrict__ s_tile,
    const uint32_t* __restrict__ cell_masks,
    __half* __restrict__ p_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_acc,
    float* __restrict__ l_acc,
    int M, int H_q, int n_k
) {
    __shared__ float s_w[8];
    const int hq = blockIdx.y;
    const int qi = blockIdx.x;
    if (hq >= H_q || qi >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t qbit = 1u << qi;
    const size_t row_idx = (size_t)hq * M + qi;
    const float* s_row = s_tile + row_idx * n_k;
    __half* p_row = p_f16 + row_idx * n_k;

    float local_max = -1e30f;
    for (int k = tid; k < n_k; k += 256) {
        if ((cell_masks[k] & qbit) != 0u) {
            local_max = fmaxf(local_max, s_row[k]);
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            const float m_prev = m_acc[row_idx];
            const float m_new = fmaxf(m_prev, m);
            const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;
            s_w[0] = m_new;
            s_w[1] = alpha;
            m_acc[row_idx] = m_new;
        }
    }
    __syncthreads();
    const float m_new = s_w[0];
    const float alpha = s_w[1];

    float local_sum = 0.0f;
    for (int k = tid; k < n_k; k += 256) {
        const float pv = ((cell_masks[k] & qbit) != 0u) ? expf(s_row[k] - m_new) : 0.0f;
        p_row[k] = __float2half_rn(pv);
        local_sum += pv;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_w[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float ls = (lane < 8) ? s_w[lane] : 0.0f;
        ls = warp_reduce_sum(ls);
        if (lane == 0) {
            l_acc[row_idx] = l_acc[row_idx] * alpha + ls;
        }
    }
    if (o_acc != nullptr) {
        o_acc[row_idx * 256 + tid] *= alpha;
    }
}

__global__ void k_qsa_prefill_softmax_tile(
    const float* __restrict__ s_tile,
    __half* __restrict__ p_f16,
    float* __restrict__ o_acc,
    float* __restrict__ m_acc,
    float* __restrict__ l_acc,
    float* __restrict__ alpha_out,
    int M, int H_q, int start_q_pos, int start_k_pos, int n_k
) {
    __shared__ float s_w[8];
    const int hq = blockIdx.y;
    const int qi = blockIdx.x;
    if (hq >= H_q || qi >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_pos = start_q_pos + qi;
    const size_t row_idx = (size_t)hq * M + qi;
    const float* s_row = s_tile + row_idx * n_k;
    __half* p_row = p_f16 + row_idx * n_k;

    float local_max = -1e30f;
    for (int k = tid; k < n_k; k += 256) {
        if (start_k_pos + k <= q_pos) {
            local_max = fmaxf(local_max, s_row[k]);
        }
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : -1e30f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            const float m_prev = m_acc[row_idx];
            const float m_new = fmaxf(m_prev, m);
            const float alpha = (m_prev > -1e29f) ? expf(m_prev - m_new) : 0.0f;
            s_w[0] = m_new;
            s_w[1] = alpha;
            m_acc[row_idx] = m_new;
            if (alpha_out != nullptr) alpha_out[row_idx] = alpha;
        }
    }
    __syncthreads();
    const float m_new = s_w[0];
    const float alpha = s_w[1];

    float local_sum = 0.0f;
    for (int k = tid; k < n_k; k += 256) {
        const float pv = (start_k_pos + k <= q_pos) ? expf(s_row[k] - m_new) : 0.0f;
        p_row[k] = __float2half_rn(pv);
        local_sum += pv;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_w[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float ls = (lane < 8) ? s_w[lane] : 0.0f;
        ls = warp_reduce_sum(ls);
        if (lane == 0) {
            l_acc[row_idx] = l_acc[row_idx] * alpha + ls;
        }
    }
    if (o_acc != nullptr) {
        o_acc[row_idx * 256 + tid] *= alpha;
    }
}

__global__ void k_qsa_prefill_finish_gate(
    const float* __restrict__ o_acc,
    const float* __restrict__ l_acc,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    int M, int H_q
) {
    const int qi = blockIdx.x;
    const int hq = blockIdx.y;
    const int tid = threadIdx.x;
    if (qi >= M || hq >= H_q) return;
    const size_t row_idx = (size_t)hq * M + qi;
    const float inv_l = (l_acc[row_idx] > 0.0f) ? (1.0f / l_acc[row_idx]) : 0.0f;
    const size_t dst = ((size_t)qi * H_q + hq) * 256 + tid;
    out_f32[dst] = o_acc[row_idx * 256 + tid] * inv_l * sigmoidf_fast(gate[dst]);
}

__global__ void k_mtp_prep_eh(
    const float* __restrict__ h_flat,
    const float* __restrict__ tok_emb,
    const float* __restrict__ w_hnorm,
    const float* __restrict__ w_enorm,
    float* __restrict__ eh_out,
    int D, int hc, float eps
) {
    __shared__ float s_w[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = hc * D;

    if (blockIdx.x == 0) {
        float ss = 0.0f;
        for (int i = tid; i < hc_dim; i += 256) {
            const float v = h_flat[i];
            ss += v * v;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)hc_dim + eps);
        }
        __syncthreads();
        const float inv = s_w[0];
        for (int i = tid; i < hc_dim; i += 256) {
            const int c = i / D;
            const int j = i - c * D;
            eh_out[(size_t)c * (2 * D) + D + j] = h_flat[i] * inv * w_hnorm[i];
        }
    } else if (blockIdx.x == 1) {
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float v = tok_emb[i];
            ss += v * v;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_w[0];
        for (int i = tid; i < D; i += 256) {
            const float ev = tok_emb[i] * inv * w_enorm[i];
            for (int c = 0; c < hc; ++c) {
                eh_out[(size_t)c * (2 * D) + i] = ev;
            }
        }
    }
}

__global__ void k_moe_route_softmax_topk(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int M, int E, int K_top
) {
    __shared__ float s_vals[512];
    __shared__ float s_w[8];
    __shared__ int s_idx[8];
    __shared__ float s_wsum;
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lr = logits + (size_t)t * E;

    float mx = -1e30f;
    for (int i = tid; i < E; i += 256) {
        const float v = lr[i];
        s_vals[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? s_w[lane] : -1e30f;
        gm = warp_reduce_max(gm);
        if (lane == 0) s_w[0] = gm;
    }
    __syncthreads();
    const float gmax = s_w[0];

    float sm = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float ev = expf(s_vals[i] - gmax);
        s_vals[i] = ev;
        sm += ev;
    }
    sm = warp_reduce_sum(sm);
    if (lane == 0) s_w[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? s_w[lane] : 0.0f;
        gs = warp_reduce_sum(gs);
        if (lane == 0) {
            s_w[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
            s_wsum = 0.0f;
        }
    }
    __syncthreads();
    const float inv_s = s_w[0];
    for (int i = tid; i < E; i += 256) s_vals[i] *= inv_s;
    __syncthreads();

    int* ids = out_ids + (size_t)t * K_top;
    float* wts = out_wts + (size_t)t * K_top;
    for (int k = 0; k < K_top; ++k) {
        float bv = -2.0f;
        int bi = 0x7fffffff;
        for (int i = tid; i < E; i += 256) {
            const float v = s_vals[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_w[warp] = bv;
            s_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_w[lane] : -2.0f;
            int wi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int oi = __shfl_down_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                ids[k] = wi;
                wts[k] = wv;
                s_vals[wi] = -2.0f;
                s_wsum += wv;
            }
        }
        __syncthreads();
    }
    if (tid < K_top) {
        const float inv_w = (s_wsum > 0.0f) ? (1.0f / s_wsum) : 1.0f;
        wts[tid] *= inv_w;
    }
}

__global__ void k_moe_build_resident_topk_desc(
    const int* __restrict__ eids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeTopKDesc* __restrict__ desc,
    int K_top
) {
    if (threadIdx.x == 0) {
        desc->n_hits = K_top;
        for (int k = 0; k < K_top; ++k) {
            const int e = eids[k];
            desc->g_ptrs[k] = g_table[e];
            desc->u_ptrs[k] = u_table[e];
            desc->d_ptrs[k] = d_table[e];
            desc->weights[k] = wts[k];
        }
    }
}

__global__ void k_moe_reduce_add_shexp(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    int n_hits, int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float acc = 0.0f;
    for (int h = 0; h < n_hits; ++h) {
        acc += tmp_down[(size_t)h * N + idx];
    }
    if (shexp_out != nullptr) {
        const float sg = (shexp_gate_scalar != nullptr) ? sigmoidf_fast(*shexp_gate_scalar) : 1.0f;
        acc += sg * shexp_out[idx];
    }
    dst_cur[idx] += acc;
}

__global__ void k_shexp_gate_add_mt(
    float* __restrict__ dst_cur,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalars,
    int M, int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    const int t = idx / D;
    dst_cur[idx] += sigmoidf_fast(shexp_gate_scalars[t]) * shexp_out[idx];
}

}

template<int MT>
__device__ __forceinline__ void gemv_f32_impl(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = __ldg(wr + k);
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = fmaf(wv, __ldg(X + (size_t)m * K + k), acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_f16_impl(
    const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const __half* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = __half2float(__ldg(wr + k));
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = fmaf(wv, __ldg(X + (size_t)m * K + k), acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_bf16_impl(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const uint16_t* wr = W + (size_t)n * K;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    const bool aligned16 = ((K & 7) == 0)
        && ((((uintptr_t)W | (uintptr_t)X) & 15u) == 0u);
    if (aligned16) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float w0 = bf16_to_f32((uint16_t)(wv.x & 0xffffu));
            const float w1 = bf16_to_f32((uint16_t)(wv.x >> 16));
            const float w2 = bf16_to_f32((uint16_t)(wv.y & 0xffffu));
            const float w3 = bf16_to_f32((uint16_t)(wv.y >> 16));
            const float w4 = bf16_to_f32((uint16_t)(wv.z & 0xffffu));
            const float w5 = bf16_to_f32((uint16_t)(wv.z >> 16));
            const float w6 = bf16_to_f32((uint16_t)(wv.w & 0xffffu));
            const float w7 = bf16_to_f32((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float* xm = X + (size_t)m * K + k;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                float s = fmaf(w0, x0.x, fmaf(w1, x0.y, acc[m]));
                s = fmaf(w2, x0.z, fmaf(w3, x0.w, s));
                s = fmaf(w4, x1.x, fmaf(w5, x1.y, s));
                acc[m] = fmaf(w6, x1.z, fmaf(w7, x1.w, s));
            }
        }
    } else {
        for (int k = lane * 2; k + 1 < K; k += 64) {
            const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(wr + k));
            const float w0 = bf16_to_f32((uint16_t)(u & 0xffffu));
            const float w1 = bf16_to_f32((uint16_t)(u >> 16));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(X + (size_t)m * K + k));
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[m]));
            }
        }
        if ((K & 1) && lane == 0) {
            const float w_last = bf16_to_f32(__ldg(wr + K - 1));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = fmaf(w_last, __ldg(X + (size_t)m * K + K - 1), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q8_0_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 34;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 34;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int wq[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wq[j] = (int)load_u32_ldg_aligned2(blk + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            int dp = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dp = __dp4a(wq[j], __ldg(qp + j), dp);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q8_0_soa_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb; b += 4) {
        const size_t bi = (size_t)n * nb + b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            const int dp = __dp4a(w4, q4, 0);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q4_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 144;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 144;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
        uint32_t q_lo_4 = __ldg(reinterpret_cast<const uint32_t*>(qp));
        uint32_t q_hi_4 = __ldg(reinterpret_cast<const uint32_t*>(qp + 4));
        const int w0 = (int)((is_hi ? (q_lo_4 >> 4) : q_lo_4) & 0x0f0f0f0fu);
        const int w1 = (int)((is_hi ? (q_hi_4 >> 4) : q_hi_4) & 0x0f0f0f0fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a(w0, q8.x, __dp4a(w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q5_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 176;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 176;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const float d_sc = d * (float)sc;
        const float dm_mn = dmin * (float)mn;
        const uint2 qh_v = __ldg(reinterpret_cast<const uint2*>(blk + 16 + sub * 8));
        const uint2 qs_v = __ldg(reinterpret_cast<const uint2*>(blk + 48 + grp64 * 32 + sub * 8));
        const uint32_t hb0 = ((qh_v.x >> ib) & 0x01010101u) << 4;
        const uint32_t hb1 = ((qh_v.y >> ib) & 0x01010101u) << 4;
        const uint32_t w0 = ((is_hi ? (qs_v.x >> 4) : qs_v.x) & 0x0f0f0f0fu) | hb0;
        const uint32_t w1 = ((is_hi ? (qs_v.y >> 4) : qs_v.y) & 0x0f0f0f0fu) | hb1;

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
            if (sub == 0) acc[m] = fmaf(-dm_mn, __ldg(&yb->ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q6_k_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 210;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const float d_sc = d * (float)sc;
        const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0 = load_u32_ldg_aligned2(ql);
        const uint32_t ql1 = load_u32_ldg_aligned2(ql + 4);
        const uint32_t qh0 = load_u32_ldg_aligned2(qh);
        const uint32_t qh1 = load_u32_ldg_aligned2(qh + 4);
        const uint32_t u0 = ((is_hi_nib ? (ql0 >> 4) : ql0) & 0x0f0f0f0fu)
            | (((qh0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u1 = ((is_hi_nib ? (ql1 >> 4) : ql1) & 0x0f0f0f0fu)
            | (((qh1 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t w0 = (u0 & 0x1f1f1f1fu) | (((~u0 & 0x20202020u) >> 5) * 0xe0u);
        const uint32_t w1 = (u1 & 0x1f1f1f1fu) | (((~u1 & 0x20202020u) >> 5) * 0xe0u);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
            const int dp = __dp4a((int)w0, q8.x, __dp4a((int)w1, q8.y, 0));
            acc[m] = fmaf(d_sc * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq4_nl_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 18;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 18;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int w_lo[4], w_hi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t q0 = __ldg(blk + 2 + j * 4 + 0);
            const uint8_t q1 = __ldg(blk + 2 + j * 4 + 1);
            const uint8_t q2 = __ldg(blk + 2 + j * 4 + 2);
            const uint8_t q3 = __ldg(blk + 2 + j * 4 + 3);
            w_lo[j] = pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            w_hi[j] = pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb + b;
            const int* qp = reinterpret_cast<const int*>(yb->qs);
            int dp = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dp = __dp4a(w_lo[j], __ldg(qp + j), dp);
                dp = __dp4a(w_hi[j], __ldg(qp + 4 + j), dp);
            }
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_q2_0_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb64 * 18;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb64; b += 32) {
        const uint8_t* blk = wr + (size_t)b * 18;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        int wq[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t qb = __ldg(blk + 2 + j);
            const uint32_t u0 = (qb & 3u);
            const uint32_t u1 = ((qb >> 2) & 3u);
            const uint32_t u2 = ((qb >> 4) & 3u);
            const uint32_t u3 = ((qb >> 6) & 3u);
            wq[j] = (int)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* y0 = xb + (size_t)m * nb32 + b * 2;
            const block_q8_1_qw* y1 = y0 + 1;
            const int* qp0 = reinterpret_cast<const int*>(y0->qs);
            const int* qp1 = reinterpret_cast<const int*>(y1->qs);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dp0 = __dp4a(wq[j], __ldg(qp0 + j), dp0);
                dp1 = __dp4a(wq[8 + j], __ldg(qp1 + j), dp1);
            }
            const float v0 = fmaf(__ldg(&y0->ds.x), (float)dp0, -__ldg(&y0->ds.y));
            const float v1 = fmaf(__ldg(&y1->ds.x), (float)dp1, -__ldg(&y1->ds.y));
            acc[m] = fmaf(dw, v0 + v1, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq4_xs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 136;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 136;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint8_t* qp = blk + 8 + ib * 16 + sub * 4;
        const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
        const int w_lo = pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
        const int w_hi = pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int* q8 = reinterpret_cast<const int*>(yb->qs);
            const int dp = __dp4a(w_lo, __ldg(q8 + sub), __dp4a(w_hi, __ldg(q8 + 4 + sub), 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_s_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint32_t* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 110;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 110;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t q0 = __ldg(blk + 2 + ib * 8 + l * 2);
        const uint8_t q1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
        const uint8_t qh = __ldg(blk + 66 + ib);
        const uint32_t i0 = (uint32_t)q0 | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)q1 | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
        const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
        const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
        const float dl = dw * (float)(2u * sc + 1u);
        const int w_lo = apply_sign4_i8(s_grid[i0], sg & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq3_xxs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint32_t* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 98;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 98;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t g0 = __ldg(blk + 2 + ib * 8 + l * 2);
        const uint8_t g1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
        const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
        const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        const int w_lo = apply_sign4_i8(s_grid[g0], sg & 0x0fu);
        const int w_hi = apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.25f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_s_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 82;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 82;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t sg = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = s_grid[idx];
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_xs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 74;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 74;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + lane * 2));
        const uint8_t sc_b = __ldg(blk + 66 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        const uint2 gv = s_grid[qs & 511u];
        const uint32_t sg = parity_sign8(qs >> 9);
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq2_xxs_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 66;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 66;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t gidx = __ldg(blk + 2 + ib * 8 + l);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
        const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        const uint2 gv = s_grid[gidx];
        const int w_lo = apply_sign4_i8(gv.x, sg & 0x0fu);
        const int w_hi = apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a(w_lo, q8.x, __dp4a(w_hi, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]) * 0.125f;
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void gemv_iq1_m_q8_1_impl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y,
    const uint2* s_grid, int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const uint8_t* wr = W + (size_t)n * (size_t)nb * 56;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t)b * 56;
        const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 48));
        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 50));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 52));
        const uint16_t s3 = __ldg(reinterpret_cast<const uint16_t*>(blk + 54));
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const int sc_shift = half_b * 6 + ((l >= 2) ? 3 : 0);
        const float dl = dw * (float)(2u * ((sc_word >> sc_shift) & 7u) + 1u);
        const uint8_t ql = __ldg(blk + lane);
        const uint8_t qh_b = __ldg(blk + 32 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint32_t gidx = (uint32_t)ql | ((uint32_t)(qh & 7u) << 8);
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        const uint2 gv = s_grid[gidx];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * nb32 + b * 8 + ib;
            const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + l);
            const int dp = __dp4a((int)gv.x, q8.x, __dp4a((int)gv.y, q8.y, 0));
            const int sq = __dp4a(0x01010101, q8.x, __dp4a(0x01010101, q8.y, 0));
            acc[m] = fmaf(dl * __ldg(&yb->ds.x), (float)dp + delta * (float)sq, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

extern "C" {

#define DISPATCH_MT(fn, ...) \
    switch (M) { \
        case 1: fn<1>(__VA_ARGS__); break; \
        case 2: fn<2>(__VA_ARGS__); break; \
        case 3: fn<3>(__VA_ARGS__); break; \
        case 4: fn<4>(__VA_ARGS__); break; \
        case 5: fn<5>(__VA_ARGS__); break; \
        case 6: fn<6>(__VA_ARGS__); break; \
        case 7: fn<7>(__VA_ARGS__); break; \
        case 8: fn<8>(__VA_ARGS__); break; \
        default: break; \
    }

__global__ void k_gemv_f32_f32(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_f32_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_f16_f32(const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_f16_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_bf16_f32(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_bf16_impl, W, X, Y, n, N, K);
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_row1(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    __shared__ float s_w[4];
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wr = W + (size_t)n * K;
    float acc = 0.0f;
    for (int k = tid * 8; k < K; k += 1024) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) Y[n] = tot;
    }
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_sub8(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int n = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (n >= N) return;
    const int sub_lane = threadIdx.x & 7;
    const uint16_t* wr = W + (size_t)n * K;
    float acc = 0.0f;
    for (int k = sub_lane * 8; k < K; k += 64) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
    }
    const float v = warp_reduce_sum8(acc);
    if (sub_lane == 0) Y[n] = v;
}

__global__ void __launch_bounds__(128, 8) k_gemv_bf16_f32_m1_w4(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= N) return;
    gemv_bf16_impl<1>(W, X, Y, n, N, K);
}

__global__ void __launch_bounds__(256, 4) k_gemv_q6_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 210;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi_nib = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);

        const uint8_t* b0 = wr0 + (size_t)b * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 208))) * (float)(int8_t)__ldg(b0 + 192 + sc_idx);
        const uint8_t* ql0p = b0 + half_idx * 64 + ql_off + sub * 8;
        const uint8_t* qh0p = b0 + 128 + half_idx * 32 + sub * 8;
        const uint32_t ql0a = load_u32_ldg_aligned2(ql0p);
        const uint32_t ql0b = load_u32_ldg_aligned2(ql0p + 4);
        const uint32_t qh0a = load_u32_ldg_aligned2(qh0p);
        const uint32_t qh0b = load_u32_ldg_aligned2(qh0p + 4);
        const uint32_t u0a = ((is_hi_nib ? (ql0a >> 4) : ql0a) & 0x0f0f0f0fu) | (((qh0a >> qh_sh) & 0x03030303u) << 4);
        const uint32_t u0b = ((is_hi_nib ? (ql0b >> 4) : ql0b) & 0x0f0f0f0fu) | (((qh0b >> qh_sh) & 0x03030303u) << 4);
        const int w0a = (int)((u0a & 0x1f1f1f1fu) | (((~u0a & 0x20202020u) >> 5) * 0xe0u));
        const int w0b = (int)((u0b & 0x1f1f1f1fu) | (((~u0b & 0x20202020u) >> 5) * 0xe0u));
        acc0 = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 210;
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 208))) * (float)(int8_t)__ldg(b1 + 192 + sc_idx);
            const uint8_t* ql1p = b1 + half_idx * 64 + ql_off + sub * 8;
            const uint8_t* qh1p = b1 + 128 + half_idx * 32 + sub * 8;
            const uint32_t ql1a = load_u32_ldg_aligned2(ql1p);
            const uint32_t ql1b = load_u32_ldg_aligned2(ql1p + 4);
            const uint32_t qh1a = load_u32_ldg_aligned2(qh1p);
            const uint32_t qh1b = load_u32_ldg_aligned2(qh1p + 4);
            const uint32_t u1a = ((is_hi_nib ? (ql1a >> 4) : ql1a) & 0x0f0f0f0fu) | (((qh1a >> qh_sh) & 0x03030303u) << 4);
            const uint32_t u1b = ((is_hi_nib ? (ql1b >> 4) : ql1b) & 0x0f0f0f0fu) | (((qh1b >> qh_sh) & 0x03030303u) << 4);
            const int w1a = (int)((u1a & 0x1f1f1f1fu) | (((~u1a & 0x20202020u) >> 5) * 0xe0u));
            const int w1b = (int)((u1b & 0x1f1f1f1fu) | (((~u1b & 0x20202020u) >> 5) * 0xe0u));
            acc1 = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q5_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);
        const float sy = __ldg(&yb->ds.y);

        const uint8_t* b0 = wr0 + (size_t)b * 176;
        uint8_t sc0, mn0;
        get_scale_min_k4(ib, b0 + 4, sc0, mn0);
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0))) * (float)sc0;
        const float m0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 2))) * (float)mn0;
        const uint2 qh0 = __ldg(reinterpret_cast<const uint2*>(b0 + 16 + sub * 8));
        const uint2 qs0 = __ldg(reinterpret_cast<const uint2*>(b0 + 48 + grp64 * 32 + sub * 8));
        const uint32_t w0a = ((is_hi ? (qs0.x >> 4) : qs0.x) & 0x0f0f0f0fu) | (((qh0.x >> ib) & 0x01010101u) << 4);
        const uint32_t w0b = ((is_hi ? (qs0.y >> 4) : qs0.y) & 0x0f0f0f0fu) | (((qh0.y >> ib) & 0x01010101u) << 4);
        acc0 = fmaf(d0 * dx, (float)__dp4a((int)w0a, q8.x, __dp4a((int)w0b, q8.y, 0)), acc0);
        if (sub == 0) acc0 = fmaf(-m0, sy, acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 176;
            uint8_t sc1, mn1;
            get_scale_min_k4(ib, b1 + 4, sc1, mn1);
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1))) * (float)sc1;
            const float m1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 2))) * (float)mn1;
            const uint2 qh1 = __ldg(reinterpret_cast<const uint2*>(b1 + 16 + sub * 8));
            const uint2 qs1 = __ldg(reinterpret_cast<const uint2*>(b1 + 48 + grp64 * 32 + sub * 8));
            const uint32_t w1a = ((is_hi ? (qs1.x >> 4) : qs1.x) & 0x0f0f0f0fu) | (((qh1.x >> ib) & 0x01010101u) << 4);
            const uint32_t w1b = ((is_hi ? (qs1.y >> 4) : qs1.y) & 0x0f0f0f0fu) | (((qh1.y >> ib) & 0x01010101u) << 4);
            acc1 = fmaf(d1 * dx, (float)__dp4a((int)w1a, q8.x, __dp4a((int)w1b, q8.y, 0)), acc1);
            if (sub == 0) acc1 = fmaf(-m1, sy, acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q4_k_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 144;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int2 q8 = __ldg(reinterpret_cast<const int2*>(yb->qs) + sub);
        const float dx = __ldg(&yb->ds.x);
        const float sy = __ldg(&yb->ds.y);

        const uint8_t* b0 = wr0 + (size_t)b * 144;
        uint8_t sc0, mn0;
        get_scale_min_k4(ib, b0 + 4, sc0, mn0);
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0))) * (float)sc0;
        const float m0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0 + 2))) * (float)mn0;
        const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(b0 + 16 + grp64 * 32 + sub * 8));
        const int w0a = (int)((is_hi ? (q0.x >> 4) : q0.x) & 0x0f0f0f0fu);
        const int w0b = (int)((is_hi ? (q0.y >> 4) : q0.y) & 0x0f0f0f0fu);
        acc0 = fmaf(d0 * dx, (float)__dp4a(w0a, q8.x, __dp4a(w0b, q8.y, 0)), acc0);
        if (sub == 0) acc0 = fmaf(-m0, sy, acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 144;
            uint8_t sc1, mn1;
            get_scale_min_k4(ib, b1 + 4, sc1, mn1);
            const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1))) * (float)sc1;
            const float m1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1 + 2))) * (float)mn1;
            const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(b1 + 16 + grp64 * 32 + sub * 8));
            const int w1a = (int)((is_hi ? (q1.x >> 4) : q1.x) & 0x0f0f0f0fu);
            const int w1b = (int)((is_hi ? (q1.y >> 4) : q1.y) & 0x0f0f0f0fu);
            acc1 = fmaf(d1 * dx, (float)__dp4a(w1a, q8.x, __dp4a(w1b, q8.y, 0)), acc1);
            if (sub == 0) acc1 = fmaf(-m1, sy, acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_iq4_xs_q8_1_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + warp * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 136;
    const uint8_t* wr0 = W + (size_t)n0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : wr0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int ib = lane >> 2;
    const int sub = lane & 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q8_1_qw* yb = xb + b * 8 + ib;
        const int* q8 = reinterpret_cast<const int*>(yb->qs);
        const int qa = __ldg(q8 + sub);
        const int qb = __ldg(q8 + 4 + sub);
        const float dx = __ldg(&yb->ds.x);

        const uint8_t* b0 = wr0 + (size_t)b * 136;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0)));
        const uint16_t sh0 = __ldg(reinterpret_cast<const uint16_t*>(b0 + 2));
        const uint8_t sl0 = __ldg(b0 + 4 + (ib >> 1));
        const int ls0 = (int)(((ib & 1) ? (sl0 >> 4) : (sl0 & 0x0fu)) | (((sh0 >> (2 * ib)) & 3u) << 4)) - 32;
        const uint32_t q40 = __ldg(reinterpret_cast<const uint32_t*>(b0 + 8 + ib * 16 + sub * 4));
        const int w0_lo = pack_iq4nl_4(q40 & 0x0fu, (q40 >> 8) & 0x0fu, (q40 >> 16) & 0x0fu, (q40 >> 24) & 0x0fu);
        const int w0_hi = pack_iq4nl_4((q40 >> 4) & 0x0fu, (q40 >> 12) & 0x0fu, (q40 >> 20) & 0x0fu, (q40 >> 28) & 0x0fu);
        acc0 = fmaf(dw0 * (float)ls0 * dx, (float)__dp4a(w0_lo, qa, __dp4a(w0_hi, qb, 0)), acc0);

        if (has1) {
            const uint8_t* b1 = wr1 + (size_t)b * 136;
            const float dw1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1)));
            const uint16_t sh1 = __ldg(reinterpret_cast<const uint16_t*>(b1 + 2));
            const uint8_t sl1 = __ldg(b1 + 4 + (ib >> 1));
            const int ls1 = (int)(((ib & 1) ? (sl1 >> 4) : (sl1 & 0x0fu)) | (((sh1 >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t q41 = __ldg(reinterpret_cast<const uint32_t*>(b1 + 8 + ib * 16 + sub * 4));
            const int w1_lo = pack_iq4nl_4(q41 & 0x0fu, (q41 >> 8) & 0x0fu, (q41 >> 16) & 0x0fu, (q41 >> 24) & 0x0fu);
            const int w1_hi = pack_iq4nl_4((q41 >> 4) & 0x0fu, (q41 >> 12) & 0x0fu, (q41 >> 20) & 0x0fu, (q41 >> 28) & 0x0fu);
            acc1 = fmaf(dw1 * (float)ls1 * dx, (float)__dp4a(w1_lo, qa, __dp4a(w1_hi, qb, 0)), acc1);
        }
    }
    const float v0 = warp_reduce_sum(acc0);
    const float v1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = v0;
        if (has1) Y[n0 + 1] = v1;
    }
}

__global__ void k_gemv_q8_0_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q8_0_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q8_0_soa_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q8_0_soa_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q4_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q4_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q5_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q5_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q6_k_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q6_k_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq4_nl_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq4_nl_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_q2_0_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_q2_0_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq4_xs_q8_1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq4_xs_q8_1_impl, W, X, Y, n, N, K);
}

__global__ void k_gemv_iq3_s_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint32_t* __restrict__ iq3s_grid, int M, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq3_s_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq3_xxs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint32_t* __restrict__ iq3xxs_grid, int M, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq3_xxs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_s_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2s_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_s_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_xs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xs_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_xs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_gemv_iq2_xxs_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq2xxs_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq2_xxs_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void __launch_bounds__(512, 2) k_gemv_iq1_m_q8_1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
    const uint64_t* __restrict__ iq1s_grid, int M, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n = blockIdx.x * 16 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(gemv_iq1_m_q8_1_impl, W, X, Y, s_grid, n, N, K);
}

__global__ void k_dequant_bf16_f16(const uint16_t* __restrict__ W, __half* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half_rn(bf16_to_f32(__ldg(W + idx)));
}

__global__ void k_dequant_q8_0_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 5;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 34;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)(int8_t)__ldg(blk + 2 + lane));
}

__global__ void k_dequant_q8_0_soa_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int total = N * (K >> 5);
    if (blk_idx >= total) return;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(W + (size_t)total * 32) + blk_idx));
    dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)(int8_t)__ldg(W + (size_t)blk_idx * 32 + lane));
}

__global__ void k_dequant_q4_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 144;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qp = blk + 16 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qp + j);
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu));
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

__global__ void k_dequant_q5_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 176;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
    const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int is_hi = ib & 1;
    const int grp64 = ib >> 1;
    const uint8_t hm = (uint8_t)(1u << ib);
    uint8_t sc, mn;
    get_scale_min_k4(ib, blk + 4, sc, mn);
    const float dl = d * (float)sc;
    const float ml = dmin * (float)mn;
    const uint8_t* qh = blk + 16 + sub * 8;
    const uint8_t* qs = blk + 48 + grp64 * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = __ldg(qs + j);
        const int h = (__ldg(qh + j) & hm) ? 16 : 0;
        const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h;
        out[j] = __float2half_rn(dl * (float)q - ml);
    }
}

__global__ void k_dequant_q6_k_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 8 + warp;
    const int nb = K >> 8;
    if (blk_idx >= N * nb) return;
    const uint8_t* blk = W + (size_t)blk_idx * 210;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const int half_idx = ib >> 2;
    const int q_part = ib & 3;
    const int is_hi = q_part >> 1;
    const int ql_off = (q_part & 1) * 32;
    const int qh_sh = q_part * 2;
    const int sc_idx = half_idx * 8 + q_part * 2 + (sub >> 1);
    const float dl = d * (float)(int8_t)__ldg(blk + 192 + sc_idx);
    const uint8_t* ql = blk + half_idx * 64 + ql_off + sub * 8;
    const uint8_t* qh = blk + 128 + half_idx * 32 + sub * 8;
    __half* out = dst + (size_t)blk_idx * 256 + ib * 32 + sub * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t l = __ldg(ql + j);
        const uint8_t h = (__ldg(qh + j) >> qh_sh) & 3u;
        const int q = (int)((is_hi ? (l >> 4) : (l & 0x0fu)) | (h << 4)) - 32;
        out[j] = __float2half_rn(dl * (float)q);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_nl_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int total = N * nb;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (lane & 15));
        const int8_t kv = s_lut[(lane < 16) ? (qb & 0x0fu) : (qb >> 4)];
        dst[(size_t)blk_idx * 32 + lane] = __float2half_rn(d * (float)kv);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_q2_0_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int total = N * nb;
    const int idx0 = lane * 2;
    const int sh = (idx0 & 3) << 1;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (idx0 >> 2));
        const int q0 = (int)((qb >> sh) & 3u) - 1;
        const int q1 = (int)((qb >> (sh + 2)) & 3u) - 1;
        __half* out = dst + (size_t)blk_idx * 64 + idx0;
        out[0] = __float2half_rn(d * (float)q0);
        out[1] = __float2half_rn(d * (float)q1);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_xs_f16(const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 136;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16 + sub * 4));
        __half* out = dst + (size_t)blk_idx * 256 + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (qw >> (8 * j)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
            out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_s_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 110;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t q01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint8_t qh = __ldg(blk + 66 + ib);
        const uint32_t i0 = (uint32_t)(q01 & 0xffu) | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)(q01 >> 8) | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
        const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + (size_t)blk_idx * 256 + lane * 8, make_uint2(s_grid[i0], s_grid[i1]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 98;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.25f;
        const uint16_t g01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8 + l * 2));
        const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
        const float dl = dw * (float)(2u * (aux >> 28) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, make_uint2(s_grid[g01 & 0xffu], s_grid[g01 >> 8]), (aux >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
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
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 82;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint32_t ql = __ldg(blk + 2 + lane);
        const uint32_t sg = __ldg(blk + 34 + lane);
        const uint32_t qh = __ldg(blk + 66 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(blk + 74 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s8(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[idx], sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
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
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 74;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + lane * 2));
        const uint8_t sc_b = __ldg(blk + 66 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[qs & 511u], qs >> 9, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int blk_idx = blockIdx.x * 8 + warp; blk_idx < total; blk_idx += gridDim.x * 8) {
        const uint8_t* blk = W + (size_t)blk_idx * 66;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * 0.125f;
        const uint8_t gidx = __ldg(blk + 2 + ib * 8 + l);
        const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        store_dequant8_f16_s7(dst + (size_t)blk_idx * 256 + lane * 8, s_grid[gidx], (aux1 >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(512, 2) k_dequant_iq1_m_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total = N * nb;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    for (int blk_idx = blockIdx.x * 16 + warp; blk_idx < total; blk_idx += gridDim.x * 16) {
        const uint8_t* blk = W + (size_t)blk_idx * 56;
        const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 48));
        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 50));
        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 52));
        const uint16_t s3 = __ldg(reinterpret_cast<const uint16_t*>(blk + 54));
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> (half_b * 6 + ((l >= 2) ? 3 : 0))) & 7u) + 1u);
        const uint8_t ql = __ldg(blk + lane);
        const uint8_t qh_b = __ldg(blk + 32 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint2 gv = s_grid[(uint32_t)ql | ((uint32_t)(qh & 7u) << 8)];
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        __half* out = dst + (size_t)blk_idx * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = __float2half_rn(dl * ((float)(int8_t)((gv.x >> (8 * j)) & 0xffu) + delta));
            out[4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv.y >> (8 * j)) & 0xffu) + delta));
        }
    }
}

__global__ void k_embed_gather_rows_f32(
    const uint8_t* __restrict__ W, const int* __restrict__ tok_ids, float* __restrict__ out,
    int M, int D, int ggml_ty
) {
    const int t = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || tid >= D) return;
    const int tok = tok_ids[t];
    float val = 0.0f;
    if (ggml_ty == 0) {
        val = __ldg(reinterpret_cast<const float*>(W) + (size_t)tok * D + tid);
    } else if (ggml_ty == 1) {
        val = __half2float(__ldg(reinterpret_cast<const __half*>(W) + (size_t)tok * D + tid));
    } else if (ggml_ty == 30) {
        val = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(W) + (size_t)tok * D + tid));
    } else if (ggml_ty == 8) {
        const int nb = D >> 5;
        const int b = tid >> 5;
        const int l = tid & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 34;
        val = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * (float)(int8_t)__ldg(blk + 2 + l);
    } else if (ggml_ty == 20) {
        const int nb = D >> 5;
        const int b = tid >> 5;
        const int l = tid & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 18;
        const uint8_t qb = __ldg(blk + 2 + (l & 15));
        val = __half2float(__ldg(reinterpret_cast<const __half*>(blk))) * (float)c_kvalues_iq4nl[(l < 16) ? (qb & 0x0fu) : (qb >> 4)];
    } else if (ggml_ty == 12) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int grp64 = ib >> 1;
        const int is_hi = ib & 1;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 144;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const uint8_t qb = __ldg(blk + 16 + grp64 * 32 + l);
        val = d * (float)sc * (float)(is_hi ? (qb >> 4) : (qb & 0x0fu)) - dmin * (float)mn;
    } else if (ggml_ty == 13) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int grp64 = ib >> 1;
        const int is_hi = ib & 1;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 176;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const float dmin = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 2)));
        uint8_t sc, mn;
        get_scale_min_k4(ib, blk + 4, sc, mn);
        const uint8_t qb = __ldg(blk + 48 + grp64 * 32 + l);
        const int h = (__ldg(blk + 16 + l) & (1u << ib)) ? 16 : 0;
        val = d * (float)sc * (float)((int)(is_hi ? (qb >> 4) : (qb & 0x0fu)) | h) - dmin * (float)mn;
    } else if (ggml_ty == 14) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int half_idx = ib >> 2;
        const int q_part = ib & 3;
        const int is_hi = q_part >> 1;
        const int ql_off = (q_part & 1) * 32;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const int sc_idx = half_idx * 8 + q_part * 2 + (l >> 4);
        const int8_t sc = (int8_t)__ldg(blk + 192 + sc_idx);
        const uint8_t ql = __ldg(blk + half_idx * 64 + ql_off + l);
        const uint8_t qh = (__ldg(blk + 128 + half_idx * 32 + l) >> (q_part * 2)) & 3u;
        const int q = (int)((is_hi ? (ql >> 4) : (ql & 0x0fu)) | (qh << 4)) - 32;
        val = d * (float)sc * (float)q;
    } else if (ggml_ty == 23) {
        const int nb = D >> 8;
        const int b = tid >> 8;
        const int off = tid & 255;
        const int ib = off >> 5;
        const int l = off & 31;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 136;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const uint8_t qb = __ldg(blk + 8 + ib * 16 + (l & 15));
        val = d * (float)ls * (float)c_kvalues_iq4nl[(l < 16) ? (qb & 0x0fu) : (qb >> 4)];
    } else if (ggml_ty == 42) {
        const int nb = D >> 6;
        const int b = tid >> 6;
        const int l = tid & 63;
        const uint8_t* blk = W + ((size_t)tok * nb + b) * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (l >> 2));
        const int q = (int)((qb >> ((l & 3) << 1)) & 3u) - 1;
        val = d * (float)q;
    }
    out[(size_t)t * D + tid] = val;
}

}

__device__ __forceinline__ void iq3s_soa16_dp32_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, int ib_odd,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t qh_r = (qh4 >> sh) & 0xffu;
    const uint32_t i0 = ((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8);
    const uint32_t i1 = ((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8);
    const uint32_t i2 = ((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8);
    const uint32_t i3 = ((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8);
    const uint32_t i4 = ((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8);
    const uint32_t i5 = ((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8);
    const uint32_t i6 = ((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8);
    const uint32_t i7 = ((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8);
    int dp = dp8_iq2_s8(make_uint2(s_grid[i0], s_grid[i1]), (sgn4.x >> sh) & 0xffu, q8_0, 0);
    dp = dp8_iq2_s8(make_uint2(s_grid[i2], s_grid[i3]), (sgn4.y >> sh) & 0xffu, q8_1, dp);
    dp = dp8_iq2_s8(make_uint2(s_grid[i4], s_grid[i5]), (sgn4.z >> sh) & 0xffu, q8_2, dp);
    dp = dp8_iq2_s8(make_uint2(s_grid[i6], s_grid[i7]), (sgn4.w >> sh) & 0xffu, q8_3, dp);
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls = (int)((((ib_odd ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1)) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq3s_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane, int g, int ib,
    const uint32_t* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 sgn4  = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int odd = ib & 1;
    iq3s_soa16_dp32_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq3s_soa16_dp32_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq3s_soa16_dp32_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq3s_soa16_dp32_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, odd, s_grid, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq3s_soa16_grouped_row(
    int R,
    const uint4 ql_lo, const uint4 ql_hi, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, int odd, float dw,
    const uint32_t* __restrict__ s_grid,
    const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls = (int)((((odd ? (sc_b >> 4) : (sc_b & 0x0fu)) << 1)) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const uint32_t qh_r = (qh4 >> sh) & 0xffu;
            const uint32_t i0 = ((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8);
            const uint32_t i1 = ((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8);
            const uint32_t i2 = ((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8);
            const uint32_t i3 = ((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8);
            const uint32_t i4 = ((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8);
            const uint32_t i5 = ((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8);
            const uint32_t i6 = ((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8);
            const uint32_t i7 = ((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8);
            int dp = dp8_iq2_s8(make_uint2(s_grid[i0], s_grid[i1]), (sgn4.x >> sh) & 0xffu, __ldg(qp + 0), 0);
            dp = dp8_iq2_s8(make_uint2(s_grid[i2], s_grid[i3]), (sgn4.y >> sh) & 0xffu, __ldg(qp + 1), dp);
            dp = dp8_iq2_s8(make_uint2(s_grid[i4], s_grid[i5]), (sgn4.z >> sh) & 0xffu, __ldg(qp + 2), dp);
            dp = dp8_iq2_s8(make_uint2(s_grid[i6], s_grid[i7]), (sgn4.w >> sh) & 0xffu, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ int iq4_chunk4_dp(uint4 qb4, int sh, int q_lo, int q_hi, int acc) {
    const uint8_t b0 = (qb4.x >> sh) & 0xffu;
    const uint8_t b1 = (qb4.y >> sh) & 0xffu;
    const uint8_t b2 = (qb4.z >> sh) & 0xffu;
    const uint8_t b3 = (qb4.w >> sh) & 0xffu;
    const int w_lo = pack_iq4nl_4(b0 & 0x0fu, b1 & 0x0fu, b2 & 0x0fu, b3 & 0x0fu);
    const int w_hi = pack_iq4nl_4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);
    return __dp4a(w_lo, q_lo, __dp4a(w_hi, q_hi, acc));
}

__device__ __forceinline__ void iq4xs_soa16_dp32_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t sl4, const uint16_t sch_r, int ib,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    const uint32_t sl_b = (sl4 >> sh) & 0xffu;
    const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
    int dp = iq4_chunk4_dp(q0, sh, q8_0.x, q8_2.x, 0);
    dp = iq4_chunk4_dp(q1, sh, q8_0.y, q8_2.y, dp);
    dp = iq4_chunk4_dp(q2, sh, q8_1.x, q8_3.x, dp);
    dp = iq4_chunk4_dp(q3, sh, q8_1.y, q8_3.y, dp);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq4xs_soa16_dp32_4rows(
    const uint8_t* __restrict__ bp, int lane, int g, int ib,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dy, float& a0, float& a1, float& a2, float& a3
) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
    const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    iq4xs_soa16_dp32_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, q8_0, q8_1, q8_2, q8_3, dw01.x, dy, a0);
    iq4xs_soa16_dp32_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, q8_0, q8_1, q8_2, q8_3, dw01.y, dy, a1);
    iq4xs_soa16_dp32_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, q8_0, q8_1, q8_2, q8_3, dw23.x, dy, a2);
    iq4xs_soa16_dp32_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, q8_0, q8_1, q8_2, q8_3, dw23.y, dy, a3);
}

__device__ __forceinline__ void iq4xs_soa16_grouped_row(
    int R,
    const uint4 q0, const uint4 q1, const uint4 q2, const uint4 q3,
    const uint32_t sl4, const uint16_t sch_r, int ib, float dw,
    const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sl_b = (sl4 >> sh) & 0xffu;
    const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            int dp = iq4_chunk4_dp(q0, sh, x0.x, x2.x, 0);
            dp = iq4_chunk4_dp(q1, sh, x0.y, x2.y, dp);
            dp = iq4_chunk4_dp(q2, sh, x1.x, x3.x, dp);
            dp = iq4_chunk4_dp(q3, sh, x1.y, x3.y, dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ int q2_0_u4_dp(uint4 qb4, int sh, int2 q0, int2 q1, int acc) {
    const uint8_t b0 = (qb4.x >> sh) & 0xffu;
    const uint8_t b1 = (qb4.y >> sh) & 0xffu;
    const uint8_t b2 = (qb4.z >> sh) & 0xffu;
    const uint8_t b3 = (qb4.w >> sh) & 0xffu;
    const int w0 = (int)((b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24));
    const int w1 = (int)((b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24));
    const int w2 = (int)((b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24));
    const int w3 = (int)((b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24));
    acc = __dp4a(w0, q0.x, acc);
    acc = __dp4a(w1, q0.y, acc);
    acc = __dp4a(w2, q1.x, acc);
    acc = __dp4a(w3, q1.y, acc);
    return acc;
}

extern "C" {

__global__ void k_repack_iq3_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 110;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 2 + ib * 8;
    const int s_base = 74 + ib * 4;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1760;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 110;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 110;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 110;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 110;

        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = q_base + l;
            const int o1 = q_base + 4 + l;
            const int os = s_base + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8) | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8) | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
            sg[l]  = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8) | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        const uint32_t qh4 = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sc4 = (uint32_t)r0[106 + si] | ((uint32_t)r1[106 + si] << 8) | ((uint32_t)r2[106 + si] << 16) | ((uint32_t)r3[106 + si] << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1728)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq4_xs_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 136;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int q_base = 8 + ib * 16;

    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 2176;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 136;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 136;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 136;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 136;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = q_base + c * 4 + l;
                qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
            }
            reinterpret_cast<uint4*>(bp + c * 512)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sl4 = (uint32_t)r0[4 + si] | ((uint32_t)r1[4 + si] << 8) | ((uint32_t)r2[4 + si] << 16) | ((uint32_t)r3[4 + si] << 24);
            reinterpret_cast<uint32_t*>(bp + 2048)[g * 4 + si] = sl4;
        }
        if (ib == 0) {
            const uint32_t sh01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0 + 2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1 + 2)) << 16);
            const uint32_t sh23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2 + 2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3 + 2)) << 16);
            reinterpret_cast<uint2*>(bp + 2112)[g] = make_uint2(sh01, sh23);
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 2144)[g] = make_uint2(d01, d23);
        }
    }
}

__global__ void k_repack_iq4_nl_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 5;
    const int row_bytes = nb * 18;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    for (int b0 = warp * 8; b0 < nb; b0 += 64) {
        const int b = b0 + ib;
        if (b >= nb) continue;
        uint8_t* bp = tile_ptr + (size_t)b * 288;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 18;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 18;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 18;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 18;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 2 + c * 4 + l;
                qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
            }
            reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
        const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
        reinterpret_cast<uint2*>(bp + 256)[g] = make_uint2(d01, d23);
    }
}

__global__ void k_repack_q2_0_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 6;
    const int row_bytes = nb * 18;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    uint4* s_u4 = reinterpret_cast<uint4*>(s_raw);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(tile_ptr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) s_u4[i] = g_u4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    for (int b0 = warp * 8; b0 < nb; b0 += 64) {
        const int b = b0 + ib;
        if (b >= nb) continue;
        uint8_t* bp = tile_ptr + (size_t)b * 288;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 18;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 18;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 18;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 18;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = 2 + c * 4 + l;
                qw[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
            }
            reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
        const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
        reinterpret_cast<uint2*>(bp + 256)[g] = make_uint2(d01, d23);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_s_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3s_grid,
    int ff_exp, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint64_t mat_ptr = is_up ? desc->u_ptrs[h] : desc->g_ptrs[h];
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(mat_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_dp32_4rows(w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_s_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc,
    const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down,
    const uint32_t* __restrict__ iq3s_grid,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq3s_soa16_dp32_4rows(w_tile + (size_t)b * 1760, lane, g, ib, s_grid,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_s_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3s_soa16_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3s_soa16_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3s_soa16_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_s_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint32_t* __restrict__ iq3s_grid,
    int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 1760;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1760;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3s_soa16_grouped_row(0, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3s_soa16_grouped_row(1, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3s_soa16_grouped_row(2, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3s_soa16_grouped_row(3, ql_lo, ql_hi, sgn4, qh4, sc4, ib & 1, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_s_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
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
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1760 + (size_t)b * 1760;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane);
    const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1));
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1728) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> sh) & 0xffu;
        const float db = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        const uint32_t qh_r = (qh4 >> sh) & 0xffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s8(out +  0, make_uint2(s_grid[((ql_lo.x >> sh) & 0xffu) | ((qh_r & 1u) << 8)], s_grid[((ql_lo.y >> sh) & 0xffu) | (((qh_r >> 1) & 1u) << 8)]), (sgn4.x >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out +  8, make_uint2(s_grid[((ql_lo.z >> sh) & 0xffu) | (((qh_r >> 2) & 1u) << 8)], s_grid[((ql_lo.w >> sh) & 0xffu) | (((qh_r >> 3) & 1u) << 8)]), (sgn4.y >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out + 16, make_uint2(s_grid[((ql_hi.x >> sh) & 0xffu) | (((qh_r >> 4) & 1u) << 8)], s_grid[((ql_hi.y >> sh) & 0xffu) | (((qh_r >> 5) & 1u) << 8)]), (sgn4.z >> sh) & 0xffu, db);
        store_dequant8_f16_s8(out + 24, make_uint2(s_grid[((ql_hi.z >> sh) & 0xffu) | (((qh_r >> 6) & 1u) << 8)], s_grid[((ql_hi.w >> sh) & 0xffu) | (((qh_r >> 7) & 1u) << 8)]), (sgn4.w >> sh) & 0xffu, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_xs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_h = ff_exp >> 6;
    const int n_q8_h = ff_exp >> 5;
    const int total_tiles = n_hits * n_tiles_h;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h;
        const int blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq4xs_soa16_dp32_4rows(w_tile + (size_t)b * 2176, lane, g, ib,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_xs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            iq4xs_soa16_dp32_4rows(w_tile + (size_t)b * 2176, lane, g, ib,
                __ldg(qp + 0), __ldg(qp + 1), __ldg(qp + 2), __ldg(qp + 3), dy, a0, a1, a2, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_xs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int is_up = warp >> 2;
    const int w_sub = warp & 3;
    const int nb = K >> 8;
    const int nb32_x = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_d = ff_exp >> 6;
    const int n_q8_d = ff_exp >> 5;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d;
        const int blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
            const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq4xs_soa16_grouped_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, dw01.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq4xs_soa16_grouped_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, dw01.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq4xs_soa16_grouped_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, dw23.x, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq4xs_soa16_grouped_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, dw23.y, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_xs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb * 2176;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 2176;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
            const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
            const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq4xs_soa16_grouped_row(0, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x & 0xffffu), ib, dw01.x, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq4xs_soa16_grouped_row(1, q0, q1, q2, q3, sl4, (uint16_t)(sch4.x >> 16), ib, dw01.y, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq4xs_soa16_grouped_row(2, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y & 0xffffu), ib, dw23.x, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq4xs_soa16_grouped_row(3, q0, q1, q2, q3, sl4, (uint16_t)(sch4.y >> 16), ib, dw23.y, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_xs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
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
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 2176 + (size_t)b * 2176;
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp + 1536) + lane);
    const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
    const uint2 sch4 = __ldg(reinterpret_cast<const uint2*>(bp + 2112) + g);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 2144) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint16_t sch_r = (r == 0) ? (uint16_t)(sch4.x & 0xffffu) : (r == 1) ? (uint16_t)(sch4.x >> 16)
                             : (r == 2) ? (uint16_t)(sch4.y & 0xffffu) : (uint16_t)(sch4.y >> 16);
        const uint32_t sl_b = (sl4 >> sh) & 0xffu;
        const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = dw * (float)ls;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        const uint4 qs[4] = {q0, q1, q2, q3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint8_t b0 = (qs[c].x >> sh) & 0xffu, b1 = (qs[c].y >> sh) & 0xffu;
            const uint8_t b2 = (qs[c].z >> sh) & 0xffu, b3 = (qs[c].w >> sh) & 0xffu;
            out[c * 4 + 0] = __float2half_rn(dl * (float)s_lut[b0 & 0x0fu]);
            out[c * 4 + 1] = __float2half_rn(dl * (float)s_lut[b1 & 0x0fu]);
            out[c * 4 + 2] = __float2half_rn(dl * (float)s_lut[b2 & 0x0fu]);
            out[c * 4 + 3] = __float2half_rn(dl * (float)s_lut[b3 & 0x0fu]);
            out[16 + c * 4 + 0] = __float2half_rn(dl * (float)s_lut[b0 >> 4]);
            out[16 + c * 4 + 1] = __float2half_rn(dl * (float)s_lut[b1 >> 4]);
            out[16 + c * 4 + 2] = __float2half_rn(dl * (float)s_lut[b2 >> 4]);
            out[16 + c * 4 + 3] = __float2half_rn(dl * (float)s_lut[b3 >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_nl_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 5;
    const size_t tile_bytes = (size_t)nb * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            a0 = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), a0);
            a1 = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), a1);
            a2 = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), a2);
            a3 = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_nl_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb = K >> 5;
    const size_t tile_bytes = (size_t)nb * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* yb = mid_base + (size_t)(mb + m) * nb + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
                    acc0[m] = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), acc0[m]);
                    acc1[m] = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), acc1[m]);
                    acc2[m] = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), acc2[m]);
                    acc3[m] = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), acc3[m]);
                }
            }
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq4_nl_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    if (ib >= 4) return;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)b * 288;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + ib);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 32;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float d = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint8_t b0 = (qb.x >> sh) & 0xffu, b1 = (qb.y >> sh) & 0xffu;
        const uint8_t b2 = (qb.z >> sh) & 0xffu, b3 = (qb.w >> sh) & 0xffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        out[ib * 4 + 0] = __float2half_rn(d * (float)s_lut[b0 & 0x0fu]);
        out[ib * 4 + 1] = __float2half_rn(d * (float)s_lut[b1 & 0x0fu]);
        out[ib * 4 + 2] = __float2half_rn(d * (float)s_lut[b2 & 0x0fu]);
        out[ib * 4 + 3] = __float2half_rn(d * (float)s_lut[b3 & 0x0fu]);
        out[16 + ib * 4 + 0] = __float2half_rn(d * (float)s_lut[b0 >> 4]);
        out[16 + ib * 4 + 1] = __float2half_rn(d * (float)s_lut[b1 >> 4]);
        out[16 + ib * 4 + 2] = __float2half_rn(d * (float)s_lut[b2 >> 4]);
        out[16 + ib * 4 + 3] = __float2half_rn(d * (float)s_lut[b3 >> 4]);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_q2_0_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8, float* __restrict__ tmp_down,
    int N, int K
) {
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = n_hits * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n;
        const int t_n = tile - h * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h];
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* y0 = y_row + b * 2;
            const block_q8_1_qw* y1 = y0 + 1;
            const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
            const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
            const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
            const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
            const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
            const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
            a0 = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), a0);
            a1 = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), a1);
            a2 = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), a2);
            a3 = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_q2_0_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, int n_descs, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const int n_tiles_n = (N + 127) >> 7;
    const int total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n;
        const int t_n = tile - di * n_tiles_n;
        const int row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const int mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;

        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y0 = mid_base + (size_t)(mb + m) * nb32 + b * 2;
                    const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
                    const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
                    const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0), acc3[m]);
                }
            }
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y1 = mid_base + (size_t)(mb + m) * nb32 + b * 2 + 1;
                    const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
                    const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
                    const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), acc3[m]);
                }
            }
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m];
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1);
                    atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_q2_0_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb;
    const int b = tile_blk - tile * nb;
    const int g = lane >> 3;
    const int ib = lane & 7;
    if (ib >= 4) return;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)b * 288;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + ib);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 64 + ib * 16;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float d = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint8_t bs[4] = {
            (uint8_t)((qb.x >> sh) & 0xffu), (uint8_t)((qb.y >> sh) & 0xffu),
            (uint8_t)((qb.z >> sh) & 0xffu), (uint8_t)((qb.w >> sh) & 0xffu)
        };
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t u = bs[j];
            out[j * 4 + 0] = __float2half_rn(d * (float)((int)(u & 3u) - 1));
            out[j * 4 + 1] = __float2half_rn(d * (float)((int)((u >> 2) & 3u) - 1));
            out[j * 4 + 2] = __float2half_rn(d * (float)((int)((u >> 4) & 3u) - 1));
            out[j * 4 + 3] = __float2half_rn(d * (float)((int)((u >> 6) & 3u) - 1));
        }
    }
}

}

__device__ __forceinline__ void iq2s_soa16_dp32_row(
    int R, const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4,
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
    acc = fmaf(dwy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2s_soa16_grouped_row(
    int R, const uint4 ql4, const uint4 sgn4, const uint32_t qh4, const uint32_t sc4, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const uint32_t sc_b = (sc4 >> sh) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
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
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq3xxs_soa16_dp32_row(
    int R, const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1,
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

__device__ __forceinline__ void iq3xxs_soa16_grouped_row(
    int R, const uint4 ql_lo, const uint4 ql_hi, const uint32_t a1, float dw,
    const uint32_t* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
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

__device__ __forceinline__ void iq2xs_soa16_dp32_row(
    int R, const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4,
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
    acc = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq2xs_soa16_grouped_row(
    int R, const uint4 qs_lo, const uint4 qs_hi, const uint32_t sc4, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int q_sh = (R & 1) * 16;
    const uint32_t sc_b = (sc4 >> (R * 8)) & 0xffu;
    const int ls_lo = (int)(((sc_b & 0x0fu) << 1) | 1u);
    const int ls_hi = (int)(((sc_b >> 4) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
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
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq2xxs_soa16_dp32_row(
    int R, const uint4 aux0, const uint32_t a1,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const float dw, const float dy, float& acc
) {
    const int sh = R * 8;
    int dp = dp8_iq2_s7(s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, q8_0, 0);
    dp = dp8_iq2_s7(s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, q8_1, dp);
    dp = dp8_iq2_s7(s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, q8_2, dp);
    dp = dp8_iq2_s7(s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, q8_3, dp);
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls * dp), acc);
}

__device__ __forceinline__ void iq2xxs_soa16_grouped_row(
    int R, const uint4 aux0, const uint32_t a1, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int sh = R * 8;
    const int ls = (int)(((a1 >> 28) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            int dp = dp8_iq2_s7(s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, __ldg(qp + 0), 0);
            dp = dp8_iq2_s7(s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, __ldg(qp + 1), dp);
            dp = dp8_iq2_s7(s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, __ldg(qp + 2), dp);
            dp = dp8_iq2_s7(s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, __ldg(qp + 3), dp);
            acc[m] = fmaf(dw * dy, (float)(ls * dp), acc[m]);
        }
    }
}

__device__ __forceinline__ void iq1m_soa16_load_scales(
    const uint8_t* __restrict__ bp, int g, int ib,
    uint32_t& sc24, float2& dw01, float2& dw23
) {
    const uint2* sp = reinterpret_cast<const uint2*>(bp + 768) + g * 4;
    const uint2 s0 = __ldg(sp + 0), s1 = __ldg(sp + 1), s2 = __ldg(sp + 2), s3 = __ldg(sp + 3);
    auto extract_d = [](uint2 s) -> uint32_t {
        const uint32_t w0 = s.x & 0xffffu, w1 = s.x >> 16;
        const uint32_t w2 = s.y & 0xffffu, w3 = s.y >> 16;
        return (w0 >> 12) | ((w1 >> 12) << 4) | ((w2 >> 12) << 8) | ((w3 >> 12) << 12);
    };
    const uint32_t d01 = extract_d(s0) | (extract_d(s1) << 16);
    const uint32_t d23 = extract_d(s2) | (extract_d(s3) << 16);
    dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d01));
    dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d23));
    const int si = ib >> 1;
    const int sh = (ib & 1) * 6;
    auto extract_sc6 = [&](uint2 s) -> uint32_t {
        const uint32_t w = (si < 2) ? ((si == 0) ? (s.x & 0xffffu) : (s.x >> 16))
                                    : ((si == 2) ? (s.y & 0xffffu) : (s.y >> 16));
        return (w >> sh) & 63u;
    };
    sc24 = extract_sc6(s0) | (extract_sc6(s1) << 6) | (extract_sc6(s2) << 12) | (extract_sc6(s3) << 18);
}

__device__ __forceinline__ void iq1m_soa16_dp32_row(
    int R, const uint4 qs4, const uint2 qh4, const uint32_t sc24,
    const uint2* __restrict__ s_grid,
    const int2 q8_0, const int2 q8_1, const int2 q8_2, const int2 q8_3,
    const int sq0, const int sq1, const int sq2, const int sq3,
    const float dw, const float dy, float& acc
) {
    const int qs_sh = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
    const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
    const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
    dp_lo += 8 * __dp4a((int)g0.x, q8_0.x, __dp4a((int)g0.y, q8_0.y, __dp4a((int)g1.x, q8_1.x, __dp4a((int)g1.y, q8_1.y, 0))));
    int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
    const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
    const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
    dp_hi += 8 * __dp4a((int)g2.x, q8_2.x, __dp4a((int)g2.y, q8_2.y, __dp4a((int)g3.x, q8_3.x, __dp4a((int)g3.y, q8_3.y, 0))));
    const uint32_t sc6 = (sc24 >> (R * 6)) & 63u;
    const int ls_lo = (int)(((sc6 & 7u) << 1) | 1u);
    const int ls_hi = (int)(((sc6 >> 3) << 1) | 1u);
    acc = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc);
}

__device__ __forceinline__ void iq1m_soa16_grouped_row(
    int R, const uint4 qs4, const uint2 qh4, const uint32_t sc24, float dw,
    const uint2* __restrict__ s_grid, const block_q8_1_qw* __restrict__ x_base, int nb32, int b_ib,
    int m_cnt, int t0, int t1, int t2, int t3, float acc[4]
) {
    const int qs_sh = R * 8;
    const int qh_sh0 = R * 4;
    const int qh_sh1 = 16 + R * 4;
    const uint32_t sgn0 = 8u << qh_sh0;
    const uint32_t sgn1 = 8u << qh_sh1;
    const uint32_t sc6 = (sc24 >> (R * 6)) & 63u;
    const int ls_lo = (int)(((sc6 & 7u) << 1) | 1u);
    const int ls_hi = (int)(((sc6 >> 3) << 1) | 1u);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
            const int tid_m = (m == 0) ? t0 : (m == 1) ? t1 : (m == 2) ? t2 : t3;
            const block_q8_1_qw* yb = x_base + (size_t)tid_m * nb32 + b_ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0), x1 = __ldg(qp + 1), x2 = __ldg(qp + 2), x3 = __ldg(qp + 3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            int dp_lo = ((qh4.x & sgn0) ? -sq0 : sq0) + ((qh4.x & sgn1) ? -sq1 : sq1);
            const uint2 g0 = s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)];
            const uint2 g1 = s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)];
            dp_lo += 8 * __dp4a((int)g0.x, x0.x, __dp4a((int)g0.y, x0.y, __dp4a((int)g1.x, x1.x, __dp4a((int)g1.y, x1.y, 0))));
            int dp_hi = ((qh4.y & sgn0) ? -sq2 : sq2) + ((qh4.y & sgn1) ? -sq3 : sq3);
            const uint2 g2 = s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)];
            const uint2 g3 = s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)];
            dp_hi += 8 * __dp4a((int)g2.x, x2.x, __dp4a((int)g2.y, x2.y, __dp4a((int)g3.x, x3.x, __dp4a((int)g3.y, x3.y, 0))));
            acc[m] = fmaf(dw * dy, (float)(ls_lo * dp_lo + ls_hi * dp_hi), acc[m]);
        }
    }
}

extern "C" {

__global__ void k_repack_iq2_s_soa16(uint8_t* __restrict__ W, int N, int K) {
    extern __shared__ uint8_t s_raw[];
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    const int row_bytes = nb * 82;
    const int tile_bytes = 16 * row_bytes;
    uint8_t* tile_ptr = W + (size_t)tile * (size_t)tile_bytes;
    const int n_u4 = tile_bytes >> 4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1312;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 82;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 82;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 82;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 82;
        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int oq = 2 + ib * 4 + l, os = 34 + ib * 4 + l;
            ql[l] = (uint32_t)r0[oq] | ((uint32_t)r1[oq] << 8) | ((uint32_t)r2[oq] << 16) | ((uint32_t)r3[oq] << 24);
            sg[l] = (uint32_t)r0[os] | ((uint32_t)r1[os] << 8) | ((uint32_t)r2[os] << 16) | ((uint32_t)r3[os] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        reinterpret_cast<uint32_t*>(bp + 1152)[lane] = (uint32_t)r0[74 + ib] | ((uint32_t)r1[74 + ib] << 8) | ((uint32_t)r2[74 + ib] << 16) | ((uint32_t)r3[74 + ib] << 24);
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1280)[g] = make_uint2(d01, d23);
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
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1568;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 98;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 98;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 98;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 98;
        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = 2 + ib * 8 + l, o1 = 2 + ib * 8 + 4 + l;
            qlo[l] = (uint32_t)r0[o0] | ((uint32_t)r1[o0] << 8) | ((uint32_t)r2[o0] << 16) | ((uint32_t)r3[o0] << 24);
            qhi[l] = (uint32_t)r0[o1] | ((uint32_t)r1[o1] << 8) | ((uint32_t)r2[o1] << 16) | ((uint32_t)r3[o1] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        const int a_off = 66 + ib * 4;
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + a_off);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + a_off);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + a_off);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + a_off);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16), (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16), (uint32_t)p3[0] | ((uint32_t)p3[1] << 16));
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1536)[g] = make_uint2(d01, d23);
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
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1184;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 74;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 74;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 74;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 74;
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r0 + 2 + ib * 8);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r1 + 2 + ib * 8);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r2 + 2 + ib * 8);
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r3 + 2 + ib * 8);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(
            (uint32_t)q0[0] | ((uint32_t)q1[0] << 16), (uint32_t)q2[0] | ((uint32_t)q3[0] << 16),
            (uint32_t)q0[1] | ((uint32_t)q1[1] << 16), (uint32_t)q2[1] | ((uint32_t)q3[1] << 16));
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)q0[2] | ((uint32_t)q1[2] << 16), (uint32_t)q2[2] | ((uint32_t)q3[2] << 16),
            (uint32_t)q0[3] | ((uint32_t)q1[3] << 16), (uint32_t)q2[3] | ((uint32_t)q3[3] << 16));
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)r0[66 + ib] | ((uint32_t)r1[66 + ib] << 8) | ((uint32_t)r2[66 + ib] << 16) | ((uint32_t)r3[66 + ib] << 24);
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1152)[g] = make_uint2(d01, d23);
        }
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
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 1056;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 66;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 66;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 66;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 66;
        const int off = 2 + ib * 8;
        uint32_t a0[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            a0[l] = (uint32_t)r0[off + l] | ((uint32_t)r1[off + l] << 8) | ((uint32_t)r2[off + l] << 16) | ((uint32_t)r3[off + l] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(r0 + off + 4);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(r1 + off + 4);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(r2 + off + 4);
        const uint16_t* p3 = reinterpret_cast<const uint16_t*>(r3 + off + 4);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)p0[0] | ((uint32_t)p0[1] << 16), (uint32_t)p1[0] | ((uint32_t)p1[1] << 16),
            (uint32_t)p2[0] | ((uint32_t)p2[1] << 16), (uint32_t)p3[0] | ((uint32_t)p3[1] << 16));
        if (ib == 0) {
            const uint32_t d01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r1)) << 16);
            const uint32_t d23 = (uint32_t)(*reinterpret_cast<const uint16_t*>(r2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(r3)) << 16);
            reinterpret_cast<uint2*>(bp + 1024)[g] = make_uint2(d01, d23);
        }
    }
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
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) reinterpret_cast<uint4*>(s_raw)[i] = reinterpret_cast<const uint4*>(tile_ptr)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    for (int b = warp; b < nb; b += 8) {
        uint8_t* bp = tile_ptr + (size_t)b * 896;
        const uint8_t* r0 = s_raw + (g * 4 + 0) * row_bytes + b * 56;
        const uint8_t* r1 = s_raw + (g * 4 + 1) * row_bytes + b * 56;
        const uint8_t* r2 = s_raw + (g * 4 + 2) * row_bytes + b * 56;
        const uint8_t* r3 = s_raw + (g * 4 + 3) * row_bytes + b * 56;
        uint32_t qs[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            qs[l] = (uint32_t)r0[o] | ((uint32_t)r1[o] << 8) | ((uint32_t)r2[o] << 16) | ((uint32_t)r3[o] << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qs[0], qs[1], qs[2], qs[3]);
        const int ho = 32 + ib * 2;
        const uint32_t h0 = ((uint32_t)(r0[ho] & 0xfu) << 0) | ((uint32_t)(r1[ho] & 0xfu) << 4) | ((uint32_t)(r2[ho] & 0xfu) << 8) | ((uint32_t)(r3[ho] & 0xfu) << 12)
                          | ((uint32_t)(r0[ho] >> 4) << 16) | ((uint32_t)(r1[ho] >> 4) << 20) | ((uint32_t)(r2[ho] >> 4) << 24) | ((uint32_t)(r3[ho] >> 4) << 28);
        const uint32_t h1 = ((uint32_t)(r0[ho+1] & 0xfu) << 0) | ((uint32_t)(r1[ho+1] & 0xfu) << 4) | ((uint32_t)(r2[ho+1] & 0xfu) << 8) | ((uint32_t)(r3[ho+1] & 0xfu) << 12)
                          | ((uint32_t)(r0[ho+1] >> 4) << 16) | ((uint32_t)(r1[ho+1] >> 4) << 20) | ((uint32_t)(r2[ho+1] >> 4) << 24) | ((uint32_t)(r3[ho+1] >> 4) << 28);
        reinterpret_cast<uint2*>(bp + 512)[lane] = make_uint2(h0, h1);
        if (ib == 0) {
            uint2* dst_sc = reinterpret_cast<uint2*>(bp + 768) + g * 4;
            dst_sc[0] = make_uint2(*reinterpret_cast<const uint32_t*>(r0 + 48), *reinterpret_cast<const uint32_t*>(r0 + 52));
            dst_sc[1] = make_uint2(*reinterpret_cast<const uint32_t*>(r1 + 48), *reinterpret_cast<const uint32_t*>(r1 + 52));
            dst_sc[2] = make_uint2(*reinterpret_cast<const uint32_t*>(r2 + 48), *reinterpret_cast<const uint32_t*>(r2 + 52));
            dst_sc[3] = make_uint2(*reinterpret_cast<const uint32_t*>(r3 + 48), *reinterpret_cast<const uint32_t*>(r3 + 52));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_s_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2s_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2s_soa16_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2s_soa16_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2s_soa16_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2s_soa16_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_s_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2s_grid, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1312;
            const uint4 ql4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 sgn4 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t qh4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1280) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2s_soa16_dp32_row(0, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2s_soa16_dp32_row(1, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2s_soa16_dp32_row(2, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2s_soa16_dp32_row(3, ql4, sgn4, qh4, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_s_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2s_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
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
            iq2s_soa16_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2s_soa16_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2s_soa16_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2s_soa16_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_s_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2s_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1312;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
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
            iq2s_soa16_grouped_row(0, ql4, sgn4, qh4, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2s_soa16_grouped_row(1, ql4, sgn4, qh4, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2s_soa16_grouped_row(2, ql4, sgn4, qh4, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2s_soa16_grouped_row(3, ql4, sgn4, qh4, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1); atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_s_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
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
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s8(out +  0, s_grid[((ql4.x >> sh) & 0xffu) | ((qh_r & 3u) << 8)], (sgn4.x >> sh) & 0xffu, db_lo);
        store_dequant8_f16_s8(out +  8, s_grid[((ql4.y >> sh) & 0xffu) | (((qh_r >> 2) & 3u) << 8)], (sgn4.y >> sh) & 0xffu, db_lo);
        store_dequant8_f16_s8(out + 16, s_grid[((ql4.z >> sh) & 0xffu) | (((qh_r >> 4) & 3u) << 8)], (sgn4.z >> sh) & 0xffu, db_hi);
        store_dequant8_f16_s8(out + 24, s_grid[((ql4.w >> sh) & 0xffu) | (((qh_r >> 6) & 3u) << 8)], (sgn4.w >> sh) & 0xffu, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_xxs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3xxs_grid, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq3xxs_soa16_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq3xxs_soa16_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq3xxs_soa16_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq3xxs_soa16_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.25f, v1 = warp_reduce_sum8(a1) * 0.25f;
        const float v2 = warp_reduce_sum8(a2) * 0.25f, v3 = warp_reduce_sum8(a3) * 0.25f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq3_xxs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.25f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq3xxs_soa16_dp32_row(0, ql_lo, ql_hi, aux4.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq3xxs_soa16_dp32_row(1, ql_lo, ql_hi, aux4.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq3xxs_soa16_dp32_row(2, ql_lo, ql_hi, aux4.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq3xxs_soa16_dp32_row(3, ql_lo, ql_hi, aux4.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq3_xxs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint32_t* __restrict__ iq3xxs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ float s_gu[128];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq3xxs_soa16_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq3xxs_soa16_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq3xxs_soa16_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.25f, v1 = warp_reduce_sum8(acc1[m]) * 0.25f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.25f, v3 = warp_reduce_sum8(acc3[m]) * 0.25f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq3_xxs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint32_t* __restrict__ iq3xxs_grid, int n_descs, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1568;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1568;
            const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq3xxs_soa16_grouped_row(0, ql_lo, ql_hi, aux4.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq3xxs_soa16_grouped_row(1, ql_lo, ql_hi, aux4.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq3xxs_soa16_grouped_row(2, ql_lo, ql_hi, aux4.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq3xxs_soa16_grouped_row(3, ql_lo, ql_hi, aux4.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.25f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1); atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq3_xxs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
    const uint4 ql_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 ql_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint4 aux4 = __ldg(reinterpret_cast<const uint4*>(bp + 1024) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1536) + g);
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
        store_dequant8_f16_s7(out +  0, make_uint2(s_grid[(ql_lo.x >> sh) & 0xffu], s_grid[(ql_lo.y >> sh) & 0xffu]), a1 & 127u, db);
        store_dequant8_f16_s7(out +  8, make_uint2(s_grid[(ql_lo.z >> sh) & 0xffu], s_grid[(ql_lo.w >> sh) & 0xffu]), (a1 >> 7) & 127u, db);
        store_dequant8_f16_s7(out + 16, make_uint2(s_grid[(ql_hi.x >> sh) & 0xffu], s_grid[(ql_hi.y >> sh) & 0xffu]), (a1 >> 14) & 127u, db);
        store_dequant8_f16_s7(out + 24, make_uint2(s_grid[(ql_hi.z >> sh) & 0xffu], s_grid[(ql_hi.w >> sh) & 0xffu]), (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xs_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xs_soa16_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xs_soa16_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xs_soa16_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xs_soa16_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2xs_grid, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xs_soa16_dp32_row(0, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xs_soa16_dp32_row(1, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xs_soa16_dp32_row(2, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xs_soa16_dp32_row(3, qs_lo, qs_hi, sc4, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xs_soa16_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xs_soa16_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xs_soa16_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq2_xs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2xs_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1184;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1184;
            const uint4 qs_lo = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 qs_hi = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1152) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xs_soa16_grouped_row(0, qs_lo, qs_hi, sc4, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xs_soa16_grouped_row(1, qs_lo, qs_hi, sc4, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xs_soa16_grouped_row(2, qs_lo, qs_hi, sc4, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xs_soa16_grouped_row(3, qs_lo, qs_hi, sc4, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1); atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
) {
    __shared__ uint2 s_grid[512];
    #pragma unroll
    for (int i = threadIdx.x; i < 512; i += 256) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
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
        const int q_sh = (r & 1) * 16;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc_b = (sc4 >> (r * 8)) & 0xffu;
        const float db_lo = dw * (0.125f * (float)(((sc_b & 0x0fu) << 1) | 1u));
        const float db_hi = dw * (0.125f * (float)(((sc_b >> 4) << 1) | 1u));
        const uint32_t q0 = (((r < 2) ? qs_lo.x : qs_lo.y) >> q_sh) & 0xffffu;
        const uint32_t q1 = (((r < 2) ? qs_lo.z : qs_lo.w) >> q_sh) & 0xffffu;
        const uint32_t q2 = (((r < 2) ? qs_hi.x : qs_hi.y) >> q_sh) & 0xffffu;
        const uint32_t q3 = (((r < 2) ? qs_hi.z : qs_hi.w) >> q_sh) & 0xffffu;
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s7(out +  0, s_grid[q0 & 511u], q0 >> 9, db_lo);
        store_dequant8_f16_s7(out +  8, s_grid[q1 & 511u], q1 >> 9, db_lo);
        store_dequant8_f16_s7(out + 16, s_grid[q2 & 511u], q2 >> 9, db_hi);
        store_dequant8_f16_s7(out + 24, s_grid[q3 & 511u], q3 >> 9, db_hi);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xxs_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xxs_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xxs_soa16_dp32_row(0, aux0, aux1.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xxs_soa16_dp32_row(1, aux0, aux1.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xxs_soa16_dp32_row(2, aux0, aux1.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xxs_soa16_dp32_row(3, aux0, aux1.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq2_xxs_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            iq2xxs_soa16_dp32_row(0, aux0, aux1.x, s_grid, x0, x1, x2, x3, dw01.x, dy, a0);
            iq2xxs_soa16_dp32_row(1, aux0, aux1.y, s_grid, x0, x1, x2, x3, dw01.y, dy, a1);
            iq2xxs_soa16_dp32_row(2, aux0, aux1.z, s_grid, x0, x1, x2, x3, dw23.x, dy, a2);
            iq2xxs_soa16_dp32_row(3, aux0, aux1.w, s_grid, x0, x1, x2, x3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq2xxs_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ float s_gu[128];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_grouped_row(0, aux0, aux1.x, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq2xxs_soa16_grouped_row(1, aux0, aux1.y, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq2xxs_soa16_grouped_row(2, aux0, aux1.z, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq2xxs_soa16_grouped_row(3, aux0, aux1.w, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_grouped_iq2_xxs_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq2xxs_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 1056;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 1056;
            const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const int b_ib = b * 8 + ib;
            iq2xxs_soa16_grouped_row(0, aux0, aux1.x, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq2xxs_soa16_grouped_row(1, aux0, aux1.y, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq2xxs_soa16_grouped_row(2, aux0, aux1.z, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq2xxs_soa16_grouped_row(3, aux0, aux1.w, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1); atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_iq2_xxs_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
    const uint4 aux0 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint4 aux1 = __ldg(reinterpret_cast<const uint4*>(bp + 512) + lane);
    const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 1024) + g);
    const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
    const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int sh = r * 8;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t a1 = (r == 0) ? aux1.x : (r == 1) ? aux1.y : (r == 2) ? aux1.z : aux1.w;
        const float db = dw * (0.125f * (float)(((a1 >> 28) << 1) | 1u));
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        store_dequant8_f16_s7(out +  0, s_grid[(aux0.x >> sh) & 0xffu], a1 & 127u, db);
        store_dequant8_f16_s7(out +  8, s_grid[(aux0.y >> sh) & 0xffu], (a1 >> 7) & 127u, db);
        store_dequant8_f16_s7(out + 16, s_grid[(aux0.z >> sh) & 0xffu], (a1 >> 14) & 127u, db);
        store_dequant8_f16_s7(out + 24, s_grid[(aux0.w >> sh) & 0xffu], (a1 >> 21) & 127u, db);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_topk_iq1_m_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq1s_grid, int ff_exp, int K
) {
    __shared__ uint2 s_grid[2048];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            iq1m_soa16_dp32_row(0, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
            iq1m_soa16_dp32_row(1, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
            iq1m_soa16_dp32_row(2, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
            iq1m_soa16_dp32_row(3, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * 0.125f, v1 = warp_reduce_sum8(a1) * 0.125f;
        const float v2 = warp_reduce_sum8(a2) * 0.125f, v3 = warp_reduce_sum8(a3) * 0.125f;
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_topk_iq1_m_soa16_down_p4(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ tmp_down, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = n_hits * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_n, t_n = tile - h * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(desc->d_ptrs[h]) + (size_t)(t_n * 8 + warp) * tile_bytes;
        const float wt = desc->weights[h] * 0.125f;
        const block_q8_1_qw* y_row = mid_base + (size_t)h * nb32;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const block_q8_1_qw* yb = y_row + b * 8 + ib;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            const int sq0 = __dp4a(0x01010101, x0.x, __dp4a(0x01010101, x0.y, 0));
            const int sq1 = __dp4a(0x01010101, x1.x, __dp4a(0x01010101, x1.y, 0));
            const int sq2 = __dp4a(0x01010101, x2.x, __dp4a(0x01010101, x2.y, 0));
            const int sq3 = __dp4a(0x01010101, x3.x, __dp4a(0x01010101, x3.y, 0));
            iq1m_soa16_dp32_row(0, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.x, dy, a0);
            iq1m_soa16_dp32_row(1, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw01.y, dy, a1);
            iq1m_soa16_dp32_row(2, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.x, dy, a2);
            iq1m_soa16_dp32_row(3, qs4, qh4, sc24, s_grid, x0, x1, x2, x3, sq0, sq1, sq2, sq3, dw23.y, dy, a3);
        }
        const float v0 = warp_reduce_sum8(a0) * wt, v1 = warp_reduce_sum8(a1) * wt;
        const float v2 = warp_reduce_sum8(a2) * wt, v3 = warp_reduce_sum8(a3) * wt;
        if (ib == 0) *reinterpret_cast<float4*>(tmp_down + (size_t)h * N + row_base + g * 4) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, const uint64_t* __restrict__ iq1s_grid, int n_descs, int ff_exp, int K
) {
    __shared__ uint2 s_grid[2048];
    __shared__ float s_gu[128];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 8, nb32_x = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const int b_ib = b * 8 + ib;
            iq1m_soa16_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc0);
            iq1m_soa16_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc1);
            iq1m_soa16_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc2);
            iq1m_soa16_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, x_base, nb32_x, b_ib, m_cnt, dp->tok_ids[0], dp->tok_ids[1], dp->tok_ids[2], dp->tok_ids[3], acc3);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]) * 0.125f, v1 = warp_reduce_sum8(acc1[m]) * 0.125f;
            const float v2 = warp_reduce_sum8(acc2[m]) * 0.125f, v3 = warp_reduce_sum8(acc3[m]) * 0.125f;
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq1_m_soa16_down(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ mid_q8,
    float* __restrict__ dst_cur, const uint64_t* __restrict__ iq1s_grid, int n_descs, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int nb = K >> 8, nb32 = K >> 5, n_tiles_n = (N + 127) >> 7, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_n;
    const size_t tile_bytes = (size_t)nb * 896;
    const block_q8_1_qw* mid_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_n, t_n = tile - di * n_tiles_n, row_base = t_n * 128 + warp * 16;
        if (row_base >= N) continue;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt, mb = dp->mid_base;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(dp->down_ptr) + (size_t)(t_n * 8 + warp) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w_tile + (size_t)b * 896;
            const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
            const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
            uint32_t sc24;
            float2 dw01, dw23;
            iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
            const int b_ib = b * 8 + ib;
            iq1m_soa16_grouped_row(0, qs4, qh4, sc24, dw01.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc0);
            iq1m_soa16_grouped_row(1, qs4, qh4, sc24, dw01.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc1);
            iq1m_soa16_grouped_row(2, qs4, qh4, sc24, dw23.x, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc2);
            iq1m_soa16_grouped_row(3, qs4, qh4, sc24, dw23.y, s_grid, mid_base, nb32, b_ib, m_cnt, mb, mb+1, mb+2, mb+3, acc3);
        }
        const int r0 = row_base + g * 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cnt) {
                const float wt = dp->weights[m] * 0.125f;
                const float v0 = warp_reduce_sum8(acc0[m]) * wt, v1 = warp_reduce_sum8(acc1[m]) * wt;
                const float v2 = warp_reduce_sum8(acc2[m]) * wt, v3 = warp_reduce_sum8(acc3[m]) * wt;
                if (ib == 0) {
                    float* dst = dst_cur + (size_t)dp->tok_ids[m] * N + r0;
                    atomicAdd(dst + 0, v0); atomicAdd(dst + 1, v1); atomicAdd(dst + 2, v2); atomicAdd(dst + 3, v3);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_dequant_iq1_m_soa16_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K >> 8, tile_blk = blockIdx.x * 8 + warp;
    if (tile_blk >= (N >> 4) * nb) return;
    const int tile = tile_blk / nb, b = tile_blk - tile * nb, g = lane >> 3, ib = lane & 7;
    const uint8_t* bp = W + (size_t)tile * (size_t)nb * 896 + (size_t)b * 896;
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(bp) + lane);
    const uint2 qh4 = __ldg(reinterpret_cast<const uint2*>(bp + 512) + lane);
    uint32_t sc24;
    float2 dw01, dw23;
    iq1m_soa16_load_scales(bp, g, ib, sc24, dw01, dw23);
    const int n0 = tile * 16 + g * 4;
    const size_t k_off = (size_t)b * 256 + ib * 32;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int qs_sh = r * 8, qh_sh0 = r * 4, qh_sh1 = 16 + r * 4;
        const float dw = (r == 0) ? dw01.x : (r == 1) ? dw01.y : (r == 2) ? dw23.x : dw23.y;
        const uint32_t sc6 = (sc24 >> (r * 6)) & 63u;
        const float dl_lo = dw * (float)(((sc6 & 7u) << 1) | 1u);
        const float dl_hi = dw * (float)(((sc6 >> 3) << 1) | 1u);
        const uint2 gv[4] = {
            s_grid[((qs4.x >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh0) & 7u) << 8)],
            s_grid[((qs4.y >> qs_sh) & 0xffu) | (((qh4.x >> qh_sh1) & 7u) << 8)],
            s_grid[((qs4.z >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh0) & 7u) << 8)],
            s_grid[((qs4.w >> qs_sh) & 0xffu) | (((qh4.y >> qh_sh1) & 7u) << 8)]
        };
        const float del[4] = {
            (qh4.x & (8u << qh_sh0)) ? -0.125f : 0.125f, (qh4.x & (8u << qh_sh1)) ? -0.125f : 0.125f,
            (qh4.y & (8u << qh_sh0)) ? -0.125f : 0.125f, (qh4.y & (8u << qh_sh1)) ? -0.125f : 0.125f
        };
        __half* out = dst + (size_t)(n0 + r) * (size_t)K + k_off;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float dl = (c < 2) ? dl_lo : dl_hi;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[c * 8 + j] = __float2half_rn(dl * ((float)(int8_t)((gv[c].x >> (8 * j)) & 0xffu) + del[c]));
                out[c * 8 + 4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv[c].y >> (8 * j)) & 0xffu) + del[c]));
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_iq4_nl_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 5, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb * 288;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* yb = y_row + b;
            const float dy = __ldg(&yb->ds.x);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
            a0 = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), a0);
            a1 = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), a1);
            a2 = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), a2);
            a3 = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_iq4_nl_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb * 288;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = ib; b < nb; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* yb = x_base + (size_t)dp->tok_ids[m] * nb + b;
                    const float dy = __ldg(&yb->ds.x);
                    const int2* qp = reinterpret_cast<const int2*>(yb->qs);
                    const int2 x0 = __ldg(qp+0), x1 = __ldg(qp+1), x2 = __ldg(qp+2), x3 = __ldg(qp+3);
                    acc0[m] = fmaf(dw01.x * dy, (float)iq4_chunk4_dp(q3, 0, x1.y, x3.y, iq4_chunk4_dp(q2, 0, x1.x, x3.x, iq4_chunk4_dp(q1, 0, x0.y, x2.y, iq4_chunk4_dp(q0, 0, x0.x, x2.x, 0)))), acc0[m]);
                    acc1[m] = fmaf(dw01.y * dy, (float)iq4_chunk4_dp(q3, 8, x1.y, x3.y, iq4_chunk4_dp(q2, 8, x1.x, x3.x, iq4_chunk4_dp(q1, 8, x0.y, x2.y, iq4_chunk4_dp(q0, 8, x0.x, x2.x, 0)))), acc1[m]);
                    acc2[m] = fmaf(dw23.x * dy, (float)iq4_chunk4_dp(q3, 16, x1.y, x3.y, iq4_chunk4_dp(q2, 16, x1.x, x3.x, iq4_chunk4_dp(q1, 16, x0.y, x2.y, iq4_chunk4_dp(q0, 16, x0.x, x2.x, 0)))), acc2[m]);
                    acc3[m] = fmaf(dw23.y * dy, (float)iq4_chunk4_dp(q3, 24, x1.y, x3.y, iq4_chunk4_dp(q2, 24, x1.x, x3.x, iq4_chunk4_dp(q1, 24, x0.y, x2.y, iq4_chunk4_dp(q0, 24, x0.x, x2.x, 0)))), acc3[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_topk_q2_0_soa16_gu_q8(
    const MoeTopKDesc* __restrict__ desc, const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int n_hits = desc->n_hits;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb64 = K >> 6, n_tiles_h = ff_exp >> 6, n_q8_h = ff_exp >> 5, total_tiles = n_hits * n_tiles_h;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const block_q8_1_qw* y_row = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int h = tile / n_tiles_h, blk64 = tile - h * n_tiles_h;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? desc->u_ptrs[h] : desc->g_ptrs[h]) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const block_q8_1_qw* y0 = y_row + b * 2;
            const block_q8_1_qw* y1 = y0 + 1;
            const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
            const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
            const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
            const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
            const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
            const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
            a0 = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), a0);
            a1 = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), a1);
            a2 = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), a2);
            a3 = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0) + fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), a3);
        }
        const float v0 = warp_reduce_sum8(a0), v1 = warp_reduce_sum8(a1);
        const float v2 = warp_reduce_sum8(a2), v3 = warp_reduce_sum8(a3);
        if (ib == 0) {
            const int base = is_up * 64 + w_sub * 16 + g * 4;
            s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
        }
        __syncthreads();
        if (warp < 2) {
            const int r_idx = warp * 32 + lane;
            const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)h * n_q8_h + blk64 * 2 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
        }
        if (tile + (int)gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_grouped_q2_0_soa16_gu_q8(
    const MoeGroupDesc* __restrict__ descs, const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8, int n_descs, int ff_exp, int K
) {
    __shared__ float s_gu[128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, ib = lane & 7;
    const int is_up = warp >> 2, w_sub = warp & 3;
    const int nb64 = K >> 6, nb32 = K >> 5, n_tiles_d = ff_exp >> 6, n_q8_d = ff_exp >> 5, total_tiles = ((n_descs >= 0) ? n_descs : descs[-n_descs].m_cnt) * n_tiles_d;
    const size_t tile_bytes = (size_t)nb64 * 288;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int di = tile / n_tiles_d, blk64 = tile - di * n_tiles_d;
        const MoeGroupDesc* dp = descs + di;
        const int m_cnt = dp->m_cnt;
        const uint8_t* w_tile = reinterpret_cast<const uint8_t*>(is_up ? dp->up_ptr : dp->gate_ptr) + (size_t)(blk64 * 4 + w_sub) * tile_bytes;
        float acc0[4] = {0.f,0.f,0.f,0.f}, acc1[4] = {0.f,0.f,0.f,0.f}, acc2[4] = {0.f,0.f,0.f,0.f}, acc3[4] = {0.f,0.f,0.f,0.f};
        for (int b = ib; b < nb64; b += 8) {
            const uint8_t* bp = w_tile + (size_t)b * 288;
            const uint2 d4 = __ldg(reinterpret_cast<const uint2*>(bp + 256) + g);
            const float2 dw01 = __half22float2(*reinterpret_cast<const __half2*>(&d4.x));
            const float2 dw23 = __half22float2(*reinterpret_cast<const __half2*>(&d4.y));
            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 0);
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 1);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y0 = x_base + (size_t)dp->tok_ids[m] * nb32 + b * 2;
                    const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
                    const int2* p0 = reinterpret_cast<const int2*>(y0->qs);
                    const int2 x00 = __ldg(p0+0), x01 = __ldg(p0+1), x02 = __ldg(p0+2), x03 = __ldg(p0+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 0, x02, x03, q2_0_u4_dp(q0, 0, x00, x01, 0)), -sy0), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 8, x02, x03, q2_0_u4_dp(q0, 8, x00, x01, 0)), -sy0), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy0, (float)q2_0_u4_dp(q1, 16, x02, x03, q2_0_u4_dp(q0, 16, x00, x01, 0)), -sy0), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy0, (float)q2_0_u4_dp(q1, 24, x02, x03, q2_0_u4_dp(q0, 24, x00, x01, 0)), -sy0), acc3[m]);
                }
            }
            const uint4 q2 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 2);
            const uint4 q3 = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + 3);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < m_cnt) {
                    const block_q8_1_qw* y1 = x_base + (size_t)dp->tok_ids[m] * nb32 + b * 2 + 1;
                    const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);
                    const int2* p1 = reinterpret_cast<const int2*>(y1->qs);
                    const int2 x10 = __ldg(p1+0), x11 = __ldg(p1+1), x12 = __ldg(p1+2), x13 = __ldg(p1+3);
                    acc0[m] = fmaf(dw01.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 0, x12, x13, q2_0_u4_dp(q2, 0, x10, x11, 0)), -sy1), acc0[m]);
                    acc1[m] = fmaf(dw01.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 8, x12, x13, q2_0_u4_dp(q2, 8, x10, x11, 0)), -sy1), acc1[m]);
                    acc2[m] = fmaf(dw23.x, fmaf(dy1, (float)q2_0_u4_dp(q3, 16, x12, x13, q2_0_u4_dp(q2, 16, x10, x11, 0)), -sy1), acc2[m]);
                    acc3[m] = fmaf(dw23.y, fmaf(dy1, (float)q2_0_u4_dp(q3, 24, x12, x13, q2_0_u4_dp(q2, 24, x10, x11, 0)), -sy1), acc3[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= m_cnt) break;
            const float v0 = warp_reduce_sum8(acc0[m]), v1 = warp_reduce_sum8(acc1[m]);
            const float v2 = warp_reduce_sum8(acc2[m]), v3 = warp_reduce_sum8(acc3[m]);
            if (ib == 0) {
                const int base = is_up * 64 + w_sub * 16 + g * 4;
                s_gu[base + 0] = v0; s_gu[base + 1] = v1; s_gu[base + 2] = v2; s_gu[base + 3] = v3;
            }
            __syncthreads();
            if (warp < 2) {
                const int r_idx = warp * 32 + lane;
                const float v = siluf_fast(s_gu[r_idx]) * s_gu[64 + r_idx];
                const float amax = warp_reduce_max(fabsf(v));
                const float dq = amax / 127.0f;
                const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                const float sum_q = warp_reduce_sum((float)q);
                block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mid_q8) + (size_t)(dp->mid_base + m) * n_q8_d + blk64 * 2 + warp;
                out->qs[lane] = (int8_t)q;
                if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
            }
            __syncthreads();
        }
    }
}

}

__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t i8x2_to_h2_sm75(uint16_t raw2) {
    const uint32_t x = (uint32_t)raw2 ^ 0x8080u;
    const uint32_t y = ((x & 0xffu) | 0x6400u) | (((x & 0xff00u) << 8) | 0x64000000u);
    const uint32_t bias = 0x64806480u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y), *reinterpret_cast<const __half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_sm75(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma1688_f32_f16_sm75(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ void fwht256_smem(float* s, int tid) {
    for (int stride = 1; stride < 256; stride <<= 1) {
        const int half = tid & (stride - 1);
        const int blk = tid & ~(stride - 1);
        const int i0 = (blk << 1) + half;
        if (i0 < 256) {
            const float a = s[i0];
            const float b = s[i0 + stride];
            s[i0] = a + b;
            s[i0 + stride] = a - b;
        }
        __syncthreads();
    }
    s[tid] *= 0.0625f;
    __syncthreads();
}

__device__ __forceinline__ int block_scan_1024(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ uint32_t radix_kth_smem(
    const uint32_t* keys, int count, int k_want, uint32_t* s_hist, int tid
) {
    uint32_t prefix = 0u;
    int rem = k_want;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int i = tid; i < count; i += 256) {
            const uint32_t kv = keys[i];
            if ((kv & mask) == prefix) {
                atomicAdd(&s_hist[(kv >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = (int)s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_hist[0] = (uint32_t)chosen;
            s_hist[1] = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= (s_hist[0] << shift);
        rem = (int)s_hist[1];
        __syncthreads();
    }
    return prefix;
}

__device__ __forceinline__ uint32_t radix_kth_global(
    const float* scores, int n_blocks, int k_want, uint32_t* s_hist, int tid
) {
    uint32_t prefix = 0u;
    int rem = k_want;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int i = tid; i < n_blocks; i += 256) {
            const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
            if ((kv & mask) == prefix) {
                atomicAdd(&s_hist[(kv >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = (int)s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_hist[0] = (uint32_t)chosen;
            s_hist[1] = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= (s_hist[0] << shift);
        rem = (int)s_hist[1];
        __syncthreads();
    }
    return prefix;
}

__device__ __forceinline__ void topk_sample_emit_blks(
    const float* scores, int n_blocks, int k_blk, int* out_blks, uint32_t* s_keys, int* s_ids, uint32_t* s_hist, int* s_ctl, int tid
) {
    if (n_blocks <= 0) {
        for (int i = tid; i < k_blk; i += 256) out_blks[i] = -1;
        return;
    }
    if (n_blocks <= k_blk) {
        for (int i = tid; i < k_blk; i += 256) {
            out_blks[i] = (i < n_blocks && __ldg(scores + i) > -1e29f) ? i : -1;
        }
        return;
    }
    const int stride = (n_blocks <= 4096) ? 1 : (n_blocks <= 32768) ? 16 : (n_blocks <= 131072) ? 64 : ((n_blocks + 2047) >> 11);
    bool use_smem_cands = false;
    int cand_cnt = 0;
    if (stride > 1) {
        const int n_samp = (n_blocks + stride - 1) / stride;
        const int cap_samp = (n_samp <= 2048) ? n_samp : 2048;
        for (int i = tid; i < cap_samp; i += 256) {
            s_keys[i] = f32_to_ord_u32(__ldg(scores + i * stride));
        }
        __syncthreads();
        const int k_samp = min(cap_samp, max((1280 + stride - 1) / stride, (k_blk + stride - 1) / stride + 4));
        const uint32_t lb = radix_kth_smem(s_keys, cap_samp, k_samp, s_hist, tid);
        if (tid == 0) s_ctl[0] = 0;
        __syncthreads();
        for (int i = tid; i < n_blocks; i += 256) {
            const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
            if (kv >= lb) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < 2048) {
                    s_keys[pos] = kv;
                    s_ids[pos] = i;
                }
            }
        }
        __syncthreads();
        cand_cnt = s_ctl[0];
        if (cand_cnt >= k_blk && cand_cnt <= 2048) {
            use_smem_cands = true;
        }
    }

    if (use_smem_cands) {
        const uint32_t thresh = radix_kth_smem(s_keys, cand_cnt, k_blk, s_hist, tid);
        if (tid == 0) {
            s_ctl[0] = 0;
            s_ctl[1] = 0;
        }
        __syncthreads();
        for (int i = tid; i < cand_cnt; i += 256) {
            if (s_keys[i] > thresh) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < k_blk) out_blks[pos] = s_ids[i];
            }
        }
        __syncthreads();
        const int gt_cnt = min(s_ctl[0], k_blk);
        const int eq_need = k_blk - gt_cnt;
        if (eq_need > 0) {
            for (int i = tid; i < cand_cnt; i += 256) {
                if (s_keys[i] == thresh) {
                    const int pos = atomicAdd(&s_ctl[1], 1);
                    if (pos < 2048) s_keys[pos] = (uint32_t)s_ids[i];
                }
            }
            __syncthreads();
            const int eq_cnt = min(s_ctl[1], 2048);
            if (eq_cnt > 0) {
                const uint32_t min_id_inv = radix_kth_smem(s_keys, eq_cnt, eq_cnt - min(eq_cnt, eq_need) + 1, s_hist, tid);
                if (tid == 0) s_ctl[0] = gt_cnt;
                __syncthreads();
                for (int i = tid; i < eq_cnt; i += 256) {
                    const uint32_t bid = s_keys[i];
                    if (bid <= min_id_inv) {
                        const int pos = atomicAdd(&s_ctl[0], 1);
                        if (pos < k_blk) out_blks[pos] = (int)bid;
                    }
                }
                __syncthreads();
            }
        }
        const int filled = s_ctl[0];
        for (int i = filled + tid; i < k_blk; i += 256) out_blks[i] = -1;
        return;
    }

    const uint32_t thresh = radix_kth_global(scores, n_blocks, k_blk, s_hist, tid);
    if (tid == 0) s_ctl[0] = 0;
    __syncthreads();
    for (int i = tid; i < n_blocks; i += 256) {
        const uint32_t kv = f32_to_ord_u32(__ldg(scores + i));
        if (kv > thresh) {
            const int pos = atomicAdd(&s_ctl[0], 1);
            if (pos < k_blk) out_blks[pos] = i;
        }
    }
    __syncthreads();
    const int cur = s_ctl[0];
    if (cur < k_blk) {
        for (int i = tid; i < n_blocks; i += 256) {
            if (f32_to_ord_u32(__ldg(scores + i)) == thresh) {
                const int pos = atomicAdd(&s_ctl[0], 1);
                if (pos < k_blk) out_blks[pos] = i;
            }
        }
        __syncthreads();
        const int filled = s_ctl[0];
        for (int i = filled + tid; i < k_blk; i += 256) out_blks[i] = -1;
    }
    __syncthreads();
}

template<int MT>
__device__ __forceinline__ void hc_up_mix_q8_0_soa_mt_impl(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr,
    int (*s_lo_q)[8],
    float* s_lo_d,
    float (*s_gate)[4][32]
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_lr >> 5;
    const int total_b = MT * nb;

    for (int tb = warp; tb < total_b; tb += 8) {
        const int tm = tb / nb;
        const int b = tb - tm * nb;
        const float xv = lo_f32[(size_t)tm * hc_lr + b * 32 + lane];
        const float amax = warp_reduce_max(fabsf(xv));
        const float dx = amax / 127.0f;
        const float idx = (dx > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(xv * idx)));
        const uint32_t qb = (uint32_t)(q & 0xff);
        const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb, 3);
        if ((lane & 3) == 0) {
            s_lo_q[tb][lane >> 2] = (int)(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) s_lo_d[tb] = dx;
    }
    __syncthreads();

    const size_t total_blks = (size_t)hc * (size_t)D * (size_t)nb;
    const int* qs_all = reinterpret_cast<const int*>(W_q8_soa);
    const __half* d_all = reinterpret_cast<const __half*>(W_q8_soa + total_blks * 32);
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int n_rows_blk = hc * 32;
    for (int r0 = warp * 4; r0 < n_rows_blk; r0 += 32) {
        const int r = r0 + g;
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const size_t bi0 = (size_t)row * nb;
        float acc[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) acc[tm] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = bi0 + (size_t)b;
            const int wq = __ldg(qs_all + bi * 8 + ib);
            const float dw = __half2float(__ldg(d_all + bi));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                const int tb = tm * nb + b;
                acc[tm] = fmaf(dw * s_lo_d[tb], (float)__dp4a(wq, s_lo_q[tb][ib], 0), acc[tm]);
            }
        }
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const float v = warp_reduce_sum8(acc[tm]);
            if (ib == 0) s_gate[tm][c][j_loc] = v;
        }
    }
    __syncthreads();

    if (warp < MT) {
        const int tm = warp;
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[((size_t)tm * hc + c) * D + j], sigmoidf_fast(s_gate[tm][c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[(size_t)tm * D + j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + (size_t)tm * (D >> 5) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__device__ __forceinline__ void mma8816_s32_s8_sm75(int& d0, int& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
}

__device__ __forceinline__ uint32_t pack_q2_0_byte_s8(uint8_t u) {
    const uint32_t b0 = (uint32_t)((int)(u & 3u) - 1) & 0xffu;
    const uint32_t b1 = (uint32_t)((int)((u >> 2) & 3u) - 1) & 0xffu;
    const uint32_t b2 = (uint32_t)((int)((u >> 4) & 3u) - 1) & 0xffu;
    const uint32_t b3 = (uint32_t)((int)((u >> 6) & 3u) - 1) & 0xffu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

union TcPrefillGuSmem {
    struct {
        int8_t x[32][36];
        int8_t w[32][36];
        float xd[32];
        float wd0[32];
        float wd1[32];
    } mm;
    float mid[32][32];
};

struct TcPrefillDnSmem {
    int8_t x[32][36];
    int8_t w[32][36];
    float xd[32];
    float wd0[32];
    float wd1[32];
};

struct TcLoaderIq3S {
    const uint32_t* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1760 + (size_t)b * 1760;
            const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 4 + (l & 1) * 2;
            const uint32_t q0 = (__ldg(ql_p + 0) >> sh) & 0xffu;
            const uint32_t q1 = (__ldg(ql_p + 1) >> sh) & 0xffu;
            const uint32_t sg = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t qh_r = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1536) + lane_s) >> sh) & 0xffu;
            const uint32_t i0 = q0 | (((qh_r >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh_r >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1664) + g * 4 + (ib >> 1)) >> sh) & 0xffu;
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1728) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 440;
            const uint32_t q0 = __ldg(r4 + rr * 64 + ib * 8 + l * 2);
            const uint32_t q1 = __ldg(r4 + rr * 64 + ib * 8 + l * 2 + 1);
            const uint32_t qh = __ldg(r4 + 384 + rr * 8 + ib);
            const uint32_t sg = __ldg(r4 + 256 + rr * 32 + ib * 4 + l);
            const uint32_t i0 = q0 | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 432 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 416 + rr * 4 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = dw * (float)(2u * sc + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 110 + (size_t)b * 110;
            const uint32_t q0 = __ldg(blk + 2 + ib * 8 + l * 2);
            const uint32_t q1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
            const uint32_t qh = __ldg(blk + 66 + ib);
            const uint32_t sg = __ldg(blk + 74 + ib * 4 + l);
            const uint32_t i0 = q0 | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = q1 | (((qh >> (2 * l + 1)) & 1u) << 8);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[i0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[i1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = dw * (float)(2u * sc + 1u);
            }
        }
    }
};

struct TcLoaderIq3Xxs {
    const uint32_t* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1568 + (size_t)b * 1568;
            const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 4 + (l & 1) * 2;
            const uint32_t g0 = (__ldg(ql_p + 0) >> sh) & 0xffu;
            const uint32_t g1 = (__ldg(ql_p + 1) >> sh) & 0xffu;
            const uint32_t aux = __ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s * 4 + rg);
            const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1536) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = 0.25f * dw * (float)(2u * (aux >> 28) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 408;
            const uint32_t g0 = __ldg(r4 + rr * 64 + ib * 8 + l * 2);
            const uint32_t g1 = __ldg(r4 + rr * 64 + ib * 8 + l * 2 + 1);
            const uint32_t sg = __ldg(r4 + 256 + rr * 32 + ib * 4 + l);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 400 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 384 + rr * 4 + (ib >> 1));
                const uint32_t sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
                s_wd0[r] = 0.25f * dw * (float)(2u * sc + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 98 + (size_t)b * 98;
            const uint32_t g0 = __ldg(blk + 2 + ib * 8 + l * 2);
            const uint32_t g1 = __ldg(blk + 2 + ib * 8 + l * 2 + 1);
            const uint32_t aux = load_u32_ldg_aligned2(blk + 66 + ib * 4);
            const uint32_t sg = parity_sign8((aux >> (7 * l)) & 127u);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(s_grid[g0], sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(s_grid[g1], (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                s_wd0[r] = 0.25f * dw * (float)(2u * (aux >> 28) + 1u);
            }
        }
    }
};

struct TcLoaderIq2S {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) {
                s_wd0[r] = 0.0f;
                s_wd1[r] = 0.0f;
            }
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1312 + (size_t)b * 1312;
            const uint32_t ql = (__ldg(reinterpret_cast<const uint32_t*>(bp) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t sg = (__ldg(reinterpret_cast<const uint32_t*>(bp + 512) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t qh_r = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s) >> sh) & 0xffu;
            const uint32_t idx = ql | (((qh_r >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1280) + g * 4 + rg);
                const float dw = 0.125f * __half2float(*reinterpret_cast<const __half*>(&dh));
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1152) + lane_s) >> sh) & 0xffu;
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 328;
            const uint32_t ql = __ldg(r4 + rr * 32 + ib * 4 + l);
            const uint32_t sg = __ldg(r4 + 128 + rr * 32 + ib * 4 + l);
            const uint32_t qh = __ldg(r4 + 256 + rr * 8 + ib);
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 320 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 288 + rr * 8 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 82 + (size_t)b * 82;
            const uint32_t ql = __ldg(blk + 2 + ib * 4 + l);
            const uint32_t sg = __ldg(blk + 34 + ib * 4 + l);
            const uint32_t qh = __ldg(blk + 66 + ib);
            const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
            const uint2 gv = s_grid[idx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 74 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        }
    }
};

struct TcLoaderIq2Xs {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) {
                s_wd0[r] = 0.0f;
                s_wd1[r] = 0.0f;
            }
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1184 + (size_t)b * 1184;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(bp + ((l >> 1) ? 512 : 0)) + lane_s * 8 + (l & 1) * 4 + rg);
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint32_t sc_b = (__ldg(reinterpret_cast<const uint32_t*>(bp + 1024) + lane_s) >> sh) & 0xffu;
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1152) + g * 4 + rg);
                const float dw = 0.125f * __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 296;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(r4 + rr * 64 + (ib * 4 + l) * 2));
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 288 + rr * 2)));
                const uint8_t sc_b = __ldg(r4 + 256 + rr * 8 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 74 + (size_t)b * 74;
            const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2));
            const uint2 gv = s_grid[qs & 511u];
            const uint32_t sg = parity_sign8(qs >> 9);
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = 0.125f * __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint8_t sc_b = __ldg(blk + 66 + ib);
                s_wd0[r] = dw * (float)(2u * (sc_b & 0x0fu) + 1u);
                s_wd1[r] = dw * (float)(2u * (sc_b >> 4) + 1u);
            }
        }
    }
};

struct TcLoaderIq2Xxs {
    const uint2* s_grid;
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 1056 + (size_t)b * 1056;
            const uint32_t gidx = (__ldg(reinterpret_cast<const uint32_t*>(bp) + lane_s * 4 + l) >> sh) & 0xffu;
            const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(bp + 512) + lane_s * 4 + rg);
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 1024) + g * 4 + rg);
                const float dw = __half2float(*reinterpret_cast<const __half*>(&dh));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 264;
            const uint32_t gidx = __ldg(r4 + rr * 64 + ib * 8 + l);
            const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(r4 + rr * 64 + ib * 8 + 4));
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 256 + rr * 2)));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 66 + (size_t)b * 66;
            const uint32_t gidx = __ldg(blk + 2 + ib * 8 + l);
            const uint32_t aux1 = load_u32_ldg_aligned2(blk + 2 + ib * 8 + 4);
            const uint32_t sg = parity_sign8((aux1 >> (7 * l)) & 127u);
            const uint2 gv = s_grid[gidx];
            sw[l * 2 + 0] = (uint32_t)apply_sign4_i8(gv.x, sg & 0x0fu);
            sw[l * 2 + 1] = (uint32_t)apply_sign4_i8(gv.y, (sg >> 4) & 0x0fu);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                s_wd0[r] = 0.125f * dw * (float)(2u * (aux1 >> 28) + 1u);
            }
        }
    }
};

struct TcLoaderIq4Xs {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l] = 0u;
            sw[4 + l] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int b = bk >> 3;
        const int ib = bk & 7;
        const int nb = K >> 8;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const int lane_s = g * 8 + ib;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 2176 + (size_t)b * 2176;
            const uint4 qc = __ldg(reinterpret_cast<const uint4*>(bp + l * 512) + lane_s);
            const uint8_t q0 = (qc.x >> sh) & 0xffu;
            const uint8_t q1 = (qc.y >> sh) & 0xffu;
            const uint8_t q2 = (qc.z >> sh) & 0xffu;
            const uint8_t q3 = (qc.w >> sh) & 0xffu;
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const uint32_t sl4 = __ldg(reinterpret_cast<const uint32_t*>(bp + 2048) + g * 4 + (ib >> 1));
                const uint16_t sch_r = __ldg(reinterpret_cast<const uint16_t*>(bp + 2112) + g * 4 + rg);
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 2144) + g * 4 + rg);
                const uint32_t sl_b = (sl4 >> sh) & 0xffu;
                const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sch_r >> (2 * ib)) & 3u) << 4)) - 32;
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh)) * (float)ls;
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb + (size_t)b) * 552;
            const uint8_t* qp = r4 + rr * 128 + ib * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 544 + rr * 2)));
                const int ls = (int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib));
                s_wd0[r] = dw * (float)ls;
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 136 + (size_t)b * 136;
            const uint8_t* qp = blk + 8 + ib * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
                const uint16_t sh16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
                const uint8_t sl_b = __ldg(blk + 4 + (ib >> 1));
                const int ls = (int)(((ib & 1) ? (sl_b >> 4) : (sl_b & 0x0fu)) | (((sh16 >> (2 * ib)) & 3u) << 4)) - 32;
                s_wd0[r] = dw * (float)ls;
            }
        }
    }
};

struct TcLoaderIq4Nl {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l] = 0u;
            sw[4 + l] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int nb = K >> 5;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb * 288 + (size_t)bk * 288;
            const uint4 qb = __ldg(reinterpret_cast<const uint4*>(bp) + g * 4 + l);
            const uint8_t q0 = (qb.x >> sh) & 0xffu;
            const uint8_t q1 = (qb.y >> sh) & 0xffu;
            const uint8_t q2 = (qb.z >> sh) & 0xffu;
            const uint8_t q3 = (qb.w >> sh) & 0xffu;
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 256) + g * 4 + rg);
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else if (LAYOUT == 2) {
            const int nb_pair = K >> 6;
            const int bp_idx = bk >> 1;
            const int half = bk & 1;
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb_pair + (size_t)bp_idx) * 144;
            const uint8_t* qp = r4 + half * 64 + rr * 16 + l * 4;
            const uint8_t q0 = __ldg(qp + 0), q1 = __ldg(qp + 1), q2 = __ldg(qp + 2), q3 = __ldg(qp + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 128 + half * 8 + rr * 2)));
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb * 18 + (size_t)bk * 18;
            const uint8_t q0 = __ldg(blk + 2 + l * 4 + 0);
            const uint8_t q1 = __ldg(blk + 2 + l * 4 + 1);
            const uint8_t q2 = __ldg(blk + 2 + l * 4 + 2);
            const uint8_t q3 = __ldg(blk + 2 + l * 4 + 3);
            sw[l] = (uint32_t)pack_iq4nl_4(q0 & 0x0fu, q1 & 0x0fu, q2 & 0x0fu, q3 & 0x0fu);
            sw[4 + l] = (uint32_t)pack_iq4nl_4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            }
        }
    }
};

struct TcLoaderQ2_0 {
    template<int LAYOUT>
    __device__ __forceinline__ void load(
        const uint8_t* __restrict__ W, int n0, int N, int K, int bk,
        int r, int l, int8_t (*s_w)[36], float* s_wd0, float* s_wd1
    ) const {
        (void)s_wd1;
        uint32_t* sw = reinterpret_cast<uint32_t*>(s_w[r]);
        const int n = n0 + r;
        if (n >= N) {
            sw[l * 2] = 0u;
            sw[l * 2 + 1] = 0u;
            if (l == 0) s_wd0[r] = 0.0f;
            return;
        }
        const int nb64 = K >> 6;
        const int b64 = bk >> 1;
        const int half = bk & 1;
        if (LAYOUT == 1) {
            const int tile = n >> 4;
            const int rl = n & 15;
            const int g = rl >> 2;
            const int rg = rl & 3;
            const int sh = rg * 8;
            const uint8_t* bp = W + (size_t)tile * (size_t)nb64 * 288 + (size_t)b64 * 288;
            const int ib_q = half * 2 + (l >> 1);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp) + (g * 4 + ib_q) * 4 + (l & 1) * 2;
            const uint8_t u0 = (__ldg(qp + 0) >> sh) & 0xffu;
            const uint8_t u1 = (__ldg(qp + 1) >> sh) & 0xffu;
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(bp + 256) + g * 4 + rg);
                s_wd0[r] = __half2float(*reinterpret_cast<const __half*>(&dh));
            }
        } else if (LAYOUT == 2) {
            const int rg = n >> 2;
            const int rr = n & 3;
            const uint8_t* r4 = W + ((size_t)rg * (size_t)nb64 + (size_t)b64) * 72;
            const uint8_t u0 = __ldg(r4 + rr * 16 + half * 8 + l * 2 + 0);
            const uint8_t u1 = __ldg(r4 + rr * 16 + half * 8 + l * 2 + 1);
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 64 + rr * 2)));
            }
        } else {
            const uint8_t* blk = W + (size_t)n * (size_t)nb64 * 18 + (size_t)b64 * 18;
            const uint8_t u0 = __ldg(blk + 2 + half * 8 + l * 2 + 0);
            const uint8_t u1 = __ldg(blk + 2 + half * 8 + l * 2 + 1);
            sw[l * 2 + 0] = pack_q2_0_byte_s8(u0);
            sw[l * 2 + 1] = pack_q2_0_byte_s8(u1);
            if (l == 0) {
                s_wd0[r] = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
            }
        }
    }
};

template<bool SPLIT16>
__device__ __forceinline__ void tc_i8_mma_tile32_accum(
    const int8_t (*s_x)[36], const float* s_xd,
    const int8_t (*s_w)[36], const float* s_wd0, const float* s_wd1,
    int wm, int wn, int gid, int tig,
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13
) {
    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c0_base = wn * 16;
    const int c1_base = c0_base + 8;
    const uint32_t x00 = *reinterpret_cast<const uint32_t*>(&s_x[r0][4 * tig]);
    const uint32_t x01 = *reinterpret_cast<const uint32_t*>(&s_x[r0][16 + 4 * tig]);
    const uint32_t x10 = *reinterpret_cast<const uint32_t*>(&s_x[r1][4 * tig]);
    const uint32_t x11 = *reinterpret_cast<const uint32_t*>(&s_x[r1][16 + 4 * tig]);
    const uint32_t w00 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][4 * tig]);
    const uint32_t w01 = *reinterpret_cast<const uint32_t*>(&s_w[c0_base + gid][16 + 4 * tig]);
    const uint32_t w10 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][4 * tig]);
    const uint32_t w11 = *reinterpret_cast<const uint32_t*>(&s_w[c1_base + gid][16 + 4 * tig]);
    const float xd0 = s_xd[r0];
    const float xd1 = s_xd[r1];
    if (!SPLIT16) {
        int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x00, w00);
        mma8816_s32_s8_sm75(p00, p01, x01, w01);
        mma8816_s32_s8_sm75(p10, p11, x10, w00);
        mma8816_s32_s8_sm75(p10, p11, x11, w01);
        const float wd0 = s_wd0[c0_base + 2 * tig];
        const float wd1 = s_wd0[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x00, w10);
        mma8816_s32_s8_sm75(q00, q01, x01, w11);
        mma8816_s32_s8_sm75(q10, q11, x10, w10);
        mma8816_s32_s8_sm75(q10, q11, x11, w11);
        const float wd2 = s_wd0[c1_base + 2 * tig];
        const float wd3 = s_wd0[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);
    } else {
        int p00 = 0, p01 = 0, p10 = 0, p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x00, w00);
        mma8816_s32_s8_sm75(p10, p11, x10, w00);
        float wd0 = s_wd0[c0_base + 2 * tig];
        float wd1 = s_wd0[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        p00 = 0; p01 = 0; p10 = 0; p11 = 0;
        mma8816_s32_s8_sm75(p00, p01, x01, w01);
        mma8816_s32_s8_sm75(p10, p11, x11, w01);
        wd0 = s_wd1[c0_base + 2 * tig];
        wd1 = s_wd1[c0_base + 2 * tig + 1];
        a00 = fmaf((float)p00, xd0 * wd0, a00);
        a01 = fmaf((float)p01, xd0 * wd1, a01);
        a10 = fmaf((float)p10, xd1 * wd0, a10);
        a11 = fmaf((float)p11, xd1 * wd1, a11);

        int q00 = 0, q01 = 0, q10 = 0, q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x00, w10);
        mma8816_s32_s8_sm75(q10, q11, x10, w10);
        float wd2 = s_wd0[c1_base + 2 * tig];
        float wd3 = s_wd0[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);

        q00 = 0; q01 = 0; q10 = 0; q11 = 0;
        mma8816_s32_s8_sm75(q00, q01, x01, w11);
        mma8816_s32_s8_sm75(q10, q11, x11, w11);
        wd2 = s_wd1[c1_base + 2 * tig];
        wd3 = s_wd1[c1_base + 2 * tig + 1];
        a02 = fmaf((float)q00, xd0 * wd2, a02);
        a03 = fmaf((float)q01, xd0 * wd3, a03);
        a12 = fmaf((float)q10, xd1 * wd2, a12);
        a13 = fmaf((float)q11, xd1 * wd3, a13);
    }
}

template<typename Loader, bool SPLIT16, int LAYOUT>
__device__ __forceinline__ void moe_prefill_tc_i8_gu_q8_impl(
    const Loader& loader,
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ mid_q8,
    int m_e, int ff_exp, int K,
    TcPrefillGuSmem& s
) {
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= ff_exp || m0 >= m_e) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wr = tid >> 2;
    const int wl = tid & 3;
    const int xr_base = tid >> 3;
    const int xc = tid & 7;
    const int nb32 = K >> 5;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(X_q8);

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    for (int bk = 0; bk < nb32; ++bk) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 16 + xr_base;
            const int gm = m0 + r;
            if (gm < m_e) {
                const block_q8_1_qw* xb = x_base + (size_t)gm * nb32 + bk;
                reinterpret_cast<uint32_t*>(s.mm.x[r])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
                if (xc == 0) s.mm.xd[r] = __ldg(&xb->ds.x);
            } else {
                reinterpret_cast<uint32_t*>(s.mm.x[r])[xc] = 0u;
                if (xc == 0) s.mm.xd[r] = 0.0f;
            }
        }
        loader.template load<LAYOUT>(W_gate, n0, ff_exp, K, bk, wr, wl, s.mm.w, s.mm.wd0, s.mm.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.mm.x, s.mm.xd, s.mm.w, s.mm.wd0, s.mm.wd1, wm, wn, gid, tig, g00, g01, g02, g03, g10, g11, g12, g13);
        __syncthreads();
        loader.template load<LAYOUT>(W_up, n0, ff_exp, K, bk, wr, wl, s.mm.w, s.mm.wd0, s.mm.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.mm.x, s.mm.xd, s.mm.w, s.mm.wd0, s.mm.wd1, wm, wn, gid, tig, u00, u01, u02, u03, u10, u11, u12, u13);
        __syncthreads();
    }

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int c0 = wn * 16 + 2 * tig;
    const int c2 = c0 + 8;
    s.mid[r0][c0] = siluf_fast(g00) * u00;
    s.mid[r0][c0 + 1] = siluf_fast(g01) * u01;
    s.mid[r0][c2] = siluf_fast(g02) * u02;
    s.mid[r0][c2 + 1] = siluf_fast(g03) * u03;
    s.mid[r1][c0] = siluf_fast(g10) * u10;
    s.mid[r1][c0 + 1] = siluf_fast(g11) * u11;
    s.mid[r1][c2] = siluf_fast(g12) * u12;
    s.mid[r1][c2 + 1] = siluf_fast(g13) * u13;
    __syncthreads();

    const int m_rem = min(32, m_e - m0);
    const int nb_ff = ff_exp >> 5;
    block_q8_1_qw* out_base = reinterpret_cast<block_q8_1_qw*>(mid_q8);
    for (int r = warp; r < m_rem; r += 4) {
        const float v = s.mid[r][lane];
        const float amax = warp_reduce_max(fabsf(v));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = out_base + (size_t)(m0 + r) * nb_ff + blockIdx.x;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sum_q);
    }
}

template<typename Loader, bool SPLIT16, int LAYOUT>
__device__ __forceinline__ void moe_prefill_tc_i8_dn_scatter_impl(
    const Loader& loader,
    const uint8_t* __restrict__ W_dn,
    const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids,
    const float* __restrict__ tok_wts,
    float* __restrict__ out_f32,
    int m_e, int N, int K,
    TcPrefillDnSmem& s
) {
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N || m0 >= m_e) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wr = tid >> 2;
    const int wl = tid & 3;
    const int xr_base = tid >> 3;
    const int xc = tid & 7;
    const int nb32 = K >> 5;
    const block_q8_1_qw* x_base = reinterpret_cast<const block_q8_1_qw*>(mid_q8);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (int bk = 0; bk < nb32; ++bk) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 16 + xr_base;
            const int gm = m0 + r;
            if (gm < m_e) {
                const block_q8_1_qw* xb = x_base + (size_t)gm * nb32 + bk;
                reinterpret_cast<uint32_t*>(s.x[r])[xc] = __ldg(reinterpret_cast<const uint32_t*>(xb->qs) + xc);
                if (xc == 0) s.xd[r] = __ldg(&xb->ds.x);
            } else {
                reinterpret_cast<uint32_t*>(s.x[r])[xc] = 0u;
                if (xc == 0) s.xd[r] = 0.0f;
            }
        }
        loader.template load<LAYOUT>(W_dn, n0, N, K, bk, wr, wl, s.w, s.wd0, s.wd1);
        __syncthreads();
        tc_i8_mma_tile32_accum<SPLIT16>(s.x, s.xd, s.w, s.wd0, s.wd1, wm, wn, gid, tig, a00, a01, a02, a03, a10, a11, a12, a13);
        __syncthreads();
    }

    const int gm0 = m0 + wm * 16 + gid;
    const int gm1 = gm0 + 8;
    const int gc0 = n0 + wn * 16 + 2 * tig;
    const int gc2 = gc0 + 8;
    if (gm0 < m_e) {
        const int t0 = __ldg(tok_ids + gm0);
        const float w0 = __ldg(tok_wts + gm0);
        float* dst = out_f32 + (size_t)t0 * N;
        if (gc0 < N) atomicAdd(dst + gc0, a00 * w0);
        if (gc0 + 1 < N) atomicAdd(dst + gc0 + 1, a01 * w0);
        if (gc2 < N) atomicAdd(dst + gc2, a02 * w0);
        if (gc2 + 1 < N) atomicAdd(dst + gc2 + 1, a03 * w0);
    }
    if (gm1 < m_e) {
        const int t1 = __ldg(tok_ids + gm1);
        const float w1 = __ldg(tok_wts + gm1);
        float* dst = out_f32 + (size_t)t1 * N;
        if (gc0 < N) atomicAdd(dst + gc0, a10 * w1);
        if (gc0 + 1 < N) atomicAdd(dst + gc0 + 1, a11 * w1);
        if (gc2 < N) atomicAdd(dst + gc2, a12 * w1);
        if (gc2 + 1 < N) atomicAdd(dst + gc2 + 1, a13 * w1);
    }
}

extern "C" {

__global__ void k_copy_i32_from_mapped(
    int* __restrict__ dst,
    const volatile int* src,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_copy_f32_from_mapped(
    float* __restrict__ dst,
    const volatile float* src,
    int n
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i4 < n4) {
        reinterpret_cast<float4*>(dst)[i4] = const_cast<const float4*>(reinterpret_cast<const volatile float4*>(src))[i4];
    }
    const int rem_i = (n4 << 2) + threadIdx.x;
    if (blockIdx.x == 0 && rem_i < n) {
        dst[rem_i] = src[rem_i];
    }
}

__global__ void __launch_bounds__(256, 4) k_doorbell_publish_res(
    const float* __restrict__ x,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeTopKDesc* __restrict__ desc,
    float* x_out,
    int* ids_out,
    float* wts_out,
    uint32_t* seq,
    int D, int K_top
) {
    __shared__ int s_any_miss;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int nh = 0;
        int miss = 0;
        for (int k = 0; k < K_top; ++k) {
            const int e = ids[k];
            const float w = wts[k];
            ids_out[k] = e;
            wts_out[k] = w;
            const uint64_t gp = (g_table != nullptr && e >= 0) ? g_table[e] : 0ull;
            if (gp != 0ull) {
                desc->g_ptrs[nh] = gp;
                desc->u_ptrs[nh] = u_table[e];
                desc->d_ptrs[nh] = d_table[e];
                desc->weights[nh] = w;
                ++nh;
            } else {
                miss = 1;
            }
        }
        desc->n_hits = nh;
        s_any_miss = miss;
    }
    __syncthreads();
    if (s_any_miss != 0) {
        const int d4 = D >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x);
        float4* xd = reinterpret_cast<float4*>(x_out);
        for (int i = tid; i < d4; i += blockDim.x) {
            xd[i] = xs[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;
    }
}

__global__ void k_doorbell_wait(
    volatile uint32_t* flag,
    const volatile uint32_t* seq
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t want = *seq;
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        const uint64_t timeout_ns = 30000000000ull;
        uint32_t spins = 0u;
        while (*flag < want) {
            if (flag[1] != 0u) break;
            if ((++spins & 255u) == 0u) {
                uint64_t now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                if (now - t0 > timeout_ns) {
                    flag[2] = 1u;
                    __threadfence_system();
                    break;
                }
            }
            asm volatile("nanosleep.u32 64;");
        }
        __threadfence_system();
    }
}

__global__ void k_add_from_mapped_if_miss(
    float* __restrict__ dst,
    const volatile float* src,
    const MoeTopKDesc* __restrict__ desc,
    int D, int K_top
) {
    if (desc->n_hits >= K_top) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = const_cast<const float4*>(reinterpret_cast<const volatile float4*>(src))[i4];
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void k_moe_reduce_add_shexp_desc(
    float* __restrict__ dst_cur,
    const float* __restrict__ tmp_down,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    const MoeTopKDesc* __restrict__ desc,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const int n_hits = desc->n_hits;
    float acc = 0.0f;
    for (int h = 0; h < n_hits; ++h) {
        acc += tmp_down[(size_t)h * N + idx];
    }
    if (shexp_out != nullptr) {
        const float sg = (shexp_gate_scalar != nullptr) ? sigmoidf_fast(*shexp_gate_scalar) : 1.0f;
        acc += sg * shexp_out[idx];
    }
    dst_cur[idx] += acc;
}

__global__ void k_l2_prefetch_ptrs(
    const uint64_t* __restrict__ ptrs,
    const uint64_t* __restrict__ lens,
    int n_bufs
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int b = 0; b < n_bufs; ++b) {
        const uint64_t base = ptrs[b];
        const uint64_t len = lens[b];
        for (uint64_t off = (uint64_t)tid * 128ull; off < len; off += (uint64_t)stride * 128ull) {
            const uint64_t addr = base + off;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_bf16_q8_1_m1(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr
) {
    __shared__ float s_lo[512];
    __shared__ float s_gate[4][32];
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < hc_lr; i += 256) {
        s_lo[i] = lo_f32[i];
    }
    __syncthreads();

    const int n_rows_blk = hc * 32;
    for (int r = warp; r < n_rows_blk; r += 8) {
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const uint16_t* wr = W_bf16 + (size_t)row * hc_lr;
        float acc = 0.0f;
        for (int k = lane; k < hc_lr; k += 32) {
            acc = fmaf(bf16_to_f32(__ldg(wr + k)), s_lo[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_gate[c][j_loc] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[(size_t)c * D + j], sigmoidf_fast(s_gate[c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_q8_0_q8_1_m1(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int D, int hc, int hc_lr
) {
    __shared__ int s_lo_q[16][8];
    __shared__ float s_lo_d[16];
    __shared__ float s_gate[4][32];
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_lr >> 5;

    for (int b = warp; b < nb; b += 8) {
        const float xv = lo_f32[b * 32 + lane];
        const float amax = warp_reduce_max(fabsf(xv));
        const float dx = amax / 127.0f;
        const float idx = (dx > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(xv * idx)));
        const uint32_t qb = (uint32_t)(q & 0xff);
        const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb, 3);
        if ((lane & 3) == 0) {
            s_lo_q[b][lane >> 2] = (int)(qb | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) s_lo_d[b] = dx;
    }
    __syncthreads();

    const size_t total_blks = (size_t)hc * (size_t)D * (size_t)nb;
    const int* qs_all = reinterpret_cast<const int*>(W_q8_soa);
    const __half* d_all = reinterpret_cast<const __half*>(W_q8_soa + total_blks * 32);
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int n_rows_blk = hc * 32;
    for (int r0 = warp * 4; r0 < n_rows_blk; r0 += 32) {
        const int r = r0 + g;
        const int c = r >> 5;
        const int j_loc = r & 31;
        const int row = c * D + blk * 32 + j_loc;
        const size_t bi0 = (size_t)row * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = bi0 + (size_t)b;
            const int wq = __ldg(qs_all + bi * 8 + ib);
            const int xq = s_lo_q[b][ib];
            const float dw = __half2float(__ldg(d_all + bi));
            acc = fmaf(dw * s_lo_d[b], (float)__dp4a(wq, xq, 0), acc);
        }
        acc = warp_reduce_sum8(acc);
        if (ib == 0) s_gate[c][j_loc] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        const int j = blk * 32 + lane;
        const float inv_hc = 1.0f / (float)hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum = fmaf(xn_f32[(size_t)c * D + j], sigmoidf_fast(s_gate[c][lane]), sum);
        }
        const float v = sum * inv_hc;
        if (mixed_f32 != nullptr) mixed_f32[j] = v;
        if (mixed_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(mixed_q8) + blk;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_hc_up_mix_q8_0_q8_1_mt(
    const uint8_t* __restrict__ W_q8_soa,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32,
    uint8_t* __restrict__ mixed_q8,
    int M, int D, int hc, int hc_lr
) {
    __shared__ int s_lo_q[128][8];
    __shared__ float s_lo_d[128];
    __shared__ float s_gate[8][4][32];
    switch (M) {
        case 1: hc_up_mix_q8_0_soa_mt_impl<1>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 2: hc_up_mix_q8_0_soa_mt_impl<2>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 3: hc_up_mix_q8_0_soa_mt_impl<3>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 4: hc_up_mix_q8_0_soa_mt_impl<4>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 5: hc_up_mix_q8_0_soa_mt_impl<5>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 6: hc_up_mix_q8_0_soa_mt_impl<6>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 7: hc_up_mix_q8_0_soa_mt_impl<7>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        case 8: hc_up_mix_q8_0_soa_mt_impl<8>(W_q8_soa, lo_f32, xn_f32, mixed_f32, mixed_q8, D, hc, hc_lr, s_lo_q, s_lo_d, s_gate); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_build_resident_groups(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeGroupDesc* __restrict__ groups,
    int M, int K_top
) {
    __shared__ int s_eid[128];
    __shared__ int s_tok[128];
    __shared__ float s_wt[128];
    __shared__ uint64_t s_gp[128];
    __shared__ int s_hit[128];
    __shared__ int s_gid_of[128];
    __shared__ int s_grp_cnt[128];
    __shared__ int s_grp_mid[128];
    __shared__ int s_wsum[8];
    __shared__ int s_n_g;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = M * K_top;

    int my_eid = -1;
    int my_hit = 0;
    if (tid < total) {
        my_eid = topk_ids[tid];
        const float w = topk_wts[tid];
        const uint64_t gp = (g_table != nullptr && my_eid >= 0) ? g_table[my_eid] : 0ull;
        my_hit = (gp != 0ull) ? 1 : 0;
        s_eid[tid] = my_eid;
        s_tok[tid] = tid / K_top;
        s_wt[tid] = w;
        s_gp[tid] = gp;
        s_hit[tid] = my_hit;
    }
    __syncthreads();

    int occ = 0;
    int chunk_ldr = tid;
    if (tid < total && my_hit != 0) {
        for (int j = 0; j < tid; ++j) {
            if (s_hit[j] != 0 && s_eid[j] == my_eid) {
                if ((occ & 3) == 0) chunk_ldr = j;
                ++occ;
            }
        }
        if ((occ & 3) == 0) chunk_ldr = tid;
    }
    const int is_leader = (tid < total && my_hit != 0 && (occ & 3) == 0) ? 1 : 0;
    const uint32_t lmask = __ballot_sync(0xffffffffu, is_leader != 0);
    const int wrank = __popc(lmask & ((1u << lane) - 1u));
    if (lane == 0) s_wsum[warp] = __popc(lmask);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
        s_n_g = acc;
    }
    __syncthreads();

    const int n_g = s_n_g;
    if (is_leader != 0) {
        const int gid = s_wsum[warp] + wrank;
        s_gid_of[tid] = gid;
        s_grp_cnt[gid] = 0;
    }
    __syncthreads();

    int my_gid = -1;
    if (tid < total && my_hit != 0) {
        my_gid = s_gid_of[chunk_ldr];
        atomicMax(&s_grp_cnt[my_gid], (occ & 3) + 1);
    }
    __syncthreads();

    int c_val = (tid < n_g) ? s_grp_cnt[tid] : 0;
    int c_scan = c_val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, c_scan, d);
        if (lane >= d) c_scan += up;
    }
    if (lane == 31) s_wsum[warp] = c_scan;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
    }
    __syncthreads();
    if (tid < n_g) {
        s_grp_mid[tid] = s_wsum[warp] + c_scan - c_val;
    }
    __syncthreads();

    if (is_leader != 0) {
        const int gid = s_gid_of[tid];
        const int c = s_grp_cnt[gid];
        groups[gid].gate_ptr = s_gp[tid];
        groups[gid].up_ptr = u_table[my_eid];
        groups[gid].down_ptr = d_table[my_eid];
        groups[gid].m_cnt = c;
        groups[gid].mid_base = s_grp_mid[gid];
        for (int j = c; j < 4; ++j) {
            groups[gid].tok_ids[j] = 0;
            groups[gid].weights[j] = 0.0f;
        }
    }
    if (tid < total && my_hit != 0) {
        const int slot = occ & 3;
        groups[my_gid].tok_ids[slot] = s_tok[tid];
        groups[my_gid].weights[slot] = s_wt[tid];
    }
    if (tid >= n_g && tid < total) {
        groups[tid].m_cnt = 0;
    }
    if (tid == 0) {
        groups[total].m_cnt = n_g;
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_conv1d_silu_l2_gates_m1(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int H_k, int H_v, int conv_ch, float eps
) {
    __shared__ float s_w[4];
    const int item = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_heads_all = 2 * H_k + H_v;
    if (item < n_heads_all) {
        const int ch = item * 128 + tid;
        if (ch >= conv_ch) return;
        const float w0 = conv_w[(size_t)ch * 4 + 0];
        const float w1 = conv_w[(size_t)ch * 4 + 1];
        const float w2 = conv_w[(size_t)ch * 4 + 2];
        const float w3 = conv_w[(size_t)ch * 4 + 3];
        const float s0 = conv_state[(size_t)0 * conv_ch + ch];
        const float s1 = conv_state[(size_t)1 * conv_ch + ch];
        const float s2 = conv_state[(size_t)2 * conv_ch + ch];
        const float x = qkv_in[ch];
        const float v = siluf_fast(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        conv_state[(size_t)0 * conv_ch + ch] = s1;
        conv_state[(size_t)1 * conv_ch + ch] = s2;
        conv_state[(size_t)2 * conv_ch + ch] = x;

        if (item < 2 * H_k) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            float ss = warp_reduce_sum(v * v);
            if (lane == 0) s_w[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_w[lane] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0) s_w[0] = rsqrtf(tot + eps);
            }
            __syncthreads();
            qkv_out[ch] = v * s_w[0];
        } else {
            qkv_out[ch] = v;
        }
    } else if (item == n_heads_all && tid < H_v) {
        beta_out[tid] = sigmoidf_fast(beta_raw[tid]);
        const float a = alpha_raw[tid] + dt_bias[tid];
        g_out[tid] = softplusf_exact(a) * ssm_a[tid];
    }
}

__global__ void __launch_bounds__(512, 2) k_gdn_step_norm_gate_q8_m1(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    float* __restrict__ S_state,
    float* __restrict__ y_f32,
    uint8_t* __restrict__ y_q8,
    int H_k, int H_v, int conv_ch, float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4][128];
    __shared__ float s_w[4];

    const int hv = blockIdx.x;
    if (hv >= H_v) return;
    const int tid = threadIdx.x;
    const int hk = hv % H_k;
    const float* q_ptr = qkv_silu + (size_t)hk * 128;
    const float* k_ptr = qkv_silu + (size_t)(H_k + hk) * 128;
    const float* v_ptr = qkv_silu + (size_t)(2 * H_k + hv) * 128;

    if (tid < 128) {
        s_q[tid] = q_ptr[tid];
        s_k[tid] = k_ptr[tid];
    }
    __syncthreads();

    const int j = tid & 127;
    const int rg = tid >> 7;
    const float decay = expf(g_arr[hv]);
    const float beta = beta_arr[hv];
    float* S_h = S_state + (size_t)hv * 16384;

    float s_reg[32];
    float sk_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = rg * 32 + r;
        const float sv = S_h[(size_t)i * 128 + j] * decay;
        s_reg[r] = sv;
        sk_part = fmaf(sv, s_k[i], sk_part);
    }
    s_red[rg][j] = sk_part;
    __syncthreads();

    if (rg == 0) {
        const float sk = s_red[0][j] + s_red[1][j] + s_red[2][j] + s_red[3][j];
        s_red[0][j] = (v_ptr[j] - sk) * beta;
    }
    __syncthreads();

    const float delta = s_red[0][j];
    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = rg * 32 + r;
        const float sv = fmaf(s_k[i], delta, s_reg[r]);
        S_h[(size_t)i * 128 + j] = sv;
        o_part = fmaf(sv, s_q[i], o_part);
    }
    s_red[rg][j] = o_part;
    __syncthreads();

    if (rg == 0) {
        const float ov = (s_red[0][j] + s_red[1][j] + s_red[2][j] + s_red[3][j]) * 0.08838834764831845f;
        const int warp = j >> 5;
        const int lane = j & 31;
        float ss = warp_reduce_sum(ov * ov);
        if (lane == 0) s_w[warp] = ss;
        __syncwarp();
        s_red[1][j] = ov;
    }
    __syncthreads();
    if (rg == 0) {
        const int warp = j >> 5;
        const int lane = j & 31;
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
    }
    __syncthreads();
    if (rg == 0) {
        const int warp = j >> 5;
        const int lane = j & 31;
        const float v = s_red[1][j] * s_w[0] * ssm_norm[j] * sigmoidf_fast(z_in[(size_t)hv * 128 + j]);
        if (y_f32 != nullptr) y_f32[(size_t)hv * 128 + j] = v;
        if (y_q8 != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sum_q = warp_reduce_sum((float)q);
            block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(y_q8) + (size_t)hv * 4 + warp;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(d, d * sum_q);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gemv_q2_0_q8_1_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + warp) * 2;
    if (n0 >= N) return;
    const bool has1 = (n0 + 1) < N;
    const int nb = K >> 6;
    const size_t row_bytes = (size_t)nb * 18;
    const uint8_t* r0 = W + (size_t)n0 * row_bytes;
    const uint8_t* r1 = has1 ? (r0 + row_bytes) : r0;
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int g = lane >> 3;
    const int ib = lane & 7;
    for (int b = g; b < nb; b += 4) {
        const block_q8_1_qw* y0 = xb + b * 2;
        const block_q8_1_qw* y1 = y0 + 1;
        const int x0 = __ldg(reinterpret_cast<const int*>(y0->qs) + ib);
        const int x1 = __ldg(reinterpret_cast<const int*>(y1->qs) + ib);
        const float dy0 = __ldg(&y0->ds.x), sy0 = __ldg(&y0->ds.y);
        const float dy1 = __ldg(&y1->ds.x), sy1 = __ldg(&y1->ds.y);

        const uint8_t* b0 = r0 + (size_t)b * 18;
        const float dw0 = __half2float(__ldg(reinterpret_cast<const __half*>(b0)));
        const uint8_t qb0 = __ldg(b0 + 2 + ib);
        const uint8_t qb1 = __ldg(b0 + 10 + ib);
        const uint32_t w0 = ((uint32_t)(qb0 & 3u)) | (((uint32_t)((qb0 >> 2) & 3u)) << 8)
                          | (((uint32_t)((qb0 >> 4) & 3u)) << 16) | (((uint32_t)((qb0 >> 6) & 3u)) << 24);
        const uint32_t w1 = ((uint32_t)(qb1 & 3u)) | (((uint32_t)((qb1 >> 2) & 3u)) << 8)
                          | (((uint32_t)((qb1 >> 4) & 3u)) << 16) | (((uint32_t)((qb1 >> 6) & 3u)) << 24);
        const int dp0_a = __dp4a((int)w0, x0, 0);
        const int dp0_b = __dp4a((int)w1, x1, 0);
        acc0 = fmaf(dw0, fmaf(dy0, (float)dp0_a, (ib == 0 ? -sy0 : 0.0f))
                       + fmaf(dy1, (float)dp0_b, (ib == 0 ? -sy1 : 0.0f)), acc0);

        if (has1) {
            const uint8_t* b1 = r1 + (size_t)b * 18;
            const float dw1 = __half2float(__ldg(reinterpret_cast<const __half*>(b1)));
            const uint8_t qc0 = __ldg(b1 + 2 + ib);
            const uint8_t qc1 = __ldg(b1 + 10 + ib);
            const uint32_t u0 = ((uint32_t)(qc0 & 3u)) | (((uint32_t)((qc0 >> 2) & 3u)) << 8)
                              | (((uint32_t)((qc0 >> 4) & 3u)) << 16) | (((uint32_t)((qc0 >> 6) & 3u)) << 24);
            const uint32_t u1 = ((uint32_t)(qc1 & 3u)) | (((uint32_t)((qc1 >> 2) & 3u)) << 8)
                              | (((uint32_t)((qc1 >> 4) & 3u)) << 16) | (((uint32_t)((qc1 >> 6) & 3u)) << 24);
            const int dp1_a = __dp4a((int)u0, x0, 0);
            const int dp1_b = __dp4a((int)u1, x1, 0);
            acc1 = fmaf(dw1, fmaf(dy0, (float)dp1_a, (ib == 0 ? -sy0 : 0.0f))
                           + fmaf(dy1, (float)dp1_b, (ib == 0 ? -sy1 : 0.0f)), acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[n0] = acc0;
        if (has1) Y[n0 + 1] = acc1;
    }
}

__global__ void __launch_bounds__(256, 4) k_fwht256_inplace(
    float* __restrict__ x,
    int n_vecs
) {
    __shared__ float s[256];
    const int v = blockIdx.x;
    if (v >= n_vecs) return;
    const int tid = threadIdx.x;
    float* row = x + (size_t)v * 256;
    s[tid] = row[tid];
    __syncthreads();
    fwht256_smem(s, tid);
    row[tid] = s[tid];
}

__device__ __forceinline__ void pow2_scale_from_max(float mx, float& up, float& down) {
    if (mx > 0.0f) {
        int e = 0;
        frexpf(mx, &e);
        const int bias = (e > -115) ? 8 : 0;
        up = ldexpf(1.0f, bias - e);
        down = ldexpf(1.0f, e - bias);
    } else {
        up = 0.0f;
        down = 0.0f;
    }
}

__global__ void __launch_bounds__(128, 3) k_gdn_chunk_prep_32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    float* __restrict__ W_out,
    float* __restrict__ U_out,
    float* __restrict__ g_cs_out,
    float* __restrict__ qk_mask_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half r32[32][136];
        __half r128[128][34];
    } s_k;
    __shared__ union {
        __half q[32][136];
        struct {
            float A[32][33];
            __half Ah[32][34];
        } a;
    } s_u;
    __shared__ float s_g[32];
    __shared__ float s_b[32];
    __shared__ float s_eg[32];
    __shared__ float s_wmax[8];

    const int cid = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v) return;
    const int c0 = cid * 32;
    const int cl = min(32, M - c0);
    if (cl <= 0) return;
    const int hk = hv % H_k;

    if (tid < 32) {
        const int t = c0 + tid;
        s_g[tid] = (tid < cl) ? g_arr[(size_t)t * H_v + hv] : 0.0f;
        s_b[tid] = (tid < cl) ? beta_arr[(size_t)t * H_v + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 32; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            s_eg[i] = expf(acc);
            g_cs_out[((size_t)cid * H_v + hv) * 32 + i] = acc;
        }
    }

    float k_dn;
    {
        float4 kt[8];
        float km = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                kv = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
            }
            kt[p] = kv;
            km = fmaxf(km, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km = warp_reduce_max(km);
        if (lane == 0) s_wmax[warp] = km;
        __syncthreads();
        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(kt[p].x * k_up, kt[p].y * k_up);
            h[1] = __floats2half2_rn(kt[p].z * k_up, kt[p].w * k_up);
            *reinterpret_cast<uint2*>(&s_k.r32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
    }

    float q_dn;
    {
        float4 qt[8];
        float qm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(
                    raw.x * 0.08838834764831845f, raw.y * 0.08838834764831845f,
                    raw.z * 0.08838834764831845f, raw.w * 0.08838834764831845f);
            }
            qt[p] = qv;
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm = warp_reduce_max(qm);
        if (lane == 0) s_wmax[4 + warp] = qm;
        __syncthreads();
        const float q_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float q_up;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_u.q[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();
    }

    float kk_acc[2][4];
    float qk_acc[2][4];
    {
        const int r0 = wm * 16;
        const float kk_sc = k_dn * k_dn;
        const float qk_sc = q_dn * k_dn;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = wn * 16 + nt * 8;
            float kd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k.r32[col0 + gid][k0]);
                const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&s_k.r32[r0 + gid][k0]);
                const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&s_k.r32[r0 + gid + 8][k0]);
                mma1688_f32_f16_sm75(kd, ka0, ka1, b0);
                const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&s_u.q[r0 + gid][k0]);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&s_u.q[r0 + gid + 8][k0]);
                mma1688_f32_f16_sm75(qd, qa0, qa1, b0);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                kk_acc[nt][r] = kk_sc * kd[r];
                qk_acc[nt][r] = qk_sc * qd[r];
            }
        }
    }
    __syncthreads();

    const size_t qk_base = ((size_t)cid * H_v + hv) * 1024;
    const int r_lo = wm * 16 + gid;
    const int r_hi = r_lo + 8;
    const float g_lo = s_g[r_lo];
    const float g_hi = s_g[r_hi];
    const float b_lo = s_b[r_lo];
    const float b_hi = s_b[r_hi];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = wn * 16 + nt * 8 + 2 * tig;
        const int col1 = col0 + 1;
        const float gc0 = s_g[col0];
        const float gc1 = s_g[col1];
        const float e00 = (col0 <= r_lo) ? expf(g_lo - gc0) : 0.0f;
        const float e01 = (col1 <= r_lo) ? expf(g_lo - gc1) : 0.0f;
        const float e10 = (col0 <= r_hi) ? expf(g_hi - gc0) : 0.0f;
        const float e11 = (col1 <= r_hi) ? expf(g_hi - gc1) : 0.0f;
        *reinterpret_cast<float2*>(&qk_mask_out[qk_base + r_lo * 32 + col0]) = make_float2(
            (r_lo < cl && col0 <= r_lo) ? (qk_acc[nt][0] * e00) : 0.0f,
            (r_lo < cl && col1 <= r_lo) ? (qk_acc[nt][1] * e01) : 0.0f);
        *reinterpret_cast<float2*>(&qk_mask_out[qk_base + r_hi * 32 + col0]) = make_float2(
            (r_hi < cl && col0 <= r_hi) ? (qk_acc[nt][2] * e10) : 0.0f,
            (r_hi < cl && col1 <= r_hi) ? (qk_acc[nt][3] * e11) : 0.0f);
        s_u.a.A[r_lo][col0] = (col0 < r_lo) ? (kk_acc[nt][0] * b_lo * e00) : ((col0 == r_lo) ? 1.0f : 0.0f);
        s_u.a.A[r_lo][col1] = (col1 < r_lo) ? (kk_acc[nt][1] * b_lo * e01) : ((col1 == r_lo) ? 1.0f : 0.0f);
        s_u.a.A[r_hi][col0] = (col0 < r_hi) ? (kk_acc[nt][2] * b_hi * e10) : ((col0 == r_hi) ? 1.0f : 0.0f);
        s_u.a.A[r_hi][col1] = (col1 < r_hi) ? (kk_acc[nt][3] * b_hi * e11) : ((col1 == r_hi) ? 1.0f : 0.0f);
    }
    __syncthreads();

    if (warp == 0) {
        for (int i = 1; i < 32; ++i) {
            float val = 0.0f;
            if (lane < i) {
                val = -s_u.a.A[i][lane];
                for (int m = lane + 1; m < i; ++m) {
                    val = fmaf(-s_u.a.A[i][m], s_u.a.A[m][lane], val);
                }
            }
            __syncwarp();
            if (lane < i) s_u.a.A[i][lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();

    const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

    {
        float at[8];
        float am = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            const int i = idx >> 5;
            const int m = idx & 31;
            const float v = (i < cl && m <= i) ? (s_u.a.A[i][m] * s_b[m] * s_eg[m]) : 0.0f;
            at[p] = v;
            am = fmaxf(am, fabsf(v));
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        const float a_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float a_up, a_dn;
        pow2_scale_from_max(a_all, a_up, a_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            s_u.a.Ah[idx >> 5][idx & 31] = __float2half_rn(at[p] * a_up);
        }
        __syncthreads();

        const float sc = a_dn * k_dn;
        const int r0 = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = wn * 64 + nt * 8;
            float wd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid + 8][k0]);
                const __half2 bh = __halves2half2(s_k.r32[k0][col0 + gid], s_k.r32[k0 + 1][col0 + gid]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh);
                mma1688_f32_f16_sm75(wd, a0, a1, b0);
            }
            const int dc = col0 + 2 * tig;
            *reinterpret_cast<float2*>(&W_out[wu_base + (size_t)r_lo * 128 + dc]) = (r_lo < cl)
                ? make_float2(sc * wd[0], sc * wd[1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&W_out[wu_base + (size_t)r_hi * 128 + dc]) = (r_hi < cl)
                ? make_float2(sc * wd[2], sc * wd[3]) : make_float2(0.0f, 0.0f);
        }
        __syncthreads();
    }

    {
        float at[8];
        float am = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            const int i = idx >> 5;
            const int m = idx & 31;
            const float v = (i < cl && m <= i) ? (s_u.a.A[i][m] * s_b[m]) : 0.0f;
            at[p] = v;
            am = fmaxf(am, fabsf(v));
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads();
        const float a_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float a_up, a_dn;
        pow2_scale_from_max(a_all, a_up, a_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx = p * 128 + tid;
            s_u.a.Ah[idx >> 5][idx & 31] = __float2half_rn(at[p] * a_up);
        }

        float4 vt[8];
        float vm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < cl) {
                vv = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t) * conv_ch + (size_t)(2 * H_k + hv) * 128 + c4 * 4);
            }
            vt[p] = vv;
            vm = fmaxf(vm, fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))));
        }
        vm = warp_reduce_max(vm);
        if (lane == 0) s_wmax[4 + warp] = vm;
        __syncthreads();
        const float v_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_k.r128[d0][t] = __float2half_rn(vt[p].x * v_up);
            s_k.r128[d0 + 1][t] = __float2half_rn(vt[p].y * v_up);
            s_k.r128[d0 + 2][t] = __float2half_rn(vt[p].z * v_up);
            s_k.r128[d0 + 3][t] = __float2half_rn(vt[p].w * v_up);
        }
        __syncthreads();

        const float sc = a_dn * v_dn;
        const int r0 = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = wn * 64 + nt * 8;
            float ud[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_u.a.Ah[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k.r128[col0 + gid][k0]);
                mma1688_f32_f16_sm75(ud, a0, a1, b0);
            }
            const int dc = col0 + 2 * tig;
            *reinterpret_cast<float2*>(&U_out[wu_base + (size_t)r_lo * 128 + dc]) = (r_lo < cl)
                ? make_float2(sc * ud[0], sc * ud[1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&U_out[wu_base + (size_t)r_hi * 128 + dc]) = (r_hi < cl)
                ? make_float2(sc * ud[2], sc * ud[3]) : make_float2(0.0f, 0.0f);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_gdn_chunk_scan_32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ g_cs_in,
    const float* __restrict__ qk_mask_in,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half s16[16][136];
        struct {
            __half vn[16][34];
            __half qk[32][34];
        } vq;
    } s_S;
    __shared__ union {
        __half m32[32][136];
        __half m128[128][34];
    } s_M;
    __shared__ float s_g[32];
    __shared__ float s_eg[32];
    __shared__ float s_eg_rev[32];
    __shared__ float s_wmax[8];

    const int hv = blockIdx.x;
    const int vt = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v || vt >= 8) return;
    const int hk = hv % H_k;
    const int v0 = vt * 16;

    float* S_h = S_state + (size_t)hv * 16384 + v0;
    float s_acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            const float2 f0 = *reinterpret_cast<const float2*>(&S_h[(size_t)r0 * 128 + c0]);
            const float2 f1 = *reinterpret_cast<const float2*>(&S_h[(size_t)r1 * 128 + c0]);
            s_acc[mt][nt][0] = f0.x;
            s_acc[mt][nt][1] = f0.y;
            s_acc[mt][nt][2] = f1.x;
            s_acc[mt][nt][3] = f1.y;
        }
    }

    const int n_chunks = (M + 31) >> 5;
    for (int cid = 0; cid < n_chunks; ++cid) {
        const int c0 = cid * 32;
        const int cl = min(32, M - c0);
        const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

        if (tid < 32) {
            const float g = g_cs_in[((size_t)cid * H_v + hv) * 32 + tid];
            s_g[tid] = g;
            s_eg[tid] = expf(g);
        }

        float sm = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sm = fmaxf(sm, fmaxf(fmaxf(fabsf(s_acc[mt][nt][0]), fabsf(s_acc[mt][nt][1])),
                                     fmaxf(fabsf(s_acc[mt][nt][2]), fabsf(s_acc[mt][nt][3]))));
            }
        }
        sm = warp_reduce_max(sm);

        float4 wt[8];
        float wm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                wv = *reinterpret_cast<const float4*>(&W_in[wu_base + (size_t)i * 128 + c4 * 4]);
            }
            wt[p] = wv;
            wm_v = fmaxf(wm_v, fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w))));
        }
        wm_v = warp_reduce_max(wm_v);
        if (lane == 0) {
            s_wmax[warp] = sm;
            s_wmax[4 + warp] = wm_v;
        }
        __syncthreads();

        const float g_last = s_g[cl - 1];
        if (tid < 32) {
            s_eg_rev[tid] = (tid < cl) ? expf(g_last - s_g[tid]) : 0.0f;
        }
        const float s_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float w_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float s_up, s_dn, w_up, w_dn;
        pow2_scale_from_max(s_all, s_up, s_dn);
        pow2_scale_from_max(w_all, w_up, w_dn);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kr0 = warp * 32 + mt * 16 + gid;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc0 = nt * 8 + 2 * tig;
                s_S.s16[vc0][kr0] = __float2half_rn(s_acc[mt][nt][0] * s_up);
                s_S.s16[vc0 + 1][kr0] = __float2half_rn(s_acc[mt][nt][1] * s_up);
                s_S.s16[vc0][kr1] = __float2half_rn(s_acc[mt][nt][2] * s_up);
                s_S.s16[vc0 + 1][kr1] = __float2half_rn(s_acc[mt][nt][3] * s_up);
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(wt[p].x * w_up, wt[p].y * w_up);
            h[1] = __floats2half2_rn(wt[p].z * w_up, wt[p].w * w_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float ws_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s16[col0 + gid][k0]);
                mma1688_f32_f16_sm75(ws_acc, a0, a1, b0);
            }
            const float sc = w_dn * s_dn;
            ws_acc[0] *= sc;
            ws_acc[1] *= sc;
            ws_acc[2] *= sc;
            ws_acc[3] *= sc;
        }

        float4 qt[8];
        float qm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float sc_q = 0.08838834764831845f * s_eg[i];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(raw.x * sc_q, raw.y * sc_q, raw.z * sc_q, raw.w * sc_q);
            }
            qt[p] = qv;
            qm_v = fmaxf(qm_v, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm_v = warp_reduce_max(qm_v);
        if (lane == 0) s_wmax[warp] = qm_v;
        __syncthreads();

        const float q_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float q_up, q_dn;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float oi_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s16[col0 + gid][k0]);
                mma1688_f32_f16_sm75(oi_acc, a0, a1, b0);
            }
            const float sc = q_dn * s_dn;
            oi_acc[0] *= sc;
            oi_acc[1] *= sc;
            oi_acc[2] *= sc;
            oi_acc[3] *= sc;
        }

        const int r_lo = wm * 16 + gid;
        const int r_hi = r_lo + 8;
        const int vc0 = wn * 8 + 2 * tig;
        const int vc1 = vc0 + 1;
        const float2 u_lo = (r_lo < cl)
            ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_lo * 128 + v0 + vc0])
            : make_float2(0.0f, 0.0f);
        const float2 u_hi = (r_hi < cl)
            ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_hi * 128 + v0 + vc0])
            : make_float2(0.0f, 0.0f);
        const float vn0 = (r_lo < cl) ? (u_lo.x - ws_acc[0]) : 0.0f;
        const float vn1 = (r_lo < cl) ? (u_lo.y - ws_acc[1]) : 0.0f;
        const float vn2 = (r_hi < cl) ? (u_hi.x - ws_acc[2]) : 0.0f;
        const float vn3 = (r_hi < cl) ? (u_hi.y - ws_acc[3]) : 0.0f;
        float vm = fmaxf(fmaxf(fabsf(vn0), fabsf(vn1)), fmaxf(fabsf(vn2), fabsf(vn3)));

        const float* qk_src = qk_mask_in + ((size_t)cid * H_v + hv) * 1024;
        float4 qkt[2];
        float qkm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const float4 qv = *reinterpret_cast<const float4*>(&qk_src[idx4 * 4]);
            qkt[p] = qv;
            qkm = fmaxf(qkm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        vm = warp_reduce_max(vm);
        qkm = warp_reduce_max(qkm);
        if (lane == 0) {
            s_wmax[warp] = vm;
            s_wmax[4 + warp] = qkm;
        }
        __syncthreads();

        const float v_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float qk_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn, qk_up, qk_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        pow2_scale_from_max(qk_all, qk_up, qk_dn);

        s_S.vq.vn[vc0][r_lo] = __float2half_rn(vn0 * v_up);
        s_S.vq.vn[vc1][r_lo] = __float2half_rn(vn1 * v_up);
        s_S.vq.vn[vc0][r_hi] = __float2half_rn(vn2 * v_up);
        s_S.vq.vn[vc1][r_hi] = __float2half_rn(vn3 * v_up);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 3;
            const int j0 = (idx4 & 7) * 4;
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0]) =
                __floats2half2_rn(qkt[p].x * qk_up, qkt[p].y * qk_up);
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0 + 2]) =
                __floats2half2_rn(qkt[p].z * qk_up, qkt[p].w * qk_up);
        }
        __syncthreads();

        {
            const int r0 = wm * 16;
            const int col0 = wn * 8;
            float od[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = kk * 8 + 2 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid + 8][k0]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                mma1688_f32_f16_sm75(od, a0, a1, b0);
            }
            const float sc = qk_dn * v_dn;
            if (r_lo < cl) {
                const size_t ob = (size_t)(c0 + r_lo) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                    make_float2(fmaf(sc, od[0], oi_acc[0]), fmaf(sc, od[1], oi_acc[1]));
            }
            if (r_hi < cl) {
                const size_t ob = (size_t)(c0 + r_hi) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                    make_float2(fmaf(sc, od[2], oi_acc[2]), fmaf(sc, od[3], oi_acc[3]));
            }
        }

        const float decay = s_eg[cl - 1];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[mt][nt][0] *= decay;
                s_acc[mt][nt][1] *= decay;
                s_acc[mt][nt][2] *= decay;
                s_acc[mt][nt][3] *= decay;
            }
        }

        float4 kg[8];
        float km_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_glb < cl) {
                const float er = s_eg_rev[t_glb];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t_glb) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
                kv = make_float4(raw.x * er, raw.y * er, raw.z * er, raw.w * er);
            }
            kg[p] = kv;
            km_v = fmaxf(km_v, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km_v = warp_reduce_max(km_v);
        if (lane == 0) s_wmax[warp] = km_v;
        __syncthreads();

        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up, k_dn;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_M.m128[d0][t_glb] = __float2half_rn(kg[p].x * k_up);
            s_M.m128[d0 + 1][t_glb] = __float2half_rn(kg[p].y * k_up);
            s_M.m128[d0 + 2][t_glb] = __float2half_rn(kg[p].z * k_up);
            s_M.m128[d0 + 3][t_glb] = __float2half_rn(kg[p].w * k_up);
        }
        __syncthreads();

        const float sc_u = k_dn * v_dn;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8;
                float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(sd, a0, a1, b0);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[mt][nt][r] = fmaf(sc_u, sd[r], s_acc[mt][nt][r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&S_h[(size_t)r0 * 128 + c0]) =
                make_float2(s_acc[mt][nt][0], s_acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&S_h[(size_t)r1 * 128 + c0]) =
                make_float2(s_acc[mt][nt][2], s_acc[mt][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(128, 3) k_gdn_chunk_scan_32_v32(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ g_cs_in,
    const float* __restrict__ qk_mask_in,
    float* __restrict__ S_state,
    float* __restrict__ o_out,
    int M, int H_k, int H_v, int conv_ch
) {
    __shared__ union {
        __half s32[32][136];
        struct {
            __half vn[32][34];
            __half qk[32][34];
        } vq;
    } s_S;
    __shared__ union {
        __half m32[32][136];
        __half m128[128][34];
    } s_M;
    __shared__ float s_g[32];
    __shared__ float s_eg[32];
    __shared__ float s_eg_rev[32];
    __shared__ float s_wmax[8];

    const int hv = blockIdx.x;
    const int vt = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    if (hv >= H_v || vt >= 4) return;
    const int hk = hv % H_k;
    const int v0 = vt * 32;

    float* S_h = S_state + (size_t)hv * 16384 + v0;
    float s_acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            const float2 f0 = *reinterpret_cast<const float2*>(&S_h[(size_t)r0 * 128 + c0]);
            const float2 f1 = *reinterpret_cast<const float2*>(&S_h[(size_t)r1 * 128 + c0]);
            s_acc[mt][nt][0] = f0.x;
            s_acc[mt][nt][1] = f0.y;
            s_acc[mt][nt][2] = f1.x;
            s_acc[mt][nt][3] = f1.y;
        }
    }

    const int n_chunks = (M + 31) >> 5;
    for (int cid = 0; cid < n_chunks; ++cid) {
        const int c0 = cid * 32;
        const int cl = min(32, M - c0);
        const size_t wu_base = ((size_t)cid * H_v + hv) * 32 * 128;

        if (tid < 32) {
            const float g = g_cs_in[((size_t)cid * H_v + hv) * 32 + tid];
            s_g[tid] = g;
            s_eg[tid] = expf(g);
        }

        float sm = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sm = fmaxf(sm, fmaxf(fmaxf(fabsf(s_acc[mt][nt][0]), fabsf(s_acc[mt][nt][1])),
                                     fmaxf(fabsf(s_acc[mt][nt][2]), fabsf(s_acc[mt][nt][3]))));
            }
        }
        sm = warp_reduce_max(sm);

        float4 wt[8];
        float wm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                wv = *reinterpret_cast<const float4*>(&W_in[wu_base + (size_t)i * 128 + c4 * 4]);
            }
            wt[p] = wv;
            wm_v = fmaxf(wm_v, fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w))));
        }
        wm_v = warp_reduce_max(wm_v);
        if (lane == 0) {
            s_wmax[warp] = sm;
            s_wmax[4 + warp] = wm_v;
        }
        __syncthreads();

        const float g_last = s_g[cl - 1];
        if (tid < 32) {
            s_eg_rev[tid] = (tid < cl) ? expf(g_last - s_g[tid]) : 0.0f;
        }
        const float s_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float w_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float s_up, s_dn, w_up, w_dn;
        pow2_scale_from_max(s_all, s_up, s_dn);
        pow2_scale_from_max(w_all, w_up, w_dn);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kr0 = warp * 32 + mt * 16 + gid;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc0 = nt * 8 + 2 * tig;
                s_S.s32[vc0][kr0] = __float2half_rn(s_acc[mt][nt][0] * s_up);
                s_S.s32[vc0 + 1][kr0] = __float2half_rn(s_acc[mt][nt][1] * s_up);
                s_S.s32[vc0][kr1] = __float2half_rn(s_acc[mt][nt][2] * s_up);
                s_S.s32[vc0 + 1][kr1] = __float2half_rn(s_acc[mt][nt][3] * s_up);
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(wt[p].x * w_up, wt[p].y * w_up);
            h[1] = __floats2half2_rn(wt[p].z * w_up, wt[p].w * w_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float ws_acc[2][4];
        {
            const int r0 = wm * 16;
            const float sc = w_dn * s_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s32[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(d, a0, a1, b0);
                }
                ws_acc[nt][0] = sc * d[0];
                ws_acc[nt][1] = sc * d[1];
                ws_acc[nt][2] = sc * d[2];
                ws_acc[nt][3] = sc * d[3];
            }
        }

        float4 qt[8];
        float qm_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < cl) {
                const float sc_q = 0.08838834764831845f * s_eg[i];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + i) * conv_ch + (size_t)hk * 128 + c4 * 4);
                qv = make_float4(raw.x * sc_q, raw.y * sc_q, raw.z * sc_q, raw.w * sc_q);
            }
            qt[p] = qv;
            qm_v = fmaxf(qm_v, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        qm_v = warp_reduce_max(qm_v);
        if (lane == 0) s_wmax[warp] = qm_v;
        __syncthreads();

        const float q_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float q_up, q_dn;
        pow2_scale_from_max(q_all, q_up, q_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 5;
            const int c4 = idx4 & 31;
            __align__(8) __half2 h[2];
            h[0] = __floats2half2_rn(qt[p].x * q_up, qt[p].y * q_up);
            h[1] = __floats2half2_rn(qt[p].z * q_up, qt[p].w * q_up);
            *reinterpret_cast<uint2*>(&s_M.m32[i][c4 * 4]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        float oi_acc[2][4];
        {
            const int r0 = wm * 16;
            const float sc = q_dn * s_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m32[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.s32[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(d, a0, a1, b0);
                }
                oi_acc[nt][0] = sc * d[0];
                oi_acc[nt][1] = sc * d[1];
                oi_acc[nt][2] = sc * d[2];
                oi_acc[nt][3] = sc * d[3];
            }
        }

        const int r_lo = wm * 16 + gid;
        const int r_hi = r_lo + 8;
        float vn[2][4];
        float vm = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int vc0 = wn * 16 + nt * 8 + 2 * tig;
            const float2 u_lo = (r_lo < cl)
                ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_lo * 128 + v0 + vc0])
                : make_float2(0.0f, 0.0f);
            const float2 u_hi = (r_hi < cl)
                ? *reinterpret_cast<const float2*>(&U_in[wu_base + (size_t)r_hi * 128 + v0 + vc0])
                : make_float2(0.0f, 0.0f);
            vn[nt][0] = (r_lo < cl) ? (u_lo.x - ws_acc[nt][0]) : 0.0f;
            vn[nt][1] = (r_lo < cl) ? (u_lo.y - ws_acc[nt][1]) : 0.0f;
            vn[nt][2] = (r_hi < cl) ? (u_hi.x - ws_acc[nt][2]) : 0.0f;
            vn[nt][3] = (r_hi < cl) ? (u_hi.y - ws_acc[nt][3]) : 0.0f;
            vm = fmaxf(vm, fmaxf(fmaxf(fabsf(vn[nt][0]), fabsf(vn[nt][1])),
                                 fmaxf(fabsf(vn[nt][2]), fabsf(vn[nt][3]))));
        }

        const float* qk_src = qk_mask_in + ((size_t)cid * H_v + hv) * 1024;
        float4 qkt[2];
        float qkm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const float4 qv = *reinterpret_cast<const float4*>(&qk_src[idx4 * 4]);
            qkt[p] = qv;
            qkm = fmaxf(qkm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
        }
        vm = warp_reduce_max(vm);
        qkm = warp_reduce_max(qkm);
        if (lane == 0) {
            s_wmax[warp] = vm;
            s_wmax[4 + warp] = qkm;
        }
        __syncthreads();

        const float v_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float qk_all = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        float v_up, v_dn, qk_up, qk_dn;
        pow2_scale_from_max(v_all, v_up, v_dn);
        pow2_scale_from_max(qk_all, qk_up, qk_dn);

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int vc0 = wn * 16 + nt * 8 + 2 * tig;
            const int vc1 = vc0 + 1;
            s_S.vq.vn[vc0][r_lo] = __float2half_rn(vn[nt][0] * v_up);
            s_S.vq.vn[vc1][r_lo] = __float2half_rn(vn[nt][1] * v_up);
            s_S.vq.vn[vc0][r_hi] = __float2half_rn(vn[nt][2] * v_up);
            s_S.vq.vn[vc1][r_hi] = __float2half_rn(vn[nt][3] * v_up);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx4 = p * 128 + tid;
            const int i = idx4 >> 3;
            const int j0 = (idx4 & 7) * 4;
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0]) =
                __floats2half2_rn(qkt[p].x * qk_up, qkt[p].y * qk_up);
            *reinterpret_cast<__half2*>(&s_S.vq.qk[i][j0 + 2]) =
                __floats2half2_rn(qkt[p].z * qk_up, qkt[p].w * qk_up);
        }
        __syncthreads();

        {
            const int r0 = wm * 16;
            const float sc = qk_dn * v_dn;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = wn * 16 + nt * 8;
                float od[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S.vq.qk[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(od, a0, a1, b0);
                }
                const int vc0 = col0 + 2 * tig;
                if (r_lo < cl) {
                    const size_t ob = (size_t)(c0 + r_lo) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                    *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                        make_float2(fmaf(sc, od[0], oi_acc[nt][0]), fmaf(sc, od[1], oi_acc[nt][1]));
                }
                if (r_hi < cl) {
                    const size_t ob = (size_t)(c0 + r_hi) * (size_t)H_v * 128 + (size_t)hv * 128 + v0;
                    *reinterpret_cast<float2*>(&o_out[ob + vc0]) =
                        make_float2(fmaf(sc, od[2], oi_acc[nt][2]), fmaf(sc, od[3], oi_acc[nt][3]));
                }
            }
        }

        const float decay = s_eg[cl - 1];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[mt][nt][0] *= decay;
                s_acc[mt][nt][1] *= decay;
                s_acc[mt][nt][2] *= decay;
                s_acc[mt][nt][3] *= decay;
            }
        }

        float4 kg[8];
        float km_v = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int c4 = idx4 & 31;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t_glb < cl) {
                const float er = s_eg_rev[t_glb];
                const float4 raw = *reinterpret_cast<const float4*>(
                    qkv_silu + (size_t)(c0 + t_glb) * conv_ch + (size_t)(H_k + hk) * 128 + c4 * 4);
                kv = make_float4(raw.x * er, raw.y * er, raw.z * er, raw.w * er);
            }
            kg[p] = kv;
            km_v = fmaxf(km_v, fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
        }
        km_v = warp_reduce_max(km_v);
        if (lane == 0) s_wmax[warp] = km_v;
        __syncthreads();

        const float k_all = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float k_up, k_dn;
        pow2_scale_from_max(k_all, k_up, k_dn);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx4 = p * 128 + tid;
            const int t_glb = idx4 >> 5;
            const int d0 = (idx4 & 31) * 4;
            s_M.m128[d0][t_glb] = __float2half_rn(kg[p].x * k_up);
            s_M.m128[d0 + 1][t_glb] = __float2half_rn(kg[p].y * k_up);
            s_M.m128[d0 + 2][t_glb] = __float2half_rn(kg[p].z * k_up);
            s_M.m128[d0 + 3][t_glb] = __float2half_rn(kg[p].w * k_up);
        }
        __syncthreads();

        const float sc_u = k_dn * v_dn;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col0 = nt * 8;
                float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = kk * 8 + 2 * tig;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M.m128[r0 + gid + 8][k0]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S.vq.vn[col0 + gid][k0]);
                    mma1688_f32_f16_sm75(sd, a0, a1, b0);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[mt][nt][r] = fmaf(sc_u, sd[r], s_acc[mt][nt][r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&S_h[(size_t)r0 * 128 + c0]) =
                make_float2(s_acc[mt][nt][0], s_acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&S_h[(size_t)r1 * 128 + c0]) =
                make_float2(s_acc[mt][nt][2], s_acc[mt][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_prep_qkv_write_q8_step(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ vram_kv_base,
    uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ d_step,
    int M, int start_pos_fb, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox, int kv_rot
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int start_pos = (d_step != nullptr) ? __ldg(d_step) : start_pos_fb;
    const int pos = start_pos + t;

    if (item < H_q) {
        const int h = item;
        const float* src = q_full + (size_t)t * (size_t)H_q * (size_t)(2 * head_dim) + (size_t)h * (size_t)(2 * head_dim);
        const float qv = src[tid];
        const float gv = src[head_dim + tid];
        gate_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = gv;
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = qv * s_w[0] * q_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = out_v;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            out_v = s_vec[tid];
        }
        q_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = out_v;
    } else if (item < H_q + H_kv) {
        const int hkv = item - H_q;
        const size_t row_stride = (size_t)H_kv * 2 * 272;

        const float* ks = k_in + (size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim;
        const float kv = ks[tid];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = kv * s_w[0] * k_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float k_rot = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = k_rot;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            k_rot = s_vec[tid];
        }
        float vv = v_in[(size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim + tid];
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = vv;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            vv = s_vec[tid];
        }

        const float kamax = warp_reduce_max(fabsf(k_rot));
        const float kd = kamax / 127.0f;
        const float kid = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
        const int kq = max(-127, min(127, __float2int_rn(k_rot * kid)));
        const __half kdh = __float2half_rn(kd);

        const float vamax = warp_reduce_max(fabsf(vv));
        const float vd = vamax / 127.0f;
        const float vid = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
        const int vq = max(-127, min(127, __float2int_rn(vv * vid)));
        const __half vdh = __float2half_rn(vd);

        if (host_kv_base != nullptr) {
            uint8_t* hcell = host_kv_base + (size_t)pos * row_stride;
            uint8_t* hkdst = hcell + (size_t)hkv * 272;
            uint8_t* hvdst = hcell + (size_t)(H_kv + hkv) * 272;
            hkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
            hvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
            if (lane == 0) {
                *reinterpret_cast<__half*>(hkdst + warp * 34) = kdh;
                *reinterpret_cast<__half*>(hvdst + warp * 34) = vdh;
            }
        }
        if (vram_kv_base != nullptr) {
            long long vrow = -1;
            if (page_table != nullptr) {
                const int sl = page_table[pos >> 5];
                if (sl >= 0) vrow = ((long long)sl << 5) | (pos & 31);
            } else {
                vrow = (long long)pos;
            }
            if (vrow >= 0) {
                uint8_t* vcell = vram_kv_base + (size_t)vrow * row_stride;
                uint8_t* vkdst = vcell + (size_t)hkv * 272;
                uint8_t* vvdst = vcell + (size_t)(H_kv + hkv) * 272;
                vkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
                vvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
                if (lane == 0) {
                    *reinterpret_cast<__half*>(vkdst + warp * 34) = kdh;
                    *reinterpret_cast<__half*>(vvdst + warp * 34) = vdh;
                }
            }
        }
    }
}

__global__ void k_qsa_idx_prep_q_and_pool_k_step(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_out,
    float* __restrict__ q_idx_out,
    const int* __restrict__ d_step,
    int M, int start_pos_fb, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int start_pos = (d_step != nullptr) ? __ldg(d_step) : start_pos_fb;
    const int pos = start_pos + t;

    if (item < 4) {
        const float v = q_idx_raw[(size_t)t * 512 + (size_t)item * 128 + tid];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
        __syncthreads();
        s_vec[tid] = v * s_w[0] * idx_q_norm[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        q_idx_out[(size_t)t * 512 + (size_t)item * 128 + tid] = out_v;
    } else if (item == 4 && t == 0) {
        for (int s_i = 0; s_i < M; ++s_i) {
            const int p = start_pos + s_i;
            const int slot = p & 3;
            k_raw_ring[(size_t)slot * 128 + tid] = k_idx_raw[(size_t)s_i * 128 + tid];
            __syncthreads();
            if (slot == 3) {
                const int b = p >> 2;
                const float mean_v = 0.25f * (
                    k_raw_ring[0 * 128 + tid] + k_raw_ring[1 * 128 + tid] +
                    k_raw_ring[2 * 128 + tid] + k_raw_ring[3 * 128 + tid]
                );
                float ss = warp_reduce_sum(mean_v * mean_v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
                }
                __syncthreads();
                s_vec[tid] = mean_v * s_w[0] * idx_k_norm[tid];
                __syncthreads();
                const int half_rot = n_rot >> 1;
                float out_v = s_vec[tid];
                if (tid < n_rot) {
                    if (rope_neox != 0) {
                        const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                                 : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
                    } else {
                        const int pair = tid >> 1;
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                                 : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
                    }
                }
                k_pool_out[(size_t)b * 128 + tid] = __float2half_rn(out_v);
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks_step(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    const int* __restrict__ d_step
) {
    const int q_pos = __ldg(d_step);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;

    __shared__ float s_q[4][128];
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = q_idx[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + warp; b < n_blocks; b += stride) {
        const __half* kp = k_pool + (size_t)b * 128;
        const float k0 = __half2float(__ldg(kp + lane));
        const float k1 = __half2float(__ldg(kp + 32 + lane));
        const float k2 = __half2float(__ldg(kp + 64 + lane));
        const float k3 = __half2float(__ldg(kp + 96 + lane));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = s_q[h][lane] * k0 + s_q[h][32 + lane] * k1
                    + s_q[h][64 + lane] * k2 + s_q[h][96 + lane] * k3;
            d = warp_reduce_sum(d);
            if (lane == 0) total += fmaxf(d, 0.0f);
        }
        if (lane == 0) scores_out[b] = total;
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_batch(
    const float* __restrict__ scores,
    int* __restrict__ out_blks,
    int n_q, int n_blocks, int score_stride, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);

    const int qi = blockIdx.x;
    if (qi >= n_q) return;
    topk_sample_emit_blks(
        scores + (size_t)qi * score_stride,
        n_blocks,
        k_blk,
        out_blks + (size_t)qi * k_blk,
        s_keys,
        s_ids,
        s_hist,
        s_ctl,
        threadIdx.x
    );
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_step(
    const float* __restrict__ scores,
    int* __restrict__ out_cells,
    const int* __restrict__ d_step,
    int k_blk, int q_pos_fb
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);
    int* s_blks = reinterpret_cast<int*>(smem_raw + 17440);

    const int tid = threadIdx.x;
    const int q_pos = (d_step != nullptr) ? __ldg(d_step) : q_pos_fb;
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    topk_sample_emit_blks(scores, n_blocks, k_blk, s_blks, s_keys, s_ids, s_hist, s_ctl, tid);
    __syncthreads();
    for (int i = tid; i < k_blk; i += 256) {
        const int b = s_blks[i];
        out_cells[i * 4 + 0] = (b >= 0) ? (b * 4 + 0) : -1;
        out_cells[i * 4 + 1] = (b >= 0) ? (b * 4 + 1) : -1;
        out_cells[i * 4 + 2] = (b >= 0) ? (b * 4 + 2) : -1;
        out_cells[i * 4 + 3] = (b >= 0) ? (b * 4 + 3) : -1;
    }
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    if (tid < 3) {
        out_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(1024, 1) k_kv_clock_resolve(
    int* __restrict__ page_table,
    int* __restrict__ slot_block,
    int* __restrict__ slot_stamp,
    int* __restrict__ slot_ref,
    int* __restrict__ miss_block,
    int* __restrict__ miss_slot,
    int* __restrict__ ctl,
    const int* __restrict__ cell_ids,
    const int* __restrict__ d_step,
    int n_slots, int n_cells_in, int start_pos_fb, int n_q
) {
    __shared__ int s_warp[32];
    __shared__ int s_nmiss;
    __shared__ int s_cut;

    const int tid = threadIdx.x;
    const int epoch = ctl[0] + 1;
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    if (cell_ids == nullptr) {
        const int end_pos = ((d_step != nullptr) ? __ldg(d_step) : start_pos_fb) + n_q;
        const int n_pages = (end_pos + 31) >> 5;
        for (int b = tid; b < n_pages; b += 1024) {
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    } else if (d_step != nullptr && __ldg(d_step) + 1 <= 2051) {
        const int n_pages = (__ldg(d_step) + 32) >> 5;
        for (int b = tid; b < n_pages; b += 1024) {
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    } else {
        const int total = n_q * n_cells_in;
        for (int i = tid; i < total; i += 1024) {
            const int cell = cell_ids[i];
            if (cell < 0) continue;
            const int b = cell >> 5;
            const int sl = page_table[b];
            if (sl >= 0) {
                slot_stamp[sl] = epoch;
                slot_ref[sl] = 1;
            } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    miss_block[idx] = b;
                } else {
                    page_table[b] = -1;
                }
            }
        }
    }
    __syncthreads();

    const int need = min(s_nmiss, n_slots);
    int hand = ctl[1];
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += 1024) {
        const int j = (hand + tid) % n_slots;
        const bool in_range = tid < n_slots;
        const bool mine = in_range && (slot_stamp[j] == epoch);
        const bool cand = in_range && !mine && (slot_block[j] < 0 || slot_ref[j] == 0);
        int total_c = 0;
        const int rank = block_scan_1024(cand ? 1 : 0, s_warp, total_c);
        const int want = need - got;
        if (tid == 0) s_cut = min(1024, n_slots);
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slot[got + rank] = j;
            slot_stamp[j] = epoch;
        } else if (in_range && tid < cut && !mine) {
            slot_ref[j] = 0;
        }
        got += (total_c < want) ? total_c : want;
        hand = (hand + cut) % n_slots;
        __syncthreads();
    }

    const int placed = (got < need) ? got : need;
    for (int k = tid; k < need; k += 1024) {
        const int b = miss_block[k];
        if (k >= placed) {
            page_table[b] = -1;
            continue;
        }
        const int sl = miss_slot[k];
        const int old = slot_block[sl];
        if (old >= 0) page_table[old] = -1;
        slot_block[sl] = b;
        slot_stamp[sl] = epoch;
        slot_ref[sl] = 1;
        page_table[b] = sl;
    }
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[3] += placed;
    }
}

__global__ void __launch_bounds__(1024, 1) k_kv_clock_resolve_blks(
    int* __restrict__ page_table,
    int* __restrict__ slot_block,
    int* __restrict__ slot_stamp,
    int* __restrict__ slot_ref,
    int* __restrict__ miss_block,
    int* __restrict__ miss_slot,
    int* __restrict__ ctl,
    const int* __restrict__ group_blks,
    int n_slots, int k_blk, int start_pos, int n_q
) {
    __shared__ int s_warp[32];
    __shared__ int s_nmiss;
    __shared__ int s_cut;

    const int tid = threadIdx.x;
    const int epoch = ctl[0] + 1;
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    const int total = n_q * k_blk;
    for (int i = tid; i < total; i += 1024) {
        const int blk = group_blks[i];
        if (blk < 0) continue;
        const int b = blk >> 3;
        const int sl = page_table[b];
        if (sl >= 0) {
            slot_stamp[sl] = epoch;
            slot_ref[sl] = 1;
        } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
            const int idx = atomicAdd(&s_nmiss, 1);
            if (idx < n_slots) {
                miss_block[idx] = b;
            } else {
                page_table[b] = -1;
            }
        }
    }
    const int p0 = start_pos >> 5;
    const int p1 = (start_pos + n_q - 1) >> 5;
    for (int b = p0 + tid; b <= p1; b += 1024) {
        const int sl = page_table[b];
        if (sl >= 0) {
            slot_stamp[sl] = epoch;
            slot_ref[sl] = 1;
        } else if (sl == -1 && s_nmiss < n_slots && atomicCAS(&page_table[b], -1, -2) == -1) {
            const int idx = atomicAdd(&s_nmiss, 1);
            if (idx < n_slots) {
                miss_block[idx] = b;
            } else {
                page_table[b] = -1;
            }
        }
    }
    __syncthreads();

    const int need = min(s_nmiss, n_slots);
    int hand = ctl[1];
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += 1024) {
        const int j = (hand + tid) % n_slots;
        const bool in_range = tid < n_slots;
        const bool mine = in_range && (slot_stamp[j] == epoch);
        const bool cand = in_range && !mine && (slot_block[j] < 0 || slot_ref[j] == 0);
        int total_c = 0;
        const int rank = block_scan_1024(cand ? 1 : 0, s_warp, total_c);
        const int want = need - got;
        if (tid == 0) s_cut = min(1024, n_slots);
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slot[got + rank] = j;
            slot_stamp[j] = epoch;
        } else if (in_range && tid < cut && !mine) {
            slot_ref[j] = 0;
        }
        got += (total_c < want) ? total_c : want;
        hand = (hand + cut) % n_slots;
        __syncthreads();
    }

    const int placed = (got < need) ? got : need;
    for (int k = tid; k < need; k += 1024) {
        const int b = miss_block[k];
        if (k >= placed) {
            page_table[b] = -1;
            continue;
        }
        const int sl = miss_slot[k];
        const int old = slot_block[sl];
        if (old >= 0) page_table[old] = -1;
        slot_block[sl] = b;
        slot_stamp[sl] = epoch;
        slot_ref[sl] = 1;
        page_table[b] = sl;
    }
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
        ctl[3] += placed;
    }
}

__global__ void __launch_bounds__(256, 4) k_kv_clock_copy(
    const uint8_t* __restrict__ host_kv,
    uint8_t* __restrict__ vram_kv,
    const int* __restrict__ miss_block,
    const int* __restrict__ miss_slot,
    const int* __restrict__ ctl,
    int page_bytes
) {
    const int need = ctl[2];
    if (need <= 0) return;
    const int n16 = page_bytes >> 4;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = (long long)miss_block[k];
        const long long sl = (long long)miss_slot[k];
        const uint4* src = reinterpret_cast<const uint4*>(host_kv + b * (long long)page_bytes);
        uint4* dst = reinterpret_cast<uint4*>(vram_kv + sl * (long long)page_bytes);
        for (int i = threadIdx.x; i < n16; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_gqa_splitk(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ kv_q8_base,
    const uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ cell_ids,
    const int* __restrict__ d_step,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int H_q, int H_kv, int n_cells_in, int n_splits
) {
    __shared__ float s_red[8][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_p[16];

    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    if (hkv >= H_kv || sp >= n_splits) return;
    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool use_sparse = (d_step != nullptr) ? (__ldg(d_step) + 1 > 2051) : (cell_ids != nullptr);
    const int n_cells = (d_step != nullptr)
        ? (use_sparse ? n_cells_in : (__ldg(d_step) + 1))
        : n_cells_in;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        q_reg[g] = (g < G) ? (Q[(size_t)(hq0 + g) * 256 + tid] * 0.0625f) : 0.0f;
        o_reg[g] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int cells_per_split = (n_cells + n_splits - 1) / n_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    for (int ci = c0; ci < c1; ++ci) {
        const int pos = use_sparse ? cell_ids[ci] : ci;
        if (pos < 0) continue;
        const uint8_t* cell = nullptr;
        if (page_table != nullptr) {
            const int sl = page_table[pos >> 5];
            if (sl >= 0) {
                const long long row = ((long long)sl << 5) | (pos & 31);
                cell = kv_q8_base + (size_t)row * row_stride;
            } else if (host_kv_base != nullptr) {
                cell = host_kv_base + (size_t)pos * row_stride;
            }
        } else {
            cell = kv_q8_base + (size_t)pos * row_stride;
        }
        if (cell == nullptr) continue;
        const uint8_t* kptr = cell + (size_t)hkv * 272;
        const uint8_t* vptr = cell + (size_t)(H_kv + hkv) * 272;

        const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kptr + warp * 34)));
        const float kval = dk * (float)(int8_t)__ldg(kptr + warp * 34 + 2 + lane);
        const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vptr + warp * 34)));
        const float vval = dv * (float)(int8_t)__ldg(vptr + warp * 34 + 2 + lane);

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                const float partial = warp_reduce_sum(q_reg[g] * kval);
                if (lane == 0) s_red[warp][g] = partial;
            }
        }
        __syncthreads();

        if (tid < G) {
            const float qk = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, qk);
            const float alpha = expf(m_old - m_new);
            const float p = expf(qk - m_new);
            s_m[tid] = m_new;
            s_l[tid] = s_l[tid] * alpha + p;
            s_alpha[tid] = alpha;
            s_p[tid] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                o_reg[g] = fmaf(s_p[g], vval, o_reg[g] * s_alpha[g]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        if (g < G) {
            const size_t out_idx = (size_t)(hq0 + g) * n_splits + sp;
            part_o[out_idx * 256 + tid] = o_reg[g];
            if (tid == 0) {
                part_ml[out_idx * 2 + 0] = s_m[g];
                part_ml[out_idx * 2 + 1] = s_l[g];
            }
        }
    }
}

__device__ __forceinline__ void qsa_load_tile32_raw(
    const uint8_t* const* __restrict__ s_cptr,
    size_t kv_head_off,
    int8_t* __restrict__ s_kv,
    int t
) {
    const int grp16 = t >> 4;
    const int l16 = t & 15;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int c = pass * 8 + grp16;
        const uint8_t* cell_ptr = s_cptr[c];
        uint4* dst4 = reinterpret_cast<uint4*>(s_kv + c * 272);
        if (cell_ptr != nullptr) {
            const uint4* src4 = reinterpret_cast<const uint4*>(cell_ptr + kv_head_off);
            dst4[l16] = __ldg(src4 + l16);
            if (l16 == 15) dst4[16] = __ldg(src4 + 16);
        } else {
            dst4[l16] = make_uint4(0u, 0u, 0u, 0u);
            if (l16 == 15) dst4[16] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_qsa_prompt_attn_tc_sm75(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ kv_q8_base,
    const uint8_t* __restrict__ host_kv_base,
    const int* __restrict__ page_table,
    const int* __restrict__ group_blks,
    float* __restrict__ attn_out,
    int M, int start_pos, int H_q, int H_kv, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_q = reinterpret_cast<int8_t*>(smem_raw);
    float* s_qs = reinterpret_cast<float*>(smem_raw + 4224);
    int8_t* s_kv = reinterpret_cast<int8_t*>(smem_raw + 4736);
    float* s_s = reinterpret_cast<float*>(smem_raw + 13440);
    float* s_alpha = reinterpret_cast<float*>(smem_raw + 15552);
    float* s_lsum = reinterpret_cast<float*>(smem_raw + 15616);
    float* s_mrow = reinterpret_cast<float*>(smem_raw + 15680);
    const uint8_t** s_cptr = reinterpret_cast<const uint8_t**>(smem_raw + 15744);
    uint8_t* s_ok = smem_raw + 16000;

    const int qi = blockIdx.x;
    const int hkv = blockIdx.y;
    if (qi >= M || hkv >= H_kv) return;
    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int q_pos = start_pos + qi;
    const int n_kv = q_pos + 1;
    const bool sparse = (group_blks != nullptr) && (n_kv > 2051);
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    const int n_cells = sparse ? (k_blk * 4 + tail_cnt) : n_kv;
    const int* q_blks = sparse ? (group_blks + (size_t)qi * k_blk) : nullptr;
    const size_t row_stride = (size_t)H_kv * 2 * 272;
    const size_t k_head_off = (size_t)hkv * 272;
    const size_t v_head_off = (size_t)(H_kv + hkv) * 272;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const float* q_ptr = Q + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256;
    for (int blk = warp; blk < 128; blk += 4) {
        const int h = blk >> 3;
        const int g = blk & 7;
        const float qv = (h < G) ? q_ptr[(size_t)h * 256 + g * 32 + lane] : 0.0f;
        const float amax = warp_reduce_max(fabsf(qv));
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi_val = __float2int_rn(qv * inv_s);
        qi_val = max(-127, min(127, qi_val));
        s_q[h * 264 + g * 32 + lane] = (int8_t)qi_val;
        if (lane == 0) {
            s_qs[h * 8 + g] = (amax * (1.0f / 127.0f)) * (0.0625f * 1.4426950408889634f);
        }
    }
    if (t < 16) {
        s_mrow[t] = -1e30f;
        s_lsum[t] = 0.0f;
    }

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    __syncthreads();

    auto cell_of = [&](int idx) -> int {
        if (idx >= n_cells) return -1;
        if (!sparse) return idx;
        if (idx < k_blk * 4) {
            const int b = q_blks[idx >> 2];
            return (b >= 0) ? (b * 4 + (idx & 3)) : -1;
        }
        return tail_start + (idx - k_blk * 4);
    };

    for (int c0 = 0; c0 < n_cells; c0 += 32) {
        if (t < 32) {
            const int cell = cell_of(c0 + t);
            const uint8_t* cp = nullptr;
            uint8_t ok = 0u;
            if (cell >= 0 && cell <= q_pos) {
                ok = 1u;
                if (page_table != nullptr) {
                    const int sl = page_table[cell >> 5];
                    if (sl >= 0) {
                        const long long row = ((long long)sl << 5) | (cell & 31);
                        cp = kv_q8_base + (size_t)row * row_stride;
                    } else if (host_kv_base != nullptr) {
                        cp = host_kv_base + (size_t)cell * row_stride;
                    }
                } else {
                    cp = kv_q8_base + (size_t)cell * row_stride;
                }
            }
            s_cptr[t] = cp;
            s_ok[t] = ok;
        }
        __syncthreads();

        qsa_load_tile32_raw(s_cptr, k_head_off, s_kv, t);
        __syncthreads();

        const int cb = warp * 8;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int8_t* kv_k0 = s_kv + (cb + gid) * 272;
        const int8_t* kv_s0 = s_kv + (cb + 2 * tig) * 272;
        const int8_t* kv_s1 = kv_s0 + 272;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            const int blk_off = g * 34;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = kk * 16 + 4 * tig;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q + gid * 264 + g * 32 + k0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q + (gid + 8) * 264 + g * 32 + k0);
                uint32_t b0;
                if ((g & 1) != 0) {
                    b0 = *reinterpret_cast<const uint32_t*>(kv_k0 + blk_off + 2 + k0);
                } else {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(kv_k0 + blk_off + 2 + k0);
                    b0 = (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
                }
                mma8816_s32_s8_sm75(d00, d01, a0, b0);
                mma8816_s32_s8_sm75(d10, d11, a1, b0);
            }
            const float ks0 = __half2float(*reinterpret_cast<const __half*>(kv_s0 + blk_off));
            const float ks1 = __half2float(*reinterpret_cast<const __half*>(kv_s1 + blk_off));
            const float qs0 = s_qs[gid * 8 + g];
            const float qs1 = s_qs[(gid + 8) * 8 + g];
            sc[0] = fmaf((float)d00 * qs0, ks0, sc[0]);
            sc[1] = fmaf((float)d01 * qs0, ks1, sc[1]);
            sc[2] = fmaf((float)d10 * qs1, ks0, sc[2]);
            sc[3] = fmaf((float)d11 * qs1, ks1, sc[3]);
        }
        const int col0 = cb + 2 * tig;
        const bool ok0 = (s_ok[col0] != 0u);
        const bool ok1 = (s_ok[col0 + 1] != 0u);
        s_s[gid * 33 + col0] = ok0 ? sc[0] : -1e30f;
        s_s[gid * 33 + col0 + 1] = ok1 ? sc[1] : -1e30f;
        s_s[(gid + 8) * 33 + col0] = ok0 ? sc[2] : -1e30f;
        s_s[(gid + 8) * 33 + col0 + 1] = ok1 ? sc[3] : -1e30f;
        __syncthreads();

        qsa_load_tile32_raw(s_cptr, v_head_off, s_kv, t);

        {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = s_s[r * 33 + sub * 4 + j];
                mx = fmaxf(mx, x[j]);
            }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] <= -1e29f) ? 0.0f : exp2f(x[j] - m_new);
                s_s[r * 33 + sub * 4 + j] = e;
                sum += e;
            }
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old <= -1e29f) ? 0.0f : exp2f(m_old - m_new);
                s_alpha[r] = a;
                s_lsum[r] = fmaf(s_lsum[r], a, sum);
                s_mrow[r] = m_new;
            }
        }
        __syncthreads();

        const float a_lo = s_alpha[gid];
        const float a_hi = s_alpha[gid + 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] *= a_lo;
            acc[j][1] *= a_lo;
            acc[j][2] *= a_hi;
            acc[j][3] *= a_hi;
        }

        #pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            const int vg = warp * 2 + gi;
            const int v_blk_off = vg * 34;
            const float v_sc = __half2float(
                *reinterpret_cast<const __half*>(s_kv + lane * 272 + v_blk_off));
            const float vmax = warp_reduce_max(fabsf(v_sc));
            const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
            const float vdown = vmax * (1.0f / 16384.0f);
            const float v_sc_up = v_sc * vup;

            float tmp[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int cA = ks * 8 + 2 * tig;
                const float w0 = __shfl_sync(0xffffffffu, v_sc_up, cA);
                const float w1 = __shfl_sync(0xffffffffu, v_sc_up, cA + 1);
                const uint32_t a0 = pack_h2_sm75(s_s[gid * 33 + cA] * w0, s_s[gid * 33 + cA + 1] * w1);
                const uint32_t a1 = pack_h2_sm75(s_s[(gid + 8) * 33 + cA] * w0, s_s[(gid + 8) * 33 + cA + 1] * w1);
                const int8_t* v_row0 = s_kv + cA * 272 + v_blk_off + 2;
                const int8_t* v_row1 = v_row0 + 272;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int d_off = nt * 8 + gid;
                    const uint8_t b_lo = (uint8_t)v_row0[d_off];
                    const uint8_t b_hi = (uint8_t)v_row1[d_off];
                    const uint32_t b0 = i8x2_to_h2_sm75((uint16_t)b_lo | ((uint16_t)b_hi << 8));
                    mma1688_f32_f16_sm75(tmp[nt], a0, a1, b0);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j = gi * 4 + nt;
                acc[j][0] = fmaf(tmp[nt][0], vdown, acc[j][0]);
                acc[j][1] = fmaf(tmp[nt][1], vdown, acc[j][1]);
                acc[j][2] = fmaf(tmp[nt][2], vdown, acc[j][2]);
                acc[j][3] = fmaf(tmp[nt][3], vdown, acc[j][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (s_lsum[gid] > 0.0f) ? (1.0f / s_lsum[gid]) : 0.0f;
    const float inv_l1 = (s_lsum[gid + 8] > 0.0f) ? (1.0f / s_lsum[gid + 8]) : 0.0f;
    float* out_base = attn_out + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256;
    const float* gate_base = (gate != nullptr)
        ? (gate + (size_t)qi * (size_t)H_q * 256 + (size_t)hq0 * 256)
        : nullptr;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = warp * 64 + j * 8 + 2 * tig;
        if (gid < G) {
            float v0 = acc[j][0] * inv_l0;
            float v1 = acc[j][1] * inv_l0;
            if (gate_base != nullptr) {
                v0 *= sigmoidf_fast(gate_base[(size_t)gid * 256 + d0]);
                v1 *= sigmoidf_fast(gate_base[(size_t)gid * 256 + d0 + 1]);
            }
            out_base[(size_t)gid * 256 + d0] = v0;
            out_base[(size_t)gid * 256 + d0 + 1] = v1;
        }
        if (gid + 8 < G) {
            float v2 = acc[j][2] * inv_l1;
            float v3 = acc[j][3] * inv_l1;
            if (gate_base != nullptr) {
                v2 *= sigmoidf_fast(gate_base[(size_t)(gid + 8) * 256 + d0]);
                v3 *= sigmoidf_fast(gate_base[(size_t)(gid + 8) * 256 + d0 + 1]);
            }
            out_base[(size_t)(gid + 8) * 256 + d0] = v2;
            out_base[(size_t)(gid + 8) * 256 + d0 + 1] = v3;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_qsa_idx_score_blocks_tc_sm75(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_pool,
    float* __restrict__ scores_out,
    int n_q, int n_blocks, int start_q_pos
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_qmax[4];

    const int b0 = blockIdx.x * 32;
    const int qi0 = blockIdx.y * 4;
    if (b0 >= n_blocks || qi0 >= n_q) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int q_rem = min(4, n_q - qi0);
    const int q_elems = q_rem * 512;
    const float* q_base = q_idx + (size_t)qi0 * 512;
    float qm = 0.0f;
    for (int i = tid; i < q_elems; i += 128) {
        qm = fmaxf(qm, fabsf(__ldg(q_base + i)));
    }
    qm = warp_reduce_max(qm);
    if (lane == 0) s_qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = (qm > 0.0f) ? ldexpf(1.0f, 14 - qe) : 1.0f;
    const float qdown = (qm > 0.0f) ? ldexpf(1.0f, qe - 14) : 1.0f;

    for (int i = tid; i < 16 * 128; i += 128) {
        const int r = i >> 7;
        const int c = i & 127;
        const float v = (i < q_elems) ? (__ldg(q_base + i) * qup) : 0.0f;
        s_q[r][c] = __float2half_rn(v);
    }
    for (int idx = tid; idx < 32 * 16; idx += 128) {
        const int b_loc = idx >> 4;
        const int v_off = (idx & 15) * 8;
        const int b_glb = b0 + b_loc;
        const uint4 kv = (b_glb < n_blocks)
            ? __ldg(reinterpret_cast<const uint4*>(k_pool + (size_t)b_glb * 128 + v_off))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_k[b_loc] + v_off) = kv;
    }
    __syncthreads();

    const int col_base = warp * 8;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const int k0 = kk * 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q[gid] + k0 + 2 * tig);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q[gid + 8] + k0 + 2 * tig);
        const uint32_t b_f = *reinterpret_cast<const uint32_t*>(s_k[col_base + gid] + k0 + 2 * tig);
        mma1688_f32_f16_sm75(d, a0, a1, b_f);
    }

    float r0 = fmaxf(d[0] * qdown, 0.0f);
    float r1 = fmaxf(d[1] * qdown, 0.0f);
    float r2 = fmaxf(d[2] * qdown, 0.0f);
    float r3 = fmaxf(d[3] * qdown, 0.0f);
    r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
    r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
    r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
    r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
    r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
    r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

    if ((gid & 3) == 0) {
        const int q_lo = qi0 + (gid >> 2);
        const int q_hi = q_lo + 2;
        const int b_c0 = b0 + col_base + 2 * tig;
        const int b_c1 = b_c0 + 1;
        if (q_lo < n_q) {
            const int n_valid = (start_q_pos + q_lo + 1) >> 2;
            if (b_c0 < n_blocks) {
                scores_out[(size_t)q_lo * n_blocks + b_c0] = (b_c0 < n_valid) ? r0 : -1e30f;
            }
            if (b_c1 < n_blocks) {
                scores_out[(size_t)q_lo * n_blocks + b_c1] = (b_c1 < n_valid) ? r1 : -1e30f;
            }
        }
        if (q_hi < n_q) {
            const int n_valid = (start_q_pos + q_hi + 1) >> 2;
            if (b_c0 < n_blocks) {
                scores_out[(size_t)q_hi * n_blocks + b_c0] = (b_c0 < n_valid) ? r2 : -1e30f;
            }
            if (b_c1 < n_blocks) {
                scores_out[(size_t)q_hi * n_blocks + b_c1] = (b_c1 < n_valid) ? r3 : -1e30f;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_argmax_top1_prob_s1(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int* __restrict__ part_idx,
    int vocab
) {
    __shared__ float s_m[8];
    __shared__ float s_s[8];
    __shared__ int s_i[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float m = -3.4e38f;
    float s = 0.0f;
    int idx = vocab;

    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float v = __ldg(logits + i);
        if (s == 0.0f) {
            m = v;
            s = 1.0f;
            idx = i;
        } else if (v > m) {
            const float d = m - v;
            s = (d > -40.0f) ? (s * expf(d) + 1.0f) : 1.0f;
            m = v;
            idx = i;
        } else {
            const float d = v - m;
            if (d > -40.0f) s += expf(d);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
                idx = oi;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                if (om > m || (om == m && oi < idx)) {
                    m = om;
                    idx = oi;
                }
            }
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
        s_i[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? s_m[lane] : -3.4e38f;
        s = (lane < 8) ? s_s[lane] : 0.0f;
        idx = (lane < 8) ? s_i[lane] : vocab;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                    idx = oi;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    if (om > m || (om == m && oi < idx)) {
                        m = om;
                        idx = oi;
                    }
                }
            }
        }
        if (lane == 0) {
            part_max[blockIdx.x] = m;
            part_sum[blockIdx.x] = s;
            part_idx[blockIdx.x] = idx;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_argmax_top1_prob_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int* __restrict__ part_idx,
    volatile int* out_tok_prob,
    int n_parts
) {
    __shared__ float s_m[4];
    __shared__ float s_s[4];
    __shared__ int s_i[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float m = (tid < n_parts) ? part_max[tid] : -3.4e38f;
    float s = (tid < n_parts) ? part_sum[tid] : 0.0f;
    int idx = (tid < n_parts) ? part_idx[tid] : 0x7fffffff;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
                idx = oi;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                if (om > m || (om == m && oi < idx)) {
                    m = om;
                    idx = oi;
                }
            }
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_s[warp] = s;
        s_i[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 4) ? s_m[lane] : -3.4e38f;
        s = (lane < 4) ? s_s[lane] : 0.0f;
        idx = (lane < 4) ? s_i[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                    idx = oi;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    if (om > m || (om == m && oi < idx)) {
                        m = om;
                        idx = oi;
                    }
                }
            }
        }
        if (lane == 0) {
            const float prob = (s > 0.0f) ? (1.0f / s) : 1.0f;
            out_tok_prob[0] = (s > 0.0f) ? idx : 0;
            out_tok_prob[1] = __float_as_int(prob);
            __threadfence_system();
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_hc_down_inject_silu_bf16_m1(
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inj,
    const float* __restrict__ X,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc_lr, int hc, int K
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x;
    const int total_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (row >= total_rows) return;
    const uint16_t* W_mat = (row >= hc_lr && W_inj != nullptr) ? W_inj : W_down;
    const int r_local = (row >= hc_lr && W_inj != nullptr) ? (row - hc_lr) : row;
    const uint16_t* wr = W_mat + (size_t)r_local * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool aligned16 = ((K & 7) == 0) && ((((uintptr_t)wr | (uintptr_t)X) & 15) == 0);

    float acc = 0.0f;
    if (aligned16) {
        for (int k = tid * 8; k < K; k += 1024) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(X + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(X + k + 4));
            acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), x0.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), x0.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), x0.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), x0.w, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xffffu)), x1.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)), x1.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xffffu)), x1.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)), x1.w, acc);
        }
    } else {
        for (int k = tid; k < K; k += 128) {
            acc = fmaf(bf16_to_f32(__ldg(wr + k)), __ldg(X + k), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hc;
        if (row < hc_lr) {
            lo_out[row] = siluf_fast(v);
        } else {
            inject_out[row - hc_lr] = v;
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_hc_down_inject_silu_q8_0_soa_m1(
    const uint8_t* __restrict__ W_down,
    const uint8_t* __restrict__ W_inj,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int N_down, int hc_lr, int hc, int K
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x;
    const int total_rows = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (row >= total_rows) return;
    const bool use_inj = (row >= hc_lr && W_inj != nullptr);
    const uint8_t* W_mat = use_inj ? W_inj : W_down;
    const int N_mat = use_inj ? hc : N_down;
    const int r_local = use_inj ? (row - hc_lr) : row;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N_mat * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W_mat);
    const __half* d_all = reinterpret_cast<const __half*>(W_mat + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 3;
    const int sub = tid & 7;

    float acc = 0.0f;
    for (int b = grp; b < nb; b += 16) {
        const size_t bi = (size_t)r_local * nb + b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        const block_q8_1_qw* yb = xb + b;
        const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
        acc = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hc;
        if (row < hc_lr) {
            lo_out[row] = siluf_fast(v);
        } else {
            inject_out[row - hc_lr] = v;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_hc_mean_tap_f32(
    const float* __restrict__ res_hc,
    float* __restrict__ dst_taps,
    int M, int D, int hc, int tap_slot, int n_taps
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    const int t = idx / D;
    const int j = idx - t * D;
    float sum = 0.0f;
    const size_t base = (size_t)t * (size_t)hc * D + j;
    for (int c = 0; c < hc; ++c) {
        sum += res_hc[base + (size_t)c * D];
    }
    dst_taps[(size_t)t * (size_t)n_taps * D + (size_t)tap_slot * D + j] = sum / (float)hc;
}

__global__ void __launch_bounds__(256, 4) k_doorbell_publish_res_mt(
    const float* __restrict__ x,
    const int* __restrict__ ids,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ g_table,
    const uint64_t* __restrict__ u_table,
    const uint64_t* __restrict__ d_table,
    MoeGroupDesc* __restrict__ groups,
    float* x_out,
    int* ids_out,
    float* wts_out,
    uint32_t* seq,
    int M, int D, int K_top
) {
    __shared__ int s_eid[128];
    __shared__ int s_tok[128];
    __shared__ float s_wt[128];
    __shared__ uint64_t s_gp[128];
    __shared__ int s_hit[128];
    __shared__ int s_gid_of[128];
    __shared__ int s_grp_cnt[128];
    __shared__ int s_grp_mid[128];
    __shared__ int s_wsum[8];
    __shared__ int s_n_g;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = M * K_top;

    int my_eid = -1;
    int my_hit = 0;
    if (tid < total) {
        my_eid = ids[tid];
        const float w = wts[tid];
        ids_out[tid] = my_eid;
        wts_out[tid] = w;
        const uint64_t gp = (g_table != nullptr && my_eid >= 0) ? g_table[my_eid] : 0ull;
        my_hit = (gp != 0ull) ? 1 : 0;
        s_eid[tid] = my_eid;
        s_tok[tid] = tid / K_top;
        s_wt[tid] = w;
        s_gp[tid] = gp;
        s_hit[tid] = my_hit;
    }
    const int any_miss = __syncthreads_or(tid < total && my_hit == 0) ? 1 : 0;

    int occ = 0;
    int chunk_ldr = tid;
    if (tid < total && my_hit != 0) {
        for (int j = 0; j < tid; ++j) {
            if (s_hit[j] != 0 && s_eid[j] == my_eid) {
                if ((occ & 3) == 0) chunk_ldr = j;
                ++occ;
            }
        }
        if ((occ & 3) == 0) chunk_ldr = tid;
    }
    const int is_leader = (tid < total && my_hit != 0 && (occ & 3) == 0) ? 1 : 0;
    const uint32_t lmask = __ballot_sync(0xffffffffu, is_leader != 0);
    const int wrank = __popc(lmask & ((1u << lane) - 1u));
    if (lane == 0) s_wsum[warp] = __popc(lmask);
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
        s_n_g = acc;
    }
    __syncthreads();

    const int n_g = s_n_g;
    if (is_leader != 0) {
        const int gid = s_wsum[warp] + wrank;
        s_gid_of[tid] = gid;
        s_grp_cnt[gid] = 0;
    }
    __syncthreads();

    int my_gid = -1;
    if (tid < total && my_hit != 0) {
        my_gid = s_gid_of[chunk_ldr];
        atomicMax(&s_grp_cnt[my_gid], (occ & 3) + 1);
    }
    __syncthreads();

    int c_val = (tid < n_g) ? s_grp_cnt[tid] : 0;
    int c_scan = c_val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, c_scan, d);
        if (lane >= d) c_scan += up;
    }
    if (lane == 31) s_wsum[warp] = c_scan;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            const int v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
    }
    __syncthreads();
    if (tid < n_g) {
        s_grp_mid[tid] = s_wsum[warp] + c_scan - c_val;
    }
    __syncthreads();

    if (is_leader != 0) {
        const int gid = s_gid_of[tid];
        const int c = s_grp_cnt[gid];
        groups[gid].gate_ptr = s_gp[tid];
        groups[gid].up_ptr = u_table[my_eid];
        groups[gid].down_ptr = d_table[my_eid];
        groups[gid].m_cnt = c;
        groups[gid].mid_base = s_grp_mid[gid];
        for (int j = c; j < 4; ++j) {
            groups[gid].tok_ids[j] = 0;
            groups[gid].weights[j] = 0.0f;
        }
    }
    if (tid < total && my_hit != 0) {
        const int slot = occ & 3;
        groups[my_gid].tok_ids[slot] = s_tok[tid];
        groups[my_gid].weights[slot] = s_wt[tid];
    }
    if (tid >= n_g && tid < total) {
        groups[tid].m_cnt = 0;
    }
    if (tid == 0) {
        groups[total].m_cnt = n_g;
        groups[total].mid_base = any_miss;
    }
    if (any_miss != 0) {
        const int n4 = (M * D) >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x);
        float4* xd = reinterpret_cast<float4*>(x_out);
        for (int i = tid; i < n4; i += blockDim.x) {
            xd[i] = xs[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;
    }
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_if_miss_mt(
    float* __restrict__ dst,
    const volatile float* src,
    const MoeGroupDesc* __restrict__ groups,
    int sentinel_idx, int total_f32
) {
    if (groups[sentinel_idx].mid_base == 0) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total_f32 >> 2;
    if (i4 >= n4) return;
    const float4 v = const_cast<const float4*>(reinterpret_cast<const volatile float4*>(src))[i4];
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void __launch_bounds__(128, 8) k_gather_rows_f32_to_q8_1(
    const float* __restrict__ src_f32,
    const int* __restrict__ tok_ids,
    uint8_t* __restrict__ dst_q8,
    int m_e, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_idx = blockIdx.x * 4 + warp;
    const int nb = K >> 5;
    if (blk_idx >= m_e * nb) return;
    const int row = blk_idx / nb;
    const int b = blk_idx - row * nb;
    const int t = __ldg(tok_ids + row);
    const float v = __ldg(src_f32 + (size_t)t * K + b * 32 + lane);
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    const float sum_q = warp_reduce_sum((float)q);
    block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(dst_q8) + blk_idx;
    out->qs[lane] = (int8_t)q;
    if (lane == 0) out->ds = make_float2(d, d * sum_q);
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_s_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3s_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = __ldg(iq3s_grid + i);
    __syncthreads();
    TcLoaderIq3S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3S, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_s_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint32_t* __restrict__ iq3s_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) s_grid[i] = __ldg(iq3s_grid + i);
    __syncthreads();
    TcLoaderIq3S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3S, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_xxs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint32_t* __restrict__ iq3xxs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
    TcLoaderIq3Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq3Xxs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq3_xxs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint32_t* __restrict__ iq3xxs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) s_grid[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
    TcLoaderIq3Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq3Xxs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_s_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2s_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2S, true, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_s_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2s_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[1024];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const uint64_t ge = __ldg(iq2s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2S loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2S, true, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2xs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xs, true, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2xs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[512];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 512; i += 128) {
        const uint64_t ge = __ldg(iq2xs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xs, true, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xxs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    const uint64_t* __restrict__ iq2xxs_grid, int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ TcPrefillGuSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) {
        const uint64_t ge = __ldg(iq2xxs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq2Xxs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq2_xxs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    const uint64_t* __restrict__ iq2xxs_grid, int is_soa16, int m_e, int N, int K
) {
    __shared__ uint2 s_grid[256];
    __shared__ TcPrefillDnSmem s;
    for (int i = threadIdx.x; i < 256; i += 128) {
        const uint64_t ge = __ldg(iq2xxs_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    TcLoaderIq2Xxs loader{s_grid};
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq2Xxs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_xs_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderIq4Xs loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Xs, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_xs_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderIq4Xs loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Xs, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_nl_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderIq4Nl loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderIq4Nl, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_iq4_nl_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderIq4Nl loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderIq4Nl, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_q2_0_gu_q8(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ X_q8, uint8_t* __restrict__ mid_q8,
    int is_soa16, int m_e, int ff_exp, int K
) {
    __shared__ TcPrefillGuSmem s;
    TcLoaderQ2_0 loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 1>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 2>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    } else {
        moe_prefill_tc_i8_gu_q8_impl<TcLoaderQ2_0, false, 0>(loader, W_gate, W_up, X_q8, mid_q8, m_e, ff_exp, K, s);
    }
}

__global__ void __launch_bounds__(128, 4) k_moe_prefill_tc_i8_q2_0_dn_scatter(
    const uint8_t* __restrict__ W_dn, const uint8_t* __restrict__ mid_q8,
    const int* __restrict__ tok_ids, const float* __restrict__ tok_wts, float* __restrict__ out_f32,
    int is_soa16, int m_e, int N, int K
) {
    __shared__ TcPrefillDnSmem s;
    TcLoaderQ2_0 loader;
    if (is_soa16 == 1) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 1>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else if (is_soa16 == 2) {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 2>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    } else {
        moe_prefill_tc_i8_dn_scatter_impl<TcLoaderQ2_0, false, 0>(loader, W_dn, mid_q8, tok_ids, tok_wts, out_f32, m_e, N, K, s);
    }
}

}

struct __align__(16) Dflash2StepParams {
    int tok_ids[8];
    int start_pos;
    int c_lo;
    int c_len;
    int anchor_tok;
    int pad[4];
};

__device__ __forceinline__ bool dflash2_better(float va, int ta, float vb, int tb) {
    return (va > vb) || (va == vb && ta < tb);
}

__device__ __forceinline__ float dflash2_read_cb_elem(
    const uint8_t* __restrict__ cb, int row, int col, int rank, int cb_dtype
) {
    if (cb_dtype == 3) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 18;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const uint8_t qb = __ldg(blk + 2 + (sub & 15));
        const int nib = (sub < 16) ? (int)(qb & 0x0fu) : (int)(qb >> 4);
        return d * (float)(nib - 8);
    }
    if (cb_dtype == 2) {
        const int nb = rank >> 5;
        const int b = col >> 5;
        const int sub = col & 31;
        const uint8_t* blk = cb + ((size_t)row * (size_t)nb + (size_t)b) * 34;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk)));
        const int8_t q = (int8_t)__ldg(blk + 2 + sub);
        return d * (float)q;
    }
    if (cb_dtype == 1) {
        const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(cb) + (size_t)row * rank + col);
        return __uint_as_float((uint32_t)u << 16);
    }
    return __ldg(reinterpret_cast<const float*>(cb) + (size_t)row * rank + col);
}

template<int MT>
__device__ __forceinline__ void dflash2_gemv_q4_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 16);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const size_t bi = (size_t)n * (size_t)nb + (size_t)b;
        const uint4 q4 = __ldg(qs_all + bi);
        const float dw = __half2float(__ldg(d_all + bi));
        const int lo0 = (int)(q4.x & 0x0f0f0f0fu);
        const int hi0 = (int)((q4.x >> 4) & 0x0f0f0f0fu);
        const int lo1 = (int)(q4.y & 0x0f0f0f0fu);
        const int hi1 = (int)((q4.y >> 4) & 0x0f0f0f0fu);
        const int lo2 = (int)(q4.z & 0x0f0f0f0fu);
        const int hi2 = (int)((q4.z >> 4) & 0x0f0f0f0fu);
        const int lo3 = (int)(q4.w & 0x0f0f0f0fu);
        const int hi3 = (int)((q4.w >> 4) & 0x0f0f0f0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(lo0, x0.x, 0);
            dp = __dp4a(lo1, x0.y, dp);
            dp = __dp4a(lo2, x1.x, dp);
            dp = __dp4a(lo3, x1.y, dp);
            dp = __dp4a(hi0, x2.x, dp);
            dp = __dp4a(hi1, x2.y, dp);
            dp = __dp4a(hi2, x3.x, dp);
            dp = __dp4a(hi3, x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * N + n] = v;
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_q4_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const int nb_tot = K_total >> 5;
    const int b0 = k0 >> 5;
    const int nb_sub = k_len >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb_tot;
    const uint4* qs_all = reinterpret_cast<const uint4*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 16);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb_sub; b += 32) {
        const size_t bi = (size_t)n * (size_t)nb_tot + (size_t)(b0 + b);
        const uint4 q4 = __ldg(qs_all + bi);
        const float dw = __half2float(__ldg(d_all + bi));
        const int lo0 = (int)(q4.x & 0x0f0f0f0fu);
        const int hi0 = (int)((q4.x >> 4) & 0x0f0f0f0fu);
        const int lo1 = (int)(q4.y & 0x0f0f0f0fu);
        const int hi1 = (int)((q4.y >> 4) & 0x0f0f0f0fu);
        const int lo2 = (int)(q4.z & 0x0f0f0f0fu);
        const int hi2 = (int)((q4.z >> 4) & 0x0f0f0f0fu);
        const int lo3 = (int)(q4.w & 0x0f0f0f0fu);
        const int hi3 = (int)((q4.w >> 4) & 0x0f0f0f0fu);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb_sub + (size_t)b;
            const float2 ds = __ldg(&yb->ds);
            const int2* qp = reinterpret_cast<const int2*>(yb->qs);
            const int2 x0 = __ldg(qp + 0);
            const int2 x1 = __ldg(qp + 1);
            const int2 x2 = __ldg(qp + 2);
            const int2 x3 = __ldg(qp + 3);
            int dp = __dp4a(lo0, x0.x, 0);
            dp = __dp4a(lo1, x0.y, dp);
            dp = __dp4a(lo2, x1.x, dp);
            dp = __dp4a(lo3, x1.y, dp);
            dp = __dp4a(hi0, x2.x, dp);
            dp = __dp4a(hi1, x2.y, dp);
            dp = __dp4a(hi2, x3.x, dp);
            dp = __dp4a(hi3, x3.y, dp);
            acc[m] = fmaf(dw, fmaf(ds.x, (float)dp, -8.0f * ds.y), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_q8_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const int nb_tot = K_total >> 5;
    const int b0 = k0 >> 5;
    const int nb_sub = k_len >> 5;
    const size_t total_blks = (size_t)N * (size_t)nb_tot;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb_sub; b += 4) {
        const size_t bi = (size_t)n * (size_t)nb_tot + (size_t)(b0 + b);
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb_sub + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_fc_part_f32_impl(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t)n * (size_t)K_total + (size_t)k0;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane; k < k_len; k += 32) {
        const float wv = __ldg(wr + k);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc[m] = fmaf(wv, __ldg(X + (size_t)m * k_len + k), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (add_flag) Y[(size_t)m * N + n] += v;
            else Y[(size_t)m * N + n] = v;
        }
    }
}

template<int MT>
__device__ __forceinline__ void dflash2_head_subset_q8_0_soa_impl(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int w_row, int out_idx, int n_sub, int vocab_full, int K
) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const size_t total_blks = (size_t)vocab_full * (size_t)nb;
    const int8_t* qs_all = reinterpret_cast<const int8_t*>(W);
    const __half* d_all = reinterpret_cast<const __half*>(W + total_blks * 32);
    const block_q8_1_qw* xb = reinterpret_cast<const block_q8_1_qw*>(X_q8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int grp = lane >> 3;
    const int sub = lane & 7;
    for (int b = grp; b < nb; b += 4) {
        const size_t bi = (size_t)w_row * (size_t)nb + (size_t)b;
        const float dw = __half2float(__ldg(d_all + bi));
        const int w4 = __ldg(reinterpret_cast<const int*>(qs_all + bi * 32) + sub);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_qw* yb = xb + (size_t)m * (size_t)nb + (size_t)b;
            const int q4 = __ldg(reinterpret_cast<const int*>(yb->qs) + sub);
            acc[m] = fmaf(dw * __ldg(&yb->ds.x), (float)__dp4a(w4, q4, 0), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * n_sub + out_idx] = v;
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_dflash2_gemv_q4_0_soa_q8_1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    DISPATCH_MT(dflash2_gemv_q4_0_soa_impl, W, X_q8, Y, n, N, K);
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_q4_0_soa(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const int nb_sub = k_len >> 5;
    const uint8_t* x_sub = X_q8 + (size_t)m0 * (size_t)nb_sub * sizeof(block_q8_1_qw);
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_q4_0_soa_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_q4_0_soa_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_q4_0_soa_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_q4_0_soa_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_q4_0_soa_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_q4_0_soa_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_q4_0_soa_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_q4_0_soa_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_q8_0_soa(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const int nb_sub = k_len >> 5;
    const uint8_t* x_sub = X_q8 + (size_t)m0 * (size_t)nb_sub * sizeof(block_q8_1_qw);
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_q8_0_soa_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_q8_0_soa_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_q8_0_soa_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_q8_0_soa_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_q8_0_soa_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_q8_0_soa_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_q8_0_soa_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_q8_0_soa_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_fc_part_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K_total, int k0, int k_len, int add_flag
) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int cur_m = min(8, M - m0);
    const float* x_sub = X + (size_t)m0 * (size_t)k_len;
    float* y_sub = Y + (size_t)m0 * (size_t)N;
    switch (cur_m) {
        case 1: dflash2_fc_part_f32_impl<1>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 2: dflash2_fc_part_f32_impl<2>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 3: dflash2_fc_part_f32_impl<3>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 4: dflash2_fc_part_f32_impl<4>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 5: dflash2_fc_part_f32_impl<5>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 6: dflash2_fc_part_f32_impl<6>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 7: dflash2_fc_part_f32_impl<7>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        case 8: dflash2_fc_part_f32_impl<8>(W, x_sub, y_sub, n, N, K_total, k0, k_len, add_flag); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_rmsnorm_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int M, int dim, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = X + (size_t)row * dim;
    float* yr = Y_f32 + (size_t)row * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) s_w[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    const int nb = dim >> 5;
    block_q8_1_qw* qb_base = (Y_q8 != nullptr) ? (reinterpret_cast<block_q8_1_qw*>(Y_q8) + (size_t)row * nb) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int col = b * 32 + lane;
        const float v = __ldg(xr + col) * inv * __ldg(W + col);
        yr[col] = v;
        if (qb_base != nullptr) {
            const float amax = warp_reduce_max(fabsf(v));
            const float dq = amax / 127.0f;
            const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(v * id)));
            const float sq = warp_reduce_sum((float)q);
            block_q8_1_qw* out = qb_base + b;
            out->qs[lane] = (int8_t)q;
            if (lane == 0) out->ds = make_float2(dq, dq * sq);
        }
    }
}

__global__ void __launch_bounds__(32, 16) k_dflash2_conv_prep_q8_1(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8,
    int B, int hidden, int ks, int gs
) {
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int nb = hidden >> 5;
    if (blk >= nb || t >= B) return;
    const int lane = threadIdx.x;
    const int col = blk * 32 + lane;
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups);
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base_k + (size_t)o * hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * hidden + col), acc);
        }
    }
    if (Y_f32 != nullptr) Y_f32[(size_t)t * hidden + col] = acc;
    if (Y_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(acc));
        const float dq = amax / 127.0f;
        const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(acc * id)));
        const float sq = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(Y_q8) + (size_t)t * nb + blk;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(dq, dq * sq);
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_conv_finish_add(
    const float* __restrict__ X,
    const float* __restrict__ dyn_all,
    const float* __restrict__ base_k,
    float* __restrict__ H_inout,
    int B, int hidden, int ks, int gs
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (col >= hidden || t >= B) return;
    const int groups = hidden / gs;
    const int g = col / gs;
    const float* dyn_t = dyn_all + (size_t)t * (size_t)(2 * ks * groups) + (size_t)(ks * groups);
    const float* base1 = base_k + (size_t)ks * hidden;
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (o <= t) {
            const float w = __ldg(base1 + (size_t)o * hidden + col) + __ldg(dyn_t + o * groups + g);
            acc = fmaf(w, __ldg(X + (size_t)(t - o) * hidden + col), acc);
        }
    }
    H_inout[(size_t)t * hidden + col] += acc;
}

__global__ void __launch_bounds__(128, 8) k_dflash2_ctx_kv_write_f16(
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    const float* __restrict__ k_norm,
    const int* __restrict__ positions,
    int pos0,
    __half* __restrict__ ring_k_l,
    __half* __restrict__ ring_v_l,
    int M, int nkv, int hd, int ring_slots, float eps, float rope_theta
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nkv || t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const int pos = (positions != nullptr) ? __ldg(positions + t) : (pos0 + t);
    const int slot = pos % ring_slots;
    const size_t src_off = ((size_t)t * nkv + (size_t)h) * (size_t)hd;
    const size_t dst_off = ((size_t)slot * nkv + (size_t)h) * (size_t)hd;

    __shared__ float s_x[128];
    __shared__ float s_w[4];
    float kv = (tid < hd) ? __ldg(K_raw + src_off + tid) : 0.0f;
    float ss = warp_reduce_sum(kv * kv);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_w[0] = rsqrtf(sum / (float)hd + eps);
    }
    __syncthreads();
    if (tid < hd) {
        s_x[tid] = kv * s_w[0] * __ldg(k_norm + tid);
        ring_v_l[dst_off + tid] = __float2half_rn(__ldg(V_raw + src_off + tid));
    }
    __syncthreads();
    if (tid < half) {
        float c, s;
        qwen4_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        ring_k_l[dst_off + tid] = __float2half_rn(x0 * c - x1 * s);
        ring_k_l[dst_off + tid + half] = __float2half_rn(x1 * c + x0 * s);
    }
}

__global__ void __launch_bounds__(128, 8) k_dflash2_qk_norm_rope(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const Dflash2StepParams* __restrict__ params,
    int B, int nh, int nkv, int hd, float eps, float rope_theta
) {
    const int hi = blockIdx.x;
    const int t = blockIdx.y;
    if (hi >= nh + nkv || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = hd >> 1;
    const bool is_q = (hi < nh);
    float* vec = is_q
        ? (Q + ((size_t)t * nh + (size_t)hi) * (size_t)hd)
        : (K + ((size_t)t * nkv + (size_t)(hi - nh)) * (size_t)hd);
    const float* nw = is_q ? q_norm : k_norm;
    const int pos = __ldg(&params->start_pos) + t;

    __shared__ float s_x[128];
    __shared__ float s_w[4];
    float v = (tid < hd) ? vec[tid] : 0.0f;
    float ss = warp_reduce_sum(v * v);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 4) ? s_w[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_w[0] = rsqrtf(sum / (float)hd + eps);
    }
    __syncthreads();
    if (tid < hd) s_x[tid] = v * s_w[0] * __ldg(nw + tid);
    __syncthreads();
    if (tid < half) {
        float c, s;
        qwen4_rope_cs(pos, tid, hd, rope_theta, c, s);
        const float x0 = s_x[tid];
        const float x1 = s_x[tid + half];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + half] = x1 * c + x0 * s;
    }
}

__global__ void __launch_bounds__(128, 4) k_dflash2_sw_gqa_attn(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const __half* __restrict__ ring_k_l,
    const __half* __restrict__ ring_v_l,
    const Dflash2StepParams* __restrict__ params,
    float* __restrict__ out,
    int B, int nh, int nkv, int hd, int ring_slots, int window
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nh || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = nh / nkv;
    const int kvh = h / rep;
    const int start_pos = __ldg(&params->start_pos);
    const int c_lo = __ldg(&params->c_lo);
    const int c_len = __ldg(&params->c_len);
    const int qp_t = start_pos + t;
    const int total_k = c_len + B;
    const float scale = rsqrtf((float)hd);

    const float* q_ptr = Q + ((size_t)t * nh + (size_t)h) * (size_t)hd;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = (d0 < hd) ? __ldg(q_ptr + d0) : 0.0f;
    const float q1 = (d1 < hd) ? __ldg(q_ptr + d1) : 0.0f;
    const float q2 = (d2 < hd) ? __ldg(q_ptr + d2) : 0.0f;
    const float q3 = (d3 < hd) ? __ldg(q_ptr + d3) : 0.0f;

    float m_w = __int_as_float(0xff800000u);
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int causal = __ldg(&params->pad[1]);
    for (int ki = warp; ki < total_k; ki += 4) {
        const int kp = (ki < c_len) ? (c_lo + ki) : (start_pos + (ki - c_len));
        if (causal != 0 && kp > qp_t) continue;
        const int diff = (qp_t >= kp) ? (qp_t - kp) : (kp - qp_t);
        if (diff >= window) continue;

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ki < c_len) {
            const int slot = kp % ring_slots;
            const size_t kv_off = ((size_t)slot * nkv + (size_t)kvh) * (size_t)hd;
            const __half* kr = ring_k_l + kv_off;
            const __half* vr = ring_v_l + kv_off;
            if (d0 < hd) { k0 = __half2float(__ldg(kr + d0)); v0 = __half2float(__ldg(vr + d0)); }
            if (d1 < hd) { k1 = __half2float(__ldg(kr + d1)); v1 = __half2float(__ldg(vr + d1)); }
            if (d2 < hd) { k2 = __half2float(__ldg(kr + d2)); v2 = __half2float(__ldg(vr + d2)); }
            if (d3 < hd) { k3 = __half2float(__ldg(kr + d3)); v3 = __half2float(__ldg(vr + d3)); }
        } else {
            const int bt = ki - c_len;
            const size_t kv_off = ((size_t)bt * nkv + (size_t)kvh) * (size_t)hd;
            const float* kb = K_blk + kv_off;
            const float* vb = V_blk + kv_off;
            if (d0 < hd) { k0 = __ldg(kb + d0); v0 = __ldg(vb + d0); }
            if (d1 < hd) { k1 = __ldg(kb + d1); v1 = __ldg(vb + d1); }
            if (d2 < hd) { k2 = __ldg(kb + d2); v2 = __ldg(vb + d2); }
            if (d3 < hd) { k3 = __ldg(kb + d3); v3 = __ldg(vb + d3); }
        }

        const float dot = __shfl_sync(0xffffffffu, warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))), 0) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        o2 = fmaf(o2, alpha, p * v2);
        o3 = fmaf(o3, alpha, p * v3);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    if (d0 < hd) s_o[warp][d0] = o0;
    if (d1 < hd) s_o[warp][d1] = o1;
    if (d2 < hd) s_o[warp][d2] = o2;
    if (d3 < hd) s_o[warp][d3] = o3;
    __syncthreads();

    if (tid < hd) {
        float m_all = __int_as_float(0xff800000u);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float c = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], c, l_all);
                acc = fmaf(s_o[w][tid], c, acc);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        out[((size_t)t * nh + (size_t)h) * (size_t)hd + tid] = acc * inv;
    }
}

__global__ void __launch_bounds__(128, 4) k_dflash2_sw_gqa_attn_indexed(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const uint64_t* __restrict__ ring_k_ptrs,
    const uint64_t* __restrict__ ring_v_ptrs,
    const Dflash2StepParams* __restrict__ params,
    float* __restrict__ out,
    int B, int nh, int nkv, int hd, int ring_slots, int window
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= nh || t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = nh / nkv;
    const int kvh = h / rep;
    const int rslot = __ldg(&params->pad[0]);
    const __half* ring_k_l = reinterpret_cast<const __half*>(__ldg(ring_k_ptrs + rslot));
    const __half* ring_v_l = reinterpret_cast<const __half*>(__ldg(ring_v_ptrs + rslot));
    const int start_pos = __ldg(&params->start_pos);
    const int c_lo = __ldg(&params->c_lo);
    const int c_len = __ldg(&params->c_len);
    const int qp_t = start_pos + t;
    const int total_k = c_len + B;
    const float scale = rsqrtf((float)hd);

    const float* q_ptr = Q + ((size_t)t * nh + (size_t)h) * (size_t)hd;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = (d0 < hd) ? __ldg(q_ptr + d0) : 0.0f;
    const float q1 = (d1 < hd) ? __ldg(q_ptr + d1) : 0.0f;
    const float q2 = (d2 < hd) ? __ldg(q_ptr + d2) : 0.0f;
    const float q3 = (d3 < hd) ? __ldg(q_ptr + d3) : 0.0f;

    float m_w = __int_as_float(0xff800000u);
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int causal = __ldg(&params->pad[1]);
    for (int ki = warp; ki < total_k; ki += 4) {
        const int kp = (ki < c_len) ? (c_lo + ki) : (start_pos + (ki - c_len));
        if (causal != 0 && kp > qp_t) continue;
        const int diff = (qp_t >= kp) ? (qp_t - kp) : (kp - qp_t);
        if (diff >= window) continue;

        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (ki < c_len) {
            const int slot = kp % ring_slots;
            const size_t kv_off = ((size_t)slot * nkv + (size_t)kvh) * (size_t)hd;
            const __half* kr = ring_k_l + kv_off;
            const __half* vr = ring_v_l + kv_off;
            if (d0 < hd) { k0 = __half2float(__ldg(kr + d0)); v0 = __half2float(__ldg(vr + d0)); }
            if (d1 < hd) { k1 = __half2float(__ldg(kr + d1)); v1 = __half2float(__ldg(vr + d1)); }
            if (d2 < hd) { k2 = __half2float(__ldg(kr + d2)); v2 = __half2float(__ldg(vr + d2)); }
            if (d3 < hd) { k3 = __half2float(__ldg(kr + d3)); v3 = __half2float(__ldg(vr + d3)); }
        } else {
            const int bt = ki - c_len;
            const size_t kv_off = ((size_t)bt * nkv + (size_t)kvh) * (size_t)hd;
            const float* kb = K_blk + kv_off;
            const float* vb = V_blk + kv_off;
            if (d0 < hd) { k0 = __ldg(kb + d0); v0 = __ldg(vb + d0); }
            if (d1 < hd) { k1 = __ldg(kb + d1); v1 = __ldg(vb + d1); }
            if (d2 < hd) { k2 = __ldg(kb + d2); v2 = __ldg(vb + d2); }
            if (d3 < hd) { k3 = __ldg(kb + d3); v3 = __ldg(vb + d3); }
        }

        const float dot = __shfl_sync(0xffffffffu, warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))), 0) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        o2 = fmaf(o2, alpha, p * v2);
        o3 = fmaf(o3, alpha, p * v3);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    if (d0 < hd) s_o[warp][d0] = o0;
    if (d1 < hd) s_o[warp][d1] = o1;
    if (d2 < hd) s_o[warp][d2] = o2;
    if (d3 < hd) s_o[warp][d3] = o3;
    __syncthreads();

    if (tid < hd) {
        float m_all = __int_as_float(0xff800000u);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float c = expf(s_m[w] - m_all);
                l_all = fmaf(s_l[w], c, l_all);
                acc = fmaf(s_o[w][tid], c, acc);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        out[((size_t)t * nh + (size_t)h) * (size_t)hd + tid] = acc * inv;
    }
}

__global__ void __launch_bounds__(128, 8) k_dflash2_pack_log_q8_0(
    const float* __restrict__ H_f32,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_d,
    int M, int hidden
) {
    const int nb = hidden >> 5;
    const int gblk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gblk >= M * nb) return;
    const int lane = threadIdx.x & 31;
    const float v = __ldg(H_f32 + (size_t)gblk * 32 + lane);
    const float amax = warp_reduce_max(fabsf(v));
    const float dq = amax / 127.0f;
    const float id = (dq > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    out_q[(size_t)gblk * 32 + lane] = (int8_t)q;
    if (lane == 0) out_d[gblk] = dq;
}

__global__ void __launch_bounds__(128, 8) k_dflash2_unpack_log_q8_0(
    const int8_t* __restrict__ in_q,
    const float* __restrict__ in_d,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8_1,
    int M, int hidden
) {
    const int nb = hidden >> 5;
    const int gblk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gblk >= M * nb) return;
    const int lane = threadIdx.x & 31;
    const int8_t q = __ldg(in_q + (size_t)gblk * 32 + lane);
    const float dq = __ldg(in_d + gblk);
    if (out_f32 != nullptr) out_f32[(size_t)gblk * 32 + lane] = dq * (float)q;
    if (out_q8_1 != nullptr) {
        const float sq = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8_1) + gblk;
        out->qs[lane] = q;
        if (lane == 0) out->ds = make_float2(dq, dq * sq);
    }
}

__global__ void k_dflash2_head_subset_f32(
    const float* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_f32_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_f16(
    const __half* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_f16_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_bf16(
    const uint16_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const float* __restrict__ X, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(gemv_bf16_impl, W + (size_t)w_row * K, X, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q8_0(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 34;
    DISPATCH_MT(gemv_q8_0_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q8_0_soa(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int vocab_full, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    DISPATCH_MT(dflash2_head_subset_q8_0_soa_impl, W, X_q8, Y, w_row, idx, n_sub, vocab_full, K);
}

__global__ void k_dflash2_head_subset_q4_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 144;
    DISPATCH_MT(gemv_q4_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q5_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 176;
    DISPATCH_MT(gemv_q5_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_q6_k(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 210;
    DISPATCH_MT(gemv_q6_k_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_iq4_nl(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 5) * 18;
    DISPATCH_MT(gemv_iq4_nl_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void k_dflash2_head_subset_iq4_xs(
    const uint8_t* __restrict__ W, const int* __restrict__ vocab_ids,
    const uint8_t* __restrict__ X_q8, float* __restrict__ Y, int M, int n_sub, int K
) {
    const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_sub) return;
    const int w_row = __ldg(vocab_ids + idx);
    if (w_row < 0) {
        if ((threadIdx.x & 31) == 0) {
            for (int m = 0; m < M; ++m) Y[(size_t)m * n_sub + idx] = __int_as_float(0xff800000u);
        }
        return;
    }
    const size_t row_bytes = (size_t)(K >> 8) * 136;
    DISPATCH_MT(gemv_iq4_xs_q8_1_impl, W + (size_t)w_row * row_bytes, X_q8, Y + idx, 0, n_sub, K);
}

__global__ void __launch_bounds__(256, 4) k_dflash2_topk_s1(
    const float* __restrict__ logits,
    const int* __restrict__ vocab_ids,
    int* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int n_rows, int n_vocab, int k_sel
) {
    const int part = blockIdx.x;
    const int row = blockIdx.y;
    const int n_parts = gridDim.x;
    if (row >= n_rows || part >= n_parts) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    __shared__ float s_top_v[32];
    __shared__ int s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    if (tid < k_sel) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int chunk_sz = (n_vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(n_vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)n_vocab;

    for (int base = c0; base < c1; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_tok = (vocab_ids != nullptr) ? __ldg(vocab_ids + pos) : pos;
            if (my_tok >= 0) {
                my_v = __ldg(row_l + pos);
                active = dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
            }
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wv[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
        }
    }

    if (tid < k_sel) {
        const size_t out_off = ((size_t)row * (size_t)n_parts + (size_t)part) * (size_t)k_sel + (size_t)tid;
        part_ids[out_off] = s_top_i[tid];
        part_vals[out_off] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_dflash2_topk_s2(
    const int* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_rows, int n_parts, int k_sel
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    __shared__ float s_top_v[32];
    __shared__ int s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    if (tid < k_sel) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * k_sel;
    const int* row_ids = part_ids + (size_t)row * (size_t)total;
    const float* row_vals = part_vals + (size_t)row * (size_t)total;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            my_tok = __ldg(row_ids + pos);
            if (my_tok != 0x7fffffff) {
                my_v = __ldg(row_vals + pos);
                active = dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1]);
            }
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wv[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                    int ins = k_sel - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[k_sel - 1], s_top_i[k_sel - 1])) {
                active = false;
            }
        }
    }

    if (tid < k_sel) {
        out_ids[(size_t)row * (size_t)k_sel + tid] = s_top_i[tid];
        out_vals[(size_t)row * (size_t)k_sel + tid] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_select_path(
    const Dflash2StepParams* __restrict__ params,
    const uint8_t* __restrict__ pred_cb,
    const uint8_t* __restrict__ succ_cb,
    const float* __restrict__ sel_hp,
    const int* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    int* __restrict__ out_path,
    int* __restrict__ out_top1,
    float* __restrict__ out_probs,
    int draft_rows, int rank, int k_sel, int cb_dtype
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_qsel[512];
    __shared__ float s_scores[32];
    __shared__ int s_pred;
    if (tid == 0) s_pred = __ldg(&params->anchor_tok);
    __syncthreads();

    for (int i = 0; i < draft_rows; ++i) {
        const int pred = s_pred;
        const float* hp_i = sel_hp + (size_t)i * (size_t)rank;
        for (int c = tid; c < rank; c += 256) {
            s_qsel[c] = dflash2_read_cb_elem(pred_cb, pred, c, rank, cb_dtype) * __ldg(hp_i + c);
        }
        __syncthreads();

        for (int j = warp; j < k_sel; j += 8) {
            const int sr = __ldg(top_ids + (size_t)i * (size_t)k_sel + j);
            float dot = 0.0f;
            for (int c = lane; c < rank; c += 32) {
                dot = fmaf(dflash2_read_cb_elem(succ_cb, sr, c, rank, cb_dtype), s_qsel[c], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[j] = __ldg(top_vals + (size_t)i * (size_t)k_sel + j) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_s = __int_as_float(0xff800000u);
            for (int j = 0; j < k_sel; ++j) {
                const float sc = s_scores[j];
                if (sc > best_s) {
                    best_s = sc;
                    best_j = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < k_sel; ++j) {
                z += expf(s_scores[j] - best_s);
            }
            const int chosen = top_ids[(size_t)i * (size_t)k_sel + best_j];
            out_path[i] = chosen;
            out_top1[i] = top_ids[(size_t)i * (size_t)k_sel];
            out_probs[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

}

struct __align__(16) BatchSegDesc {
    int slot_id;
    int row_off;
    int row_len;
    int start_pos;
    int write_back;
    int pad0;
    int pad1;
    int pad2;
};

struct __align__(16) BatchStepDesc {
    int tok_ids[8];
    int row_pos[8];
    int row_slot[8];
    int row_seg[8];
    float inv_temps[8];
    int n_rows;
    int n_segs;
    int top_k_req;
    int pad0;
    BatchSegDesc segs[8];
};

struct __align__(16) GdnCommitLayerDesc {
    uint64_t qkv_in_ptr;
    uint64_t conv_w_ptr;
    uint64_t conv_state_ptr;
    uint64_t beta_raw_ptr;
    uint64_t alpha_raw_ptr;
    uint64_t dt_bias_ptr;
    uint64_t ssm_a_ptr;
    uint64_t s_state_ptr;
};

struct __align__(16) PleCommitLayerDesc {
    uint64_t normed_ptr;
    uint64_t hist_state_ptr;
};

struct __align__(16) QsaCommitLayerDesc {
    uint64_t k_idx_raw_ptr;
    uint64_t k_raw_ring_ptr;
};

struct __align__(16) CompactLogitsWire {
    float max_logit;
    int count;
    double sum_exp_all;
    int ids[64];
    float vals[64];
};

__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_or_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int block_excl_scan_256(int val, int* s_warp, int& total_out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int x = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += up;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, ws, d);
            if (lane >= d) ws += up;
        }
        if (lane < 8) s_warp[lane] = ws;
    }
    __syncthreads();
    total_out = s_warp[7];
    const int w_off = (warp > 0) ? s_warp[warp - 1] : 0;
    return w_off + x - val;
}

__device__ __forceinline__ uint32_t topk_order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t topk_block_key(float s, int b) {
    return ((uint64_t)topk_order_bits(s) << 32) | (uint32_t)(0xffffffffu - (uint32_t)b);
}

__device__ __forceinline__ int topk_key_id(uint64_t k) {
    return (int)(0xffffffffu - (uint32_t)k);
}

struct TopkPartStorage {
    union {
        int hist[4][256];
        uint32_t diff[16];
        int warp_scan[8];
        uint64_t ties[256];
    } u;
    uint64_t prefix;
    uint64_t anchor;
    uint64_t mask;
    int shift;
    int remaining;
    int selected_count;
};

template<int Items, class Store>
__device__ void select_topk_radix_sm75(
    uint64_t (&keys)[Items], int count, int K, TopkPartStorage& s, Store store
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (count <= K) {
        int kept = 0;
        #pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull) ? 1 : 0;
        int tot = 0;
        int rank = block_excl_scan_256(kept, s.u.warp_scan, tot);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (keys[j] != 0ull) store(rank++, keys[j]);
        }
        return;
    }
    if (tid == 0) s.anchor = 0ull;
    __syncthreads();
    uint64_t mine = 0ull;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (mine == 0ull && keys[j] != 0ull) mine = keys[j];
    }
    if (mine != 0ull) atomicMax((unsigned long long*)&s.anchor, (unsigned long long)mine);
    __syncthreads();
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0ull;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) difference |= (keys[j] ^ anchor);
    }
    const uint32_t lo_w = warp_reduce_or_u32((uint32_t)difference);
    const uint32_t hi_w = warp_reduce_or_u32((uint32_t)(difference >> 32));
    if (lane == 0) {
        s.u.diff[warp] = lo_w;
        s.u.diff[8 + warp] = hi_w;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = warp_reduce_or_u32((lane < 8) ? s.u.diff[lane] : 0u);
        const uint32_t hi = warp_reduce_or_u32((lane < 8) ? s.u.diff[8 + lane] : 0u);
        if (lane == 0) {
            const int msb = (hi != 0u) ? (63 - __clz((int)hi)) : ((lo != 0u) ? (31 - __clz((int)lo)) : 0);
            s.shift = (msb / 8) * 8;
            s.mask = (s.shift >= 56) ? 0ull : (~0ull << (s.shift + 8));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= 8) {
        for (int i = tid; i < 1024; i += 256) {
            s.u.hist[i >> 8][i & 255] = 0;
        }
        __syncthreads();
        const uint64_t mask = s.mask;
        const uint64_t prefix = s.prefix;
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key != 0ull && (key & mask) == prefix) {
                atomicAdd(&s.u.hist[warp & 3][(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        const int h_cnt = s.u.hist[0][tid] + s.u.hist[1][tid] + s.u.hist[2][tid] + s.u.hist[3][tid];
        __syncthreads();
        int total_c = 0;
        const int below = block_excl_scan_256(h_cnt, s.u.warp_scan, total_c);
        const int above = total_c - below - h_cnt;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + h_cnt >= remaining) {
            s.prefix |= ((uint64_t)tid << shift);
            s.mask |= (255ull << shift);
            s.remaining = remaining - above;
            s.selected_count = h_cnt;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull && keys[j] >= threshold) ++kept;
    }
    int tot = 0;
    int rank = block_excl_scan_256(kept, s.u.warp_scan, tot);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull && keys[j] >= threshold) store(rank++, keys[j]);
    }
}

template<int Items, class Store>
__device__ void select_topk_fast_sm75(
    uint64_t (&keys)[Items], int count, int K, TopkPartStorage& s, Store store
) {
    if (count <= K) {
        select_topk_radix_sm75(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t highest = 0u;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t sc = (uint32_t)(keys[j] >> 32);
        if (sc > highest) highest = sc;
    }
    highest = warp_reduce_max_u32(highest);
    if (lane == 0) s.u.diff[warp] = highest;
    __syncthreads();
    if (warp == 0) {
        const uint32_t h_all = warp_reduce_max_u32((lane < 8) ? s.u.diff[lane] : 0u);
        if (lane == 0) {
            s.anchor = (h_all > (4u << 23)) ? (uint64_t)(h_all - (4u << 23)) : 0ull;
        }
    }
    __syncthreads();
    const uint32_t base = (uint32_t)s.anchor;
    for (int i = tid; i < 1024; i += 256) {
        s.u.hist[i >> 8][i & 255] = 0;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) {
            const uint32_t sc = (uint32_t)(keys[j] >> 32);
            const uint32_t clamped = (sc > base) ? (sc - base) : 0u;
            const uint32_t bin = min(255u, clamped >> 17);
            atomicAdd(&s.u.hist[warp & 3][bin], 1);
        }
    }
    __syncthreads();
    const int h_cnt = s.u.hist[0][tid] + s.u.hist[1][tid] + s.u.hist[2][tid] + s.u.hist[3][tid];
    __syncthreads();
    int total_c = 0;
    const int below = block_excl_scan_256(h_cnt, s.u.warp_scan, total_c);
    const int above = total_c - below - h_cnt;
    __syncthreads();
    if (above < K && above + h_cnt >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = h_cnt;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t)s.shift;
    const int boundary = s.selected_count;
    const int keep = s.remaining;
    __syncthreads();
    if (boundary > 256 && keep != boundary) {
        select_topk_radix_sm75(keys, count, K, s, store);
        return;
    }
    uint32_t in_mask = 0u;
    uint32_t eq_mask = 0u;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ull) {
            const uint32_t sc = (uint32_t)(keys[j] >> 32);
            const uint32_t clamped = (sc > base) ? (sc - base) : 0u;
            const uint32_t bin = min(255u, clamped >> 17);
            if (bin > cutoff || (keep == boundary && bin == cutoff)) in_mask |= (1u << j);
            if (bin == cutoff && keep != boundary) eq_mask |= (1u << j);
        }
    }
    int tot_packed = 0;
    const int rank = block_excl_scan_256((__popc(in_mask) << 16) + __popc(eq_mask), s.u.warp_scan, tot_packed);
    __syncthreads();
    int i_out = rank >> 16;
    int t_out = rank & 65535;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_mask & (1u << j)) store(i_out++, keys[j]);
        if (eq_mask & (1u << j)) s.u.ties[t_out++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = s.u.ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) {
            if (s.u.ties[p] > key) ++better;
        }
        if (better < keep) store(K - keep + better, key);
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 4) k_ple_dilated_conv_add_segs(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ slot_hist_ptrs,
    const uint64_t* __restrict__ slot_replay_ptrs,
    float* __restrict__ res_hc,
    const BatchStepDesc* __restrict__ desc,
    int ch_total
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_total) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    float* hist_state = reinterpret_cast<float*>(__ldg(slot_hist_ptrs + slot_id));
    float* replay_dst = (write_back == 0 && slot_replay_ptrs != nullptr)
        ? reinterpret_cast<float*>(__ldg(slot_replay_ptrs + slot_id))
        : nullptr;

    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];

    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        h[k] = __ldg(hist_state + (size_t)k * ch_total + ch);
    }

    for (int t = 0; t < row_len; ++t) {
        const size_t off = (size_t)(row_off + t) * ch_total + ch;
        const float cur = normed[off];
        if (replay_dst != nullptr) {
            replay_dst[(size_t)t * ch_total + ch] = cur;
        }
        const float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        res_hc[off] += gated[off] + siluf_fast(conv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = cur;
    }

    if (write_back != 0) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            hist_state[(size_t)k * ch_total + ch] = h[k];
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_gdn_conv1d_silu_segs(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ slot_conv_ptrs,
    const uint64_t* __restrict__ slot_replay_qkv_ptrs,
    float* __restrict__ qkv_out,
    const BatchStepDesc* __restrict__ desc,
    int conv_ch
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    float* conv_state = reinterpret_cast<float*>(__ldg(slot_conv_ptrs + slot_id));
    float* replay_dst = (write_back == 0 && slot_replay_qkv_ptrs != nullptr)
        ? reinterpret_cast<float*>(__ldg(slot_replay_qkv_ptrs + slot_id))
        : nullptr;

    const float w0 = conv_w[(size_t)ch * 4 + 0];
    const float w1 = conv_w[(size_t)ch * 4 + 1];
    const float w2 = conv_w[(size_t)ch * 4 + 2];
    const float w3 = conv_w[(size_t)ch * 4 + 3];
    float s0 = __ldg(conv_state + (size_t)0 * conv_ch + ch);
    float s1 = __ldg(conv_state + (size_t)1 * conv_ch + ch);
    float s2 = __ldg(conv_state + (size_t)2 * conv_ch + ch);

    for (int t = 0; t < row_len; ++t) {
        const size_t off = (size_t)(row_off + t) * conv_ch + ch;
        const float x = qkv_in[off];
        if (replay_dst != nullptr) {
            replay_dst[(size_t)t * conv_ch + ch] = x;
        }
        const float c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[off] = siluf_fast(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    if (write_back != 0) {
        conv_state[(size_t)0 * conv_ch + ch] = s0;
        conv_state[(size_t)1 * conv_ch + ch] = s1;
        conv_state[(size_t)2 * conv_ch + ch] = s2;
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_save_gates_segs(
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const uint64_t* __restrict__ slot_replay_beta_ptrs,
    const uint64_t* __restrict__ slot_replay_alpha_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int H_v
) {
    const int seg_i = blockIdx.x;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    if (__ldg(&desc->segs[seg_i].write_back) != 0) return;
    const int hv = threadIdx.x;
    if (hv >= H_v) return;
    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    float* b_dst = reinterpret_cast<float*>(__ldg(slot_replay_beta_ptrs + slot_id));
    float* a_dst = reinterpret_cast<float*>(__ldg(slot_replay_alpha_ptrs + slot_id));
    if (b_dst == nullptr || a_dst == nullptr) return;
    for (int t = 0; t < row_len; ++t) {
        b_dst[(size_t)t * H_v + hv] = beta_raw[(size_t)(row_off + t) * H_v + hv];
        a_dst[(size_t)t * H_v + hv] = alpha_raw[(size_t)(row_off + t) * H_v + hv];
    }
}

__global__ void __launch_bounds__(256, 4) k_save_res_hc_segs(
    const float* __restrict__ res_hc,
    const uint64_t* __restrict__ slot_res_hc_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int hc_dim
) {
    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    if (__ldg(&desc->segs[seg_i].write_back) != 0) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    float* dst = reinterpret_cast<float*>(__ldg(slot_res_hc_ptrs + slot_id));
    if (dst == nullptr) return;
    for (int t = 0; t < row_len; ++t) {
        dst[(size_t)t * hc_dim + j] = res_hc[(size_t)(row_off + t) * hc_dim + j];
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_window_verify_segs(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ beta_arr,
    const float* __restrict__ g_arr,
    const uint64_t* __restrict__ slot_s_ptrs,
    float* __restrict__ o_out,
    const BatchStepDesc* __restrict__ desc,
    int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];

    const int seg_i = blockIdx.y;
    const int n_segs = __ldg(&desc->n_segs);
    if (seg_i >= n_segs) return;
    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const int slot_id = __ldg(&desc->segs[seg_i].slot_id);
    const int row_off = __ldg(&desc->segs[seg_i].row_off);
    const int row_len = __ldg(&desc->segs[seg_i].row_len);
    const int write_back = __ldg(&desc->segs[seg_i].write_back);

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;

    float* S_state = reinterpret_cast<float*>(__ldg(slot_s_ptrs + slot_id));
    float* S_h = S_state + (size_t)hv * 16384;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        s_reg[r] = __ldg(S_h + (size_t)i * 128 + j);
    }

    for (int local_t = 0; local_t < row_len; ++local_t) {
        const int tok_idx = row_off + local_t;
        const float* q_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)hk * 128;
        const float* k_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(H_k + hk) * 128;
        const float* v_ptr = qkv_silu + (size_t)tok_idx * conv_ch + (size_t)(2 * H_k + hv) * 128;

        if (threadIdx.x < 128) {
            s_q[threadIdx.x] = __ldg(q_ptr + threadIdx.x);
            s_k[threadIdx.x] = __ldg(k_ptr + threadIdx.x);
        }
        __syncthreads();

        const float decay = expf(__ldg(g_arr + (size_t)tok_idx * H_v + hv));
        const float beta = __ldg(beta_arr + (size_t)tok_idx * H_v + hv);

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            sk_part = fmaf(sv, s_k[i], sk_part);
        }
        s_red[r_grp][j_loc] = sk_part;
        __syncthreads();

        if (r_grp == 0) {
            float sk = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
            s_red[0][j_loc] = (__ldg(v_ptr + j) - sk) * beta;
        }
        __syncthreads();

        const float delta = s_red[0][j_loc];
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = fmaf(s_k[i], delta, s_reg[r]);
            s_reg[r] = sv;
            o_part = fmaf(sv, s_q[i], o_part);
        }
        s_red[r_grp][j_loc] = o_part;
        __syncthreads();

        if (r_grp == 0) {
            float ov = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) ov += s_red[rg][j_loc];
            o_out[(size_t)tok_idx * (size_t)H_v * 128 + (size_t)hv * 128 + j] = ov * 0.08838834764831845f;
        }
        __syncthreads();
    }

    if (write_back != 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            S_h[(size_t)i * 128 + j] = s_reg[r];
        }
    }
}

__global__ void __launch_bounds__(128, 8) k_gdn_commit_conv_l2_layers(
    const GdnCommitLayerDesc* __restrict__ layers,
    float* __restrict__ beta_all,
    float* __restrict__ g_all,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int n_gdn, int H_k, int H_v, int conv_ch, float eps
) {
    __shared__ float s_w[4];
    const int il = blockIdx.y;
    if (il >= n_gdn) return;
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;

    const GdnCommitLayerDesc ld = layers[il];
    const int item = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_heads_all = 2 * H_k + H_v;

    if (item < n_heads_all) {
        const int ch = item * 128 + tid;
        if (ch >= conv_ch) return;
        float* qkv_io = reinterpret_cast<float*>(ld.qkv_in_ptr);
        const float* conv_w = reinterpret_cast<const float*>(ld.conv_w_ptr);
        float* conv_state = reinterpret_cast<float*>(ld.conv_state_ptr);

        const float w0 = conv_w[(size_t)ch * 4 + 0];
        const float w1 = conv_w[(size_t)ch * 4 + 1];
        const float w2 = conv_w[(size_t)ch * 4 + 2];
        const float w3 = conv_w[(size_t)ch * 4 + 3];
        float s0 = conv_state[(size_t)0 * conv_ch + ch];
        float s1 = conv_state[(size_t)1 * conv_ch + ch];
        float s2 = conv_state[(size_t)2 * conv_ch + ch];

        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int t = 0; t < n_keep; ++t) {
            const size_t off = (size_t)t * conv_ch + ch;
            const float x = qkv_io[off];
            const float v = siluf_fast(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
            s0 = s1;
            s1 = s2;
            s2 = x;
            if (item < 2 * H_k) {
                float ss = warp_reduce_sum(v * v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot + eps);
                }
                __syncthreads();
                qkv_io[off] = v * s_w[0];
                __syncthreads();
            } else {
                qkv_io[off] = v;
            }
        }
        conv_state[(size_t)0 * conv_ch + ch] = s0;
        conv_state[(size_t)1 * conv_ch + ch] = s1;
        conv_state[(size_t)2 * conv_ch + ch] = s2;
    } else if (item == n_heads_all && tid < H_v) {
        const float* br = reinterpret_cast<const float*>(ld.beta_raw_ptr);
        const float* ar = reinterpret_cast<const float*>(ld.alpha_raw_ptr);
        const float* db = reinterpret_cast<const float*>(ld.dt_bias_ptr);
        const float* sa = reinterpret_cast<const float*>(ld.ssm_a_ptr);
        const float dtb = db[tid];
        const float sv_a = sa[tid];
        float* bo = beta_all + (size_t)il * 8 * (size_t)H_v;
        float* go = g_all + (size_t)il * 8 * (size_t)H_v;
        for (int t = 0; t < n_keep; ++t) {
            const size_t off = (size_t)t * H_v + tid;
            bo[off] = sigmoidf_fast(br[off]);
            go[off] = softplusf_exact(ar[off] + dtb) * sv_a;
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_gdn_commit_state_layers(
    const GdnCommitLayerDesc* __restrict__ layers,
    const float* __restrict__ beta_all,
    const float* __restrict__ g_all,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int n_gdn, int H_k, int H_v, int conv_ch, int repeat_mode
) {
    __shared__ float s_k[128];
    __shared__ float s_red[8][32];

    const int il = blockIdx.y;
    if (il >= n_gdn) return;
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;

    const int hv = blockIdx.x >> 2;
    const int tile_v = blockIdx.x & 3;
    if (hv >= H_v) return;

    const GdnCommitLayerDesc ld = layers[il];
    const float* qkv_silu = reinterpret_cast<const float*>(ld.qkv_in_ptr);
    const float* beta_arr = beta_all + (size_t)il * 8 * (size_t)H_v;
    const float* g_arr = g_all + (size_t)il * 8 * (size_t)H_v;
    float* S_h = reinterpret_cast<float*>(ld.s_state_ptr) + (size_t)hv * 16384;

    const int grp = H_v / H_k;
    const int hk = (repeat_mode == 0) ? (hv % H_k) : (hv / grp);
    const int j_loc = threadIdx.x & 31;
    const int r_grp = threadIdx.x >> 5;
    const int j = tile_v * 32 + j_loc;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        s_reg[r] = __ldg(S_h + (size_t)i * 128 + j);
    }

    for (int t = 0; t < n_keep; ++t) {
        const float* k_ptr = qkv_silu + (size_t)t * conv_ch + (size_t)(H_k + hk) * 128;
        const float* v_ptr = qkv_silu + (size_t)t * conv_ch + (size_t)(2 * H_k + hv) * 128;
        if (threadIdx.x < 128) {
            s_k[threadIdx.x] = __ldg(k_ptr + threadIdx.x);
        }
        __syncthreads();

        const float decay = expf(__ldg(g_arr + (size_t)t * H_v + hv));
        const float beta = __ldg(beta_arr + (size_t)t * H_v + hv);

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            sk_part = fmaf(sv, s_k[i], sk_part);
        }
        s_red[r_grp][j_loc] = sk_part;
        __syncthreads();

        if (r_grp == 0) {
            float sk = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 8; ++rg) sk += s_red[rg][j_loc];
            s_red[0][j_loc] = (__ldg(v_ptr + j) - sk) * beta;
        }
        __syncthreads();

        const float delta = s_red[0][j_loc];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r_grp * 16 + r;
            s_reg[r] = fmaf(s_k[i], delta, s_reg[r]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = r_grp * 16 + r;
        S_h[(size_t)i * 128 + j] = s_reg[r];
    }
}

__global__ void __launch_bounds__(256, 4) k_spec_commit_ple_qsa_layers(
    const PleCommitLayerDesc* __restrict__ ple_descs,
    const QsaCommitLayerDesc* __restrict__ qsa_descs,
    const int* __restrict__ d_n_keep,
    int n_keep_fb, int start_pos, int n_ple, int n_qsa, int ch_total
) {
    const int n_keep = (d_n_keep != nullptr) ? __ldg(d_n_keep) : n_keep_fb;
    if (n_keep <= 0 || n_keep > 8) return;
    const int item = blockIdx.y;
    if (item < n_ple) {
        const int ch = blockIdx.x * blockDim.x + threadIdx.x;
        if (ch >= ch_total) return;
        const PleCommitLayerDesc pd = ple_descs[item];
        const float* normed = reinterpret_cast<const float*>(pd.normed_ptr);
        float* hist_state = reinterpret_cast<float*>(pd.hist_state_ptr);
        if (normed == nullptr || hist_state == nullptr) return;
        float h[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) h[k] = hist_state[(size_t)k * ch_total + ch];
        for (int t = 0; t < n_keep; ++t) {
            const float cur = normed[(size_t)t * ch_total + ch];
            #pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
            h[8] = cur;
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) hist_state[(size_t)k * ch_total + ch] = h[k];
    } else if (item < n_ple + n_qsa && blockIdx.x == 0 && threadIdx.x < 128) {
        const int qs = item - n_ple;
        const int tid = threadIdx.x;
        const QsaCommitLayerDesc qd = qsa_descs[qs];
        const float* k_src = reinterpret_cast<const float*>(qd.k_idx_raw_ptr);
        float* k_ring = reinterpret_cast<float*>(qd.k_raw_ring_ptr);
        if (k_src == nullptr || k_ring == nullptr) return;
        for (int t = 0; t < n_keep; ++t) {
            const int slot = (start_pos + t) & 3;
            k_ring[(size_t)slot * 128 + tid] = k_src[(size_t)t * 128 + tid];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_prep_qkv_write_q8_segs(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const uint64_t* __restrict__ slot_vram_kv_ptrs,
    const uint64_t* __restrict__ slot_host_kv_ptrs,
    const uint64_t* __restrict__ slot_page_table_ptrs,
    const BatchStepDesc* __restrict__ desc,
    int M, int H_q, int H_kv, int head_dim, int n_rot, float theta, float eps, int rope_neox, int kv_rot
) {
    __shared__ float s_w[8];
    __shared__ float s_vec[256];
    const int t = blockIdx.y;
    const int item = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = __ldg(&desc->row_pos[t]);
    const int slot_id = __ldg(&desc->row_slot[t]);

    if (item < H_q) {
        const int h = item;
        const float* src = q_full + (size_t)t * (size_t)H_q * (size_t)(2 * head_dim) + (size_t)h * (size_t)(2 * head_dim);
        const float qv = src[tid];
        const float gv = src[head_dim + tid];
        gate_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = gv;
        float ss = warp_reduce_sum(qv * qv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = qv * s_w[0] * q_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = out_v;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            out_v = s_vec[tid];
        }
        q_out[(size_t)t * (size_t)H_q * head_dim + (size_t)h * head_dim + tid] = out_v;
    } else if (item < H_q + H_kv) {
        const int hkv = item - H_q;
        const size_t row_stride = (size_t)H_kv * 2 * 272;
        uint8_t* vram_kv_base = reinterpret_cast<uint8_t*>(__ldg(slot_vram_kv_ptrs + slot_id));
        uint8_t* host_kv_base = reinterpret_cast<uint8_t*>(__ldg(slot_host_kv_ptrs + slot_id));
        const int* page_table = reinterpret_cast<const int*>(__ldg(slot_page_table_ptrs + slot_id));

        const float* ks = k_in + (size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim;
        const float kv = ks[tid];
        float ss = warp_reduce_sum(kv * kv);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[tid] = kv * s_w[0] * k_norm_w[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float k_rot = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                k_rot = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = k_rot;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            k_rot = s_vec[tid];
        }
        float vv = v_in[(size_t)t * (size_t)H_kv * head_dim + (size_t)hkv * head_dim + tid];
        if (kv_rot != 0) {
            __syncthreads();
            s_vec[tid] = vv;
            __syncthreads();
            fwht256_smem(s_vec, tid);
            vv = s_vec[tid];
        }

        const float kamax = warp_reduce_max(fabsf(k_rot));
        const float kd = kamax / 127.0f;
        const float kid = (kd > 0.0f) ? (127.0f / kamax) : 0.0f;
        const int kq = max(-127, min(127, __float2int_rn(k_rot * kid)));
        const __half kdh = __float2half_rn(kd);

        const float vamax = warp_reduce_max(fabsf(vv));
        const float vd = vamax / 127.0f;
        const float vid = (vd > 0.0f) ? (127.0f / vamax) : 0.0f;
        const int vq = max(-127, min(127, __float2int_rn(vv * vid)));
        const __half vdh = __float2half_rn(vd);

        if (host_kv_base != nullptr) {
            uint8_t* hcell = host_kv_base + (size_t)pos * row_stride;
            uint8_t* hkdst = hcell + (size_t)hkv * 272;
            uint8_t* hvdst = hcell + (size_t)(H_kv + hkv) * 272;
            hkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
            hvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
            if (lane == 0) {
                *reinterpret_cast<__half*>(hkdst + warp * 34) = kdh;
                *reinterpret_cast<__half*>(hvdst + warp * 34) = vdh;
            }
        }
        if (vram_kv_base != nullptr) {
            long long vrow = -1;
            if (page_table != nullptr) {
                const int sl = page_table[pos >> 5];
                if (sl >= 0) vrow = ((long long)sl << 5) | (pos & 31);
            } else {
                vrow = (long long)pos;
            }
            if (vrow >= 0) {
                uint8_t* vcell = vram_kv_base + (size_t)vrow * row_stride;
                uint8_t* vkdst = vcell + (size_t)hkv * 272;
                uint8_t* vvdst = vcell + (size_t)(H_kv + hkv) * 272;
                vkdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)kq;
                vvdst[warp * 34 + 2 + lane] = (uint8_t)(int8_t)vq;
                if (lane == 0) {
                    *reinterpret_cast<__half*>(vkdst + warp * 34) = kdh;
                    *reinterpret_cast<__half*>(vvdst + warp * 34) = vdh;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_qsa_idx_prep_q_and_pool_k_segs(
    const float* __restrict__ q_idx_raw,
    const float* __restrict__ k_idx_raw,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    const uint64_t* __restrict__ slot_k_ring_ptrs,
    const uint64_t* __restrict__ slot_k_pool_ptrs,
    const uint64_t* __restrict__ slot_replay_k_ptrs,
    float* __restrict__ q_idx_out,
    const BatchStepDesc* __restrict__ desc,
    int M, int n_rot, float theta, float eps, int rope_neox
) {
    __shared__ float s_w[4];
    __shared__ float s_vec[128];
    __shared__ float s_ring[4][128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y;
    const int item = blockIdx.x;

    if (item < 4) {
        if (t >= M) return;
        const int pos = __ldg(&desc->row_pos[t]);
        const float v = q_idx_raw[(size_t)t * 512 + (size_t)item * 128 + tid];
        float ss = warp_reduce_sum(v * v);
        if (lane == 0) s_w[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_w[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
        }
        __syncthreads();
        s_vec[tid] = v * s_w[0] * idx_q_norm[tid];
        __syncthreads();
        const int half_rot = n_rot >> 1;
        float out_v = s_vec[tid];
        if (tid < n_rot) {
            if (rope_neox != 0) {
                const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                         : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
            } else {
                const int pair = tid >> 1;
                float c, s;
                qwen4_rope_cs(pos, pair, n_rot, theta, c, s);
                out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                         : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
            }
        }
        q_idx_out[(size_t)t * 512 + (size_t)item * 128 + tid] = out_v;
    } else if (item == 4) {
        const int n_segs = __ldg(&desc->n_segs);
        if (t >= n_segs) return;
        const int slot_id = __ldg(&desc->segs[t].slot_id);
        const int row_off = __ldg(&desc->segs[t].row_off);
        const int row_len = __ldg(&desc->segs[t].row_len);
        const int start_pos = __ldg(&desc->segs[t].start_pos);
        const int write_back = __ldg(&desc->segs[t].write_back);

        float* k_raw_ring = reinterpret_cast<float*>(__ldg(slot_k_ring_ptrs + slot_id));
        __half* k_pool_out = reinterpret_cast<__half*>(__ldg(slot_k_pool_ptrs + slot_id));
        float* replay_k = (write_back == 0 && slot_replay_k_ptrs != nullptr)
            ? reinterpret_cast<float*>(__ldg(slot_replay_k_ptrs + slot_id))
            : nullptr;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_ring[r][tid] = k_raw_ring[(size_t)r * 128 + tid];
        }
        __syncthreads();

        for (int s_i = 0; s_i < row_len; ++s_i) {
            const int p = start_pos + s_i;
            const int rslot = p & 3;
            const float kv = k_idx_raw[(size_t)(row_off + s_i) * 128 + tid];
            s_ring[rslot][tid] = kv;
            if (replay_k != nullptr) {
                replay_k[(size_t)s_i * 128 + tid] = kv;
            }
            __syncthreads();
            if (rslot == 3) {
                const int b = p >> 2;
                const float mean_v = 0.25f * (
                    s_ring[0][tid] + s_ring[1][tid] + s_ring[2][tid] + s_ring[3][tid]
                );
                float ss = warp_reduce_sum(mean_v * mean_v);
                if (lane == 0) s_w[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_w[lane] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0) s_w[0] = rsqrtf(tot * 0.0078125f + eps);
                }
                __syncthreads();
                s_vec[tid] = mean_v * s_w[0] * idx_k_norm[tid];
                __syncthreads();
                const int half_rot = n_rot >> 1;
                float out_v = s_vec[tid];
                if (tid < n_rot) {
                    if (rope_neox != 0) {
                        const int pair = (tid < half_rot) ? tid : (tid - half_rot);
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = (tid < half_rot) ? (s_vec[pair] * c - s_vec[pair + half_rot] * s)
                                                 : (s_vec[pair] * s + s_vec[pair + half_rot] * c);
                    } else {
                        const int pair = tid >> 1;
                        float c, s;
                        qwen4_rope_cs(b * 4, pair, n_rot, theta, c, s);
                        out_v = ((tid & 1) == 0) ? (s_vec[pair * 2] * c - s_vec[pair * 2 + 1] * s)
                                                 : (s_vec[pair * 2] * s + s_vec[pair * 2 + 1] * c);
                    }
                }
                k_pool_out[(size_t)b * 128 + tid] = __float2half_rn(out_v);
                __syncthreads();
            }
        }
        if (write_back != 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                k_raw_ring[(size_t)r * 128 + tid] = s_ring[r][tid];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_blocks_segs(
    const float* __restrict__ q_idx,
    const uint64_t* __restrict__ slot_k_pool_ptrs,
    float* __restrict__ scores_out,
    const BatchStepDesc* __restrict__ desc,
    int M, int score_stride
) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int q_pos = __ldg(&desc->row_pos[t]);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    if ((int)blockIdx.x * 8 >= n_blocks) return;
    const int slot_id = __ldg(&desc->row_slot[t]);
    const __half* k_pool = reinterpret_cast<const __half*>(__ldg(slot_k_pool_ptrs + slot_id));

    __shared__ float s_q[4][128];
    const float* qt = q_idx + (size_t)t * 512;
    for (int i = threadIdx.x; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = qt[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    float* dst = scores_out + (size_t)t * (size_t)score_stride;
    for (int b = blockIdx.x * 8 + warp; b < n_blocks; b += stride) {
        const __half* kp = k_pool + (size_t)b * 128;
        const float k0 = __half2float(__ldg(kp + lane));
        const float k1 = __half2float(__ldg(kp + 32 + lane));
        const float k2 = __half2float(__ldg(kp + 64 + lane));
        const float k3 = __half2float(__ldg(kp + 96 + lane));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = s_q[h][lane] * k0 + s_q[h][32 + lane] * k1
                    + s_q[h][64 + lane] * k2 + s_q[h][96 + lane] * k3;
            d = warp_reduce_sum(d);
            if (lane == 0) total += fmaxf(d, 0.0f);
        }
        if (lane == 0) dst[b] = total;
    }
}

__global__ void __launch_bounds__(256, 1) k_qsa_idx_topk_sample_segs(
    const float* __restrict__ scores,
    int* __restrict__ out_cells,
    const BatchStepDesc* __restrict__ desc,
    int M, int score_stride, int k_blk
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);
    int* s_ids = reinterpret_cast<int*>(smem_raw + 8192);
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw + 16384);
    int* s_ctl = reinterpret_cast<int*>(smem_raw + 17408);
    int* s_blks = reinterpret_cast<int*>(smem_raw + 17440);

    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int q_pos = __ldg(&desc->row_pos[t]);
    const int n_kv = q_pos + 1;
    if (n_kv <= 2051) return;
    const int n_blocks = n_kv >> 2;
    const float* row_sc = scores + (size_t)t * (size_t)score_stride;
    int* row_cells = out_cells + (size_t)t * 2051;

    topk_sample_emit_blks(row_sc, n_blocks, k_blk, s_blks, s_keys, s_ids, s_hist, s_ctl, tid);
    __syncthreads();
    for (int i = tid; i < k_blk; i += 256) {
        const int b = s_blks[i];
        row_cells[i * 4 + 0] = (b >= 0) ? (b * 4 + 0) : -1;
        row_cells[i * 4 + 1] = (b >= 0) ? (b * 4 + 1) : -1;
        row_cells[i * 4 + 2] = (b >= 0) ? (b * 4 + 2) : -1;
        row_cells[i * 4 + 3] = (b >= 0) ? (b * 4 + 3) : -1;
    }
    const int tail_start = (n_kv >> 2) << 2;
    const int tail_cnt = n_kv - tail_start;
    if (tid < 3) {
        row_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_part_s1(
    const float* __restrict__ scores,
    uint64_t* __restrict__ cand_keys,
    const BatchStepDesc* __restrict__ desc,
    int n_q, int n_blocks_fb, int score_stride, int n_parts, int k_blk
) {
    __shared__ TopkPartStorage s;
    const int part = blockIdx.x;
    const int qi = blockIdx.y;
    if (part >= n_parts || qi >= n_q) return;

    int n_blocks = n_blocks_fb;
    if (desc != nullptr) {
        const int n_kv = __ldg(&desc->row_pos[qi]) + 1;
        if (n_kv <= 2051) return;
        n_blocks = n_kv >> 2;
    }
    const int base = part * 4096;
    uint64_t* out = cand_keys + ((size_t)qi * (size_t)n_parts + (size_t)part) * (size_t)k_blk;
    const int tid = threadIdx.x;
    if (base >= n_blocks) {
        if (desc == nullptr) {
            for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        }
        return;
    }
    const float* row_sc = scores + (size_t)qi * (size_t)score_stride;
    uint64_t keys[16];
    int valid = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int b = base + tid + j * 256;
        if (b < n_blocks) {
            const float v = __ldg(row_sc + b);
            if (v > -1e29f) {
                keys[j] = topk_block_key(v, b);
                ++valid;
            } else {
                keys[j] = 0ull;
            }
        } else {
            keys[j] = 0ull;
        }
    }
    const int count = min(4096, n_blocks - base);
    if (count < k_blk) {
        for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        __syncthreads();
    }
    int tot_valid = 0;
    (void)block_excl_scan_256(valid, s.u.warp_scan, tot_valid);
    __syncthreads();
    if (tot_valid < k_blk) {
        for (int i = tid; i < k_blk; i += 256) out[i] = 0ull;
        __syncthreads();
    }
    select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [out](int rank, uint64_t key) {
        out[rank] = key;
    });
}

__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk_part_merge(
    const uint64_t* __restrict__ in_keys,
    uint64_t* __restrict__ out_keys,
    int* __restrict__ out_blks,
    int* __restrict__ out_cells,
    const BatchStepDesc* __restrict__ desc,
    int n_q, int n_in_lists, int n_out_groups, int k_blk, int q_pos_fb
) {
    __shared__ TopkPartStorage s;
    const int grp = blockIdx.x;
    const int qi = blockIdx.y;
    if (grp >= n_out_groups || qi >= n_q) return;
    const int tid = threadIdx.x;

    int q_pos = q_pos_fb + qi;
    int active_lists = n_in_lists;
    if (desc != nullptr) {
        q_pos = __ldg(&desc->row_pos[qi]);
        if (q_pos + 1 <= 2051) return;
        const int n_blocks = (q_pos + 1) >> 2;
        const int blk_per_list = (q_pos_fb > 0) ? q_pos_fb : 4096;
        active_lists = min(n_in_lists, (n_blocks + blk_per_list - 1) / blk_per_list);
    }

    const int list0 = grp * 8;
    if (list0 >= active_lists) return;
    const int list1 = min(list0 + 8, active_lists);
    const int n_take = (list1 - list0) * k_blk;
    const uint64_t* src = in_keys + ((size_t)qi * (size_t)n_in_lists + (size_t)list0) * (size_t)k_blk;

    uint64_t keys[16];
    int valid = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = tid + j * 256;
        if (idx < n_take) {
            const uint64_t k = __ldg(src + idx);
            keys[j] = k;
            if (k != 0ull) ++valid;
        } else {
            keys[j] = 0ull;
        }
    }
    int tot_valid = 0;
    (void)block_excl_scan_256(valid, s.u.warp_scan, tot_valid);
    __syncthreads();

    if (out_keys != nullptr) {
        uint64_t* dst = out_keys + ((size_t)qi * (size_t)n_out_groups + (size_t)grp) * (size_t)k_blk;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) dst[i] = 0ull;
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [dst](int rank, uint64_t key) {
            dst[rank] = key;
        });
    } else if (out_cells != nullptr) {
        int* row_cells = out_cells + (size_t)qi * 2051;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) {
                row_cells[i * 4 + 0] = -1;
                row_cells[i * 4 + 1] = -1;
                row_cells[i * 4 + 2] = -1;
                row_cells[i * 4 + 3] = -1;
            }
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [row_cells](int rank, uint64_t key) {
            const int b = topk_key_id(key);
            row_cells[rank * 4 + 0] = b * 4 + 0;
            row_cells[rank * 4 + 1] = b * 4 + 1;
            row_cells[rank * 4 + 2] = b * 4 + 2;
            row_cells[rank * 4 + 3] = b * 4 + 3;
        });
        const int n_kv = q_pos + 1;
        const int tail_start = (n_kv >> 2) << 2;
        const int tail_cnt = n_kv - tail_start;
        if (tid < 3) {
            row_cells[k_blk * 4 + tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
        }
    } else if (out_blks != nullptr) {
        int* row_blks = out_blks + (size_t)qi * (size_t)k_blk;
        if (tot_valid < k_blk) {
            for (int i = tid; i < k_blk; i += 256) row_blks[i] = -1;
            __syncthreads();
        }
        select_topk_fast_sm75<16>(keys, tot_valid, k_blk, s, [row_blks](int rank, uint64_t key) {
            row_blks[rank] = topk_key_id(key);
        });
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_decode_q8_gqa_splitk_batched(
    const float* __restrict__ Q,
    const uint64_t* __restrict__ slot_vram_kv_ptrs,
    const uint64_t* __restrict__ slot_host_kv_ptrs,
    const uint64_t* __restrict__ slot_page_table_ptrs,
    const int* __restrict__ cell_ids,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int M, int H_q, int H_kv, int n_cells_in, int n_splits
) {
    __shared__ float s_red[8][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_p[16];

    const int hkv = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (hkv >= H_kv || sp >= n_splits || t >= M) return;

    const int q_pos = __ldg(&desc->row_pos[t]);
    const int slot_id = __ldg(&desc->row_slot[t]);
    const uint8_t* kv_q8_base = reinterpret_cast<const uint8_t*>(__ldg(slot_vram_kv_ptrs + slot_id));
    const uint8_t* host_kv_base = reinterpret_cast<const uint8_t*>(__ldg(slot_host_kv_ptrs + slot_id));
    const int* page_table = reinterpret_cast<const int*>(__ldg(slot_page_table_ptrs + slot_id));
    const int* row_cells = cell_ids + (size_t)t * 2051;

    const int G = H_q / H_kv;
    const int hq0 = hkv * G;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool use_sparse = (q_pos + 1 > 2051);
    const int n_cells = use_sparse ? n_cells_in : (q_pos + 1);
    const float* Q_t = Q + (size_t)t * (size_t)H_q * 256;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        q_reg[g] = (g < G) ? (Q_t[(size_t)(hq0 + g) * 256 + tid] * 0.0625f) : 0.0f;
        o_reg[g] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int cells_per_split = (n_cells + n_splits - 1) / n_splits;
    const int c0 = sp * cells_per_split;
    const int c1 = min(c0 + cells_per_split, n_cells);
    const size_t row_stride = (size_t)H_kv * 2 * 272;

    for (int ci = c0; ci < c1; ++ci) {
        const int pos = use_sparse ? row_cells[ci] : ci;
        if (pos < 0) continue;
        const uint8_t* cell = nullptr;
        if (page_table != nullptr) {
            const int sl = page_table[pos >> 5];
            if (sl >= 0) {
                const long long row = ((long long)sl << 5) | (pos & 31);
                cell = kv_q8_base + (size_t)row * row_stride;
            } else if (host_kv_base != nullptr) {
                cell = host_kv_base + (size_t)pos * row_stride;
            }
        } else {
            cell = kv_q8_base + (size_t)pos * row_stride;
        }
        if (cell == nullptr) continue;
        const uint8_t* kptr = cell + (size_t)hkv * 272;
        const uint8_t* vptr = cell + (size_t)(H_kv + hkv) * 272;

        const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(kptr + warp * 34)));
        const float kval = dk * (float)(int8_t)__ldg(kptr + warp * 34 + 2 + lane);
        const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(vptr + warp * 34)));
        const float vval = dv * (float)(int8_t)__ldg(vptr + warp * 34 + 2 + lane);

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                const float partial = warp_reduce_sum(q_reg[g] * kval);
                if (lane == 0) s_red[warp][g] = partial;
            }
        }
        __syncthreads();

        if (tid < G) {
            const float qk = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, qk);
            const float alpha = expf(m_old - m_new);
            const float p = expf(qk - m_new);
            s_m[tid] = m_new;
            s_l[tid] = s_l[tid] * alpha + p;
            s_alpha[tid] = alpha;
            s_p[tid] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            if (g < G) {
                o_reg[g] = fmaf(s_p[g], vval, o_reg[g] * s_alpha[g]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        if (g < G) {
            const size_t out_idx = ((size_t)t * (size_t)H_q + (size_t)(hq0 + g)) * (size_t)n_splits + (size_t)sp;
            part_o[out_idx * 256 + tid] = o_reg[g];
            if (tid == 0) {
                part_ml[out_idx * 2 + 0] = s_m[g];
                part_ml[out_idx * 2 + 1] = s_l[g];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qsa_split_reduce_gate_q8_batched(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q8,
    int M, int H_q, int n_splits, int kv_rot
) {
    __shared__ float s_vec[256];
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    if (hq >= H_q || t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base_idx = ((size_t)t * (size_t)H_q + (size_t)hq) * (size_t)n_splits;
    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_tot = fmaxf(m_tot, part_ml[(base_idx + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = base_idx + sp;
        const float ls = part_ml[idx * 2 + 1];
        if (ls > 0.0f) {
            const float sc = expf(part_ml[idx * 2 + 0] - m_tot);
            l_tot += ls * sc;
            o_tot += part_o[idx * 256 + tid] * sc;
        }
    }
    float base_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    if (kv_rot != 0) {
        s_vec[tid] = base_v;
        __syncthreads();
        fwht256_smem(s_vec, tid);
        base_v = s_vec[tid];
    }
    const size_t head_off = ((size_t)t * (size_t)H_q + (size_t)hq) * 256 + tid;
    const float v = (gate != nullptr) ? (base_v * sigmoidf_fast(gate[head_off])) : base_v;
    if (out_f32 != nullptr) out_f32[head_off] = v;
    if (out_q8 != nullptr) {
        const float amax = warp_reduce_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        const float sum_q = warp_reduce_sum((float)q);
        block_q8_1_qw* out = reinterpret_cast<block_q8_1_qw*>(out_q8)
            + ((size_t)t * (size_t)H_q + (size_t)hq) * 8 + warp;
        out->qs[lane] = (int8_t)q;
        if (lane == 0) out->ds = make_float2(d, d * sum_q);
    }
}

__global__ void __launch_bounds__(256, 4) k_logits_topk64_z_s1(
    const float* __restrict__ logits,
    const BatchStepDesc* __restrict__ desc,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M, int vocab
) {
    const int part = blockIdx.x;
    const int row = blockIdx.y;
    const int n_parts = gridDim.x;
    if (row >= M || part >= n_parts) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    const float inv_t = (desc != nullptr) ? __ldg(&desc->inv_temps[row]) : 0.0f;
    const int req_k = (desc != nullptr) ? __ldg(&desc->top_k_req) : 64;
    const int top_k = (inv_t <= 0.0f || req_k <= 1) ? 1 : min(64, req_k);

    const int chunk_sz = (vocab + n_parts - 1) / n_parts;
    const int c0 = part * chunk_sz;
    const int c1 = min(vocab, c0 + chunk_sz);
    const float* row_l = logits + (size_t)row * (size_t)vocab;

    __shared__ float s_top_v[64];
    __shared__ int s_top_i[64];
    __shared__ float s_wm[8];
    __shared__ float s_ws[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;

    float m = neg_inf;
    float s = 0.0f;
    int idx = vocab;

    if (top_k == 1) {
        for (int pos = c0 + tid; pos < c1; pos += 256) {
            const float v = __ldg(row_l + pos);
            if (dflash2_better(v, pos, m, idx)) {
                m = v;
                idx = pos;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down_sync(0xffffffffu, m, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (dflash2_better(om, oi, m, idx)) {
                m = om;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_wm[warp] = m;
            s_wi[warp] = idx;
        }
        __syncthreads();
        if (warp == 0) {
            m = (lane < 8) ? s_wm[lane] : neg_inf;
            idx = (lane < 8) ? s_wi[lane] : vocab;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_down_sync(0xffffffffu, m, off);
                const int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (dflash2_better(om, oi, m, idx)) {
                    m = om;
                    idx = oi;
                }
            }
            if (lane == 0) {
                const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
                part_max[po] = m;
                part_sum[po] = 1.0f;
                part_ids[po * 64] = idx;
                part_vals[po * 64] = m;
            }
        }
        return;
    }

    for (int pos = c0 + tid; pos < c1; pos += 256) {
        const float v = __ldg(row_l + pos);
        const float vs = v * inv_t;
        if (s == 0.0f) {
            m = vs;
            s = 1.0f;
        } else if (vs > m) {
            const float d = m - vs;
            s = (d > -40.0f) ? (s * expf(d) + 1.0f) : 1.0f;
            m = vs;
        } else {
            const float d = vs - m;
            if (d > -40.0f) s += expf(d);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        if (os > 0.0f) {
            if (s == 0.0f) {
                m = om;
                s = os;
            } else {
                const float nm = fmaxf(m, om);
                const float dm = m - nm;
                const float dom = om - nm;
                s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                m = nm;
            }
        }
    }
    if (lane == 0) {
        s_wm[warp] = m;
        s_ws[warp] = s;
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();
    if (warp == 0) {
        m = (lane < 8) ? s_wm[lane] : neg_inf;
        s = (lane < 8) ? s_ws[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            if (os > 0.0f) {
                if (s == 0.0f) {
                    m = om;
                    s = os;
                } else {
                    const float nm = fmaxf(m, om);
                    const float dm = m - nm;
                    const float dom = om - nm;
                    s = ((dm > -40.0f) ? (s * expf(dm)) : 0.0f) + ((dom > -40.0f) ? (os * expf(dom)) : 0.0f);
                    m = nm;
                }
            }
        }
        if (lane == 0) {
            const size_t po = (size_t)row * (size_t)n_parts + (size_t)part;
            part_max[po] = m;
            part_sum[po] = s;
        }
    }
    __syncthreads();

    for (int base = c0; base < c1; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < c1) {
            my_v = __ldg(row_l + pos);
            my_tok = pos;
            active = dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wm[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wm[w], s_wi[w], bv, bt))) {
                        bv = s_wm[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < top_k) {
        const size_t po = ((size_t)row * (size_t)n_parts + (size_t)part) * 64 + (size_t)tid;
        part_ids[po] = s_top_i[tid];
        part_vals[po] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 4) k_logits_topk64_z_s2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const int* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const BatchStepDesc* __restrict__ desc,
    CompactLogitsWire* out_mapped,
    int M, int n_parts
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xff800000u);

    const float inv_t = (desc != nullptr) ? __ldg(&desc->inv_temps[row]) : 0.0f;
    const int req_k = (desc != nullptr) ? __ldg(&desc->top_k_req) : 64;
    const int top_k = (inv_t <= 0.0f || req_k <= 1) ? 1 : min(64, req_k);

    __shared__ float s_top_v[64];
    __shared__ int s_top_i[64];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win_thr;
    __shared__ double s_z_all;

    if (tid == 0) {
        if (top_k == 1) {
            s_z_all = 1.0;
        } else {
            const size_t p0 = (size_t)row * (size_t)n_parts;
            double gm = -1e300;
            for (int p = 0; p < n_parts; ++p) {
                const double pm = (double)part_max[p0 + p];
                if (part_sum[p0 + p] > 0.0f && pm > gm) gm = pm;
            }
            double gs = 0.0;
            for (int p = 0; p < n_parts; ++p) {
                const double ps = (double)part_sum[p0 + p];
                if (ps > 0.0) {
                    const double d = (double)part_max[p0 + p] - gm;
                    if (d > -80.0) gs += ps * exp(d);
                }
            }
            s_z_all = gs;
        }
    }
    if (tid < top_k) {
        s_top_v[tid] = neg_inf;
        s_top_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    const int total = n_parts * top_k;
    const size_t row_base = (size_t)row * (size_t)n_parts * 64;

    for (int base = 0; base < total; base += 256) {
        const int pos = base + tid;
        float my_v = neg_inf;
        int my_tok = 0x7fffffff;
        bool active = false;
        if (pos < total) {
            const int p = pos / top_k;
            const int k = pos - p * top_k;
            const size_t src_off = row_base + (size_t)p * 64 + (size_t)k;
            my_tok = __ldg(part_ids + src_off);
            if (my_tok != 0x7fffffff) {
                my_v = __ldg(part_vals + src_off);
                active = dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1]);
            }
        }
        while (__syncthreads_or(active)) {
            float cv = active ? my_v : neg_inf;
            int ct = active ? my_tok : 0x7fffffff;
            int cthr = active ? tid : 256;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, cv, off);
                const int ot = __shfl_down_sync(0xffffffffu, ct, off);
                const int othr = __shfl_down_sync(0xffffffffu, cthr, off);
                if (othr < 256 && (cthr >= 256 || dflash2_better(ov, ot, cv, ct))) {
                    cv = ov; ct = ot; cthr = othr;
                }
            }
            if (lane == 0) {
                s_wv[warp] = cv;
                s_wi[warp] = ct;
                s_wt[warp] = cthr;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = neg_inf;
                int bt = 0x7fffffff;
                int bthr = 256;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_wt[w] < 256 && (bthr >= 256 || dflash2_better(s_wv[w], s_wi[w], bv, bt))) {
                        bv = s_wv[w]; bt = s_wi[w]; bthr = s_wt[w];
                    }
                }
                if (bthr < 256 && dflash2_better(bv, bt, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                    int ins = top_k - 1;
                    while (ins > 0 && dflash2_better(bv, bt, s_top_v[ins - 1], s_top_i[ins - 1])) {
                        s_top_v[ins] = s_top_v[ins - 1];
                        s_top_i[ins] = s_top_i[ins - 1];
                        --ins;
                    }
                    s_top_v[ins] = bv;
                    s_top_i[ins] = bt;
                }
                s_win_thr = bthr;
            }
            __syncthreads();
            if (tid == s_win_thr) {
                active = false;
            } else if (active && !dflash2_better(my_v, my_tok, s_top_v[top_k - 1], s_top_i[top_k - 1])) {
                active = false;
            }
        }
    }

    if (tid < top_k) {
        out_mapped[row].ids[tid] = s_top_i[tid];
        out_mapped[row].vals[tid] = s_top_v[tid];
    }
    if (tid == 0) {
        out_mapped[row].max_logit = s_top_v[0];
        out_mapped[row].count = top_k;
        out_mapped[row].sum_exp_all = s_z_all;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256, 2) k_dflash2_select_path_shortlist(
    const Dflash2StepParams* __restrict__ params,
    const uint8_t* __restrict__ short_pred_cb,
    const uint8_t* __restrict__ short_succ_cb,
    const uint8_t* __restrict__ host_pred_cb,
    const uint8_t* __restrict__ host_succ_cb,
    const int* __restrict__ tok_to_short,
    const float* __restrict__ sel_hp,
    const int* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    int* __restrict__ out_path,
    int* __restrict__ out_top1,
    float* __restrict__ out_probs,
    int draft_rows, int rank, int k_sel, int cb_dtype
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_qsel[512];
    __shared__ float s_scores[32];
    __shared__ int s_pred;
    if (tid == 0) s_pred = __ldg(&params->anchor_tok);
    __syncthreads();

    for (int i = 0; i < draft_rows; ++i) {
        const int pred = s_pred;
        const int sp = (tok_to_short != nullptr && pred >= 0) ? __ldg(tok_to_short + pred) : -1;
        const uint8_t* p_cb = (sp >= 0 && short_pred_cb != nullptr) ? short_pred_cb : host_pred_cb;
        const int p_row = (sp >= 0 && short_pred_cb != nullptr) ? sp : pred;
        const float* hp_i = sel_hp + (size_t)i * (size_t)rank;
        for (int c = tid; c < rank; c += 256) {
            s_qsel[c] = dflash2_read_cb_elem(p_cb, p_row, c, rank, cb_dtype) * __ldg(hp_i + c);
        }
        __syncthreads();

        for (int j = warp; j < k_sel; j += 8) {
            const int sr = __ldg(top_ids + (size_t)i * (size_t)k_sel + j);
            const int ss = (tok_to_short != nullptr && sr >= 0) ? __ldg(tok_to_short + sr) : -1;
            const uint8_t* s_cb = (ss >= 0 && short_succ_cb != nullptr) ? short_succ_cb : host_succ_cb;
            const int s_row = (ss >= 0 && short_succ_cb != nullptr) ? ss : sr;
            float dot = 0.0f;
            for (int c = lane; c < rank; c += 32) {
                dot = fmaf(dflash2_read_cb_elem(s_cb, s_row, c, rank, cb_dtype), s_qsel[c], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_scores[j] = __ldg(top_vals + (size_t)i * (size_t)k_sel + j) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_s = __int_as_float(0xff800000u);
            for (int j = 0; j < k_sel; ++j) {
                const float sc = s_scores[j];
                if (sc > best_s) {
                    best_s = sc;
                    best_j = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < k_sel; ++j) {
                z += expf(s_scores[j] - best_s);
            }
            const int chosen = top_ids[(size_t)i * (size_t)k_sel + best_j];
            out_path[i] = chosen;
            out_top1[i] = top_ids[(size_t)i * (size_t)k_sel];
            out_probs[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_and_fetch_mt(
    float* __restrict__ dst,
    const volatile float* src_cpu,
    const float* __restrict__ src_fetch,
    const volatile uint32_t* flag,
    const MoeGroupDesc* __restrict__ groups,
    int sentinel_idx, int total_f32
) {
    if (groups[sentinel_idx].mid_base == 0) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total_f32 >> 2;
    if (i4 >= n4) return;
    const float4 v = const_cast<const float4*>(reinterpret_cast<const volatile float4*>(src_cpu))[i4];
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    if (src_fetch != nullptr && flag != nullptr && flag[3] != 0u) {
        const float4 vf = reinterpret_cast<const float4*>(src_fetch)[i4];
        cur.x += vf.x;
        cur.y += vf.y;
        cur.z += vf.z;
        cur.w += vf.w;
    }
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void __launch_bounds__(256, 4) k_add_from_mapped_and_fetch_m1(
    float* __restrict__ dst,
    const volatile float* src_cpu,
    const float* __restrict__ src_fetch,
    const volatile uint32_t* flag,
    const MoeTopKDesc* __restrict__ desc,
    int D, int K_top
) {
    if (desc->n_hits >= K_top) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = const_cast<const float4*>(reinterpret_cast<const volatile float4*>(src_cpu))[i4];
    float4 cur = reinterpret_cast<float4*>(dst)[i4];
    cur.x += v.x;
    cur.y += v.y;
    cur.z += v.z;
    cur.w += v.w;
    if (src_fetch != nullptr && flag != nullptr && flag[3] != 0u) {
        const float4 vf = reinterpret_cast<const float4*>(src_fetch)[i4];
        cur.x += vf.x;
        cur.y += vf.y;
        cur.z += vf.z;
        cur.w += vf.w;
    }
    reinterpret_cast<float4*>(dst)[i4] = cur;
}

__global__ void __launch_bounds__(256, 4) k_swiglu_interleaved_f32_to_f16(
    const float* __restrict__ gu, __half* __restrict__ dst, int M, int ff
) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ff4 = ff >> 2;
    if (idx4 >= M * ff4) return;
    const int t = idx4 / ff4;
    const int c4 = idx4 - t * ff4;
    const size_t base = (size_t)t * (size_t)(ff * 2);
    const float4 g = __ldg(reinterpret_cast<const float4*>(gu + base) + c4);
    const float4 u = __ldg(reinterpret_cast<const float4*>(gu + base + ff) + c4);
    const __half2 h01 = __floats2half2_rn(siluf_fast(g.x) * u.x, siluf_fast(g.y) * u.y);
    const __half2 h23 = __floats2half2_rn(siluf_fast(g.z) * u.z, siluf_fast(g.w) * u.w);
    reinterpret_cast<uint2*>(dst + (size_t)t * (size_t)ff)[c4] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq3_s(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3s_grid, int N, int K
) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = __ldg(iq3s_grid + threadIdx.x);
    s_grid[256 + threadIdx.x] = __ldg(iq3s_grid + 256 + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 440;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 432 + r * 2)));
        const uint16_t q01 = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + ib * 8 + l * 2));
        const uint8_t qh = __ldg(r4 + 384 + r * 8 + ib);
        const uint32_t i0 = (uint32_t)(q01 & 0xffu) | ((((uint32_t)qh >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (uint32_t)(q01 >> 8) | ((((uint32_t)qh >> (2 * l + 1)) & 1u) << 8);
        const uint32_t sg = __ldg(r4 + 256 + r * 32 + ib * 4 + l);
        const uint8_t sc_b = __ldg(r4 + 416 + r * 4 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, make_uint2(s_grid[i0], s_grid[i1]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq3_xxs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint32_t* __restrict__ iq3xxs_grid, int N, int K
) {
    __shared__ uint32_t s_grid[256];
    s_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 408;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 400 + r * 2))) * 0.25f;
        const uint16_t g01 = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + ib * 8 + l * 2));
        const uint32_t sg = __ldg(r4 + 256 + r * 32 + ib * 4 + l);
        const uint8_t sc_b = __ldg(r4 + 384 + r * 4 + (ib >> 1));
        const float dl = dw * (float)(2u * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, make_uint2(s_grid[g01 & 0xffu], s_grid[g01 >> 8]), sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_s(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2s_grid, int N, int K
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
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 328;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 320 + r * 2))) * 0.125f;
        const uint32_t ql = __ldg(r4 + r * 32 + lane);
        const uint32_t sg = __ldg(r4 + 128 + r * 32 + lane);
        const uint32_t qh = __ldg(r4 + 256 + r * 8 + ib);
        const uint32_t idx = ql | (((qh >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = __ldg(r4 + 288 + r * 8 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s8(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[idx], sg, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_xs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xs_grid, int N, int K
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
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 296;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 288 + r * 2))) * 0.125f;
        const uint16_t qs = __ldg(reinterpret_cast<const uint16_t*>(r4 + r * 64 + lane * 2));
        const uint8_t sc_b = __ldg(r4 + 256 + r * 8 + ib);
        const float dl = dw * (float)(2u * ((l < 2) ? (sc_b & 0x0fu) : (sc_b >> 4)) + 1u);
        store_dequant8_f16_s7(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[qs & 511u], qs >> 9, dl);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq2_xxs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq2xxs_grid, int N, int K
) {
    __shared__ uint2 s_grid[256];
    const uint64_t ge = __ldg(iq2xxs_grid + threadIdx.x);
    s_grid[threadIdx.x] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 264;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 256 + r * 2))) * 0.125f;
        const uint8_t gidx = __ldg(r4 + r * 64 + ib * 8 + l);
        const uint32_t aux1 = __ldg(reinterpret_cast<const uint32_t*>(r4 + r * 64 + ib * 8 + 4));
        const float dl = dw * (float)(2u * (aux1 >> 28) + 1u);
        store_dequant8_f16_s7(dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8, s_grid[gidx], (aux1 >> (7 * l)) & 127u, dl);
    }
}

__global__ void __launch_bounds__(512, 2) k_dequant_r4_f16_iq1_m(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, const uint64_t* __restrict__ iq1s_grid, int N, int K
) {
    __shared__ uint2 s_grid[2048];
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 512) {
        const uint64_t ge = __ldg(iq1s_grid + i);
        s_grid[i] = make_uint2((uint32_t)ge, (uint32_t)(ge >> 32));
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int sc_pos = (ib >> 1) * 2;
    const int half_b = ib & 1;
    for (int r4_idx = blockIdx.x * 4 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 4) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 224;
        const uint16_t* scp = reinterpret_cast<const uint16_t*>(r4 + 192 + r * 8);
        const uint16_t s0 = __ldg(scp + 0);
        const uint16_t s1 = __ldg(scp + 1);
        const uint16_t s2 = __ldg(scp + 2);
        const uint16_t s3 = __ldg(scp + 3);
        const uint16_t d_bits = ((s0 >> 12) & 0x000fu) | (((s1 >> 12) & 0x000fu) << 4)
                              | (((s2 >> 12) & 0x000fu) << 8) | (((s3 >> 12) & 0x000fu) << 12);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const uint16_t sc_word = (sc_pos == 0) ? s0 : (sc_pos == 2) ? s1 : (sc_pos == 4) ? s2 : s3;
        const float dl = dw * (float)(2u * ((sc_word >> (half_b * 6 + ((l >= 2) ? 3 : 0))) & 7u) + 1u);
        const uint8_t ql = __ldg(r4 + r * 32 + lane);
        const uint8_t qh_b = __ldg(r4 + 128 + r * 16 + (lane >> 1));
        const uint8_t qh = (lane & 1) ? (qh_b >> 4) : (qh_b & 0x0fu);
        const uint2 gv = s_grid[(uint32_t)ql | ((uint32_t)(qh & 7u) << 8)];
        const float delta = (qh & 8u) ? -0.125f : 0.125f;
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = __float2half_rn(dl * ((float)(int8_t)((gv.x >> (8 * j)) & 0xffu) + delta));
            out[4 + j] = __float2half_rn(dl * ((float)(int8_t)((gv.y >> (8 * j)) & 0xffu) + delta));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq4_xs(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 552;
        const float dw = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 544 + r * 2)));
        const int ls = (int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + r * 8 + ib));
        const float dl = dw * (float)ls;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(r4 + r * 128 + ib * 16 + sub * 4));
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 256 + ib * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t qb = (qw >> (8 * j)) & 0xffu;
            out[sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb & 0x0fu]);
            out[16 + sub * 4 + j] = __float2half_rn(dl * (float)s_lut[qb >> 4]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_iq4_nl(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb_pair = K >> 6;
    const int total_r4 = (N >> 2) * nb_pair;
    const int r = warp & 3;
    const int lane_lo = lane & 15;
    const bool is_lo = (lane < 16);
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb_pair;
        const int bp = r4_idx - rg * nb_pair;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 144;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 128 + r * 2)));
        const float d1 = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 136 + r * 2)));
        const uint8_t qb0 = __ldg(r4 + r * 16 + lane_lo);
        const uint8_t qb1 = __ldg(r4 + 64 + r * 16 + lane_lo);
        const int8_t kv0 = s_lut[is_lo ? (qb0 & 0x0fu) : (qb0 >> 4)];
        const int8_t kv1 = s_lut[is_lo ? (qb1 & 0x0fu) : (qb1 >> 4)];
        __half* out = dst + ((size_t)n * (size_t)nb_pair + (size_t)bp) * 64;
        out[lane] = __float2half_rn(d0 * (float)kv0);
        out[32 + lane] = __float2half_rn(d1 * (float)kv1);
    }
}

__global__ void __launch_bounds__(256, 4) k_dequant_r4_f16_q2_0(
    const uint8_t* __restrict__ W, __half* __restrict__ dst, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 6;
    const int total_r4 = (N >> 2) * nb;
    const int r = warp & 3;
    const int idx0 = lane * 2;
    const int sh = (idx0 & 3) << 1;
    for (int r4_idx = blockIdx.x * 2 + (warp >> 2); r4_idx < total_r4; r4_idx += gridDim.x * 2) {
        const int rg = r4_idx / nb;
        const int b = r4_idx - rg * nb;
        const int n = (rg << 2) + r;
        const uint8_t* r4 = W + (size_t)r4_idx * 72;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(r4 + 64 + r * 2)));
        const uint8_t qb = __ldg(r4 + r * 16 + (idx0 >> 2));
        const int q0 = (int)((qb >> sh) & 3u) - 1;
        const int q1 = (int)((qb >> (sh + 2)) & 3u) - 1;
        __half* out = dst + ((size_t)n * (size_t)nb + (size_t)b) * 64 + idx0;
        out[0] = __float2half_rn(d * (float)q0);
        out[1] = __float2half_rn(d * (float)q1);
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq3_s(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1760;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 440;
        uint8_t* bp = tile_dst + (size_t)b * 1760;
        uint32_t qlo[4], qhi[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            const int os = ib * 4 + l;
            qlo[l] = (uint32_t)__ldg(r4 + 0 * 64 + o0) | ((uint32_t)__ldg(r4 + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(r4 + 0 * 64 + o1) | ((uint32_t)__ldg(r4 + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o1) << 24);
            sg[l]  = (uint32_t)__ldg(r4 + 256 + 0 * 32 + os) | ((uint32_t)__ldg(r4 + 256 + 1 * 32 + os) << 8)
                   | ((uint32_t)__ldg(r4 + 256 + 2 * 32 + os) << 16) | ((uint32_t)__ldg(r4 + 256 + 3 * 32 + os) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        const uint32_t qh4 = (uint32_t)__ldg(r4 + 384 + 0 * 8 + ib) | ((uint32_t)__ldg(r4 + 384 + 1 * 8 + ib) << 8)
                           | ((uint32_t)__ldg(r4 + 384 + 2 * 8 + ib) << 16) | ((uint32_t)__ldg(r4 + 384 + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1536)[lane] = qh4;
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const uint32_t sc4 = (uint32_t)__ldg(r4 + 416 + 0 * 4 + si) | ((uint32_t)__ldg(r4 + 416 + 1 * 4 + si) << 8)
                               | ((uint32_t)__ldg(r4 + 416 + 2 * 4 + si) << 16) | ((uint32_t)__ldg(r4 + 416 + 3 * 4 + si) << 24);
            reinterpret_cast<uint32_t*>(bp + 1664)[g * 4 + si] = sc4;
        }
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1728)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 432));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq3_xxs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1568;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 408;
        uint8_t* bp = tile_dst + (size_t)b * 1568;
        uint32_t qlo[4], qhi[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o0 = ib * 8 + l;
            const int o1 = ib * 8 + 4 + l;
            qlo[l] = (uint32_t)__ldg(r4 + 0 * 64 + o0) | ((uint32_t)__ldg(r4 + 1 * 64 + o0) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o0) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o0) << 24);
            qhi[l] = (uint32_t)__ldg(r4 + 0 * 64 + o1) | ((uint32_t)__ldg(r4 + 1 * 64 + o1) << 8)
                   | ((uint32_t)__ldg(r4 + 2 * 64 + o1) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o1) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qlo[0], qlo[1], qlo[2], qlo[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(qhi[0], qhi[1], qhi[2], qhi[3]);
        uint32_t aux[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint8_t* sp = r4 + 256 + rr * 32 + ib * 4;
            const uint8_t sc_b = __ldg(r4 + 384 + rr * 4 + (ib >> 1));
            const uint32_t sc_n = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0fu);
            aux[rr] = (uint32_t)(__ldg(sp + 0) & 0x7fu)
                    | ((uint32_t)(__ldg(sp + 1) & 0x7fu) << 7)
                    | ((uint32_t)(__ldg(sp + 2) & 0x7fu) << 14)
                    | ((uint32_t)(__ldg(sp + 3) & 0x7fu) << 21)
                    | (sc_n << 28);
        }
        reinterpret_cast<uint4*>(bp + 1024)[lane] = make_uint4(aux[0], aux[1], aux[2], aux[3]);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1536)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 400));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_s(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1312;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 328;
        uint8_t* bp = tile_dst + (size_t)b * 1312;
        uint32_t ql[4], sg[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            ql[l] = (uint32_t)__ldg(r4 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 32 + o) << 24);
            sg[l] = (uint32_t)__ldg(r4 + 128 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 128 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 128 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 128 + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(sg[0], sg[1], sg[2], sg[3]);
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)__ldg(r4 + 256 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 256 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 256 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 256 + 3 * 8 + ib) << 24);
        reinterpret_cast<uint32_t*>(bp + 1152)[lane] = (uint32_t)__ldg(r4 + 288 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 288 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 288 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 288 + 3 * 8 + ib) << 24);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1280)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 320));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_xs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1184;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 296;
        uint8_t* bp = tile_dst + (size_t)b * 1184;
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(r4 + 0 * 64 + ib * 8);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(r4 + 1 * 64 + ib * 8);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(r4 + 2 * 64 + ib * 8);
        const uint16_t* q3 = reinterpret_cast<const uint16_t*>(r4 + 3 * 64 + ib * 8);
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(
            (uint32_t)__ldg(q0 + 0) | ((uint32_t)__ldg(q1 + 0) << 16),
            (uint32_t)__ldg(q2 + 0) | ((uint32_t)__ldg(q3 + 0) << 16),
            (uint32_t)__ldg(q0 + 1) | ((uint32_t)__ldg(q1 + 1) << 16),
            (uint32_t)__ldg(q2 + 1) | ((uint32_t)__ldg(q3 + 1) << 16));
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            (uint32_t)__ldg(q0 + 2) | ((uint32_t)__ldg(q1 + 2) << 16),
            (uint32_t)__ldg(q2 + 2) | ((uint32_t)__ldg(q3 + 2) << 16),
            (uint32_t)__ldg(q0 + 3) | ((uint32_t)__ldg(q1 + 3) << 16),
            (uint32_t)__ldg(q2 + 3) | ((uint32_t)__ldg(q3 + 3) << 16));
        reinterpret_cast<uint32_t*>(bp + 1024)[lane] = (uint32_t)__ldg(r4 + 256 + 0 * 8 + ib)
            | ((uint32_t)__ldg(r4 + 256 + 1 * 8 + ib) << 8)
            | ((uint32_t)__ldg(r4 + 256 + 2 * 8 + ib) << 16)
            | ((uint32_t)__ldg(r4 + 256 + 3 * 8 + ib) << 24);
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1152)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 288));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq2_xxs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 1056;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 264;
        uint8_t* bp = tile_dst + (size_t)b * 1056;
        uint32_t a0[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 8 + l;
            a0[l] = (uint32_t)__ldg(r4 + 0 * 64 + o) | ((uint32_t)__ldg(r4 + 1 * 64 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 64 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 64 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
        reinterpret_cast<uint4*>(bp + 512)[lane] = make_uint4(
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 0 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 1 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 2 * 64 + ib * 8 + 4)),
            __ldg(reinterpret_cast<const uint32_t*>(r4 + 3 * 64 + ib * 8 + 4)));
        if (ib == 0) {
            reinterpret_cast<uint2*>(bp + 1024)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 256));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq1_m(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 896;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 224;
        uint8_t* bp = tile_dst + (size_t)b * 896;
        uint32_t qs[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int o = ib * 4 + l;
            qs[l] = (uint32_t)__ldg(r4 + 0 * 32 + o) | ((uint32_t)__ldg(r4 + 1 * 32 + o) << 8)
                  | ((uint32_t)__ldg(r4 + 2 * 32 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 32 + o) << 24);
        }
        reinterpret_cast<uint4*>(bp)[lane] = make_uint4(qs[0], qs[1], qs[2], qs[3]);
        const int ho = ib * 2;
        const uint8_t h0_0 = __ldg(r4 + 128 + 0 * 16 + ho);
        const uint8_t h0_1 = __ldg(r4 + 128 + 1 * 16 + ho);
        const uint8_t h0_2 = __ldg(r4 + 128 + 2 * 16 + ho);
        const uint8_t h0_3 = __ldg(r4 + 128 + 3 * 16 + ho);
        const uint8_t h1_0 = __ldg(r4 + 128 + 0 * 16 + ho + 1);
        const uint8_t h1_1 = __ldg(r4 + 128 + 1 * 16 + ho + 1);
        const uint8_t h1_2 = __ldg(r4 + 128 + 2 * 16 + ho + 1);
        const uint8_t h1_3 = __ldg(r4 + 128 + 3 * 16 + ho + 1);
        const uint32_t h0 = ((uint32_t)(h0_0 & 0xfu) << 0) | ((uint32_t)(h0_1 & 0xfu) << 4)
                          | ((uint32_t)(h0_2 & 0xfu) << 8) | ((uint32_t)(h0_3 & 0xfu) << 12)
                          | ((uint32_t)(h0_0 >> 4) << 16) | ((uint32_t)(h0_1 >> 4) << 20)
                          | ((uint32_t)(h0_2 >> 4) << 24) | ((uint32_t)(h0_3 >> 4) << 28);
        const uint32_t h1 = ((uint32_t)(h1_0 & 0xfu) << 0) | ((uint32_t)(h1_1 & 0xfu) << 4)
                          | ((uint32_t)(h1_2 & 0xfu) << 8) | ((uint32_t)(h1_3 & 0xfu) << 12)
                          | ((uint32_t)(h1_0 >> 4) << 16) | ((uint32_t)(h1_1 >> 4) << 20)
                          | ((uint32_t)(h1_2 >> 4) << 24) | ((uint32_t)(h1_3 >> 4) << 28);
        reinterpret_cast<uint2*>(bp + 512)[lane] = make_uint2(h0, h1);
        if (ib == 0) {
            const uint2* src_sc = reinterpret_cast<const uint2*>(r4 + 192);
            uint2* dst_sc = reinterpret_cast<uint2*>(bp + 768) + g * 4;
            dst_sc[0] = __ldg(src_sc + 0);
            dst_sc[1] = __ldg(src_sc + 1);
            dst_sc[2] = __ldg(src_sc + 2);
            dst_sc[3] = __ldg(src_sc + 3);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq4_xs(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 8;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 2176;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b = warp; b < nb; b += 8) {
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 552;
        uint8_t* bp = tile_dst + (size_t)b * 2176;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = ib * 16 + c * 4 + l;
                qw[l] = (uint32_t)__ldg(r4 + 0 * 128 + o) | ((uint32_t)__ldg(r4 + 1 * 128 + o) << 8)
                      | ((uint32_t)__ldg(r4 + 2 * 128 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 128 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp + c * 512)[lane] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        if ((ib & 1) == 0) {
            const int si = ib >> 1;
            const int ib0 = si * 2;
            uint32_t sl4 = 0u;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint32_t ls0 = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib0)) + 32);
                const uint32_t ls1 = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + ib0 + 1)) + 32);
                const uint32_t sl_b = (ls0 & 0x0fu) | ((ls1 & 0x0fu) << 4);
                sl4 |= (sl_b << (rr * 8));
            }
            reinterpret_cast<uint32_t*>(bp + 2048)[g * 4 + si] = sl4;
        }
        if (ib == 0) {
            uint32_t sh[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                uint32_t s = 0u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t ls = (uint32_t)((int)__ldg(reinterpret_cast<const int8_t*>(r4 + 512 + rr * 8 + k)) + 32);
                    s |= ((ls >> 4) & 3u) << (2 * k);
                }
                sh[rr] = s;
            }
            reinterpret_cast<uint2*>(bp + 2112)[g] = make_uint2(sh[0] | (sh[1] << 16), sh[2] | (sh[3] << 16));
            reinterpret_cast<uint2*>(bp + 2144)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 544));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_iq4_nl(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb_pair = K >> 6;
    const int nb32 = K >> 5;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb32 * 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b0 = warp * 8; b0 < nb_pair; b0 += 64) {
        const int bp_idx = b0 + ib;
        if (bp_idx >= nb_pair) continue;
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb_pair + (size_t)bp_idx) * 144;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint8_t* bp = tile_dst + (size_t)(bp_idx * 2 + half) * 288;
            const uint8_t* qp = r4 + half * 64;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t qw[4];
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int o = c * 4 + l;
                    qw[l] = (uint32_t)__ldg(qp + 0 * 16 + o) | ((uint32_t)__ldg(qp + 1 * 16 + o) << 8)
                          | ((uint32_t)__ldg(qp + 2 * 16 + o) << 16) | ((uint32_t)__ldg(qp + 3 * 16 + o) << 24);
                }
                reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            }
            reinterpret_cast<uint2*>(bp + 256)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 128 + half * 8));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_repack_r4_to_soa16_q2_0(
    const uint8_t* __restrict__ W_r4, uint8_t* __restrict__ W_soa16, int N, int K
) {
    const int tile = blockIdx.x;
    if (tile >= (N >> 4)) return;
    const int nb = K >> 6;
    uint8_t* tile_dst = W_soa16 + (size_t)tile * (size_t)nb * 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int ib = lane & 7;
    const int rg = tile * 4 + g;
    for (int b0 = warp * 8; b0 < nb; b0 += 64) {
        const int b = b0 + ib;
        if (b >= nb) continue;
        const uint8_t* r4 = W_r4 + ((size_t)rg * (size_t)nb + (size_t)b) * 72;
        uint8_t* bp = tile_dst + (size_t)b * 288;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t qw[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = c * 4 + l;
                qw[l] = (uint32_t)__ldg(r4 + 0 * 16 + o) | ((uint32_t)__ldg(r4 + 1 * 16 + o) << 8)
                      | ((uint32_t)__ldg(r4 + 2 * 16 + o) << 16) | ((uint32_t)__ldg(r4 + 3 * 16 + o) << 24);
            }
            reinterpret_cast<uint4*>(bp)[g * 4 + c] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        }
        reinterpret_cast<uint2*>(bp + 256)[g] = __ldg(reinterpret_cast<const uint2*>(r4 + 64));
    }
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_f32(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(__ldg(W + i), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_bf16(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const uint2 wv = __ldg(w2 + i);
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xffffu)), xv.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)), xv.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xffffu)), xv.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)), xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(bf16_to_f32(__ldg(W + i)), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_dot_vec_f16(
    const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const float* xr = X + (size_t)t * (size_t)K;
    const int k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const uint2 wv = __ldg(w2 + i);
        const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float4 xv = __ldg(x4 + i);
        acc = fmaf(w01.x, xv.x, acc);
        acc = fmaf(w01.y, xv.y, acc);
        acc = fmaf(w23.x, xv.z, acc);
        acc = fmaf(w23.y, xv.w, acc);
    }
    for (int i = (k4 << 2) + lane; i < K; i += 32) {
        acc = fmaf(__half2float(__ldg(W + i)), __ldg(xr + i), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[t] = acc;
}

__global__ void __launch_bounds__(256, 4) k_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ tok_ids,
    float* __restrict__ dst,
    int n_rows, int D
) {
    const int d4 = D >> 2;
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= n_rows * d4) return;
    const int row = idx4 / d4;
    const int col4 = idx4 - row * d4;
    const int t = __ldg(tok_ids + row);
    reinterpret_cast<float4*>(dst + (size_t)row * D)[col4] =
        __ldg(reinterpret_cast<const float4*>(src + (size_t)t * D) + col4);
}

}
