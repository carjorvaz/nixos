// Phase 3 `sm_75` (RTX 2080 Ti, TU102) full Hy4-Flash runtime kernels.
// Strictly sm_75 compatible: zero m16n8k16, zero bf16, zero cp.async, SMEM <= 17.5 KiB/CTA.

#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float round_f16_f32(float v) {
    return __half2float(__float2half(v));
}

__device__ __forceinline__ float block_sum_256(float v, float* sh) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    int w = threadIdx.x >> 5;
    int l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = (l < 8) ? sh[l] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        r += __shfl_xor_sync(0xFFFFFFFFu, r, off);
    }
    return __shfl_sync(0xFFFFFFFFu, r, 0);
}

// 1. S8_K embedding lookup -> broadcast identically to 4 streams x [M, 4, HID]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_embed_s8k_hc_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ x,
    int M,
    int HID
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tok = ids[m];
    int n_sb = HID >> 8;
    const uint8_t* row = W + (size_t)tok * n_sb * 262;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        int sb = d >> 8;
        int i = d & 255;
        int g = i >> 6;
        const uint8_t* blk = row + sb * 262;
        uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
        float v = (float)(int8_t)blk[6 + i] * eff;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            x[((size_t)m * 4 + h) * HID + d] = v;
        }
    }
}

// 2. RMSNorm rows: out[m, d] = x[m, d] * rsqrt(mean(x^2) + eps) * w[d]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    float* __restrict__ out,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* xr = x + (size_t)m * D;
    float* yr = out + (size_t)m * D;
    float ss = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = xr[d];
        ss += v * v;
    }
    ss = block_sum_256(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = xr[d] * inv * (w_opt ? w_opt[d] : 1.0f);
        yr[d] = fp16_round ? round_f16_f32(v) : v;
    }
}

// 3. In-place interleaved 64-dim RoPE: pair (2i, 2i+1). Grid (n_heads, M), Block (32).
extern "C" __global__ __launch_bounds__(32) void k_rope64_interleaved_f32(
    float* __restrict__ x,
    const int32_t* __restrict__ pos_arr,
    int row_stride,
    int offset_in_row,
    int head_stride,
    int n_heads,
    float theta,
    int M
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (h >= n_heads || m >= M || i >= 32) return;

    int pos = pos_arr[m];
    float freq = 1.0f / powf(theta, (float)(2 * i) / 64.0f);
    float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);

    float* p = x + (size_t)m * row_stride + (size_t)h * head_stride + offset_in_row;
    float x0 = p[2 * i];
    float x1 = p[2 * i + 1];
    p[2 * i] = x0 * cs - x1 * sn;
    p[2 * i + 1] = x0 * sn + x1 * cs;
}

// 4. Engram lookup dequant + per-head RMSNorm96. Grid (M), Block (512).
extern "C" __global__ __launch_bounds__(512) void k_engram_rows_f32(
    const uint8_t* __restrict__ raw_100,
    const float* __restrict__ lnw_16x96,
    const uint8_t* __restrict__ valid,
    float* __restrict__ er_out,
    int M
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int c = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    const uint8_t* row = raw_100 + ((size_t)m * 16 + c) * 100;
    float scale;
    memcpy(&scale, row, 4);

    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        v[j] = (float)(int8_t)row[4 + lane + 32 * j] * scale;
        ss += v[j] * v[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f);
    float vm = valid[(size_t)m * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int col = lane + 32 * j;
        er_out[(size_t)m * 1536 + c * 96 + col] = v[j] * inv * lnw_16x96[c * 96 + col] * vm;
    }
}

// 5. Engram gated apply across 4 residual streams. Grid (M, 4), Block (256).
// kv: [5][M][HID] fp32; kvb: [5][HID] fp32; egate: [4][HID] (nk * nq); pre_gamma: [HID]; hcs: [4][HID].
extern "C" __global__ __launch_bounds__(256) void k_engram_apply_f32(
    float* __restrict__ x,
    const float* __restrict__ kv,
    const float* __restrict__ kvb,
    const float* __restrict__ egate,
    const float* __restrict__ pre_gamma,
    const float* __restrict__ hcs,
    const uint8_t* __restrict__ valid,
    int M,
    int HID
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    int j = (int)blockIdx.y;
    if (m >= M || j >= 4) return;
    const float EPS = 1.1920929e-7f;

    float* xs = x + ((size_t)m * 4 + j) * HID;
    const float* key = kv + ((size_t)j * M + m) * HID;
    const float* val = kv + ((size_t)4 * M + m) * HID;

    float sx = 0.0f, sk = 0.0f, sv = 0.0f;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        float v = val[d] + kvb[4 * HID + d];
        sx += a * a;
        sk += k * k;
        sv += v * v;
    }
    sx = block_sum_256(sx, sh);
    sk = block_sum_256(sk, sh);
    sv = block_sum_256(sv, sh);
    float xi = rsqrtf(sx / (float)HID + EPS);
    float ki = rsqrtf(sk / (float)HID + EPS);
    float vi = rsqrtf(sv / (float)HID + EPS);

    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        dot += (a * xi) * (k * ki) * egate[j * HID + d];
    }
    dot = block_sum_256(dot, sh) / sqrtf((float)HID);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float gate = sigmoidf_(dot < 0.0f ? -mag : mag);

    int anyv = 0;
    for (int c = 0; c < 16; ++c) {
        anyv |= valid[(size_t)m * 16 + c] ? 1 : 0;
    }
    if (!anyv) return;

    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        float v = val[d] + kvb[4 * HID + d];
        xs[d] += (v * vi * pre_gamma[d]) * (gate + hcs[j * HID + d]);
    }
}

// 6a. Write MLA KV slot as FP16 [576 x uint16_t = 1152 B/slot]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_kv_write_paged_f16(
    const float* __restrict__ kv_a,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ cache_f16,
    const int32_t* __restrict__ phys_slots,
    const int32_t* __restrict__ pos_arr,
    int M,
    float theta,
    float eps
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = kv_a + (size_t)m * 576;
    float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    float ss = block_sum_256(v0 * v0 + v1 * v1, sh);
    float inv = rsqrtf(ss / 512.0f + eps);

    int slot = phys_slots[m];
    uint16_t* dst = cache_f16 + (size_t)slot * 576;
    dst[2 * tid] = __half_as_ushort(__float2half(v0 * inv * norm_w[2 * tid]));
    dst[2 * tid + 1] = __half_as_ushort(__float2half(v1 * inv * norm_w[2 * tid + 1]));

    if (tid < 32) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        float ang = (float)pos_arr[m] * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float k0 = row[512 + 2 * tid], k1 = row[512 + 2 * tid + 1];
        dst[512 + 2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
        dst[512 + 2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
    }
}

// 6b. Write MLA KV slot as Q8 [512 i8 | 8 fp16 scales | 64 fp16 k_pe = 656 B/slot]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_kv_write_paged_q8(
    const float* __restrict__ kv_a,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ cache_q8,
    const int32_t* __restrict__ phys_slots,
    const int32_t* __restrict__ pos_arr,
    int M,
    float theta,
    float eps
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float* row = kv_a + (size_t)m * 576;
    float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    float ss = block_sum_256(v0 * v0 + v1 * v1, sh);
    float inv = rsqrtf(ss / 512.0f + eps);

    float x0 = v0 * inv * norm_w[2 * tid];
    float x1 = v1 * inv * norm_w[2 * tid + 1];
    float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(x0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(x1 * inv_sc)));

    int slot = phys_slots[m];
    uint8_t* dst = cache_q8 + (size_t)slot * 656;
    ((int8_t*)dst)[2 * tid] = (int8_t)q0;
    ((int8_t*)dst)[2 * tid + 1] = (int8_t)q1;
    if ((tid & 31) == 0) {
        reinterpret_cast<uint16_t*>(dst + 512)[tid >> 5] = __half_as_ushort(__float2half(sc));
    }

    if (tid < 32) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        float ang = (float)pos_arr[m] * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float k0 = row[512 + 2 * tid], k1 = row[512 + 2 * tid + 1];
        uint16_t* kpe = reinterpret_cast<uint16_t*>(dst + 528);
        kpe[2 * tid] = __half_as_ushort(__float2half(k0 * cs - k1 * sn));
        kpe[2 * tid + 1] = __half_as_ushort(__float2half(k0 * sn + k1 * cs));
    }
}

// 7a. Shared S_K superblock element decoder (matches ti-cpu S3_K..S8_K bit layouts).
__device__ __forceinline__ int sk_sb_bytes(int code_id) {
    return (code_id == 3) ? 102
         : (code_id == 4) ? 134
         : (code_id == 5) ? 166
         : (code_id == 6) ? 198
         : 262;
}

__device__ __forceinline__ float sk_half_bias(int code_id) {
    return (code_id == 3) ? 3.5f
         : (code_id == 4) ? 7.5f
         : (code_id == 5) ? 15.5f
         : (code_id == 6) ? 31.5f
         : 0.0f;
}

__device__ __forceinline__ float sk_decode_elem(
    const uint8_t* blk,
    int code_id,
    float half_bias,
    int i,
    float eff
) {
    const uint8_t* pl = blk + 6;
    if (code_id == 8) {
        return (float)(int8_t)pl[i] * eff;
    } else if (code_id == 3) {
        int q2 = (pl[i >> 2] >> ((i & 3) * 2)) & 3;
        int hb = (pl[64 + (i >> 3)] >> (i & 7)) & 1;
        return ((float)(q2 | (hb << 2)) - half_bias) * eff;
    } else {
        uint8_t nb = pl[i >> 1];
        int q = (i & 1) ? ((nb >> 4) & 0x0F) : (nb & 0x0F);
        if (code_id == 5) {
            q |= ((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4;
        } else if (code_id == 6) {
            q |= ((pl[128 + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4;
        }
        return ((float)q - half_bias) * eff;
    }
}

// 7. Dequantize S_K [N, K] matrix into FP32 [N, K] (used for kv_b_proj scratch). Grid (N), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dequant_sk_matrix_f32(
    const uint8_t* __restrict__ W,
    float* __restrict__ out,
    int N,
    int K,
    int code_id
) {
    int r = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    if (r >= N) return;
    int n_sb = K >> 8;
    int sb_bytes = sk_sb_bytes(code_id);
    float half_bias = sk_half_bias(code_id);

    const uint8_t* row = W + (size_t)r * n_sb * sb_bytes;
    int g = i >> 6;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row + s * sb_bytes;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] / 255.0f);
        out[(size_t)r * K + s * 256 + i] = sk_decode_elem(blk, code_id, half_bias, i, eff);
    }
}

// 7b. Dequantize S_K [N, K] matrix into FP16 [N, K] (reusable cuBLAS prefill staging). Grid (N), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dequant_sk_matrix_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    int r = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    if (r >= N) return;
    int n_sb = K >> 8;
    int sb_bytes = sk_sb_bytes(code_id);
    float half_bias = sk_half_bias(code_id);

    const uint8_t* row = W + (size_t)r * n_sb * sb_bytes;
    int g = i >> 6;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row + s * sb_bytes;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] / 255.0f);
        float wv = sk_decode_elem(blk, code_id, half_bias, i, eff);
        out_f16[(size_t)r * K + s * 256 + i] = __half_as_ushort(__float2half(wv));
    }
}

// 7c. Dequantize Q8_ROW ([N f32 scales] | [N*K i8]) into FP16 [N, K]. Grid ((N*K+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dequant_q8row_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)N * K;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)K);
    const float* scales = reinterpret_cast<const float*>(W);
    const int8_t* qs = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
    out_f16[idx] = __half_as_ushort(__float2half((float)qs[idx] * scales[r]));
}

// 7d. Cast FP32 buffer [n] -> FP16 [n]. Grid ((n+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= n) return;
    dst[idx] = __half_as_ushort(__float2half(src[idx]));
}

// 8. MLA prep_q: qa[m, h, 0..512] = q_nope @ wk_b[h], qa[m, h, 512..576] = rope64(q_pe). Grid (NH, M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_mla_prep_q_f32(
    const float* __restrict__ q_b,
    const float* __restrict__ kv_b_f32,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    __shared__ float qs[192];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
    if (tid < 192) {
        qs[tid] = qb_h[tid];
    }
    __syncthreads();

    const float* wk = kv_b_f32 + (size_t)h * 448 * 512;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = 0; i < 192; ++i) {
        float qv = qs[i];
        acc0 += qv * wk[(size_t)i * 512 + 2 * tid];
        acc1 += qv * wk[(size_t)i * 512 + 2 * tid + 1];
    }
    float* qa_h = qa + ((size_t)m * NH + h) * 576;
    qa_h[2 * tid] = fp16_round ? round_f16_f32(acc0) : acc0;
    qa_h[2 * tid + 1] = fp16_round ? round_f16_f32(acc1) : acc1;

    if (tid < 32) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        float ang = (float)pos_arr[m] * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float q0 = qb_h[192 + 2 * tid];
        float q1 = qb_h[192 + 2 * tid + 1];
        float r0 = q0 * cs - q1 * sn;
        float r1 = q0 * sn + q1 * cs;
        qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
        qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
    }
}

// 8b. Fused S_K / F32 MLA prep_q directly on compressed kv_b_proj (skips 58.7 MB scratch write/read).
// Grid (NH, M), Block (256), SMEM = 768 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_prep_q_sk(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ kv_b_raw,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round,
    int code_id
) {
    __shared__ float qs[192];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
    if (tid < 192) {
        qs[tid] = qb_h[tid];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    if (code_id == 0) {
        const float* wk = reinterpret_cast<const float*>(kv_b_raw) + (size_t)h * 448 * 512;
        for (int i = 0; i < 192; ++i) {
            float qv = qs[i];
            acc0 += qv * wk[(size_t)i * 512 + tid];
            acc1 += qv * wk[(size_t)i * 512 + 256 + tid];
        }
    } else {
        int sb_bytes = sk_sb_bytes(code_id);
        float half_bias = sk_half_bias(code_id);
        int g = tid >> 6;
        size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wk = kv_b_raw + (size_t)h * 448 * row_bytes;
        for (int i = 0; i < 192; ++i) {
            float qv = qs[i];
            const uint8_t* b0 = wk + (size_t)i * row_bytes;
            const uint8_t* b1 = b0 + sb_bytes;
            uint16_t dh0 = (uint16_t)b0[0] | ((uint16_t)b0[1] << 8);
            uint16_t dh1 = (uint16_t)b1[0] | ((uint16_t)b1[1] << 8);
            float e0 = fp16_bits_to_f32(dh0) * ((float)b0[2 + g] / 255.0f);
            float e1 = fp16_bits_to_f32(dh1) * ((float)b1[2 + g] / 255.0f);
            acc0 += qv * sk_decode_elem(b0, code_id, half_bias, tid, e0);
            acc1 += qv * sk_decode_elem(b1, code_id, half_bias, tid, e1);
        }
    }
    float* qa_h = qa + ((size_t)m * NH + h) * 576;
    qa_h[tid] = fp16_round ? round_f16_f32(acc0) : acc0;
    qa_h[256 + tid] = fp16_round ? round_f16_f32(acc1) : acc1;

    if (tid < 32) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        float ang = (float)pos_arr[m] * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float q0 = qb_h[192 + 2 * tid];
        float q1 = qb_h[192 + 2 * tid + 1];
        float r0 = q0 * cs - q1 * sn;
        float r1 = q0 * sn + q1 * cs;
        qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
        qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
    }
}

// 9. Paged / SWA MLA online-sink attention (FP16 or Q8 cache). Grid (NH, M), Block (256), SMEM = 2336 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_paged_attn_f32(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M
) {
    __shared__ float sq[576];
    __shared__ float sh[8];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    for (int i = tid; i < 576; i += 256) sq[i] = qrow[i];
    __syncthreads();

    int slen = seq_lens[m];
    int pos = slen - 1;
    int lo = is_swa ? max(0, pos + 1 - window) : 0;

    float max_s = sinks[h];
    float l = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const float scale = 0.0625f;

    for (int kp = lo; kp <= pos; ++kp) {
        int slot;
        if (is_swa) {
            int swa_ring = block_tables ? block_tables[(size_t)m * max_blocks] : 0;
            slot = swa_ring * window + (kp % window);
        } else {
            int blk = block_tables[(size_t)m * max_blocks + (kp / block_size)];
            slot = blk * block_size + (kp % block_size);
        }

        float k0 = 0.0f, k1 = 0.0f, p0 = 0.0f, p1 = 0.0f;
        if (kv_q8) {
            const uint8_t* row = cache + (size_t)slot * 656;
            const int8_t* qs = reinterpret_cast<const int8_t*>(row);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            float sc = fp16_bits_to_f32(sc16[tid >> 5]);
            k0 = (float)qs[2 * tid] * sc;
            k1 = (float)qs[2 * tid + 1] * sc;
            if (tid < 32) {
                const uint16_t* kpe = reinterpret_cast<const uint16_t*>(row + 528);
                p0 = fp16_bits_to_f32(kpe[2 * tid]);
                p1 = fp16_bits_to_f32(kpe[2 * tid + 1]);
            }
        } else {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(cache + (size_t)slot * 1152);
            k0 = fp16_bits_to_f32(row[2 * tid]);
            k1 = fp16_bits_to_f32(row[2 * tid + 1]);
            if (tid < 32) {
                p0 = fp16_bits_to_f32(row[512 + 2 * tid]);
                p1 = fp16_bits_to_f32(row[512 + 2 * tid + 1]);
            }
        }

        float pd = sq[2 * tid] * k0 + sq[2 * tid + 1] * k1;
        if (tid < 32) {
            pd += sq[512 + 2 * tid] * p0 + sq[512 + 2 * tid + 1] * p1;
        }
        float s = block_sum_256(pd, sh) * scale;
        float nm = fmaxf(max_s, s);
        float corr = expf(max_s - nm);
        float w = expf(s - nm);
        l = l * corr + w;
        max_s = nm;
        acc0 = acc0 * corr + w * k0;
        acc1 = acc1 * corr + w * k1;
    }

    float inv_l = 1.0f / l;
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    float c0 = acc0 * inv_l;
    float c1 = acc1 * inv_l;
    dst[2 * tid] = fp16_round ? round_f16_f32(c0) : c0;
    dst[2 * tid + 1] = fp16_round ? round_f16_f32(c1) : c1;
}

// 10. MLA v_up + sigmoid(gate): o[m, h, j] = dot(wv_b[h, j, :], ctx[m, h, :]) * sigmoid(gate[m, h, j]).
// Grid (NH, M), Block (256), SMEM = 2048 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_vup_gate_f32(
    const float* __restrict__ ctx,
    const float* __restrict__ kv_b_f32,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round
) {
    __shared__ float sctx[512];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int j = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* ch = ctx + ((size_t)m * NH + h) * 512;
    sctx[j] = ch[j];
    sctx[256 + j] = ch[256 + j];
    __syncthreads();

    const float* wv = kv_b_f32 + ((size_t)h * 448 + 192 + j) * 512;
    float acc = 0.0f;
    for (int d = 0; d < 512; ++d) {
        acc += wv[d] * sctx[d];
    }
    size_t gi = ((size_t)m * NH + h) * 256 + j;
    float val = acc * sigmoidf_(gate[gi]);
    o_out[gi] = fp16_round ? round_f16_f32(val) : val;
}

// 10b. Fused S_K / F32 MLA v_up + sigmoid(gate) directly on compressed kv_b_proj.
// Grid (NH, M), Block (256), SMEM = 2048 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_vup_gate_sk(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    __shared__ float sctx[512];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int j = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* ch = ctx + ((size_t)m * NH + h) * 512;
    sctx[j] = ch[j];
    sctx[256 + j] = ch[256 + j];
    __syncthreads();

    float acc = 0.0f;
    if (code_id == 0) {
        const float* wv = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j) * 512;
        for (int d = 0; d < 512; ++d) {
            acc += wv[d] * sctx[d];
        }
    } else {
        int sb_bytes = sk_sb_bytes(code_id);
        float half_bias = sk_half_bias(code_id);
        size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wrow = kv_b_raw + ((size_t)h * 448 + 192 + j) * row_bytes;
        for (int s = 0; s < 2; ++s) {
            const uint8_t* blk = wrow + (size_t)s * sb_bytes;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float base_d = fp16_bits_to_f32(dh) / 255.0f;
            float eff[4];
            eff[0] = base_d * (float)blk[2];
            eff[1] = base_d * (float)blk[3];
            eff[2] = base_d * (float)blk[4];
            eff[3] = base_d * (float)blk[5];
            int s_off = s * 256;
            for (int d = 0; d < 256; ++d) {
                acc += sk_decode_elem(blk, code_id, half_bias, d, eff[d >> 6]) * sctx[s_off + d];
            }
        }
    }
    size_t gi = ((size_t)m * NH + h) * 256 + j;
    float val = acc * sigmoidf_(gate[gi]);
    o_out[gi] = fp16_round ? round_f16_f32(val) : val;
}

// 11a. Unclamped SwiGLU: out[i] = silu(g[i]) * u[i].
extern "C" __global__ void k_swiglu_unclamped_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float gv = g[i];
    out[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

// 11b. Clamped SwiGLU / fp16 smooth_q divisor for LatentMoE experts.
extern "C" __global__ void k_swiglu_clamp_div_sq_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    const uint16_t* __restrict__ sq_fp16,
    float* __restrict__ out,
    int n,
    int d_mod,
    float limit
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float gv = g[i];
    float si = fminf(gv / (1.0f + expf(-gv)), limit);
    float uv = fmaxf(-limit, fminf(limit, u[i]));
    float sq = fp16_bits_to_f32(sq_fp16[i % d_mod]);
    out[i] = (si * uv) / sq;
}

// 12. Router Top-16 (`E = 512`, tie-break lower index, renorm * scale). Grid (M), Block (256), SMEM = 4160 B.
extern "C" __global__ __launch_bounds__(256) void k_router_topk16_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int K,
    float scale,
    int M
) {
    __shared__ float sp[512];
    __shared__ float ss[512];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ int chosen[16];

    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* lg = logits + (size_t)m * E;
    for (int e = (int)threadIdx.x; e < E; e += 256) {
        float p = sigmoidf_(lg[e]);
        sp[e] = p;
        ss[e] = p + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = (int)threadIdx.x; e < E; e += 256) {
            float v = ss[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        int wv = (int)threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
            rv[wv] = bv;
            ri[wv] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b2 = rv[0];
            int i2 = ri[0];
            for (int q = 1; q < 8; ++q) {
                if (rv[q] > b2 || (rv[q] == b2 && ri[q] < i2)) {
                    b2 = rv[q];
                    i2 = ri[q];
                }
            }
            if ((unsigned)i2 >= (unsigned)E) i2 = 0;
            chosen[k] = i2;
            ss[i2] = -3.0e38f;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sp[chosen[k]];
        float inv = scale / (sum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            idx_out[(size_t)m * K + k] = chosen[k];
            w_out[(size_t)m * K + k] = sp[chosen[k]] * inv;
        }
    }
}

// 13. Deterministic slot-ordered combine of GPU expert pairs + optional CPU miss output. Grid (M, (D+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_gpu_expert_accumulate_f32(
    const float* __restrict__ y_pairs,
    const int32_t* __restrict__ pos_of,
    const float* __restrict__ weights,
    const float* __restrict__ cpu_add_opt,
    float* __restrict__ z_out,
    int M,
    int top_k,
    int D
) {
    int m = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (m >= M || d >= D) return;

    float acc = cpu_add_opt ? cpu_add_opt[(size_t)m * D + d] : 0.0f;
    for (int s = 0; s < top_k; ++s) {
        int p = pos_of[(size_t)m * top_k + s];
        if (p >= 0) {
            acc += weights[(size_t)m * top_k + s] * y_pairs[(size_t)p * D + d];
        }
    }
    z_out[(size_t)m * D + d] = acc;
}

// 14. Argmax over logits [M, V] -> out_ids [M]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_argmax_f32(
    const float* __restrict__ logits,
    int V,
    int M,
    int32_t* __restrict__ out_ids
) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;

    float bv = -3.0e38f;
    int bi = 0;
    for (int i = (int)threadIdx.x; i < V; i += 256) {
        float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0];
        int i2 = si[0];
        for (int q = 1; q < 8; ++q) {
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) {
                b2 = sv[q];
                i2 = si[q];
            }
        }
        out_ids[m] = i2;
    }
}
