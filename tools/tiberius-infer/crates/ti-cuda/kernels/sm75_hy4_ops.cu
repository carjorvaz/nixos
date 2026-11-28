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

// 8b. Fused S_K / F32 MLA prep_q directly on compressed kv_b_proj, batch-tiled across M <= 8.
// Grid (NH, 1), Block (256), SMEM = 6144 B (qs[8][192]).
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
    __shared__ float qs[8][192];
    int h = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (h >= NH || M <= 0 || M > 8) return;

    if (tid < 192) {
        for (int m = 0; m < M; ++m) {
            qs[m][tid] = q_b[((size_t)m * NH + h) * 256 + tid];
        }
    }
    __syncthreads();

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (code_id == 0) {
        const float* wk = reinterpret_cast<const float*>(kv_b_raw) + (size_t)h * 448 * 512;
        for (int i = 0; i < 192; ++i) {
            float w0 = wk[(size_t)i * 512 + tid];
            float w1 = wk[(size_t)i * 512 + 256 + tid];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * w0;
                    acc1[m] += qv * w1;
                }
            }
        }
    } else {
        int sb_bytes = sk_sb_bytes(code_id);
        float half_bias = sk_half_bias(code_id);
        int g = tid >> 6;
        size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wk = kv_b_raw + (size_t)h * 448 * row_bytes;
        for (int i = 0; i < 192; ++i) {
            const uint8_t* b0 = wk + (size_t)i * row_bytes;
            const uint8_t* b1 = b0 + sb_bytes;
            uint16_t dh0 = (uint16_t)b0[0] | ((uint16_t)b0[1] << 8);
            uint16_t dh1 = (uint16_t)b1[0] | ((uint16_t)b1[1] << 8);
            float e0 = fp16_bits_to_f32(dh0) * ((float)b0[2 + g] / 255.0f);
            float e1 = fp16_bits_to_f32(dh1) * ((float)b1[2 + g] / 255.0f);
            float w0 = sk_decode_elem(b0, code_id, half_bias, tid, e0);
            float w1 = sk_decode_elem(b1, code_id, half_bias, tid, e1);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * w0;
                    acc1[m] += qv * w1;
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float* qa_h = qa + ((size_t)m * NH + h) * 576;
        qa_h[tid] = fp16_round ? round_f16_f32(acc0[m]) : acc0[m];
        qa_h[256 + tid] = fp16_round ? round_f16_f32(acc1[m]) : acc1[m];
        if (tid < 32) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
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
}

// 9. Key-parallel 8-warp FlashDecoding paged / SWA MLA online-sink attention (FP16 or Q8 cache).
// Grid (NH, M), Block (256), SMEM = 10560 B (<= 17.5 KiB). Zero barriers inside key loop.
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
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    for (int i = tid; i < 576; i += 256) sq[i] = qrow[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int slen = seq_lens[m];
    int pos = slen - 1;
    int lo = is_swa ? max(0, pos + 1 - window) : 0;

    float max_s = (warp == 0) ? sinks[h] : -3.0e38f;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    const float scale = 0.0625f;
    int swa_ring = (is_swa && block_tables) ? block_tables[(size_t)m * max_blocks] : 0;
    const int32_t* bt_row = (!is_swa && block_tables) ? (block_tables + (size_t)m * max_blocks) : nullptr;

    for (int kp = lo + warp; kp <= pos; kp += 8) {
        int slot = is_swa
            ? (swa_ring * window + (kp % window))
            : (bt_row[kp / block_size] * block_size + (kp % block_size));

        float kv[16];
        float p0, p1;
        if (kv_q8) {
            const uint8_t* row = cache + (size_t)slot * 656;
            const int8_t* qs = reinterpret_cast<const int8_t*>(row);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            const uint16_t* kpe = reinterpret_cast<const uint16_t*>(row + 528);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                float sc = fp16_bits_to_f32(sc16[g]);
                kv[2 * g] = (float)qs[lane + 64 * g] * sc;
                kv[2 * g + 1] = (float)qs[lane + 64 * g + 32] * sc;
            }
            p0 = fp16_bits_to_f32(kpe[lane]);
            p1 = fp16_bits_to_f32(kpe[32 + lane]);
        } else {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(cache + (size_t)slot * 1152);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                kv[r] = fp16_bits_to_f32(row[lane + 32 * r]);
            }
            p0 = fp16_bits_to_f32(row[512 + lane]);
            p1 = fp16_bits_to_f32(row[544 + lane]);
        }

        float pd = sq[512 + lane] * p0 + sq[544 + lane] * p1;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            pd += sq[lane + 32 * r] * kv[r];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);
        }

        float s = pd * scale;
        float nm = fmaxf(max_s, s);
        float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
        float w = expf(s - nm);
        l = l * corr + w;
        max_s = nm;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            acc[r] = acc[r] * corr + w * kv[r];
        }
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        wacc[warp][lane + 32 * r] = acc[r];
    }
    __syncthreads();

    float gm = wm[0];
    for (int w = 1; w < 8; ++w) {
        if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
    }
    float gl = 0.0f;
    float sum0 = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (wl[w] > 0.0f) {
            float e = expf(wm[w] - gm);
            gl += wl[w] * e;
            sum0 += wacc[w][tid] * e;
        }
    }
    float inv_gl = 1.0f / gl;
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    float c0 = sum0 * inv_gl;
    dst[tid] = fp16_round ? round_f16_f32(c0) : c0;
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        wacc[warp][lane + 32 * r] = acc[8 + r];
    }
    __syncthreads();

    float sum1 = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (wl[w] > 0.0f) {
            sum1 += wacc[w][tid] * expf(wm[w] - gm);
        }
    }
    float c1 = sum1 * inv_gl;
    dst[256 + tid] = fp16_round ? round_f16_f32(c1) : c1;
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

// 10b. Warp-coalesced S_K / F32 MLA v_up + sigmoid(gate), batch-tiled for M <= 8.
// Grid (64, NH), Block (128) = 4 warps/CTA (1 warp per output row j), SMEM = 16384 B (sctx[8][512]).
extern "C" __global__ __launch_bounds__(128) void k_mla_vup_gate_sk(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    __shared__ float sctx[8][512];
    int h = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int j = (int)blockIdx.x * 4 + warp_id;
    if (h >= NH || M <= 0 || M > 8) return;

    for (int m = 0; m < M; ++m) {
        const float* ch = ctx + ((size_t)m * NH + h) * 512;
        for (int d = tid; d < 512; d += 128) {
            sctx[m][d] = ch[d];
        }
    }
    __syncthreads();
    if (j >= 256) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (code_id == 0) {
        const float* wv = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j) * 512;
        for (int k = 0; k < 16; ++k) {
            int d = lane + 32 * k;
            float w = wv[d];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) acc[m] += w * sctx[m][d];
            }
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
            for (int k = 0; k < 8; ++k) {
                int d = lane + 32 * k;
                float w = sk_decode_elem(blk, code_id, half_bias, d, eff[d >> 6]);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) acc[m] += w * sctx[m][s_off + d];
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], o);
        }
        if (lane == 0) {
            size_t gi = ((size_t)m * NH + h) * 256 + j;
            float val = acc[m] * sigmoidf_(gate[gi]);
            o_out[gi] = fp16_round ? round_f16_f32(val) : val;
        }
    }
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

// 15. Gather rows by index: dst[r, 0..D] = src[tok_idx[r], 0..D]. Grid (M_out, (D+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ dst,
    int M_out,
    int D
) {
    int r = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (r >= M_out || d >= D) return;
    int tok = tok_idx[r];
    dst[(size_t)r * D + d] = src[(size_t)tok * D + d];
}

// 16. Write RoPE(q_b[m, h, 192..256]) -> qa_f32[m, h, 512..576] and optionally pack head-major
// Q_f16 [(h * M + m) * 576 + d] when q_f16_hm != nullptr. Grid (NH, M), Block (256), SMEM = 0 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_pack_q_rope_f16(
    float* __restrict__ qa_f32,
    const float* __restrict__ q_b,
    const int32_t* __restrict__ pos_arr,
    uint16_t* __restrict__ q_f16_hm,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    float* qa_h = qa_f32 + ((size_t)m * NH + h) * 576;
    uint16_t* dst = q_f16_hm ? (q_f16_hm + ((size_t)h * M + m) * 576) : nullptr;
    if (dst) {
        float q0 = qa_h[tid];
        float q1 = qa_h[256 + tid];
        dst[tid] = __half_as_ushort(__float2half(fp16_round ? round_f16_f32(q0) : q0));
        dst[256 + tid] = __half_as_ushort(__float2half(fp16_round ? round_f16_f32(q1) : q1));
    }

    if (tid < 32) {
        const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        float ang = (float)pos_arr[m] * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float v0 = qb_h[192 + 2 * tid];
        float v1 = qb_h[192 + 2 * tid + 1];
        float r0 = v0 * cs - v1 * sn;
        float r1 = v0 * sn + v1 * cs;
        qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
        qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        if (dst) {
            dst[512 + 2 * tid] = __half_as_ushort(__float2half(r0));
            dst[512 + 2 * tid + 1] = __half_as_ushort(__float2half(r1));
        }
    }
}

// 17. Initialize FlashAttention running softmax state and zero ctx. Grid (NH, M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_mla_init_state_f32(
    const float* __restrict__ sinks,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ ctx,
    int NH,
    int M
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;
    if (tid == 0) {
        m_state[(size_t)h * M + m] = sinks[h];
        l_state[(size_t)h * M + m] = 1.0f;
    }
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = 0.0f;
    dst[256 + tid] = 0.0f;
}

// 18. Gather & dequantize k_len contiguous KV slots [tile_start..tile_start+k_len] -> K_tile_f16 [k_len, 576].
// When is_swa && stage_opt != nullptr && kp >= stage_p0, reads staged rows from stage_opt[kp - stage_p0]
// so prefill chunks >= SWA window (or crossing pos % window == 0) never overwrite live ring history.
// Grid (k_len), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_kv_gather_f16(
    const uint8_t* __restrict__ cache,
    uint16_t* __restrict__ k_tile_f16,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ stage_opt,
    int stage_p0,
    int swa_ring,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int tile_start,
    int k_len
) {
    int j = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (j >= k_len) return;
    int kp = tile_start + j;
    const uint8_t* row;
    if (is_swa && stage_opt != nullptr && kp >= stage_p0) {
        size_t rb = kv_q8 ? 656 : 1152;
        row = stage_opt + (size_t)(kp - stage_p0) * rb;
    } else {
        int slot = is_swa
            ? (swa_ring * window + (kp % window))
            : (block_table[kp / block_size] * block_size + (kp % block_size));
        size_t rb = kv_q8 ? 656 : 1152;
        row = cache + (size_t)slot * rb;
    }

    uint16_t* dst = k_tile_f16 + (size_t)j * 576;
    if (kv_q8) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(row);
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
        float sc = fp16_bits_to_f32(sc16[tid >> 5]);
        dst[2 * tid] = __half_as_ushort(__float2half((float)qs[2 * tid] * sc));
        dst[2 * tid + 1] = __half_as_ushort(__float2half((float)qs[2 * tid + 1] * sc));
        if (tid < 32) {
            const uint16_t* kpe = reinterpret_cast<const uint16_t*>(row + 528);
            dst[512 + 2 * tid] = kpe[2 * tid];
            dst[512 + 2 * tid + 1] = kpe[2 * tid + 1];
        }
    } else {
        const uint16_t* row16 = reinterpret_cast<const uint16_t*>(row);
        dst[2 * tid] = row16[2 * tid];
        dst[2 * tid + 1] = row16[2 * tid + 1];
        if (tid < 32) {
            dst[512 + 2 * tid] = row16[512 + 2 * tid];
            dst[512 + 2 * tid + 1] = row16[512 + 2 * tid + 1];
        }
    }
}

// 18b. Commit staged SWA KV rows stage[sub_m, slot_bytes] -> swa_kv[phys_swa[r] * slot_bytes].
// Grid (sub_m), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_swa_commit_stage(
    const uint8_t* __restrict__ stage,
    uint8_t* __restrict__ swa_kv,
    const int32_t* __restrict__ phys_swa,
    int sub_m,
    int slot_bytes
) {
    int r = (int)blockIdx.x;
    if (r >= sub_m) return;
    const uint8_t* src = stage + (size_t)r * slot_bytes;
    uint8_t* dst = swa_kv + (size_t)phys_swa[r] * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

// 18c. Zero FP32 buffer dst[0..n]. Grid ((n+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_zero_f32(
    float* __restrict__ dst,
    int n
) {
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < n) dst[i] = 0.0f;
}

// 18d. Scatter-add one expert's output y_exp[mg, D] into z_out[tok_idx[r], :] with weight tok_w[r].
// Safe without atomics because Hy4 top-16 router selects distinct experts per token (no duplicate tok_idx[r] within one expert).
// Grid (mg, (D+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_expert_scatter_add_f32(
    const float* __restrict__ y_exp,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ z_out,
    int mg,
    int D
) {
    int r = (int)blockIdx.x;
    int d = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (r >= mg || d >= D) return;
    int tok = tok_idx[r];
    z_out[(size_t)tok * D + d] += tok_w[r] * y_exp[(size_t)r * D + d];
}

// 19. Tile causal+SWA mask + online softmax over S_tile[hc, M, k_len] -> P_tile[hc, M, k_len] (F16).
// Grid (hc, M), Block (256), SMEM = 32 B.
extern "C" __global__ __launch_bounds__(256) void k_mla_tile_softmax_f32_f16(
    const float* __restrict__ s_tile,
    uint16_t* __restrict__ p_tile,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ tile_corr,
    int h0,
    int hc,
    int M,
    int k_len,
    int tile_start,
    int p0,
    int is_swa,
    int window
) {
    __shared__ float sh[8];
    __shared__ float s_nm;
    int h_rel = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h_rel >= hc || m >= M) return;

    int h = h0 + h_rel;
    int q_pos = p0 + m;
    size_t row_off = ((size_t)h_rel * M + m) * k_len;
    const float* s_row = s_tile + row_off;
    uint16_t* p_row = p_tile + row_off;

    float tmax = -3.0e38f;
    for (int j = tid; j < k_len; j += 256) {
        int kp = tile_start + j;
        if (kp <= q_pos && (!is_swa || kp + window > q_pos)) {
            tmax = fmaxf(tmax, s_row[j]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o));
    }
    if ((tid & 31) == 0) sh[tid >> 5] = tmax;
    __syncthreads();
    if (tid == 0) {
        float bm = sh[0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, sh[w]);
        s_nm = bm;
    }
    __syncthreads();

    float row_tmax = s_nm;
    if (row_tmax <= -1.0e37f) {
        if (tid == 0) tile_corr[(size_t)h_rel * M + m] = 1.0f;
        uint16_t hz = __half_as_ushort(__float2half(0.0f));
        for (int j = tid; j < k_len; j += 256) p_row[j] = hz;
        return;
    }

    float old_m = m_state[(size_t)h * M + m];
    float nm = fmaxf(old_m, row_tmax);
    float lsum = 0.0f;
    uint16_t hz = __half_as_ushort(__float2half(0.0f));
    for (int j = tid; j < k_len; j += 256) {
        int kp = tile_start + j;
        if (kp <= q_pos && (!is_swa || kp + window > q_pos)) {
            float p = expf(s_row[j] - nm);
            lsum += p;
            p_row[j] = __half_as_ushort(__float2half(p));
        } else {
            p_row[j] = hz;
        }
    }
    float tile_l = block_sum_256(lsum, sh);
    if (tid == 0) {
        float corr = expf(old_m - nm);
        m_state[(size_t)h * M + m] = nm;
        l_state[(size_t)h * M + m] = l_state[(size_t)h * M + m] * corr + tile_l;
        tile_corr[(size_t)h_rel * M + m] = corr;
    }
}

// 20. Accumulate ctx[m, h0+h_rel, :] = ctx * tile_corr + ctx_tile[h_rel, m, :]. Grid (hc, M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_mla_accum_ctx_tile_f32(
    float* __restrict__ ctx,
    const float* __restrict__ ctx_tile,
    const float* __restrict__ tile_corr,
    int h0,
    int hc,
    int NH,
    int M
) {
    int h_rel = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h_rel >= hc || m >= M) return;

    float corr = tile_corr[(size_t)h_rel * M + m];
    float* dst = ctx + ((size_t)m * NH + (h0 + h_rel)) * 512;
    const float* src = ctx_tile + ((size_t)h_rel * M + m) * 512;
    dst[tid] = dst[tid] * corr + src[tid];
    dst[256 + tid] = dst[256 + tid] * corr + src[256 + tid];
}

// 21. Finalize ctx[m, h, d] /= l_state[h, m] and write FP16 [m, h, d]. Grid (NH, M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_mla_finalize_ctx_f16(
    const float* __restrict__ ctx,
    const float* __restrict__ l_state,
    uint16_t* __restrict__ ctx_f16,
    int NH,
    int M,
    int fp16_round
) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    float inv_l = 1.0f / l_state[(size_t)h * M + m];
    size_t off = ((size_t)m * NH + h) * 512;
    float c0 = ctx[off + tid] * inv_l;
    float c1 = ctx[off + 256 + tid] * inv_l;
    if (fp16_round) {
        c0 = round_f16_f32(c0);
        c1 = round_f16_f32(c1);
    }
    ctx_f16[off + tid] = __half_as_ushort(__float2half(c0));
    ctx_f16[off + 256 + tid] = __half_as_ushort(__float2half(c1));
}

// 22. Multiply out[i] *= sigmoid(gate[i]) (optional fp16_round). Grid ((n+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_mul_sigmoid_gate_f32(
    float* __restrict__ o_out,
    const float* __restrict__ gate,
    int n,
    int fp16_round
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float val = o_out[i] * sigmoidf_(gate[i]);
    o_out[i] = fp16_round ? round_f16_f32(val) : val;
}

// 23. Single-stream S8_K embedding lookup out[M, HID] (for DFly2). Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_embed_s8k_f32(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int M,
    int HID
) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tok = ids[m];
    int n_sb = HID >> 8;
    const uint8_t* row = W + (size_t)tok * n_sb * 262;
    float* dst = out + (size_t)m * HID;
    for (int d = (int)threadIdx.x; d < HID; d += 256) {
        int sb = d >> 8;
        int i = d & 255;
        int g = i >> 6;
        const uint8_t* blk = row + sb * 262;
        uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
        dst[d] = (float)(int8_t)blk[6 + i] * eff;
    }
}

// 24. DFly2 slot-0 MTP fusion residual: dst[i] += gate[i] * delta[i]. Grid ((D+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_add_f32(
    float* __restrict__ dst_row,
    const float* __restrict__ gate,
    const float* __restrict__ delta,
    int D
) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    dst_row[d] += gate[d] * delta[d];
}

// 25. DFly2 residual RMSNorm: x[m, d] += rmsnorm(o[m], w)[d]. Grid (M), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dfly_rms_resid_f32(
    float* __restrict__ x,
    const float* __restrict__ o,
    const float* __restrict__ norm_w,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* orow = o + (size_t)m * D;
    float* xrow = x + (size_t)m * D;
    float ss = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = orow[d];
        ss += v * v;
    }
    ss = block_sum_256(ss, sh);
    float inv = rsqrtf(ss / (float)D + eps);
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        float v = orow[d] * inv * norm_w[d];
        xrow[d] += fp16_round ? round_f16_f32(v) : v;
    }
}

// 26. Elementwise residual add: dst[i] += src[i]. Grid ((n+255)/256), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_add_vec_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    dst[i] += src[i];
}

// 27. DFly2 confidence score: out[0] = sigmoid(dot(proj_w, h_corr) + proj_b[0]). Grid (1), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_dfly_conf_score_f32(
    const float* __restrict__ h_corr,
    const float* __restrict__ proj_w,
    const float* __restrict__ proj_b,
    float* __restrict__ out_conf,
    int D
) {
    __shared__ float sh[8];
    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < D; d += 256) {
        dot += h_corr[d] * proj_w[d];
    }
    dot = block_sum_256(dot, sh);
    if (threadIdx.x == 0) {
        out_conf[0] = sigmoidf_(dot + proj_b[0]);
    }
}

// 28. DFly2 8-warp FlashDecoding over target DSA KV [0..anchor_pos-1] + draft KV [0..=m].
// Grid (NH, B), Block (256), SMEM = 10560 B (<= 17.5 KiB).
extern "C" __global__ __launch_bounds__(256) void k_dfly_paged_attn_f32(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    const int32_t* __restrict__ block_table,
    int block_size,
    int anchor_pos,
    int kv_q8,
    int fp16_round,
    int NH,
    int B
) {
    __shared__ float sq[576];
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= B) return;

    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    for (int i = tid; i < 576; i += 256) sq[i] = qrow[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int pos = anchor_pos + m;

    float max_s = (warp == 0) ? sinks[h] : -3.0e38f;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    const float scale = 0.0625f;
    for (int kp = warp; kp <= pos; kp += 8) {
        const uint8_t* src_cache = (kp < anchor_pos) ? target_cache : draft_cache;
        int slot = (kp < anchor_pos)
            ? (block_table[kp / block_size] * block_size + (kp % block_size))
            : (kp - anchor_pos);

        float kv[16];
        float p0, p1;
        if (kv_q8) {
            const uint8_t* row = src_cache + (size_t)slot * 656;
            const int8_t* qs = reinterpret_cast<const int8_t*>(row);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            const uint16_t* kpe = reinterpret_cast<const uint16_t*>(row + 528);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                float sc = fp16_bits_to_f32(sc16[g]);
                kv[2 * g] = (float)qs[lane + 64 * g] * sc;
                kv[2 * g + 1] = (float)qs[lane + 64 * g + 32] * sc;
            }
            p0 = fp16_bits_to_f32(kpe[lane]);
            p1 = fp16_bits_to_f32(kpe[32 + lane]);
        } else {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_cache + (size_t)slot * 1152);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                kv[r] = fp16_bits_to_f32(row[lane + 32 * r]);
            }
            p0 = fp16_bits_to_f32(row[512 + lane]);
            p1 = fp16_bits_to_f32(row[544 + lane]);
        }

        float pd = sq[512 + lane] * p0 + sq[544 + lane] * p1;
#pragma unroll
        for (int r = 0; r < 16; ++r) pd += sq[lane + 32 * r] * kv[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);

        float s = pd * scale;
        float nm = fmaxf(max_s, s);
        float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
        float w = expf(s - nm);
        l = l * corr + w;
        max_s = nm;
#pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = acc[r] * corr + w * kv[r];
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) wacc[warp][lane + 32 * r] = acc[r];
    __syncthreads();

    float gm = wm[0];
    for (int w = 1; w < 8; ++w) {
        if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
    }
    float gl = 0.0f, sum0 = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (wl[w] > 0.0f) {
            float e = expf(wm[w] - gm);
            gl += wl[w] * e;
            sum0 += wacc[w][tid] * e;
        }
    }
    float inv_gl = 1.0f / gl;
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    float c0 = sum0 * inv_gl;
    dst[tid] = fp16_round ? round_f16_f32(c0) : c0;
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 8; ++r) wacc[warp][lane + 32 * r] = acc[8 + r];
    __syncthreads();

    float sum1 = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (wl[w] > 0.0f) sum1 += wacc[w][tid] * expf(wm[w] - gm);
    }
    float c1 = sum1 * inv_gl;
    dst[256 + tid] = fp16_round ? round_f16_f32(c1) : c1;
}

// 29a. Snapshot SWA slots [0..n_slots] across n_swa_layers -> backup. Grid (n_layers, n_slots), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_swa_snapshot_slots(
    const uint8_t* __restrict__ swa_kv,
    uint8_t* __restrict__ backup,
    const int32_t* __restrict__ swa_slots,
    int n_layers,
    int n_slots,
    size_t layer_stride,
    int slot_bytes
) {
    int l = (int)blockIdx.x;
    int s = (int)blockIdx.y;
    if (l >= n_layers || s >= n_slots) return;
    int slot = swa_slots[s];
    const uint8_t* src = swa_kv + (size_t)l * layer_stride + (size_t)slot * slot_bytes;
    uint8_t* dst = backup + ((size_t)l * n_slots + s) * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

// 29b. Restore SWA slots [start_slot..n_slots] from backup -> swa_kv. Grid (n_layers, n_slots - start_slot), Block (256).
extern "C" __global__ __launch_bounds__(256) void k_swa_restore_slots(
    uint8_t* __restrict__ swa_kv,
    const uint8_t* __restrict__ backup,
    const int32_t* __restrict__ swa_slots,
    int n_layers,
    int start_slot,
    int n_slots,
    size_t layer_stride,
    int slot_bytes
) {
    int l = (int)blockIdx.x;
    int s = start_slot + (int)blockIdx.y;
    if (l >= n_layers || s >= n_slots) return;
    int slot = swa_slots[s];
    const uint8_t* src = backup + ((size_t)l * n_slots + s) * slot_bytes;
    uint8_t* dst = swa_kv + (size_t)l * layer_stride + (size_t)slot * slot_bytes;
    for (int i = (int)threadIdx.x; i < slot_bytes; i += 256) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ uint32_t f32_to_ord(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        u = 0xFF7FFFFFu;
    }
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// 30. 4-pass 8-bit radix top-N (N <= 256) selection over logits[K, V] -> out_ids[K, N].
// Grid (K), Block (256), SMEM = 1036 B (<= 17.5 KiB).
extern "C" __global__ __launch_bounds__(256) void k_dfly_topn_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V,
    int K,
    int N
) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_count;
    int k = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (k >= K || N <= 0 || V <= 0) return;

    const float* row = logits + (size_t)k * V;
    int target_n = min(N, V);
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)target_n;
    }
    __syncthreads();

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t prefix = s_prefix;
        uint32_t rem = s_rem;
        hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < V; i += 256) {
            uint32_t ord = f32_to_ord(row[i]);
            if ((ord & prefix_mask) == prefix) {
                atomicAdd(&hist[(ord >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (acc + c >= rem) {
                    cut = b;
                    s_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = prefix | ((uint32_t)cut << shift);
        }
        prefix_mask |= (0xFFu << shift);
        __syncthreads();
    }

    uint32_t cutoff = s_prefix;
    if (tid == 0) s_count = 0u;
    __syncthreads();

    int32_t* dst = out_ids + (size_t)k * N;
    for (int i = tid; i < V; i += 256) {
        uint32_t ord = f32_to_ord(row[i]);
        if (ord > cutoff) {
            uint32_t p = atomicAdd(&s_count, 1u);
            if (p < (uint32_t)target_n) dst[p] = i;
        }
    }
    __syncthreads();

    if (s_count < (uint32_t)target_n) {
        for (int i = tid; i < V; i += 256) {
            if (s_count >= (uint32_t)target_n) break;
            uint32_t ord = f32_to_ord(row[i]);
            if (ord == cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = i;
            }
        }
    }
}

// 31. Sparse candidate lm_head scoring (1 warp/row, 8 warps/CTA). Grid ((N+7)/8), Block (256), SMEM = 12288 B.
extern "C" __global__ __launch_bounds__(256) void k_dfly_cand_score_s8k(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    int N,
    int HID,
    int code_id
) {
    __shared__ float sx[3072];
    int tid = (int)threadIdx.x;
    for (int d = tid; d < HID && d < 3072; d += 256) {
        sx[d] = x[d];
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int c_idx = (int)blockIdx.x * 8 + warp;
    if (c_idx >= N) return;

    int tok = cand_ids[c_idx];
    float acc = 0.0f;
    if (code_id == 0) {
        const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
        for (int d = lane; d < HID; d += 32) {
            acc += row[d] * sx[d];
        }
    } else {
        int n_sb = HID >> 8;
        int sb_bytes = sk_sb_bytes(code_id);
        float half_bias = sk_half_bias(code_id);
        const uint8_t* row = W + (size_t)tok * n_sb * sb_bytes;
        for (int s = 0; s < n_sb; ++s) {
            const uint8_t* blk = row + (size_t)s * sb_bytes;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float base_d = fp16_bits_to_f32(dh) / 255.0f;
            float eff[4];
            eff[0] = base_d * (float)blk[2];
            eff[1] = base_d * (float)blk[3];
            eff[2] = base_d * (float)blk[4];
            eff[3] = base_d * (float)blk[5];
            int s_off = s * 256;
            if (code_id == 8) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int d = lane + 32 * k;
                    acc += ((float)(int8_t)blk[6 + d] * eff[d >> 6]) * sx[s_off + d];
                }
            } else {
                for (int k = 0; k < 8; ++k) {
                    int d = lane + 32 * k;
                    acc += sk_decode_elem(blk, code_id, half_bias, d, eff[d >> 6]) * sx[s_off + d];
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    }
    if (lane == 0) {
        out_scores[c_idx] = acc;
    }
}
