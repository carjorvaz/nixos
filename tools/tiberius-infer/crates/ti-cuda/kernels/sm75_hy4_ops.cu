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
    int tid = (int)threadIdx.x;
    const float* xr = x + (size_t)m * D;
    float* yr = out + (size_t)m * D;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        const float4* w4 = w_opt ? reinterpret_cast<const float4*>(w_opt) : nullptr;
        float ss = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            float4 v = __ldg(x4 + d);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D4; d += 256) {
            float4 v = __ldg(x4 + d);
            if (w4) {
                float4 w = __ldg(w4 + d);
                v.x = v.x * inv * w.x;
                v.y = v.y * inv * w.y;
                v.z = v.z * inv * w.z;
                v.w = v.w * inv * w.w;
            } else {
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
            }
            if (fp16_round) {
                v.x = round_f16_f32(v.x);
                v.y = round_f16_f32(v.y);
                v.z = round_f16_f32(v.z);
                v.w = round_f16_f32(v.w);
            }
            y4[d] = v;
        }
    } else {
        float ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float v = xr[d];
            ss += v * v;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D; d += 256) {
            float v = xr[d] * inv * (w_opt ? w_opt[d] : 1.0f);
            yr[d] = fp16_round ? round_f16_f32(v) : v;
        }
    }
}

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
    __shared__ float sh4[4][8];
    __shared__ float s_res[4];
    int m = (int)blockIdx.x;
    int j = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (m >= M || j >= 4) return;
    const float EPS = 1.1920929e-7f;

    int anyv = 0;
    for (int c = 0; c < 16; ++c) {
        anyv |= valid[(size_t)m * 16 + c] ? 1 : 0;
    }
    if (!anyv) return;

    float* xs = x + ((size_t)m * 4 + j) * HID;
    const float* key = kv + ((size_t)j * M + m) * HID;
    const float* val = kv + ((size_t)4 * M + m) * HID;

    if (HID == 3072) {
        float4* xs4 = reinterpret_cast<float4*>(xs);
        const float4* key4 = reinterpret_cast<const float4*>(key);
        const float4* val4 = reinterpret_cast<const float4*>(val);
        const float4* kb4 = reinterpret_cast<const float4*>(kvb + j * 3072);
        const float4* vb4 = reinterpret_cast<const float4*>(kvb + 4 * 3072);
        const float4* eg4 = reinterpret_cast<const float4*>(egate + j * 3072);
        const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
        const float4* hc4 = reinterpret_cast<const float4*>(hcs + j * 3072);

        float4 va[3];
        float4 vv[3];
        float sx = 0.0f, sk = 0.0f, sv = 0.0f, rdot = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 a = __ldg(xs4 + idx);
            float4 k0 = __ldg(key4 + idx);
            float4 kb = __ldg(kb4 + idx);
            float4 k = make_float4(k0.x + kb.x, k0.y + kb.y, k0.z + kb.z, k0.w + kb.w);
            float4 v0 = __ldg(val4 + idx);
            float4 vb = __ldg(vb4 + idx);
            float4 v = make_float4(v0.x + vb.x, v0.y + vb.y, v0.z + vb.z, v0.w + vb.w);
            float4 eg = __ldg(eg4 + idx);
            va[i] = a;
            vv[i] = v;
            sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sk += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
            sv += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            rdot += a.x * k.x * eg.x + a.y * k.y * eg.y + a.z * k.z * eg.z + a.w * k.w * eg.w;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
            sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, off);
            rdot += __shfl_xor_sync(0xFFFFFFFFu, rdot, off);
        }
        int warp = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) {
            sh4[0][warp] = sx;
            sh4[1][warp] = sk;
            sh4[2][warp] = sv;
            sh4[3][warp] = rdot;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh4[tid][w];
            s_res[tid] = sum;
        }
        __syncthreads();
        float xi = rsqrtf(s_res[0] * (1.0f / 3072.0f) + EPS);
        float ki = rsqrtf(s_res[1] * (1.0f / 3072.0f) + EPS);
        float vi = rsqrtf(s_res[2] * (1.0f / 3072.0f) + EPS);
        float dot = (s_res[3] * xi * ki) * rsqrtf(3072.0f);
        float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float gate = sigmoidf_(dot < 0.0f ? -mag : mag);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 pg = __ldg(pg4 + idx);
            float4 hc = __ldg(hc4 + idx);
            float4 a = va[i];
            float4 v = vv[i];
            a.x += (v.x * vi * pg.x) * (gate + hc.x);
            a.y += (v.y * vi * pg.y) * (gate + hc.y);
            a.z += (v.z * vi * pg.z) * (gate + hc.z);
            a.w += (v.w * vi * pg.w) * (gate + hc.w);
            xs4[idx] = a;
        }
        return;
    }

    float sx = 0.0f, sk = 0.0f, sv = 0.0f;
    for (int d = tid; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        float v = val[d] + kvb[4 * HID + d];
        sx += a * a;
        sk += k * k;
        sv += v * v;
    }
    sx = block_sum_256(sx, sh4[0]);
    sk = block_sum_256(sk, sh4[0]);
    sv = block_sum_256(sv, sh4[0]);
    float xi = rsqrtf(sx / (float)HID + EPS);
    float ki = rsqrtf(sk / (float)HID + EPS);
    float vi = rsqrtf(sv / (float)HID + EPS);

    float dot = 0.0f;
    for (int d = tid; d < HID; d += 256) {
        float a = xs[d];
        float k = key[d] + kvb[j * HID + d];
        dot += (a * xi) * (k * ki) * egate[j * HID + d];
    }
    dot = block_sum_256(dot, sh4[0]) / sqrtf((float)HID);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float gate = sigmoidf_(dot < 0.0f ? -mag : mag);

    for (int d = tid; d < HID; d += 256) {
        float v = val[d] + kvb[4 * HID + d];
        xs[d] += (v * vi * pre_gamma[d]) * (gate + hcs[j * HID + d]);
    }
}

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

extern "C" __global__ __launch_bounds__(256) void k_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= n) return;
    dst[idx] = __half_as_ushort(__float2half(src[idx]));
}

extern "C" __global__ __launch_bounds__(256) void k_f32_to_f16_v4(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n4
) {
    int idx = (int)(blockIdx.x * 256 + threadIdx.x);
    if (idx >= n4) return;
    float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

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

template <int CODE_ID>
__device__ __forceinline__ float4 sk_load_4_f32(const uint8_t* blk, int d) {
    const uint8_t* pl = blk + 6;
    if (CODE_ID == 8) {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(pl + d);
        uint16_t w0 = __ldg(p16);
        uint16_t w1 = __ldg(p16 + 1);
        return make_float4(
            (float)(int8_t)(w0 & 0xFFu),
            (float)(int8_t)(w0 >> 8),
            (float)(int8_t)(w1 & 0xFFu),
            (float)(int8_t)(w1 >> 8)
        );
    } else if (CODE_ID == 4) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        return make_float4(
            (float)(int)(p & 0x0Fu) - 7.5f,
            (float)(int)((p >> 4) & 0x0Fu) - 7.5f,
            (float)(int)((p >> 8) & 0x0Fu) - 7.5f,
            (float)(int)(p >> 12) - 7.5f
        );
    } else if (CODE_ID == 5) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        uint8_t hb = (__ldg(pl + 128 + (d >> 3)) >> (d & 7)) & 0x0Fu;
        return make_float4(
            (float)((int)(p & 0x0Fu) | (((int)(hb & 1u)) << 4)) - 15.5f,
            (float)((int)((p >> 4) & 0x0Fu) | (((int)((hb >> 1) & 1u)) << 4)) - 15.5f,
            (float)((int)((p >> 8) & 0x0Fu) | (((int)((hb >> 2) & 1u)) << 4)) - 15.5f,
            (float)((int)(p >> 12) | (((int)((hb >> 3) & 1u)) << 4)) - 15.5f
        );
    } else if (CODE_ID == 6) {
        uint16_t p = __ldg(reinterpret_cast<const uint16_t*>(pl + (d >> 1)));
        uint8_t hb = __ldg(pl + 128 + (d >> 2));
        return make_float4(
            (float)((int)(p & 0x0Fu) | (((int)(hb & 3u)) << 4)) - 31.5f,
            (float)((int)((p >> 4) & 0x0Fu) | (((int)((hb >> 2) & 3u)) << 4)) - 31.5f,
            (float)((int)((p >> 8) & 0x0Fu) | (((int)((hb >> 4) & 3u)) << 4)) - 31.5f,
            (float)((int)(p >> 12) | (((int)(hb >> 6)) << 4)) - 31.5f
        );
    } else {
        uint8_t lb = __ldg(pl + (d >> 2));
        uint8_t hb = (__ldg(pl + 64 + (d >> 3)) >> (d & 7)) & 0x0Fu;
        return make_float4(
            (float)((int)(lb & 3u) | (((int)(hb & 1u)) << 2)) - 3.5f,
            (float)((int)((lb >> 2) & 3u) | (((int)((hb >> 1) & 1u)) << 2)) - 3.5f,
            (float)((int)((lb >> 4) & 3u) | (((int)((hb >> 2) & 1u)) << 2)) - 3.5f,
            (float)((int)(lb >> 6) | (((int)((hb >> 3) & 1u)) << 2)) - 3.5f
        );
    }
}

__device__ __forceinline__ float dot4_i8_f32(
    int32_t packed,
    float q0,
    float q1,
    float q2,
    float q3
) {
    float f0 = (float)(int8_t)(packed & 0xFF);
    float f1 = (float)(int8_t)((packed >> 8) & 0xFF);
    float f2 = (float)(int8_t)((packed >> 16) & 0xFF);
    float f3 = (float)(int8_t)(packed >> 24);
    return f0 * q0 + f1 * q1 + f2 * q2 + f3 * q3;
}

__device__ __forceinline__ void acc4_i8_f32(
    int32_t packed,
    float corr,
    float ws,
    float& a0,
    float& a1,
    float& a2,
    float& a3
) {
    a0 = a0 * corr + ws * (float)(int8_t)(packed & 0xFF);
    a1 = a1 * corr + ws * (float)(int8_t)((packed >> 8) & 0xFF);
    a2 = a2 * corr + ws * (float)(int8_t)((packed >> 16) & 0xFF);
    a3 = a3 * corr + ws * (float)(int8_t)(packed >> 24);
}

__device__ __forceinline__ float dot2_h2_f32(uint32_t h2_bits, float q0, float q1) {
    float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    return v.x * q0 + v.y * q1;
}

__device__ __forceinline__ void acc2_h2_f32(
    uint32_t h2_bits,
    float corr,
    float w,
    float& a0,
    float& a1
) {
    float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    a0 = a0 * corr + w * v.x;
    a1 = a1 * corr + w * v.y;
}

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_accum(
    const float qs[8][192],
    const uint8_t* __restrict__ kv_b_raw,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int h,
    int s,
    int g,
    int M
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = s * 256 + g * 64;

    if (CODE_ID == 0) {
        const float* wk = reinterpret_cast<const float*>(kv_b_raw) + (size_t)h * 448 * 512 + col_base;
        for (int i = warp; i < 192; i += 8) {
            float2 wf = __ldg(reinterpret_cast<const float2*>(wk + (size_t)i * 512) + lane);
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * wf.x;
                    acc1[m] += qv * wf.y;
                }
            }
        }
    } else {
        const int sb_bytes = (CODE_ID == 3) ? 102
                           : (CODE_ID == 4) ? 134
                           : (CODE_ID == 5) ? 166
                           : (CODE_ID == 6) ? 198
                           : 262;
        const size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wk = kv_b_raw + (size_t)h * 448 * row_bytes + (size_t)s * sb_bytes;
        for (int i = warp; i < 192; i += 8) {
            const uint8_t* blk = wk + (size_t)i * row_bytes;
            float eff = 0.0f;
            if (lane == 0) {
                uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
                eff = fp16_bits_to_f32(dh) * ((float)blk[2 + g] * (1.0f / 255.0f));
            }
            eff = __shfl_sync(0xFFFFFFFFu, eff, 0);
            float w0, w1;
            if (CODE_ID == 8) {
                uint16_t w2 = __ldg(reinterpret_cast<const uint16_t*>(blk + 6 + g * 64) + lane);
                w0 = (float)(int8_t)(w2 & 0xFFu) * eff;
                w1 = (float)(int8_t)(w2 >> 8) * eff;
            } else if (CODE_ID == 4) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                w0 = ((float)(int)(nb & 0x0Fu) - 7.5f) * eff;
                w1 = ((float)(int)(nb >> 4) - 7.5f) * eff;
            } else if (CODE_ID == 5) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                uint8_t hb = __ldg(blk + 6 + 128 + g * 8 + (lane >> 2));
                int hsh = (lane & 3) * 2;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 1) << 4)) - 15.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 1)) & 1) << 4)) - 15.5f) * eff;
            } else if (CODE_ID == 6) {
                uint8_t nb = __ldg(blk + 6 + g * 32 + lane);
                uint8_t hb = __ldg(blk + 6 + 128 + g * 16 + (lane >> 1));
                int hsh = (lane & 1) * 4;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 3) << 4)) - 31.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 2)) & 3) << 4)) - 31.5f) * eff;
            } else {
                uint8_t lb = __ldg(blk + 6 + g * 16 + (lane >> 1));
                uint8_t hb = __ldg(blk + 6 + 64 + g * 8 + (lane >> 2));
                int lsh = (lane & 1) * 4;
                int hsh = (lane & 3) * 2;
                w0 = ((float)(((int)(lb >> lsh) & 3) | (((int)(hb >> hsh) & 1) << 2)) - 3.5f) * eff;
                w1 = ((float)(((int)(lb >> (lsh + 2)) & 3) | (((int)(hb >> (hsh + 1)) & 1) << 2)) - 3.5f) * eff;
            }
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    float qv = qs[m][i];
                    acc0[m] += qv * w0;
                    acc1[m] += qv * w1;
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_dispatch_code(
    const float qs[8][192],
    float red[8][64],
    const uint8_t* __restrict__ kv_b_raw,
    float* __restrict__ qa,
    int h,
    int s,
    int g,
    int M,
    int NH,
    int fp16_round,
    int code_id
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = s * 256 + g * 64;
    float acc0[M_CAP];
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (code_id == 8) {
        mla_prep_q_accum<8, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 6) {
        mla_prep_q_accum<6, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 4) {
        mla_prep_q_accum<4, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 5) {
        mla_prep_q_accum<5, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else if (code_id == 3) {
        mla_prep_q_accum<3, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    } else {
        mla_prep_q_accum<0, M_EXACT, M_CAP>(qs, kv_b_raw, acc0, acc1, h, s, g, M);
    }

#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_EXACT > 0 || m < M) {
            if (m > 0) __syncthreads();
            red[warp][2 * lane] = acc0[m];
            red[warp][2 * lane + 1] = acc1[m];
            __syncthreads();
            if (tid < 64) {
                float sum = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]
                          + red[4][tid] + red[5][tid] + red[6][tid] + red[7][tid];
                float* qa_h = qa + ((size_t)m * NH + h) * 576;
                qa_h[col_base + tid] = fp16_round ? round_f16_f32(sum) : sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_prep_q_sk(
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
    __shared__ float red[8][64];
    int h = (int)blockIdx.x;
    int sg = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || sg >= 8 || M <= 0 || M > 8) return;

    if (tid < 192) {
        for (int m = 0; m < M; ++m) {
            qs[m][tid] = __ldg(q_b + ((size_t)m * NH + h) * 256 + tid);
        }
    }
    __syncthreads();

    int s = sg >> 2;
    int g = sg & 3;
    if (M == 1) {
        mla_prep_q_dispatch_code<1, 1>(qs, red, kv_b_raw, qa, h, s, g, 1, NH, fp16_round, code_id);
    } else if (M == 4) {
        mla_prep_q_dispatch_code<4, 4>(qs, red, kv_b_raw, qa, h, s, g, 4, NH, fp16_round, code_id);
    } else if (M == 8) {
        mla_prep_q_dispatch_code<8, 8>(qs, red, kv_b_raw, qa, h, s, g, 8, NH, fp16_round, code_id);
    } else if (M == 5) {
        mla_prep_q_dispatch_code<5, 5>(qs, red, kv_b_raw, qa, h, s, g, 5, NH, fp16_round, code_id);
    } else if (M == 2) {
        mla_prep_q_dispatch_code<2, 2>(qs, red, kv_b_raw, qa, h, s, g, 2, NH, fp16_round, code_id);
    } else if (M == 3) {
        mla_prep_q_dispatch_code<3, 3>(qs, red, kv_b_raw, qa, h, s, g, 3, NH, fp16_round, code_id);
    } else {
        mla_prep_q_dispatch_code<0, 8>(qs, red, kv_b_raw, qa, h, s, g, M, NH, fp16_round, code_id);
    }

    if (sg == 0 && tid < 32) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        for (int m = 0; m < M; ++m) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
            float ang = (float)pos_arr[m] * freq;
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float q0 = qb_h[192 + 2 * tid];
            float q1 = qb_h[192 + 2 * tid + 1];
            float r0 = q0 * cs - q1 * sn;
            float r1 = q0 * sn + q1 * cs;
            float* qa_h = qa + ((size_t)m * NH + h) * 576;
            qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
            qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_paged_attn_f32(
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
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float we[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    int warp = tid >> 5;
    int lane = tid & 31;
    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qrow + lane * 16);
    float4 qv0 = __ldg(q4);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);
    float2 qp = __ldg(reinterpret_cast<const float2*>(qrow + 512) + lane);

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
    const int sc_idx = lane >> 2;
    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;

    if (kv_q8) {
        for (int kp = lo + warp; kp <= pos; kp += 8) {
            int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            const uint8_t* row = cache + (size_t)slot * 656;
            int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
            float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + sc_idx));
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 528) + lane));

            float pd_q = dot4_i8_f32(raw.x, qv0.x, qv0.y, qv0.z, qv0.w)
                       + dot4_i8_f32(raw.y, qv1.x, qv1.y, qv1.z, qv1.w)
                       + dot4_i8_f32(raw.z, qv2.x, qv2.y, qv2.z, qv2.w)
                       + dot4_i8_f32(raw.w, qv3.x, qv3.y, qv3.z, qv3.w);
            float pd = pd_q * sc + qp.x * kp2.x + qp.y * kp2.y;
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
            float ws = w * sc;
            acc4_i8_f32(raw.x, corr, ws, acc[0], acc[1], acc[2], acc[3]);
            acc4_i8_f32(raw.y, corr, ws, acc[4], acc[5], acc[6], acc[7]);
            acc4_i8_f32(raw.z, corr, ws, acc[8], acc[9], acc[10], acc[11]);
            acc4_i8_f32(raw.w, corr, ws, acc[12], acc[13], acc[14], acc[15]);
        }
    } else {
        for (int kp = lo + warp; kp <= pos; kp += 8) {
            int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            const uint8_t* row = cache + (size_t)slot * 1152;
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
            uint4 h0 = __ldg(r4 + lane * 2);
            uint4 h1 = __ldg(r4 + lane * 2 + 1);
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 1024) + lane));

            float pd = qp.x * kp2.x + qp.y * kp2.y
                     + dot2_h2_f32(h0.x, qv0.x, qv0.y) + dot2_h2_f32(h0.y, qv0.z, qv0.w)
                     + dot2_h2_f32(h0.z, qv1.x, qv1.y) + dot2_h2_f32(h0.w, qv1.z, qv1.w)
                     + dot2_h2_f32(h1.x, qv2.x, qv2.y) + dot2_h2_f32(h1.y, qv2.z, qv2.w)
                     + dot2_h2_f32(h1.z, qv3.x, qv3.y) + dot2_h2_f32(h1.w, qv3.z, qv3.w);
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
            acc2_h2_f32(h0.x, corr, w, acc[0], acc[1]);
            acc2_h2_f32(h0.y, corr, w, acc[2], acc[3]);
            acc2_h2_f32(h0.z, corr, w, acc[4], acc[5]);
            acc2_h2_f32(h0.w, corr, w, acc[6], acc[7]);
            acc2_h2_f32(h1.x, corr, w, acc[8], acc[9]);
            acc2_h2_f32(h1.y, corr, w, acc[10], acc[11]);
            acc2_h2_f32(h1.z, corr, w, acc[12], acc[13]);
            acc2_h2_f32(h1.w, corr, w, acc[14], acc[15]);
        }
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
    if (lane < 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            wacc[warp][lane * 16 + r] = acc[r];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float gm = wm[0];
        for (int w = 1; w < 8; ++w) {
            if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
        }
        float gl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float e = (wl[w] > 0.0f) ? expf(wm[w] - gm) : 0.0f;
            we[w] = e;
            gl += wl[w] * e;
        }
        float inv_gl = 1.0f / gl;
        for (int w = 0; w < 8; ++w) {
            we[w] *= inv_gl;
        }
    }
    __syncthreads();

    float sum0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        sum0 += wacc[w][tid] * we[w];
    }
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = fp16_round ? round_f16_f32(sum0) : sum0;
    __syncthreads();

    if (lane >= 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            wacc[warp][(lane - 16) * 16 + r] = acc[r];
        }
    }
    __syncthreads();

    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        sum1 += wacc[w][tid] * we[w];
    }
    dst[256 + tid] = fp16_round ? round_f16_f32(sum1) : sum1;
}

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

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_vup_accum_2r(
    const float* sctx,
    const uint8_t* __restrict__ kv_b_raw,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int h,
    int j0,
    int M
) {
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int d0 = g * 64 + sub * 4;
    const int d1 = d0 + 32;

    if (CODE_ID == 0) {
        const float* wv0 = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j0) * 512;
        const float* wv1 = wv0 + 512;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int s_off = s * 256;
            float4 w0_0 = __ldg(reinterpret_cast<const float4*>(wv0 + s_off + d0));
            float4 w0_1 = __ldg(reinterpret_cast<const float4*>(wv0 + s_off + d1));
            float4 w1_0 = __ldg(reinterpret_cast<const float4*>(wv1 + s_off + d0));
            float4 w1_1 = __ldg(reinterpret_cast<const float4*>(wv1 + s_off + d1));
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* sm = sctx + m * 512 + s_off;
                    float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
                    float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
                    acc0[m] += w0_0.x * a0.x + w0_0.y * a0.y + w0_0.z * a0.z + w0_0.w * a0.w
                             + w0_1.x * a1.x + w0_1.y * a1.y + w0_1.z * a1.z + w0_1.w * a1.w;
                    acc1[m] += w1_0.x * a0.x + w1_0.y * a0.y + w1_0.z * a0.z + w1_0.w * a0.w
                             + w1_1.x * a1.x + w1_1.y * a1.y + w1_1.z * a1.z + w1_1.w * a1.w;
                }
            }
        }
    } else {
        const int sb_bytes = (CODE_ID == 3) ? 102
                           : (CODE_ID == 4) ? 134
                           : (CODE_ID == 5) ? 166
                           : (CODE_ID == 6) ? 198
                           : 262;
        const size_t row_bytes = (size_t)2 * sb_bytes;
        const uint8_t* wrow0 = kv_b_raw + ((size_t)h * 448 + 192 + j0) * row_bytes;
        const uint8_t* wrow1 = wrow0 + row_bytes;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint8_t* blk0 = wrow0 + (size_t)s * sb_bytes;
            const uint8_t* blk1 = wrow1 + (size_t)s * sb_bytes;
            float base_d0 = 0.0f;
            uint32_t sc4_0 = 0u;
            float base_d1 = 0.0f;
            uint32_t sc4_1 = 0u;
            if (lane == 0) {
                base_d0 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk0)) * (1.0f / 255.0f);
                sc4_0 = (uint32_t)blk0[2]
                      | ((uint32_t)blk0[3] << 8)
                      | ((uint32_t)blk0[4] << 16)
                      | ((uint32_t)blk0[5] << 24);
                base_d1 = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk1)) * (1.0f / 255.0f);
                sc4_1 = (uint32_t)blk1[2]
                      | ((uint32_t)blk1[3] << 8)
                      | ((uint32_t)blk1[4] << 16)
                      | ((uint32_t)blk1[5] << 24);
            }
            base_d0 = __shfl_sync(0xFFFFFFFFu, base_d0, 0);
            sc4_0 = __shfl_sync(0xFFFFFFFFu, sc4_0, 0);
            base_d1 = __shfl_sync(0xFFFFFFFFu, base_d1, 0);
            sc4_1 = __shfl_sync(0xFFFFFFFFu, sc4_1, 0);
            float eff0 = base_d0 * (float)((sc4_0 >> (g * 8)) & 0xFFu);
            float eff1 = base_d1 * (float)((sc4_1 >> (g * 8)) & 0xFFu);

            float4 w0_0 = sk_load_4_f32<CODE_ID>(blk0, d0);
            float4 w0_1 = sk_load_4_f32<CODE_ID>(blk0, d1);
            float4 w1_0 = sk_load_4_f32<CODE_ID>(blk1, d0);
            float4 w1_1 = sk_load_4_f32<CODE_ID>(blk1, d1);
            const int s_off = s * 256;
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* sm = sctx + m * 512 + s_off;
                    float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
                    float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
                    float dot0 = w0_0.x * a0.x + w0_0.y * a0.y + w0_0.z * a0.z + w0_0.w * a0.w
                               + w0_1.x * a1.x + w0_1.y * a1.y + w0_1.z * a1.z + w0_1.w * a1.w;
                    float dot1 = w1_0.x * a0.x + w1_0.y * a0.y + w1_0.z * a0.z + w1_0.w * a0.w
                               + w1_1.x * a1.x + w1_1.y * a1.y + w1_1.z * a1.z + w1_1.w * a1.w;
                    acc0[m] += dot0 * eff0;
                    acc1[m] += dot1 * eff1;
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_vup_dispatch_code(
    const float* sctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int h,
    int j_base,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    const int lane = (int)threadIdx.x & 31;
    for (int rp = 0; rp < 2; ++rp) {
        const int j0 = j_base + rp * 2;
        float acc0[M_CAP];
        float acc1[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (code_id == 8) {
            mla_vup_accum_2r<8, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 6) {
            mla_vup_accum_2r<6, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 4) {
            mla_vup_accum_2r<4, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 5) {
            mla_vup_accum_2r<5, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else if (code_id == 3) {
            mla_vup_accum_2r<3, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        } else {
            mla_vup_accum_2r<0, M_EXACT, M_CAP>(sctx, kv_b_raw, acc0, acc1, h, j0, M);
        }

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_EXACT > 0 || m < M) {
                float v0 = acc0[m];
                float v1 = acc1[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, o);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, o);
                }
                if (lane == 0) {
                    size_t gi0 = ((size_t)m * NH + h) * 256 + j0;
                    float val0 = v0 * sigmoidf_(gate[gi0]);
                    float val1 = v1 * sigmoidf_(gate[gi0 + 1]);
                    o_out[gi0] = fp16_round ? round_f16_f32(val0) : val0;
                    o_out[gi0 + 1] = fp16_round ? round_f16_f32(val1) : val1;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_mla_vup_gate_sk(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out,
    int NH,
    int M,
    int fp16_round,
    int code_id
) {
    extern __shared__ float sctx[];
    int h = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int j_base = (int)blockIdx.x * 16 + warp_id * 4;
    if (h >= NH || M <= 0 || M > 8) return;

    for (int m = 0; m < M; ++m) {
        const float4* ch4 = reinterpret_cast<const float4*>(ctx + ((size_t)m * NH + h) * 512);
        reinterpret_cast<float4*>(sctx + m * 512)[tid] = __ldg(ch4 + tid);
    }
    __syncthreads();
    if (j_base >= 256) return;

    if (M == 1) {
        mla_vup_dispatch_code<1, 1>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 1, fp16_round, code_id);
    } else if (M == 4) {
        mla_vup_dispatch_code<4, 4>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 4, fp16_round, code_id);
    } else if (M == 8) {
        mla_vup_dispatch_code<8, 8>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 8, fp16_round, code_id);
    } else if (M == 5) {
        mla_vup_dispatch_code<5, 5>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 5, fp16_round, code_id);
    } else if (M == 2) {
        mla_vup_dispatch_code<2, 2>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 2, fp16_round, code_id);
    } else if (M == 3) {
        mla_vup_dispatch_code<3, 3>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, 3, fp16_round, code_id);
    } else {
        mla_vup_dispatch_code<0, 8>(sctx, kv_b_raw, gate, o_out, h, j_base, NH, M, fp16_round, code_id);
    }
}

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
    float si = fminf(__fdiv_rn(gv, 1.0f + expf_poly_cpu(-gv)), limit);
    float uv = fmaxf(-limit, fminf(limit, u[i]));
    float sq = fp16_bits_to_f32(sq_fp16[i % d_mod]);
    out[i] = __fdiv_rn(si * uv, sq);
}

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
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;
    const float* lg = logits + (size_t)m * E;

    if (E <= 512 && K <= 16) {
        if (tid >= 32) return;
        float ls[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            int idx = r * 32 + tid;
            if (idx < E) {
                float p = sigmoidf_(__ldg(lg + idx));
                ls[r] = p + __ldg(bias + idx);
            } else {
                ls[r] = -3.0e38f;
            }
        }
        int my_i = 0;
        float my_p = 0.0f;
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = ls[0];
            int bi = tid;
#pragma unroll
            for (int r = 1; r < 16; ++r) {
                if (ls[r] > bv) {
                    bv = ls[r];
                    bi = r * 32 + tid;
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
            if ((unsigned)bi >= (unsigned)E) bi = 0;
            int owner = bi & 31;
            int slot = bi >> 5;
            if (tid == owner) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r == slot) {
                        ls[r] = -3.0e38f;
                    }
                }
            }
            float win_p = sigmoidf_(__ldg(lg + bi));
            sum += win_p;
            if (tid == k) {
                my_i = bi;
                my_p = win_p;
            }
        }
        if (tid < K) {
            float inv = scale / (sum + 1e-20f);
            idx_out[(size_t)m * K + tid] = my_i;
            w_out[(size_t)m * K + tid] = my_p * inv;
        }
        return;
    }

    __shared__ float sp[512];
    __shared__ float ss[512];
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ int chosen[16];

    for (int e = tid; e < E; e += 256) {
        float p = sigmoidf_(lg[e]);
        sp[e] = p;
        ss[e] = p + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = tid; e < E; e += 256) {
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
        int wv = tid >> 5;
        if ((tid & 31) == 0) {
            rv[wv] = bv;
            ri[wv] = bi;
        }
        __syncthreads();
        if (tid == 0) {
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
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sp[chosen[k]];
        float inv = scale / (sum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            idx_out[(size_t)m * K + k] = chosen[k];
            w_out[(size_t)m * K + k] = sp[chosen[k]] * inv;
        }
    }
}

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
        const int wmask = window - 1;
        const bool wpow2 = (window > 0) && ((window & wmask) == 0);
        const int bmask = block_size - 1;
        const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
        const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
        int slot = is_swa
            ? (swa_ring * window + (wpow2 ? (kp & wmask) : (kp % window)))
            : (bpow2
                ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)));
        size_t rb = kv_q8 ? 656 : 1152;
        row = cache + (size_t)slot * rb;
    }

    uint16_t* dst = k_tile_f16 + (size_t)j * 576;
    if (kv_q8) {
        const uint16_t q2 = __ldg(reinterpret_cast<const uint16_t*>(row) + tid);
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
        float sc = fp16_bits_to_f32(__ldg(sc16 + (tid >> 5)));
        __half2 h2 = __floats2half2_rn(
            (float)(int8_t)(q2 & 0xFFu) * sc,
            (float)(int8_t)(q2 >> 8) * sc
        );
        reinterpret_cast<__half2*>(dst)[tid] = h2;
        if (tid < 32) {
            reinterpret_cast<uint32_t*>(dst + 512)[tid] =
                __ldg(reinterpret_cast<const uint32_t*>(row + 528) + tid);
        }
    } else {
        reinterpret_cast<uint32_t*>(dst)[tid] =
            __ldg(reinterpret_cast<const uint32_t*>(row) + tid);
        if (tid < 32) {
            reinterpret_cast<uint32_t*>(dst + 512)[tid] =
                __ldg(reinterpret_cast<const uint32_t*>(row + 1024) + tid);
        }
    }
}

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

extern "C" __global__ __launch_bounds__(256) void k_zero_f32(
    float* __restrict__ dst,
    int n
) {
    int i = (int)(blockIdx.x * 256 + threadIdx.x);
    if (i < n) dst[i] = 0.0f;
}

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

    int j_lo = is_swa ? max(0, q_pos + 1 - window - tile_start) : 0;
    int j_hi = min(k_len, q_pos - tile_start + 1);

    if (j_lo >= j_hi) {
        if (tid == 0) tile_corr[(size_t)h_rel * M + m] = 1.0f;
        if ((k_len & 3) == 0 && (row_off & 3u) == 0u) {
            uint2* p2 = reinterpret_cast<uint2*>(p_row);
            int k4 = k_len >> 2;
            uint2 z2 = make_uint2(0u, 0u);
            for (int j4 = tid; j4 < k4; j4 += 256) p2[j4] = z2;
        } else {
            for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        }
        return;
    }

    const bool full_v4 = (j_lo == 0) && (j_hi == k_len) && ((k_len & 3) == 0) && ((row_off & 3u) == 0u);
    float tmax = -3.0e38f;
    if (full_v4) {
        const float4* s4 = reinterpret_cast<const float4*>(s_row);
        int k4 = k_len >> 2;
        for (int j4 = tid; j4 < k4; j4 += 256) {
            float4 v = __ldg(s4 + j4);
            tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int j = j_lo + tid; j < j_hi; j += 256) {
            tmax = fmaxf(tmax, __ldg(s_row + j));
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
        for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        return;
    }

    float old_m = m_state[(size_t)h * M + m];
    float nm = fmaxf(old_m, row_tmax);
    float lsum = 0.0f;
    if (full_v4) {
        const float4* s4 = reinterpret_cast<const float4*>(s_row);
        uint2* p2 = reinterpret_cast<uint2*>(p_row);
        int k4 = k_len >> 2;
        for (int j4 = tid; j4 < k4; j4 += 256) {
            float4 v = __ldg(s4 + j4);
            float e0 = expf(v.x - nm);
            float e1 = expf(v.y - nm);
            float e2 = expf(v.z - nm);
            float e3 = expf(v.w - nm);
            lsum += (e0 + e1) + (e2 + e3);
            __half2 h0 = __floats2half2_rn(e0, e1);
            __half2 h1 = __floats2half2_rn(e2, e3);
            uint2 out;
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            p2[j4] = out;
        }
    } else {
        for (int j = tid; j < k_len; j += 256) {
            if (j >= j_lo && j < j_hi) {
                float p = expf(__ldg(s_row + j) - nm);
                lsum += p;
                p_row[j] = __half_as_ushort(__float2half(p));
            } else {
                p_row[j] = 0u;
            }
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
    float2* dst2 = reinterpret_cast<float2*>(ctx + ((size_t)m * NH + (h0 + h_rel)) * 512);
    const float2* src2 = reinterpret_cast<const float2*>(ctx_tile + ((size_t)h_rel * M + m) * 512);
    float2 d = dst2[tid];
    float2 s = __ldg(src2 + tid);
    d.x = d.x * corr + s.x;
    d.y = d.y * corr + s.y;
    dst2[tid] = d;
}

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
    float2 c = __ldg(reinterpret_cast<const float2*>(ctx + off) + tid);
    float c0 = c.x * inv_l;
    float c1 = c.y * inv_l;
    if (fp16_round) {
        c0 = round_f16_f32(c0);
        c1 = round_f16_f32(c1);
    }
    reinterpret_cast<__half2*>(ctx_f16 + off)[tid] = __floats2half2_rn(c0, c1);
}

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

extern "C" __global__ __launch_bounds__(256) void k_add_vec_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    dst[i] += src[i];
}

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

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_paged_attn_f32(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    const int32_t* __restrict__ block_table,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
    int kv_q8,
    int fp16_round,
    int NH,
    int B
) {
    __shared__ float wm[8];
    __shared__ float wl[8];
    __shared__ float we[8];
    __shared__ float wacc[8][256];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= NH || m >= B) return;

    int warp = tid >> 5;
    int lane = tid & 31;
    int anchor_pos = anchor_pos_ptr[0];
    int pos = anchor_pos + m;

    const float* qrow = qa + ((size_t)m * NH + h) * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qrow + lane * 16);
    float4 qv0 = __ldg(q4);
    float4 qv1 = __ldg(q4 + 1);
    float4 qv2 = __ldg(q4 + 2);
    float4 qv3 = __ldg(q4 + 3);
    float2 qp = __ldg(reinterpret_cast<const float2*>(qrow + 512) + lane);

    float max_s = (warp == 0) ? sinks[h] : -3.0e38f;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    const float scale = 0.0625f;
    const int sc_idx = lane >> 2;
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;

    if (kv_q8) {
        for (int kp = warp; kp <= pos; kp += 8) {
            const uint8_t* src_cache = (kp < anchor_pos) ? target_cache : draft_cache;
            int slot = (kp < anchor_pos)
                ? (bpow2
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)))
                : (kp - anchor_pos);
            const uint8_t* row = src_cache + (size_t)slot * 656;
            int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
            float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + sc_idx));
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 528) + lane));

            float pd_q = dot4_i8_f32(raw.x, qv0.x, qv0.y, qv0.z, qv0.w)
                       + dot4_i8_f32(raw.y, qv1.x, qv1.y, qv1.z, qv1.w)
                       + dot4_i8_f32(raw.z, qv2.x, qv2.y, qv2.z, qv2.w)
                       + dot4_i8_f32(raw.w, qv3.x, qv3.y, qv3.z, qv3.w);
            float pd = pd_q * sc + qp.x * kp2.x + qp.y * kp2.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            float ws = w * sc;
            acc4_i8_f32(raw.x, corr, ws, acc[0], acc[1], acc[2], acc[3]);
            acc4_i8_f32(raw.y, corr, ws, acc[4], acc[5], acc[6], acc[7]);
            acc4_i8_f32(raw.z, corr, ws, acc[8], acc[9], acc[10], acc[11]);
            acc4_i8_f32(raw.w, corr, ws, acc[12], acc[13], acc[14], acc[15]);
        }
    } else {
        for (int kp = warp; kp <= pos; kp += 8) {
            const uint8_t* src_cache = (kp < anchor_pos) ? target_cache : draft_cache;
            int slot = (kp < anchor_pos)
                ? (bpow2
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)))
                : (kp - anchor_pos);
            const uint8_t* row = src_cache + (size_t)slot * 1152;
            const uint4* r4 = reinterpret_cast<const uint4*>(row);
            uint4 h0 = __ldg(r4 + lane * 2);
            uint4 h1 = __ldg(r4 + lane * 2 + 1);
            float2 kp2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(row + 1024) + lane));

            float pd = qp.x * kp2.x + qp.y * kp2.y
                     + dot2_h2_f32(h0.x, qv0.x, qv0.y) + dot2_h2_f32(h0.y, qv0.z, qv0.w)
                     + dot2_h2_f32(h0.z, qv1.x, qv1.y) + dot2_h2_f32(h0.w, qv1.z, qv1.w)
                     + dot2_h2_f32(h1.x, qv2.x, qv2.y) + dot2_h2_f32(h1.y, qv2.z, qv2.w)
                     + dot2_h2_f32(h1.z, qv3.x, qv3.y) + dot2_h2_f32(h1.w, qv3.z, qv3.w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) pd += __shfl_xor_sync(0xFFFFFFFFu, pd, o);

            float s = pd * scale;
            float nm = fmaxf(max_s, s);
            float corr = (l > 0.0f) ? expf(max_s - nm) : 0.0f;
            float w = expf(s - nm);
            l = l * corr + w;
            max_s = nm;
            acc2_h2_f32(h0.x, corr, w, acc[0], acc[1]);
            acc2_h2_f32(h0.y, corr, w, acc[2], acc[3]);
            acc2_h2_f32(h0.z, corr, w, acc[4], acc[5]);
            acc2_h2_f32(h0.w, corr, w, acc[6], acc[7]);
            acc2_h2_f32(h1.x, corr, w, acc[8], acc[9]);
            acc2_h2_f32(h1.y, corr, w, acc[10], acc[11]);
            acc2_h2_f32(h1.z, corr, w, acc[12], acc[13]);
            acc2_h2_f32(h1.w, corr, w, acc[14], acc[15]);
        }
    }

    if (lane == 0) {
        wm[warp] = max_s;
        wl[warp] = l;
    }
    if (lane < 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) wacc[warp][lane * 16 + r] = acc[r];
    }
    __syncthreads();

    if (tid == 0) {
        float gm = wm[0];
        for (int w = 1; w < 8; ++w) {
            if (wl[w] > 0.0f) gm = fmaxf(gm, wm[w]);
        }
        float gl = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float e = (wl[w] > 0.0f) ? expf(wm[w] - gm) : 0.0f;
            we[w] = e;
            gl += wl[w] * e;
        }
        float inv_gl = 1.0f / gl;
        for (int w = 0; w < 8; ++w) we[w] *= inv_gl;
    }
    __syncthreads();

    float sum0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum0 += wacc[w][tid] * we[w];
    float* dst = ctx + ((size_t)m * NH + h) * 512;
    dst[tid] = fp16_round ? round_f16_f32(sum0) : sum0;
    __syncthreads();

    if (lane >= 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) wacc[warp][(lane - 16) * 16 + r] = acc[r];
    }
    __syncthreads();

    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum1 += wacc[w][tid] * we[w];
    dst[256 + tid] = fp16_round ? round_f16_f32(sum1) : sum1;
}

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

__device__ __forceinline__ void hist_add_ord(
    uint32_t* hist,
    uint32_t ord,
    uint32_t prefix,
    uint32_t prefix_mask,
    int shift,
    uint32_t bin_mask,
    int lane
) {
    if ((ord & prefix_mask) == prefix) {
        uint32_t b = (ord >> shift) & bin_mask;
        uint32_t active = __activemask();
        uint32_t match = __match_any_sync(active, b);
        if (lane == (__ffs(match) - 1)) {
            atomicAdd(&hist[b], (uint32_t)__popc(match));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_topn_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V,
    int K,
    int N
) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t coarse[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_done;
    int k = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    if (k >= K || N <= 0 || V <= 0) return;

    const float* row = logits + (size_t)k * V;
    int target_n = min(N, V);
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)target_n;
        s_done = 0u;
    }
    __syncthreads();

    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        if (s_done) break;
        int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        int nbins = (pass < 2) ? 2048 : 1024;
        uint32_t bin_mask = (uint32_t)(nbins - 1);
        uint32_t prefix = s_prefix;
        uint32_t rem = s_rem;
        for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();

        if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                float4 v = __ldg(row4 + i4);
                hist_add_ord(hist, f32_to_ord(v.x), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.y), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.z), prefix, prefix_mask, shift, bin_mask, lane);
                hist_add_ord(hist, f32_to_ord(v.w), prefix, prefix_mask, shift, bin_mask, lane);
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                hist_add_ord(hist, f32_to_ord(__ldg(row + i)), prefix, prefix_mask, shift, bin_mask, lane);
            }
        }
        __syncthreads();

        uint32_t cs = 0u;
        int base = tid * 8;
        if (base < nbins) {
#pragma unroll
            for (int r = 0; r < 8; ++r) cs += hist[base + r];
        }
        coarse[tid] = cs;
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int n_coarse = nbins >> 3;
            int cut = 0;
            uint32_t cut_c = 0u;
            for (int cb = n_coarse - 1; cb >= 0; --cb) {
                uint32_t cc = coarse[cb];
                if (acc + cc >= rem) {
                    for (int r = 7; r >= 0; --r) {
                        int b = cb * 8 + r;
                        uint32_t c = hist[b];
                        if (acc + c >= rem) {
                            cut = b;
                            cut_c = c;
                            s_rem = rem - acc;
                            break;
                        }
                        acc += c;
                    }
                    break;
                }
                acc += cc;
            }
            s_prefix = prefix | ((uint32_t)cut << shift);
            if (s_rem == cut_c) {
                s_done = 1u;
            }
        }
        prefix_mask |= (bin_mask << shift);
        __syncthreads();
    }

    uint32_t cutoff = s_prefix;
    uint32_t exact_ge = s_done;
    if (tid == 0) s_count = 0u;
    __syncthreads();

    int32_t* dst = out_ids + (size_t)k * N;
    if (exact_ge) {
        if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                float4 v = __ldg(row4 + i4);
                int b = i4 * 4;
                if (f32_to_ord(v.x) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b;
                }
                if (f32_to_ord(v.y) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 1;
                }
                if (f32_to_ord(v.z) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 2;
                }
                if (f32_to_ord(v.w) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = b + 3;
                }
            }
        } else {
            for (int i = tid; i < V; i += 256) {
                if (f32_to_ord(__ldg(row + i)) >= cutoff) {
                    uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < (uint32_t)target_n) dst[p] = i;
                }
            }
        }
        return;
    }

    if (use_v4) {
        for (int i4 = tid; i4 < V4; i4 += 256) {
            float4 v = __ldg(row4 + i4);
            int b = i4 * 4;
            if (f32_to_ord(v.x) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b;
            }
            if (f32_to_ord(v.y) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 1;
            }
            if (f32_to_ord(v.z) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 2;
            }
            if (f32_to_ord(v.w) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = b + 3;
            }
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            if (f32_to_ord(__ldg(row + i)) > cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = i;
            }
        }
    }
    __syncthreads();

    if (s_count < (uint32_t)target_n) {
        for (int i = tid; i < V; i += 256) {
            if (s_count >= (uint32_t)target_n) break;
            if (f32_to_ord(__ldg(row + i)) == cutoff) {
                uint32_t p = atomicAdd(&s_count, 1u);
                if (p < (uint32_t)target_n) dst[p] = i;
            }
        }
    }
}

template <int CODE_ID>
__device__ __forceinline__ float dfly_cand_dot_sk(
    const uint8_t* __restrict__ W,
    const float* sx,
    int tok,
    int n_sb,
    int lane
) {
    const int sb_bytes = (CODE_ID == 3) ? 102
                       : (CODE_ID == 4) ? 134
                       : (CODE_ID == 5) ? 166
                       : (CODE_ID == 6) ? 198
                       : 262;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int d0 = g * 64 + sub * 4;
    const int d1 = d0 + 32;
    const uint8_t* row = W + (size_t)tok * n_sb * sb_bytes;
    float acc = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row + (size_t)s * sb_bytes;
        float base_d = 0.0f;
        uint32_t sc4 = 0u;
        if (lane == 0) {
            uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
            base_d = fp16_bits_to_f32(dh) * (1.0f / 255.0f);
            sc4 = (uint32_t)blk[2]
                | ((uint32_t)blk[3] << 8)
                | ((uint32_t)blk[4] << 16)
                | ((uint32_t)blk[5] << 24);
        }
        base_d = __shfl_sync(0xFFFFFFFFu, base_d, 0);
        sc4 = __shfl_sync(0xFFFFFFFFu, sc4, 0);
        float eff = base_d * (float)((sc4 >> (g * 8)) & 0xFFu);
        float4 w0 = sk_load_4_f32<CODE_ID>(blk, d0);
        float4 w1 = sk_load_4_f32<CODE_ID>(blk, d1);
        const float* sm = sx + s * 256;
        float4 a0 = *reinterpret_cast<const float4*>(sm + d0);
        float4 a1 = *reinterpret_cast<const float4*>(sm + d1);
        acc += (w0.x * a0.x + w0.y * a0.y + w0.z * a0.z + w0.w * a0.w
              + w1.x * a1.x + w1.y * a1.y + w1.z * a1.z + w1.w * a1.w) * eff;
    }
    return acc;
}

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
    if ((HID & 3) == 0 && HID <= 3072) {
        int H4 = HID >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* s4 = reinterpret_cast<float4*>(sx);
        for (int d = tid; d < H4; d += 256) {
            s4[d] = __ldg(x4 + d);
        }
    } else {
        for (int d = tid; d < HID && d < 3072; d += 256) {
            sx[d] = x[d];
        }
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
            acc += __ldg(row + d) * sx[d];
        }
    } else {
        int n_sb = HID >> 8;
        if (code_id == 8) {
            acc = dfly_cand_dot_sk<8>(W, sx, tok, n_sb, lane);
        } else if (code_id == 6) {
            acc = dfly_cand_dot_sk<6>(W, sx, tok, n_sb, lane);
        } else if (code_id == 4) {
            acc = dfly_cand_dot_sk<4>(W, sx, tok, n_sb, lane);
        } else if (code_id == 5) {
            acc = dfly_cand_dot_sk<5>(W, sx, tok, n_sb, lane);
        } else {
            acc = dfly_cand_dot_sk<3>(W, sx, tok, n_sb, lane);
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
