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

__device__ __forceinline__ double ops_rope_freq_f64(int pair_idx, float theta) {
    return exp(-((double)(2 * pair_idx) * (1.0 / 64.0)) * log((double)theta));
}

__device__ __forceinline__ void ops_rope_sincos_from_freq_f64(
    int pos,
    double freq,
    float& sn,
    float& cs
) {
    const double ang_raw = (double)pos * freq;
    const double k = rint(ang_raw * 0.159154943091895335768883763372514362);
    const double ang = fma(k, -6.283185307179586231995926937088370323, ang_raw);
    sincosf((float)ang, &sn, &cs);
}

__device__ __forceinline__ void ops_rope_sincos_f64(
    int pos,
    int pair_idx,
    float theta,
    float& sn,
    float& cs
) {
    ops_rope_sincos_from_freq_f64(pos, ops_rope_freq_f64(pair_idx, theta), sn, cs);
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
    float sn, cs;
    ops_rope_sincos_f64(pos, i, theta, sn, cs);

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
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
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
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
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

__device__ __forceinline__ uint32_t ops_load_u32_a2_ldg(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(p16) | ((uint32_t)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ uint4 ops_pack_8_f32_to_h2_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const __half2 h0 = __floats2half2_rn(v0, v1);
    const __half2 h1 = __floats2half2_rn(v2, v3);
    const __half2 h2 = __floats2half2_rn(v4, v5);
    const __half2 h3 = __floats2half2_rn(v6, v7);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3)
    );
}

template <int CODE>
__device__ __forceinline__ uint4 ops_decode_sk_sb_lane_f16(
    const uint8_t* __restrict__ blk,
    int lane,
    float eff,
    float neg_bias_eff
) {
    const uint8_t* pl = blk + 6;
    if (CODE == 8) {
        const uint32_t w0 = ops_load_u32_a2_ldg(pl + lane * 8);
        const uint32_t w1 = ops_load_u32_a2_ldg(pl + lane * 8 + 4);
        return ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    }
    uint32_t w_lo, w_hi;
    if (CODE == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl) + lane);
        const uint32_t hm = (uint32_t)__ldg(pl + 64 + lane);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = __byte_perm(a, b, 0x6420u)
             | ((hm << 2) & 0x00000004u)
             | ((hm << 9) & 0x00000400u)
             | ((hm << 16) & 0x00040000u)
             | ((hm << 23) & 0x04000000u);
        w_hi = __byte_perm(a, b, 0x7531u)
             | ((hm >> 2) & 0x00000004u)
             | ((hm << 5) & 0x00000400u)
             | ((hm << 12) & 0x00040000u)
             | ((hm << 19) & 0x04000000u);
    } else {
        const uint32_t nib4 = ops_load_u32_a2_ldg(pl + lane * 4);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
        if (CODE == 5) {
            const uint32_t hm = (uint32_t)__ldg(pl + 128 + lane);
            w_lo |= ((hm << 4) & 0x00000010u)
                  | ((hm << 11) & 0x00001000u)
                  | ((hm << 18) & 0x00100000u)
                  | ((hm << 25) & 0x10000000u);
            w_hi |= (hm & 0x00000010u)
                  | ((hm << 7) & 0x00001000u)
                  | ((hm << 14) & 0x00100000u)
                  | ((hm << 21) & 0x10000000u);
        } else if (CODE == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 128) + lane);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= __byte_perm(ha, hb, 0x6420u);
            w_hi |= __byte_perm(ha, hb, 0x7531u);
        }
    }
    return ops_pack_8_f32_to_h2_u4(
        fmaf((float)(w_lo & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)(w_lo >> 24), eff, neg_bias_eff),
        fmaf((float)(w_hi & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_bias_eff),
        fmaf((float)(w_hi >> 24), eff, neg_bias_eff)
    );
}

__device__ __forceinline__ uint4 ops_decode_sk_sb_lane_f16_dyn(
    const uint8_t* __restrict__ blk,
    int code_id,
    int lane,
    float eff,
    float half_bias
) {
    const float neg_b = -half_bias * eff;
    if (code_id == 4) return ops_decode_sk_sb_lane_f16<4>(blk, lane, eff, neg_b);
    if (code_id == 5) return ops_decode_sk_sb_lane_f16<5>(blk, lane, eff, neg_b);
    if (code_id == 6) return ops_decode_sk_sb_lane_f16<6>(blk, lane, eff, neg_b);
    if (code_id == 3) return ops_decode_sk_sb_lane_f16<3>(blk, lane, eff, neg_b);
    return ops_decode_sk_sb_lane_f16<8>(blk, lane, eff, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_matrix_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int r = (int)blockIdx.x;
    if (r >= N) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 3;
    const int n_sb = K >> 8;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* row = W + (size_t)r * (size_t)n_sb * (size_t)sb_bytes;
    uint4* dst4 = reinterpret_cast<uint4*>(out_f16 + (size_t)r * (size_t)K);

    for (int s = warp; s < n_sb; s += 8) {
        const uint8_t* blk = row + (size_t)s * (size_t)sb_bytes;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        dst4[(size_t)s * 32 + lane] = ops_decode_sk_sb_lane_f16_dyn(blk, code_id, lane, eff, half_bias);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_matrix_f16_v4(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n_sb = K >> 8;
    const size_t blk_idx = (size_t)blockIdx.x * 8 + (size_t)warp;
    if (blk_idx >= (size_t)N * (size_t)n_sb) return;
    const int g = lane >> 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* blk = W + blk_idx * (size_t)sb_bytes;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    const float eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
    reinterpret_cast<uint4*>(out_f16)[blk_idx * 32 + lane] =
        ops_decode_sk_sb_lane_f16_dyn(blk, code_id, lane, eff, half_bias);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_soa8_f16(
    const uint8_t* __restrict__ W_soa8,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int n_sb = K >> 8;
    const int blk_t = (int)blockIdx.x;
    const int tile = blk_t / n_sb;
    const int s = blk_t - tile * n_sb;
    if (tile >= (N >> 3)) return;
    const int r = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = r >> 2;
    const int sub = r & 3;
    const int g = lane >> 3;
    const int sb8_bytes = sk_sb_bytes(code_id) * 8;
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* sb = W_soa8 + ((size_t)tile * (size_t)n_sb + (size_t)s) * (size_t)sb8_bytes;

    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(sb) + r);
    const uint8_t sc = __ldg(sb + 16 + q * 16 + g * 4 + sub);
    const float eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    const float neg_b = -half_bias * eff;

    uint4 out_u4;
    if (code_id == 8) {
        const int sp = sub >> 1;
        const int hp = sub & 1;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + sp) * 512) + lane);
        const uint32_t w0 = (hp == 0) ? u.x : u.z;
        const uint32_t w1 = (hp == 0) ? u.y : u.w;
        out_u4 = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    } else {
        uint32_t w_lo, w_hi;
        if (code_id == 3) {
            const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 48 + q * 256) + lane * 4 + sub);
            const uint32_t hm = (uint32_t)__ldg(sb + 560 + q * 128 + lane * 4 + sub);
            const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
            const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
            w_lo = __byte_perm(a, b, 0x6420u)
                 | ((hm << 2) & 0x00000004u)
                 | ((hm << 9) & 0x00000400u)
                 | ((hm << 16) & 0x00040000u)
                 | ((hm << 23) & 0x04000000u);
            w_hi = __byte_perm(a, b, 0x7531u)
                 | ((hm >> 2) & 0x00000004u)
                 | ((hm << 5) & 0x00000400u)
                 | ((hm << 12) & 0x00040000u)
                 | ((hm << 19) & 0x04000000u);
        } else {
            const uint32_t nib4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 48 + q * 512) + lane * 4 + sub);
            const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
            const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
            w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
            w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
            if (code_id == 5) {
                const uint32_t hm = (uint32_t)__ldg(sb + 1072 + q * 128 + lane * 4 + sub);
                w_lo |= ((hm << 4) & 0x00000010u)
                      | ((hm << 11) & 0x00001000u)
                      | ((hm << 18) & 0x00100000u)
                      | ((hm << 25) & 0x10000000u);
                w_hi |= (hm & 0x00000010u)
                      | ((hm << 7) & 0x00001000u)
                      | ((hm << 14) & 0x00100000u)
                      | ((hm << 21) & 0x10000000u);
            } else if (code_id == 6) {
                const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 1072 + q * 256) + lane * 4 + sub);
                const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                w_lo |= __byte_perm(ha, hb, 0x6420u);
                w_hi |= __byte_perm(ha, hb, 0x7531u);
            }
        }
        out_u4 = ops_pack_8_f32_to_h2_u4(
            fmaf((float)(w_lo & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_lo >> 24), eff, neg_b),
            fmaf((float)(w_hi & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_hi >> 24), eff, neg_b)
        );
    }
    const size_t dst_row = (size_t)(tile * 8 + r) * (size_t)K + (size_t)s * 256 + (size_t)lane * 8;
    *reinterpret_cast<uint4*>(out_f16 + dst_row) = out_u4;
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
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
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
        const double freq = ops_rope_freq_f64(tid, theta);
        for (int m = 0; m < M; ++m) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
            float sn, cs;
            ops_rope_sincos_from_freq_f64(pos_arr[m], freq, sn, cs);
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
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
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
        if (tid < 64) {
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row) + tid);
            const uint32_t q4_hi = __ldg(reinterpret_cast<const uint32_t*>(row) + 64 + tid);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            const float sc0 = fp16_bits_to_f32(__ldg(sc16 + (tid >> 4)));
            const float sc1 = fp16_bits_to_f32(__ldg(sc16 + 4 + (tid >> 4)));
            const __half2 h0 = __floats2half2_rn((float)(int8_t)(q4 & 0xFFu) * sc0, (float)(int8_t)((q4 >> 8) & 0xFFu) * sc0);
            const __half2 h1 = __floats2half2_rn((float)(int8_t)((q4 >> 16) & 0xFFu) * sc0, (float)(int8_t)(q4 >> 24) * sc0);
            const __half2 h2 = __floats2half2_rn((float)(int8_t)(q4_hi & 0xFFu) * sc1, (float)(int8_t)((q4_hi >> 8) & 0xFFu) * sc1);
            const __half2 h3 = __floats2half2_rn((float)(int8_t)((q4_hi >> 16) & 0xFFu) * sc1, (float)(int8_t)(q4_hi >> 24) * sc1);
            reinterpret_cast<uint2*>(dst)[tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
            );
            reinterpret_cast<uint2*>(dst)[64 + tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
            );
        } else if (tid < 96) {
            const int t2 = tid - 64;
            reinterpret_cast<uint32_t*>(dst + 512)[t2] =
                __ldg(reinterpret_cast<const uint32_t*>(row + 528) + t2);
        }
    } else {
        if (tid < 64) {
            reinterpret_cast<uint4*>(dst)[tid] = __ldg(reinterpret_cast<const uint4*>(row) + tid);
        } else if (tid < 72) {
            const int t4 = tid - 64;
            reinterpret_cast<uint4*>(dst + 512)[t4] =
                __ldg(reinterpret_cast<const uint4*>(row + 1024) + t4);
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

__device__ __forceinline__ int ops_dp4a_s32(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* ap = reinterpret_cast<const int8_t*>(&a);
    const int8_t* bp = reinterpret_cast<const int8_t*>(&b);
    return c + (int)ap[0] * (int)bp[0] + (int)ap[1] * (int)bp[1]
             + (int)ap[2] * (int)bp[2] + (int)ap[3] * (int)bp[3];
#endif
}

__device__ __forceinline__ float ops_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ int ops_warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void ops_quantize_q8_1_warp_p(
    float v0,
    float v1,
    int4* q12_row,
    float4* ds4_ptr,
    int lane,
    int hi
) {
    float amax = ops_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = ops_warp_sum_i32(q0 + q1);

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
        float rmax = ops_warp_max(fmaxf(fabsf(r0), fabsf(r1)));
        dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = ops_warp_sum_i32(rq0 + rq1);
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

__device__ __forceinline__ uint32_t ops_pack_f32x2_to_h2_u32(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t ops_pack_h16x2_to_u32(__half a, __half b) {
    return ((uint32_t)__half_as_ushort(a)) | (((uint32_t)__half_as_ushort(b)) << 16);
}

__device__ __forceinline__ void ops_load_kv_slot_to_smem(
    __half* dst_row,
    const uint8_t* __restrict__ row,
    int kv_q8,
    int lane
) {
    if (kv_q8) {
        const int4 raw = __ldg(reinterpret_cast<const int4*>(row) + lane);
        const float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 512) + (lane >> 2)));
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.x & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.x >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.x >> 24) * sc,
            (float)(int8_t)(raw.y & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.y >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.y >> 24) * sc
        );
        d4[lane * 2 + 1] = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(raw.z & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.z >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.z >> 24) * sc,
            (float)(int8_t)(raw.w & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 8) & 0xFF) * sc,
            (float)(int8_t)((raw.w >> 16) & 0xFF) * sc,
            (float)(int8_t)(raw.w >> 24) * sc
        );
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 528) + lane);
    } else {
        const uint4* s4 = reinterpret_cast<const uint4*>(row);
        uint4* d4 = reinterpret_cast<uint4*>(dst_row);
        d4[lane * 2] = __ldg(s4 + lane * 2);
        d4[lane * 2 + 1] = __ldg(s4 + lane * 2 + 1);
        reinterpret_cast<uint32_t*>(dst_row + 512)[lane] =
            __ldg(reinterpret_cast<const uint32_t*>(row + 1024) + lane);
    }
}

__device__ __forceinline__ void ops_zero_kv_smem_row(__half* dst_row, int lane) {
    uint4* d4 = reinterpret_cast<uint4*>(dst_row);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    d4[lane * 2] = z;
    d4[lane * 2 + 1] = z;
    reinterpret_cast<uint32_t*>(dst_row + 512)[lane] = 0u;
}

__device__ __forceinline__ void ops_mla_tc_step8(
    const __half s_kv[8][584],
    float s_scores[8][16][8],
    const uint8_t s_valid[8],
    const uint32_t q_frag[9][2],
    float acc[8][4],
    float& m0,
    float& l0,
    float& m1,
    float& l1,
    int k_cnt,
    int warp,
    int groupID,
    int tid
) {
    const int d_base = warp * 64;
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
    {
        const uint32_t b_pe = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][512 + warp * 8 + tid * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
            : "r"(q_frag[8][0]), "r"(q_frag[8][1]), "r"(b_pe)
        );
    }

    s_scores[warp][groupID][tid * 2] = s0;
    s_scores[warp][groupID][tid * 2 + 1] = s1;
    s_scores[warp][groupID + 8][tid * 2] = s2;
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
    const bool v_odd = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
    const float kq_scale = 0.0625f;
    ts0 = v_even ? (ts0 * kq_scale) : -INFINITY;
    ts1 = v_odd ? (ts1 * kq_scale) : -INFINITY;
    ts2 = v_even ? (ts2 * kq_scale) : -INFINITY;
    ts3 = v_odd ? (ts3 * kq_scale) : -INFINITY;

    float tm0 = fmaxf(ts0, ts1);
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    const float m0_new = fmaxf(m0, tm0);
    const float exp_m0 = (l0 > 0.0f && m0_new > -1e30f) ? expf(m0 - m0_new) : 0.0f;
    const float p0 = (v_even && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
    const float p1 = (v_odd && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
    float tl0 = p0 + p1;
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
    tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
    l0 = l0 * exp_m0 + tl0;
    m0 = m0_new;

    float tm1 = fmaxf(ts2, ts3);
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    const float m1_new = fmaxf(m1, tm1);
    const float exp_m1 = (l1 > 0.0f && m1_new > -1e30f) ? expf(m1 - m1_new) : 0.0f;
    const float p2 = (v_even && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
    const float p3 = (v_odd && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
    float tl1 = p2 + p3;
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
    tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
    l1 = l1 * exp_m1 + tl1;
    m1 = m1_new;

    const uint32_t a0 = ops_pack_f32x2_to_h2_u32(p0, p1);
    const uint32_t a1 = ops_pack_f32x2_to_h2_u32(p2, p3);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        acc[u][0] *= exp_m0;
        acc[u][1] *= exp_m0;
        acc[u][2] *= exp_m1;
        acc[u][3] *= exp_m1;
        const int col_v = d_base + u * 8 + groupID;
        const uint32_t bv = ops_pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
            : "r"(a0), "r"(a1), "r"(bv)
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_paged_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    int max_blocks,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M || h_base >= NH || split_id >= split_kv) return;

    const int slen = seq_lens[m];
    const int pos = slen - 1;
    const int lo = is_swa ? max(0, pos + 1 - window) : 0;
    const int n_total = (pos >= lo) ? (pos - lo + 1) : 0;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = lo + split_id * chunk;
    const int k_end = min(pos + 1, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int swa_ring = (is_swa && block_tables) ? block_tables[(size_t)m * max_blocks] : 0;
    const int32_t* bt_row = (!is_swa && block_tables) ? (block_tables + (size_t)m * max_blocks) : nullptr;
    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const int slot = is_swa
                ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                : (bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size)));
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], cache + (size_t)slot * slot_bytes, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}


extern "C" __global__ __launch_bounds__(256, 4) void k_mla_paged_attn_tc_reduce(
    const float* __restrict__ part_acc_f32,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_ctx,
    int NH,
    int M,
    int split_kv,
    int fp16_round
) {
    __shared__ float s_w[32];
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const size_t base_slot = ((size_t)m * NH + h) * (size_t)split_kv;
    if (tid == 0) {
        float m_g = part_m[base_slot];
        for (int s = 1; s < split_kv; ++s) {
            if (part_l[base_slot + s] > 0.0f) {
                m_g = fmaxf(m_g, part_m[base_slot + s]);
            }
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

    float v0 = 0.0f, v1 = 0.0f;
    for (int s = 0; s < split_kv; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) {
            const float2 hv = __ldg(
                reinterpret_cast<const float2*>(part_acc_f32 + (base_slot + (size_t)s) * 512) + tid
            );
            v0 = fmaf(w, hv.x, v0);
            v1 = fmaf(w, hv.y, v1);
        }
    }
    if (fp16_round) {
        v0 = round_f16_f32(v0);
        v1 = round_f16_f32(v1);
    }
    reinterpret_cast<float2*>(out_ctx + ((size_t)m * NH + h) * 512)[tid] = make_float2(v0, v1);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_paged_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int anchor_pos = anchor_pos_ptr[0];
    const int pos = anchor_pos + m;
    const int n_total = pos + 1;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (kp < anchor_pos) {
                const int slot = bpow2
                    ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
                row = target_cache + (size_t)slot * slot_bytes;
            } else {
                row = draft_cache + (size_t)(kp - anchor_pos) * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}


extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prefill_fa2_tc(
    const uint16_t* __restrict__ q_f16_hm,
    const uint8_t* __restrict__ cache,
    const uint8_t* __restrict__ stage_opt,
    const float* __restrict__ sinks,
    uint16_t* __restrict__ ctx_f16_out,
    const int32_t* __restrict__ block_table,
    int p0,
    int stage_p0,
    int swa_ring,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int m = (int)blockIdx.y;
    if (m >= M || h_base >= NH) return;

    const int pos = p0 + m;
    const int lo = is_swa ? max(0, pos + 1 - window) : 0;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        q_frag[u][0] = (h0 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h0 * M + m) * 576 + col))
            : 0u;
        q_frag[u][1] = (h1 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h1 * M + m) * 576 + col))
            : 0u;
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        q_frag[8][0] = (h0 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h0 * M + m) * 576 + col_pe))
            : 0u;
        q_frag[8][1] = (h1 < NH)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_f16_hm + ((size_t)h1 * M + m) * 576 + col_pe))
            : 0u;
    }

    float m0 = (h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (h0 < NH) ? 1.0f : 0.0f;
    float m1 = (h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (h1 < NH) ? 1.0f : 0.0f;

    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = lo; k0 <= pos; k0 += 8) {
        const int k_cnt = min(8, pos + 1 - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (is_swa && stage_opt != nullptr && kp >= stage_p0) {
                row = stage_opt + (size_t)(kp - stage_p0) * slot_bytes;
            } else {
                const int slot = is_swa
                    ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                    : (bpow2
                        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)));
                row = cache + (size_t)slot * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 <= pos) __syncthreads();
    }

    if (h0 < NH) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        uint16_t* dst0 = ctx_f16_out + ((size_t)m * NH + h0) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][0] * inv0;
            float c1 = acc[u][1] * inv0;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(c0, c1);
        }
    }
    if (h1 < NH) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        uint16_t* dst1 = ctx_f16_out + ((size_t)m * NH + h1) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][2] * inv1;
            float c1 = acc[u][3] * inv1;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst1 + col) = __floats2half2_rn(c0, c1);
        }
    }
}

__device__ __forceinline__ void ops_load_sk_aos_lane(
    const uint8_t* __restrict__ blk,
    int code_id,
    int lane,
    int& w_lo,
    int& w_hi
) {
    const uint8_t* pl = blk + 6;
    if (code_id == 8) {
        w_lo = (int)ops_load_u32_a2_ldg(pl + lane * 8);
        w_hi = (int)ops_load_u32_a2_ldg(pl + lane * 8 + 4);
    } else if (code_id == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl) + lane);
        const uint32_t hm = (uint32_t)__ldg(pl + 64 + lane);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = (int)(__byte_perm(a, b, 0x6420u)
            | ((hm << 2) & 0x00000004u)
            | ((hm << 9) & 0x00000400u)
            | ((hm << 16) & 0x00040000u)
            | ((hm << 23) & 0x04000000u));
        w_hi = (int)(__byte_perm(a, b, 0x7531u)
            | ((hm >> 2) & 0x00000004u)
            | ((hm << 5) & 0x00000400u)
            | ((hm << 12) & 0x00040000u)
            | ((hm << 19) & 0x04000000u));
    } else {
        const uint32_t nib4 = ops_load_u32_a2_ldg(pl + lane * 4);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
        if (code_id == 5) {
            const uint32_t hm = (uint32_t)__ldg(pl + 128 + lane);
            w_lo |= (int)(((hm << 4) & 0x00000010u)
                        | ((hm << 11) & 0x00001000u)
                        | ((hm << 18) & 0x00100000u)
                        | ((hm << 25) & 0x10000000u));
            w_hi |= (int)((hm & 0x00000010u)
                        | ((hm << 7) & 0x00001000u)
                        | ((hm << 14) & 0x00100000u)
                        | ((hm << 21) & 0x10000000u));
        } else if (code_id == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 128) + lane);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
            w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
        }
    }
}

__device__ __forceinline__ void ops_load_sk_soa8_single_row(
    const uint8_t* __restrict__ sb,
    int code_id,
    int r_in_tile,
    int g,
    int lane,
    int& w_lo,
    int& w_hi,
    float& eff
) {
    const int q = r_in_tile >> 2;
    const int sub = r_in_tile & 3;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(sb) + r_in_tile);
    const uint8_t sc = __ldg(sb + 16 + q * 16 + g * 4 + sub);
    eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    if (code_id == 8) {
        const int sp = sub >> 1;
        const int hp = sub & 1;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(sb + 48 + (q * 2 + sp) * 512) + lane);
        w_lo = (int)((hp == 0) ? u.x : u.z);
        w_hi = (int)((hp == 0) ? u.y : u.w);
    } else if (code_id == 3) {
        const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 48 + q * 256) + lane * 4 + sub);
        const uint32_t hm = (uint32_t)__ldg(sb + 560 + q * 128 + lane * 4 + sub);
        const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
        const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
        w_lo = (int)(__byte_perm(a, b, 0x6420u)
            | ((hm << 2) & 0x00000004u)
            | ((hm << 9) & 0x00000400u)
            | ((hm << 16) & 0x00040000u)
            | ((hm << 23) & 0x04000000u));
        w_hi = (int)(__byte_perm(a, b, 0x7531u)
            | ((hm >> 2) & 0x00000004u)
            | ((hm << 5) & 0x00000400u)
            | ((hm << 12) & 0x00040000u)
            | ((hm << 19) & 0x04000000u));
    } else {
        const uint32_t nib4 = __ldg(reinterpret_cast<const uint32_t*>(sb + 48 + q * 512) + lane * 4 + sub);
        const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
        w_lo = (int)__byte_perm(lo_nib, hi_nib, 0x5140u);
        w_hi = (int)__byte_perm(lo_nib, hi_nib, 0x7362u);
        if (code_id == 5) {
            const uint32_t hm = (uint32_t)__ldg(sb + 1072 + q * 128 + lane * 4 + sub);
            w_lo |= (int)(((hm << 4) & 0x00000010u)
                        | ((hm << 11) & 0x00001000u)
                        | ((hm << 18) & 0x00100000u)
                        | ((hm << 25) & 0x10000000u));
            w_hi |= (int)((hm & 0x00000010u)
                        | ((hm << 7) & 0x00001000u)
                        | ((hm << 14) & 0x00100000u)
                        | ((hm << 21) & 0x10000000u));
        } else if (code_id == 6) {
            const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sb + 1072 + q * 256) + lane * 4 + sub);
            const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
            const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
            w_lo |= (int)__byte_perm(ha, hb, 0x6420u);
            w_hi |= (int)__byte_perm(ha, hb, 0x7531u);
        }
    }
}

template <int M_EXACT, bool HI_IN>
__device__ __forceinline__ void mla_vup_gate_sk_dp4a_core(
    const int4 s_q12[8][64],
    const float4 s_ds4[8][8],
    float s_out[8][64],
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out_opt,
    int NH,
    int M,
    int fp16_round,
    int code_id,
    int is_soa8,
    int blk64,
    int h,
    int warp,
    int lane
) {
    constexpr int M_CAP = (M_EXACT > 0) ? M_EXACT : 8;
    const int g = lane >> 3;
    const int l = lane & 7;
    const int j_base = blk64 * 64 + warp * 8;
    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const size_t row_bytes = (size_t)2 * (size_t)sb_bytes;
    const uint8_t* wv_base = kv_b_raw + ((size_t)h * 448 + 192) * row_bytes;
    const int tile_v = blk64 * 8 + warp;
    const size_t tile_bytes = (size_t)16 * (size_t)sb_bytes;

    for (int r = 0; r < 8; ++r) {
        const int j = j_base + r;
        float acc[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        if (code_id == 0) {
            const float* wv = reinterpret_cast<const float*>(kv_b_raw) + ((size_t)h * 448 + 192 + j) * 512;
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float* ch = ctx + ((size_t)m * NH + h) * 512;
                    float a = 0.0f;
                    for (int d = lane; d < 512; d += 32) {
                        a = fmaf(__ldg(wv + d), __ldg(ch + d), a);
                    }
                    acc[m] = a;
                }
            }
        } else {
            for (int s = 0; s < 2; ++s) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    ops_load_sk_soa8_single_row(
                        wv_base + (size_t)tile_v * tile_bytes + (size_t)s * (size_t)(sb_bytes * 8),
                        code_id, r, g, lane, w_lo, w_hi, eff
                    );
                } else {
                    const uint8_t* blk = wv_base + (size_t)j * row_bytes + (size_t)s * sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const int x_off = b * 8 + l;
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (M_EXACT > 0 || m < M) {
                        const float4 ds = s_ds4[m][b];
                        const int4 x12 = s_q12[m][x_off];
                        float term;
                        if constexpr (HI_IN) {
                            const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                            const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                            term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                        } else {
                            const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                            term = ds.x * (float)p1;
                        }
                        acc[m] = fmaf(eff, term, acc[m]);
                        if (code_id != 8 && l == 0) {
                            acc[m] = fmaf(-eff * half_bias, ds.z, acc[m]);
                        }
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
                    const size_t gi = ((size_t)m * NH + h) * 256 + j;
                    float val = v * sigmoidf_(__ldg(gate + gi));
                    if (fp16_round) val = round_f16_f32(val);
                    s_out[m][warp * 8 + r] = val;
                    if (o_out_opt != nullptr) {
                        o_out_opt[gi] = val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_vup_gate_sk_dp4a(
    const float* __restrict__ ctx,
    const uint8_t* __restrict__ kv_b_raw,
    const float* __restrict__ gate,
    float* __restrict__ o_out_opt,
    int4* __restrict__ q12_out_opt,
    float4* __restrict__ ds4_out_opt,
    int NH,
    int M,
    int fp16_round,
    int code_id,
    int is_soa8,
    int hi_in,
    int hi_out
) {
    __shared__ int4 s_q12[8][64];
    __shared__ float4 s_ds4[8][8];
    __shared__ float s_out[8][64];

    const int blk64 = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (blk64 >= 4 || h >= NH || M <= 0 || M > 8) return;

    for (int m = 0; m < M; ++m) {
        const float* ch = ctx + ((size_t)m * NH + h) * 512 + warp * 64;
        const float2 v = __ldg(reinterpret_cast<const float2*>(ch) + lane);
        ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[m][warp * 8], &s_ds4[m][warp], lane, hi_in);
    }
    __syncthreads();

    if (hi_in) {
        if (M == 1) {
            mla_vup_gate_sk_dp4a_core<1, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 2) {
            mla_vup_gate_sk_dp4a_core<2, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 4) {
            mla_vup_gate_sk_dp4a_core<4, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 5) {
            mla_vup_gate_sk_dp4a_core<5, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 6) {
            mla_vup_gate_sk_dp4a_core<6, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 8) {
            mla_vup_gate_sk_dp4a_core<8, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else {
            mla_vup_gate_sk_dp4a_core<0, true>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        }
    } else {
        if (M == 1) {
            mla_vup_gate_sk_dp4a_core<1, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 2) {
            mla_vup_gate_sk_dp4a_core<2, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 4) {
            mla_vup_gate_sk_dp4a_core<4, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 5) {
            mla_vup_gate_sk_dp4a_core<5, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 6) {
            mla_vup_gate_sk_dp4a_core<6, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else if (M == 8) {
            mla_vup_gate_sk_dp4a_core<8, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        } else {
            mla_vup_gate_sk_dp4a_core<0, false>(s_q12, s_ds4, s_out, ctx, kv_b_raw, gate, o_out_opt, NH, M, fp16_round, code_id, is_soa8, blk64, h, warp, lane);
        }
    }

    if (q12_out_opt != nullptr && ds4_out_opt != nullptr) {
        __syncthreads();
        if (warp < M) {
            const int b_out = h * 4 + blk64;
            const int k_tot = NH * 256;
            const int nb_tot = k_tot >> 6;
            const size_t qoff = (size_t)warp * (k_tot >> 3) + (size_t)b_out * 8;
            const size_t doff = (size_t)warp * nb_tot + b_out;
            ops_quantize_q8_1_warp_p(
                s_out[warp][lane * 2], s_out[warp][lane * 2 + 1],
                q12_out_opt + qoff, ds4_out_opt + doff, lane, hi_out
            );
        }
    }
}

__device__ __forceinline__ int ops_wk_grp_bytes(int code_id) {
    return (code_id == 3) ? 24
         : (code_id == 4) ? 32
         : (code_id == 5) ? 40
         : (code_id == 6) ? 48
         : 64;
}

extern "C" __global__ __launch_bounds__(256, 4) void k_repack_kvb_repacked_oop(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int NH,
    int code_id
) {
    const int h = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || part >= 34) return;

    const int sb_bytes = sk_sb_bytes(code_id);
    const size_t row_bytes = (size_t)2 * (size_t)sb_bytes;
    const size_t head_bytes = (size_t)448 * row_bytes;
    const uint8_t* h_src = src + (size_t)h * head_bytes;
    uint8_t* h_dst = dst + (size_t)h * head_bytes;

    if (part < 2) {
        const int s = part;
        const size_t wk_sb_bytes = (size_t)192 * (size_t)sb_bytes;
        uint8_t* sb_dst = h_dst + (size_t)s * wk_sb_bytes;
        if (tid < 192) {
            const uint8_t* blk = h_src + (size_t)tid * row_bytes + (size_t)s * sb_bytes;
            uint8_t* hd = sb_dst + tid * 6;
            hd[0] = blk[0]; hd[1] = blk[1]; hd[2] = blk[2];
            hd[3] = blk[3]; hd[4] = blk[4]; hd[5] = blk[5];
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int grp_stride = 192 * ops_wk_grp_bytes(code_id);
        uint8_t* pl_dst = sb_dst + 1152;
        for (int g = 0; g < 4; ++g) {
            uint8_t* g_dst = pl_dst + (size_t)g * (size_t)grp_stride;
            for (int i = warp; i < 192; i += 8) {
                const uint8_t* pl = h_src + (size_t)i * row_bytes + (size_t)s * sb_bytes + 6;
                if (code_id == 8) {
                    reinterpret_cast<uint16_t*>(g_dst + (size_t)i * 64)[lane] =
                        __ldg(reinterpret_cast<const uint16_t*>(pl + g * 64) + lane);
                } else if (code_id == 4) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                } else if (code_id == 5) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                    if (lane < 8) {
                        g_dst[192 * 32 + (size_t)i * 8 + lane] = __ldg(pl + 128 + g * 8 + lane);
                    }
                } else if (code_id == 6) {
                    g_dst[(size_t)i * 32 + lane] = __ldg(pl + g * 32 + lane);
                    if (lane < 16) {
                        g_dst[192 * 32 + (size_t)i * 16 + lane] = __ldg(pl + 128 + g * 16 + lane);
                    }
                } else {
                    if (lane < 16) {
                        g_dst[(size_t)i * 16 + lane] = __ldg(pl + g * 16 + lane);
                    }
                    if (lane < 8) {
                        g_dst[192 * 16 + (size_t)i * 8 + lane] = __ldg(pl + 64 + g * 8 + lane);
                    }
                }
            }
        }
    } else {
        const int tile = part - 2;
        if (tid >= 128) return;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int s = warp >> 1;
        const int q = warp & 1;
        const uint8_t* wv_src = h_src + (size_t)192 * row_bytes;
        uint8_t* wv_dst = h_dst + (size_t)192 * row_bytes;
        const uint8_t* r0 = wv_src + (size_t)(tile * 8 + q * 4 + 0) * row_bytes + (size_t)s * sb_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        uint8_t* dst_sb = wv_dst + ((size_t)tile * 2 + (size_t)s) * (size_t)(sb_bytes * 8);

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
        if (code_id == 8) {
            const int off = lane * 8;
            reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2) * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p0 + off), ops_load_u32_a2_ldg(p0 + off + 4),
                ops_load_u32_a2_ldg(p1 + off), ops_load_u32_a2_ldg(p1 + off + 4)
            );
            reinterpret_cast<uint4*>(dst_sb + 48 + (q * 2 + 1) * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p2 + off), ops_load_u32_a2_ldg(p2 + off + 4),
                ops_load_u32_a2_ldg(p3 + off), ops_load_u32_a2_ldg(p3 + off + 4)
            );
        } else if (code_id == 3) {
            const int off = lane * 2;
            const uint32_t q01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p0 + off))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p1 + off)) << 16);
            const uint32_t q23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p2 + off))
                               | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p3 + off)) << 16);
            reinterpret_cast<uint2*>(dst_sb + 48 + q * 256)[lane] = make_uint2(q01, q23);
            const uint32_t hb4 = (uint32_t)__ldg(p0 + 64 + lane)
                               | ((uint32_t)__ldg(p1 + 64 + lane) << 8)
                               | ((uint32_t)__ldg(p2 + 64 + lane) << 16)
                               | ((uint32_t)__ldg(p3 + 64 + lane) << 24);
            reinterpret_cast<uint32_t*>(dst_sb + 560 + q * 128)[lane] = hb4;
        } else {
            const int off = lane * 4;
            reinterpret_cast<uint4*>(dst_sb + 48 + q * 512)[lane] = make_uint4(
                ops_load_u32_a2_ldg(p0 + off), ops_load_u32_a2_ldg(p1 + off),
                ops_load_u32_a2_ldg(p2 + off), ops_load_u32_a2_ldg(p3 + off)
            );
            if (code_id == 5) {
                const uint32_t hb4 = (uint32_t)__ldg(p0 + 128 + lane)
                                   | ((uint32_t)__ldg(p1 + 128 + lane) << 8)
                                   | ((uint32_t)__ldg(p2 + 128 + lane) << 16)
                                   | ((uint32_t)__ldg(p3 + 128 + lane) << 24);
                reinterpret_cast<uint32_t*>(dst_sb + 1072 + q * 128)[lane] = hb4;
            } else if (code_id == 6) {
                const int hoff = 128 + lane * 2;
                const uint32_t h01 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p0 + hoff))
                                   | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p1 + hoff)) << 16);
                const uint32_t h23 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p2 + hoff))
                                   | ((uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p3 + hoff)) << 16);
                reinterpret_cast<uint2*>(dst_sb + 1072 + q * 256)[lane] = make_uint2(h01, h23);
            }
        }
    }
}

template <int CODE_ID, int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_grp_accum(
    const float qs[8][192],
    const uint8_t* __restrict__ sb_base,
    float acc0[M_CAP],
    float acc1[M_CAP],
    int g,
    int M
) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int grp_stride = 192 * ops_wk_grp_bytes(CODE_ID);
    const uint8_t* g_base = sb_base + 1152 + (size_t)g * (size_t)grp_stride;

    for (int i = warp * 4; i < 192; i += 32) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = i + u;
            float eff = 0.0f;
            if (lane == 0) {
                const uint8_t* hd = sb_base + r * 6;
                const uint16_t dh = *reinterpret_cast<const uint16_t*>(hd);
                eff = fp16_bits_to_f32(dh) * ((float)hd[2 + g] * (1.0f / 255.0f));
            }
            eff = __shfl_sync(0xFFFFFFFFu, eff, 0);
            float w0, w1;
            if (CODE_ID == 8) {
                const uint16_t w2 = __ldg(reinterpret_cast<const uint16_t*>(g_base + (size_t)r * 64) + lane);
                w0 = (float)(int8_t)(w2 & 0xFFu) * eff;
                w1 = (float)(int8_t)(w2 >> 8) * eff;
            } else if (CODE_ID == 4) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                w0 = ((float)(int)(nb & 0x0Fu) - 7.5f) * eff;
                w1 = ((float)(int)(nb >> 4) - 7.5f) * eff;
            } else if (CODE_ID == 5) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                const uint8_t hb = __ldg(g_base + 192 * 32 + (size_t)r * 8 + (lane >> 2));
                const int hsh = (lane & 3) * 2;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 1) << 4)) - 15.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 1)) & 1) << 4)) - 15.5f) * eff;
            } else if (CODE_ID == 6) {
                const uint8_t nb = __ldg(g_base + (size_t)r * 32 + lane);
                const uint8_t hb = __ldg(g_base + 192 * 32 + (size_t)r * 16 + (lane >> 1));
                const int hsh = (lane & 1) * 4;
                w0 = ((float)((int)(nb & 0x0Fu) | (((int)(hb >> hsh) & 3) << 4)) - 31.5f) * eff;
                w1 = ((float)((int)(nb >> 4) | (((int)(hb >> (hsh + 2)) & 3) << 4)) - 31.5f) * eff;
            } else {
                const uint8_t lb = __ldg(g_base + (size_t)r * 16 + (lane >> 1));
                const uint8_t hb = __ldg(g_base + 192 * 16 + (size_t)r * 8 + (lane >> 2));
                const int lsh = (lane & 1) * 4;
                const int hsh = (lane & 3) * 2;
                w0 = ((float)(((int)(lb >> lsh) & 3) | (((int)(hb >> hsh) & 1) << 2)) - 3.5f) * eff;
                w1 = ((float)(((int)(lb >> (lsh + 2)) & 3) | (((int)(hb >> (hsh + 1)) & 1) << 2)) - 3.5f) * eff;
            }
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_EXACT > 0 || m < M) {
                    const float qv = qs[m][r];
                    acc0[m] = fmaf(qv, w0, acc0[m]);
                    acc1[m] = fmaf(qv, w1, acc1[m]);
                }
            }
        }
    }
}

template <int M_EXACT, int M_CAP>
__device__ __forceinline__ void mla_prep_q_v2_dispatch(
    const float qs[8][192],
    float red[8][2][64],
    const uint8_t* __restrict__ sb_base,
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
    float acc0[M_CAP], acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (code_id == 8) mla_prep_q_grp_accum<8, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 6) mla_prep_q_grp_accum<6, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 4) mla_prep_q_grp_accum<4, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else if (code_id == 5) mla_prep_q_grp_accum<5, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);
    else mla_prep_q_grp_accum<3, M_EXACT, M_CAP>(qs, sb_base, acc0, acc1, g, M);

#pragma unroll
    for (int m0 = 0; m0 < M_CAP; m0 += 2) {
        if (M_EXACT > 0 || m0 < M) {
            if (m0 > 0) __syncthreads();
            red[warp][0][2 * lane] = acc0[m0];
            red[warp][0][2 * lane + 1] = acc1[m0];
            if (m0 + 1 < M_CAP && (M_EXACT > 0 || m0 + 1 < M)) {
                red[warp][1][2 * lane] = acc0[m0 + 1];
                red[warp][1][2 * lane + 1] = acc1[m0 + 1];
            }
            __syncthreads();
            if (tid < 128) {
                const int slot = tid >> 6;
                const int col = tid & 63;
                const int m = m0 + slot;
                if (m < M_CAP && (M_EXACT > 0 || m < M)) {
                    const float sum = red[0][slot][col] + red[1][slot][col]
                                    + red[2][slot][col] + red[3][slot][col]
                                    + red[4][slot][col] + red[5][slot][col]
                                    + red[6][slot][col] + red[7][slot][col];
                    qa[((size_t)m * NH + h) * 576 + col_base + col] =
                        fp16_round ? round_f16_f32(sum) : sum;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prep_q_sk_v2(
    const float* __restrict__ q_b,
    const uint8_t* __restrict__ kv_b_repacked,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ qa,
    int M,
    int NH,
    float theta,
    int fp16_round,
    int code_id
) {
    __shared__ float qs[8][192];
    __shared__ float red[8][2][64];
    const int h = (int)blockIdx.x;
    const int sg = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || sg >= 8 || M <= 0 || M > 8) return;

    if (tid < 192) {
        for (int m = 0; m < M; ++m) {
            qs[m][tid] = __ldg(q_b + ((size_t)m * NH + h) * 256 + tid);
        }
    }
    __syncthreads();

    const int s = sg >> 2;
    const int g = sg & 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const size_t head_bytes = (size_t)448 * 2 * (size_t)sb_bytes;
    const uint8_t* sb_base = kv_b_repacked + (size_t)h * head_bytes + (size_t)s * 192 * (size_t)sb_bytes;

    if (M == 1) mla_prep_q_v2_dispatch<1, 1>(qs, red, sb_base, qa, h, s, g, 1, NH, fp16_round, code_id);
    else if (M == 4) mla_prep_q_v2_dispatch<4, 4>(qs, red, sb_base, qa, h, s, g, 4, NH, fp16_round, code_id);
    else if (M == 8) mla_prep_q_v2_dispatch<8, 8>(qs, red, sb_base, qa, h, s, g, 8, NH, fp16_round, code_id);
    else if (M == 5) mla_prep_q_v2_dispatch<5, 5>(qs, red, sb_base, qa, h, s, g, 5, NH, fp16_round, code_id);
    else if (M == 6) mla_prep_q_v2_dispatch<6, 6>(qs, red, sb_base, qa, h, s, g, 6, NH, fp16_round, code_id);
    else if (M == 7) mla_prep_q_v2_dispatch<7, 7>(qs, red, sb_base, qa, h, s, g, 7, NH, fp16_round, code_id);
    else if (M == 2) mla_prep_q_v2_dispatch<2, 2>(qs, red, sb_base, qa, h, s, g, 2, NH, fp16_round, code_id);
    else if (M == 3) mla_prep_q_v2_dispatch<3, 3>(qs, red, sb_base, qa, h, s, g, 3, NH, fp16_round, code_id);
    else if (M <= 4) mla_prep_q_v2_dispatch<0, 4>(qs, red, sb_base, qa, h, s, g, M, NH, fp16_round, code_id);
    else mla_prep_q_v2_dispatch<0, 8>(qs, red, sb_base, qa, h, s, g, M, NH, fp16_round, code_id);

    if (sg == 0 && tid < 32) {
        const double freq = ops_rope_freq_f64(tid, theta);
        for (int m = 0; m < M; ++m) {
            const float* qb_h = q_b + ((size_t)m * NH + h) * 256;
            float sn, cs;
            ops_rope_sincos_from_freq_f64(pos_arr[m], freq, sn, cs);
            const float q0 = qb_h[192 + 2 * tid];
            const float q1 = qb_h[192 + 2 * tid + 1];
            const float r0 = q0 * cs - q1 * sn;
            const float r1 = q0 * sn + q1 * cs;
            float* qa_h = qa + ((size_t)m * NH + h) * 576;
            qa_h[512 + 2 * tid] = fp16_round ? round_f16_f32(r0) : r0;
            qa_h[512 + 2 * tid + 1] = fp16_round ? round_f16_f32(r1) : r1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_kvb_repacked_f16(
    const uint8_t* __restrict__ kv_b_repacked,
    uint16_t* __restrict__ out_f16,
    int NH,
    int code_id
) {
    const int h = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if (h >= NH || part >= 88) return;

    const int sb_bytes = sk_sb_bytes(code_id);
    const float half_bias = sk_half_bias(code_id);
    const size_t head_bytes = (size_t)448 * 2 * (size_t)sb_bytes;
    const uint8_t* h_src = kv_b_repacked + (size_t)h * head_bytes;
    uint16_t* h_dst = out_f16 + (size_t)h * 448 * 512;

    if (part < 24) {
        const int r = part * 8 + warp;
        const int g = lane >> 3;
        const int grp_stride = 192 * ops_wk_grp_bytes(code_id);
        for (int s = 0; s < 2; ++s) {
            const uint8_t* sb_base = h_src + (size_t)s * 192 * (size_t)sb_bytes;
            const uint8_t* hd = sb_base + r * 6;
            const uint16_t dh = *reinterpret_cast<const uint16_t*>(hd);
            const float eff = fp16_bits_to_f32(dh) * ((float)hd[2 + g] * (1.0f / 255.0f));
            const float neg_b = -half_bias * eff;
            const uint8_t* g_base = sb_base + 1152 + (size_t)g * (size_t)grp_stride;
            const int l = lane & 7;
            uint4 out_u4;
            if (code_id == 8) {
                const uint32_t w0 = ops_load_u32_a2_ldg(g_base + (size_t)r * 64 + l * 8);
                const uint32_t w1 = ops_load_u32_a2_ldg(g_base + (size_t)r * 64 + l * 8 + 4);
                out_u4 = ops_pack_8_f32_to_h2_u4(
                    (float)(int8_t)(w0 & 0xFFu) * eff, (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
                    (float)(int8_t)((w0 >> 16) & 0xFFu) * eff, (float)(int8_t)(w0 >> 24) * eff,
                    (float)(int8_t)(w1 & 0xFFu) * eff, (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
                    (float)(int8_t)((w1 >> 16) & 0xFFu) * eff, (float)(int8_t)(w1 >> 24) * eff
                );
            } else {
                uint32_t w_lo, w_hi;
                if (code_id == 3) {
                    const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(g_base + (size_t)r * 16) + l);
                    const uint32_t hm = (uint32_t)__ldg(g_base + 192 * 16 + (size_t)r * 8 + l);
                    const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
                    const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
                    w_lo = __byte_perm(a, b, 0x6420u)
                         | ((hm << 2) & 0x00000004u) | ((hm << 9) & 0x00000400u)
                         | ((hm << 16) & 0x00040000u) | ((hm << 23) & 0x04000000u);
                    w_hi = __byte_perm(a, b, 0x7531u)
                         | ((hm >> 2) & 0x00000004u) | ((hm << 5) & 0x00000400u)
                         | ((hm << 12) & 0x00040000u) | ((hm << 19) & 0x04000000u);
                } else {
                    const uint32_t nib4 = ops_load_u32_a2_ldg(g_base + (size_t)r * 32 + l * 4);
                    const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
                    const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
                    w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
                    w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
                    if (code_id == 5) {
                        const uint32_t hm = (uint32_t)__ldg(g_base + 192 * 32 + (size_t)r * 8 + l);
                        w_lo |= ((hm << 4) & 0x00000010u) | ((hm << 11) & 0x00001000u)
                              | ((hm << 18) & 0x00100000u) | ((hm << 25) & 0x10000000u);
                        w_hi |= (hm & 0x00000010u) | ((hm << 7) & 0x00001000u)
                              | ((hm << 14) & 0x00100000u) | ((hm << 21) & 0x10000000u);
                    } else if (code_id == 6) {
                        const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(g_base + 192 * 32 + (size_t)r * 16) + l);
                        const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                        const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                        w_lo |= __byte_perm(ha, hb, 0x6420u);
                        w_hi |= __byte_perm(ha, hb, 0x7531u);
                    }
                }
                out_u4 = ops_pack_8_f32_to_h2_u4(
                    fmaf((float)(w_lo & 0xFFu), eff, neg_b), fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
                    fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_lo >> 24), eff, neg_b),
                    fmaf((float)(w_hi & 0xFFu), eff, neg_b), fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
                    fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_hi >> 24), eff, neg_b)
                );
            }
            *reinterpret_cast<uint4*>(h_dst + (size_t)r * 512 + (size_t)s * 256 + lane * 8) = out_u4;
        }
    } else {
        const int vblk = part - 24;
        const int tile = vblk >> 1;
        const int s = vblk & 1;
        const int r = warp;
        const int g = lane >> 3;
        const uint8_t* wv_src = h_src + (size_t)192 * 2 * (size_t)sb_bytes;
        const uint8_t* sb = wv_src + ((size_t)tile * 2 + (size_t)s) * (size_t)(sb_bytes * 8);
        int w_lo, w_hi;
        float eff;
        ops_load_sk_soa8_single_row(sb, code_id, r, g, lane, w_lo, w_hi, eff);
        uint4 out_u4;
        if (code_id == 8) {
            out_u4 = ops_pack_8_f32_to_h2_u4(
                (float)(int8_t)(w_lo & 0xFF) * eff, (float)(int8_t)((w_lo >> 8) & 0xFF) * eff,
                (float)(int8_t)((w_lo >> 16) & 0xFF) * eff, (float)(int8_t)(w_lo >> 24) * eff,
                (float)(int8_t)(w_hi & 0xFF) * eff, (float)(int8_t)((w_hi >> 8) & 0xFF) * eff,
                (float)(int8_t)((w_hi >> 16) & 0xFF) * eff, (float)(int8_t)(w_hi >> 24) * eff
            );
        } else {
            const float neg_b = -half_bias * eff;
            out_u4 = ops_pack_8_f32_to_h2_u4(
                fmaf((float)(w_lo & 0xFFu), eff, neg_b), fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
                fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_lo >> 24), eff, neg_b),
                fmaf((float)(w_hi & 0xFFu), eff, neg_b), fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
                fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b), fmaf((float)(w_hi >> 24), eff, neg_b)
            );
        }
        *reinterpret_cast<uint4*>(h_dst + (size_t)(192 + tile * 8 + r) * 512 + (size_t)s * 256 + lane * 8) = out_u4;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_gather_rows_f16(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    uint16_t* __restrict__ dst_f16,
    int M_out,
    int D
) {
    const int d4_cnt = D >> 2;
    const size_t idx = (size_t)blockIdx.x * 256 + (size_t)threadIdx.x;
    const size_t total = (size_t)M_out * (size_t)d4_cnt;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)d4_cnt);
    const int c4 = (int)(idx - (size_t)r * (size_t)d4_cnt);
    const int tok = __ldg(tok_idx + r);
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + (size_t)tok * d4_cnt + c4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_swiglu_clamp_div_sq_gu_f16(
    const float* __restrict__ y_gu,
    const uint16_t* __restrict__ sq_fp16,
    uint16_t* __restrict__ out_f16,
    int M,
    int D,
    float limit
) {
    const int d4_cnt = D >> 2;
    const size_t idx = (size_t)blockIdx.x * 256 + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)d4_cnt;
    if (idx >= total) return;
    const int m = (int)(idx / (size_t)d4_cnt);
    const int c4 = (int)(idx - (size_t)m * (size_t)d4_cnt);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(y_gu + (size_t)m * (2 * D)) + c4);
    const float4 uv = __ldg(reinterpret_cast<const float4*>(y_gu + (size_t)m * (2 * D) + D) + c4);
    const uint2 sq4 = __ldg(reinterpret_cast<const uint2*>(sq_fp16) + c4);
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sq4.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sq4.y));

    const float o0 = __fdiv_rn(fminf(__fdiv_rn(gv.x, 1.0f + expf_poly_cpu(-gv.x)), limit) * fmaxf(-limit, fminf(limit, uv.x)), s01.x);
    const float o1 = __fdiv_rn(fminf(__fdiv_rn(gv.y, 1.0f + expf_poly_cpu(-gv.y)), limit) * fmaxf(-limit, fminf(limit, uv.y)), s01.y);
    const float o2 = __fdiv_rn(fminf(__fdiv_rn(gv.z, 1.0f + expf_poly_cpu(-gv.z)), limit) * fmaxf(-limit, fminf(limit, uv.z)), s23.x);
    const float o3 = __fdiv_rn(fminf(__fdiv_rn(gv.w, 1.0f + expf_poly_cpu(-gv.w)), limit) * fmaxf(-limit, fminf(limit, uv.w)), s23.y);
    const __half2 h0 = __floats2half2_rn(o0, o1);
    const __half2 h1 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_swiglu_unclamped_f16(
    const float* __restrict__ g,
    const float* __restrict__ u,
    uint16_t* __restrict__ out_f16,
    int n4
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= n4) return;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(g) + idx);
    const float4 uv = __ldg(reinterpret_cast<const float4*>(u) + idx);
    const float o0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    const float o1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    const float o2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
    const float o3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
    const __half2 h0 = __floats2half2_rn(o0, o1);
    const __half2 h1 = __floats2half2_rn(o2, o3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mul_sigmoid_gate_f16(
    const float* __restrict__ o_in,
    const float* __restrict__ gate,
    uint16_t* __restrict__ out_f16,
    int n4,
    int fp16_round
) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= n4) return;
    const float4 ov = __ldg(reinterpret_cast<const float4*>(o_in) + idx);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate) + idx);
    float r0 = ov.x * sigmoidf_(gv.x);
    float r1 = ov.y * sigmoidf_(gv.y);
    float r2 = ov.z * sigmoidf_(gv.z);
    float r3 = ov.w * sigmoidf_(gv.w);
    if (fp16_round) {
        r0 = round_f16_f32(r0); r1 = round_f16_f32(r1);
        r2 = round_f16_f32(r2); r3 = round_f16_f32(r3);
    }
    const __half2 h0 = __floats2half2_rn(r0, r1);
    const __half2 h1 = __floats2half2_rn(r2, r3);
    reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void k_rmsnorm_f16(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    uint16_t* __restrict__ out_f16,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    const float4* w4 = w_opt ? reinterpret_cast<const float4*>(w_opt) : nullptr;
    uint2* y2 = reinterpret_cast<uint2*>(out_f16 + (size_t)m * D);
    float ss = 0.0f;
    for (int d = tid; d < D4; d += 256) {
        const float4 v = __ldg(x4 + d);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);
    for (int d = tid; d < D4; d += 256) {
        float4 v = __ldg(x4 + d);
        if (w4) {
            const float4 w = __ldg(w4 + d);
            v.x = v.x * inv * w.x; v.y = v.y * inv * w.y;
            v.z = v.z * inv * w.z; v.w = v.w * inv * w.w;
        } else {
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y);
            v.z = round_f16_f32(v.z); v.w = round_f16_f32(v.w);
        }
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        y2[d] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_mla_pack_q_rope_from_f16(
    const float* __restrict__ qa_f32,
    const uint16_t* __restrict__ q_b_f16,
    const int32_t* __restrict__ pos_arr,
    uint16_t* __restrict__ q_f16_hm,
    int M,
    int NH,
    float theta,
    int fp16_round
) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= NH || m >= M) return;

    const float* qa_h = qa_f32 + ((size_t)m * NH + h) * 576;
    uint16_t* dst = q_f16_hm + ((size_t)h * M + m) * 576;
    const float2 qv = __ldg(reinterpret_cast<const float2*>(qa_h) + tid);
    float q0 = fp16_round ? round_f16_f32(qv.x) : qv.x;
    float q1 = fp16_round ? round_f16_f32(qv.y) : qv.y;
    reinterpret_cast<__half2*>(dst)[tid] = __floats2half2_rn(q0, q1);

    if (tid < 32) {
        const uint16_t* qb_h = q_b_f16 + ((size_t)m * NH + h) * 256;
        float sn, cs;
        ops_rope_sincos_f64(pos_arr[m], tid, theta, sn, cs);
        const float2 v = __half22float2(__ldg(reinterpret_cast<const __half2*>(qb_h + 192) + tid));
        const float r0 = v.x * cs - v.y * sn;
        const float r1 = v.x * sn + v.y * cs;
        reinterpret_cast<__half2*>(dst + 512)[tid] = __floats2half2_rn(r0, r1);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_rmsnorm_q8(
    const float* __restrict__ x,
    const float* __restrict__ w_opt,
    float* __restrict__ out_f32_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    const float2* x2 = reinterpret_cast<const float2*>(x + (size_t)m * D);
    const float2* w2 = w_opt ? reinterpret_cast<const float2*>(w_opt) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const float2 v = __ldg(x2 + b * 32 + lane);
        ss += v.x * v.x + v.y * v.y;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(x2 + idx);
        if (w2) {
            const float2 w = __ldg(w2 + idx);
            v.x = v.x * inv * w.x;
            v.y = v.y * inv * w.y;
        } else {
            v.x *= inv;
            v.y *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

__device__ __forceinline__ void ops_hist_add_top11(uint32_t* hist, uint32_t ord, int lane) {
    const uint32_t b = ord >> 21;
    const uint32_t active = __activemask();
    const uint32_t match = __match_any_sync(active, b);
    if (lane == (__ffs(match) - 1)) {
        atomicAdd(&hist[b], (uint32_t)__popc(match));
    }
}

__device__ __forceinline__ bool ops_warp_atomic_alloc(
    uint32_t* counter,
    bool pred,
    int lane,
    uint32_t& out_pos
) {
    const uint32_t active = __activemask();
    const uint32_t mask = __ballot_sync(active, pred);
    if (mask == 0u) return false;
    const int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(counter, (uint32_t)__popc(mask));
    }
    base = __shfl_sync(active, base, leader);
    if (pred) {
        out_pos = base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
        return true;
    }
    return false;
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_hist(
    const float* __restrict__ logits,
    uint32_t* __restrict__ g_hist,
    int V,
    int K,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    const int p = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || k >= K || V <= 0) return;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            ops_hist_add_top11(s_hist, f32_to_ord(v.x), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.y), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.z), lane);
            ops_hist_add_top11(s_hist, f32_to_ord(v.w), lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_hist_add_top11(s_hist, f32_to_ord(__ldg(row + i)), lane);
        }
    }
    __syncthreads();

    uint32_t* gh = g_hist + (size_t)k * 2048;
    for (int b = tid; b < 2048; b += 256) {
        const uint32_t cnt = s_hist[b];
        if (cnt != 0u) atomicAdd(&gh[b], cnt);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_prefix(
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int V,
    int K,
    int N
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t coarse[256];
    const int k = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (k >= K) return;

    uint32_t* gh = g_hist + (size_t)k * 2048;
    for (int b = tid; b < 2048; b += 256) {
        s_hist[b] = gh[b];
        gh[b] = 0u;
    }
    __syncthreads();

    uint32_t cs = 0u;
    const int base = tid * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) cs += s_hist[base + r];
    coarse[tid] = cs;
    __syncthreads();

    if (tid == 0) {
        const uint32_t target_n = (uint32_t)min(max(0, N), max(0, V));
        uint32_t acc = 0u;
        uint32_t cut_bin = 0u;
        uint32_t rem_in_cut = 0u;
        if (target_n > 0u) {
            for (int cb = 255; cb >= 0; --cb) {
                const uint32_t cc = coarse[cb];
                if (acc + cc >= target_n) {
                    for (int r = 7; r >= 0; --r) {
                        const int b = cb * 8 + r;
                        const uint32_t c = s_hist[b];
                        if (acc + c >= target_n) {
                            cut_bin = (uint32_t)b;
                            rem_in_cut = target_n - acc;
                            break;
                        }
                        acc += c;
                    }
                    break;
                }
                acc += cc;
            }
        }
        uint32_t* meta = g_meta + (size_t)k * 4;
        meta[0] = cut_bin;
        meta[1] = rem_in_cut;
        meta[2] = 0u;
        meta[3] = 0u;
    }
}

__device__ __forceinline__ void ops_topn_gather_emit(
    uint32_t ord,
    int idx,
    uint32_t cut_bin,
    uint32_t target_n,
    uint32_t eq_cap,
    uint32_t* gt_cnt_ptr,
    uint32_t* eq_cnt_ptr,
    int32_t* dst_ids,
    uint32_t* dst_eq_ords,
    int32_t* dst_eq_ids,
    int lane
) {
    const uint32_t bin = ord >> 21;
    uint32_t pos = 0u;
    if (ops_warp_atomic_alloc(gt_cnt_ptr, bin > cut_bin, lane, pos)) {
        if (pos < target_n) dst_ids[pos] = idx;
    }
    uint32_t epos = 0u;
    if (ops_warp_atomic_alloc(eq_cnt_ptr, bin == cut_bin, lane, epos)) {
        if (epos < eq_cap) {
            dst_eq_ords[epos] = ord;
            dst_eq_ids[epos] = idx;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_topn_v2_gather(
    const float* __restrict__ logits,
    uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_ids,
    uint32_t* __restrict__ eq_ords,
    int32_t* __restrict__ eq_ids,
    int V,
    int K,
    int N,
    int n_parts,
    int eq_cap
) {
    const int p = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || k >= K || V <= 0 || N <= 0) return;

    uint32_t* meta = g_meta + (size_t)k * 4;
    const uint32_t cut_bin = meta[0];
    const uint32_t target_n = (uint32_t)min(N, V);
    const uint32_t cap_u = (uint32_t)max(0, eq_cap);
    int32_t* dst_ids = out_ids + (size_t)k * N;
    uint32_t* dst_eq_ords = eq_ords + (size_t)k * eq_cap;
    int32_t* dst_eq_ids = eq_ids + (size_t)k * eq_cap;

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            ops_topn_gather_emit(f32_to_ord(v.x), b, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.y), b + 1, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.z), b + 2, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
            ops_topn_gather_emit(f32_to_ord(v.w), b + 3, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_topn_gather_emit(f32_to_ord(__ldg(row + i)), i, cut_bin, target_n, cap_u, meta + 2, meta + 3, dst_ids, dst_eq_ords, dst_eq_ids, lane);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_topn_v2_finish(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_ids,
    const uint32_t* __restrict__ eq_ords,
    const int32_t* __restrict__ eq_ids,
    int V,
    int K,
    int N,
    int eq_cap
) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t coarse[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_done;

    const int k = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (k >= K || V <= 0 || N <= 0) return;

    const uint32_t* meta = g_meta + (size_t)k * 4;
    const uint32_t cut_bin = meta[0];
    const uint32_t rem_in_cut = meta[1];
    const uint32_t gt_cnt = meta[2];
    const uint32_t eq_cnt = meta[3];
    const uint32_t target_n = (uint32_t)min(N, V);
    if (rem_in_cut == 0u || gt_cnt >= target_n) return;

    int32_t* dst = out_ids + (size_t)k * N;
    const uint32_t* my_eq_ords = eq_ords + (size_t)k * eq_cap;
    const int32_t* my_eq_ids = eq_ids + (size_t)k * eq_cap;
    const bool use_eq_buf = (eq_cnt <= (uint32_t)eq_cap);

    if (use_eq_buf && eq_cnt <= rem_in_cut) {
        for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
            const uint32_t pos = gt_cnt + i;
            if (pos < target_n) dst[pos] = my_eq_ids[i];
        }
        return;
    }

    if (tid == 0) {
        s_prefix = cut_bin << 21;
        s_rem = rem_in_cut;
        s_done = 0u;
    }
    __syncthreads();

    const float* row = logits + (size_t)k * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    uint32_t prefix_mask = 0xFFE00000u;
    for (int pass = 1; pass < 3; ++pass) {
        if (s_done) break;
        const int shift = (pass == 1) ? 10 : 0;
        const int nbins = (pass == 1) ? 2048 : 1024;
        const uint32_t bin_mask = (uint32_t)(nbins - 1);
        const uint32_t prefix = s_prefix;
        const uint32_t rem = s_rem;
        for (int b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();

        if (use_eq_buf) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                hist_add_ord(hist, my_eq_ords[i], prefix, prefix_mask, shift, bin_mask, lane);
            }
        } else if (use_v4) {
            for (int i4 = tid; i4 < V4; i4 += 256) {
                const float4 v = __ldg(row4 + i4);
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
        const int base = tid * 8;
        if (base < nbins) {
#pragma unroll
            for (int r = 0; r < 8; ++r) cs += hist[base + r];
        }
        coarse[tid] = cs;
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            const int n_coarse = nbins >> 3;
            int cut = 0;
            uint32_t cut_c = 0u;
            for (int cb = n_coarse - 1; cb >= 0; --cb) {
                const uint32_t cc = coarse[cb];
                if (acc + cc >= rem) {
                    for (int r = 7; r >= 0; --r) {
                        const int b = cb * 8 + r;
                        const uint32_t c = hist[b];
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

    const uint32_t cutoff = s_prefix;
    const uint32_t exact_ge = s_done;
    if (tid == 0) s_count = gt_cnt;
    __syncthreads();

    if (use_eq_buf) {
        if (exact_ge) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (my_eq_ords[i] >= cutoff) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < target_n) dst[p] = my_eq_ids[i];
                }
            }
            return;
        }
        for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
            if (my_eq_ords[i] > cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = my_eq_ids[i];
            }
        }
        __syncthreads();
        if (s_count < target_n) {
            for (uint32_t i = (uint32_t)tid; i < eq_cnt; i += 256u) {
                if (s_count >= target_n) break;
                if (my_eq_ords[i] == cutoff) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < target_n) dst[p] = my_eq_ids[i];
                }
            }
        }
        return;
    }

    const uint32_t bin_hi = cut_bin << 21;
    if (exact_ge) {
        for (int i = tid; i < V; i += 256) {
            const uint32_t ord = f32_to_ord(__ldg(row + i));
            if ((ord & 0xFFE00000u) == bin_hi && ord >= cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = i;
            }
        }
        return;
    }
    for (int i = tid; i < V; i += 256) {
        const uint32_t ord = f32_to_ord(__ldg(row + i));
        if ((ord & 0xFFE00000u) == bin_hi && ord > cutoff) {
            const uint32_t p = atomicAdd(&s_count, 1u);
            if (p < target_n) dst[p] = i;
        }
    }
    __syncthreads();
    if (s_count < target_n) {
        for (int i = tid; i < V; i += 256) {
            if (s_count >= target_n) break;
            const uint32_t ord = f32_to_ord(__ldg(row + i));
            if (ord == cutoff) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < target_n) dst[p] = i;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_cand_score_dp4a(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    int N,
    int HID,
    int code_id,
    int is_soa8,
    int hi
) {
    __shared__ int4 s_q12[384];
    __shared__ float4 s_ds4[48];
    __shared__ float s_part[2][4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = HID >> 6;
    if (HID <= 0 || HID > 3072 || (HID & 255) != 0) return;

    if (code_id != 0) {
        for (int b = warp; b < nb; b += 8) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + (size_t)b * 64) + lane);
            ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[b * 8], &s_ds4[b], lane, hi);
        }
        __syncthreads();
    }

    const int cand_local = warp >> 2;
    const int w4 = warp & 3;
    const int c_idx = (int)blockIdx.x * 2 + cand_local;

    float acc = 0.0f;
    if (c_idx < N) {
        const int tok = cand_ids[c_idx];
        if (code_id == 0) {
            const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
            for (int d = w4 * 32 + lane; d < HID; d += 128) {
                acc = fmaf(__ldg(row + d), __ldg(x + d), acc);
            }
        } else {
            const int n_sb = HID >> 8;
            const int sb_bytes = sk_sb_bytes(code_id);
            const float half_bias = sk_half_bias(code_id);
            const int g = lane >> 3;
            const int l = lane & 7;
            const int tile = tok >> 3;
            const int r_in_tile = tok & 7;
            const size_t soa8_sb_bytes = (size_t)sb_bytes * 8;

            for (int s = w4; s < n_sb; s += 4) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    const uint8_t* sb = W + ((size_t)tile * n_sb + (size_t)s) * soa8_sb_bytes;
                    ops_load_sk_soa8_single_row(sb, code_id, r_in_tile, g, lane, w_lo, w_hi, eff);
                } else {
                    const uint8_t* blk = W + ((size_t)tok * n_sb + (size_t)s) * (size_t)sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const float4 ds = s_ds4[b];
                const int4 x12 = s_q12[b * 8 + l];
                float term;
                if (hi) {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                    term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    term = ds.x * (float)p1;
                }
                acc = fmaf(eff, term, acc);
                if (code_id != 8 && l == 0) {
                    acc = fmaf(-eff * half_bias, ds.z, acc);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
    }
    if (lane == 0) {
        s_part[cand_local][w4] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const int c_out = (int)blockIdx.x * 2 + tid;
        if (c_out < N) {
            out_scores[c_out] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_max_part(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    int V,
    int M,
    int n_parts
) {
    __shared__ float sh[8];
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    float mx = -INFINITY;
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            mx = fmaxf(mx, __ldg(row + i));
        }
    }
    mx = ops_warp_max(mx);
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
        bm = ops_warp_max(bm);
        if (lane == 0) {
            part_max[(size_t)m * n_parts + p] = bm;
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void k_hy4_logits_max_finish(
    const float* __restrict__ part_max,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_counts,
    int M,
    int n_parts
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;
    const float* pm = part_max + (size_t)m * n_parts;
    float mx = -INFINITY;
    for (int p = lane; p < n_parts; p += 32) {
        mx = fmaxf(mx, pm[p]);
    }
    mx = ops_warp_max(mx);
    if (lane == 0) {
        out_max[m] = mx;
        out_counts[m] = 0u;
    }
}

__device__ __forceinline__ void ops_logits_compact_emit(
    float val,
    int idx,
    float cutoff,
    uint32_t cap_u,
    uint32_t* cnt_ptr,
    int32_t* dst_ids,
    float* dst_vals,
    int lane
) {
    uint32_t pos = 0u;
    if (ops_warp_atomic_alloc(cnt_ptr, val >= cutoff, lane, pos)) {
        if (pos < cap_u) {
            dst_ids[pos] = idx;
            dst_vals[pos] = val;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_compact_filter(
    const float* __restrict__ logits,
    const float* __restrict__ out_max,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_counts,
    int V,
    int M,
    float margin,
    int cap,
    int n_parts
) {
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float cutoff = out_max[m] - margin;
    const uint32_t cap_u = (uint32_t)max(0, cap);
    uint32_t* cnt_ptr = out_counts + m;
    int32_t* dst_ids = out_ids + (size_t)m * cap;
    float* dst_vals = out_vals + (size_t)m * cap;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            ops_logits_compact_emit(v.x, b, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.y, b + 1, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.z, b + 2, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.w, b + 3, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            ops_logits_compact_emit(__ldg(row + i), i, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_add_vec_f16_to_f32(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src_f16,
    int n
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    dst[i] += __half2float(*reinterpret_cast<const __half*>(src_f16 + i));
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_prefill_fa2_tc_q16(
    const uint16_t* __restrict__ q_f16_hm,
    const uint8_t* __restrict__ cache,
    const uint8_t* __restrict__ stage_opt,
    const float* __restrict__ sinks,
    uint16_t* __restrict__ ctx_f16_out,
    const int32_t* __restrict__ block_table,
    int p0,
    int stage_p0,
    int swa_ring,
    int block_size,
    int is_swa,
    int window,
    int kv_q8,
    int fp16_round,
    int NH,
    int M
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * 16;
    const int m0 = m_base + groupID;
    const int m1 = m0 + 8;
    if (h >= NH || m_base >= M) return;

    const int m_end = min(M, m_base + 16);
    const int pos0 = p0 + m0;
    const int pos1 = p0 + m1;
    const int lo0 = is_swa ? max(0, pos0 + 1 - window) : 0;
    const int lo1 = is_swa ? max(0, pos1 + 1 - window) : 0;
    const int pos_max = p0 + m_end - 1;
    const int lo_min = is_swa ? max(0, p0 + m_base + 1 - window) : 0;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const uint16_t* q_head = q_f16_hm + (size_t)h * (size_t)M * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        q_frag[u][0] = (m0 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m0 * 576 + col))
            : 0u;
        q_frag[u][1] = (m1 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m1 * 576 + col))
            : 0u;
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        q_frag[8][0] = (m0 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m0 * 576 + col_pe))
            : 0u;
        q_frag[8][1] = (m1 < M)
            ? __ldg(reinterpret_cast<const uint32_t*>(q_head + (size_t)m1 * 576 + col_pe))
            : 0u;
    }

    const float sink_h = sinks[h];
    float m0_s = (m0 < M) ? sink_h : -INFINITY;
    float l0_s = (m0 < M) ? 1.0f : 0.0f;
    float m1_s = (m1 < M) ? sink_h : -INFINITY;
    float l1_s = (m1 < M) ? 1.0f : 0.0f;

    const int wmask = window - 1;
    const bool wpow2 = (window > 0) && ((window & wmask) == 0);
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int swa_base = swa_ring * window;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = lo_min; k0 <= pos_max; k0 += 8) {
        const int k_cnt = min(8, pos_max + 1 - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (is_swa && stage_opt != nullptr && kp >= stage_p0) {
                row = stage_opt + (size_t)(kp - stage_p0) * slot_bytes;
            } else {
                const int slot = is_swa
                    ? (swa_base + (wpow2 ? (kp & wmask) : (kp % window)))
                    : (bpow2
                        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size)));
                row = cache + (size_t)slot * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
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
        {
            const uint32_t b_pe = *reinterpret_cast<const uint32_t*>(&s_kv[groupID][512 + warp * 8 + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(q_frag[8][0]), "r"(q_frag[8][1]), "r"(b_pe)
            );
        }

        s_scores[warp][groupID][tid * 2] = s0;
        s_scores[warp][groupID][tid * 2 + 1] = s1;
        s_scores[warp][groupID + 8][tid * 2] = s2;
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
        const int kp_even = k0 + tid * 2;
        const int kp_odd = kp_even + 1;
        const bool k_ev = (tid * 2 < k_cnt) && (s_valid[tid * 2] != 0);
        const bool k_od = (tid * 2 + 1 < k_cnt) && (s_valid[tid * 2 + 1] != 0);
        const bool v0_ev = (m0 < M) && k_ev && (kp_even >= lo0) && (kp_even <= pos0);
        const bool v0_od = (m0 < M) && k_od && (kp_odd >= lo0) && (kp_odd <= pos0);
        const bool v1_ev = (m1 < M) && k_ev && (kp_even >= lo1) && (kp_even <= pos1);
        const bool v1_od = (m1 < M) && k_od && (kp_odd >= lo1) && (kp_odd <= pos1);
        const float kq_scale = 0.0625f;
        ts0 = v0_ev ? (ts0 * kq_scale) : -INFINITY;
        ts1 = v0_od ? (ts1 * kq_scale) : -INFINITY;
        ts2 = v1_ev ? (ts2 * kq_scale) : -INFINITY;
        ts3 = v1_od ? (ts3 * kq_scale) : -INFINITY;

        float tm0 = fmaxf(ts0, ts1);
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        const float m0_new = fmaxf(m0_s, tm0);
        const float exp_m0 = (l0_s > 0.0f && m0_new > -1e30f) ? expf(m0_s - m0_new) : 0.0f;
        const float p0_v = (v0_ev && m0_new > -1e30f) ? expf(ts0 - m0_new) : 0.0f;
        const float p1_v = (v0_od && m0_new > -1e30f) ? expf(ts1 - m0_new) : 0.0f;
        float tl0 = p0_v + p1_v;
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        l0_s = l0_s * exp_m0 + tl0;
        m0_s = m0_new;

        float tm1 = fmaxf(ts2, ts3);
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        const float m1_new = fmaxf(m1_s, tm1);
        const float exp_m1 = (l1_s > 0.0f && m1_new > -1e30f) ? expf(m1_s - m1_new) : 0.0f;
        const float p2_v = (v1_ev && m1_new > -1e30f) ? expf(ts2 - m1_new) : 0.0f;
        const float p3_v = (v1_od && m1_new > -1e30f) ? expf(ts3 - m1_new) : 0.0f;
        float tl1 = p2_v + p3_v;
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l1_s = l1_s * exp_m1 + tl1;
        m1_s = m1_new;

        const uint32_t a0 = ops_pack_f32x2_to_h2_u32(p0_v, p1_v);
        const uint32_t a1 = ops_pack_f32x2_to_h2_u32(p2_v, p3_v);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u][0] *= exp_m0;
            acc[u][1] *= exp_m0;
            acc[u][2] *= exp_m1;
            acc[u][3] *= exp_m1;
            const int col_v = d_base + u * 8 + groupID;
            const uint32_t bv = ops_pack_h16x2_to_u32(s_kv[tid * 2][col_v], s_kv[tid * 2 + 1][col_v]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a0), "r"(a1), "r"(bv)
            );
        }
        if (k0 + 8 <= pos_max) __syncthreads();
    }

    if (m0 < M) {
        const float inv0 = (l0_s > 0.0f) ? (1.0f / l0_s) : 0.0f;
        uint16_t* dst0 = ctx_f16_out + ((size_t)m0 * NH + h) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][0] * inv0;
            float c1 = acc[u][1] * inv0;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst0 + col) = __floats2half2_rn(c0, c1);
        }
    }
    if (m1 < M) {
        const float inv1 = (l1_s > 0.0f) ? (1.0f / l1_s) : 0.0f;
        uint16_t* dst1 = ctx_f16_out + ((size_t)m1 * NH + h) * 512;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col = d_base + u * 8 + tid * 2;
            float c0 = acc[u][2] * inv1;
            float c1 = acc[u][3] * inv1;
            if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
            *reinterpret_cast<__half2*>(dst1 + col) = __floats2half2_rn(c0, c1);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_batch_k1_attn_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    int max_blocks,
    int block_size,
    const int32_t* __restrict__ anchor_pos_arr,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int req_i = m >> 1;
    const int anchor_pos = anchor_pos_arr[req_i];
    const int pos = anchor_pos + (m & 1);
    const int n_total = pos + 1;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* bt_row = block_tables + (size_t)req_i * (size_t)max_blocks;
    const int draft_base = req_i << 1;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int kp = k0 + warp;
            const uint8_t* row;
            if (kp < anchor_pos) {
                const int slot = bpow2
                    ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                    : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
                row = target_cache + (size_t)slot * slot_bytes;
            } else {
                row = draft_cache + (size_t)(draft_base + (kp - anchor_pos)) * slot_bytes;
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}


extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_prep_q8_batched(
    const float* __restrict__ d_h,
    const float* __restrict__ h_slots,
    const int32_t* __restrict__ ring_ids,
    const float* __restrict__ mtp_enorm,
    const float* __restrict__ mtp_hnorm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int h_row_stride,
    int n_req,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int req_i = (int)blockIdx.x;
    if (req_i >= n_req) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* e2 = reinterpret_cast<const float2*>(d_h + (size_t)(req_i * h_row_stride) * D);
    const float2* ew2 = reinterpret_cast<const float2*>(mtp_enorm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(e2 + i);
        ss_e += v.x * v.x + v.y * v.y;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)req_i * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(e2 + idx);
        const float2 w = __ldg(ew2 + idx);
        v.x = v.x * inv_e * w.x;
        v.y = v.y * inv_e * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)req_i * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)req_i * nb2 + b,
            lane, hi
        );
    }

    const int ring = ring_ids[req_i];
    const float2* h2 = reinterpret_cast<const float2*>(h_slots + (size_t)ring * D);
    const float2* hw2 = reinterpret_cast<const float2*>(mtp_hnorm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(h2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)req_i * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(h2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc1) hc1[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)req_i * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)req_i * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_mtp_add_batched(
    float* __restrict__ d_h,
    const float* __restrict__ gate,
    const float* __restrict__ delta,
    int D,
    int h_row_stride,
    int n_req
) {
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int req_i = (int)blockIdx.y;
    if (d >= D || req_i >= n_req) return;
    d_h[(size_t)(req_i * h_row_stride) * D + d] += gate[d] * delta[(size_t)req_i * D + d];
}

__device__ __forceinline__ float ops_decode_s8k_elem(const uint8_t* __restrict__ row, int d) {
    const int sb = d >> 8;
    const int i = d & 255;
    const int g = i >> 6;
    const uint8_t* blk = row + (size_t)sb * 262;
    const uint16_t hb = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float eff = fp16_bits_to_f32(hb) * ((float)blk[2 + g] / 255.0f);
    return (float)(int8_t)blk[6 + i] * eff;
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_hc_prep_q8(
    const uint8_t* __restrict__ embed_w_s8k,
    const int32_t* __restrict__ ids,
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ hc_hidden_norm,
    const float* __restrict__ hc_embed_norm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* hf2 = reinterpret_cast<const float2*>(hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D);
    const float2* hw2 = reinterpret_cast<const float2*>(hc_hidden_norm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(hf2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(hf2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)m * nb2 + b,
            lane, hi
        );
    }

    const int tok = ids[m];
    const uint8_t* erow = embed_w_s8k + (size_t)tok * (size_t)(D >> 8) * 262;
    const float2* ew2 = reinterpret_cast<const float2*>(hc_embed_norm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float vx = ops_decode_s8k_elem(erow, i * 2);
        const float vy = ops_decode_s8k_elem(erow, i * 2 + 1);
        ss_e += vx * vx + vy * vy;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float vx = ops_decode_s8k_elem(erow, idx * 2);
        float vy = ops_decode_s8k_elem(erow, idx * 2 + 1);
        const float2 w = __ldg(ew2 + idx);
        vx = vx * inv_e * w.x;
        vy = vy * inv_e * w.y;
        if (fp16_round) { vx = round_f16_f32(vx); vy = round_f16_f32(vy); }
        if (hc1) hc1[idx] = make_float2(vx, vy);
        ops_quantize_q8_1_warp_p(
            vx, vy,
            q12_out + (size_t)m * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)m * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256) void k_dfly_hcorr_conf(
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ delta,
    const float* __restrict__ conf_w,
    const float* __restrict__ conf_b,
    float* __restrict__ hcorr_out,
    float* __restrict__ conf_out,
    int D,
    int M,
    int compute_conf
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const float* hf_row = hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D;
    const float* del_row = delta + (size_t)m * D;
    float* dst_row = hcorr_out + (size_t)m * D;
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __ldg(hf_row + d) + __ldg(del_row + d);
        dst_row[d] = v;
        if (compute_conf) {
            dot = fmaf(v, __ldg(conf_w + d), dot);
        }
    }
    if (compute_conf) {
        dot = block_sum_256(dot, sh);
        if (tid == 0) {
            conf_out[m] = sigmoidf_(dot + conf_b[0]);
        }
    }
}

__device__ __forceinline__ float ops_block_sum_128(float v, float* s_red) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ops_idx_q8row_dot128(
    const uint8_t* __restrict__ w_q8row,
    const float* __restrict__ s_x,
    int row
) {
    const float sc = __ldg(reinterpret_cast<const float*>(w_q8row) + row);
    const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(w_q8row + 512 + (size_t)row * 128);
    float acc = 0.0f;
#pragma unroll 8
    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t w = __ldg(qs4 + k4);
        const int k = k4 << 2;
        acc = fmaf((float)(int8_t)(w & 0xFFu), s_x[k + 0], acc);
        acc = fmaf((float)(int8_t)((w >> 8) & 0xFFu), s_x[k + 1], acc);
        acc = fmaf((float)(int8_t)((w >> 16) & 0xFFu), s_x[k + 2], acc);
        acc = fmaf((float)(int8_t)(w >> 24), s_x[k + 3], acc);
    }
    return acc * sc;
}

__device__ __forceinline__ void ops_idx_pool_norm_rope_write(
    float wv,
    float* s_buf,
    float* s_red,
    const float* __restrict__ knw,
    uint16_t* __restrict__ kpool_dst,
    int grp_pos,
    float theta,
    float eps,
    int tid
) {
    const float ss = ops_block_sum_128(wv * wv, s_red);
    const float inv = rsqrtf(ss / 128.0f + eps);
    s_buf[tid] = wv * inv * __ldg(knw + tid);
    __syncthreads();
    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(grp_pos, tid, theta, sn, cs);
        const int p0 = 64 + tid * 2;
        const float x0 = s_buf[p0];
        const float x1 = s_buf[p0 + 1];
        s_buf[p0] = x0 * cs - x1 * sn;
        s_buf[p0 + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    kpool_dst[tid] = __half_as_ushort(__float2half(s_buf[tid]));
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_kvg_pool_write(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ phys_dsa,
    uint16_t* __restrict__ kpool_f16,
    int g_tok0,
    int n_grp,
    int p0,
    float theta,
    float eps
) {
    __shared__ float s_ikh[4][128];
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int g_idx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (g_idx >= n_grp) return;

    const int tok0 = g_tok0 + g_idx * 4;
    const int pos0 = p0 + tok0;
    const int phys_grp = __ldg(phys_dsa + tok0) >> 2;
    const float tw = __ldg(tk_nw + tid);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = __ldg(ik_f + (size_t)(tok0 + j) * 128 + tid);
        const float ss = ops_block_sum_128(x * x, s_red);
        s_ikh[j][tid] = x * rsqrtf(ss / 128.0f + eps) * tw;
    }
    __syncthreads();

    const float sc_v = __ldg(reinterpret_cast<const float*>(w_kv_q8row) + tid);
    const float sc_g = __ldg(reinterpret_cast<const float*>(w_kg_q8row) + tid);
    const uint32_t* qv4 = reinterpret_cast<const uint32_t*>(w_kv_q8row + 512 + (size_t)tid * 128);
    const uint32_t* qg4 = reinterpret_cast<const uint32_t*>(w_kg_q8row + 512 + (size_t)tid * 128);
    float iv0 = 0.0f, iv1 = 0.0f, iv2 = 0.0f, iv3 = 0.0f;
    float ig0 = 0.0f, ig1 = 0.0f, ig2 = 0.0f, ig3 = 0.0f;

    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t wv = __ldg(qv4 + k4);
        const uint32_t wg = __ldg(qg4 + k4);
        const int k = k4 << 2;
        const float v0 = (float)(int8_t)(wv & 0xFFu);
        const float v1 = (float)(int8_t)((wv >> 8) & 0xFFu);
        const float v2 = (float)(int8_t)((wv >> 16) & 0xFFu);
        const float v3 = (float)(int8_t)(wv >> 24);
        const float g0 = (float)(int8_t)(wg & 0xFFu);
        const float g1 = (float)(int8_t)((wg >> 8) & 0xFFu);
        const float g2 = (float)(int8_t)((wg >> 16) & 0xFFu);
        const float g3 = (float)(int8_t)(wg >> 24);

        const float4 x0 = *reinterpret_cast<const float4*>(&s_ikh[0][k]);
        iv0 = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, fmaf(v3, x0.w, iv0))));
        ig0 = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x0.z, fmaf(g3, x0.w, ig0))));
        const float4 x1 = *reinterpret_cast<const float4*>(&s_ikh[1][k]);
        iv1 = fmaf(v0, x1.x, fmaf(v1, x1.y, fmaf(v2, x1.z, fmaf(v3, x1.w, iv1))));
        ig1 = fmaf(g0, x1.x, fmaf(g1, x1.y, fmaf(g2, x1.z, fmaf(g3, x1.w, ig1))));
        const float4 x2 = *reinterpret_cast<const float4*>(&s_ikh[2][k]);
        iv2 = fmaf(v0, x2.x, fmaf(v1, x2.y, fmaf(v2, x2.z, fmaf(v3, x2.w, iv2))));
        ig2 = fmaf(g0, x2.x, fmaf(g1, x2.y, fmaf(g2, x2.z, fmaf(g3, x2.w, ig2))));
        const float4 x3 = *reinterpret_cast<const float4*>(&s_ikh[3][k]);
        iv3 = fmaf(v0, x3.x, fmaf(v1, x3.y, fmaf(v2, x3.z, fmaf(v3, x3.w, iv3))));
        ig3 = fmaf(g0, x3.x, fmaf(g1, x3.y, fmaf(g2, x3.z, fmaf(g3, x3.w, ig3))));
    }

    const float l0 = ig0 * sc_g + __ldg(ape + 0 * 128 + tid);
    const float l1 = ig1 * sc_g + __ldg(ape + 1 * 128 + tid);
    const float l2 = ig2 * sc_g + __ldg(ape + 2 * 128 + tid);
    const float l3 = ig3 * sc_g + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = (((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * sc_v) * inv_s;

    ops_idx_pool_norm_rope_write(
        wv_sum, s_acc, s_red, knw, kpool_f16 + (size_t)phys_grp * 128, pos0, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_ivg_write(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    float* __restrict__ ivg_tail,
    int M,
    float eps
) {
    __shared__ float s_ikh[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const float x = __ldg(ik_f + (size_t)m * 128 + tid);
    const float ss = ops_block_sum_128(x * x, s_red);
    s_ikh[tid] = x * rsqrtf(ss / 128.0f + eps) * __ldg(tk_nw + tid);
    __syncthreads();

    const float iv = ops_idx_q8row_dot128(w_kv_q8row, s_ikh, tid);
    const float ig = ops_idx_q8row_dot128(w_kg_q8row, s_ikh, tid);
    const int pos = __ldg(pos_arr + m);
    const int ring = __ldg(swa_rings + m);
    const size_t dst_off = ((size_t)ring * 16 + (size_t)(pos & 15)) * 256;
    ivg_tail[dst_off + tid] = iv;
    ivg_tail[dst_off + 128 + tid] = ig;
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_pool_from_tail(
    const float* __restrict__ ivg_tail,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    const int32_t* __restrict__ phys_dsa,
    uint16_t* __restrict__ kpool_f16,
    int M,
    float theta,
    float eps
) {
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    if ((pos & 3) != 3) return;

    const int ring = __ldg(swa_rings + m);
    const int slot_base = (pos & 15) & ~3;
    const int phys_grp = __ldg(phys_dsa + m) >> 2;
    const int grp_pos = pos - 3;
    const float* base = ivg_tail + ((size_t)ring * 16 + (size_t)slot_base) * 256;

    const float iv0 = __ldg(base + 0 * 256 + tid);
    const float iv1 = __ldg(base + 1 * 256 + tid);
    const float iv2 = __ldg(base + 2 * 256 + tid);
    const float iv3 = __ldg(base + 3 * 256 + tid);
    const float l0 = __ldg(base + 0 * 256 + 128 + tid) + __ldg(ape + 0 * 128 + tid);
    const float l1 = __ldg(base + 1 * 256 + 128 + tid) + __ldg(ape + 1 * 128 + tid);
    const float l2 = __ldg(base + 2 * 256 + 128 + tid) + __ldg(ape + 2 * 128 + tid);
    const float l3 = __ldg(base + 3 * 256 + 128 + tid) + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = ((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * inv_s;

    ops_idx_pool_norm_rope_write(
        wv_sum, s_acc, s_red, knw, kpool_f16 + (size_t)phys_grp * 128, grp_pos, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(64, 8) void k_idx_q_rope_f16(
    const float* __restrict__ iq_f32,
    uint16_t* __restrict__ iq_f16,
    const int32_t* __restrict__ pos_arr,
    int n_ih,
    int M,
    float theta
) {
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= n_ih || m >= M) return;

    const size_t base = ((size_t)m * (size_t)n_ih + (size_t)h) * 128;
    if (tid < 32) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(iq_f32 + base) + tid);
        reinterpret_cast<__half2*>(iq_f16 + base)[tid] = __floats2half2_rn(v.x, v.y);
    } else {
        const int i = tid - 32;
        const int pos = __ldg(pos_arr + m);
        float sn, cs;
        ops_rope_sincos_f64(pos, i, theta, sn, cs);
        const float2 v = __ldg(reinterpret_cast<const float2*>(iq_f32 + base + 64) + i);
        const float r0 = v.x * cs - v.y * sn;
        const float r1 = v.x * sn + v.y * cs;
        reinterpret_cast<__half2*>(iq_f16 + base + 64)[i] = __floats2half2_rn(r0, r1);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_score_tc(
    const uint16_t* __restrict__ iq_f16,
    const float* __restrict__ hw_f32,
    const uint16_t* __restrict__ kpool_f16,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_out,
    int max_blocks,
    int bt_stride,
    int block_size,
    int max_g,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_hw[16];

    const int tid_all = (int)threadIdx.x;
    const int n_top = index_topk / kpool - 1;
    const float hscale = 0.02209708691207961f;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int grp_per_blk = block_size / kpool;
    const int gmask = grp_per_blk - 1;
    const bool gpow2 = (grp_per_blk > 0) && ((grp_per_blk & gmask) == 0);
    const int gshift = gpow2 ? (__ffs(grp_per_blk) - 1) : 0;
    const uint2 zero2 = make_uint2(0u, 0u);

    if (bt_stride == 0 && M >= 8) {
        const int m0 = (int)blockIdx.x * 8;
        const int q_cnt = min(8, M - m0);
        if (q_cnt <= 0) return;

        int grp_max = 0;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const int gq = __ldg(pos_arr + m0 + qi) / kpool;
            if (gq > grp_max) grp_max = gq;
        }
        if (grp_max <= n_top) return;

        for (int g_base = (int)blockIdx.y * 32; g_base < grp_max; g_base += (int)gridDim.y * 32) {
            for (int j = 0; j < 8; ++j) {
                const int g_loc = warp * 8 + j;
                const int g = g_base + g_loc;
                uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
                if (g < grp_max) {
                    const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                    const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                    const int phys_grp = (blk_idx < max_blocks)
                        ? ((__ldg(block_tables + blk_idx) * grp_per_blk) + blk_off)
                        : 0;
                    const uint2* src2 = reinterpret_cast<const uint2*>(kpool_f16 + (size_t)phys_grp * 128);
                    dst2[lane] = __ldg(src2 + lane);
                } else {
                    dst2[lane] = zero2;
                }
            }
            __syncthreads();

            for (int qi = 0; qi < q_cnt; ++qi) {
                const int m_q = m0 + qi;
                const int grp_q = __ldg(pos_arr + m_q) / kpool;
                if (grp_q <= n_top || g_base >= grp_q) continue;

                if (tid_all < 16) {
                    s_hw[tid_all] = __ldg(hw_f32 + (size_t)m_q * 16 + tid_all) * hscale;
                }
                const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m_q * 2048);
                for (int idx = tid_all; idx < 256; idx += 128) {
                    const int r = idx >> 4;
                    const int c8 = (idx & 15) << 3;
                    *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 128; k += 8) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(b0)
                    );
                }

                const float w0 = s_hw[groupID];
                const float w1 = s_hw[groupID + 8];
                float v_even = fmaxf(0.0f, d0) * w0 + fmaxf(0.0f, d2) * w1;
                float v_odd  = fmaxf(0.0f, d1) * w0 + fmaxf(0.0f, d3) * w1;
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 4);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 8);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 16);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 4);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 8);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 16);

                if (groupID == 0) {
                    float* out_row = scores_out + (size_t)m_q * (size_t)max_g;
                    const int g0 = g_base + warp * 8 + tid * 2;
                    if (g0 < grp_q) out_row[g0] = v_even;
                    if (g0 + 1 < grp_q) out_row[g0 + 1] = v_odd;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int m = (int)blockIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (grp <= n_top) return;

    if (tid_all < 16) {
        s_hw[tid_all] = __ldg(hw_f32 + (size_t)m * 16 + tid_all) * hscale;
    }
    const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m * 2048);
    for (int idx = tid_all; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
    }

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)bt_stride;
    float* out_row = scores_out + (size_t)m * (size_t)max_g;

    for (int g_base = (int)blockIdx.y * 32; g_base < grp; g_base += (int)gridDim.y * 32) {
        for (int j = 0; j < 8; ++j) {
            const int g_loc = warp * 8 + j;
            const int g = g_base + g_loc;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
            if (g < grp) {
                const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                const int phys_grp = (blk_idx < max_blocks)
                    ? ((__ldg(bt_row + blk_idx) * grp_per_blk) + blk_off)
                    : 0;
                const uint2* src2 = reinterpret_cast<const uint2*>(kpool_f16 + (size_t)phys_grp * 128);
                dst2[lane] = __ldg(src2 + lane);
            } else {
                dst2[lane] = zero2;
            }
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }

        const float hw0 = s_hw[groupID];
        const float hw1 = s_hw[groupID + 8];
        float ev = fmaxf(d0, 0.0f) * hw0 + fmaxf(d2, 0.0f) * hw1;
        float od = fmaxf(d1, 0.0f) * hw0 + fmaxf(d3, 0.0f) * hw1;
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 4);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 4);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 8);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 8);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 16);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 16);
        if (groupID == 0) {
            const int g_ev = g_base + warp * 8 + tid * 2;
            if (g_ev < grp) out_row[g_ev] = ev;
            if (g_ev + 1 < grp) out_row[g_ev + 1] = od;
        }
        if (g_base + (int)gridDim.y * 32 < grp) __syncthreads();
    }
}

__device__ __forceinline__ uint32_t ops_f32_to_ord(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void ops_radix_find_bucket_2048(
    const uint32_t* s_hist,
    uint32_t* s_scan,
    uint32_t* s_meta,
    uint32_t rem,
    int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_hi = 2047 - tid * 8;
    uint32_t loc = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        loc += s_hist[b_hi - j];
    }
    uint32_t val = loc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, val, d);
        if (lane >= d) val += t;
    }
    if (lane == 31) s_scan[warp] = val;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = s_scan[w];
            s_scan[w] = run;
            run += c;
        }
    }
    __syncthreads();
    uint32_t before = s_scan[warp] + (val - loc);
    if (before < rem && before + loc >= rem) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c = s_hist[b_hi - j];
            if (before + c >= rem) {
                s_meta[0] = (uint32_t)(b_hi - j);
                s_meta[1] = rem - before;
                break;
            }
            before += c;
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_arr,
    int32_t* __restrict__ top_g_out,
    int max_g,
    int n_top,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M || n_top <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const float* row = scores + (size_t)m * (size_t)max_g;
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        atomicAdd(&s_hist[ops_f32_to_ord(__ldg(row + g)) >> 21], 1u);
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 21) == b0) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = tid; g < grp; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 10) == hi22) {
            atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    int32_t* out_row = top_g_out + (size_t)m * (size_t)n_top;

    for (int g0 = 0; g0 < grp; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t ord = (g < grp) ? ops_f32_to_ord(__ldg(row + g)) : 0u;
        const bool is_gt = (g < grp) && (ord > thresh);
        const bool is_eq = (g < grp) && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) out_row[pos_gt] = g;
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) out_row[gt_total + pos_eq] = g;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_build_union_mask(
    const int32_t* __restrict__ top_g,
    uint32_t* __restrict__ g_bits_ws,
    int32_t* __restrict__ u_groups,
    uint32_t* __restrict__ u_masks,
    int32_t* __restrict__ u_counts,
    int p0,
    int sub_m,
    int max_g,
    int n_top,
    int kpool,
    int n_blks
) {
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_tot;

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b >= n_blks) return;

    const int q0 = b * 32;
    const int bq = min(32, sub_m - q0);
    if (bq <= 0) {
        if (tid == 0) u_counts[b] = 0;
        return;
    }

    const int pos_max_blk = p0 + q0 + bq - 1;
    const int n_grp_blk = min(max_g, (pos_max_blk / kpool) + 1);
    uint32_t* bits = g_bits_ws + (size_t)b * (size_t)max_g;
    int32_t* ug_b = u_groups + (size_t)b * (size_t)max_g;
    uint32_t* um_b = u_masks + (size_t)b * (size_t)max_g;

    for (int g = tid; g < n_grp_blk; g += 256) bits[g] = 0u;
    __syncthreads();

    const int stride = n_top + 1;
    const int total_pairs = bq * stride;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int q = idx / stride;
        const int k = idx - q * stride;
        const int pos_q = p0 + q0 + q;
        const int grp_q = pos_q / kpool;
        if (grp_q <= n_top) {
            if (k <= grp_q && k < n_grp_blk) {
                atomicOr(&bits[k], 1u << q);
            }
        } else {
            const int g = (k < n_top) ? __ldg(top_g + (size_t)(q0 + q) * (size_t)n_top + k) : grp_q;
            if (g >= 0 && g < n_grp_blk) {
                atomicOr(&bits[g], 1u << q);
            }
        }
    }
    __syncthreads();

    if (tid == 0) s_tot = 0u;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    for (int g0 = 0; g0 < n_grp_blk; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t mask = (g < n_grp_blk) ? bits[g] : 0u;
        const bool nz = (mask != 0u);
        const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) s_cnt[warp] = __popc(m_nz);
        __syncthreads();
        if (tid == 0) {
            uint32_t r = s_tot;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_cnt[w];
                s_cnt[w] = r;
                r += c;
            }
            s_tot = r;
        }
        __syncthreads();
        if (nz) {
            const uint32_t out_u = s_cnt[warp] + (uint32_t)__popc(m_nz & lo_mask);
            ug_b[out_u] = g;
            um_b[out_u] = mask;
        }
        __syncthreads();
    }
    if (tid == 0) u_counts[b] = (int32_t)s_tot;
}

extern "C" __global__ __launch_bounds__(256) void k_kv_gather_sparse_f16(
    const uint8_t* __restrict__ cache,
    uint16_t* __restrict__ k_tile_f16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ u_groups,
    int block_size,
    int kv_q8,
    int kpool,
    int u0,
    int n_u_tile,
    int pos_max_blk
) {
    const int j = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int k_len = n_u_tile * kpool;
    if (j >= k_len) return;

    const int u_idx = j / kpool;
    const int sub = j - u_idx * kpool;
    const int g = __ldg(u_groups + u0 + u_idx);
    const int kp = g * kpool + sub;
    uint16_t* dst = k_tile_f16 + (size_t)j * 576;

    if (kp < 0 || kp > pos_max_blk) {
        if (tid < 72) {
            reinterpret_cast<uint4*>(dst)[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const int slot = bpow2
        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
    const size_t rb = kv_q8 ? 656 : 1152;
    const uint8_t* row = cache + (size_t)slot * rb;

    if (kv_q8) {
        if (tid < 64) {
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row) + tid);
            const uint32_t q4_hi = __ldg(reinterpret_cast<const uint32_t*>(row) + 64 + tid);
            const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(row + 512);
            const float sc0 = fp16_bits_to_f32(__ldg(sc16 + (tid >> 4)));
            const float sc1 = fp16_bits_to_f32(__ldg(sc16 + 4 + (tid >> 4)));
            const __half2 h0 = __floats2half2_rn((float)(int8_t)(q4 & 0xFFu) * sc0, (float)(int8_t)((q4 >> 8) & 0xFFu) * sc0);
            const __half2 h1 = __floats2half2_rn((float)(int8_t)((q4 >> 16) & 0xFFu) * sc0, (float)(int8_t)(q4 >> 24) * sc0);
            const __half2 h2 = __floats2half2_rn((float)(int8_t)(q4_hi & 0xFFu) * sc1, (float)(int8_t)((q4_hi >> 8) & 0xFFu) * sc1);
            const __half2 h3 = __floats2half2_rn((float)(int8_t)((q4_hi >> 16) & 0xFFu) * sc1, (float)(int8_t)(q4_hi >> 24) * sc1);
            reinterpret_cast<uint2*>(dst)[tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)
            );
            reinterpret_cast<uint2*>(dst)[64 + tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
            );
        } else if (tid < 96) {
            const int t2 = tid - 64;
            reinterpret_cast<uint32_t*>(dst + 512)[t2] =
                __ldg(reinterpret_cast<const uint32_t*>(row + 528) + t2);
        }
    } else {
        if (tid < 64) {
            reinterpret_cast<uint4*>(dst)[tid] = __ldg(reinterpret_cast<const uint4*>(row) + tid);
        } else if (tid < 72) {
            const int t4 = tid - 64;
            reinterpret_cast<uint4*>(dst + 512)[t4] =
                __ldg(reinterpret_cast<const uint4*>(row + 1024) + t4);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void k_mla_tile_softmax_sparse_f32_f16(
    const float* __restrict__ s_tile,
    uint16_t* __restrict__ p_tile,
    float* __restrict__ m_state,
    float* __restrict__ l_state,
    float* __restrict__ tile_corr,
    const int32_t* __restrict__ u_groups,
    const uint32_t* __restrict__ u_masks,
    int h0,
    int hc,
    int q0,
    int bq,
    int m_stride,
    int k_len,
    int u0,
    int p0_blk,
    int kpool
) {
    __shared__ float sh[8];
    __shared__ float s_nm;
    const int h_rel = (int)blockIdx.x;
    const int q_loc = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h_rel >= hc || q_loc >= bq) return;

    const int h = h0 + h_rel;
    const int q_pos = p0_blk + q_loc;
    const uint32_t q_bit = 1u << q_loc;
    const size_t row_off = ((size_t)h_rel * (size_t)bq + (size_t)q_loc) * (size_t)k_len;
    const float* s_row = s_tile + row_off;
    uint16_t* p_row = p_tile + row_off;

    float tmax = -3.0e38f;
    for (int j = tid; j < k_len; j += 256) {
        const int u_idx = j / kpool;
        const int sub = j - u_idx * kpool;
        if ((__ldg(u_masks + u0 + u_idx) & q_bit) != 0u) {
            const int kp = __ldg(u_groups + u0 + u_idx) * kpool + sub;
            if (kp <= q_pos) {
                tmax = fmaxf(tmax, __ldg(s_row + j));
            }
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

    const float row_tmax = s_nm;
    if (row_tmax <= -1.0e37f) {
        if (tid == 0) tile_corr[(size_t)h_rel * (size_t)bq + (size_t)q_loc] = 1.0f;
        for (int j = tid; j < k_len; j += 256) p_row[j] = 0u;
        return;
    }

    const size_t st_idx = (size_t)h * (size_t)m_stride + (size_t)(q0 + q_loc);
    const float old_m = m_state[st_idx];
    const float nm = fmaxf(old_m, row_tmax);
    float lsum = 0.0f;
    for (int j = tid; j < k_len; j += 256) {
        const int u_idx = j / kpool;
        const int sub = j - u_idx * kpool;
        const bool ok = ((__ldg(u_masks + u0 + u_idx) & q_bit) != 0u)
            && (__ldg(u_groups + u0 + u_idx) * kpool + sub <= q_pos);
        if (ok) {
            const float p = expf(__ldg(s_row + j) - nm);
            lsum += p;
            p_row[j] = __half_as_ushort(__float2half(p));
        } else {
            p_row[j] = 0u;
        }
    }
    const float tile_l = block_sum_256(lsum, sh);
    if (tid == 0) {
        const float corr = expf(old_m - nm);
        m_state[st_idx] = nm;
        l_state[st_idx] = l_state[st_idx] * corr + tile_l;
        tile_corr[(size_t)h_rel * (size_t)bq + (size_t)q_loc] = corr;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_mla_paged_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ top_g,
    int max_blocks,
    int block_size,
    int n_top,
    int index_topk,
    int kpool,
    int kv_q8,
    int fp16_round,
    int NH,
    int M,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= M || h_base >= NH || split_id >= split_kv) return;

    const int slen = seq_lens[m];
    const int pos = slen - 1;
    const int grp = (pos >= 0) ? (pos / kpool) : 0;
    const bool use_sparse = (pos >= index_topk) && (grp > n_top);
    const int n_top_keys = n_top * kpool;
    const int n_own = (pos >= 0) ? (pos - grp * kpool + 1) : 0;
    const int n_total = (pos >= 0) ? (use_sparse ? (n_top_keys + n_own) : (pos + 1)) : 0;
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)max_blocks;
    const int32_t* top_row = top_g + (size_t)m * (size_t)n_top;
    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            int kp;
            if (use_sparse) {
                if (idx < n_top_keys) {
                    const int gi = idx / kpool;
                    const int sub = idx - gi * kpool;
                    kp = __ldg(top_row + gi) * kpool + sub;
                } else {
                    kp = grp * kpool + (idx - n_top_keys);
                }
            } else {
                kp = idx;
            }
            const int slot = bpow2
                ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], cache + (size_t)slot * slot_bytes, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}

struct DflyLoopCtrl {
    float u_draws[8];
    float inv_temp;
    float top_p;
    int32_t top_k;
    float cont_thr;
};

struct DflyLoopOut {
    int32_t stop_flag;
    int32_t draft_n;
    int32_t toks[7];
    float confs[7];
    int32_t q_counts[7];
    int32_t _pad;
    int32_t q_ids[7][64];
    float q_probs[7][64];
};

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_rms_resid_norm_q8(
    float* __restrict__ x,
    const float* __restrict__ o,
    const float* __restrict__ post_proj_norm,
    const float* __restrict__ post_attn_norm,
    float* __restrict__ out_f32_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    float2* x2 = reinterpret_cast<float2*>(x + (size_t)m * D);
    const float2* o2 = reinterpret_cast<const float2*>(o + (size_t)m * D);
    const float2* wp2 = reinterpret_cast<const float2*>(post_proj_norm);
    const float2* wa2 = post_attn_norm ? reinterpret_cast<const float2*>(post_attn_norm) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss_o = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const float2 ov = __ldg(o2 + b * 32 + lane);
        ss_o += ov.x * ov.x + ov.y * ov.y;
    }
    ss_o = block_sum_256(ss_o, sh);
    const float inv_o = rsqrtf(ss_o / (float)D + eps);

    float ss_x = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        const float2 ov = __ldg(o2 + idx);
        const float2 wp = __ldg(wp2 + idx);
        float rx = ov.x * inv_o * wp.x;
        float ry = ov.y * inv_o * wp.y;
        if (fp16_round) {
            rx = round_f16_f32(rx);
            ry = round_f16_f32(ry);
        }
        float2 xv = x2[idx];
        xv.x += rx;
        xv.y += ry;
        x2[idx] = xv;
        ss_x += xv.x * xv.x + xv.y * xv.y;
    }
    ss_x = block_sum_256(ss_x, sh);
    const float inv_x = rsqrtf(ss_x / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = x2[idx];
        if (wa2) {
            const float2 w = __ldg(wa2 + idx);
            v.x = v.x * inv_x * w.x;
            v.y = v.y * inv_x * w.y;
        } else {
            v.x *= inv_x;
            v.y *= inv_x;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_add_norm_q8(
    float* __restrict__ x,
    const float* __restrict__ add,
    const float* __restrict__ norm_w_opt,
    float* __restrict__ out_f32_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nb = D >> 6;
    const int k8 = D >> 3;
    float2* x2 = reinterpret_cast<float2*>(x + (size_t)m * D);
    const float2* a2 = reinterpret_cast<const float2*>(add + (size_t)m * D);
    const float2* w2 = norm_w_opt ? reinterpret_cast<const float2*>(norm_w_opt) : nullptr;
    float2* y2 = out_f32_opt ? reinterpret_cast<float2*>(out_f32_opt + (size_t)m * D) : nullptr;

    float ss = 0.0f;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 xv = x2[idx];
        const float2 av = __ldg(a2 + idx);
        xv.x += av.x;
        xv.y += av.y;
        x2[idx] = xv;
        ss += xv.x * xv.x + xv.y * xv.y;
    }
    ss = block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / (float)D + eps);

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = x2[idx];
        if (w2) {
            const float2 w = __ldg(w2 + idx);
            v.x = v.x * inv * w.x;
            v.y = v.y * inv * w.y;
        } else {
            v.x *= inv;
            v.y *= inv;
        }
        if (fp16_round) {
            v.x = round_f16_f32(v.x);
            v.y = round_f16_f32(v.y);
        }
        if (y2) y2[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8 + (size_t)b * 8,
            ds4_out + (size_t)m * nb + b,
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_add_final_norm(
    float* __restrict__ x,
    const float* __restrict__ add,
    const float* __restrict__ norm_w_opt,
    float* __restrict__ out_f32,
    int D,
    int M,
    float eps,
    int fp16_round
) {
    __shared__ float sh[8];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    float* xr = x + (size_t)m * D;
    const float* ar = add + (size_t)m * D;
    float* yr = out_f32 + (size_t)m * D;

    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        const float4* w4 = norm_w_opt ? reinterpret_cast<const float4*>(norm_w_opt) : nullptr;
        float4* y4 = reinterpret_cast<float4*>(yr);
        float ss = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            float4 xv = x4[d];
            const float4 av = __ldg(a4 + d);
            xv.x += av.x;
            xv.y += av.y;
            xv.z += av.z;
            xv.w += av.w;
            x4[d] = xv;
            ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        ss = block_sum_256(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D4; d += 256) {
            float4 v = x4[d];
            if (w4) {
                const float4 w = __ldg(w4 + d);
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
            const float v = xr[d] + ar[d];
            xr[d] = v;
            ss += v * v;
        }
        ss = block_sum_256(ss, sh);
        const float inv = rsqrtf(ss / (float)D + eps);
        for (int d = tid; d < D; d += 256) {
            const float v = xr[d] * inv * (norm_w_opt ? norm_w_opt[d] : 1.0f);
            yr[d] = fp16_round ? round_f16_f32(v) : v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_hc_prep_q8_guarded(
    const uint8_t* __restrict__ embed_w_s8k,
    const int32_t* __restrict__ ids,
    const float* __restrict__ hf_base,
    int hf_row_stride,
    int hf_row_off,
    const float* __restrict__ hc_hidden_norm,
    const float* __restrict__ hc_embed_norm,
    float* __restrict__ hcin_opt,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    const int32_t* __restrict__ stop_flag_opt,
    int D,
    int M,
    float eps,
    int fp16_round,
    int hi
) {
    __shared__ float sh[8];
    __shared__ uint32_t s_erow_u32[786];
    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 6;
    const int nb2 = nb * 2;
    const int k8_2 = (2 * D) >> 3;

    const float2* hf2 = reinterpret_cast<const float2*>(hf_base + (size_t)(m * hf_row_stride + hf_row_off) * D);
    const float2* hw2 = reinterpret_cast<const float2*>(hc_hidden_norm);
    float ss_h = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float2 v = __ldg(hf2 + i);
        ss_h += v.x * v.x + v.y * v.y;
    }
    ss_h = block_sum_256(ss_h, sh);
    const float inv_h = rsqrtf(ss_h / (float)D + eps);
    float2* hc0 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D)) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float2 v = __ldg(hf2 + idx);
        const float2 w = __ldg(hw2 + idx);
        v.x = v.x * inv_h * w.x;
        v.y = v.y * inv_h * w.y;
        if (fp16_round) { v.x = round_f16_f32(v.x); v.y = round_f16_f32(v.y); }
        if (hc0) hc0[idx] = v;
        ops_quantize_q8_1_warp_p(
            v.x, v.y,
            q12_out + (size_t)m * k8_2 + (size_t)b * 8,
            ds4_out + (size_t)m * nb2 + b,
            lane, hi
        );
    }

    const int tok = ids[m];
    const int erow_bytes = (D >> 8) * 262;
    const uint8_t* erow_g = embed_w_s8k + (size_t)tok * (size_t)erow_bytes;
    const uint8_t* erow = erow_g;
    if (erow_bytes <= 3144) {
        uint8_t* s_bytes = reinterpret_cast<uint8_t*>(s_erow_u32);
        if (((reinterpret_cast<uintptr_t>(erow_g) & 3u) == 0u) && ((erow_bytes & 3) == 0)) {
            const int n_u32 = erow_bytes >> 2;
            const uint32_t* g32 = reinterpret_cast<const uint32_t*>(erow_g);
            for (int i = tid; i < n_u32; i += 256) {
                s_erow_u32[i] = g32[i];
            }
        } else {
            for (int i = tid; i < erow_bytes; i += 256) {
                s_bytes[i] = erow_g[i];
            }
        }
        __syncthreads();
        erow = s_bytes;
    }

    const float2* ew2 = reinterpret_cast<const float2*>(hc_embed_norm);
    float ss_e = 0.0f;
    for (int i = tid; i < (D >> 1); i += 256) {
        const float vx = ops_decode_s8k_elem(erow, i * 2);
        const float vy = ops_decode_s8k_elem(erow, i * 2 + 1);
        ss_e += vx * vx + vy * vy;
    }
    ss_e = block_sum_256(ss_e, sh);
    const float inv_e = rsqrtf(ss_e / (float)D + eps);
    float2* hc1 = hcin_opt ? reinterpret_cast<float2*>(hcin_opt + (size_t)m * (2 * D) + D) : nullptr;
    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float vx = ops_decode_s8k_elem(erow, idx * 2);
        float vy = ops_decode_s8k_elem(erow, idx * 2 + 1);
        const float2 w = __ldg(ew2 + idx);
        vx = vx * inv_e * w.x;
        vy = vy * inv_e * w.y;
        if (fp16_round) { vx = round_f16_f32(vx); vy = round_f16_f32(vy); }
        if (hc1) hc1[idx] = make_float2(vx, vy);
        ops_quantize_q8_1_warp_p(
            vx, vy,
            q12_out + (size_t)m * k8_2 + (size_t)(nb + b) * 8,
            ds4_out + (size_t)m * nb2 + (nb + b),
            lane, hi
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_hcorr_conf_guarded(
    const float* __restrict__ hf_base,
    int hf_row_off,
    const float* __restrict__ delta,
    const float* __restrict__ conf_w,
    const float* __restrict__ conf_b,
    float* __restrict__ hcorr_out,
    const DflyLoopCtrl* __restrict__ ctrl,
    DflyLoopOut* __restrict__ loop_out,
    int D,
    int step_idx,
    int check_conf
) {
    __shared__ float sh[8];
    if (step_idx < 0 || step_idx >= 7) return;
    if (step_idx > 0 && loop_out->stop_flag != 0) return;
    const int tid = (int)threadIdx.x;
    const float* hf_row = hf_base + (size_t)(hf_row_off) * D;
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __ldg(hf_row + d) + __ldg(delta + d);
        hcorr_out[d] = v;
        if (check_conf) {
            dot = fmaf(v, __ldg(conf_w + d), dot);
        }
    }
    if (check_conf) {
        dot = block_sum_256(dot, sh);
        if (tid == 0) {
            const float c = sigmoidf_(dot + conf_b[0]);
            loop_out->confs[step_idx] = c;
            if (!isfinite(c) || c < ctrl->cont_thr) {
                loop_out->stop_flag = 1;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_cand_score_dp4a_guarded(
    const uint8_t* __restrict__ W,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ x,
    float* __restrict__ out_scores,
    const int32_t* __restrict__ stop_flag_opt,
    int N,
    int HID,
    int code_id,
    int is_soa8,
    int hi
) {
    __shared__ int4 s_q12[384];
    __shared__ float4 s_ds4[48];
    __shared__ float s_part[2][4];

    if (stop_flag_opt != nullptr && __ldg(stop_flag_opt) != 0) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = HID >> 6;
    if (HID <= 0 || HID > 3072 || (HID & 255) != 0) return;

    if (code_id != 0) {
        for (int b = warp; b < nb; b += 8) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + (size_t)b * 64) + lane);
            ops_quantize_q8_1_warp_p(v.x, v.y, &s_q12[b * 8], &s_ds4[b], lane, hi);
        }
        __syncthreads();
    }

    const int cand_local = warp >> 2;
    const int w4 = warp & 3;
    const int c_idx = (int)blockIdx.x * 2 + cand_local;

    float acc = 0.0f;
    if (c_idx < N) {
        const int tok = cand_ids[c_idx];
        if (code_id == 0) {
            const float* row = reinterpret_cast<const float*>(W) + (size_t)tok * HID;
            for (int d = w4 * 32 + lane; d < HID; d += 128) {
                acc = fmaf(__ldg(row + d), __ldg(x + d), acc);
            }
        } else {
            const int n_sb = HID >> 8;
            const int sb_bytes = sk_sb_bytes(code_id);
            const float half_bias = sk_half_bias(code_id);
            const int g = lane >> 3;
            const int l = lane & 7;
            const int tile = tok >> 3;
            const int r_in_tile = tok & 7;
            const size_t soa8_sb_bytes = (size_t)sb_bytes * 8;

            for (int s = w4; s < n_sb; s += 4) {
                int w_lo, w_hi;
                float eff;
                if (is_soa8) {
                    const uint8_t* sb = W + ((size_t)tile * n_sb + (size_t)s) * soa8_sb_bytes;
                    ops_load_sk_soa8_single_row(sb, code_id, r_in_tile, g, lane, w_lo, w_hi, eff);
                } else {
                    const uint8_t* blk = W + ((size_t)tok * n_sb + (size_t)s) * (size_t)sb_bytes;
                    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                    eff = fp16_bits_to_f32(dh) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                    ops_load_sk_aos_lane(blk, code_id, lane, w_lo, w_hi);
                }
                const int b = s * 4 + g;
                const float4 ds = s_ds4[b];
                const int4 x12 = s_q12[b * 8 + l];
                float term;
                if (hi) {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    const int p2 = ops_dp4a_s32(w_lo, x12.z, ops_dp4a_s32(w_hi, x12.w, 0));
                    term = fmaf(ds.y, (float)p2, ds.x * (float)p1);
                } else {
                    const int p1 = ops_dp4a_s32(w_lo, x12.x, ops_dp4a_s32(w_hi, x12.y, 0));
                    term = ds.x * (float)p1;
                }
                acc = fmaf(eff, term, acc);
                if (code_id != 8 && l == 0) {
                    acc = fmaf(-eff * half_bias, ds.z, acc);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
    }
    if (lane == 0) {
        s_part[cand_local][w4] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const int c_out = (int)blockIdx.x * 2 + tid;
        if (c_out < N) {
            out_scores[c_out] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_dfly_pick_cand_step(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const DflyLoopCtrl* __restrict__ ctrl,
    DflyLoopOut* __restrict__ loop_out,
    int N,
    int step_idx
) {
    __shared__ float s_val[64];
    __shared__ int32_t s_id[64];
    __shared__ float s_w[64];

    const int tid = (int)threadIdx.x;
    if (step_idx < 0 || step_idx >= 7 || N <= 0 || N > 64) return;
    if (step_idx == 0) {
        if (tid == 0) {
            loop_out->stop_flag = 0;
            loop_out->draft_n = 0;
        }
        __syncthreads();
    } else if (loop_out->stop_flag != 0) {
        return;
    }

    const bool valid = (tid < N);
    float v = valid ? cand_scores[tid] : -INFINITY;
    if (valid && !(v == v)) v = -INFINITY;
    s_val[tid] = v;
    s_id[tid] = valid ? cand_ids[tid] : 0x7FFFFFFF;
    __syncthreads();

    const float u_draw = ctrl->u_draws[step_idx];
    if (u_draw < 0.0f || ctrl->top_k == 1) {
        if (tid == 0) {
            int best_i = 0;
            float best_s = -INFINITY;
            for (int i = 0; i < N; ++i) {
                if (s_val[i] > best_s) {
                    best_s = s_val[i];
                    best_i = i;
                }
            }
            loop_out->toks[step_idx] = s_id[best_i];
            loop_out->q_counts[step_idx] = 0;
            loop_out->draft_n = step_idx + 1;
        }
        return;
    }

    for (int k = 2; k <= 64; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const float va = s_val[tid];
                const float vb = s_val[ixj];
                const int32_t ia = s_id[tid];
                const int32_t ib = s_id[ixj];
                const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                const bool swap_ab = desc ? (!a_before_b) : a_before_b;
                if (swap_ab) {
                    s_val[tid] = vb;
                    s_val[ixj] = va;
                    s_id[tid] = ib;
                    s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const int k_lim = (ctrl->top_k > 0 && ctrl->top_k < N) ? ctrl->top_k : N;
    const float max_l = s_val[0];
    const float inv_t = ctrl->inv_temp;
    const float cutoff = max_l - ((inv_t > 0.0f) ? (25.0f / inv_t) : 0.0f);
    float w = 0.0f;
    if (tid < k_lim && (ctrl->top_k > 0 || tid == 0 || s_val[tid] >= cutoff)) {
        const float z = (s_val[tid] - max_l) * inv_t;
        w = (z > -80.0f) ? expf(z) : 0.0f;
    }
    s_w[tid] = w;
    __syncthreads();

    if (tid == 0) {
        double psum = 0.0;
        int active_n = 0;
        for (int i = 0; i < k_lim; ++i) {
            if (s_w[i] > 0.0f) {
                psum += (double)s_w[i];
                active_n = i + 1;
            }
        }
        if (psum <= 0.0 || active_n <= 0) {
            loop_out->q_ids[step_idx][0] = s_id[0];
            loop_out->q_probs[step_idx][0] = 1.0f;
            loop_out->q_counts[step_idx] = 1;
            loop_out->toks[step_idx] = s_id[0];
            loop_out->draft_n = step_idx + 1;
            return;
        }
        const double top_p = (double)fminf(1.0f, fmaxf(1e-6f, ctrl->top_p));
        double cum = 0.0;
        int keep = active_n;
        for (int i = 0; i < active_n; ++i) {
            cum += (double)s_w[i] / psum;
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
        double sub_sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            sub_sum += (double)s_w[i];
        }
        double f32_sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            const float pf = (sub_sum > 0.0) ? (float)((double)s_w[i] / sub_sum) : ((i == 0) ? 1.0f : 0.0f);
            loop_out->q_ids[step_idx][i] = s_id[i];
            loop_out->q_probs[step_idx][i] = pf;
            f32_sum += (double)pf;
        }
        const double u_clamped = (double)fminf(0.99999994f, fmaxf(0.0f, u_draw));
        const double target = u_clamped * f32_sum;
        double acc = 0.0;
        int32_t picked = s_id[keep - 1];
        for (int i = 0; i < keep; ++i) {
            acc += (double)loop_out->q_probs[step_idx][i];
            if (acc >= target) {
                picked = s_id[i];
                break;
            }
        }
        loop_out->q_counts[step_idx] = keep;
        loop_out->toks[step_idx] = picked;
        loop_out->draft_n = step_idx + 1;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dfly_compact_hcorr_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ src_rows,
    int n_pass,
    int D
) {
    const int p = (int)blockIdx.x;
    if (p >= n_pass) return;
    const int r = src_rows[p];
    const int tid = (int)threadIdx.x;
    const float* srow = src + (size_t)r * D;
    float* drow = dst + (size_t)p * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(srow);
        float4* d4 = reinterpret_cast<float4*>(drow);
        for (int i = tid; i < D4; i += 256) {
            d4[i] = __ldg(s4 + i);
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            drow[i] = __ldg(srow + i);
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 8) void k_dfly_gather_topn_scores(
    const float* __restrict__ logits,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ out_scores,
    int V,
    int K,
    int N
) {
    const int k = (int)blockIdx.x;
    if (k >= K) return;
    const int tid = (int)threadIdx.x;
    const float* lrow = logits + (size_t)k * V;
    const int32_t* irow = cand_ids + (size_t)k * N;
    float* srow = out_scores + (size_t)k * N;
    for (int i = tid; i < N; i += 64) {
        const int id = irow[i];
        srow[i] = (id >= 0 && id < V) ? __ldg(lrow + id) : -INFINITY;
    }
}

extern "C" __global__ __launch_bounds__(32) void k_hy4_logits_max_finish_v2(
    const float* __restrict__ part_max,
    float* __restrict__ out_max,
    uint32_t* __restrict__ out_counts,
    float* __restrict__ out_sum_exp,
    int M,
    int n_parts
) {
    const int m = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    if (m >= M) return;
    const float* pm = part_max + (size_t)m * n_parts;
    float mx = -INFINITY;
    for (int p = lane; p < n_parts; p += 32) {
        mx = fmaxf(mx, pm[p]);
    }
    mx = ops_warp_max(mx);
    if (lane == 0) {
        out_max[m] = mx;
        out_counts[m] = 0u;
        if (out_sum_exp != nullptr) {
            out_sum_exp[m] = 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hy4_logits_compact_filter_v2(
    const float* __restrict__ logits,
    const float* __restrict__ out_max,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_counts,
    float* __restrict__ out_sum_exp,
    const float* __restrict__ row_margins_opt,
    const float* __restrict__ row_inv_temps_opt,
    int V,
    int M,
    float margin,
    float inv_temp,
    int cap,
    int n_parts
) {
    __shared__ float sh[8];
    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    if (p >= n_parts || m >= M || V <= 0) return;

    const float max_m = out_max[m];
    const float marg_m = row_margins_opt ? row_margins_opt[m] : margin;
    const float inv_t = row_inv_temps_opt ? row_inv_temps_opt[m] : inv_temp;
    const float cutoff = max_m - marg_m;
    const bool do_sum = (out_sum_exp != nullptr) && (inv_t > 0.0f) && isfinite(max_m) && (max_m > -1e30f);
    const uint32_t cap_u = (uint32_t)max(0, cap);
    uint32_t* cnt_ptr = out_counts + m;
    int32_t* dst_ids = out_ids + (size_t)m * cap;
    float* dst_vals = out_vals + (size_t)m * cap;

    const float* row = logits + (size_t)m * V;
    const int use_v4 = ((((uintptr_t)row) & 15u) == 0u) && ((V & 3) == 0);
    float sum_e = 0.0f;
    if (use_v4) {
        const int V4 = V >> 2;
        const int c4 = (V4 + n_parts - 1) / n_parts;
        const int i4_begin = p * c4;
        const int i4_end = min(V4, i4_begin + c4);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_begin + tid; i4 < i4_end; i4 += 256) {
            const float4 v = __ldg(row4 + i4);
            const int b = i4 * 4;
            if (do_sum) {
                const float zx = (v.x - max_m) * inv_t;
                const float zy = (v.y - max_m) * inv_t;
                const float zz = (v.z - max_m) * inv_t;
                const float zw = (v.w - max_m) * inv_t;
                if (zx > -80.0f) sum_e += expf(zx);
                if (zy > -80.0f) sum_e += expf(zy);
                if (zz > -80.0f) sum_e += expf(zz);
                if (zw > -80.0f) sum_e += expf(zw);
            }
            ops_logits_compact_emit(v.x, b, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.y, b + 1, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.z, b + 2, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
            ops_logits_compact_emit(v.w, b + 3, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    } else {
        const int c = (V + n_parts - 1) / n_parts;
        const int i_begin = p * c;
        const int i_end = min(V, i_begin + c);
        for (int i = i_begin + tid; i < i_end; i += 256) {
            const float val = __ldg(row + i);
            if (do_sum) {
                const float z = (val - max_m) * inv_t;
                if (z > -80.0f) sum_e += expf(z);
            }
            ops_logits_compact_emit(val, i, cutoff, cap_u, cnt_ptr, dst_ids, dst_vals, lane);
        }
    }
    if (do_sum) {
        sum_e = block_sum_256(sum_e, sh);
        if (tid == 0) {
            atomicAdd(&out_sum_exp[m], sum_e);
        }
    }
}

__device__ __forceinline__ uint32_t ops_r4_qh_byte(
    const uint8_t* __restrict__ qh_row,
    int lane
) {
    const int w = lane >> 4;
    const int sh = (lane & 15) * 2;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(qh_row);
    const uint32_t m0 = (__ldg(qp + 0 + w) >> sh) & 3u;
    const uint32_t m1 = (__ldg(qp + 2 + w) >> sh) & 3u;
    const uint32_t m2 = (__ldg(qp + 4 + w) >> sh) & 3u;
    const uint32_t m3 = (__ldg(qp + 6 + w) >> sh) & 3u;
    return (m0 & 1u)
         | ((m1 & 1u) << 1)
         | ((m2 & 1u) << 2)
         | ((m3 & 1u) << 3)
         | ((m0 & 2u) << 3)
         | ((m1 & 2u) << 4)
         | ((m2 & 2u) << 5)
         | ((m3 & 2u) << 6);
}

extern "C" __global__ __launch_bounds__(256, 4) void k_dequant_sk_r4_f16(
    const uint8_t* __restrict__ W_r4,
    uint16_t* __restrict__ out_f16,
    int N,
    int K,
    int code_id
) {
    const int n_sb = K >> 8;
    const int blk_t = (int)blockIdx.x;
    const int tile = blk_t / n_sb;
    const int s = blk_t - tile * n_sb;
    if (tile >= (N >> 3)) return;
    const int r = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int q = r >> 2;
    const int k = r & 3;
    const int g = lane >> 3;
    const int sb_bytes = sk_sb_bytes(code_id);
    const int quad_bytes = sb_bytes * 4;
    const int sb8_bytes = sb_bytes * 8;
    const float half_bias = sk_half_bias(code_id);
    const uint8_t* quad = W_r4 + ((size_t)tile * (size_t)n_sb + (size_t)s) * (size_t)sb8_bytes
                        + (size_t)q * (size_t)quad_bytes;

    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(quad) + k);
    const uint8_t sc = __ldg(quad + 8 + g * 4 + k);
    const float eff = fp16_bits_to_f32(dh) * ((float)sc * (1.0f / 255.0f));
    const float neg_b = -half_bias * eff;

    uint4 out_u4;
    if (code_id == 8) {
        const uint32_t p0 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (0 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p1 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (1 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (2 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p3 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + (3 * 4 + k) * 64) + lane) ^ 0x8080u;
        const uint32_t p01 = __byte_perm(p0, p1, 0x5140u);
        const uint32_t p23 = __byte_perm(p2, p3, 0x5140u);
        const uint32_t w0 = __byte_perm(p01, p23, 0x5410u);
        const uint32_t w1 = __byte_perm(p01, p23, 0x7632u);
        out_u4 = ops_pack_8_f32_to_h2_u4(
            (float)(int8_t)(w0 & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w0 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w0 >> 24) * eff,
            (float)(int8_t)(w1 & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 8) & 0xFFu) * eff,
            (float)(int8_t)((w1 >> 16) & 0xFFu) * eff,
            (float)(int8_t)(w1 >> 24) * eff
        );
    } else {
        uint32_t w_lo, w_hi;
        if (code_id == 3) {
            const uint32_t x = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 64) + lane);
            const uint32_t hm = ops_r4_qh_byte(quad + 280 + k * 32, lane);
            const uint32_t a = (x & 0x0303u) | ((x << 14) & 0x03030000u);
            const uint32_t b = ((x >> 4) & 0x0303u) | ((x << 10) & 0x03030000u);
            w_lo = __byte_perm(a, b, 0x6420u)
                 | ((hm << 2) & 0x00000004u)
                 | ((hm << 9) & 0x00000400u)
                 | ((hm << 16) & 0x00040000u)
                 | ((hm << 23) & 0x04000000u);
            w_hi = __byte_perm(a, b, 0x7531u)
                 | ((hm >> 2) & 0x00000004u)
                 | ((hm << 5) & 0x00000400u)
                 | ((hm << 12) & 0x00040000u)
                 | ((hm << 19) & 0x04000000u);
        } else {
            const uint32_t e = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 128) + lane);
            const uint32_t o = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 24 + k * 128 + 64) + lane);
            const uint32_t nib4 = __byte_perm(e, o, 0x5140u);
            const uint32_t lo_nib = nib4 & 0x0F0F0F0Fu;
            const uint32_t hi_nib = (nib4 >> 4) & 0x0F0F0F0Fu;
            w_lo = __byte_perm(lo_nib, hi_nib, 0x5140u);
            w_hi = __byte_perm(lo_nib, hi_nib, 0x7362u);
            if (code_id == 5) {
                const uint32_t hm = ops_r4_qh_byte(quad + 536 + k * 32, lane);
                w_lo |= ((hm << 4) & 0x00000010u)
                      | ((hm << 11) & 0x00001000u)
                      | ((hm << 18) & 0x00100000u)
                      | ((hm << 25) & 0x10000000u);
                w_hi |= (hm & 0x00000010u)
                      | ((hm << 7) & 0x00001000u)
                      | ((hm << 14) & 0x00100000u)
                      | ((hm << 21) & 0x10000000u);
            } else if (code_id == 6) {
                const uint32_t hi2 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(quad + 536 + k * 64) + lane);
                const uint32_t ha = ((hi2 << 4) & 0x00003030u) | ((hi2 << 18) & 0x30300000u);
                const uint32_t hb = (hi2 & 0x00003030u) | ((hi2 << 14) & 0x30300000u);
                w_lo |= __byte_perm(ha, hb, 0x6420u);
                w_hi |= __byte_perm(ha, hb, 0x7531u);
            }
        }
        out_u4 = ops_pack_8_f32_to_h2_u4(
            fmaf((float)(w_lo & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_lo >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_lo >> 24), eff, neg_b),
            fmaf((float)(w_hi & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 8) & 0xFFu), eff, neg_b),
            fmaf((float)((w_hi >> 16) & 0xFFu), eff, neg_b),
            fmaf((float)(w_hi >> 24), eff, neg_b)
        );
    }
    const size_t dst_row = (size_t)(tile * 8 + r) * (size_t)K + (size_t)s * 256 + (size_t)lane * 8;
    *reinterpret_cast<uint4*>(out_f16 + dst_row) = out_u4;
}

__device__ __forceinline__ void ops_idx_pool_norm_rope_write_q8(
    float wv,
    float* s_buf,
    float* s_red,
    const float* __restrict__ knw,
    uint8_t* __restrict__ kpool_dst,
    int grp_pos,
    float theta,
    float eps,
    int tid
) {
    const float ss = ops_block_sum_128(wv * wv, s_red);
    const float inv = rsqrtf(ss / 128.0f + eps);
    s_buf[tid] = wv * inv * __ldg(knw + tid);
    __syncthreads();
    if (tid < 32) {
        float sn, cs;
        ops_rope_sincos_f64(grp_pos, tid, theta, sn, cs);
        const int p0 = 64 + tid * 2;
        const float x0 = s_buf[p0];
        const float x1 = s_buf[p0 + 1];
        s_buf[p0] = x0 * cs - x1 * sn;
        s_buf[p0 + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    const float v = s_buf[tid];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_sc)));
    reinterpret_cast<int8_t*>(kpool_dst)[tid] = (int8_t)q;
    if ((tid & 31) == 0) {
        reinterpret_cast<uint16_t*>(kpool_dst + 128)[tid >> 5] = __half_as_ushort(__float2half(sc));
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_kvg_pool_write_q8(
    const float* __restrict__ ik_f,
    const float* __restrict__ tk_nw,
    const uint8_t* __restrict__ w_kv_q8row,
    const uint8_t* __restrict__ w_kg_q8row,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ phys_dsa,
    uint8_t* __restrict__ kpool_q8,
    int g_tok0,
    int n_grp,
    int p0,
    float theta,
    float eps
) {
    __shared__ float s_ikh[4][128];
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int g_idx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (g_idx >= n_grp) return;

    const int tok0 = g_tok0 + g_idx * 4;
    const int pos0 = p0 + tok0;
    const int phys_grp = __ldg(phys_dsa + tok0) >> 2;
    const float tw = __ldg(tk_nw + tid);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = __ldg(ik_f + (size_t)(tok0 + j) * 128 + tid);
        const float ss = ops_block_sum_128(x * x, s_red);
        s_ikh[j][tid] = x * rsqrtf(ss / 128.0f + eps) * tw;
    }
    __syncthreads();

    const float sc_v = __ldg(reinterpret_cast<const float*>(w_kv_q8row) + tid);
    const float sc_g = __ldg(reinterpret_cast<const float*>(w_kg_q8row) + tid);
    const uint32_t* qv4 = reinterpret_cast<const uint32_t*>(w_kv_q8row + 512 + (size_t)tid * 128);
    const uint32_t* qg4 = reinterpret_cast<const uint32_t*>(w_kg_q8row + 512 + (size_t)tid * 128);
    float iv0 = 0.0f, iv1 = 0.0f, iv2 = 0.0f, iv3 = 0.0f;
    float ig0 = 0.0f, ig1 = 0.0f, ig2 = 0.0f, ig3 = 0.0f;

    for (int k4 = 0; k4 < 32; ++k4) {
        const uint32_t wv = __ldg(qv4 + k4);
        const uint32_t wg = __ldg(qg4 + k4);
        const int k = k4 << 2;
        const float v0 = (float)(int8_t)(wv & 0xFFu);
        const float v1 = (float)(int8_t)((wv >> 8) & 0xFFu);
        const float v2 = (float)(int8_t)((wv >> 16) & 0xFFu);
        const float v3 = (float)(int8_t)(wv >> 24);
        const float g0 = (float)(int8_t)(wg & 0xFFu);
        const float g1 = (float)(int8_t)((wg >> 8) & 0xFFu);
        const float g2 = (float)(int8_t)((wg >> 16) & 0xFFu);
        const float g3 = (float)(int8_t)(wg >> 24);

        const float4 x0 = *reinterpret_cast<const float4*>(&s_ikh[0][k]);
        iv0 = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, fmaf(v3, x0.w, iv0))));
        ig0 = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x0.z, fmaf(g3, x0.w, ig0))));
        const float4 x1 = *reinterpret_cast<const float4*>(&s_ikh[1][k]);
        iv1 = fmaf(v0, x1.x, fmaf(v1, x1.y, fmaf(v2, x1.z, fmaf(v3, x1.w, iv1))));
        ig1 = fmaf(g0, x1.x, fmaf(g1, x1.y, fmaf(g2, x1.z, fmaf(g3, x1.w, ig1))));
        const float4 x2 = *reinterpret_cast<const float4*>(&s_ikh[2][k]);
        iv2 = fmaf(v0, x2.x, fmaf(v1, x2.y, fmaf(v2, x2.z, fmaf(v3, x2.w, iv2))));
        ig2 = fmaf(g0, x2.x, fmaf(g1, x2.y, fmaf(g2, x2.z, fmaf(g3, x2.w, ig2))));
        const float4 x3 = *reinterpret_cast<const float4*>(&s_ikh[3][k]);
        iv3 = fmaf(v0, x3.x, fmaf(v1, x3.y, fmaf(v2, x3.z, fmaf(v3, x3.w, iv3))));
        ig3 = fmaf(g0, x3.x, fmaf(g1, x3.y, fmaf(g2, x3.z, fmaf(g3, x3.w, ig3))));
    }

    const float l0 = ig0 * sc_g + __ldg(ape + 0 * 128 + tid);
    const float l1 = ig1 * sc_g + __ldg(ape + 1 * 128 + tid);
    const float l2 = ig2 * sc_g + __ldg(ape + 2 * 128 + tid);
    const float l3 = ig3 * sc_g + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = (((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * sc_v) * inv_s;

    ops_idx_pool_norm_rope_write_q8(
        wv_sum, s_acc, s_red, knw, kpool_q8 + (size_t)phys_grp * 136, pos0, theta, eps, tid
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_pool_from_tail_q8(
    const float* __restrict__ ivg_tail,
    const float* __restrict__ ape,
    const float* __restrict__ knw,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ swa_rings,
    const int32_t* __restrict__ phys_dsa,
    uint8_t* __restrict__ kpool_q8,
    int M,
    float theta,
    float eps
) {
    __shared__ float s_acc[128];
    __shared__ float s_red[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    if ((pos & 3) != 3) return;

    const int ring = __ldg(swa_rings + m);
    const int slot_base = (pos & 15) & ~3;
    const int phys_grp = __ldg(phys_dsa + m) >> 2;
    const int grp_pos = pos - 3;
    const float* base = ivg_tail + ((size_t)ring * 16 + (size_t)slot_base) * 256;

    const float iv0 = __ldg(base + 0 * 256 + tid);
    const float iv1 = __ldg(base + 1 * 256 + tid);
    const float iv2 = __ldg(base + 2 * 256 + tid);
    const float iv3 = __ldg(base + 3 * 256 + tid);
    const float l0 = __ldg(base + 0 * 256 + 128 + tid) + __ldg(ape + 0 * 128 + tid);
    const float l1 = __ldg(base + 1 * 256 + 128 + tid) + __ldg(ape + 1 * 128 + tid);
    const float l2 = __ldg(base + 2 * 256 + 128 + tid) + __ldg(ape + 2 * 128 + tid);
    const float l3 = __ldg(base + 3 * 256 + 128 + tid) + __ldg(ape + 3 * 128 + tid);
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv_s = 1.0f / ((e0 + e1) + (e2 + e3));
    const float wv_sum = ((e0 * iv0 + e1 * iv1) + (e2 * iv2 + e3 * iv3)) * inv_s;

    ops_idx_pool_norm_rope_write_q8(
        wv_sum, s_acc, s_red, knw, kpool_q8 + (size_t)phys_grp * 136, grp_pos, theta, eps, tid
    );
}

__device__ __forceinline__ uint2 ops_idx_load_kpool_q8_lane(
    const uint8_t* __restrict__ row,
    int lane
) {
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row) + lane);
    const float sc = fp16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(row + 128) + (lane >> 3)));
    const __half2 h0 = __floats2half2_rn(
        (float)(int8_t)(q4 & 0xFFu) * sc,
        (float)(int8_t)((q4 >> 8) & 0xFFu) * sc
    );
    const __half2 h1 = __floats2half2_rn(
        (float)(int8_t)((q4 >> 16) & 0xFFu) * sc,
        (float)(int8_t)(q4 >> 24) * sc
    );
    return make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1)
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void k_idx_score_tc_q8(
    const uint16_t* __restrict__ iq_f16,
    const float* __restrict__ hw_f32,
    const uint8_t* __restrict__ kpool_q8,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ scores_out,
    int max_blocks,
    int bt_stride,
    int block_size,
    int max_g,
    int index_topk,
    int kpool,
    int M
) {
    __shared__ __half s_q[16][136];
    __shared__ __half s_k[32][136];
    __shared__ float s_hw[16];

    const int tid_all = (int)threadIdx.x;
    const int n_top = index_topk / kpool - 1;
    const float hscale = 0.02209708691207961f;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int grp_per_blk = block_size / kpool;
    const int gmask = grp_per_blk - 1;
    const bool gpow2 = (grp_per_blk > 0) && ((grp_per_blk & gmask) == 0);
    const int gshift = gpow2 ? (__ffs(grp_per_blk) - 1) : 0;
    const uint2 zero2 = make_uint2(0u, 0u);

    if (bt_stride == 0 && M >= 8) {
        const int m0 = (int)blockIdx.x * 16;
        const int q_cnt = min(16, M - m0);
        if (q_cnt <= 0) return;

        int grp_max = 0;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const int gq = __ldg(pos_arr + m0 + qi) / kpool;
            if (gq > grp_max) grp_max = gq;
        }
        if (grp_max <= n_top) return;

        for (int g_base = (int)blockIdx.y * 32; g_base < grp_max; g_base += (int)gridDim.y * 32) {
            for (int j = 0; j < 8; ++j) {
                const int g_loc = warp * 8 + j;
                const int g = g_base + g_loc;
                uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
                if (g < grp_max) {
                    const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                    const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                    const int phys_grp = (blk_idx < max_blocks)
                        ? ((__ldg(block_tables + blk_idx) * grp_per_blk) + blk_off)
                        : 0;
                    dst2[lane] = ops_idx_load_kpool_q8_lane(kpool_q8 + (size_t)phys_grp * 136, lane);
                } else {
                    dst2[lane] = zero2;
                }
            }
            __syncthreads();

            for (int qi = 0; qi < q_cnt; ++qi) {
                const int m_q = m0 + qi;
                const int grp_q = __ldg(pos_arr + m_q) / kpool;
                if (grp_q <= n_top || g_base >= grp_q) continue;

                if (tid_all < 16) {
                    s_hw[tid_all] = __ldg(hw_f32 + (size_t)m_q * 16 + tid_all) * hscale;
                }
                const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m_q * 2048);
                for (int idx = tid_all; idx < 256; idx += 128) {
                    const int r = idx >> 4;
                    const int c8 = (idx & 15) << 3;
                    *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
                }
                __syncthreads();

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 128; k += 8) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(b0)
                    );
                }

                const float w0 = s_hw[groupID];
                const float w1 = s_hw[groupID + 8];
                float v_even = fmaxf(0.0f, d0) * w0 + fmaxf(0.0f, d2) * w1;
                float v_odd  = fmaxf(0.0f, d1) * w0 + fmaxf(0.0f, d3) * w1;
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 4);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 8);
                v_even += __shfl_xor_sync(0xFFFFFFFFu, v_even, 16);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 4);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 8);
                v_odd  += __shfl_xor_sync(0xFFFFFFFFu, v_odd, 16);

                if (groupID == 0) {
                    float* out_row = scores_out + (size_t)m_q * (size_t)max_g;
                    const int g0 = g_base + warp * 8 + tid * 2;
                    if (g0 < grp_q) out_row[g0] = v_even;
                    if (g0 + 1 < grp_q) out_row[g0 + 1] = v_odd;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int m = (int)blockIdx.x;
    if (m >= M) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (grp <= n_top) return;

    if (tid_all < 16) {
        s_hw[tid_all] = __ldg(hw_f32 + (size_t)m * 16 + tid_all) * hscale;
    }
    const uint4* q4_src = reinterpret_cast<const uint4*>(iq_f16 + (size_t)m * 2048);
    for (int idx = tid_all; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_q[r][c8]) = __ldg(q4_src + idx);
    }

    const int32_t* bt_row = block_tables + (size_t)m * (size_t)bt_stride;
    float* out_row = scores_out + (size_t)m * (size_t)max_g;

    for (int g_base = (int)blockIdx.y * 32; g_base < grp; g_base += (int)gridDim.y * 32) {
        for (int j = 0; j < 8; ++j) {
            const int g_loc = warp * 8 + j;
            const int g = g_base + g_loc;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_k[g_loc][0]);
            if (g < grp) {
                const int blk_idx = gpow2 ? (g >> gshift) : (g / grp_per_blk);
                const int blk_off = gpow2 ? (g & gmask) : (g % grp_per_blk);
                const int phys_grp = (blk_idx < max_blocks)
                    ? ((__ldg(bt_row + blk_idx) * grp_per_blk) + blk_off)
                    : 0;
                dst2[lane] = ops_idx_load_kpool_q8_lane(kpool_q8 + (size_t)phys_grp * 136, lane);
            } else {
                dst2[lane] = zero2;
            }
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[groupID][k + tid * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[groupID + 8][k + tid * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[warp * 8 + groupID][k + tid * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(b0)
            );
        }

        const float hw0 = s_hw[groupID];
        const float hw1 = s_hw[groupID + 8];
        float ev = fmaxf(d0, 0.0f) * hw0 + fmaxf(d2, 0.0f) * hw1;
        float od = fmaxf(d1, 0.0f) * hw0 + fmaxf(d3, 0.0f) * hw1;
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 4);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 4);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 8);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 8);
        ev += __shfl_xor_sync(0xFFFFFFFFu, ev, 16);
        od += __shfl_xor_sync(0xFFFFFFFFu, od, 16);
        if (groupID == 0) {
            const int g_ev = g_base + warp * 8 + tid * 2;
            if (g_ev < grp) out_row[g_ev] = ev;
            if (g_ev + 1 < grp) out_row[g_ev + 1] = od;
        }
        if (g_base + (int)gridDim.y * 32 < grp) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511_part(
    const float* __restrict__ scores,
    const int32_t* __restrict__ pos_arr,
    float* __restrict__ part_scores,
    int32_t* __restrict__ part_idx,
    int max_g,
    int n_top,
    int index_topk,
    int kpool,
    int M,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int p = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (p >= n_parts || m >= M || n_top <= 0 || n_parts <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const int chunk = (grp + n_parts - 1) / n_parts;
    const int g_begin = p * chunk;
    const int g_end = min(grp, g_begin + chunk);
    const int slice_len = max(0, g_end - g_begin);
    const float* row = scores + (size_t)m * (size_t)max_g;
    float* out_s = part_scores + ((size_t)m * (size_t)n_parts + (size_t)p) * (size_t)n_top;
    int32_t* out_i = part_idx + ((size_t)m * (size_t)n_parts + (size_t)p) * (size_t)n_top;

    if (slice_len <= n_top) {
        for (int i = tid; i < n_top; i += 256) {
            if (i < slice_len) {
                const int g = g_begin + i;
                out_s[i] = __ldg(row + g);
                out_i[i] = g;
            } else {
                out_s[i] = -INFINITY;
                out_i[i] = -1;
            }
        }
        return;
    }

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        atomicAdd(&s_hist[ops_f32_to_ord(__ldg(row + g)) >> 21], 1u);
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 21) == b0) {
            atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int g = g_begin + tid; g < g_end; g += 256) {
        const uint32_t ord = ops_f32_to_ord(__ldg(row + g));
        if ((ord >> 10) == hi22) {
            atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;

    for (int g0 = g_begin; g0 < g_end; g0 += 256) {
        const int g = g0 + tid;
        const float sc = (g < g_end) ? __ldg(row + g) : 0.0f;
        const uint32_t ord = (g < g_end) ? ops_f32_to_ord(sc) : 0u;
        const bool is_gt = (g < g_end) && (ord > thresh);
        const bool is_eq = (g < g_end) && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) {
                out_s[pos_gt] = sc;
                out_i[pos_gt] = g;
            }
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) {
                out_s[gt_total + pos_eq] = sc;
                out_i[gt_total + pos_eq] = g;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_topk511_merge(
    const float* __restrict__ part_scores,
    const int32_t* __restrict__ part_idx,
    const int32_t* __restrict__ pos_arr,
    int32_t* __restrict__ top_g_out,
    int n_top,
    int index_topk,
    int kpool,
    int M,
    int n_parts
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_meta[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M || n_top <= 0 || n_parts <= 0) return;

    const int pos = __ldg(pos_arr + m);
    const int grp = pos / kpool;
    if (pos < index_topk || grp <= n_top) return;

    const int total = n_parts * n_top;
    const float* in_s = part_scores + (size_t)m * (size_t)total;
    const int32_t* in_i = part_idx + (size_t)m * (size_t)total;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            atomicAdd(&s_hist[ops_f32_to_ord(__ldg(in_s + i)) >> 21], 1u);
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, (uint32_t)n_top, tid);
    const uint32_t b0 = s_meta[0];
    const uint32_t rem1 = s_meta[1];

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            const uint32_t ord = ops_f32_to_ord(__ldg(in_s + i));
            if ((ord >> 21) == b0) {
                atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
            }
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem1, tid);
    const uint32_t b1 = s_meta[0];
    const uint32_t rem2 = s_meta[1];
    const uint32_t hi22 = (b0 << 11) | b1;

    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        if (__ldg(in_i + i) >= 0) {
            const uint32_t ord = ops_f32_to_ord(__ldg(in_s + i));
            if ((ord >> 10) == hi22) {
                atomicAdd(&s_hist[1024u + (ord & 0x3FFu)], 1u);
            }
        }
    }
    __syncthreads();
    ops_radix_find_bucket_2048(s_hist, s_gt, s_meta, rem2, tid);
    const uint32_t b2 = s_meta[0] - 1024u;
    const uint32_t need_eq = s_meta[1];
    const uint32_t thresh = (hi22 << 10) | b2;
    const uint32_t gt_total = (uint32_t)n_top - need_eq;

    if (tid == 0) {
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    int32_t* out_row = top_g_out + (size_t)m * (size_t)n_top;

    for (int i0 = 0; i0 < total; i0 += 256) {
        const int i = i0 + tid;
        const int g = (i < total) ? __ldg(in_i + i) : -1;
        const bool valid = (g >= 0);
        const uint32_t ord = valid ? ops_f32_to_ord(__ldg(in_s + i)) : 0u;
        const bool is_gt = valid && (ord > thresh);
        const bool is_eq = valid && (ord == thresh);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_gt[warp] = __popc(m_gt);
            s_eq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rg = s_meta[2];
            uint32_t re = s_meta[3];
            for (int w = 0; w < 8; ++w) {
                const uint32_t cg = s_gt[w];
                const uint32_t ce = s_eq[w];
                s_gt[w] = rg;
                s_eq[w] = re;
                rg += cg;
                re += ce;
            }
            s_meta[2] = rg;
            s_meta[3] = re;
        }
        __syncthreads();
        if (is_gt) {
            const uint32_t pos_gt = s_gt[warp] + (uint32_t)__popc(m_gt & lo_mask);
            if (pos_gt < gt_total) out_row[pos_gt] = g;
        }
        if (is_eq) {
            const uint32_t pos_eq = s_eq[warp] + (uint32_t)__popc(m_eq & lo_mask);
            if (pos_eq < need_eq) out_row[gt_total + pos_eq] = g;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_idx_build_union_mask_v2(
    const int32_t* __restrict__ top_g,
    uint32_t* __restrict__ g_bits_ws,
    int32_t* __restrict__ u_groups,
    uint32_t* __restrict__ u_masks,
    int32_t* __restrict__ u_counts,
    int p0,
    int sub_m,
    int max_g,
    int u_stride,
    int n_top,
    int kpool,
    int blk_offset,
    int n_blks_pass
) {
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_tot;

    const int b_loc = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b_loc >= n_blks_pass) return;
    const int b = blk_offset + b_loc;

    const int q0 = b * 32;
    const int bq = min(32, sub_m - q0);
    if (bq <= 0) {
        if (tid == 0) u_counts[b] = 0;
        return;
    }

    const int pos_max_blk = p0 + q0 + bq - 1;
    const int n_grp_blk = min(max_g, (pos_max_blk / kpool) + 1);
    uint32_t* bits = g_bits_ws + (size_t)b_loc * (size_t)max_g;
    int32_t* ug_b = u_groups + (size_t)b * (size_t)u_stride;
    uint32_t* um_b = u_masks + (size_t)b * (size_t)u_stride;

    for (int g = tid; g < n_grp_blk; g += 256) bits[g] = 0u;
    __syncthreads();

    const int stride = n_top + 1;
    const int total_pairs = bq * stride;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int q = idx / stride;
        const int k = idx - q * stride;
        const int pos_q = p0 + q0 + q;
        const int grp_q = pos_q / kpool;
        if (grp_q <= n_top) {
            if (k <= grp_q && k < n_grp_blk) {
                atomicOr(&bits[k], 1u << q);
            }
        } else {
            const int g = (k < n_top) ? __ldg(top_g + (size_t)(q0 + q) * (size_t)n_top + k) : grp_q;
            if (g >= 0 && g < n_grp_blk) {
                atomicOr(&bits[g], 1u << q);
            }
        }
    }
    __syncthreads();

    if (tid == 0) s_tot = 0u;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lo_mask = (1u << lane) - 1u;
    for (int g0 = 0; g0 < n_grp_blk; g0 += 256) {
        const int g = g0 + tid;
        const uint32_t mask = (g < n_grp_blk) ? bits[g] : 0u;
        const bool nz = (mask != 0u);
        const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) s_cnt[warp] = __popc(m_nz);
        __syncthreads();
        if (tid == 0) {
            uint32_t r = s_tot;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = s_cnt[w];
                s_cnt[w] = r;
                r += c;
            }
            s_tot = r;
        }
        __syncthreads();
        if (nz) {
            const uint32_t out_u = s_cnt[warp] + (uint32_t)__popc(m_nz & lo_mask);
            if (out_u < (uint32_t)u_stride) {
                ug_b[out_u] = g;
                um_b[out_u] = mask;
            }
        }
        __syncthreads();
    }
    if (tid == 0) u_counts[b] = (int32_t)min(s_tot, (uint32_t)u_stride);
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_paged_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ top_g,
    const int32_t* __restrict__ top_g_pos_ptr,
    int block_size,
    const int32_t* __restrict__ anchor_pos_ptr,
    int n_top,
    int index_topk,
    int kpool,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int anchor_pos = anchor_pos_ptr[0];
    const int pos = anchor_pos + m;
    const int idx_pos = (top_g != nullptr && top_g_pos_ptr != nullptr) ? top_g_pos_ptr[0] : -1;
    const int idx_grp = (idx_pos >= 0) ? (idx_pos / kpool) : 0;
    const int tail_start = idx_grp * kpool;
    const int n_target_tail = anchor_pos - tail_start;
    const bool use_sparse = (idx_pos >= index_topk)
        && (idx_pos < anchor_pos)
        && (idx_grp > n_top)
        && (n_target_tail > 0)
        && (n_target_tail <= 256);
    const int n_top_keys = n_top * kpool;
    const int n_draft = m + 1;
    const int n_total = use_sparse ? (n_top_keys + n_target_tail + n_draft) : (pos + 1);
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;
    const int target_end_idx = n_top_keys + n_target_tail;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            const uint8_t* row;
            if (use_sparse) {
                if (idx < target_end_idx) {
                    int kp;
                    if (idx < n_top_keys) {
                        const int gi = idx / kpool;
                        const int sub = idx - gi * kpool;
                        kp = __ldg(top_g + gi) * kpool + sub;
                    } else {
                        kp = tail_start + (idx - n_top_keys);
                    }
                    const int slot = bpow2
                        ? ((__ldg(block_table + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(block_table + (kp / block_size)) * block_size + (kp % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(idx - target_end_idx) * slot_bytes;
                }
            } else {
                if (idx < anchor_pos) {
                    const int slot = bpow2
                        ? ((__ldg(block_table + (idx >> bshift)) << bshift) + (idx & bmask))
                        : (__ldg(block_table + (idx / block_size)) * block_size + (idx % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(idx - anchor_pos) * slot_bytes;
                }
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_dfly_batch_k1_attn_sparse_tc_split(
    const float* __restrict__ qa,
    const uint8_t* __restrict__ target_cache,
    const uint8_t* __restrict__ draft_cache,
    const float* __restrict__ sinks,
    float* __restrict__ out_ctx,
    float* __restrict__ part_acc_f32,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ top_g,
    const int32_t* __restrict__ top_g_pos_arr,
    int max_blocks,
    int block_size,
    const int32_t* __restrict__ anchor_pos_arr,
    int n_top,
    int index_topk,
    int kpool,
    int kv_q8,
    int fp16_round,
    int NH,
    int B,
    int split_kv
) {
    __shared__ __half s_kv[8][584];
    __shared__ float s_scores[8][16][8];
    __shared__ uint8_t s_valid[8];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int h_base = (int)blockIdx.x * 16;
    const int h0 = h_base + groupID;
    const int h1 = h0 + 8;
    const int split_id = (int)blockIdx.y;
    const int m = (int)blockIdx.z;
    if (m >= B || h_base >= NH || split_id >= split_kv) return;

    const int req_i = m >> 1;
    const int anchor_pos = anchor_pos_arr[req_i];
    const int pos = anchor_pos + (m & 1);
    const int idx_pos = (top_g != nullptr && top_g_pos_arr != nullptr) ? top_g_pos_arr[req_i] : -1;
    const int idx_grp = (idx_pos >= 0) ? (idx_pos / kpool) : 0;
    const int tail_start = idx_grp * kpool;
    const int n_target_tail = anchor_pos - tail_start;
    const bool use_sparse = (idx_pos >= index_topk)
        && (idx_pos < anchor_pos)
        && (idx_grp > n_top)
        && (n_target_tail > 0)
        && (n_target_tail <= 256);
    const int n_top_keys = n_top * kpool;
    const int n_draft = (m & 1) + 1;
    const int n_total = use_sparse ? (n_top_keys + n_target_tail + n_draft) : (pos + 1);
    const int chunk = (n_total + split_kv - 1) / split_kv;
    const int k_begin = split_id * chunk;
    const int k_end = min(n_total, k_begin + chunk);
    const int32_t* bt_row = block_tables + (size_t)req_i * (size_t)max_blocks;
    const int32_t* top_row = (top_g != nullptr) ? (top_g + (size_t)req_i * (size_t)n_top) : nullptr;
    const int draft_base = req_i << 1;

    const int d_base = warp * 64;
    uint32_t q_frag[9][2];
    float acc[8][4];
    const float* q_m = qa + (size_t)m * (size_t)NH * 576;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int col = d_base + u * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col));
            q_frag[u][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[u][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col));
            q_frag[u][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[u][1] = 0u;
        }
        acc[u][0] = 0.0f;
        acc[u][1] = 0.0f;
        acc[u][2] = 0.0f;
        acc[u][3] = 0.0f;
    }
    {
        const int col_pe = 512 + warp * 8 + tid * 2;
        if (h0 < NH) {
            const float2 qv0 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h0 * 576 + col_pe));
            q_frag[8][0] = ops_pack_f32x2_to_h2_u32(qv0.x, qv0.y);
        } else {
            q_frag[8][0] = 0u;
        }
        if (h1 < NH) {
            const float2 qv1 = __ldg(reinterpret_cast<const float2*>(q_m + (size_t)h1 * 576 + col_pe));
            q_frag[8][1] = ops_pack_f32x2_to_h2_u32(qv1.x, qv1.y);
        } else {
            q_frag[8][1] = 0u;
        }
    }

    float m0 = (split_id == 0 && h0 < NH) ? sinks[h0] : -INFINITY;
    float l0 = (split_id == 0 && h0 < NH) ? 1.0f : 0.0f;
    float m1 = (split_id == 0 && h1 < NH) ? sinks[h1] : -INFINITY;
    float l1 = (split_id == 0 && h1 < NH) ? 1.0f : 0.0f;

    const int bmask = block_size - 1;
    const bool bpow2 = (block_size > 0) && ((block_size & bmask) == 0);
    const int bshift = bpow2 ? (__ffs(block_size) - 1) : 0;
    const size_t slot_bytes = kv_q8 ? 656 : 1152;
    const int target_end_idx = n_top_keys + n_target_tail;

    for (int k0 = k_begin; k0 < k_end; k0 += 8) {
        const int k_cnt = min(8, k_end - k0);
        if (warp < k_cnt) {
            const int idx = k0 + warp;
            const uint8_t* row;
            if (use_sparse) {
                if (idx < target_end_idx) {
                    int kp;
                    if (idx < n_top_keys) {
                        const int gi = idx / kpool;
                        const int sub = idx - gi * kpool;
                        kp = __ldg(top_row + gi) * kpool + sub;
                    } else {
                        kp = tail_start + (idx - n_top_keys);
                    }
                    const int slot = bpow2
                        ? ((__ldg(bt_row + (kp >> bshift)) << bshift) + (kp & bmask))
                        : (__ldg(bt_row + (kp / block_size)) * block_size + (kp % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(draft_base + (idx - target_end_idx)) * slot_bytes;
                }
            } else {
                if (idx < anchor_pos) {
                    const int slot = bpow2
                        ? ((__ldg(bt_row + (idx >> bshift)) << bshift) + (idx & bmask))
                        : (__ldg(bt_row + (idx / block_size)) * block_size + (idx % block_size));
                    row = target_cache + (size_t)slot * slot_bytes;
                } else {
                    row = draft_cache + (size_t)(draft_base + (idx - anchor_pos)) * slot_bytes;
                }
            }
            if (lane == 0) s_valid[warp] = 1u;
            ops_load_kv_slot_to_smem(&s_kv[warp][0], row, kv_q8, lane);
        } else {
            if (lane == 0) s_valid[warp] = 0u;
            ops_zero_kv_smem_row(&s_kv[warp][0], lane);
        }
        __syncthreads();

        ops_mla_tc_step8(s_kv, s_scores, s_valid, q_frag, acc, m0, l0, m1, l1, k_cnt, warp, groupID, tid);
        if (k0 + 8 < k_end) __syncthreads();
    }

    if (split_kv == 1) {
        if (h0 < NH) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = out_ctx + ((size_t)m * NH + h0) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][0] * inv0;
                float c1 = acc[u][1] * inv0;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(c0, c1);
            }
        }
        if (h1 < NH) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = out_ctx + ((size_t)m * NH + h1) * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                float c0 = acc[u][2] * inv1;
                float c1 = acc[u][3] * inv1;
                if (fp16_round) { c0 = round_f16_f32(c0); c1 = round_f16_f32(c1); }
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(c0, c1);
            }
        }
    } else {
        if (h0 < NH) {
            const size_t slot0 = ((size_t)m * NH + h0) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* dst0 = part_acc_f32 + slot0 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst0 + col) = make_float2(acc[u][0] * inv0, acc[u][1] * inv0);
            }
        }
        if (h1 < NH) {
            const size_t slot1 = ((size_t)m * NH + h1) * (size_t)split_kv + (size_t)split_id;
            if (warp == 0 && tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* dst1 = part_acc_f32 + slot1 * 512;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int col = d_base + u * 8 + tid * 2;
                *reinterpret_cast<float2*>(dst1 + col) = make_float2(acc[u][2] * inv1, acc[u][3] * inv1);
            }
        }
    }
}
