// Phase 2 `sm_75` mHC, RMSNorm-post, SwiGLU-clamp, and online-sink MLA attention kernels.
// Strictly sm_75 compatible: zero m16n8k16, zero bf16, zero cp.async, SMEM <= 17.5 KiB/CTA.

#include <stdint.h>

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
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

// 4-stream mHC pre-mix + RMSNorm: Grid (T), Block (256), SMEM = 32 B.
// x [T, 4, HID], fn [nout, 4*HID], scale [1 or 2], base [nout], norm_w [HID] -> cur_out [T, HID], post_out [T, 4]
extern "C" __global__ __launch_bounds__(256) void k_hc_pre_mix_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ fn,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ cur_out,
    float* __restrict__ post_out,
    int HID,
    int nout,
    float rms_eps,
    float hc_eps,
    float hc_mag
) {
    __shared__ float sh[8];
    const int t = (int)blockIdx.x;
    const int K = 4 * HID;
    const float* xt = x + (size_t)t * K;

    float ss = 0.0f;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        float v = xt[k];
        ss += v * v;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < nout) acc[j] += v * fn[(size_t)j * K + k];
        }
    }
    ss = block_sum_256(ss, sh);
    float inv = rsqrtf(ss / (float)K + rms_eps);

    float mval[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mval[j] = (j < nout) ? (block_sum_256(acc[j], sh) * inv) : 0.0f;
    }

    float pre[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        pre[h] = sigmoidf_(mval[h] * scale[0] + base[h]) + hc_eps;
    }
    if (nout == 8 && post_out && threadIdx.x < 4) {
        int h = (int)threadIdx.x;
        post_out[(size_t)t * 4 + h] = hc_mag * sigmoidf_(mval[4 + h] * scale[1] + base[4 + h]) + hc_eps;
    }

    float css = 0.0f;
    for (int d = threadIdx.x; d < HID; d += 256) {
        float c = xt[d] * pre[0] + xt[HID + d] * pre[1] + xt[2 * HID + d] * pre[2] + xt[3 * HID + d] * pre[3];
        cur_out[(size_t)t * HID + d] = c;
        css += c * c;
    }
    css = block_sum_256(css, sh);
    float cinv = rsqrtf(css / (float)HID + rms_eps);
    for (int d = threadIdx.x; d < HID; d += 256) {
        float v = cur_out[(size_t)t * HID + d] * cinv * (norm_w ? norm_w[d] : 1.0f);
        cur_out[(size_t)t * HID + d] = v;
    }
}

// Fused sublayer output norm + mHC residual post-mix: Grid (T), Block (256), SMEM = 32 B.
extern "C" __global__ __launch_bounds__(256) void k_add_rms_post_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ norm_w,
    float* __restrict__ x,
    const float* __restrict__ post,
    int HID,
    float rms_eps
) {
    __shared__ float sh[8];
    const int t = (int)blockIdx.x;
    const size_t off = (size_t)t * HID;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < HID; d += 256) {
        float v = a[off + d] + (b ? b[off + d] : 0.0f);
        ss += v * v;
    }
    ss = block_sum_256(ss, sh);
    float inv = rsqrtf(ss / (float)HID + rms_eps);

    const float* p = post + (size_t)t * 4;
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float* xt = x + (size_t)t * 4 * HID;
    for (int d = threadIdx.x; d < HID; d += 256) {
        float s = (a[off + d] + (b ? b[off + d] : 0.0f)) * inv * norm_w[d];
        xt[d] += s * p0;
        xt[HID + d] += s * p1;
        xt[2 * HID + d] += s * p2;
        xt[3 * HID + d] += s * p3;
    }
}

// Clamped (routed MoE w/ sq) or unclamped SwiGLU.
extern "C" __global__ void k_swiglu_clamp_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    const float* __restrict__ sq_opt,
    float* __restrict__ out,
    int n,
    int d_mod,
    float limit,
    int clamped
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float gv = g[i];
    float uv = u[i];
    float si = gv / (1.0f + expf(-gv));
    if (clamped) {
        si = fminf(si, limit);
        uv = fmaxf(-limit, fminf(limit, uv));
    }
    float res = si * uv;
    if (sq_opt) res /= sq_opt[i % d_mod];
    out[i] = res;
}

// Online-softmax MLA decode attention with learnable_sink_param: Grid (NH, M), Block (256).
// qa [M, NH, 576], cache [NK, 576], sinks [NH] -> ctx [M, NH, 512]
extern "C" __global__ __launch_bounds__(256) void k_mla_online_sink_f32(
    const float* __restrict__ qa,
    const float* __restrict__ cache,
    const float* __restrict__ sinks,
    float* __restrict__ ctx,
    int NH,
    int NK,
    float scale
) {
    __shared__ float sq[576];
    __shared__ float sh[8];
    const int h = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int ROW = 576;
    const int KV_LORA = 512;

    const float* qrow = qa + ((size_t)m * NH + h) * ROW;
    for (int i = tid; i < ROW; i += 256) sq[i] = qrow[i];
    __syncthreads();

    float max_s = sinks[h];
    float l = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f; // tid handles dims (2*tid, 2*tid+1) of 512

    for (int kp = 0; kp < NK; ++kp) {
        const float* kr = cache + (size_t)kp * ROW;
        float pd = 0.0f;
        for (int i = tid; i < ROW; i += 256) pd += sq[i] * kr[i];
        float s = block_sum_256(pd, sh) * scale;

        float nm = fmaxf(max_s, s);
        float corr = expf(max_s - nm);
        float w = expf(s - nm);
        l = l * corr + w;
        max_s = nm;

        acc0 = acc0 * corr + w * kr[2 * tid];
        acc1 = acc1 * corr + w * kr[2 * tid + 1];
    }

    float inv_l = 1.0f / l;
    float* dst = ctx + ((size_t)m * NH + h) * KV_LORA;
    dst[2 * tid] = acc0 * inv_l;
    dst[2 * tid + 1] = acc1 * inv_l;
}
