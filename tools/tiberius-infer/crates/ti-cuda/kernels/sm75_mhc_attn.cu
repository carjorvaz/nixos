#include <cuda_fp16.h>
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

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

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
    __shared__ float sh9[9][8];
    __shared__ float s_res[9];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K = 4 * HID;
    const float* xt = x + (size_t)t * K;

    float ss = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if ((K & 3) == 0) {
        const int K4 = K >> 2;
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        const float4* fn4 = reinterpret_cast<const float4*>(fn);
        if (nout == 8) {
            for (int k = tid; k < K4; k += 256) {
                const float4 v = __ldg(xt4 + k);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
                acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
                float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
                acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
                float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
                acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
                float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
                acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
                float4 f4 = __ldg(fn4 + (size_t)4 * K4 + k);
                acc4 += v.x * f4.x + v.y * f4.y + v.z * f4.z + v.w * f4.w;
                float4 f5 = __ldg(fn4 + (size_t)5 * K4 + k);
                acc5 += v.x * f5.x + v.y * f5.y + v.z * f5.z + v.w * f5.w;
                float4 f6 = __ldg(fn4 + (size_t)6 * K4 + k);
                acc6 += v.x * f6.x + v.y * f6.y + v.z * f6.z + v.w * f6.w;
                float4 f7 = __ldg(fn4 + (size_t)7 * K4 + k);
                acc7 += v.x * f7.x + v.y * f7.y + v.z * f7.z + v.w * f7.w;
            }
        } else {
            for (int k = tid; k < K4; k += 256) {
                const float4 v = __ldg(xt4 + k);
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
                acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
                float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
                acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
                float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
                acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
                float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
                acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            float v = __ldg(xt + k);
            ss += v * v;
            if (nout > 0) acc0 += v * __ldg(fn + (size_t)0 * K + k);
            if (nout > 1) acc1 += v * __ldg(fn + (size_t)1 * K + k);
            if (nout > 2) acc2 += v * __ldg(fn + (size_t)2 * K + k);
            if (nout > 3) acc3 += v * __ldg(fn + (size_t)3 * K + k);
            if (nout > 4) acc4 += v * __ldg(fn + (size_t)4 * K + k);
            if (nout > 5) acc5 += v * __ldg(fn + (size_t)5 * K + k);
            if (nout > 6) acc6 += v * __ldg(fn + (size_t)6 * K + k);
            if (nout > 7) acc7 += v * __ldg(fn + (size_t)7 * K + k);
        }
    }

    ss = warp_sum_f32(ss);
    acc0 = warp_sum_f32(acc0);
    acc1 = warp_sum_f32(acc1);
    acc2 = warp_sum_f32(acc2);
    acc3 = warp_sum_f32(acc3);
    if (nout == 8) {
        acc4 = warp_sum_f32(acc4);
        acc5 = warp_sum_f32(acc5);
        acc6 = warp_sum_f32(acc6);
        acc7 = warp_sum_f32(acc7);
    }
    if (lane == 0) {
        sh9[0][warp] = ss;
        sh9[1][warp] = acc0;
        sh9[2][warp] = acc1;
        sh9[3][warp] = acc2;
        sh9[4][warp] = acc3;
        if (nout == 8) {
            sh9[5][warp] = acc4;
            sh9[6][warp] = acc5;
            sh9[7][warp] = acc6;
            sh9[8][warp] = acc7;
        }
    }
    __syncthreads();

    if (tid < 9) {
        float sum = 0.0f;
        if (tid <= nout) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh9[tid][w];
        }
        s_res[tid] = sum;
    }
    __syncthreads();

    float inv = rsqrtf(s_res[0] / (float)K + rms_eps);
    float sc0 = scale[0];
    float pre0 = sigmoidf_(s_res[1] * inv * sc0 + base[0]) + hc_eps;
    float pre1 = sigmoidf_(s_res[2] * inv * sc0 + base[1]) + hc_eps;
    float pre2 = sigmoidf_(s_res[3] * inv * sc0 + base[2]) + hc_eps;
    float pre3 = sigmoidf_(s_res[4] * inv * sc0 + base[3]) + hc_eps;
    if (nout == 8 && post_out && tid < 4) {
        post_out[(size_t)t * 4 + tid] =
            hc_mag * sigmoidf_(s_res[5 + tid] * inv * scale[1] + base[4 + tid]) + hc_eps;
    }

    if (HID == 3072) {
        const float4* x0 = reinterpret_cast<const float4*>(xt);
        const float4* x1 = reinterpret_cast<const float4*>(xt + 3072);
        const float4* x2 = reinterpret_cast<const float4*>(xt + 6144);
        const float4* x3 = reinterpret_cast<const float4*>(xt + 9216);
        float4 c[3];
        float css = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 a0 = __ldg(x0 + idx);
            float4 a1 = __ldg(x1 + idx);
            float4 a2 = __ldg(x2 + idx);
            float4 a3 = __ldg(x3 + idx);
            float4 v;
            v.x = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
            v.y = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
            v.z = a0.z * pre0 + a1.z * pre1 + a2.z * pre2 + a3.z * pre3;
            v.w = a0.w * pre0 + a1.w * pre1 + a2.w * pre2 + a3.w * pre3;
            c[i] = v;
            css += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        css = block_sum_256(css, sh9[0]);
        float cinv = rsqrtf(css * (1.0f / 3072.0f) + rms_eps);
        float4* dst4 = reinterpret_cast<float4*>(cur_out + (size_t)t * 3072);
        const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 v = c[i];
            if (nw4) {
                float4 w = __ldg(nw4 + idx);
                v.x = v.x * cinv * w.x;
                v.y = v.y * cinv * w.y;
                v.z = v.z * cinv * w.z;
                v.w = v.w * cinv * w.w;
            } else {
                v.x *= cinv;
                v.y *= cinv;
                v.z *= cinv;
                v.w *= cinv;
            }
            dst4[idx] = v;
        }
    } else {
        float css = 0.0f;
        for (int d = tid; d < HID; d += 256) {
            float c = xt[d] * pre0 + xt[HID + d] * pre1 + xt[2 * HID + d] * pre2 + xt[3 * HID + d] * pre3;
            cur_out[(size_t)t * HID + d] = c;
            css += c * c;
        }
        css = block_sum_256(css, sh9[0]);
        float cinv = rsqrtf(css / (float)HID + rms_eps);
        for (int d = tid; d < HID; d += 256) {
            float v = cur_out[(size_t)t * HID + d] * cinv * (norm_w ? norm_w[d] : 1.0f);
            cur_out[(size_t)t * HID + d] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_hc_pre_dot_split(
    const float* __restrict__ x,
    const float* __restrict__ fn,
    float* __restrict__ partials,
    int HID,
    int nout,
    int splits
) {
    __shared__ float sh9[9][8];
    const int sp = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = HID;
    const int k0 = (K4 * sp) / splits;
    const int k1 = (K4 * (sp + 1)) / splits;
    const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t)t * 4 * HID);
    const float4* fn4 = reinterpret_cast<const float4*>(fn);

    float ss = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if (nout == 8) {
        for (int k = k0 + tid; k < k1; k += 256) {
            const float4 v = __ldg(xt4 + k);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
            acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
            float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
            acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
            float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
            acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
            float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
            acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
            float4 f4 = __ldg(fn4 + (size_t)4 * K4 + k);
            acc4 += v.x * f4.x + v.y * f4.y + v.z * f4.z + v.w * f4.w;
            float4 f5 = __ldg(fn4 + (size_t)5 * K4 + k);
            acc5 += v.x * f5.x + v.y * f5.y + v.z * f5.z + v.w * f5.w;
            float4 f6 = __ldg(fn4 + (size_t)6 * K4 + k);
            acc6 += v.x * f6.x + v.y * f6.y + v.z * f6.z + v.w * f6.w;
            float4 f7 = __ldg(fn4 + (size_t)7 * K4 + k);
            acc7 += v.x * f7.x + v.y * f7.y + v.z * f7.z + v.w * f7.w;
        }
    } else {
        for (int k = k0 + tid; k < k1; k += 256) {
            const float4 v = __ldg(xt4 + k);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
            acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
            float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
            acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
            float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
            acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
            float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
            acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
        }
    }

    ss = warp_sum_f32(ss);
    acc0 = warp_sum_f32(acc0);
    acc1 = warp_sum_f32(acc1);
    acc2 = warp_sum_f32(acc2);
    acc3 = warp_sum_f32(acc3);
    if (nout == 8) {
        acc4 = warp_sum_f32(acc4);
        acc5 = warp_sum_f32(acc5);
        acc6 = warp_sum_f32(acc6);
        acc7 = warp_sum_f32(acc7);
    }
    if (lane == 0) {
        sh9[0][warp] = ss;
        sh9[1][warp] = acc0;
        sh9[2][warp] = acc1;
        sh9[3][warp] = acc2;
        sh9[4][warp] = acc3;
        if (nout == 8) {
            sh9[5][warp] = acc4;
            sh9[6][warp] = acc5;
            sh9[7][warp] = acc6;
            sh9[8][warp] = acc7;
        }
    }
    __syncthreads();

    if (tid < 9) {
        float sum = 0.0f;
        if (tid <= nout) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh9[tid][w];
        }
        partials[((size_t)t * splits + sp) * 9 + tid] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_hc_pre_finish(
    const float* __restrict__ x,
    const float* __restrict__ partials,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ cur_out,
    float* __restrict__ post_out,
    int HID,
    int nout,
    int splits,
    float rms_eps,
    float hc_eps,
    float hc_mag
) {
    __shared__ float s_res[9];
    __shared__ float sh[8];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    if (tid < 9) {
        float sum = 0.0f;
        if (tid <= nout) {
            const float* pt = partials + (size_t)t * splits * 9 + tid;
            for (int sp = 0; sp < splits; ++sp) {
                sum += pt[sp * 9];
            }
        }
        s_res[tid] = sum;
    }
    __syncthreads();

    const int K = 4 * HID;
    float inv = rsqrtf(s_res[0] / (float)K + rms_eps);
    float sc0 = scale[0];
    float pre0 = sigmoidf_(s_res[1] * inv * sc0 + base[0]) + hc_eps;
    float pre1 = sigmoidf_(s_res[2] * inv * sc0 + base[1]) + hc_eps;
    float pre2 = sigmoidf_(s_res[3] * inv * sc0 + base[2]) + hc_eps;
    float pre3 = sigmoidf_(s_res[4] * inv * sc0 + base[3]) + hc_eps;
    if (nout == 8 && post_out && tid < 4) {
        post_out[(size_t)t * 4 + tid] =
            hc_mag * sigmoidf_(s_res[5 + tid] * inv * scale[1] + base[4 + tid]) + hc_eps;
    }

    const float* xt = x + (size_t)t * K;
    const float4* x0 = reinterpret_cast<const float4*>(xt);
    const float4* x1 = reinterpret_cast<const float4*>(xt + HID);
    const float4* x2 = reinterpret_cast<const float4*>(xt + 2 * HID);
    const float4* x3 = reinterpret_cast<const float4*>(xt + 3 * HID);
    float4 c[3];
    float css = 0.0f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int idx = tid + i * 256;
        float4 a0 = __ldg(x0 + idx);
        float4 a1 = __ldg(x1 + idx);
        float4 a2 = __ldg(x2 + idx);
        float4 a3 = __ldg(x3 + idx);
        float4 v;
        v.x = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
        v.y = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
        v.z = a0.z * pre0 + a1.z * pre1 + a2.z * pre2 + a3.z * pre3;
        v.w = a0.w * pre0 + a1.w * pre1 + a2.w * pre2 + a3.w * pre3;
        c[i] = v;
        css += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    css = block_sum_256(css, sh);
    float cinv = rsqrtf(css / (float)HID + rms_eps);
    float4* dst4 = reinterpret_cast<float4*>(cur_out + (size_t)t * HID);
    const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int idx = tid + i * 256;
        float4 v = c[i];
        if (nw4) {
            float4 w = __ldg(nw4 + idx);
            v.x = v.x * cinv * w.x;
            v.y = v.y * cinv * w.y;
            v.z = v.z * cinv * w.z;
            v.w = v.w * cinv * w.w;
        } else {
            v.x *= cinv;
            v.y *= cinv;
            v.z *= cinv;
            v.w *= cinv;
        }
        dst4[idx] = v;
    }
}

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
    const int tid = (int)threadIdx.x;
    const size_t off = (size_t)t * HID;
    const float* p = post + (size_t)t * 4;
    float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];

    if (HID == 3072) {
        const float4* a4 = reinterpret_cast<const float4*>(a + off);
        const float4* b4 = b ? reinterpret_cast<const float4*>(b + off) : nullptr;
        float4 v[3];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 av = __ldg(a4 + idx);
            if (b4) {
                float4 bv = __ldg(b4 + idx);
                av.x += bv.x;
                av.y += bv.y;
                av.z += bv.z;
                av.w += bv.w;
            }
            v[i] = av;
            ss += av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss * (1.0f / 3072.0f) + rms_eps);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* x0 = reinterpret_cast<float4*>(x + (size_t)t * 4 * 3072);
        float4* x1 = x0 + 768;
        float4* x2 = x1 + 768;
        float4* x3 = x2 + 768;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            float4 nw = __ldg(nw4 + idx);
            float4 s;
            s.x = v[i].x * inv * nw.x;
            s.y = v[i].y * inv * nw.y;
            s.z = v[i].z * inv * nw.z;
            s.w = v[i].w * inv * nw.w;

            float4 d0 = x0[idx];
            d0.x += s.x * p0; d0.y += s.y * p0; d0.z += s.z * p0; d0.w += s.w * p0;
            x0[idx] = d0;

            float4 d1 = x1[idx];
            d1.x += s.x * p1; d1.y += s.y * p1; d1.z += s.z * p1; d1.w += s.w * p1;
            x1[idx] = d1;

            float4 d2 = x2[idx];
            d2.x += s.x * p2; d2.y += s.y * p2; d2.z += s.z * p2; d2.w += s.w * p2;
            x2[idx] = d2;

            float4 d3 = x3[idx];
            d3.x += s.x * p3; d3.y += s.y * p3; d3.z += s.z * p3; d3.w += s.w * p3;
            x3[idx] = d3;
        }
    } else {
        float ss = 0.0f;
        for (int d = tid; d < HID; d += 256) {
            float v = a[off + d] + (b ? b[off + d] : 0.0f);
            ss += v * v;
        }
        ss = block_sum_256(ss, sh);
        float inv = rsqrtf(ss / (float)HID + rms_eps);

        float* xt = x + (size_t)t * 4 * HID;
        for (int d = tid; d < HID; d += 256) {
            float s = (a[off + d] + (b ? b[off + d] : 0.0f)) * inv * norm_w[d];
            xt[d] += s * p0;
            xt[HID + d] += s * p1;
            xt[2 * HID + d] += s * p2;
            xt[3 * HID + d] += s * p3;
        }
    }
}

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
    float acc0 = 0.0f, acc1 = 0.0f;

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

__device__ __forceinline__ float mhc_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

__device__ __forceinline__ int mhc_warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void mhc_quantize_q8_1_warp_p(
    float v0,
    float v1,
    int4* __restrict__ q12_row,
    float4* __restrict__ ds4_ptr,
    int lane,
    int hi
) {
    float amax = mhc_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float d = __fdiv_rn(amax, 127.0f);
    float inv = (d > 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int qsum = mhc_warp_sum_i32(q0 + q1);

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
        float rmax = mhc_warp_max(fmaxf(fabsf(r0), fabsf(r1)));
        dr = __fdiv_rn(rmax, 127.0f);
        float invr = (dr > 0.0f) ? __fdiv_rn(1.0f, dr) : 0.0f;
        int rq0 = max(-127, min(127, __float2int_rn(r0 * invr)));
        int rq1 = max(-127, min(127, __float2int_rn(r1 * invr)));
        int rsum = mhc_warp_sum_i32(rq0 + rq1);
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

extern "C" __global__ __launch_bounds__(256, 4) void k_hc_pre_finish_q8(
    const float* __restrict__ x,
    const float* __restrict__ partials,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ cur_out_opt,
    float* __restrict__ post_out,
    int4* __restrict__ q12_out,
    float4* __restrict__ ds4_out,
    int HID,
    int nout,
    int splits,
    float rms_eps,
    float hc_eps,
    float hc_mag,
    int hi
) {
    __shared__ float s_res[9];
    __shared__ float sh[8];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 9) {
        float sum = 0.0f;
        if (tid <= nout) {
            const float* pt = partials + (size_t)t * splits * 9 + tid;
            for (int sp = 0; sp < splits; ++sp) {
                sum += pt[sp * 9];
            }
        }
        s_res[tid] = sum;
    }
    __syncthreads();

    const int K = 4 * HID;
    const float inv = rsqrtf(s_res[0] / (float)K + rms_eps);
    const float sc0 = scale[0];
    const float pre0 = sigmoidf_(s_res[1] * inv * sc0 + base[0]) + hc_eps;
    const float pre1 = sigmoidf_(s_res[2] * inv * sc0 + base[1]) + hc_eps;
    const float pre2 = sigmoidf_(s_res[3] * inv * sc0 + base[2]) + hc_eps;
    const float pre3 = sigmoidf_(s_res[4] * inv * sc0 + base[3]) + hc_eps;
    if (nout == 8 && post_out && tid < 4) {
        post_out[(size_t)t * 4 + tid] =
            hc_mag * sigmoidf_(s_res[5 + tid] * inv * scale[1] + base[4 + tid]) + hc_eps;
    }

    const float* xt = x + (size_t)t * K;
    const float2* x0 = reinterpret_cast<const float2*>(xt);
    const float2* x1 = reinterpret_cast<const float2*>(xt + HID);
    const float2* x2 = reinterpret_cast<const float2*>(xt + 2 * HID);
    const float2* x3 = reinterpret_cast<const float2*>(xt + 3 * HID);
    const float2* nw2 = norm_w ? reinterpret_cast<const float2*>(norm_w) : nullptr;
    float2* dst2 = cur_out_opt ? reinterpret_cast<float2*>(cur_out_opt + (size_t)t * HID) : nullptr;

    const int nb = HID >> 6;
    const int k8 = HID >> 3;
    if (HID == 3072) {
        float2 c[6];
        float css = 0.0f;
#pragma unroll
        for (int u = 0; u < 6; ++u) {
            const int b = warp * 6 + u;
            const int idx = b * 32 + lane;
            const float2 a0 = __ldg(x0 + idx);
            const float2 a1 = __ldg(x1 + idx);
            const float2 a2 = __ldg(x2 + idx);
            const float2 a3 = __ldg(x3 + idx);
            float2 v;
            v.x = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
            v.y = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
            c[u] = v;
            css += v.x * v.x + v.y * v.y;
        }
        css = block_sum_256(css, sh);
        const float cinv = rsqrtf(css * (1.0f / 3072.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 6; ++u) {
            const int b = warp * 6 + u;
            const int idx = b * 32 + lane;
            float2 v = c[u];
            if (nw2) {
                const float2 w = __ldg(nw2 + idx);
                v.x = v.x * cinv * w.x;
                v.y = v.y * cinv * w.y;
            } else {
                v.x *= cinv;
                v.y *= cinv;
            }
            if (dst2) dst2[idx] = v;
            mhc_quantize_q8_1_warp_p(
                v.x, v.y,
                q12_out + (size_t)t * k8 + (size_t)b * 8,
                ds4_out + (size_t)t * nb + b,
                lane, hi
            );
        }
    } else {
        float css = 0.0f;
        for (int b = warp; b < nb; b += 8) {
            const int idx = b * 32 + lane;
            const float2 a0 = __ldg(x0 + idx);
            const float2 a1 = __ldg(x1 + idx);
            const float2 a2 = __ldg(x2 + idx);
            const float2 a3 = __ldg(x3 + idx);
            const float vx = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
            const float vy = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
            css += vx * vx + vy * vy;
        }
        css = block_sum_256(css, sh);
        const float cinv = rsqrtf(css / (float)HID + rms_eps);
        for (int b = warp; b < nb; b += 8) {
            const int idx = b * 32 + lane;
            const float2 a0 = __ldg(x0 + idx);
            const float2 a1 = __ldg(x1 + idx);
            const float2 a2 = __ldg(x2 + idx);
            const float2 a3 = __ldg(x3 + idx);
            float vx = (a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3) * cinv;
            float vy = (a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3) * cinv;
            if (nw2) {
                const float2 w = __ldg(nw2 + idx);
                vx *= w.x;
                vy *= w.y;
            }
            if (dst2) dst2[idx] = make_float2(vx, vy);
            mhc_quantize_q8_1_warp_p(
                vx, vy,
                q12_out + (size_t)t * k8 + (size_t)b * 8,
                ds4_out + (size_t)t * nb + b,
                lane, hi
            );
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void k_hc_pre_mix_norm_f16(
    const float* __restrict__ x,
    const float* __restrict__ fn,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ cur_f16_out,
    float* __restrict__ post_out,
    int HID,
    int nout,
    float rms_eps,
    float hc_eps,
    float hc_mag
) {
    __shared__ float sh9[9][8];
    __shared__ float s_res[9];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K = 4 * HID;
    const float* xt = x + (size_t)t * K;

    float ss = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const int K4 = K >> 2;
    const float4* xt4 = reinterpret_cast<const float4*>(xt);
    const float4* fn4 = reinterpret_cast<const float4*>(fn);
    if (nout == 8) {
        for (int k = tid; k < K4; k += 256) {
            const float4 v = __ldg(xt4 + k);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
            acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
            const float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
            acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
            const float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
            acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
            const float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
            acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
            const float4 f4 = __ldg(fn4 + (size_t)4 * K4 + k);
            acc4 += v.x * f4.x + v.y * f4.y + v.z * f4.z + v.w * f4.w;
            const float4 f5 = __ldg(fn4 + (size_t)5 * K4 + k);
            acc5 += v.x * f5.x + v.y * f5.y + v.z * f5.z + v.w * f5.w;
            const float4 f6 = __ldg(fn4 + (size_t)6 * K4 + k);
            acc6 += v.x * f6.x + v.y * f6.y + v.z * f6.z + v.w * f6.w;
            const float4 f7 = __ldg(fn4 + (size_t)7 * K4 + k);
            acc7 += v.x * f7.x + v.y * f7.y + v.z * f7.z + v.w * f7.w;
        }
    } else {
        for (int k = tid; k < K4; k += 256) {
            const float4 v = __ldg(xt4 + k);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float4 f0 = __ldg(fn4 + (size_t)0 * K4 + k);
            acc0 += v.x * f0.x + v.y * f0.y + v.z * f0.z + v.w * f0.w;
            const float4 f1 = __ldg(fn4 + (size_t)1 * K4 + k);
            acc1 += v.x * f1.x + v.y * f1.y + v.z * f1.z + v.w * f1.w;
            const float4 f2 = __ldg(fn4 + (size_t)2 * K4 + k);
            acc2 += v.x * f2.x + v.y * f2.y + v.z * f2.z + v.w * f2.w;
            const float4 f3 = __ldg(fn4 + (size_t)3 * K4 + k);
            acc3 += v.x * f3.x + v.y * f3.y + v.z * f3.z + v.w * f3.w;
        }
    }
    ss = warp_sum_f32(ss);
    acc0 = warp_sum_f32(acc0);
    acc1 = warp_sum_f32(acc1);
    acc2 = warp_sum_f32(acc2);
    acc3 = warp_sum_f32(acc3);
    if (nout == 8) {
        acc4 = warp_sum_f32(acc4);
        acc5 = warp_sum_f32(acc5);
        acc6 = warp_sum_f32(acc6);
        acc7 = warp_sum_f32(acc7);
    }
    if (lane == 0) {
        sh9[0][warp] = ss;
        sh9[1][warp] = acc0;
        sh9[2][warp] = acc1;
        sh9[3][warp] = acc2;
        sh9[4][warp] = acc3;
        if (nout == 8) {
            sh9[5][warp] = acc4;
            sh9[6][warp] = acc5;
            sh9[7][warp] = acc6;
            sh9[8][warp] = acc7;
        }
    }
    __syncthreads();
    if (tid < 9) {
        float sum = 0.0f;
        if (tid <= nout) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh9[tid][w];
        }
        s_res[tid] = sum;
    }
    __syncthreads();

    const float inv = rsqrtf(s_res[0] / (float)K + rms_eps);
    const float sc0 = scale[0];
    const float pre0 = sigmoidf_(s_res[1] * inv * sc0 + base[0]) + hc_eps;
    const float pre1 = sigmoidf_(s_res[2] * inv * sc0 + base[1]) + hc_eps;
    const float pre2 = sigmoidf_(s_res[3] * inv * sc0 + base[2]) + hc_eps;
    const float pre3 = sigmoidf_(s_res[4] * inv * sc0 + base[3]) + hc_eps;
    if (nout == 8 && post_out && tid < 4) {
        post_out[(size_t)t * 4 + tid] =
            hc_mag * sigmoidf_(s_res[5 + tid] * inv * scale[1] + base[4 + tid]) + hc_eps;
    }

    const float4* x0 = reinterpret_cast<const float4*>(xt);
    const float4* x1 = reinterpret_cast<const float4*>(xt + HID);
    const float4* x2 = reinterpret_cast<const float4*>(xt + 2 * HID);
    const float4* x3 = reinterpret_cast<const float4*>(xt + 3 * HID);
    const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    uint2* dst2 = reinterpret_cast<uint2*>(cur_f16_out + (size_t)t * HID);
    if (HID == 3072) {
        float4 c[3];
        float css = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            const float4 a0 = __ldg(x0 + idx);
            const float4 a1 = __ldg(x1 + idx);
            const float4 a2 = __ldg(x2 + idx);
            const float4 a3 = __ldg(x3 + idx);
            float4 v;
            v.x = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
            v.y = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
            v.z = a0.z * pre0 + a1.z * pre1 + a2.z * pre2 + a3.z * pre3;
            v.w = a0.w * pre0 + a1.w * pre1 + a2.w * pre2 + a3.w * pre3;
            c[i] = v;
            css += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        css = block_sum_256(css, sh9[0]);
        const float cinv = rsqrtf(css * (1.0f / 3072.0f) + rms_eps);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int idx = tid + i * 256;
            float4 v = c[i];
            if (nw4) {
                const float4 w = __ldg(nw4 + idx);
                v.x = v.x * cinv * w.x;
                v.y = v.y * cinv * w.y;
                v.z = v.z * cinv * w.z;
                v.w = v.w * cinv * w.w;
            } else {
                v.x *= cinv;
                v.y *= cinv;
                v.z *= cinv;
                v.w *= cinv;
            }
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            dst2[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    } else {
        const int H4 = HID >> 2;
        float css = 0.0f;
        for (int idx = tid; idx < H4; idx += 256) {
            const float4 a0 = __ldg(x0 + idx);
            const float4 a1 = __ldg(x1 + idx);
            const float4 a2 = __ldg(x2 + idx);
            const float4 a3 = __ldg(x3 + idx);
            const float vx = a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3;
            const float vy = a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3;
            const float vz = a0.z * pre0 + a1.z * pre1 + a2.z * pre2 + a3.z * pre3;
            const float vw = a0.w * pre0 + a1.w * pre1 + a2.w * pre2 + a3.w * pre3;
            css += vx * vx + vy * vy + vz * vz + vw * vw;
        }
        css = block_sum_256(css, sh9[0]);
        const float cinv = rsqrtf(css / (float)HID + rms_eps);
        for (int idx = tid; idx < H4; idx += 256) {
            const float4 a0 = __ldg(x0 + idx);
            const float4 a1 = __ldg(x1 + idx);
            const float4 a2 = __ldg(x2 + idx);
            const float4 a3 = __ldg(x3 + idx);
            float4 v;
            v.x = (a0.x * pre0 + a1.x * pre1 + a2.x * pre2 + a3.x * pre3) * cinv;
            v.y = (a0.y * pre0 + a1.y * pre1 + a2.y * pre2 + a3.y * pre3) * cinv;
            v.z = (a0.z * pre0 + a1.z * pre1 + a2.z * pre2 + a3.z * pre3) * cinv;
            v.w = (a0.w * pre0 + a1.w * pre1 + a2.w * pre2 + a3.w * pre3) * cinv;
            if (nw4) {
                const float4 w = __ldg(nw4 + idx);
                v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w;
            }
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            dst2[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}
