// sm75_moe_bench.cu - Standalone Phase 0 microbenchmark for tiberius RTX 2080 Ti (sm_75, 22,528 MiB, 64 KB/SM, turing-unlock).
//
// Measures:
//   1. Real VRAM device-to-device bandwidth (large 512 MiB copy, per ceilings.md).
//   2. Native Turing sm_75 Tensor Core FP16->FP32 throughput via two k=8 instructions:
//      `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (never sm_80 m16n8k16).
//   3. Batched MoE __dp4a INT4 x Q8_1 GEMV/GEMM (M = 1, 4, 8, 16; N = 1536, K = 1536; 16 active experts),
//      keeping shared memory at ~17.5 KB/CTA so >= 3 CTAs/SM fit inside sm_75's 64 KB/SM limit.
//   4. Host scalar oracle check on the __dp4a MoE kernel before reporting GB/s and TFLOPS.
//
// Build on tiberius (NixOS with cudaPackages.cudatoolkit):
//   nvcc -O3 -arch=sm_75 -std=c++17 -lineinfo sm75_moe_bench.cu -o sm75_moe_bench
//   ./sm75_moe_bench
//
// Notes:
//   - Strictly targets __CUDA_ARCH__ == 750 (Turing). No sm_80 m16n8k16, no BF16, no cp.async.
//   - Always run idle (stop tiberius-strata first) and take median of >= 6 iterations after warmup.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct MoeJob {
    const uint8_t* W;   // [N, K/2] packed INT4 nibbles (lo = even, hi = odd)
    const half* scales; // [N, K/64] block scales
    const half* X;      // [M, K] input activations for this slot batch
    float* Y;           // [M, N] output
    int N;
    int K;
    int M;
    int blk0;
};

__device__ __forceinline__ int pack_i8x4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

// Quantize 8 floats owned by one lane of an 8-lane (64-element) sub-group into signed int8 + scale + sum.
__device__ __forceinline__ void quant8_sub64(
    const float (&x)[8],
    int2& q_out,
    float& d_out,
    float& sx8_out) {
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(x[i]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4, 8));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.f ? (1.0f / d) : 0.f;

    int q[8];
    int sq = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(x[i] * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = qi;
        sq += qi;
    }
    sq += __shfl_xor_sync(0xffffffffu, sq, 1, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4, 8);

    q_out = make_int2(pack_i8x4(q[0], q[2], q[4], q[6]), pack_i8x4(q[1], q[3], q[5], q[7]));
    d_out = d;
    sx8_out = 0.125f * d * (float)sq; // 1/8 of block sum so 8 lanes sum to 8 * sx8_out = d * sq
}

// sm_75 __dp4a batched MoE INT4 x Q8_1 GEMV/GEMM kernel.
// Shared memory budget: MT * (KC/8) * 8B + MT * (KC/64) * 8B <= ~17.5 KiB for MT <= 16.
template <int MT, int RW>
__global__ void __launch_bounds__(256) k_moe_int4_dp4a(const MoeJob* __restrict__ jobs, int njobs) {
    constexpr int KC = (8192 / MT) & ~255;
    static_assert(KC >= 256 && (KC % 256) == 0, "KC must be a multiple of 256");
    constexpr int N8_MAX = KC / 8;
    constexpr int NG_MAX = KC / 64;

    __shared__ int2 q_s[MT * N8_MAX];
    __shared__ float d_s[MT * NG_MAX];
    __shared__ float sx_s[MT * NG_MAX];

    int j = 0;
    while (j + 1 < njobs && (int)blockIdx.x >= jobs[j + 1].blk0) ++j;
    const MoeJob jb = jobs[j];
    const int local_blk = (int)blockIdx.x - jb.blk0;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (local_blk * 8 + wave) * RW;
    const int K = jb.K;
    const int N = jb.N;
    const int M = jb.M;

    float acc[RW][MT];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    const uint8_t* rp[RW];
    const half* sp[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (row0 + r < N) ? (row0 + r) : (N - 1);
        rp[r] = jb.W + (size_t)row * (K / 2);
        sp[r] = jb.scales + (size_t)row * (K / 64);
    }

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0) < KC ? (K - k0) : KC;
        const int n8 = kc >> 3;
        const int total8 = MT * n8;
        for (int i = tid; i < total8; i += 256) {
            const int mm = i / n8;
            const int c = i - mm * n8;
            float xv[8];
            if (mm < M) {
                const uint4 u = *reinterpret_cast<const uint4*>(jb.X + (size_t)mm * K + k0 + c * 8);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
                xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
                xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) xv[t] = 0.f;
            }
            int2 qo;
            float d_val, sx8;
            quant8_sub64(xv, qo, d_val, sx8);
            q_s[mm * N8_MAX + c] = qo;
            if ((c & 7) == 0) {
                const int gi = mm * NG_MAX + (c >> 3);
                d_s[gi] = d_val;
                sx_s[gi] = sx8;
            }
        }
        __syncthreads();

        const int n64 = kc >> 6;
        const int lg = lane >> 3;   // 0..3 (which 64-element group inside 256-wide chunk)
        const int lsub = lane & 7;  // 0..7 (8 weights per lane)
        for (int g = 0; g < n64; g += 4) {
            const int g_base = (k0 >> 6) + g + lg;
            if (g + lg >= n64) continue;
            int2 qv[MT];
            float dv[MT], sxv[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int ci = m * N8_MAX + (g + lg) * 8 + lsub;
                const int gi = m * NG_MAX + g + lg;
                qv[m] = q_s[ci];
                dv[m] = d_s[gi];
                sxv[m] = sx_s[gi];
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float ws = __half2float(sp[r][g_base]);
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(rp[r] + (size_t)g_base * 32 + lsub * 4);
                const int we = (int)(packed4 & 0x0F0F0F0Fu);
                const int wo = (int)((packed4 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int ip = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
                    ip = __dp4a(we, qv[m].x, __dp4a(wo, qv[m].y, 0));
#endif
                    const float dot = fmaf(dv[m], (float)ip, -8.0f * sxv[m]);
                    acc[r][m] = fmaf(ws, dot, acc[r][m]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0 && m < M && row0 + r < N) {
                jb.Y[(size_t)m * N + row0 + r] = v;
            }
        }
    }
}

// Native Turing sm_75 Tensor Core microbenchmark: two mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
// instructions per warp-step (no sm_80 m16n8k16). Exercises register-resident FP16->FP32 HMMA peak.
__global__ void __launch_bounds__(256) k_sm75_hmma_bench(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    uint32_t a0 = A[lane], a1 = A[lane + 32], a2 = A[lane + 64], a3 = A[lane + 96];
    uint32_t b0 = B[lane], b1 = B[lane + 32];
    float c[4] = {0.f, 0.f, 0.f, 0.f};

    for (int it = 0; it < iters; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(b0));
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a2), "r"(a3), "r"(b1));
#endif
        a0 ^= (uint32_t)it;
    }

    if (tid < 256) {
        C[tid * 4 + 0] = c[0];
        C[tid * 4 + 1] = c[1];
        C[tid * 4 + 2] = c[2];
        C[tid * 4 + 3] = c[3];
    }
}

static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void verify_moe_oracle(
    const std::vector<uint8_t>& h_w,
    const std::vector<half>& h_s,
    const std::vector<half>& h_x,
    const std::vector<float>& h_y,
    int N,
    int K,
    int M) {
    double max_rel_q8 = 0.0;
    double max_rel_fp64 = 0.0;
    for (int m = 0; m < M; ++m) {
        // Mirror quant8_sub64 per 64-element group on the host so kernel parity is checked tightly.
        std::vector<int8_t> qx((size_t)K);
        std::vector<float> dx((size_t)(K / 64));
        for (int g = 0; g < K / 64; ++g) {
            float am = 0.f;
            for (int i = 0; i < 64; ++i) {
                am = std::max(am, std::fabs(__half2float(h_x[(size_t)m * K + g * 64 + i])));
            }
            float d = am * (1.0f / 127.0f);
            float inv = d > 0.f ? (1.0f / d) : 0.f;
            dx[g] = d;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)std::lrintf(__half2float(h_x[(size_t)m * K + g * 64 + i]) * inv);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                qx[(size_t)g * 64 + i] = (int8_t)qi;
            }
        }
        for (int r = 0; r < N; ++r) {
            double ref_q8 = 0.0;
            double ref_fp64 = 0.0;
            for (int g = 0; g < K / 64; ++g) {
                double ws = __half2float(h_s[(size_t)r * (K / 64) + g]);
                double d = (double)dx[g];
                int g_ip = 0;
                int g_sq = 0;
                double gsum_fp64 = 0.0;
                for (int i = 0; i < 64; i += 2) {
                    uint8_t b = h_w[(size_t)r * (K / 2) + g * 32 + (i >> 1)];
                    int q0 = (int)(b & 0x0F);
                    int q1 = (int)(b >> 4);
                    int xq0 = (int)qx[(size_t)g * 64 + i];
                    int xq1 = (int)qx[(size_t)g * 64 + i + 1];
                    g_ip += q0 * xq0 + q1 * xq1;
                    g_sq += xq0 + xq1;
                    double x0 = __half2float(h_x[(size_t)m * K + g * 64 + i]);
                    double x1 = __half2float(h_x[(size_t)m * K + g * 64 + i + 1]);
                    gsum_fp64 += (double)(q0 - 8) * x0 + (double)(q1 - 8) * x1;
                }
                ref_q8 += ws * (d * (double)g_ip - 8.0 * d * (double)g_sq);
                ref_fp64 += ws * gsum_fp64;
            }
            double got = (double)h_y[(size_t)m * N + r];
            double rel_q8 = std::fabs(got - ref_q8) / (std::fabs(ref_q8) + 1e-4);
            double rel_fp64 = std::fabs(got - ref_fp64) / (std::fabs(ref_fp64) + 1e-3);
            max_rel_q8 = std::max(max_rel_q8, rel_q8);
            max_rel_fp64 = std::max(max_rel_fp64, rel_fp64);
        }
    }
    std::printf("  Oracle parity check (M=%d, N=%d, K=%d): q8_max_rel=%.3e, fp64_max_rel=%.3e\n",
                M, N, K, max_rel_q8, max_rel_fp64);
    if (max_rel_q8 > 1e-3) {
        std::fprintf(stderr, "ERROR: MoE __dp4a Q8_1 oracle mismatch! q8_max_rel=%.3e\n", max_rel_q8);
        std::exit(2);
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d), SMs=%d, VRAM=%zu MiB, SMEM/SM=%zu B\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem >> 20, prop.sharedMemPerMultiprocessor);
    if (prop.major != 7 || prop.minor != 5) {
        std::printf("Note: designed for sm_75 (Turing); running on sm_%d%d.\n", prop.major, prop.minor);
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // 1. Measured VRAM D2D Bandwidth (512 MiB)
    {
        const size_t bytes = 512ULL << 20;
        void *d_src = nullptr, *d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, bytes));
        CUDA_CHECK(cudaMalloc(&d_dst, bytes));
        CUDA_CHECK(cudaMemset(d_src, 0x5A, bytes));
        for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> samples;
        for (int r = 0; r < 9; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0));
            CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, 0));
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back((double)ms);
        }
        double med = median_ms(samples);
        // D2D reads + writes 512 MiB -> 2 * bytes traffic
        double gbps = (2.0 * (double)bytes / 1e9) / (med * 1e-3);
        std::printf("[1] VRAM D2D Bandwidth (512 MiB, median of 9): %.3f ms -> %.1f GB/s\n", med, gbps);
        CUDA_CHECK(cudaFree(d_src));
        CUDA_CHECK(cudaFree(d_dst));
    }

    // 2. sm_75 HMMA m16n8k8 Tensor Core Peak Microbenchmark
    {
        const int blocks = prop.multiProcessorCount * 8;
        const int threads = 256;
        const int warps = blocks * (threads / 32);
        const int iters = 65536;
        uint32_t *d_a = nullptr, *d_b = nullptr;
        float* d_c = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, 128 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_b, 64 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_c, 1024 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_a, 0x3C, 128 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_b, 0x3C, 64 * sizeof(uint32_t)));

        k_sm75_hmma_bench<<<blocks, threads>>>(d_a, d_b, d_c, 1024);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> samples;
        for (int r = 0; r < 7; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0));
            k_sm75_hmma_bench<<<blocks, threads>>>(d_a, d_b, d_c, iters);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back((double)ms);
        }
        double med = median_ms(samples);
        // Each iter executes 2x m16n8k8 = 16 * 8 * 16 * 2 = 4096 FLOPs per warp
        double total_flops = (double)warps * (double)iters * 4096.0;
        double tflops = (total_flops / 1e12) / (med * 1e-3);
        std::printf("[2] sm_75 HMMA m16n8k8 (register-bound, median of 7): %.3f ms -> %.1f TFLOPS (FP16->FP32)\n", med, tflops);
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_c));
    }

    // 3. Batched MoE __dp4a INT4 x Q8_1 Microbenchmark (16 active experts, N=1536, K=1536)
    {
        const int E_ACTIVE = 16;
        const int N = 1536;
        const int K = 1536;
        const int RW = 2;
        const int blocks_per_exp = (N + 8 * RW - 1) / (8 * RW);

        std::vector<uint8_t> h_w((size_t)E_ACTIVE * N * (K / 2));
        std::vector<half> h_s((size_t)E_ACTIVE * N * (K / 64));
        std::vector<half> h_x((size_t)16 * K);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (uint8_t)((i * 37 + 13) & 0xFF);
        for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = __float2half(0.01f * (float)((i % 13) + 1));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2half(0.05f * sinf((float)i * 0.13f));

        uint8_t* d_w = nullptr;
        half *d_s = nullptr, *d_x = nullptr;
        float* d_y = nullptr;
        MoeJob* d_jobs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)E_ACTIVE * 16 * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jobs, (size_t)E_ACTIVE * sizeof(MoeJob)));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

        const int ms_list[4] = {1, 4, 8, 16};
        for (int mi = 0; mi < 4; ++mi) {
            const int M = ms_list[mi];
            std::vector<MoeJob> h_jobs(E_ACTIVE);
            for (int e = 0; e < E_ACTIVE; ++e) {
                h_jobs[e] = MoeJob{
                    d_w + (size_t)e * N * (K / 2),
                    d_s + (size_t)e * N * (K / 64),
                    d_x,
                    d_y + (size_t)e * M * N,
                    N,
                    K,
                    M,
                    e * blocks_per_exp,
                };
            }
            CUDA_CHECK(cudaMemcpy(d_jobs, h_jobs.data(), h_jobs.size() * sizeof(MoeJob), cudaMemcpyHostToDevice));
            const int total_blocks = E_ACTIVE * blocks_per_exp;

            auto launch = [&]() {
                if (M <= 1) k_moe_int4_dp4a<1, RW><<<total_blocks, 256>>>(d_jobs, E_ACTIVE);
                else if (M <= 4) k_moe_int4_dp4a<4, RW><<<total_blocks, 256>>>(d_jobs, E_ACTIVE);
                else if (M <= 8) k_moe_int4_dp4a<8, RW><<<total_blocks, 256>>>(d_jobs, E_ACTIVE);
                else k_moe_int4_dp4a<16, RW><<<total_blocks, 256>>>(d_jobs, E_ACTIVE);
            };

            launch();
            CUDA_CHECK(cudaDeviceSynchronize());

            if (M == 1 || M == 8) {
                std::vector<float> h_y((size_t)M * N);
                CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<uint8_t> w0(h_w.begin(), h_w.begin() + (size_t)N * (K / 2));
                std::vector<half> s0(h_s.begin(), h_s.begin() + (size_t)N * (K / 64));
                verify_moe_oracle(w0, s0, h_x, h_y, N, K, M);
            }

            std::vector<double> samples;
            for (int r = 0; r < 9; ++r) {
                CUDA_CHECK(cudaEventRecord(ev0));
                launch();
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                samples.push_back((double)ms);
            }
            double med = median_ms(samples);
            double weight_bytes = (double)E_ACTIVE * ((double)N * (K / 2) + (double)N * (K / 64) * 2.0);
            double eff_gbps = (weight_bytes / 1e9) / (med * 1e-3);
            std::printf("[3] MoE __dp4a INT4 (16x [%d,%d], M=%2d): %.3f ms -> %.1f GB/s effective weight BW\n",
                        N, K, M, med, eff_gbps);
        }

        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_s));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_jobs));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return 0;
}
