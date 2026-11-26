//! `ti-cuda`: `sm_75` (TU102 RTX 2080 Ti 22,528 MiB with `turing-unlock`) kernel ABI & build descriptors.
//!
//! Phase 0 provides the standalone CUDA microbenchmark kernel in `kernels/sm75_moe_bench.cu`
//! targeting:
//! - Measured VRAM D2D copy bandwidth (~465 GB/s expected)
//! - Native `hmma.m16n8k8` (`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`) FP16->FP32 Tensor Core throughput
//! - `__dp4a` two-term Q8_1 x INT4/INT8 batched MoE GEMV/GEMM (`M = 1..16`, <= 18 KiB SMEM per CTA in 64 KB/SM)
//!
//! Phase 1 will add the thin `libcuda` (`cuModuleLoadData` / `cuLaunchKernel` / CUDA Graph) Rust FFI wrapper here.

/// Hardware constants for `tiberius`'s RTX 2080 Ti 22 GiB (`sm_75`, TU102).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm75TargetProfile {
    pub compute_cap_major: u32,
    pub compute_cap_minor: u32,
    pub vram_mib: u32,
    pub shared_mem_per_sm_bytes: u32,
    pub dp4a_tile_smem_bytes: u32,
}

pub const TIBERIUS_SM75: Sm75TargetProfile = Sm75TargetProfile {
    compute_cap_major: 7,
    compute_cap_minor: 5,
    vram_mib: 22_528,
    shared_mem_per_sm_bytes: 65_536,
    dp4a_tile_smem_bytes: 17_920,
};

/// C-ABI job descriptor for coalesced MoE `__dp4a` GEMV/GEMM launches (`k_moe_dp4a_bench`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeJobDesc {
    /// Device pointer offset/index into expert weight buffer.
    pub expert_id: u32,
    /// Number of output rows `N` for this expert projection.
    pub n_rows: u32,
    /// Inner dimension `K` (must be divisible by 256).
    pub k_cols: u32,
    /// Starting CTA block index for this job.
    pub block_offset: u32,
}

/// Recommended `nvcc` build flags for `tiberius` (`sm_75`, strictly avoiding `sm_80`-only PTX).
pub const NVCC_SM75_FLAGS: &[&str] = &[
    "-O3",
    "-arch=sm_75",
    "-std=c++17",
    "--use_fast_math",
    "-lineinfo",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm75_occupancy_fits_three_ctas_per_sm() {
        let ctas_per_sm = TIBERIUS_SM75.shared_mem_per_sm_bytes / TIBERIUS_SM75.dp4a_tile_smem_bytes;
        assert!(
            ctas_per_sm >= 3,
            "expected >= 3 CTAs per SM in 64 KB/SM, got {ctas_per_sm}"
        );
    }

    #[test]
    fn moe_job_desc_layout() {
        assert_eq!(core::mem::size_of::<MoeJobDesc>(), 16);
        assert_eq!(core::mem::align_of::<MoeJobDesc>(), 4);
    }
}
