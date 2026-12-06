use std::io;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ti_cuda::CudaContext;
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Qwen4Config, Qwen4RuntimeConfig};
use crate::cpu_iq::{
    fmadd_scaled_f32, matmul_q8_1_r4_m1_slice, matmul_q8_1_r4_packed_ptr,
    matmul_q8_1_raw_m1_slice, matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_m1_slice,
    matmul_q8k_r4_packed_ptr, matmul_q8k_raw_m1_slice, matmul_q8k_raw_packed_ptr,
    router_q4_dot_q8_1_range, scale_copy_f32, scale_inplace_f32, swiglu_inplace, PoolRef,
    Qwen4CpuPool, MAX_PACKED_M,
};
use crate::quants::{
    bf16_to_f32, f16_to_f32, quantize_row_q8_1, quantize_row_q8_k, BlockQ8K, BlockQ8_1, QK8_1,
    QK_K,
};
use crate::repack_r4::{
    r4_block_bytes, r4_k_step, r4_matrix_bytes, r4_supported, R4ExpertPtrs, R4ExpertStore,
    R4StoreStats, RawLayerDesc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertQuantSupport {
    pub ty: GgmlType,
    pub stage1_q8k: bool,
    pub stage2_q8_1: bool,
    pub cpu_raw: bool,
    pub cpu_r4: bool,
    pub gpu_raw: bool,
    pub gpu_soa16: bool,
}

#[inline]
pub const fn uses_q8_1_activation(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::IQ4_NL
            | GgmlType::Q2_0
            | GgmlType::Q8_0
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::F32
    )
}

#[inline]
pub const fn expert_quant_support(ty: GgmlType) -> ExpertQuantSupport {
    let is_q8k_iq = matches!(
        ty,
        GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
    );
    let is_q8k_k = matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K);
    let is_q8_1_r4 = matches!(ty, GgmlType::IQ4_NL | GgmlType::Q2_0);
    let is_q8_1_dense = matches!(ty, GgmlType::Q8_0 | GgmlType::F16 | GgmlType::BF16 | GgmlType::F32);
    let cpu_raw = is_q8k_iq || is_q8k_k || is_q8_1_r4 || is_q8_1_dense;
    let cpu_r4 = is_q8k_iq || is_q8_1_r4;
    ExpertQuantSupport {
        ty,
        stage1_q8k: is_q8k_iq || is_q8k_k,
        stage2_q8_1: is_q8_1_r4 || is_q8_1_dense,
        cpu_raw,
        cpu_r4,
        gpu_raw: cpu_raw,
        gpu_soa16: cpu_r4 || matches!(ty, GgmlType::Q8_0),
    }
}

#[derive(Clone, Copy)]
pub struct LayerMoERef {
    pub gate_ptr: *const u8,
    pub gate_ty: GgmlType,
    pub gate_mat_bytes: usize,
    pub up_ptr: *const u8,
    pub up_ty: GgmlType,
    pub up_mat_bytes: usize,
    pub down_ptr: *const u8,
    pub down_ty: GgmlType,
    pub down_mat_bytes: usize,
    pub same_gu: bool,
}

impl LayerMoERef {
    #[inline]
    pub fn as_raw_desc(&self) -> RawLayerDesc {
        RawLayerDesc {
            gate_ptr: self.gate_ptr,
            gate_ty: self.gate_ty,
            gate_mat_bytes: self.gate_mat_bytes,
            up_ptr: self.up_ptr,
            up_ty: self.up_ty,
            up_mat_bytes: self.up_mat_bytes,
            down_ptr: self.down_ptr,
            down_ty: self.down_ty,
            down_mat_bytes: self.down_mat_bytes,
        }
    }

    #[inline]
    pub fn supports_r4(&self) -> bool {
        r4_supported(self.gate_ty) && r4_supported(self.up_ty) && r4_supported(self.down_ty)
    }
}

// SAFETY: LayerMoERef holds immutable weight pointers whose backing GGUF mmap or OwnedCpuMoe buffers outlive use.
unsafe impl Send for LayerMoERef {}
// SAFETY: LayerMoERef pointers are strictly read-only and safe to share across CPU worker threads.
unsafe impl Sync for LayerMoERef {}

#[derive(Clone, Copy)]
struct ExpertJob {
    eid: usize,
    tok_start: usize,
    tok_len: usize,
}

const MAX_TAPER_CHUNKS: usize = 64;

#[derive(Clone, Copy)]
struct DownRowPlan {
    n_chunks: usize,
    max_rows: usize,
    tapered: bool,
    ends: [u32; MAX_TAPER_CHUNKS],
    q_u: usize,
    rem_u: usize,
    unit: usize,
    fixed_chunk: usize,
    d: usize,
}

impl DownRowPlan {
    #[inline]
    fn build_tapered(d: usize, unit: usize, ng: usize, n_chunks: usize) -> Self {
        let mut counts = [1usize; MAX_TAPER_CHUNKS];
        let rem = ng - n_chunks;
        let sum_w = n_chunks * n_chunks + (3 * n_chunks * (n_chunks - 1)) / 2;
        let mut used = 0usize;
        for (i, c) in counts.iter_mut().take(n_chunks).enumerate() {
            let w = n_chunks + 3 * (n_chunks - 1 - i);
            let add = (rem * w) / sum_w;
            *c += add;
            used += add;
        }
        let mut leftover = rem - used;
        let mut i = 0usize;
        while leftover > 0 {
            counts[i] += 1;
            leftover -= 1;
            i = (i + 1) % n_chunks;
        }
        let mut ends = [0u32; MAX_TAPER_CHUNKS];
        let mut acc = 0usize;
        let mut max_u = 0usize;
        for ci in 0..n_chunks {
            let u = counts[ci];
            if u > max_u {
                max_u = u;
            }
            acc += u;
            ends[ci] = (acc * unit) as u32;
        }
        debug_assert_eq!(acc, ng);
        Self {
            n_chunks,
            max_rows: max_u * unit,
            tapered: true,
            ends,
            q_u: 0,
            rem_u: 0,
            unit,
            fixed_chunk: 0,
            d,
        }
    }

    #[inline]
    fn with_unit_chunks(d: usize, unit: usize, target_chunks: usize) -> Self {
        let target = target_chunks.max(1);
        if unit > 0 && d % unit == 0 && d >= unit {
            let ng = d / unit;
            let n_chunks = target.min(ng).max(1);
            if n_chunks >= 4 && n_chunks <= MAX_TAPER_CHUNKS && ng > n_chunks {
                return Self::build_tapered(d, unit, ng, n_chunks);
            }
            let q_u = ng / n_chunks;
            let rem_u = ng % n_chunks;
            return Self {
                n_chunks,
                max_rows: (q_u + usize::from(rem_u > 0)) * unit,
                tapered: false,
                ends: [0; MAX_TAPER_CHUNKS],
                q_u,
                rem_u,
                unit,
                fixed_chunk: 0,
                d,
            };
        }
        Self::with_chunks(d, target)
    }

    #[inline]
    fn with_chunks(d: usize, target_chunks: usize) -> Self {
        let target = target_chunks.max(1);
        let unit = if d % 16 == 0 && d >= 16 {
            16
        } else if d % 4 == 0 && d >= 4 {
            4
        } else {
            0
        };
        if unit > 0 {
            let ng = d / unit;
            let n_chunks = target.min(ng).max(1);
            if n_chunks >= 4 && n_chunks <= MAX_TAPER_CHUNKS && ng > n_chunks {
                return Self::build_tapered(d, unit, ng, n_chunks);
            }
            let q_u = ng / n_chunks;
            let rem_u = ng % n_chunks;
            return Self {
                n_chunks,
                max_rows: (q_u + usize::from(rem_u > 0)) * unit,
                tapered: false,
                ends: [0; MAX_TAPER_CHUNKS],
                q_u,
                rem_u,
                unit,
                fixed_chunk: 0,
                d,
            };
        }
        let n_chunks = target.min(d.max(1)).max(1);
        let chunk = (d + n_chunks - 1) / n_chunks;
        Self {
            n_chunks: (d + chunk - 1) / chunk,
            max_rows: chunk.min(d),
            tapered: false,
            ends: [0; MAX_TAPER_CHUNKS],
            q_u: 0,
            rem_u: 0,
            unit: 0,
            fixed_chunk: chunk,
            d,
        }
    }

    #[inline]
    fn max_chunk_rows(&self) -> usize {
        self.max_rows
    }

    #[inline]
    fn range(&self, ci: usize) -> (usize, usize) {
        if self.tapered {
            let r0 = if ci == 0 {
                0
            } else {
                self.ends[ci - 1] as usize
            };
            (r0, self.ends[ci] as usize)
        } else if self.fixed_chunk > 0 {
            let r0 = ci * self.fixed_chunk;
            (r0, (r0 + self.fixed_chunk).min(self.d))
        } else {
            let (u0, u1) = if ci < self.rem_u {
                (ci * (self.q_u + 1), (ci + 1) * (self.q_u + 1))
            } else {
                let base = self.rem_u * (self.q_u + 1) + (ci - self.rem_u) * self.q_u;
                (base, base + self.q_u)
            };
            (u0 * self.unit, u1 * self.unit)
        }
    }
}

#[inline]
unsafe fn down_chunk_byte_span(
    lyr: &LayerMoERef,
    r4_opt: Option<R4ExpertPtrs>,
    eid: usize,
    ff: usize,
    r0: usize,
    r1: usize,
) -> (*const u8, usize) {
    if let Some(r4) = r4_opt {
        if let (Some(k_step), Some(bb)) = (r4_k_step(lyr.down_ty), r4_block_bytes(lyr.down_ty)) {
            if r0 % 4 == 0 && r1 % 4 == 0 && ff % k_step == 0 {
                let nb = ff / k_step;
                let rg0 = r0 / 4;
                let rg1 = r1 / 4;
                let off = rg0 * nb * bb;
                let len = (rg1 - rg0) * nb * bb;
                return (r4.down.add(off), len);
            }
        }
        return (core::ptr::null(), 0);
    }
    if let Ok(rb) = lyr.down_ty.nbytes(ff) {
        let off = r0 * rb;
        let len = (r1 - r0) * rb;
        if off + len <= lyr.down_mat_bytes {
            return (lyr.down_ptr.add(eid * lyr.down_mat_bytes + off), len);
        }
    }
    (core::ptr::null(), 0)
}

#[inline]
unsafe fn prefetch_until_ready(ready: &AtomicU32, ptr: *const u8, len: usize) {
    if ready.load(Ordering::Acquire) != 0 {
        return;
    }
    if !ptr.is_null() && len > 0 {
        let mut off = 0usize;
        let mut sink = 0u64;
        while off < len {
            if (off & 4095) == 0 && ready.load(Ordering::Acquire) != 0 {
                core::hint::black_box(sink);
                return;
            }
            sink ^= core::ptr::read_volatile(ptr.add(off)) as u64;
            off += 64;
        }
        core::hint::black_box(sink);
    }
    while ready.load(Ordering::Acquire) == 0 {
        core::hint::spin_loop();
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrefillSplitRates {
    pub cpu_bytes_per_ms: f64,
    pub cpu_ms_per_row: f64,
    pub card_bytes_per_ms: f64,
    pub max_rows_per_expert: usize,
    pub max_total_cpu_rows: usize,
    pub cpu_xfer_d2h_ms: f64,
    pub cpu_xfer_h2d_ms: f64,
    pub disable_cpu: bool,
}

impl PrefillSplitRates {
    pub fn for_workers(n_workers: usize, pcie_gbps: f64) -> Self {
        let w = n_workers.max(1) as f64;
        let cpu_gbps = (w * 5.0).min(56.0);
        let pcie = if pcie_gbps.is_finite() && pcie_gbps > 0.1 {
            pcie_gbps
        } else {
            12.0
        };
        let scale = (w / 12.0).clamp(0.25, 2.0);
        Self {
            cpu_bytes_per_ms: cpu_gbps * 1.0e6,
            cpu_ms_per_row: 0.018 / scale,
            card_bytes_per_ms: pcie * 1.0e6,
            max_rows_per_expert: 32,
            max_total_cpu_rows: 1024,
            cpu_xfer_d2h_ms: 0.0,
            cpu_xfer_h2d_ms: 0.0,
            disable_cpu: false,
        }
    }

    pub fn for_prefill_layer(
        n_workers: usize,
        pcie_gbps: f64,
        m: usize,
        d: usize,
        zero_copy_r4: bool,
    ) -> Self {
        let pcie = if pcie_gbps.is_finite() && pcie_gbps > 0.1 {
            pcie_gbps
        } else {
            12.26
        };
        let eff_card_gbps = if zero_copy_r4 { pcie } else { pcie * 0.72 };
        let mut r = Self::for_workers(n_workers, eff_card_gbps);
        let x_bytes = (m as f64) * (d as f64) * 4.0;
        let pcie_bytes_per_ms = pcie * 1.0e6;
        r.cpu_xfer_d2h_ms = (x_bytes * 1.15) / pcie_bytes_per_ms;
        r.cpu_xfer_h2d_ms = if m > 0 && d > 0 {
            0.5 + x_bytes / (pcie_bytes_per_ms * 0.85)
        } else {
            0.0
        };
        if m >= 4096 {
            r.max_rows_per_expert = 0;
            r.max_total_cpu_rows = 0;
            r.disable_cpu = true;
        } else {
            r.max_rows_per_expert = if zero_copy_r4 { 16 } else { 32 };
        }
        r
    }
}

pub fn minimax_cpu_take_count(
    rates: PrefillSplitRates,
    blob_bytes: f64,
    total_cold: usize,
    cand_rows_asc: &[usize],
) -> usize {
    if rates.disable_cpu
        || total_cold == 0
        || cand_rows_asc.is_empty()
        || !blob_bytes.is_finite()
        || blob_bytes <= 0.0
    {
        return 0;
    }
    let card_rate = rates.card_bytes_per_ms.max(1.0);
    let cpu_rate = rates.cpu_bytes_per_ms.max(1.0);
    let row_ms = rates.cpu_ms_per_row.max(0.0);
    let d2h_ms = if rates.cpu_xfer_d2h_ms.is_finite() && rates.cpu_xfer_d2h_ms > 0.0 {
        rates.cpu_xfer_d2h_ms
    } else {
        0.0
    };
    let h2d_ms = if rates.cpu_xfer_h2d_ms.is_finite() && rates.cpu_xfer_h2d_ms > 0.0 {
        rates.cpu_xfer_h2d_ms
    } else {
        0.0
    };
    let max_k = cand_rows_asc.len().min(total_cold);

    let mut best_k = 0usize;
    let mut best_ms = (total_cold as f64) * blob_bytes / card_rate;
    let mut cum_rows = 0usize;
    for (i, &rows) in cand_rows_asc.iter().take(max_k).enumerate() {
        cum_rows = cum_rows.saturating_add(rows);
        if cum_rows > rates.max_total_cpu_rows {
            break;
        }
        let k = i + 1;
        let t_gpu = ((total_cold - k) as f64) * blob_bytes / card_rate;
        let t_cpu = d2h_ms + (k as f64) * blob_bytes / cpu_rate + (cum_rows as f64) * row_ms;
        let ms = t_gpu.max(t_cpu) + h2d_ms;
        if ms < best_ms {
            best_ms = ms;
            best_k = k;
        }
    }
    best_k
}

pub fn plan_minimax_cpu_prefill_split(
    cold_experts: &[(usize, usize)],
    blob_bytes: usize,
    rates: PrefillSplitRates,
) -> (Vec<usize>, Vec<usize>) {
    if cold_experts.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut eligible: Vec<(usize, usize)> = Vec::with_capacity(cold_experts.len());
    let mut gpu_eids: Vec<usize> = Vec::with_capacity(cold_experts.len());
    for &(eid, rows) in cold_experts {
        if rows <= rates.max_rows_per_expert {
            eligible.push((eid, rows));
        } else {
            gpu_eids.push(eid);
        }
    }
    eligible.sort_unstable_by_key(|&(eid, rows)| (rows, eid));
    let cand_rows: Vec<usize> = eligible.iter().map(|&(_, rows)| rows).collect();
    let take = minimax_cpu_take_count(rates, blob_bytes as f64, cold_experts.len(), &cand_rows);
    let mut cpu_eids: Vec<usize> = Vec::with_capacity(take);
    for &(eid, _) in &eligible[..take] {
        cpu_eids.push(eid);
    }
    for &(eid, _) in &eligible[take..] {
        gpu_eids.push(eid);
    }
    (cpu_eids, gpu_eids)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseCpuOffloadPlan {
    pub cpu_cold_indices: Vec<usize>,
    pub unique_tokens: Vec<i32>,
    pub remapped_jobs: Vec<(usize, usize, f32)>,
}

pub fn plan_sparse_cpu_prefill_offload(
    cold: &[(usize, &[(usize, f32)])],
    m: usize,
    max_unique: usize,
    slot_stride: usize,
    d: usize,
    n_workers: usize,
    pcie_gbps: f64,
) -> SparseCpuOffloadPlan {
    let u_cap = (m / 2).min(max_unique);
    if cold.len() < 2 || u_cap == 0 || slot_stride == 0 || d == 0 {
        return SparseCpuOffloadPlan::default();
    }
    let mut order: Vec<usize> = (0..cold.len())
        .filter(|&i| !cold[i].1.is_empty())
        .collect();
    let total_cold = order.len();
    if total_cold < 2 {
        return SparseCpuOffloadPlan::default();
    }
    order.sort_unstable_by_key(|&i| (cold[i].1.len(), cold[i].0, i));

    let pcie = if pcie_gbps.is_finite() && pcie_gbps > 0.1 {
        pcie_gbps
    } else {
        12.26
    };
    let pcie_bytes_per_ms = pcie * 1.0e6;
    let w = n_workers.max(1) as f64;
    let cpu_bytes_per_ms = (w * 5.0).min(56.0) * 1.0e6;
    let scale = (w / 12.0).clamp(0.25, 2.0);
    let cpu_ms_per_row = 0.015 / scale;
    let row_bytes = d.saturating_mul(4);

    let mut seen = vec![false; m];
    let mut n_unique = 0usize;
    let mut cum_rows = 0usize;
    let mut best_k = 0usize;
    let mut best_net_h2d_bytes = 0usize;

    for (pos, &ci) in order.iter().enumerate() {
        let toks = cold[ci].1;
        let mut added_rows = 0usize;
        for &(t, _) in toks {
            if t < m {
                added_rows += 1;
                if !seen[t] {
                    seen[t] = true;
                    n_unique += 1;
                }
            }
        }
        if n_unique > u_cap {
            break;
        }
        let k = pos + 1;
        let rem = total_cold.saturating_sub(k);
        if rem == 0 {
            break;
        }
        cum_rows = cum_rows.saturating_add(added_rows);
        let saved_bytes = k.saturating_mul(slot_stride);
        let u_bytes = n_unique.saturating_mul(row_bytes);
        let rem_pcie_dma_ms = (rem as f64) * (slot_stride as f64) / pcie_bytes_per_ms;
        let d2h_ms = (u_bytes as f64) * 1.15 / pcie_bytes_per_ms;
        let cpu_exec_ms =
            (saved_bytes as f64) / cpu_bytes_per_ms + (cum_rows as f64) * cpu_ms_per_row;
        if d2h_ms + cpu_exec_ms > 0.85 * rem_pcie_dma_ms {
            break;
        }
        if n_unique > 0 && saved_bytes > u_bytes.saturating_mul(2) {
            let net_h2d_bytes = saved_bytes.saturating_sub(u_bytes);
            if net_h2d_bytes > best_net_h2d_bytes {
                best_net_h2d_bytes = net_h2d_bytes;
                best_k = k;
            }
        }
    }

    if best_k == 0 {
        return SparseCpuOffloadPlan::default();
    }

    let mut cpu_cold_indices: Vec<usize> = order[..best_k].to_vec();
    cpu_cold_indices.sort_unstable();

    let mut tok_map = vec![u32::MAX; m];
    let mut unique_tokens: Vec<i32> = Vec::with_capacity(u_cap.min(m));
    let mut total_jobs = 0usize;
    for &ci in &cpu_cold_indices {
        for &(t, _) in cold[ci].1 {
            if t < m {
                total_jobs += 1;
                if tok_map[t] == u32::MAX {
                    tok_map[t] = 0;
                    unique_tokens.push(t as i32);
                }
            }
        }
    }
    unique_tokens.sort_unstable();
    for (compact_idx, &orig_t) in unique_tokens.iter().enumerate() {
        tok_map[orig_t as usize] = compact_idx as u32;
    }

    let mut remapped_jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(total_jobs);
    for &ci in &cpu_cold_indices {
        let (eid, toks) = cold[ci];
        for &(t, w_val) in toks {
            if t < m {
                remapped_jobs.push((tok_map[t] as usize, eid, w_val));
            }
        }
    }

    SparseCpuOffloadPlan {
        cpu_cold_indices,
        unique_tokens,
        remapped_jobs,
    }
}

const MAX_WARM_EXPERTS: usize = 6;
const MAX_WARM_TOK: usize = 8;

fn cpu_warm_enabled_from_env() -> bool {
    match std::env::var("TI_QWEN4_CPU_WARM") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

struct RouterWarmLayer {
    rq: Vec<u8>,
    rs: Vec<f32>,
}

struct RouterWarmTable {
    layers: Vec<RouterWarmLayer>,
    n_embd: usize,
    n_expert: usize,
}

impl RouterWarmTable {
    fn from_gguf(m: &GgufModel, cfg: &Qwen4Config) -> Option<Self> {
        let d = cfg.n_embd;
        let ne = cfg.n_expert;
        if d == 0 || ne == 0 || d % (QK8_1 * 2) != 0 {
            return None;
        }
        let nb = d / QK8_1;
        let row_q_bytes = d / 2;
        let mut layers = Vec::with_capacity(cfg.n_layer_all);
        let mut row_f32 = vec![0.0f32; d];
        for il in 0..cfg.n_layer_all {
            let name = format!("blk.{il}.ffn_gate_inp.weight");
            let info = m.tensor_info(&name)?;
            if info.dims.len() < 2 || info.dims[0] as usize != d || info.dims[1] as usize != ne {
                return None;
            }
            let raw = m.tensor_bytes(&name)?;
            let mut rq = vec![0u8; ne * row_q_bytes];
            let mut rs = vec![0.0f32; ne * nb];
            for e in 0..ne {
                match info.ggml_type {
                    GgmlType::F32 => {
                        let base = e * d * 4;
                        if base + d * 4 > raw.len() {
                            return None;
                        }
                        for (j, dst) in row_f32.iter_mut().enumerate() {
                            let p = base + j * 4;
                            *dst = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
                        }
                    }
                    GgmlType::BF16 => {
                        let base = e * d * 2;
                        if base + d * 2 > raw.len() {
                            return None;
                        }
                        for (j, dst) in row_f32.iter_mut().enumerate() {
                            let p = base + j * 2;
                            *dst = bf16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
                        }
                    }
                    GgmlType::F16 => {
                        let base = e * d * 2;
                        if base + d * 2 > raw.len() {
                            return None;
                        }
                        for (j, dst) in row_f32.iter_mut().enumerate() {
                            let p = base + j * 2;
                            *dst = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
                        }
                    }
                    GgmlType::Q8_0 => {
                        let row_bytes = nb * 34;
                        let base = e * row_bytes;
                        if base + row_bytes > raw.len() {
                            return None;
                        }
                        for b in 0..nb {
                            let p = base + b * 34;
                            let sc = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
                            for j in 0..32 {
                                row_f32[b * 32 + j] = sc * (raw[p + 2 + j] as i8 as f32);
                            }
                        }
                    }
                    _ => return None,
                }
                let q_row = &mut rq[e * row_q_bytes..(e + 1) * row_q_bytes];
                let s_row = &mut rs[e * nb..(e + 1) * nb];
                for b in 0..nb {
                    let src = &row_f32[b * QK8_1..(b + 1) * QK8_1];
                    let mut amax = 0.0f32;
                    for &v in src {
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let sc = amax / 7.0f32;
                    s_row[b] = sc;
                    let isc = if sc > 0.0 { 1.0f32 / sc } else { 0.0 };
                    let dst = &mut q_row[b * 16..(b + 1) * 16];
                    for j in 0..16 {
                        let q0 = ((src[j] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                        let q1 = ((src[j + 16] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                        dst[j] = q0 | (q1 << 4);
                    }
                }
            }
            layers.push(RouterWarmLayer { rq, rs });
        }
        Some(Self {
            layers,
            n_embd: d,
            n_expert: ne,
        })
    }
}

#[repr(C)]
struct WarmJobCtx {
    rq_ptr: *const u8,
    rq_len: usize,
    rs_ptr: *const f32,
    rs_len: usize,
    x_q8_ptr: *const BlockQ8_1,
    x_q8_len: usize,
    logits_ptr: *mut f32,
    gpu_res_ptr: *const u64,
    gpu_res_words: usize,
    router_done: *const AtomicU32,
    warm_eids: *const [AtomicU32; MAX_WARM_EXPERTS],
    warm_count: *const AtomicU32,
    r4_store: *const R4ExpertStore,
    lyr: LayerMoERef,
    il: usize,
    d: usize,
    ff: usize,
    n_expert: usize,
    top_k: usize,
    n_tok: usize,
    max_warm: usize,
    src_is_file_mmap: bool,
}

struct CpuWarmState {
    table: RouterWarmTable,
    gpu_res: Vec<u64>,
    words_per_layer: usize,
    x_q8: Vec<BlockQ8_1>,
    logits: Vec<f32>,
    router_done: Box<AtomicU32>,
    warm_eids: Box<[AtomicU32; MAX_WARM_EXPERTS]>,
    warm_count: Box<AtomicU32>,
    ctx: Box<WarmJobCtx>,
}

impl CpuWarmState {
    fn new(table: RouterWarmTable) -> Self {
        let n_layers = table.layers.len();
        let ne = table.n_expert;
        let nb = table.n_embd / QK8_1;
        let words_per_layer = (ne + 63) / 64;
        Self {
            table,
            gpu_res: vec![0u64; n_layers * words_per_layer],
            words_per_layer,
            x_q8: vec![BlockQ8_1::default(); MAX_WARM_TOK * nb],
            logits: vec![0.0f32; MAX_WARM_TOK * ne],
            router_done: Box::new(AtomicU32::new(0)),
            warm_eids: Box::new(core::array::from_fn(|_| AtomicU32::new(0))),
            warm_count: Box::new(AtomicU32::new(0)),
            ctx: Box::new(WarmJobCtx {
                rq_ptr: core::ptr::null(),
                rq_len: 0,
                rs_ptr: core::ptr::null(),
                rs_len: 0,
                x_q8_ptr: core::ptr::null(),
                x_q8_len: 0,
                logits_ptr: core::ptr::null_mut(),
                gpu_res_ptr: core::ptr::null(),
                gpu_res_words: 0,
                router_done: core::ptr::null(),
                warm_eids: core::ptr::null(),
                warm_count: core::ptr::null(),
                r4_store: core::ptr::null(),
                lyr: LayerMoERef {
                    gate_ptr: core::ptr::null(),
                    gate_ty: GgmlType::F32,
                    gate_mat_bytes: 0,
                    up_ptr: core::ptr::null(),
                    up_ty: GgmlType::F32,
                    up_mat_bytes: 0,
                    down_ptr: core::ptr::null(),
                    down_ty: GgmlType::F32,
                    down_mat_bytes: 0,
                    same_gu: true,
                },
                il: 0,
                d: 0,
                ff: 0,
                n_expert: 0,
                top_k: 0,
                n_tok: 0,
                max_warm: 0,
                src_is_file_mmap: false,
            }),
        }
    }

    #[inline]
    fn set_gpu_resident(&mut self, il: usize, eid: usize, resident: bool) {
        if il >= self.table.layers.len() || eid >= self.table.n_expert {
            return;
        }
        let idx = il * self.words_per_layer + (eid / 64);
        let bit = 1u64 << (eid & 63);
        if resident {
            self.gpu_res[idx] |= bit;
        } else {
            self.gpu_res[idx] &= !bit;
        }
    }
}

#[inline]
unsafe fn warm_touch_stripe(
    ptr: *const u8,
    len: usize,
    wid: usize,
    workers: usize,
    stop: &AtomicBool,
) -> bool {
    if ptr.is_null() || len == 0 || workers == 0 {
        return true;
    }
    let n_lines = (len + 63) / 64;
    let l0 = (n_lines * wid) / workers;
    let l1 = (n_lines * (wid + 1)) / workers;
    let mut off = l0 * 64;
    let end = (l1 * 64).min(len);
    let mut sink = 0u64;
    let mut step = 0usize;
    while off < end {
        if (step & 63) == 0 && stop.load(Ordering::Relaxed) {
            core::hint::black_box(sink);
            return false;
        }
        sink ^= core::ptr::read_volatile(ptr.add(off)) as u64;
        off += 64;
        step += 1;
    }
    core::hint::black_box(sink);
    true
}

fn warm_idle_worker(ctx_addr: usize, wid: usize, workers: usize, stop: &AtomicBool) {
    if workers == 0 || stop.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: WarmJobCtx and all referenced buffers stay live until Qwen4CpuPool::stop_idle() returns.
    let c = unsafe { &*(ctx_addr as *const WarmJobCtx) };
    let ne = c.n_expert;
    let e0 = (ne * wid) / workers;
    let e1 = (ne * (wid + 1)) / workers;
    if e0 < e1 {
        // SAFETY: rq/rs/x_q8/logits slices are valid and disjoint across [e0..e1) columns.
        unsafe {
            let rq = core::slice::from_raw_parts(c.rq_ptr, c.rq_len);
            let rs = core::slice::from_raw_parts(c.rs_ptr, c.rs_len);
            let x_q8 = core::slice::from_raw_parts(c.x_q8_ptr, c.x_q8_len);
            router_q4_dot_q8_1_range(
                rq,
                rs,
                x_q8,
                c.d,
                ne,
                c.n_tok,
                e0,
                e1,
                c.logits_ptr,
                stop,
            );
        }
    }
    if stop.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: router_done, warm_eids, warm_count live inside CpuWarmState for the idle duration.
    let router_done = unsafe { &*c.router_done };
    let warm_eids = unsafe { &*c.warm_eids };
    let warm_count = unsafe { &*c.warm_count };
    if router_done.fetch_add(1, Ordering::AcqRel) + 1 == workers as u32 {
        // SAFETY: All workers finished writing disjoint logits columns; gpu_res is immutable.
        let logits = unsafe { core::slice::from_raw_parts(c.logits_ptr, c.n_tok * ne) };
        let gpu_res = unsafe { core::slice::from_raw_parts(c.gpu_res_ptr, c.gpu_res_words) };
        let is_gpu = |e: usize| -> bool {
            let w = e / 64;
            w < gpu_res.len() && (gpu_res[w] & (1u64 << (e & 63))) != 0
        };
        let mut best_e = [usize::MAX; MAX_WARM_EXPERTS];
        let mut best_v = [f32::NEG_INFINITY; MAX_WARM_EXPERTS];
        let want = c.max_warm.min(MAX_WARM_EXPERTS);
        let k_lim = c.top_k.clamp(1, 16);
        let mut tok_e = [usize::MAX; 16];
        let mut tok_v = [f32::NEG_INFINITY; 16];
        for t in 0..c.n_tok {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            tok_e[..k_lim].fill(usize::MAX);
            tok_v[..k_lim].fill(f32::NEG_INFINITY);
            let row = &logits[t * ne..(t + 1) * ne];
            for (e, &v) in row.iter().enumerate() {
                if v <= tok_v[k_lim - 1] {
                    continue;
                }
                let mut pos = k_lim - 1;
                while pos > 0 && v > tok_v[pos - 1] {
                    tok_v[pos] = tok_v[pos - 1];
                    tok_e[pos] = tok_e[pos - 1];
                    pos -= 1;
                }
                tok_v[pos] = v;
                tok_e[pos] = e;
            }
            for i in 0..k_lim {
                let e = tok_e[i];
                if e == usize::MAX || is_gpu(e) {
                    continue;
                }
                let v = tok_v[i];
                if best_e[..want].contains(&e) {
                    continue;
                }
                if want > 0 && v > best_v[want - 1] {
                    let mut pos = want - 1;
                    while pos > 0 && v > best_v[pos - 1] {
                        best_v[pos] = best_v[pos - 1];
                        best_e[pos] = best_e[pos - 1];
                        pos -= 1;
                    }
                    best_v[pos] = v;
                    best_e[pos] = e;
                }
            }
        }
        let mut n_sel = 0usize;
        for &e in &best_e[..want] {
            if e != usize::MAX {
                warm_eids[n_sel].store(e as u32, Ordering::Relaxed);
                n_sel += 1;
            }
        }
        warm_count.store((n_sel as u32) + 1, Ordering::Release);
    } else {
        while warm_count.load(Ordering::Acquire) == 0 {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            core::hint::spin_loop();
        }
    }
    let n_sel = (warm_count.load(Ordering::Acquire).saturating_sub(1) as usize).min(MAX_WARM_EXPERTS);
    if n_sel == 0 {
        return;
    }
    let g_r4_bytes = r4_matrix_bytes(c.lyr.gate_ty, c.ff, c.d).unwrap_or(0);
    let u_r4_bytes = r4_matrix_bytes(c.lyr.up_ty, c.ff, c.d).unwrap_or(0);
    let d_r4_bytes = r4_matrix_bytes(c.lyr.down_ty, c.d, c.ff).unwrap_or(0);
    for slot in 0..n_sel {
        let eid = warm_eids[slot].load(Ordering::Relaxed) as usize;
        // SAFETY: r4_store (when non-null) and lyr pointers outlive the idle job.
        let r4_opt = if !c.r4_store.is_null() {
            unsafe { (*c.r4_store).get(c.il, eid) }
        } else {
            None
        };
        let (gp, gl, up, ul) = if let Some(r4) = r4_opt {
            (r4.gate, g_r4_bytes, r4.up, u_r4_bytes)
        } else if c.src_is_file_mmap {
            continue;
        } else {
            // SAFETY: eid < n_expert and mat_bytes match validated tensor spans.
            unsafe {
                (
                    c.lyr.gate_ptr.add(eid * c.lyr.gate_mat_bytes),
                    c.lyr.gate_mat_bytes,
                    c.lyr.up_ptr.add(eid * c.lyr.up_mat_bytes),
                    c.lyr.up_mat_bytes,
                )
            }
        };
        // SAFETY: pointers and lengths cover valid read-only weight memory.
        if unsafe { !warm_touch_stripe(gp, gl, wid, workers, stop) } {
            return;
        }
        // SAFETY: pointers and lengths cover valid read-only weight memory.
        if unsafe { !warm_touch_stripe(up, ul, wid, workers, stop) } {
            return;
        }
    }
    for slot in 0..n_sel {
        let eid = warm_eids[slot].load(Ordering::Relaxed) as usize;
        // SAFETY: r4_store (when non-null) and lyr pointers outlive the idle job.
        let r4_opt = if !c.r4_store.is_null() {
            unsafe { (*c.r4_store).get(c.il, eid) }
        } else {
            None
        };
        let (dp, dl) = if let Some(r4) = r4_opt {
            (r4.down, d_r4_bytes)
        } else if c.src_is_file_mmap {
            continue;
        } else {
            // SAFETY: eid < n_expert and down_mat_bytes match validated tensor span.
            unsafe { (c.lyr.down_ptr.add(eid * c.lyr.down_mat_bytes), c.lyr.down_mat_bytes) }
        };
        // SAFETY: pointers and lengths cover valid read-only weight memory.
        if unsafe { !warm_touch_stripe(dp, dl, wid, workers, stop) } {
            return;
        }
    }
}

// SAFETY: CpuWarmState owns its backing allocations and stop_idle drains all workers before any move or mutation.
unsafe impl Send for CpuWarmState {}

struct IdleStopGuard<'a>(&'a Qwen4CpuPool);

impl Drop for IdleStopGuard<'_> {
    fn drop(&mut self) {
        self.0.stop_idle();
    }
}

#[derive(Clone, Copy)]
enum ExecPool<'a> {
    Fg(&'a Qwen4CpuPool),
    Bg(&'a PoolRef),
}

impl<'a> ExecPool<'a> {
    #[inline]
    fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        match self {
            ExecPool::Fg(p) => p.parallel_for(items, ctx, func),
            ExecPool::Bg(p) => p.parallel_for_workers(items, ctx, func),
        }
    }

    #[inline]
    fn n_workers(&self) -> usize {
        match self {
            ExecPool::Fg(p) => p.n_threads().max(1),
            ExecPool::Bg(p) => p.n_threads().max(1),
        }
    }
}

#[repr(align(64))]
struct DepExpert {
    gu_left: AtomicU32,
    ready: AtomicU32,
}

impl DepExpert {
    fn new() -> Self {
        Self {
            gu_left: AtomicU32::new(0),
            ready: AtomicU32::new(0),
        }
    }
}

#[repr(align(64))]
struct DepChunk(AtomicU32);

impl DepChunk {
    fn new() -> Self {
        Self(AtomicU32::new(0))
    }
}

struct BgMoeArgs {
    moe_ptr: usize,
    il: usize,
    x_ptr: usize,
    x_len: usize,
    nt: usize,
    jobs_ptr: usize,
    jobs_len: usize,
    out_ptr: usize,
    out_len: usize,
}

pub struct OwnedCpuMoe {
    pub dispatch: CpuMoeDispatch,
    _gate: Box<[u8]>,
    _up: Box<[u8]>,
    _down: Box<[u8]>,
}

impl OwnedCpuMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn new_synthetic_layer(
        d: usize,
        ff: usize,
        n_exp: usize,
        top_k: usize,
        g_ty: GgmlType,
        g_buf: Vec<u8>,
        u_ty: GgmlType,
        u_buf: Vec<u8>,
        d_ty: GgmlType,
        d_buf: Vec<u8>,
        use_r4: bool,
    ) -> Result<Self, String> {
        if d == 0 || ff == 0 || n_exp == 0 || top_k == 0 || d % QK_K != 0 {
            return Err(format!("invalid synthetic MoE dims d={d} ff={ff} n_exp={n_exp}"));
        }
        if uses_q8_1_activation(d_ty) {
            if ff % QK8_1 != 0 {
                return Err(format!("ff={ff} not divisible by QK8_1={QK8_1} for {d_ty:?}"));
            }
            if d_ty == GgmlType::Q2_0 && ff % 64 != 0 {
                return Err(format!("ff={ff} not divisible by 64 for Q2_0"));
            }
        } else if ff % QK_K != 0 {
            return Err(format!("ff={ff} not divisible by QK_K={QK_K} for {d_ty:?}"));
        }
        let gate_rb = g_ty.nbytes(d).map_err(|e| e.to_string())?;
        let up_rb = u_ty.nbytes(d).map_err(|e| e.to_string())?;
        let down_rb = d_ty.nbytes(ff).map_err(|e| e.to_string())?;
        let gate_mat_bytes = ff.checked_mul(gate_rb).ok_or("gate_mat overflow")?;
        let up_mat_bytes = ff.checked_mul(up_rb).ok_or("up_mat overflow")?;
        let down_mat_bytes = d.checked_mul(down_rb).ok_or("down_mat overflow")?;
        let need_g = n_exp.checked_mul(gate_mat_bytes).ok_or("gate_buf overflow")?;
        let need_u = n_exp.checked_mul(up_mat_bytes).ok_or("up_buf overflow")?;
        let need_d = n_exp.checked_mul(down_mat_bytes).ok_or("down_buf overflow")?;
        if g_buf.len() < need_g || u_buf.len() < need_u || d_buf.len() < need_d {
            return Err(format!(
                "synthetic MoE buffer too small: g={}/{need_g} u={}/{need_u} d={}/{need_d}",
                g_buf.len(),
                u_buf.len(),
                d_buf.len()
            ));
        }
        let gate_box = g_buf.into_boxed_slice();
        let up_box = u_buf.into_boxed_slice();
        let down_box = d_buf.into_boxed_slice();
        let layer = LayerMoERef {
            gate_ptr: gate_box.as_ptr(),
            gate_ty: g_ty,
            gate_mat_bytes,
            up_ptr: up_box.as_ptr(),
            up_ty: u_ty,
            up_mat_bytes,
            down_ptr: down_box.as_ptr(),
            down_ty: d_ty,
            down_mat_bytes,
            same_gu: g_ty == u_ty,
        };
        let r4_store = if use_r4 && layer.supports_r4() {
            let mut st = R4ExpertStore::new(1, n_exp, d, ff, usize::MAX);
            let descs = [layer.as_raw_desc()];
            // SAFETY: gate_box/up_box/down_box stay boxed at fixed addresses for OwnedCpuMoe's lifetime.
            unsafe { st.repack_all_eager(&descs, None) };
            Some(Arc::new(st))
        } else {
            None
        };
        let dispatch = CpuMoeDispatch::from_parts(
            vec![layer],
            d,
            ff,
            top_k,
            n_exp,
            use_r4,
            false,
            r4_store,
            8,
            None,
        );
        Ok(Self {
            dispatch,
            _gate: gate_box,
            _up: up_box,
            _down: down_box,
        })
    }
}

pub struct CpuMoeDispatch {
    pub layers: Vec<LayerMoERef>,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    pub n_expert: usize,
    use_r4: bool,
    src_is_file_mmap: bool,
    r4_store: Option<Arc<R4ExpertStore>>,
    q8k_x: Vec<BlockQ8K>,
    q8k_packed: Vec<BlockQ8K>,
    q8k_mid: Vec<BlockQ8K>,
    q8_1_mid: Vec<BlockQ8_1>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    dep_experts: Vec<DepExpert>,
    dep_chunks: Vec<DepChunk>,
    dag_s1: Vec<(u32, u32, u32)>,
    dag_s2: Vec<(u32, u32, u32)>,
    m1_jobs: Vec<(usize, f32)>,
    r4_scratch: Vec<Option<R4ExpertPtrs>>,
    sorted_jobs: Vec<(usize, usize, f32)>,
    expert_jobs: Vec<ExpertJob>,
    tok_list: Vec<usize>,
    wt_list: Vec<f32>,
    tok_counts: Vec<u32>,
    tok_offsets: Vec<u32>,
    cur_off: Vec<u32>,
    tok_slots: Vec<(u32, f32)>,
    bg_args: Box<BgMoeArgs>,
    bg_in_flight: bool,
    warm: Option<CpuWarmState>,
}

impl CpuMoeDispatch {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        layers: Vec<LayerMoERef>,
        n_embd: usize,
        n_ff_exp: usize,
        top_k: usize,
        n_expert: usize,
        use_r4: bool,
        src_is_file_mmap: bool,
        r4_store: Option<Arc<R4ExpertStore>>,
        max_batch: usize,
        warm: Option<CpuWarmState>,
    ) -> Self {
        let nb_x = n_embd / QK_K;
        let nb_ff_k = n_ff_exp / QK_K;
        let nb_ff_1 = n_ff_exp / QK8_1;
        let max_slots = max_batch.max(1) * top_k.max(1);
        Self {
            layers,
            n_embd,
            n_ff_exp,
            top_k,
            n_expert,
            use_r4,
            src_is_file_mmap,
            r4_store,
            q8k_x: vec![BlockQ8K::default(); max_batch.max(1) * nb_x],
            q8k_packed: vec![BlockQ8K::default(); max_slots * nb_x],
            q8k_mid: vec![BlockQ8K::default(); max_slots * nb_ff_k.max(1)],
            q8_1_mid: vec![BlockQ8_1::default(); max_slots * nb_ff_1.max(1)],
            gate_buf: vec![0.0; max_slots * n_ff_exp],
            up_buf: vec![0.0; max_slots * n_ff_exp],
            down_buf: vec![0.0; max_slots * n_embd],
            dep_experts: (0..top_k.max(16)).map(|_| DepExpert::new()).collect(),
            dep_chunks: (0..((n_embd + 127) / 128).max(64))
                .map(|_| DepChunk::new())
                .collect(),
            dag_s1: Vec::with_capacity(64),
            dag_s2: Vec::with_capacity(64),
            m1_jobs: Vec::with_capacity(top_k.max(16)),
            r4_scratch: Vec::with_capacity(max_slots.max(64)),
            sorted_jobs: Vec::with_capacity(max_slots),
            expert_jobs: Vec::with_capacity(max_slots),
            tok_list: Vec::with_capacity(max_slots),
            wt_list: Vec::with_capacity(max_slots),
            tok_counts: Vec::with_capacity(max_batch.max(1)),
            tok_offsets: Vec::with_capacity(max_batch.max(1) + 1),
            cur_off: Vec::with_capacity(max_batch.max(1)),
            tok_slots: Vec::with_capacity(max_slots),
            bg_args: Box::new(BgMoeArgs {
                moe_ptr: 0,
                il: 0,
                x_ptr: 0,
                x_len: 0,
                nt: 0,
                jobs_ptr: 0,
                jobs_len: 0,
                out_ptr: 0,
                out_len: 0,
            }),
            bg_in_flight: false,
            warm,
        }
    }

    pub fn from_gguf(
        m: &GgufModel,
        cfg: &Qwen4Config,
        rt: &Qwen4RuntimeConfig,
        max_batch: usize,
    ) -> io::Result<Self> {
        let mut layers = Vec::with_capacity(cfg.n_layer_all);
        for il in 0..cfg.n_layer_all {
            let get_exp = |kind: &str| -> io::Result<(*const u8, GgmlType, usize)> {
                let name = format!("blk.{il}.ffn_{kind}_exps.weight");
                let info = m.tensor_info(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("missing {name}"))
                })?;
                if !expert_quant_support(info.ggml_type).cpu_raw {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("{name} uses unsupported quant {:?}", info.ggml_type),
                    ));
                }
                let bytes = m.tensor_bytes(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("bad bytes {name}"))
                })?;
                let per_exp = bytes.len() / cfg.n_expert;
                Ok((bytes.as_ptr(), info.ggml_type, per_exp))
            };
            let (gate_ptr, gate_ty, gate_mat_bytes) = get_exp("gate")?;
            let (up_ptr, up_ty, up_mat_bytes) = get_exp("up")?;
            let (down_ptr, down_ty, down_mat_bytes) = get_exp("down")?;
            layers.push(LayerMoERef {
                gate_ptr,
                gate_ty,
                gate_mat_bytes,
                up_ptr,
                up_ty,
                up_mat_bytes,
                down_ptr,
                down_ty,
                down_mat_bytes,
                same_gu: gate_ty == up_ty,
            });
        }

        let r4_max_bytes = rt.r4_max_mib.saturating_mul(1024 * 1024);
        let r4_store = if rt.cpu_r4 {
            Some(Arc::new(R4ExpertStore::new(
                cfg.n_layer_all,
                cfg.n_expert,
                cfg.n_embd,
                cfg.n_ff_exp,
                r4_max_bytes,
            )))
        } else {
            None
        };

        let warm = if cpu_warm_enabled_from_env() {
            RouterWarmTable::from_gguf(m, cfg).map(CpuWarmState::new)
        } else {
            None
        };

        Ok(Self::from_parts(
            layers,
            cfg.n_embd,
            cfg.n_ff_exp,
            cfg.n_expert_used,
            cfg.n_expert,
            rt.cpu_r4,
            true,
            r4_store,
            max_batch,
            warm,
        ))
    }

    pub fn sync_warm_residency<F: FnMut(usize, usize) -> bool>(&mut self, mut is_gpu_resident: F) {
        let Some(warm) = self.warm.as_mut() else {
            return;
        };
        let n_layers = self.layers.len().min(warm.table.layers.len());
        let ne = self.n_expert.min(warm.table.n_expert);
        for il in 0..n_layers {
            for eid in 0..ne {
                let res = is_gpu_resident(il, eid);
                warm.set_gpu_resident(il, eid, res);
            }
        }
    }

    pub fn prewarm_r4_zone_a(&mut self, pool: &Qwen4CpuPool) -> R4StoreStats {
        let descs: Vec<RawLayerDesc> = self.layers.iter().map(LayerMoERef::as_raw_desc).collect();
        if let Some(arc_store) = self.r4_store.as_mut() {
            if let Some(store) = Arc::get_mut(arc_store) {
                if self.src_is_file_mmap {
                    // SAFETY: LayerMoERef pointers come from a read-only file-backed GGUF mmap.
                    unsafe { store.repack_all_eager_file_backed(&descs, Some(pool)) };
                } else {
                    // SAFETY: LayerMoERef pointers remain valid for the lifetime of CpuMoeDispatch.
                    unsafe { store.repack_all_eager(&descs, Some(pool)) };
                }
            }
            arc_store.stats()
        } else {
            R4StoreStats::default()
        }
    }

    pub fn r4_stats(&self) -> R4StoreStats {
        self.r4_store
            .as_deref()
            .map(R4ExpertStore::stats)
            .unwrap_or_default()
    }

    pub fn r4_store(&self) -> Option<Arc<R4ExpertStore>> {
        if !self.use_r4 {
            return None;
        }
        self.r4_store.as_ref().map(Arc::clone)
    }

    pub fn register_r4_cuda_host(&self, ctx: &CudaContext) -> Result<bool, String> {
        if !self.use_r4 {
            return Ok(false);
        }
        match self.r4_store.as_deref() {
            Some(store) => store.register_cuda_host(ctx),
            None => Ok(false),
        }
    }

    pub fn unrepack_expert_to_raw(
        &self,
        il: usize,
        e: usize,
        dst_g: &mut [u8],
        dst_u: &mut [u8],
        dst_d: &mut [u8],
    ) -> bool {
        if !self.use_r4 {
            return false;
        }
        self.r4_store
            .as_deref()
            .map(|st| st.unrepack_expert_to_raw(il, e, dst_g, dst_u, dst_d))
            .unwrap_or(false)
    }

    #[inline]
    fn layer_r4_ptrs(&self, il: usize, eid: usize) -> Option<R4ExpertPtrs> {
        if !self.use_r4 {
            return None;
        }
        self.r4_store.as_ref()?.get(il, eid)
    }

    pub fn eval_layer_decode(
        &mut self,
        pool: &Qwen4CpuPool,
        il: usize,
        x: &[f32],
        jobs: &[(usize, f32)],
        out: &mut [f32],
    ) {
        self.eval_layer_decode_exec(ExecPool::Fg(pool), il, x, jobs, out);
    }

    fn eval_layer_decode_exec(
        &mut self,
        pool: ExecPool<'_>,
        il: usize,
        x: &[f32],
        jobs: &[(usize, f32)],
        out: &mut [f32],
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        assert_eq!(x.len(), d);
        assert_eq!(out.len(), d);
        if jobs.is_empty() {
            out.fill(0.0);
            return;
        }
        let lyr = self.layers[il];
        let nb_x = d / QK_K;
        let k_act = jobs.len();
        if self.q8k_x.len() < nb_x {
            self.q8k_x.resize(nb_x, BlockQ8K::default());
        }
        quantize_row_q8_k(x, &mut self.q8k_x[..nb_x]);

        let down_q8_1 = uses_q8_1_activation(lyr.down_ty);
        let nb_ff_1 = ff / QK8_1;
        let nb_ff_k = ff / QK_K;
        if self.gate_buf.len() < k_act * ff {
            self.gate_buf.resize(k_act * ff, 0.0);
        }
        if down_q8_1 {
            if self.q8_1_mid.len() < k_act * nb_ff_1 {
                self.q8_1_mid.resize(k_act * nb_ff_1, BlockQ8_1::default());
            }
        } else if self.q8k_mid.len() < k_act * nb_ff_k {
            self.q8k_mid.resize(k_act * nb_ff_k, BlockQ8K::default());
        }

        self.r4_scratch.clear();
        for &(eid, _) in jobs {
            self.r4_scratch.push(self.layer_r4_ptrs(il, eid));
        }

        let n_workers = pool.n_workers();
        let target_phase_tasks = if n_workers <= 1 { k_act } else { 3 * n_workers };
        let dep_k_gu = ((target_phase_tasks + k_act - 1) / k_act).max(1);
        let dep_k_dn = ((target_phase_tasks + k_act - 1) / k_act).max(1);
        let s1_plan = DownRowPlan::with_chunks(ff, dep_k_gu);
        let plan = DownRowPlan::with_chunks(d, dep_k_dn);
        let s1_chunks_per_exp = s1_plan.n_chunks;
        let s1_total = k_act * s1_chunks_per_exp;
        const U_STACK_CAP: usize = 256;
        if s1_plan.max_chunk_rows() > U_STACK_CAP && self.up_buf.len() < k_act * ff {
            self.up_buf.resize(k_act * ff, 0.0);
        }

        if k_act > 1 && self.down_buf.len() < k_act * d {
            self.down_buf.resize(k_act * d, 0.0);
        }
        if self.dep_experts.len() < k_act {
            self.dep_experts.resize_with(k_act, DepExpert::new);
        }
        if self.dep_chunks.len() < plan.n_chunks {
            self.dep_chunks.resize_with(plan.n_chunks, DepChunk::new);
        }
        for ji in 0..k_act {
            self.dep_experts[ji]
                .gu_left
                .store(s1_chunks_per_exp as u32, Ordering::Relaxed);
            self.dep_experts[ji].ready.store(0, Ordering::Relaxed);
        }
        if k_act > 1 {
            for ci in 0..plan.n_chunks {
                self.dep_chunks[ci].0.store(k_act as u32, Ordering::Relaxed);
            }
        }
        let s2_total = k_act * plan.n_chunks;
        let total_tasks = s1_total + s2_total;

        struct DecodeDagCtx<'a> {
            lyr: LayerMoERef,
            d: usize,
            ff: usize,
            k_act: usize,
            jobs: &'a [(usize, f32)],
            r4_ptrs: &'a [Option<R4ExpertPtrs>],
            q8k_x: &'a [BlockQ8K],
            down_q8_1: bool,
            nb_ff_1: usize,
            nb_ff_k: usize,
            s1_plan: DownRowPlan,
            s1_chunks_per_exp: usize,
            s1_total: usize,
            gate_ptr: usize,
            up_ptr: usize,
            q8_1_mid_ptr: usize,
            q8k_mid_ptr: usize,
            down_buf_ptr: usize,
            dep_experts: &'a [DepExpert],
            dep_chunks: &'a [DepChunk],
            plan: DownRowPlan,
            out_ptr: usize,
        }

        let ctx = DecodeDagCtx {
            lyr,
            d,
            ff,
            k_act,
            jobs,
            r4_ptrs: &self.r4_scratch,
            q8k_x: &self.q8k_x[..nb_x],
            down_q8_1,
            nb_ff_1,
            nb_ff_k,
            s1_plan,
            s1_chunks_per_exp,
            s1_total,
            gate_ptr: self.gate_buf.as_mut_ptr() as usize,
            up_ptr: self.up_buf.as_mut_ptr() as usize,
            q8_1_mid_ptr: self.q8_1_mid.as_mut_ptr() as usize,
            q8k_mid_ptr: self.q8k_mid.as_mut_ptr() as usize,
            down_buf_ptr: self.down_buf.as_mut_ptr() as usize,
            dep_experts: &self.dep_experts[..k_act],
            dep_chunks: &self.dep_chunks[..plan.n_chunks],
            plan,
            out_ptr: out.as_mut_ptr() as usize,
        };

        pool.parallel_for(total_tasks, &ctx, |c, idx| {
            if idx < c.s1_total {
                let ji = idx / c.s1_chunks_per_exp;
                let ci = idx % c.s1_chunks_per_exp;
                let (eid, _) = c.jobs[ji];
                let (r0, r1) = c.s1_plan.range(ci);
                let len = r1 - r0;
                if len > 0 {
                    // SAFETY: (ji, r0..r1) ranges are strictly disjoint across work items.
                    let g_out = unsafe {
                        core::slice::from_raw_parts_mut(
                            (c.gate_ptr as *mut f32).add(ji * c.ff + r0),
                            len,
                        )
                    };
                    let mut u_loc = [0.0f32; U_STACK_CAP];
                    let u_out: &mut [f32] = if len <= U_STACK_CAP {
                        &mut u_loc[..len]
                    } else {
                        // SAFETY: (ji, r0..r1) ranges are strictly disjoint across work items.
                        unsafe {
                            core::slice::from_raw_parts_mut(
                                (c.up_ptr as *mut f32).add(ji * c.ff + r0),
                                len,
                            )
                        }
                    };
                    if let Some(r4) = c.r4_ptrs[ji] {
                        matmul_q8k_r4_m1_slice(c.lyr.gate_ty, r4.gate, c.d, r0, r1, c.q8k_x, g_out);
                        matmul_q8k_r4_m1_slice(c.lyr.up_ty, r4.up, c.d, r0, r1, c.q8k_x, u_out);
                    } else {
                        // SAFETY: eid < n_expert and gate_mat_bytes matches validated tensor size.
                        let g_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.gate_ptr.add(eid * c.lyr.gate_mat_bytes),
                                c.lyr.gate_mat_bytes,
                            )
                        };
                        // SAFETY: eid < n_expert and up_mat_bytes matches validated tensor size.
                        let u_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.up_ptr.add(eid * c.lyr.up_mat_bytes),
                                c.lyr.up_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_m1_slice(c.lyr.gate_ty, g_raw, c.d, r0, r1, c.q8k_x, g_out);
                        matmul_q8k_raw_m1_slice(c.lyr.up_ty, u_raw, c.d, r0, r1, c.q8k_x, u_out);
                    }
                    swiglu_inplace(g_out, u_out);
                }
                if c.dep_experts[ji].gu_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    // SAFETY: All Stage-1 chunks for expert ji completed before fetch_sub reached 0.
                    let mid = unsafe {
                        core::slice::from_raw_parts((c.gate_ptr as *const f32).add(ji * c.ff), c.ff)
                    };
                    if c.down_q8_1 {
                        // SAFETY: Each ji owns disjoint BlockQ8_1 slice inside q8_1_mid.
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (c.q8_1_mid_ptr as *mut BlockQ8_1).add(ji * c.nb_ff_1),
                                c.nb_ff_1,
                            )
                        };
                        quantize_row_q8_1(mid, dst);
                    } else {
                        // SAFETY: Each ji owns disjoint BlockQ8K slice inside q8k_mid.
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (c.q8k_mid_ptr as *mut BlockQ8K).add(ji * c.nb_ff_k),
                                c.nb_ff_k,
                            )
                        };
                        quantize_row_q8_k(mid, dst);
                    }
                    c.dep_experts[ji].ready.store(1, Ordering::Release);
                }
                return;
            }

            let d_idx = idx - c.s1_total;
            let ji = d_idx / c.plan.n_chunks;
            let ci = d_idx % c.plan.n_chunks;
            let (r0, r1) = c.plan.range(ci);
            let len = r1 - r0;
            if len == 0 {
                return;
            }
            let (eid, w) = c.jobs[ji];
            // SAFETY: down_chunk_byte_span stays strictly within validated R4/raw down weight matrix.
            unsafe {
                let (pf_ptr, pf_len) =
                    down_chunk_byte_span(&c.lyr, c.r4_ptrs[ji], eid, c.ff, r0, r1);
                prefetch_until_ready(&c.dep_experts[ji].ready, pf_ptr, pf_len);
            }
            let dn_dst: &mut [f32] = if c.k_act == 1 {
                // SAFETY: Each chunk ci owns disjoint rows r0..r1 inside out.
                unsafe { core::slice::from_raw_parts_mut((c.out_ptr as *mut f32).add(r0), len) }
            } else {
                // SAFETY: (ji, r0..r1) maps to strictly disjoint rows inside down_buf.
                unsafe {
                    core::slice::from_raw_parts_mut(
                        (c.down_buf_ptr as *mut f32).add(ji * c.d + r0),
                        len,
                    )
                }
            };
            if c.down_q8_1 {
                // SAFETY: dep_experts[ji].ready Acquire load synchronizes with Stage-1 q8_1_mid writes.
                let y = unsafe {
                    core::slice::from_raw_parts(
                        (c.q8_1_mid_ptr as *const BlockQ8_1).add(ji * c.nb_ff_1),
                        c.nb_ff_1,
                    )
                };
                if let Some(r4) = c.r4_ptrs[ji] {
                    matmul_q8_1_r4_m1_slice(c.lyr.down_ty, r4.down, c.ff, r0, r1, y, dn_dst);
                } else {
                    // SAFETY: eid < n_expert and down_mat_bytes matches validated tensor size.
                    let d_raw = unsafe {
                        core::slice::from_raw_parts(
                            c.lyr.down_ptr.add(eid * c.lyr.down_mat_bytes),
                            c.lyr.down_mat_bytes,
                        )
                    };
                    matmul_q8_1_raw_m1_slice(c.lyr.down_ty, d_raw, c.ff, r0, r1, y, dn_dst);
                }
            } else {
                // SAFETY: dep_experts[ji].ready Acquire load synchronizes with Stage-1 q8k_mid writes.
                let y = unsafe {
                    core::slice::from_raw_parts(
                        (c.q8k_mid_ptr as *const BlockQ8K).add(ji * c.nb_ff_k),
                        c.nb_ff_k,
                    )
                };
                if let Some(r4) = c.r4_ptrs[ji] {
                    matmul_q8k_r4_m1_slice(c.lyr.down_ty, r4.down, c.ff, r0, r1, y, dn_dst);
                } else {
                    // SAFETY: eid < n_expert and down_mat_bytes matches validated tensor size.
                    let d_raw = unsafe {
                        core::slice::from_raw_parts(
                            c.lyr.down_ptr.add(eid * c.lyr.down_mat_bytes),
                            c.lyr.down_mat_bytes,
                        )
                    };
                    matmul_q8k_raw_m1_slice(c.lyr.down_ty, d_raw, c.ff, r0, r1, y, dn_dst);
                }
            }
            if c.k_act == 1 {
                scale_inplace_f32(dn_dst, w);
            } else if c.dep_chunks[ci].0.fetch_sub(1, Ordering::AcqRel) == 1 {
                // SAFETY: All k_act experts finished chunk ci before fetch_sub reached 0.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((c.out_ptr as *mut f32).add(r0), len)
                };
                for (ji2, &(_, w2)) in c.jobs.iter().enumerate() {
                    // SAFETY: down_buf[ji2 * d + r0..r1] is fully written and immutable now.
                    let src = unsafe {
                        core::slice::from_raw_parts(
                            (c.down_buf_ptr as *const f32).add(ji2 * c.d + r0),
                            len,
                        )
                    };
                    if ji2 == 0 {
                        scale_copy_f32(dst, src, w2);
                    } else {
                        fmadd_scaled_f32(dst, src, w2);
                    }
                }
            }
        });
    }

    pub fn eval_layer_batch(
        &mut self,
        pool: &Qwen4CpuPool,
        il: usize,
        x_batch: &[f32],
        nt: usize,
        jobs: &[(usize, usize, f32)],
        out_batch: &mut [f32],
    ) {
        self.eval_layer_batch_exec(ExecPool::Fg(pool), il, x_batch, nt, jobs, out_batch);
    }

    fn eval_layer_batch_exec(
        &mut self,
        pool: ExecPool<'_>,
        il: usize,
        x_batch: &[f32],
        nt: usize,
        jobs: &[(usize, usize, f32)],
        out_batch: &mut [f32],
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        assert_eq!(x_batch.len(), nt * d);
        assert_eq!(out_batch.len(), nt * d);
        if nt == 0 || jobs.is_empty() {
            out_batch.fill(0.0);
            return;
        }
        if nt == 1 {
            self.m1_jobs.clear();
            for &(t, eid, w) in jobs {
                debug_assert_eq!(t, 0);
                self.m1_jobs.push((eid, w));
            }
            let m1_ptr = self.m1_jobs.as_ptr();
            let m1_len = self.m1_jobs.len();
            // SAFETY: eval_layer_decode_exec does not touch self.m1_jobs.
            let m1_slice = unsafe { core::slice::from_raw_parts(m1_ptr, m1_len) };
            self.eval_layer_decode_exec(pool, il, x_batch, m1_slice, out_batch);
            return;
        }

        let lyr = self.layers[il];
        let nb_x = d / QK_K;
        let nb_ff_1 = ff / QK8_1;
        let nb_ff_k = ff / QK_K;
        let down_q8_1 = uses_q8_1_activation(lyr.down_ty);

        if self.q8k_x.len() < nt * nb_x {
            self.q8k_x.resize(nt * nb_x, BlockQ8K::default());
        }
        struct QxCtx<'a> {
            x: &'a [f32],
            q_ptr: usize,
            d: usize,
            nb_x: usize,
        }
        let qx = QxCtx {
            x: x_batch,
            q_ptr: self.q8k_x.as_mut_ptr() as usize,
            d,
            nb_x,
        };
        pool.parallel_for(nt, &qx, |c, t| {
            // SAFETY: Each token t owns disjoint slice t*nb_x..(t+1)*nb_x in q8k_x.
            let dst = unsafe {
                core::slice::from_raw_parts_mut((c.q_ptr as *mut BlockQ8K).add(t * c.nb_x), c.nb_x)
            };
            quantize_row_q8_k(&c.x[t * c.d..(t + 1) * c.d], dst);
        });

        self.sorted_jobs.clear();
        self.sorted_jobs.extend_from_slice(jobs);
        self.sorted_jobs.sort_unstable_by_key(|&(t, eid, _)| (eid, t));

        self.expert_jobs.clear();
        self.tok_list.clear();
        self.wt_list.clear();
        const MAX_JOB_TOKENS: usize = 64;
        let mut i = 0usize;
        while i < self.sorted_jobs.len() {
            let eid = self.sorted_jobs[i].1;
            let mut j = i + 1;
            while j < self.sorted_jobs.len() && self.sorted_jobs[j].1 == eid {
                j += 1;
            }
            let mut k = i;
            while k < j {
                let take = (j - k).min(MAX_JOB_TOKENS);
                let tok_start = self.tok_list.len();
                for &(t, _, w) in &self.sorted_jobs[k..k + take] {
                    self.tok_list.push(t);
                    self.wt_list.push(w);
                }
                self.expert_jobs.push(ExpertJob {
                    eid,
                    tok_start,
                    tok_len: take,
                });
                k += take;
            }
            i = j;
        }
        self.expert_jobs
            .sort_unstable_by(|a, b| b.tok_len.cmp(&a.tok_len).then_with(|| a.eid.cmp(&b.eid)));

        let total_slots = self.tok_list.len();
        if self.down_buf.len() < total_slots * d {
            self.down_buf.resize(total_slots * d, 0.0);
        }

        self.r4_scratch.clear();
        for job in &self.expert_jobs {
            self.r4_scratch.push(self.layer_r4_ptrs(il, job.eid));
        }

        let n_workers = pool.n_workers();
        let n_exp_jobs = self.expert_jobs.len();
        let max_m = self.expert_jobs.first().map_or(0, |j| j.tok_len);
        if n_workers > 1 && n_exp_jobs < 3 * n_workers && max_m <= MAX_PACKED_M {
            if self.q8k_packed.len() < total_slots * nb_x {
                self.q8k_packed.resize(total_slots * nb_x, BlockQ8K::default());
            }
            for (slot, &t) in self.tok_list.iter().enumerate() {
                self.q8k_packed[slot * nb_x..(slot + 1) * nb_x]
                    .copy_from_slice(&self.q8k_x[t * nb_x..(t + 1) * nb_x]);
            }
            let fused_q8_1 = down_q8_1 && (ff % QK8_1 == 0);
            if !fused_q8_1 && self.gate_buf.len() < total_slots * ff {
                self.gate_buf.resize(total_slots * ff, 0.0);
            }
            if down_q8_1 {
                if self.q8_1_mid.len() < total_slots * nb_ff_1 {
                    self.q8_1_mid
                        .resize(total_slots * nb_ff_1, BlockQ8_1::default());
                }
            } else if self.q8k_mid.len() < total_slots * nb_ff_k {
                self.q8k_mid
                    .resize(total_slots * nb_ff_k, BlockQ8K::default());
            }
            if self.dep_experts.len() < n_exp_jobs {
                self.dep_experts.resize_with(n_exp_jobs, DepExpert::new);
            }
            let target_tasks = 3 * n_workers;
            let sum_w: usize = self.expert_jobs.iter().map(|j| 1 + j.tok_len).sum();
            self.dag_s1.clear();
            self.dag_s2.clear();
            for (ji, job) in self.expert_jobs.iter().enumerate() {
                let w_j = 1 + job.tok_len;
                let want = ((target_tasks * w_j + sum_w - 1) / sum_w).max(1);
                let p1 = if fused_q8_1 {
                    DownRowPlan::with_unit_chunks(ff, QK8_1, want)
                } else {
                    DownRowPlan::with_chunks(ff, want)
                };
                self.dep_experts[ji]
                    .gu_left
                    .store(p1.n_chunks as u32, Ordering::Relaxed);
                self.dep_experts[ji].ready.store(0, Ordering::Relaxed);
                for ci in 0..p1.n_chunks {
                    let (r0, r1) = p1.range(ci);
                    self.dag_s1.push((ji as u32, r0 as u32, r1 as u32));
                }
                let p2 = DownRowPlan::with_chunks(d, want);
                for ci in 0..p2.n_chunks {
                    let (r0, r1) = p2.range(ci);
                    self.dag_s2.push((ji as u32, r0 as u32, r1 as u32));
                }
            }
            let s1_total = self.dag_s1.len();
            let total_dag_tasks = s1_total + self.dag_s2.len();

            struct VerifyDagCtx<'a> {
                lyr: LayerMoERef,
                d: usize,
                ff: usize,
                nb_x: usize,
                nb_ff_1: usize,
                nb_ff_k: usize,
                down_q8_1: bool,
                fused_q8_1: bool,
                jobs: &'a [ExpertJob],
                job_r4: &'a [Option<R4ExpertPtrs>],
                q8k_packed: &'a [BlockQ8K],
                dag_s1: &'a [(u32, u32, u32)],
                dag_s2: &'a [(u32, u32, u32)],
                s1_total: usize,
                gate_ptr: usize,
                q8_1_mid_ptr: usize,
                q8k_mid_ptr: usize,
                down_ptr: usize,
                dep_experts: &'a [DepExpert],
            }
            let vctx = VerifyDagCtx {
                lyr,
                d,
                ff,
                nb_x,
                nb_ff_1,
                nb_ff_k,
                down_q8_1,
                fused_q8_1,
                jobs: &self.expert_jobs,
                job_r4: &self.r4_scratch,
                q8k_packed: &self.q8k_packed,
                dag_s1: &self.dag_s1,
                dag_s2: &self.dag_s2,
                s1_total,
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                q8_1_mid_ptr: self.q8_1_mid.as_mut_ptr() as usize,
                q8k_mid_ptr: self.q8k_mid.as_mut_ptr() as usize,
                down_ptr: self.down_buf.as_mut_ptr() as usize,
                dep_experts: &self.dep_experts[..n_exp_jobs],
            };
            pool.parallel_for(total_dag_tasks, &vctx, |c, idx| {
                if idx < c.s1_total {
                    let (ji_u, r0_u, r1_u) = c.dag_s1[idx];
                    let ji = ji_u as usize;
                    let r0 = r0_u as usize;
                    let r1 = r1_u as usize;
                    let job = c.jobs[ji];
                    let m = job.tok_len;
                    let r4_opt = c.job_r4[ji];
                    let qx_ptr = c.q8k_packed[job.tok_start * c.nb_x..].as_ptr();
                    if c.fused_q8_1 {
                        const DAG_STRIP: usize = 4 * QK8_1;
                        let mut g_loc = [0.0f32; MAX_PACKED_M * DAG_STRIP];
                        let mut u_loc = [0.0f32; MAX_PACKED_M * DAG_STRIP];
                        let mut rb = r0;
                        while rb < r1 {
                            let re = (rb + DAG_STRIP).min(r1);
                            let len = re - rb;
                            if let Some(r4) = r4_opt {
                                matmul_q8k_r4_packed_ptr(
                                    c.lyr.gate_ty,
                                    r4.gate,
                                    c.d,
                                    rb,
                                    re,
                                    qx_ptr,
                                    m,
                                    g_loc.as_mut_ptr(),
                                    len,
                                );
                                matmul_q8k_r4_packed_ptr(
                                    c.lyr.up_ty,
                                    r4.up,
                                    c.d,
                                    rb,
                                    re,
                                    qx_ptr,
                                    m,
                                    u_loc.as_mut_ptr(),
                                    len,
                                );
                            } else {
                                // SAFETY: job.eid < n_expert and gate_mat_bytes matches validated tensor size.
                                let g_raw = unsafe {
                                    core::slice::from_raw_parts(
                                        c.lyr.gate_ptr.add(job.eid * c.lyr.gate_mat_bytes),
                                        c.lyr.gate_mat_bytes,
                                    )
                                };
                                // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                                let u_raw = unsafe {
                                    core::slice::from_raw_parts(
                                        c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                        c.lyr.up_mat_bytes,
                                    )
                                };
                                matmul_q8k_raw_packed_ptr(
                                    c.lyr.gate_ty,
                                    g_raw,
                                    c.d,
                                    rb,
                                    re,
                                    qx_ptr,
                                    m,
                                    g_loc.as_mut_ptr(),
                                    len,
                                );
                                matmul_q8k_raw_packed_ptr(
                                    c.lyr.up_ty,
                                    u_raw,
                                    c.d,
                                    rb,
                                    re,
                                    qx_ptr,
                                    m,
                                    u_loc.as_mut_ptr(),
                                    len,
                                );
                            }
                            swiglu_inplace(&mut g_loc[..m * len], &u_loc[..m * len]);
                            let blk0 = rb / QK8_1;
                            let n_blks = len / QK8_1;
                            for li in 0..m {
                                // SAFETY: (tok_start+li, blk0..blk0+n_blks) owns disjoint BlockQ8_1 entries across tasks.
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        (c.q8_1_mid_ptr as *mut BlockQ8_1)
                                            .add((job.tok_start + li) * c.nb_ff_1 + blk0),
                                        n_blks,
                                    )
                                };
                                quantize_row_q8_1(&g_loc[li * len..(li + 1) * len], dst);
                            }
                            rb = re;
                        }
                        if c.dep_experts[ji].gu_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                            c.dep_experts[ji].ready.store(1, Ordering::Release);
                        }
                        return;
                    }
                    const STRIP: usize = 64;
                    let mut u_loc = [0.0f32; MAX_PACKED_M * STRIP];
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + STRIP).min(r1);
                        let len = re - rb;
                        // SAFETY: (job.tok_start..+m, rb..re) rows are disjoint across Stage-1 tasks.
                        let g_ptr = unsafe {
                            (c.gate_ptr as *mut f32).add(job.tok_start * c.ff + rb)
                        };
                        if let Some(r4) = r4_opt {
                            matmul_q8k_r4_packed_ptr(
                                c.lyr.gate_ty,
                                r4.gate,
                                c.d,
                                rb,
                                re,
                                qx_ptr,
                                m,
                                g_ptr,
                                c.ff,
                            );
                            matmul_q8k_r4_packed_ptr(
                                c.lyr.up_ty,
                                r4.up,
                                c.d,
                                rb,
                                re,
                                qx_ptr,
                                m,
                                u_loc.as_mut_ptr(),
                                len,
                            );
                        } else {
                            // SAFETY: job.eid < n_expert and gate_mat_bytes matches validated tensor size.
                            let g_raw = unsafe {
                                core::slice::from_raw_parts(
                                    c.lyr.gate_ptr.add(job.eid * c.lyr.gate_mat_bytes),
                                    c.lyr.gate_mat_bytes,
                                )
                            };
                            // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                            let u_raw = unsafe {
                                core::slice::from_raw_parts(
                                    c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                    c.lyr.up_mat_bytes,
                                )
                            };
                            matmul_q8k_raw_packed_ptr(
                                c.lyr.gate_ty,
                                g_raw,
                                c.d,
                                rb,
                                re,
                                qx_ptr,
                                m,
                                g_ptr,
                                c.ff,
                            );
                            matmul_q8k_raw_packed_ptr(
                                c.lyr.up_ty,
                                u_raw,
                                c.d,
                                rb,
                                re,
                                qx_ptr,
                                m,
                                u_loc.as_mut_ptr(),
                                len,
                            );
                        }
                        for li in 0..m {
                            // SAFETY: (tok_start+li, rb..re) is uniquely owned by this task.
                            let g_sl = unsafe {
                                core::slice::from_raw_parts_mut(g_ptr.add(li * c.ff), len)
                            };
                            swiglu_inplace(g_sl, &u_loc[li * len..(li + 1) * len]);
                        }
                        rb = re;
                    }
                    if c.dep_experts[ji].gu_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                        for li in 0..m {
                            // SAFETY: All Stage-1 chunks for expert ji completed before fetch_sub reached 0.
                            let mid = unsafe {
                                core::slice::from_raw_parts(
                                    (c.gate_ptr as *const f32).add((job.tok_start + li) * c.ff),
                                    c.ff,
                                )
                            };
                            if c.down_q8_1 {
                                // SAFETY: Each slot owns disjoint BlockQ8_1 slice in q8_1_mid.
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        (c.q8_1_mid_ptr as *mut BlockQ8_1)
                                            .add((job.tok_start + li) * c.nb_ff_1),
                                        c.nb_ff_1,
                                    )
                                };
                                quantize_row_q8_1(mid, dst);
                            } else {
                                // SAFETY: Each slot owns disjoint BlockQ8K slice in q8k_mid.
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        (c.q8k_mid_ptr as *mut BlockQ8K)
                                            .add((job.tok_start + li) * c.nb_ff_k),
                                        c.nb_ff_k,
                                    )
                                };
                                quantize_row_q8_k(mid, dst);
                            }
                        }
                        c.dep_experts[ji].ready.store(1, Ordering::Release);
                    }
                    return;
                }

                let (ji_u, r0_u, r1_u) = c.dag_s2[idx - c.s1_total];
                let ji = ji_u as usize;
                let r0 = r0_u as usize;
                let r1 = r1_u as usize;
                let job = c.jobs[ji];
                let m = job.tok_len;
                let r4_opt = c.job_r4[ji];
                // SAFETY: down_chunk_byte_span stays strictly within validated R4/raw down weight matrix.
                unsafe {
                    let (pf_ptr, pf_len) =
                        down_chunk_byte_span(&c.lyr, r4_opt, job.eid, c.ff, r0, r1);
                    prefetch_until_ready(&c.dep_experts[ji].ready, pf_ptr, pf_len);
                }
                // SAFETY: (job.tok_start..+m, r0..r1) rows are disjoint across Stage-2 tasks.
                let dn_ptr = unsafe { (c.down_ptr as *mut f32).add(job.tok_start * c.d + r0) };
                if c.down_q8_1 {
                    // SAFETY: dep_experts[ji].ready Acquire synchronizes with Stage-1 q8_1_mid writes.
                    let qm_ptr = unsafe {
                        (c.q8_1_mid_ptr as *const BlockQ8_1).add(job.tok_start * c.nb_ff_1)
                    };
                    if let Some(r4) = r4_opt {
                        matmul_q8_1_r4_packed_ptr(
                            c.lyr.down_ty,
                            r4.down,
                            c.ff,
                            r0,
                            r1,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                        let d_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                c.lyr.down_mat_bytes,
                            )
                        };
                        matmul_q8_1_raw_packed_ptr(
                            c.lyr.down_ty,
                            d_raw,
                            c.ff,
                            r0,
                            r1,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    }
                } else {
                    // SAFETY: dep_experts[ji].ready Acquire synchronizes with Stage-1 q8k_mid writes.
                    let qm_ptr = unsafe {
                        (c.q8k_mid_ptr as *const BlockQ8K).add(job.tok_start * c.nb_ff_k)
                    };
                    if let Some(r4) = r4_opt {
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.down_ty,
                            r4.down,
                            c.ff,
                            r0,
                            r1,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                        let d_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                c.lyr.down_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.down_ty,
                            d_raw,
                            c.ff,
                            r0,
                            r1,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    }
                }
            });
        } else {
            struct BatchCtx<'a> {
                lyr: LayerMoERef,
                d: usize,
                ff: usize,
                nb_x: usize,
                nb_ff_1: usize,
                nb_ff_k: usize,
                down_q8_1: bool,
                jobs: &'a [ExpertJob],
                job_r4: &'a [Option<R4ExpertPtrs>],
                tok_list: &'a [usize],
                q8k_x: &'a [BlockQ8K],
                down_ptr: usize,
            }
            let bctx = BatchCtx {
                lyr,
                d,
                ff,
                nb_x,
                nb_ff_1,
                nb_ff_k,
                down_q8_1,
                jobs: &self.expert_jobs,
                job_r4: &self.r4_scratch,
                tok_list: &self.tok_list,
                q8k_x: &self.q8k_x,
                down_ptr: self.down_buf.as_mut_ptr() as usize,
            };
            pool.parallel_for(self.expert_jobs.len(), &bctx, |c, ji| {
                let job = c.jobs[ji];
                let m_tot = job.tok_len;
                let r4_opt = c.job_r4[ji];

                let mut q8k_stack = [BlockQ8K::default(); MAX_PACKED_M * 10];
                let mut q8k_heap = Vec::new();
                let q8k_loc: &mut [BlockQ8K] = if c.nb_x <= 10 {
                    &mut q8k_stack[..MAX_PACKED_M * c.nb_x]
                } else {
                    q8k_heap.resize(MAX_PACKED_M * c.nb_x, BlockQ8K::default());
                    &mut q8k_heap
                };

                if m_tot <= MAX_PACKED_M {
                    let m = m_tot;
                    for li in 0..m {
                        let t = c.tok_list[job.tok_start + li];
                        q8k_loc[li * c.nb_x..(li + 1) * c.nb_x]
                            .copy_from_slice(&c.q8k_x[t * c.nb_x..(t + 1) * c.nb_x]);
                    }
                    // SAFETY: Each ExpertJob owns strictly disjoint slot range [tok_start..tok_start+m_tot) in down_buf.
                    let dn_ptr = unsafe { (c.down_ptr as *mut f32).add(job.tok_start * c.d) };
                    if c.down_q8_1 && c.ff % QK8_1 == 0 {
                        let mut qm_stack = [BlockQ8_1::default(); MAX_PACKED_M * 20];
                        let mut qm_heap = Vec::new();
                        let qm: &mut [BlockQ8_1] = if c.nb_ff_1 <= 20 {
                            &mut qm_stack[..m * c.nb_ff_1]
                        } else {
                            qm_heap.resize(m * c.nb_ff_1, BlockQ8_1::default());
                            &mut qm_heap
                        };
                        const WIDE_STRIP: usize = 4 * QK8_1;
                        let mut g_loc = [0.0f32; MAX_PACKED_M * WIDE_STRIP];
                        let mut u_loc = [0.0f32; MAX_PACKED_M * WIDE_STRIP];
                        let mut rb = 0usize;
                        while rb < c.ff {
                            let re = (rb + WIDE_STRIP).min(c.ff);
                            let len = re - rb;
                            if let Some(r4) = r4_opt {
                                matmul_q8k_r4_packed_ptr(
                                    c.lyr.gate_ty,
                                    r4.gate,
                                    c.d,
                                    rb,
                                    re,
                                    q8k_loc.as_ptr(),
                                    m,
                                    g_loc.as_mut_ptr(),
                                    len,
                                );
                                matmul_q8k_r4_packed_ptr(
                                    c.lyr.up_ty,
                                    r4.up,
                                    c.d,
                                    rb,
                                    re,
                                    q8k_loc.as_ptr(),
                                    m,
                                    u_loc.as_mut_ptr(),
                                    len,
                                );
                            } else {
                                // SAFETY: job.eid < n_expert and gate_mat_bytes matches validated tensor size.
                                let g_raw = unsafe {
                                    core::slice::from_raw_parts(
                                        c.lyr.gate_ptr.add(job.eid * c.lyr.gate_mat_bytes),
                                        c.lyr.gate_mat_bytes,
                                    )
                                };
                                // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                                let u_raw = unsafe {
                                    core::slice::from_raw_parts(
                                        c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                        c.lyr.up_mat_bytes,
                                    )
                                };
                                matmul_q8k_raw_packed_ptr(
                                    c.lyr.gate_ty,
                                    g_raw,
                                    c.d,
                                    rb,
                                    re,
                                    q8k_loc.as_ptr(),
                                    m,
                                    g_loc.as_mut_ptr(),
                                    len,
                                );
                                matmul_q8k_raw_packed_ptr(
                                    c.lyr.up_ty,
                                    u_raw,
                                    c.d,
                                    rb,
                                    re,
                                    q8k_loc.as_ptr(),
                                    m,
                                    u_loc.as_mut_ptr(),
                                    len,
                                );
                            }
                            swiglu_inplace(&mut g_loc[..m * len], &u_loc[..m * len]);
                            let blk0 = rb / QK8_1;
                            let n_blks = len / QK8_1;
                            for li in 0..m {
                                quantize_row_q8_1(
                                    &g_loc[li * len..(li + 1) * len],
                                    &mut qm[li * c.nb_ff_1 + blk0..li * c.nb_ff_1 + blk0 + n_blks],
                                );
                            }
                            rb = re;
                        }
                        if let Some(r4) = r4_opt {
                            matmul_q8_1_r4_packed_ptr(
                                c.lyr.down_ty,
                                r4.down,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        } else {
                            // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                            let d_raw = unsafe {
                                core::slice::from_raw_parts(
                                    c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                    c.lyr.down_mat_bytes,
                                )
                            };
                            matmul_q8_1_raw_packed_ptr(
                                c.lyr.down_ty,
                                d_raw,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        }
                        return;
                    }
                    let mut g_strip = vec![0.0f32; m * c.ff];
                    let mut u_strip = vec![0.0f32; m * c.ff];
                    if let Some(r4) = r4_opt {
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.gate_ty,
                            r4.gate,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            g_strip.as_mut_ptr(),
                            c.ff,
                        );
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.up_ty,
                            r4.up,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and gate_mat_bytes matches validated tensor size.
                        let g_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.gate_ptr.add(job.eid * c.lyr.gate_mat_bytes),
                                c.lyr.gate_mat_bytes,
                            )
                        };
                        // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                        let u_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                c.lyr.up_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.gate_ty,
                            g_raw,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            g_strip.as_mut_ptr(),
                            c.ff,
                        );
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.up_ty,
                            u_raw,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    }
                    swiglu_inplace(&mut g_strip[..m * c.ff], &u_strip[..m * c.ff]);
                    if c.down_q8_1 {
                        let mut qm = vec![BlockQ8_1::default(); m * c.nb_ff_1];
                        for li in 0..m {
                            quantize_row_q8_1(
                                &g_strip[li * c.ff..(li + 1) * c.ff],
                                &mut qm[li * c.nb_ff_1..(li + 1) * c.nb_ff_1],
                            );
                        }
                        if let Some(r4) = r4_opt {
                            matmul_q8_1_r4_packed_ptr(
                                c.lyr.down_ty,
                                r4.down,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        } else {
                            // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                            let d_raw = unsafe {
                                core::slice::from_raw_parts(
                                    c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                    c.lyr.down_mat_bytes,
                                )
                            };
                            matmul_q8_1_raw_packed_ptr(
                                c.lyr.down_ty,
                                d_raw,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        }
                    } else {
                        let mut qm = vec![BlockQ8K::default(); m * c.nb_ff_k];
                        for li in 0..m {
                            quantize_row_q8_k(
                                &g_strip[li * c.ff..(li + 1) * c.ff],
                                &mut qm[li * c.nb_ff_k..(li + 1) * c.nb_ff_k],
                            );
                        }
                        if let Some(r4) = r4_opt {
                            matmul_q8k_r4_packed_ptr(
                                c.lyr.down_ty,
                                r4.down,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        } else {
                            // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                            let d_raw = unsafe {
                                core::slice::from_raw_parts(
                                    c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                    c.lyr.down_mat_bytes,
                                )
                            };
                            matmul_q8k_raw_packed_ptr(
                                c.lyr.down_ty,
                                d_raw,
                                c.ff,
                                0,
                                c.d,
                                qm.as_ptr(),
                                m,
                                dn_ptr,
                                c.d,
                            );
                        }
                    }
                    return;
                }

                let mut u_strip = vec![0.0f32; MAX_PACKED_M * c.ff];
                let mut g_all = vec![0.0f32; m_tot * c.ff];
            let mut s = 0usize;
            while s < m_tot {
                let m = (m_tot - s).min(MAX_PACKED_M);
                for li in 0..m {
                    let t = c.tok_list[job.tok_start + s + li];
                    q8k_loc[li * c.nb_x..(li + 1) * c.nb_x]
                        .copy_from_slice(&c.q8k_x[t * c.nb_x..(t + 1) * c.nb_x]);
                }
                let g_ptr = g_all[s * c.ff..].as_mut_ptr();
                if let Some(r4) = r4_opt {
                    matmul_q8k_r4_packed_ptr(
                        c.lyr.gate_ty,
                        r4.gate,
                        c.d,
                        0,
                        c.ff,
                        q8k_loc.as_ptr(),
                        m,
                        g_ptr,
                        c.ff,
                    );
                } else {
                    // SAFETY: job.eid < n_expert and gate_mat_bytes matches validated tensor size.
                    let g_raw = unsafe {
                        core::slice::from_raw_parts(
                            c.lyr.gate_ptr.add(job.eid * c.lyr.gate_mat_bytes),
                            c.lyr.gate_mat_bytes,
                        )
                    };
                    matmul_q8k_raw_packed_ptr(
                        c.lyr.gate_ty,
                        g_raw,
                        c.d,
                        0,
                        c.ff,
                        q8k_loc.as_ptr(),
                        m,
                        g_ptr,
                        c.ff,
                    );
                }
                s += m;
            }

            if c.down_q8_1 {
                let mut qm_all = vec![BlockQ8_1::default(); m_tot * c.nb_ff_1];
                let mut s = 0usize;
                while s < m_tot {
                    let m = (m_tot - s).min(MAX_PACKED_M);
                    for li in 0..m {
                        let t = c.tok_list[job.tok_start + s + li];
                        q8k_loc[li * c.nb_x..(li + 1) * c.nb_x]
                            .copy_from_slice(&c.q8k_x[t * c.nb_x..(t + 1) * c.nb_x]);
                    }
                    if let Some(r4) = r4_opt {
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.up_ty,
                            r4.up,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                        let u_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                c.lyr.up_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.up_ty,
                            u_raw,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    }
                    let g_slice = &mut g_all[s * c.ff..(s + m) * c.ff];
                    swiglu_inplace(g_slice, &u_strip[..m * c.ff]);
                    for li in 0..m {
                        quantize_row_q8_1(
                            &g_slice[li * c.ff..(li + 1) * c.ff],
                            &mut qm_all[(s + li) * c.nb_ff_1..(s + li + 1) * c.nb_ff_1],
                        );
                    }
                    s += m;
                }

                let mut s = 0usize;
                while s < m_tot {
                    let m = (m_tot - s).min(MAX_PACKED_M);
                    // SAFETY: Each ExpertJob owns strictly disjoint slot range [tok_start..tok_start+m_tot) in down_buf.
                    let dn_ptr = unsafe { (c.down_ptr as *mut f32).add((job.tok_start + s) * c.d) };
                    let qm_ptr = qm_all[s * c.nb_ff_1..].as_ptr();
                    if let Some(r4) = r4_opt {
                        matmul_q8_1_r4_packed_ptr(
                            c.lyr.down_ty,
                            r4.down,
                            c.ff,
                            0,
                            c.d,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                        let d_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                c.lyr.down_mat_bytes,
                            )
                        };
                        matmul_q8_1_raw_packed_ptr(
                            c.lyr.down_ty,
                            d_raw,
                            c.ff,
                            0,
                            c.d,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    }
                    s += m;
                }
            } else {
                let mut qm_all = vec![BlockQ8K::default(); m_tot * c.nb_ff_k];
                let mut s = 0usize;
                while s < m_tot {
                    let m = (m_tot - s).min(MAX_PACKED_M);
                    for li in 0..m {
                        let t = c.tok_list[job.tok_start + s + li];
                        q8k_loc[li * c.nb_x..(li + 1) * c.nb_x]
                            .copy_from_slice(&c.q8k_x[t * c.nb_x..(t + 1) * c.nb_x]);
                    }
                    if let Some(r4) = r4_opt {
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.up_ty,
                            r4.up,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and up_mat_bytes matches validated tensor size.
                        let u_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.up_ptr.add(job.eid * c.lyr.up_mat_bytes),
                                c.lyr.up_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.up_ty,
                            u_raw,
                            c.d,
                            0,
                            c.ff,
                            q8k_loc.as_ptr(),
                            m,
                            u_strip.as_mut_ptr(),
                            c.ff,
                        );
                    }
                    let g_slice = &mut g_all[s * c.ff..(s + m) * c.ff];
                    swiglu_inplace(g_slice, &u_strip[..m * c.ff]);
                    for li in 0..m {
                        quantize_row_q8_k(
                            &g_slice[li * c.ff..(li + 1) * c.ff],
                            &mut qm_all[(s + li) * c.nb_ff_k..(s + li + 1) * c.nb_ff_k],
                        );
                    }
                    s += m;
                }

                let mut s = 0usize;
                while s < m_tot {
                    let m = (m_tot - s).min(MAX_PACKED_M);
                    // SAFETY: Each ExpertJob owns strictly disjoint slot range [tok_start..tok_start+m_tot) in down_buf.
                    let dn_ptr = unsafe { (c.down_ptr as *mut f32).add((job.tok_start + s) * c.d) };
                    let qm_ptr = qm_all[s * c.nb_ff_k..].as_ptr();
                    if let Some(r4) = r4_opt {
                        matmul_q8k_r4_packed_ptr(
                            c.lyr.down_ty,
                            r4.down,
                            c.ff,
                            0,
                            c.d,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    } else {
                        // SAFETY: job.eid < n_expert and down_mat_bytes matches validated tensor size.
                        let d_raw = unsafe {
                            core::slice::from_raw_parts(
                                c.lyr.down_ptr.add(job.eid * c.lyr.down_mat_bytes),
                                c.lyr.down_mat_bytes,
                            )
                        };
                        matmul_q8k_raw_packed_ptr(
                            c.lyr.down_ty,
                            d_raw,
                            c.ff,
                            0,
                            c.d,
                            qm_ptr,
                            m,
                            dn_ptr,
                            c.d,
                        );
                    }
                    s += m;
                }
            }
            });
        }

        self.tok_counts.clear();
        self.tok_counts.resize(nt, 0);
        for &t in &self.tok_list {
            self.tok_counts[t] += 1;
        }
        self.tok_offsets.clear();
        self.tok_offsets.resize(nt + 1, 0);
        let mut acc_off = 0u32;
        for t in 0..nt {
            self.tok_offsets[t] = acc_off;
            acc_off += self.tok_counts[t];
        }
        self.tok_offsets[nt] = acc_off;
        self.tok_slots.resize(total_slots, (0, 0.0));
        self.cur_off.clear();
        self.cur_off.extend_from_slice(&self.tok_offsets[..nt]);
        for (slot, (&t, &w)) in self.tok_list.iter().zip(self.wt_list.iter()).enumerate() {
            let pos = self.cur_off[t] as usize;
            self.cur_off[t] += 1;
            self.tok_slots[pos] = (slot as u32, w);
        }

        let red_chunks = if n_workers > 1 && nt < n_workers {
            ((2 * n_workers + nt - 1) / nt).max(1)
        } else {
            1
        };
        let red_plan = DownRowPlan::with_chunks(d, red_chunks);
        struct RedCtx<'a> {
            d: usize,
            tok_offsets: &'a [u32],
            tok_slots: &'a [(u32, f32)],
            down_buf: &'a [f32],
            plan: DownRowPlan,
            out_ptr: usize,
        }
        let rctx = RedCtx {
            d,
            tok_offsets: &self.tok_offsets,
            tok_slots: &self.tok_slots,
            down_buf: &self.down_buf,
            plan: red_plan,
            out_ptr: out_batch.as_mut_ptr() as usize,
        };
        pool.parallel_for(nt * red_plan.n_chunks, &rctx, |c, idx| {
            let t = idx / c.plan.n_chunks;
            let ci = idx % c.plan.n_chunks;
            let (r0, r1) = c.plan.range(ci);
            let len = r1 - r0;
            let s0 = c.tok_offsets[t] as usize;
            let s1 = c.tok_offsets[t + 1] as usize;
            // SAFETY: Each (t, r0..r1) owns disjoint out slice t*d+r0..t*d+r1.
            let dst = unsafe {
                core::slice::from_raw_parts_mut((c.out_ptr as *mut f32).add(t * c.d + r0), len)
            };
            if s0 == s1 {
                dst.fill(0.0);
                return;
            }
            for (k, &(slot, w)) in c.tok_slots[s0..s1].iter().enumerate() {
                let src = &c.down_buf[(slot as usize) * c.d + r0..(slot as usize) * c.d + r1];
                if k == 0 {
                    scale_copy_f32(dst, src, w);
                } else {
                    fmadd_scaled_f32(dst, src, w);
                }
            }
        });
    }

    pub unsafe fn launch_layer_batch_bg(
        &mut self,
        pool: &Qwen4CpuPool,
        il: usize,
        x_batch: &[f32],
        nt: usize,
        jobs: &[(usize, usize, f32)],
        out_batch: &mut [f32],
    ) {
        debug_assert!(!self.bg_in_flight);
        self.bg_in_flight = true;
        *self.bg_args = BgMoeArgs {
            moe_ptr: (self as *mut Self) as usize,
            il,
            x_ptr: x_batch.as_ptr() as usize,
            x_len: x_batch.len(),
            nt,
            jobs_ptr: jobs.as_ptr() as usize,
            jobs_len: jobs.len(),
            out_ptr: out_batch.as_mut_ptr() as usize,
            out_len: out_batch.len(),
        };
        fn bg_driver(pr: &PoolRef, arg_addr: usize) {
            // SAFETY: caller guarantees BgMoeArgs and referenced buffers stay live until finish_bg.
            let a = unsafe { &*(arg_addr as *const BgMoeArgs) };
            // SAFETY: caller grants exclusive access to CpuMoeDispatch until finish_bg completes.
            let moe = unsafe { &mut *(a.moe_ptr as *mut CpuMoeDispatch) };
            // SAFETY: caller guarantees x_batch outlives background job.
            let x = unsafe { core::slice::from_raw_parts(a.x_ptr as *const f32, a.x_len) };
            // SAFETY: caller guarantees jobs outlives background job.
            let jobs = unsafe {
                core::slice::from_raw_parts(a.jobs_ptr as *const (usize, usize, f32), a.jobs_len)
            };
            // SAFETY: caller guarantees exclusive mutable out_batch until finish_bg.
            let out = unsafe { core::slice::from_raw_parts_mut(a.out_ptr as *mut f32, a.out_len) };
            moe.eval_layer_batch_exec(ExecPool::Bg(pr), a.il, x, a.nt, jobs, out);
        }
        let arg_addr = (&*self.bg_args as *const BgMoeArgs) as usize;
        // SAFETY: bg_args stays boxed at fixed address and caller waits via finish_bg before reuse.
        unsafe { pool.spawn_bg(bg_driver, arg_addr) };
    }

    pub fn finish_bg(&mut self, pool: &Qwen4CpuPool) {
        if self.bg_in_flight {
            pool.wait_bg();
            self.bg_in_flight = false;
        }
    }

    pub unsafe fn reset_doorbell(h_seq: *mut u32, h_flag: *mut u32) {
        debug_assert!(!h_seq.is_null() && !h_flag.is_null());
        core::ptr::write_volatile(h_seq, 0);
        core::ptr::write_volatile(h_flag, 0);
        fence(Ordering::SeqCst);
    }

    #[inline]
    fn snapshot_warm_x(&mut self, x: &[f32], n_tok: usize) {
        let Some(warm) = self.warm.as_mut() else {
            return;
        };
        let d = self.n_embd;
        let nb = d / QK8_1;
        let need = n_tok * nb;
        if warm.x_q8.len() < need {
            warm.x_q8.resize(need, BlockQ8_1::default());
        }
        for t in 0..n_tok {
            quantize_row_q8_1(
                &x[t * d..(t + 1) * d],
                &mut warm.x_q8[t * nb..(t + 1) * nb],
            );
        }
    }

    #[inline]
    fn start_layer_warm(&mut self, pool: &Qwen4CpuPool, next_il: usize, n_tok: usize) {
        let Some(warm) = self.warm.as_mut() else {
            return;
        };
        if next_il >= self.layers.len() || next_il >= warm.table.layers.len() || n_tok == 0 {
            return;
        }
        let ne = self.n_expert;
        let nb = self.n_embd / QK8_1;
        if warm.logits.len() < n_tok * ne {
            warm.logits.resize(n_tok * ne, 0.0);
        }
        warm.router_done.store(0, Ordering::Relaxed);
        warm.warm_count.store(0, Ordering::Relaxed);
        let r_lyr = &warm.table.layers[next_il];
        let res_off = next_il * warm.words_per_layer;
        let r4_ptr = if self.use_r4 {
            self.r4_store
                .as_deref()
                .map(|s| s as *const R4ExpertStore)
                .unwrap_or(core::ptr::null())
        } else {
            core::ptr::null()
        };
        let max_warm = (n_tok * 2).clamp(2, MAX_WARM_EXPERTS);
        *warm.ctx = WarmJobCtx {
            rq_ptr: r_lyr.rq.as_ptr(),
            rq_len: r_lyr.rq.len(),
            rs_ptr: r_lyr.rs.as_ptr(),
            rs_len: r_lyr.rs.len(),
            x_q8_ptr: warm.x_q8.as_ptr(),
            x_q8_len: n_tok * nb,
            logits_ptr: warm.logits.as_mut_ptr(),
            gpu_res_ptr: warm.gpu_res[res_off..].as_ptr(),
            gpu_res_words: warm.words_per_layer,
            router_done: &*warm.router_done as *const AtomicU32,
            warm_eids: &*warm.warm_eids as *const [AtomicU32; MAX_WARM_EXPERTS],
            warm_count: &*warm.warm_count as *const AtomicU32,
            r4_store: r4_ptr,
            lyr: self.layers[next_il],
            il: next_il,
            d: self.n_embd,
            ff: self.n_ff_exp,
            n_expert: ne,
            top_k: self.top_k,
            n_tok,
            max_warm,
            src_is_file_mmap: self.src_is_file_mmap,
        };
        let ctx_addr = (&*warm.ctx as *const WarmJobCtx) as usize;
        // SAFETY: warm.ctx and all referenced allocations stay live until stop_idle() returns.
        unsafe { pool.start_idle(warm_idle_worker, ctx_addr) };
    }

    pub unsafe fn run_doorbell_token_loop<F, P>(
        &mut self,
        pool: &Qwen4CpuPool,
        n_layers: usize,
        slot: &DoorbellLayerSlot,
        poll_every_us: u64,
        mut on_layer: F,
        mut on_poll: P,
    ) -> Result<DoorbellLoopStats, String>
    where
        F: FnMut(usize, &[i32], &[f32], &mut Vec<(usize, usize, f32)>) -> Result<bool, String>,
        P: FnMut(usize) -> Result<(), String>,
    {
        if n_layers == 0 || slot.m_tokens == 0 {
            return Ok(DoorbellLoopStats::default());
        }
        assert!(
            !slot.h_seq.is_null()
                && !slot.h_flag.is_null()
                && !slot.h_x.is_null()
                && !slot.h_ids.is_null()
                && !slot.h_out.is_null(),
            "DoorbellLayerSlot requires non-null mapped-pinned pointers"
        );
        let _idle_guard = IdleStopGuard(pool);
        let m = slot.m_tokens;
        let k_len = m * slot.k_top;
        let d = self.n_embd;
        let x_len = m * d;
        let mut stats = DoorbellLoopStats::default();
        let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(k_len);

        for il in 0..n_layers {
            let want = (il as u32).wrapping_add(1);
            let t_wait = Instant::now();
            let mut last_poll = t_wait;
            let mut spins = 0u32;
            while core::ptr::read_volatile(slot.h_seq) < want {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if poll_every_us > 0 && (spins & 1023) == 0 {
                    let now = Instant::now();
                    if (now.duration_since(last_poll).as_micros() as u64) >= poll_every_us {
                        last_poll = now;
                        on_poll(il)?;
                    }
                }
            }
            fence(Ordering::Acquire);
            pool.stop_idle();
            stats.wait_gpu_us += t_wait.elapsed().as_micros() as u64;

            let ids = core::slice::from_raw_parts(slot.h_ids, k_len);
            let weights = if slot.h_weights.is_null() {
                &[][..]
            } else {
                core::slice::from_raw_parts(slot.h_weights, k_len)
            };
            jobs.clear();
            let zero_on_empty = on_layer(il, ids, weights, &mut jobs)?;

            if let Some(warm) = self.warm.as_mut() {
                let ne = self.n_expert;
                for &raw_id in ids {
                    if raw_id >= 0 {
                        let eid = raw_id as usize;
                        if eid < ne {
                            let is_cpu_miss = jobs.iter().any(|&(_, j_eid, _)| j_eid == eid);
                            warm.set_gpu_resident(il, eid, !is_cpu_miss);
                        }
                    }
                }
            }

            let out = core::slice::from_raw_parts_mut(slot.h_out, x_len);
            if !jobs.is_empty() {
                let t_cpu = Instant::now();
                let x = core::slice::from_raw_parts(slot.h_x, x_len);
                self.eval_layer_batch(pool, il, x, m, &jobs, out);
                stats.cpu_moe_us += t_cpu.elapsed().as_micros() as u64;
                stats.cpu_layers += 1;
                stats.cpu_experts += jobs.len();
            } else if zero_on_empty {
                out.fill(0.0);
            }

            let can_warm_next = il + 1 < n_layers
                && self.warm.is_some()
                && pool.n_threads() > 1
                && m <= MAX_WARM_TOK;
            if can_warm_next {
                let x = core::slice::from_raw_parts(slot.h_x, x_len);
                self.snapshot_warm_x(x, m);
            }

            fence(Ordering::Release);
            core::ptr::write_volatile(slot.h_flag, want);
            stats.layers_done = il + 1;

            if can_warm_next {
                self.start_layer_warm(pool, il + 1, m);
            }
        }
        Ok(stats)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DoorbellLayerSlot {
    pub h_seq: *const u32,
    pub h_flag: *mut u32,
    pub h_x: *const f32,
    pub h_ids: *const i32,
    pub h_weights: *const f32,
    pub h_out: *mut f32,
    pub k_top: usize,
    pub m_tokens: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorbellLoopStats {
    pub layers_done: usize,
    pub cpu_layers: usize,
    pub cpu_experts: usize,
    pub wait_gpu_us: u64,
    pub cpu_moe_us: u64,
}
