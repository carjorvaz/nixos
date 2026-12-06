use ti_cuda::{CudaBuffer, CudaContext};
use ti_format::gguf::GgmlType;

use crate::config::Qwen4Config;

pub struct Qwen4MtpHeadDev {
    pub layer: usize,
    pub enorm: CudaBuffer,
    pub hnorm: CudaBuffer,
    pub eh_proj_buf: CudaBuffer,
    pub eh_proj_ty: GgmlType,
    pub eh_proj_soa: bool,
    pub hc_head_norm: CudaBuffer,
    pub hc_head_down_buf: CudaBuffer,
    pub hc_head_down_ty: GgmlType,
    pub hc_head_down_soa: bool,
    pub hc_head_up_buf: CudaBuffer,
    pub hc_head_up_ty: GgmlType,
    pub hc_head_up_soa: bool,
    pub h_flat_buf: CudaBuffer,
    pub eh_buf: CudaBuffer,
    pub eh_q8_buf: CudaBuffer,
    pub mtp_res_hc: CudaBuffer,
    pub mtp_tok_emb: CudaBuffer,
}

impl Qwen4MtpHeadDev {
    pub fn alloc_scratch(
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        layer: usize,
        enorm: CudaBuffer,
        hnorm: CudaBuffer,
        eh_proj_buf: CudaBuffer,
        eh_proj_ty: GgmlType,
        eh_proj_soa: bool,
        hc_head_norm: CudaBuffer,
        hc_head_down_buf: CudaBuffer,
        hc_head_down_ty: GgmlType,
        hc_head_down_soa: bool,
        hc_head_up_buf: CudaBuffer,
        hc_head_up_ty: GgmlType,
        hc_head_up_soa: bool,
    ) -> Result<Self, String> {
        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let eh_cols = 2 * d;
        let h_flat_buf = ctx.alloc_bytes(hc_dim * 4)?;
        let eh_buf = ctx.alloc_bytes(hc * eh_cols * 4)?;
        let eh_q8_buf = ctx.alloc_bytes(hc * (eh_cols / 32) * 40)?;
        let mtp_res_hc = ctx.alloc_bytes(hc_dim * 4)?;
        let mtp_tok_emb = ctx.alloc_bytes(d * 4)?;
        Ok(Self {
            layer,
            enorm,
            hnorm,
            eh_proj_buf,
            eh_proj_ty,
            eh_proj_soa,
            hc_head_norm,
            hc_head_down_buf,
            hc_head_down_ty,
            hc_head_down_soa,
            hc_head_up_buf,
            hc_head_up_ty,
            hc_head_up_soa,
            h_flat_buf,
            eh_buf,
            eh_q8_buf,
            mtp_res_hc,
            mtp_tok_emb,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.enorm.bytes()
            + self.hnorm.bytes()
            + self.eh_proj_buf.bytes()
            + self.hc_head_norm.bytes()
            + self.hc_head_down_buf.bytes()
            + self.hc_head_up_buf.bytes()
            + self.h_flat_buf.bytes()
            + self.eh_buf.bytes()
            + self.eh_q8_buf.bytes()
            + self.mtp_res_hc.bytes()
            + self.mtp_tok_emb.bytes()
    }
}

#[derive(Clone, Debug, Default)]
pub struct MtpDraftResult {
    pub draft_tokens: Vec<i32>,
    pub draft_probs: Vec<f32>,
    pub elapsed_us: u64,
}

#[inline]
pub fn argmax_and_top1_prob(logits: &[f32]) -> (i32, f32) {
    if logits.is_empty() {
        return (0, 0.0);
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        let diff = (v - best_v) as f64;
        if diff > -40.0 {
            sum_exp += diff.exp();
        }
    }
    let prob = if sum_exp > 0.0 {
        (1.0 / sum_exp) as f32
    } else {
        1.0
    };
    (best_i as i32, prob)
}
