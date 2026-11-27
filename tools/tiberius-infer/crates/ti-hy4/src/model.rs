//! Full 42-layer `Hy4-Flash` model state, KV cache, oracle hooks, and greedy decode.

use std::path::Path;

use ti_cpu::MoePool;

use crate::attn::{attention_layer, AttnPrecision, LayerAttnCache};
use crate::engram_layer::{apply_engram_layer, EngramRuntime};
use crate::mhc::hc_pre_mix_norm;
use crate::moe_layer::mlp_layer;
use crate::npy::argmax_f32;
use crate::weights::Hy4Weights;

pub struct Hy4Runtime {
    pub weights: Hy4Weights,
    pub engram: Option<EngramRuntime>,
    pub moe_pool: MoePool,
    pub caches: Vec<LayerAttnCache>,
    pub tok_history: Vec<i32>,
    pub prec: AttnPrecision,
}

impl Hy4Runtime {
    pub fn load(
        strata_path: &Path,
        engram_path: Option<&Path>,
        mmap_experts: bool,
        threads: usize,
    ) -> Result<Self, String> {
        let weights = Hy4Weights::open(strata_path, mmap_experts, None, threads)?;
        let engram = match engram_path {
            Some(p) => Some(EngramRuntime::open(p, &weights.sf)?),
            None => None,
        };
        let cfg = weights.cfg();
        let caches = (0..cfg.n_layers)
            .map(|il| LayerAttnCache::new(cfg.is_swa[il], cfg.window))
            .collect();
        let moe_pool = MoePool::new(threads);
        Ok(Self {
            weights,
            engram,
            moe_pool,
            caches,
            tok_history: Vec::new(),
            prec: AttnPrecision::default(),
        })
    }

    pub fn set_precision(&mut self, prec: AttnPrecision) {
        self.prec = prec;
    }

    pub fn reset_kv(&mut self) {
        let cfg = self.weights.cfg();
        self.caches = (0..cfg.n_layers)
            .map(|il| LayerAttnCache::new(cfg.is_swa[il], cfg.window))
            .collect();
        self.tok_history.clear();
    }

    /// Run `tokens` starting at `p0 = self.tok_history.len()`, firing `hook(name, &[f32])` at
    /// `x_L{il}_engram`, `x_L{il}_attn`, `x_L{il}_mlp`, and returning final 4-stream `x [T, 4, HID]`.
    pub fn forward_chunk<F>(
        &mut self,
        tokens: &[i32],
        mut hook: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(&str, &[f32]),
    {
        let p0 = self.tok_history.len();
        self.tok_history.extend_from_slice(tokens);
        let t = tokens.len();
        let cfg = self.weights.cfg().clone();
        let mut x = vec![0.0f32; t * cfg.hc_mult * cfg.hidden];
        self.weights.embed_tokens(tokens, &mut x)?;

        let e_layers = self.weights.manifest.engram.layers.clone();
        for il in 0..cfg.n_layers {
            if let Some(ref eng) = self.engram {
                if let Some(mo) = e_layers.iter().position(|&l| l == il as i32) {
                    apply_engram_layer(
                        &self.weights,
                        eng,
                        mo,
                        il,
                        &self.tok_history,
                        p0,
                        t,
                        &mut x,
                    )?;
                    hook(&format!("x_L{il}_engram"), &x);
                }
            }
            attention_layer(
                &self.weights,
                &mut self.caches[il],
                il,
                p0,
                t,
                &mut x,
                self.prec,
            )?;
            hook(&format!("x_L{il}_attn"), &x);

            mlp_layer(&self.weights, &self.moe_pool, il, t, &mut x)?;
            hook(&format!("x_L{il}_mlp"), &x);
        }
        Ok(x)
    }

    /// Collapse 4-stream `x[first..T]` with `hc_head` + `model.norm` and project `lm_head.weight` -> `[T - first, vocab]`.
    pub fn head_logits(&self, x: &[f32], t_total: usize, first: usize) -> Result<Vec<f32>, String> {
        let cfg = self.weights.cfg();
        let n = t_total - first;
        let stride = cfg.hc_mult * cfg.hidden;
        let xs = &x[first * stride..t_total * stride];

        let hfn = self.weights.read_f32_vec("model.hc_head.hc_head_fn")?;
        let hsc = self.weights.read_f32_vec("model.hc_head.hc_head_scale")?;
        let hbs = self.weights.read_f32_vec("model.hc_head.hc_head_base")?;
        let norm_w = self.weights.read_f32_vec("model.norm.weight")?;

        let mut hfin = vec![0.0f32; n * cfg.hidden];
        hc_pre_mix_norm(xs, &hfn, &hsc, &hbs, Some(&norm_w), 4, n, cfg, &mut hfin, None);

        let mut logits = vec![0.0f32; n * cfg.vocab];
        self.weights
            .linear("lm_head.weight", &hfin, None, n, &mut logits, true)?;
        Ok(logits)
    }

    /// Argmax helper for the last row of logits `[n, vocab]`.
    pub fn argmax_last(logits: &[f32], vocab: usize) -> (i32, f32) {
        let start = logits.len() - vocab;
        let (idx, val) = argmax_f32(&logits[start..]);
        (idx as i32, val)
    }
}
