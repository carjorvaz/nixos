use ti_cuda::CudaGraphExec;

use super::{Dsv41Runtime, ATTN_SUBCHUNK};

pub(super) struct DecodeGraphs {
    pub(super) pre_attn: Vec<Option<CudaGraphExec>>,
    pub(super) post_attn: Vec<CudaGraphExec>,
    pub(super) shexp: Vec<CudaGraphExec>,
    pub(super) hc_ffn: Vec<CudaGraphExec>,
    pub(super) ffn_post: Vec<Option<CudaGraphExec>>,
    pub(super) ffn_post_next_pre: Vec<Option<CudaGraphExec>>,
    pub(super) head: Option<CudaGraphExec>,
    pub(super) head_all: Option<CudaGraphExec>,
}

pub(super) struct GraphCaptureState {
    pub(super) active: bool,
    cap_pre: Vec<Option<CudaGraphExec>>,
    cap_post: Vec<CudaGraphExec>,
    cap_sh: Vec<CudaGraphExec>,
    cap_hc_ffn: Vec<CudaGraphExec>,
    cap_ffn_post: Vec<Option<CudaGraphExec>>,
    cap_ffn_post_next_pre: Vec<Option<CudaGraphExec>>,
}

impl GraphCaptureState {
    pub(super) fn new(active: bool, n_layers: usize, defer_hc_ffn: bool) -> Self {
        Self {
            active,
            cap_pre: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_post: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_sh: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_hc_ffn: if active && defer_hc_ffn {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_ffn_post: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
            cap_ffn_post_next_pre: if active {
                Vec::with_capacity(n_layers)
            } else {
                Vec::new()
            },
        }
    }

    pub(super) fn push_skipped_pre(&mut self) {
        if self.active {
            self.cap_pre.push(None);
        }
    }
}

impl Dsv41Runtime {
    pub(super) fn invalidate_decode_graphs(&mut self) {
        self.decode_graphs = [None, None, None, None, None, None, None, None, None];
    }

    pub(super) fn can_use_decode_graphs(&self, nt: usize) -> bool {
        self.use_cuda_graphs && (nt == 1 || (self.opt_mt && nt <= 8))
    }

    pub(super) fn is_head_graph_capture(&self, nt: usize, use_dg: bool, all_logits: bool) -> bool {
        use_dg
            && self.decode_graphs[nt].as_ref().is_some_and(|dg| {
                if all_logits {
                    dg.head_all.is_none()
                } else {
                    dg.head.is_none()
                }
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_pre_attn(
        &self,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        async_engram: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(ref dg) = self.decode_graphs[nt] {
                dg.pre_attn[il].as_ref().unwrap().launch(&self.stream)
            } else if cap.active {
                self.stream.begin_capture()?;
                self.launch_layer_pre_attn(il, 0, nt, async_engram)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cap.cap_pre.push(Some(g));
                Ok(())
            } else {
                self.launch_layer_pre_attn(il, 0, nt, async_engram)
            }
        } else {
            self.launch_layer_pre_attn(il, sub0, sub_m, async_engram)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_post_attn(
        &self,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(ref dg) = self.decode_graphs[nt] {
                dg.post_attn[il].launch(&self.stream)
            } else if cap.active {
                self.stream.begin_capture()?;
                self.launch_layer_post_attn(il, 0, nt, defer_hc_ffn)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cap.cap_post.push(g);
                Ok(())
            } else {
                self.launch_layer_post_attn(il, 0, nt, defer_hc_ffn)
            }
        } else {
            self.launch_layer_post_attn(il, sub0, sub_m, defer_hc_ffn)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_shexp(
        &self,
        nt: usize,
        il: usize,
        sub0: usize,
        sub_m: usize,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(ref dg) = self.decode_graphs[nt] {
                dg.shexp[il].launch(&self.stream)
            } else if cap.active {
                self.stream.begin_capture()?;
                self.launch_layer_shexp(il, 0, nt)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cap.cap_sh.push(g);
                Ok(())
            } else {
                self.launch_layer_shexp(il, 0, nt)
            }
        } else {
            self.launch_layer_shexp(il, sub0, sub_m)
        }
    }

    pub(super) fn run_or_capture_hc_ffn(
        &self,
        nt: usize,
        il: usize,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        if use_dg {
            if let Some(ref dg) = self.decode_graphs[nt] {
                dg.hc_ffn[il].launch(&self.stream)
            } else if cap.active {
                self.stream.begin_capture()?;
                self.launch_layer_hc_ffn(il, 0, nt)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cap.cap_hc_ffn.push(g);
                Ok(())
            } else {
                self.launch_layer_hc_ffn(il, 0, nt)
            }
        } else {
            self.launch_layer_hc_ffn(il, 0, nt)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_or_capture_ffn_post(
        &self,
        nt: usize,
        il: usize,
        can_merge_next: bool,
        async_engram: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<bool, String> {
        if use_dg {
            if can_merge_next {
                if let Some(ref dg) = self.decode_graphs[nt] {
                    dg.ffn_post_next_pre[il]
                        .as_ref()
                        .unwrap()
                        .launch(&self.stream)?;
                } else if cap.active {
                    self.stream.begin_capture()?;
                    self.launch_layer_ffn_post(0, nt)?;
                    self.launch_layer_pre_attn(il + 1, 0, nt, async_engram)?;
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    cap.cap_ffn_post.push(None);
                    cap.cap_ffn_post_next_pre.push(Some(g));
                } else {
                    self.launch_layer_ffn_post(0, nt)?;
                    self.launch_layer_pre_attn(il + 1, 0, nt, async_engram)?;
                }
                Ok(true)
            } else {
                if let Some(ref dg) = self.decode_graphs[nt] {
                    dg.ffn_post[il].as_ref().unwrap().launch(&self.stream)?;
                } else if cap.active {
                    self.stream.begin_capture()?;
                    self.launch_layer_ffn_post(0, nt)?;
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    cap.cap_ffn_post.push(Some(g));
                    cap.cap_ffn_post_next_pre.push(None);
                } else {
                    self.launch_layer_ffn_post(0, nt)?;
                }
                Ok(false)
            }
        } else if self.cfg.hc_mult == 4 && (self.cfg.n_embd & 3) == 0 {
            self.launch_layer_ffn_post(0, nt)?;
            Ok(false)
        } else {
            let mut fsub = 0usize;
            while fsub < nt {
                let fsm = (nt - fsub).min(ATTN_SUBCHUNK);
                self.launch_layer_ffn_post(fsub, fsm)?;
                fsub += fsm;
            }
            Ok(false)
        }
    }

    pub(super) fn commit_captured_graphs(&mut self, nt: usize, cap: GraphCaptureState) {
        if cap.active {
            self.decode_graphs[nt] = Some(DecodeGraphs {
                pre_attn: cap.cap_pre,
                post_attn: cap.cap_post,
                shexp: cap.cap_sh,
                hc_ffn: cap.cap_hc_ffn,
                ffn_post: cap.cap_ffn_post,
                ffn_post_next_pre: cap.cap_ffn_post_next_pre,
                head: None,
                head_all: None,
            });
        }
    }

    pub(super) fn run_or_capture_head(
        &mut self,
        nt: usize,
        all_logits: bool,
        use_dg: bool,
    ) -> Result<(), String> {
        if use_dg && self.decode_graphs[nt].is_some() {
            let launched = if let Some(ref dg) = self.decode_graphs[nt] {
                let slot = if all_logits { &dg.head_all } else { &dg.head };
                if let Some(ref hg) = slot {
                    hg.launch(&self.stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !launched {
                self.stream.begin_capture()?;
                self.launch_head(nt, all_logits)?;
                let hg = self.stream.end_capture_instantiate()?;
                hg.launch(&self.stream)?;
                if let Some(ref mut dg) = self.decode_graphs[nt] {
                    if all_logits {
                        dg.head_all = Some(hg);
                    } else {
                        dg.head = Some(hg);
                    }
                }
            }
            Ok(())
        } else {
            self.launch_head(nt, all_logits)
        }
    }
}
