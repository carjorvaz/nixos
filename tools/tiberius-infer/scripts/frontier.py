#!/usr/bin/env python3
"""Frontier and loss-curve tracker for tiberius-infer hillclimbing.

Zero external dependencies (Python 3.9+ stdlib only).

Commands:
  check   Validate FRONTIER.jsonl schema, caps, fidelity gates, and monotonic non-regression.
  record  Append a verified run (or negative/rejected trial) to FRONTIER.jsonl.
  render  Deterministically regenerate FRONTIER.md from FRONTIER.jsonl.
  curve   Render ASCII frontier curves in terminal and/or interactive SVG/HTML.
  pareto  Compute Intelligence x Speed & quant-fidelity 2D Pareto frontier across tracks.
  tracks  Inspect the multi-model track registry (optionally as JSON).
  --self-test  Run isolated self-tests in a temporary directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_FRONTIER = Path(__file__).resolve().parent.parent / "FRONTIER.jsonl"
DEFAULT_MARKDOWN = Path(__file__).resolve().parent.parent / "FRONTIER.md"

VRAM_CAP_MIB = 21504.0
SYS_RAM_CAP_GIB = 145.0
OPTANE_TEMP_CAP_C = 78.0
DDR4_DIMM_TEMP_CAP_C = 80.0
SCORE_EPSILON = 0.05
PPL_DELTA_EPSILON = 0.15

VALID_STATUSES = ("baseline", "accepted", "rejected")

TRACKS: Dict[str, Dict[str, Any]] = {
    "hy4-sq128-off": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-128",
        "require_engram": True,
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-128 (draft=off)",
        "logit_cos_min": 0.97,
    },
    "hy4-sq128-dfly2": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-128",
        "require_engram": True,
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-128 (dfly2 spec)",
        "logit_cos_min": 0.97,
    },
    "hy4-sq96-off": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-96",
        "require_engram": True,
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-96 (draft=off)",
        "logit_cos_min": 0.97,
    },
    "hy4-sq96-dfly2": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-96",
        "require_engram": True,
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-96 (dfly2 spec)",
        "logit_cos_min": 0.97,
    },
    "dsv41-iq2xxs": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (RTX 2080 Ti + 5-ch DDR4 + Optane)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS (763B)",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP off-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (off-ms4)",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 33.500,
        "ceiling_desc": "c1=35.0, prefill=1600 tok/s (live HTTP base ceiling; DSpark spec lifts c1, c4=n/a)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid)",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-hybrid-ms4": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP DSpark hybrid-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid-ms4)",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-iq3s-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: RTX 2080 Ti + ~100-115 GiB Zone-A _R4 + Optane DAX cold tail",
        "label": "DeepSeek-V4.1-Flash IQ3_S Optane DAX (off-ms4)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-iq3s-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: IQ3_S Optane DAX + Zone-A _R4 + DSpark hybrid",
        "label": "DeepSeek-V4.1-Flash IQ3_S Optane DAX (DSpark hybrid)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-mxfp4-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "MXFP4",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: native MXFP4/IQ4_XS Optane DAX + Zone-A _R4",
        "label": "DeepSeek-V4.1-Flash MXFP4/IQ4_XS Optane DAX (off)",
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3xxs": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_XXS",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE (13.07 GiB weights + Optane ngram-BF16, GDN+QSA)",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (Pure VRAM)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3s": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE (14.07 GiB weights + Optane ngram-BF16, GDN+QSA)",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_S (Pure VRAM)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3s-mtp": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE + Optane ngram-BF16 + native MTP spec",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_S (MTP spec)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qfn-q6k": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "Q6_K",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE Q6_K (92.3 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) Q6_K",
        "kld_max": 0.02,
        "ppl_delta_max_pct": 1.0,
        "logit_cos_min": 0.99,
        "top1_agree_min": 90.0,
        "require_fidelity_metrics": True,
    },
    "qfn-iq4xs": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "IQ4_XS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE IQ4_XS (59.8 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) IQ4_XS",
        "kld_max": 0.04,
        "ppl_delta_max_pct": 2.0,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "qfn-iq3s": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE IQ3_S (46.8 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) IQ3_S",
        "kld_max": 0.06,
        "ppl_delta_max_pct": 3.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "inkling2-mini-iq3s": {
        "model": "inkling-2-mini",
        "crate": "ti-inkling2",
        "formula": "hy4",
        "memory_tier": "pure-vram",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 26.4B looped MoE (L6-17 x3, 10.64 GiB IQ3_S) 100% VRAM resident",
        "label": "Inkling-2-Mini GSQ-RCO IQ3_S (Pure VRAM)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "inkling2-mini-iq3s-dspark": {
        "model": "inkling-2-mini",
        "crate": "ti-inkling2",
        "formula": "hy4",
        "memory_tier": "pure-vram",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 26.4B looped MoE IQ3_S + bundled 0.32B DSpark spec (Pure VRAM)",
        "label": "Inkling-2-Mini GSQ-RCO IQ3_S (DSpark spec)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "glm53-flash-iq3s": {
        "model": "glm-5.3-flash",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 4.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 320B/18B active (KDA+LSA+mHC+MTP) GSQ-RCO 3.5b/IQ3_S (~0-1.5% Optane)",
        "label": "GLM-5.3-Flash GSQ-RCO/IQ3_S (Zone-A)",
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "glm53-flash-iq4xs": {
        "model": "glm-5.3-flash",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ4_XS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 6.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 320B/18B active (KDA+LSA+mHC+MTP) IQ4_XS (~3.5% Optane cold tail)",
        "label": "GLM-5.3-Flash IQ4_XS (3-Tier Optane)",
        "kld_max": 0.04,
        "ppl_delta_max_pct": 2.0,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "glm53-iq2xxs": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ2_XXS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.5,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/40.6B active (Q4_K/Q5_K trunk + Zone-A _R4 + Optane DAX + MTP)",
        "label": "GLM-5.3 IQ2_XXS (3-Tier Optane)",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 70.0,
        "require_fidelity_metrics": True,
    },
    "ergo-iq2xxs-dspark": {
        "model": "amazon-ergo",
        "crate": "ti-ergo",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ2_XXS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 12.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1.1T/54.9B ReLU^2 col-major W_down + Q4_K trunk + Ergo-dspark 5L (72C throttle)",
        "label": "Amazon Ergo IQ2_XXS + ReLU^2 + Ergo-dspark",
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 70.0,
        "require_fidelity_metrics": True,
    },
}


def _opt_float(metrics: Dict[str, Any], key: str) -> Optional[float]:
    val = metrics.get(key)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return fval


def effective_ppl_delta_pct(metrics: Dict[str, Any]) -> Optional[float]:
    delta = _opt_float(metrics, "ppl_delta_pct")
    if delta is not None:
        return delta
    ppl = _opt_float(metrics, "ppl_wikitext2")
    ref = _opt_float(metrics, "ppl_ref")
    if ppl is not None and ref is not None and ref > 0.0:
        return round(100.0 * (ppl - ref) / ref, 3)
    return None


def compute_fidelity_factor(metrics: Dict[str, Any]) -> Tuple[float, bool]:
    """Return (fidelity_factor in [0.0, 1.0], measured_flag).

    Formula:
      f_kld = exp(-2.0 * kld_mean)                      if kld_mean present else 1.0
      f_ppl = max(0.5, 1.0 - max(0.0, ppl_delta) / 20)  if ppl_delta present else 1.0
      fidelity_factor = min(1.0, f_kld * f_ppl)
    """
    kld = _opt_float(metrics, "kld_mean")
    ppl_delta = effective_ppl_delta_pct(metrics)
    measured = False
    f_kld = 1.0
    f_ppl = 1.0
    if kld is not None and kld >= 0.0:
        f_kld = math.exp(-2.0 * kld)
        measured = True
    if ppl_delta is not None:
        f_ppl = max(0.5, 1.0 - max(0.0, ppl_delta) / 20.0)
        measured = True
    return round(max(0.0, min(1.0, f_kld * f_ppl)), 4), measured


def compute_iq_speed(track: str, score: float, metrics: Dict[str, Any]) -> Dict[str, Any]:
    spec = TRACKS.get(track, {})
    ff, ff_measured = compute_fidelity_factor(metrics)
    q_idx = _opt_float(metrics, "quality_index")
    if q_idx is None:
        q_idx = _opt_float(spec, "ref_quality_index")
    c1 = _fnum(metrics, "c1_decode")
    eff_q = round(q_idx * ff, 2) if q_idx is not None else None
    iq_c1 = round((eff_q / 100.0) * c1, 3) if eff_q is not None else None
    iq_score = round((eff_q / 100.0) * float(score), 3) if eff_q is not None else None
    return {
        "fidelity_factor": ff,
        "fidelity_measured": ff_measured,
        "quality_index": q_idx,
        "eff_quality": eff_q,
        "iq_c1": iq_c1,
        "iq_score": iq_score,
    }


def compute_pareto(summary: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute Intelligence x Speed and 2D Pareto dominance over (c1_decode, eff_quality)."""
    items: List[Dict[str, Any]] = []
    for track, info in summary.items():
        best = info["best"]
        m = best.get("metrics", {})
        spec = TRACKS.get(track, {})
        iq = compute_iq_speed(track, float(best["score"]), m)
        items.append(
            {
                "track": track,
                "model": best.get("model", spec.get("model", "unknown")),
                "crate": spec.get("crate", "-"),
                "quant_tier": m.get("quant_tier") or spec.get("quant_tier") or "-",
                "quant_bpw": _opt_float(m, "quant_bpw"),
                "memory_tier": spec.get("memory_tier", "-"),
                "run": best["run"],
                "commit": best["commit"],
                "score": float(best["score"]),
                "c1_decode": _fnum(m, "c1_decode"),
                "kld_mean": _opt_float(m, "kld_mean"),
                "ppl_delta_pct": effective_ppl_delta_pct(m),
                "logit_cos": _opt_float(m, "logit_cos"),
                "top1_agree_pct": _opt_float(m, "top1_agree_pct"),
                **iq,
                "pareto_optimal": None,
                "dominated_by": [],
            }
        )

    scored = [it for it in items if it["c1_decode"] > 0.0 and it["eff_quality"] is not None]
    for it in scored:
        doms: List[str] = []
        for other in scored:
            if other["track"] == it["track"]:
                continue
            if (
                other["c1_decode"] >= it["c1_decode"]
                and other["eff_quality"] >= it["eff_quality"]
                and (other["c1_decode"] > it["c1_decode"] or other["eff_quality"] > it["eff_quality"])
            ):
                doms.append(other["track"])
        it["dominated_by"] = sorted(doms)
        it["pareto_optimal"] = len(doms) == 0

    items.sort(
        key=lambda x: (
            0 if x["pareto_optimal"] is True else (1 if x["pareto_optimal"] is False else 2),
            -(x["iq_c1"] if x["iq_c1"] is not None else -1.0),
            -x["score"],
            x["track"],
        )
    )
    return items


def _fnum(metrics: Dict[str, Any], key: str) -> float:
    val = metrics.get(key)
    if val is None:
        return 0.0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


def compute_score(track: str, metrics: Dict[str, Any]) -> Optional[float]:
    spec = TRACKS.get(track)
    if spec is None:
        return None
    formula = spec["formula"]
    c1 = _fnum(metrics, "c1_decode")
    c4 = _fnum(metrics, "c4_aggregate")
    c8 = _fnum(metrics, "c8_aggregate")
    p4k = _fnum(metrics, "prefill_4096")
    p32k = _fnum(metrics, "prefill_32000")
    if p32k == 0.0:
        p32k = _fnum(metrics, "prefill_32768")
    if formula == "hy4":
        raw = 0.45 * c1 + 0.25 * c4 + 0.15 * c8 + 0.15 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    if formula == "dsv41":
        raw = 0.50 * c1 + 0.30 * c4 + 0.20 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    return None


def load_entries(path: Path) -> List[Tuple[int, Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"frontier file not found: {path}")
    out: List[Tuple[int, Dict[str, Any]]] = []
    text = path.read_text(encoding="utf-8")
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{idx}: expected JSON object")
        out.append((idx, obj))
    return out


def _validate_fidelity_metrics(
    prefix: str,
    run: str,
    status: Any,
    spec: Dict[str, Any],
    metrics: Dict[str, Any],
    require_fidelity: bool,
) -> List[str]:
    errs: List[str] = []

    def _check_num(key: str, lo: Optional[float] = None, hi: Optional[float] = None, strict_lo: bool = False) -> Optional[float]:
        if key not in metrics or metrics[key] is None:
            return None
        v = metrics[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            errs.append(f"{prefix}: metric '{key}' must be a finite number")
            return None
        fv = float(v)
        if lo is not None and ((strict_lo and fv <= lo) or (not strict_lo and fv < lo)):
            cmp_op = ">" if strict_lo else ">="
            errs.append(f"{prefix}: metric '{key}' must be {cmp_op} {lo} (got {fv})")
        if hi is not None and fv > hi:
            errs.append(f"{prefix}: metric '{key}' must be <= {hi} (got {fv})")
        return fv

    kld_mean = _check_num("kld_mean", lo=0.0)
    _check_num("kld_p99", lo=0.0)
    ppl = _check_num("ppl_wikitext2", lo=0.0, strict_lo=True)
    ppl_ref = _check_num("ppl_ref", lo=0.0, strict_lo=True)
    ppl_delta = _check_num("ppl_delta_pct")
    logit_cos = _check_num("logit_cos", lo=-1.0, hi=1.0)
    top1_agree = _check_num("top1_agree_pct", lo=0.0, hi=100.0)
    _check_num("quality_index", lo=0.0, hi=100.0)
    _check_num("quant_bpw", lo=0.0, strict_lo=True)
    _check_num("zone_b_spill_gib", lo=0.0)
    _check_num("gguf_evicted_gib", lo=0.0)
    _check_num("r4_hit_pct", lo=0.0, hi=100.0)
    _check_num("optane_read_gb_s", lo=0.0)

    if "quant_tier" in metrics and metrics["quant_tier"] is not None:
        if not isinstance(metrics["quant_tier"], str) or not metrics["quant_tier"].strip():
            errs.append(f"{prefix}: metric 'quant_tier' must be a non-empty string")

    if ppl is not None and ppl_ref is not None and ppl_delta is not None:
        expected_delta = 100.0 * (ppl - ppl_ref) / ppl_ref
        if abs(ppl_delta - expected_delta) > PPL_DELTA_EPSILON:
            errs.append(
                f"{prefix}: ppl_delta_pct {ppl_delta:.3f}% != computed {expected_delta:.3f}% "
                f"from ppl_wikitext2={ppl} and ppl_ref={ppl_ref}"
            )

    if status != "accepted":
        return errs

    eff_ppl_delta = ppl_delta
    if eff_ppl_delta is None and ppl is not None and ppl_ref is not None:
        eff_ppl_delta = 100.0 * (ppl - ppl_ref) / ppl_ref

    kld_max = spec.get("kld_max")
    if kld_mean is not None and kld_max is not None and kld_mean > float(kld_max):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches quant-fidelity KLD cap ({kld_mean:.4f} > {float(kld_max):.4f})"
        )

    ppl_max = spec.get("ppl_delta_max_pct")
    if eff_ppl_delta is not None and ppl_max is not None and eff_ppl_delta > float(ppl_max):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches quant-fidelity PPL delta cap "
            f"({eff_ppl_delta:.2f}% > {float(ppl_max):.2f}%)"
        )

    cos_min = spec.get("logit_cos_min")
    if logit_cos is not None and cos_min is not None and logit_cos < float(cos_min):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches logit cosine floor ({logit_cos:.4f} < {float(cos_min):.4f})"
        )

    top1_min = spec.get("top1_agree_min")
    if top1_agree is not None and top1_min is not None and top1_agree < float(top1_min):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches top-1 agreement floor ({top1_agree:.1f}% < {float(top1_min):.1f}%)"
        )

    if require_fidelity or bool(spec.get("require_fidelity_metrics", False)):
        has_fid = (kld_mean is not None) or (eff_ppl_delta is not None) or (logit_cos is not None)
        if not has_fid:
            errs.append(
                f"{prefix}: accepted run {run!r} requires at least one quant-fidelity metric "
                "(kld_mean, ppl_delta_pct or ppl_wikitext2+ppl_ref, or logit_cos)"
            )

    return errs


def validate_entries(
    rows: List[Tuple[int, Dict[str, Any]]],
    tolerance: float = 0.0,
    require_fidelity: bool = False,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    errors: List[str] = []
    seen_keys: set = set()
    best_by_track: Dict[str, Dict[str, Any]] = {}
    counts_by_track: Dict[str, Dict[str, int]] = {}

    required_str = ("ts", "track", "model", "run", "commit", "status")

    for lineno, entry in rows:
        prefix = f"line {lineno}"
        for key in required_str:
            val = entry.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: missing/empty string field '{key}'")

        status = entry.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"{prefix}: invalid status {status!r}; expected one of {VALID_STATUSES}")

        gates_ok = entry.get("gates_ok")
        if not isinstance(gates_ok, bool):
            errors.append(f"{prefix}: 'gates_ok' must be boolean")

        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            errors.append(f"{prefix}: 'score' must be a finite number")
            score_f = None
        else:
            score_f = float(score)
            if score_f < 0.0:
                errors.append(f"{prefix}: 'score' must be non-negative (got {score_f})")

        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}: 'metrics' must be an object")
            metrics = {}

        track = entry.get("track") if isinstance(entry.get("track"), str) else ""
        run = entry.get("run") if isinstance(entry.get("run"), str) else ""
        if track and run:
            key_pair = (track, run)
            if key_pair in seen_keys:
                errors.append(f"{prefix}: duplicate (track, run) = ({track!r}, {run!r})")
            seen_keys.add(key_pair)

        if track and score_f is not None and isinstance(metrics, dict):
            expected = compute_score(track, metrics)
            if expected is not None and abs(score_f - expected) > SCORE_EPSILON:
                errors.append(
                    f"{prefix}: score {score_f:.3f} != formula score {expected:.3f} for track {track!r}"
                )

        spec = TRACKS.get(track, {})
        if isinstance(metrics, dict):
            errors.extend(
                _validate_fidelity_metrics(prefix, run, status, spec, metrics, require_fidelity)
            )

        if status == "accepted":
            if gates_ok is not True:
                errors.append(f"{prefix}: accepted run {run!r} has gates_ok={gates_ok!r}")
            vram = metrics.get("peak_vram_mib")
            if isinstance(vram, (int, float)) and not isinstance(vram, bool) and float(vram) > VRAM_CAP_MIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches VRAM cap ({vram} > {VRAM_CAP_MIB} MiB)"
                )
            ram = metrics.get("peak_sys_ram_gib")
            if isinstance(ram, (int, float)) and not isinstance(ram, bool) and float(ram) > SYS_RAM_CAP_GIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches SysRAM cap ({ram} > {SYS_RAM_CAP_GIB} GiB)"
                )
            opt_c = metrics.get("optane_max_media_c")
            if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool) and float(opt_c) >= OPTANE_TEMP_CAP_C:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches Optane temp cap ({opt_c} >= {OPTANE_TEMP_CAP_C} C)"
                )
            dimm_c = metrics.get("ddr4_dimm_max_c")
            if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool) and float(dimm_c) >= DDR4_DIMM_TEMP_CAP_C:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches DDR4 DIMM temp cap ({dimm_c} >= {DDR4_DIMM_TEMP_CAP_C} C)"
                )
            if "optane_all_ok" in metrics and metrics["optane_all_ok"] is not True:
                errors.append(
                    f"{prefix}: accepted run {run!r} failed Optane DIMM health gate (optane_all_ok={metrics['optane_all_ok']!r})"
                )
            if bool(spec.get("require_engram", False)) and metrics.get("engram_enabled") is False:
                errors.append(
                    f"{prefix}: accepted run {run!r} disabled mandatory Engram/PLE/N-gram table (engram_enabled=false)"
                )
            zb_cap = spec.get("zone_b_spill_max_gib")
            zb_val = metrics.get("zone_b_spill_gib")
            if (
                zb_cap is not None
                and isinstance(zb_val, (int, float))
                and not isinstance(zb_val, bool)
                and float(zb_val) > float(zb_cap)
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches Zone-B spill cap ({zb_val} > {zb_cap} GiB)"
                )
            opt_bw_cap = spec.get("optane_read_max_gb_s")
            opt_bw_val = metrics.get("optane_read_gb_s")
            if (
                opt_bw_cap is not None
                and isinstance(opt_bw_val, (int, float))
                and not isinstance(opt_bw_val, bool)
                and float(opt_bw_val) > float(opt_bw_cap)
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches sustained Optane thermal BW cap "
                    f"({opt_bw_val} > {opt_bw_cap} GB/s)"
                )

        if track:
            counts = counts_by_track.setdefault(track, {"baseline": 0, "accepted": 0, "rejected": 0})
            if status in counts:
                counts[status] += 1

        if track and status in ("baseline", "accepted") and score_f is not None:
            prev = best_by_track.get(track)
            if prev is not None:
                prev_score = float(prev["score"])
                if score_f + tolerance < prev_score:
                    errors.append(
                        f"{prefix}: monotonic regression on track {track!r}: "
                        f"{run!r} score {score_f:.3f} < previous frontier {prev['run']!r} ({prev_score:.3f})"
                    )
                else:
                    best_by_track[track] = entry
            else:
                best_by_track[track] = entry

    summary: Dict[str, Dict[str, Any]] = {}
    for track, best in best_by_track.items():
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        pct = round(100.0 * float(best["score"]) / float(ceiling), 1) if ceiling else None
        summary[track] = {
            "best": best,
            "counts": counts_by_track.get(track, {}),
            "ceiling_score": ceiling,
            "ceiling_pct": pct,
        }
    return errors, summary


def ledger_row_to_metrics(row: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    metrics: Dict[str, Any] = {}
    mapping = (
        ("c1_decode", "c1_decode"),
        ("sustained_c1", "sustained_c1"),
        ("c4_aggregate", "c4_aggregate"),
        ("c8_aggregate", "c8_aggregate"),
        ("prefill_4096", "prefill_4096"),
        ("prefill_32000", "prefill_32000"),
        ("ttft_short_ms", "ttft_short_ms"),
        ("startup_s", "startup_s"),
        ("peak_vram_mib", "peak_vram_mib"),
        ("peak_sys_ram_gib", "peak_sys_ram_gib"),
    )
    for src, dst in mapping:
        val = row.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            metrics[dst] = round(float(val), 3)
    if "sustained_c1" not in metrics and isinstance(row.get("sustained_c1_decode"), (int, float)):
        metrics["sustained_c1"] = round(float(row["sustained_c1_decode"]), 3)
    if "prefill_32000" not in metrics and isinstance(row.get("prefill_32768"), (int, float)):
        metrics["prefill_32000"] = round(float(row["prefill_32768"]), 3)
    hw_end = row.get("hw_end")
    if isinstance(hw_end, dict):
        opt_c = hw_end.get("optane_max_media_c")
        if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool):
            metrics["optane_max_media_c"] = round(float(opt_c), 1)
        dimm_c = hw_end.get("ddr4_dimm_max_c")
        if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool):
            metrics["ddr4_dimm_max_c"] = round(float(dimm_c), 1)
        if isinstance(hw_end.get("optane_all_ok"), bool):
            metrics["optane_all_ok"] = hw_end["optane_all_ok"]
    srv_metrics = row.get("metrics")
    if isinstance(srv_metrics, dict):
        for k in ("vram_hit_pct", "spec_accept_rate_pct", "r4_hit_pct", "optane_read_gb_s", "zone_b_spill_gib", "gguf_evicted_gib"):
            v = srv_metrics.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[k] = round(float(v), 2)
    fidelity_src = row.get("fidelity") if isinstance(row.get("fidelity"), dict) else row
    for fk, digits in (
        ("kld_mean", 5),
        ("kld_p99", 5),
        ("ppl_wikitext2", 4),
        ("ppl_ref", 4),
        ("ppl_delta_pct", 3),
        ("logit_cos", 5),
        ("top1_agree_pct", 2),
        ("quality_index", 2),
        ("quant_bpw", 3),
    ):
        fv = fidelity_src.get(fk)
        if fv is None and fidelity_src is not row:
            fv = row.get(fk)
        if isinstance(fv, (int, float)) and not isinstance(fv, bool):
            metrics[fk] = round(float(fv), digits)
    qt = fidelity_src.get("quant_tier") or row.get("quant_tier")
    if isinstance(qt, str) and qt.strip():
        metrics["quant_tier"] = qt.strip()
    if isinstance(row.get("engram_enabled"), bool):
        metrics["engram_enabled"] = row["engram_enabled"]
    gates_ok = bool(row.get("ok", False))
    return metrics, gates_ok


def record_entry(
    frontier_path: Path,
    track: str,
    run: str,
    commit: str,
    status: str,
    metrics: Dict[str, Any],
    gates_ok: bool,
    score: Optional[float] = None,
    model: Optional[str] = None,
    notes: str = "",
    source: str = "",
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    if score is None:
        computed = compute_score(track, metrics)
        if computed is None:
            raise ValueError(f"unknown track {track!r}: explicit --score is required")
        score = computed
    if model is None:
        spec = TRACKS.get(track)
        model = spec["model"] if spec else "unknown"
    if ts is None:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    entry: Dict[str, Any] = {
        "ts": ts,
        "track": track,
        "model": model,
        "run": run,
        "commit": commit,
        "status": status,
        "score": round(float(score), 3),
        "gates_ok": bool(gates_ok),
        "metrics": metrics,
    }
    if notes:
        entry["notes"] = notes
    if source:
        entry["source"] = source

    existing: List[Tuple[int, Dict[str, Any]]] = []
    if frontier_path.exists():
        existing = load_entries(frontier_path)
    next_lineno = (existing[-1][0] + 1) if existing else 1
    errors, _ = validate_entries(existing + [(next_lineno, entry)])
    if errors:
        raise ValueError("frontier validation failed:\n  " + "\n  ".join(errors))

    frontier_path.parent.mkdir(parents=True, exist_ok=True)
    with frontier_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(", ", ": "), sort_keys=False) + "\n")
    return entry


def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return "-"
    return f"{float(val):.{digits}f}{suffix}"


def render_markdown(rows: List[Tuple[int, Dict[str, Any]]]) -> str:
    _, summary = validate_entries(rows)
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        by_track.setdefault(entry["track"], []).append(entry)

    ordered_tracks: List[str] = [t for t in TRACKS if t in by_track]
    for t in sorted(by_track):
        if t not in ordered_tracks:
            ordered_tracks.append(t)

    lines: List[str] = [
        "# Tiberius-Infer Performance Frontier",
        "",
        "Generated from [`FRONTIER.jsonl`](FRONTIER.jsonl) via `./scripts/frontier.py render`.",
        "Monotonic non-regression is enforced by `./scripts/frontier.py check` across all `baseline` and `accepted` entries per track.",
        "",
        "## Reward Functions",
        "",
        "- **Hy4-Flash / Pure-VRAM & Zone-A MoE (`hy4` formula)**: `score = 0.45*c1 + 0.25*c4 + 0.15*c8 + 0.15*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        "- **DeepSeek-V4.1-Flash / 3-Tier Optane MoE (`dsv41` formula)**: `score = 0.50*c1 + 0.30*c4 + 0.20*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        "- **Intelligence x Speed**: `fidelity_factor = min(1, exp(-2*kld_mean) * max(0.5, 1 - max(0, ppl_delta_pct)/20))`, `eff_quality = quality_index * fidelity_factor`, `iq_c1 = (eff_quality / 100) * c1`.",
        f"- **Hard Watchdog Caps** (`accepted` runs): `peak_vram_mib <= {VRAM_CAP_MIB:.0f} MiB`, `peak_sys_ram_gib <= {SYS_RAM_CAP_GIB:.1f} GiB`, `optane_max_media_c < {OPTANE_TEMP_CAP_C:.0f} C`, `ddr4_dimm_max_c < {DDR4_DIMM_TEMP_CAP_C:.0f} C`, `gates_ok == true`, plus per-track KLD/PPL/cosine/Zone-B/Engram gates.",
        "",
        "## Current Frontier Summary",
        "",
        "| Track | Best Run | Commit | Score | % Ceiling | c=1 (tok/s) | c=4 agg | c=8 agg | 4K prefill | 32K prefill | VRAM (MiB) | SysRAM (GiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for track in ordered_tracks:
        info = summary.get(track)
        if not info:
            continue
        best = info["best"]
        m = best.get("metrics", {})
        pct = f"{info['ceiling_pct']:.1f}%" if info["ceiling_pct"] is not None else "-"
        lines.append(
            f"| `{track}` | `{best['run']}` | `{best['commit']}` | **{best['score']:.3f}** | {pct} | "
            f"{_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | {_fmt(m.get('c8_aggregate'))} | "
            f"{_fmt(m.get('prefill_4096'), digits=1)} | {_fmt(m.get('prefill_32000'), digits=1)} | "
            f"{_fmt(m.get('peak_vram_mib'), digits=0)} | {_fmt(m.get('peak_sys_ram_gib'))} |"
        )

    pareto_rows = compute_pareto(summary)
    has_fidelity = any(
        (r["kld_mean"] is not None)
        or (r["ppl_delta_pct"] is not None)
        or (r["quality_index"] is not None)
        for r in pareto_rows
    )
    if has_fidelity:
        lines.extend(
            [
                "",
                "## Quant-Fidelity & Intelligence x Speed Pareto",
                "",
                "| Track | Quant | c=1 | KLD | PPL Delta | Cos | Quality | Eff Quality | IQ x c=1 | Pareto |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for pr in pareto_rows:
            p_lbl = "FRONTIER" if pr["pareto_optimal"] is True else ("dominated" if pr["pareto_optimal"] is False else "-")
            lines.append(
                f"| `{pr['track']}` | `{pr['quant_tier']}` | {_fmt(pr['c1_decode'])} | "
                f"{_fmt(pr['kld_mean'], digits=4)} | {_fmt(pr['ppl_delta_pct'], '%', digits=2)} | "
                f"{_fmt(pr['logit_cos'], digits=4)} | {_fmt(pr['quality_index'], digits=1)} | "
                f"{_fmt(pr['eff_quality'], digits=1)} | {_fmt(pr['iq_c1'], digits=2)} | {p_lbl} |"
            )

    lines.extend(["", "## Track History", ""])
    for track in ordered_tracks:
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        ceil_desc = spec.get("ceiling_desc", "")
        lines.append(f"### `{track}` — {label}")
        if ceiling is not None:
            lines.append(f"Physical ceiling score: **{ceiling:.3f}** ({ceil_desc})")
        lines.append("")
        lines.append("| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |")
        lines.append("| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        prev_frontier: Optional[float] = None
        for idx, entry in enumerate(by_track[track], start=1):
            m = entry.get("metrics", {})
            st = entry["status"]
            sc = float(entry["score"])
            if prev_frontier is None:
                delta_str = "base"
            else:
                delta = sc - prev_frontier
                delta_str = f"{delta:+.3f}"
            if st in ("baseline", "accepted"):
                prev_frontier = sc
            date_s = entry["ts"][:10]
            gates_s = "PASS" if entry.get("gates_ok") else "FAIL"
            notes_s = str(entry.get("notes", "")).replace("|", "/")
            lines.append(
                f"| {idx} | {date_s} | `{entry['run']}` | `{entry['commit']}` | `{st}` | "
                f"{sc:.3f} | {delta_str} | {_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | "
                f"{_fmt(m.get('c8_aggregate'))} | {_fmt(m.get('prefill_4096'), digits=1)} | "
                f"{_fmt(m.get('prefill_32000'), digits=1)} | {gates_s} | {notes_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_ascii_curve(
    rows: List[Tuple[int, Dict[str, Any]]],
    track_filter: Optional[str] = None,
    width: int = 56,
    height: int = 10,
) -> str:
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        t = entry["track"]
        if track_filter and t != track_filter:
            continue
        by_track.setdefault(t, []).append(entry)

    if not by_track:
        return "(no matching frontier entries)\n"

    blocks: List[str] = []
    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]
    for track in ordered_tracks:
        entries = by_track[track]
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        scores = [float(e["score"]) for e in entries]
        hi = max(scores + ([float(ceiling)] if ceiling is not None else [1.0]))
        lo = min(0.0, min(scores))
        span = max(hi - lo, 1e-6)

        grid = [[" " for _ in range(width)] for _ in range(height)]

        if ceiling is not None:
            cy = height - 1 - int(round((float(ceiling) - lo) / span * (height - 1)))
            cy = max(0, min(height - 1, cy))
            for x in range(width):
                grid[cy][x] = "-"

        n = len(entries)
        pts: List[Tuple[int, int, str]] = []
        for idx, e in enumerate(entries):
            x = int(round(idx / max(n - 1, 1) * (width - 1))) if n > 1 else 0
            y = height - 1 - int(round((float(e["score"]) - lo) / span * (height - 1)))
            y = max(0, min(height - 1, y))
            ch = "x" if e["status"] == "rejected" else ("*" if e["status"] == "accepted" else "o")
            pts.append((x, y, ch))

        accepted_pts = [(x, y) for (x, y, ch) in pts if ch != "x"]
        for i in range(1, len(accepted_pts)):
            x0, y0 = accepted_pts[i - 1]
            x1, y1 = accepted_pts[i]
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(1, steps):
                xi = int(round(x0 + (x1 - x0) * s / steps))
                yi = int(round(y0 + (y1 - y0) * s / steps))
                if grid[yi][xi] in (" ", "-"):
                    grid[yi][xi] = "."

        for x, y, ch in pts:
            grid[y][x] = ch

        accepted = [e for e in entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else entries[-1]
        pct = f" ({100.0 * float(best['score']) / float(ceiling):.1f}% ceiling)" if ceiling else ""
        header = f"=== {track}: best={best['score']:.3f}{pct} [{best['run']}] ==="
        out = [header]
        for r in range(height):
            val = hi - (r / max(height - 1, 1)) * span
            out.append(f"{val:6.1f} |{''.join(grid[r])}|")
        out.append("       +" + "-" * width + "+")
        out.append(f"       runs 1..{n}   legend: o=baseline *=accepted x=rejected ---=ceiling")
        blocks.append("\n".join(out))
    return "\n\n".join(blocks) + "\n"


def render_html_viewer(rows: List[Tuple[int, Dict[str, Any]]], track_filter: Optional[str] = None) -> str:
    entries = [e for _, e in rows if not track_filter or e["track"] == track_filter]
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_track.setdefault(e["track"], []).append(e)

    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]

    palette = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f97316", "#f472b6", "#2dd4bf"]
    cards_html: List[str] = []
    charts_html: List[str] = []

    for tidx, track in enumerate(ordered_tracks):
        t_entries = by_track[track]
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        color = palette[tidx % len(palette)]
        accepted = [e for e in t_entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else t_entries[-1]
        bm = best.get("metrics", {})
        pct = f"{100.0 * float(best['score']) / float(ceiling):.1f}%" if ceiling else "n/a"

        iq = compute_iq_speed(track, float(best["score"]), bm)
        fid_bits: List[str] = []
        if bm.get("kld_mean") is not None:
            fid_bits.append(f"KLD={_fmt(bm.get('kld_mean'), digits=4)}")
        ppl_d = effective_ppl_delta_pct(bm)
        if ppl_d is not None:
            fid_bits.append(f"dPPL={_fmt(ppl_d, '%', digits=2)}")
        if iq["iq_c1"] is not None:
            fid_bits.append(f"IQxC1={iq['iq_c1']:.2f}")
        fid_html = (
            f'<div class="card-metrics">{" | ".join(fid_bits)}</div>'
            if fid_bits
            else ""
        )

        cards_html.append(
            f'<div class="card" data-track="{html.escape(track)}">'
            f'<div class="card-track" style="color:{color}">{html.escape(track)}</div>'
            f'<div class="card-score">{float(best["score"]):.3f} <span class="card-pct">{pct}</span></div>'
            f'<div class="card-meta">{html.escape(best["run"])} @ {html.escape(best["commit"])}</div>'
            f'<div class="card-metrics">c1={_fmt(bm.get("c1_decode"))} | c4={_fmt(bm.get("c4_aggregate"))} | '
            f'4K={_fmt(bm.get("prefill_4096"), digits=0)} | 32K={_fmt(bm.get("prefill_32000"), digits=0)}</div>'
            f'{fid_html}'
            f'</div>'
        )

        svg_w, svg_h = 640, 240
        pad_l, pad_r, pad_t, pad_b = 54, 24, 20, 34
        plot_w = svg_w - pad_l - pad_r
        plot_h = svg_h - pad_t - pad_b
        max_y = max([float(e["score"]) for e in t_entries] + ([float(ceiling)] if ceiling else [1.0])) * 1.06
        min_y = 0.0
        n = len(t_entries)

        def sx(i: int) -> float:
            if n <= 1:
                return pad_l + plot_w * 0.5
            return pad_l + (i / (n - 1)) * plot_w

        def sy(val: float) -> float:
            return pad_t + plot_h - ((val - min_y) / max(max_y - min_y, 1e-6)) * plot_h

        svg_parts: List[str] = [
            f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" aria-label="{html.escape(track)} frontier curve">',
        ]
        for tick in range(5):
            yv = min_y + (max_y - min_y) * tick / 4.0
            yp = sy(yv)
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{svg_w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
                f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.1f}</text>'
            )

        if ceiling is not None:
            cy = sy(float(ceiling))
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{svg_w - pad_r}" y2="{cy:.1f}" '
                f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
                f'<text x="{svg_w - pad_r}" y="{cy - 5:.1f}" text-anchor="end" fill="#f87171" font-size="11">'
                f'Ceiling {float(ceiling):.2f}</text>'
            )

        acc_coords: List[str] = []
        area_coords: List[str] = []
        for idx, e in enumerate(t_entries):
            if e["status"] != "rejected":
                px, py = sx(idx), sy(float(e["score"]))
                acc_coords.append(f"{px:.1f},{py:.1f}")
                area_coords.append(f"{px:.1f},{py:.1f}")

        if len(acc_coords) >= 2:
            first_x = acc_coords[0].split(",")[0]
            last_x = acc_coords[-1].split(",")[0]
            base_y = f"{pad_t + plot_h:.1f}"
            poly = " ".join([f"{first_x},{base_y}"] + area_coords + [f"{last_x},{base_y}"])
            svg_parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.12"/>')
            svg_parts.append(
                f'<polyline points="{" ".join(acc_coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            )

        for idx, e in enumerate(t_entries):
            px, py = sx(idx), sy(float(e["score"]))
            m = e.get("metrics", {})
            tip = (
                f"{e['run']} ({e['status']}, {e['commit']}) | score={float(e['score']):.3f} | "
                f"c1={_fmt(m.get('c1_decode'))} c4={_fmt(m.get('c4_aggregate'))} c8={_fmt(m.get('c8_aggregate'))} "
                f"4K={_fmt(m.get('prefill_4096'), digits=1)} 32K={_fmt(m.get('prefill_32000'), digits=1)}"
            )
            if m.get("kld_mean") is not None:
                tip += f" | kld={_fmt(m.get('kld_mean'), digits=4)}"
            ppl_d_pt = effective_ppl_delta_pct(m)
            if ppl_d_pt is not None:
                tip += f" | dPPL={_fmt(ppl_d_pt, '%', digits=2)}"
            if m.get("quality_index") is not None:
                tip += f" | Q={_fmt(m.get('quality_index'), digits=1)}"
            if e.get("notes"):
                tip += f" | {e['notes']}"
            if e["status"] == "rejected":
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<line x1="{px - 4:.1f}" y1="{py - 4:.1f}" x2="{px + 4:.1f}" y2="{py + 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<line x1="{px - 4:.1f}" y1="{py + 4:.1f}" x2="{px + 4:.1f}" y2="{py - 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="transparent"/></g>'
                )
            else:
                fill = "#0f172a" if e["status"] == "baseline" else color
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{fill}" stroke="{color}" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/></g>'
                )
            if idx in (0, n - 1) or n <= 6:
                lbl = e["run"][:14]
                svg_parts.append(
                    f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">'
                    f'{html.escape(lbl)}</text>'
                )

        svg_parts.append("</svg>")
        charts_html.append(
            f'<section class="panel" data-track="{html.escape(track)}">'
            f'<div class="panel-head"><h2>{html.escape(label)} <code>{html.escape(track)}</code></h2>'
            f'<span class="pill" style="border-color:{color};color:{color}">best {float(best["score"]):.3f} ({pct})</span></div>'
            + "".join(svg_parts)
            + "</section>"
        )

    table_rows: List[str] = []
    for e in entries:
        m = e.get("metrics", {})
        st = e["status"]
        table_rows.append(
            f'<tr data-track="{html.escape(e["track"])}" class="st-{html.escape(st)}">'
            f'<td><code>{html.escape(e["track"])}</code></td>'
            f'<td>{html.escape(e["ts"][:10])}</td>'
            f'<td><code>{html.escape(e["run"])}</code></td>'
            f'<td><code>{html.escape(e["commit"])}</code></td>'
            f'<td><span class="badge badge-{html.escape(st)}">{html.escape(st)}</span></td>'
            f'<td class="num"><b>{float(e["score"]):.3f}</b></td>'
            f'<td class="num">{_fmt(m.get("c1_decode"))}</td>'
            f'<td class="num">{_fmt(m.get("c4_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("c8_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("prefill_4096"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("prefill_32000"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("peak_vram_mib"), digits=0)}</td>'
            f'<td>{html.escape(str(e.get("notes", "")))}</td></tr>'
        )

    filter_btns = ['<button class="fbtn active" data-filter="all">All tracks</button>'] + [
        f'<button class="fbtn" data-filter="{html.escape(t)}">{html.escape(t)}</button>'
        for t in ordered_tracks
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tiberius-infer Frontier Viewer</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }}
h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
.filters {{ display:flex; flex-wrap:wrap; gap:8px; }}
.fbtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:999px; cursor:pointer; font-size:12px; }}
.fbtn.active {{ background:#1e293b; border-color:#38bdf8; color:#38bdf8; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:20px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.card-track {{ font-size:12px; font-weight:600; font-family:ui-monospace,monospace; }}
.card-score {{ font-size:24px; font-weight:700; margin:4px 0; }}
.card-pct {{ font-size:12px; color:var(--muted); font-weight:500; }}
.card-meta,.card-metrics {{ font-size:12px; color:var(--muted); font-family:ui-monospace,monospace; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:24px; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.panel-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
.panel h2 {{ margin:0; font-size:15px; }}
.panel code {{ color:var(--muted); font-size:12px; }}
.pill {{ border:1px solid; border-radius:999px; padding:2px 9px; font-size:12px; font-family:ui-monospace,monospace; }}
.chart-svg {{ width:100%; height:auto; display:block; }}
.pt {{ cursor:pointer; }}
#tip {{ position:fixed; pointer-events:none; background:#020617; color:#f8fafc; border:1px solid #334155; padding:8px 10px; border-radius:6px; font:12px ui-monospace,monospace; max-width:460px; display:none; z-index:99; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:12px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
th {{ background:#0f172a; color:var(--muted); font-weight:600; }}
td.num,th.num {{ text-align:right; font-family:ui-monospace,monospace; }}
.badge {{ padding:2px 7px; border-radius:999px; font-size:11px; font-family:ui-monospace,monospace; }}
.badge-baseline {{ background:#1e293b; color:#cbd5e1; }}
.badge-accepted {{ background:#064e3b; color:#6ee7b7; }}
.badge-rejected {{ background:#450a0a; color:#fca5a5; }}
.hidden {{ display:none !important; }}
</style>
</head>
<body>
<header>
  <div><h1>tiberius-infer Frontier &amp; Loss-Curve Viewer</h1></div>
  <div class="filters">{"".join(filter_btns)}</div>
</header>
<div class="cards">{"".join(cards_html)}</div>
<div class="charts">{"".join(charts_html)}</div>
<table>
  <thead><tr><th>Track</th><th>Date</th><th>Run</th><th>Commit</th><th>Status</th><th class="num">Score</th><th class="num">c=1</th><th class="num">c=4</th><th class="num">c=8</th><th class="num">4K</th><th class="num">32K</th><th class="num">VRAM</th><th>Notes</th></tr></thead>
  <tbody>{"".join(table_rows)}</tbody>
</table>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('.pt').forEach(el => {{
  el.addEventListener('mouseenter', e => {{ tip.textContent = el.dataset.tip; tip.style.display = 'block'; }});
  el.addEventListener('mousemove', e => {{ tip.style.left = Math.min(window.innerWidth - 480, e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; }});
  el.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
}});
document.querySelectorAll('.fbtn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    document.querySelectorAll('[data-track]').forEach(el => {{
      el.classList.toggle('hidden', f !== 'all' && el.dataset.track !== f);
    }});
  }});
}});
</script>
</body>
</html>
"""


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ti_frontier_test_") as td:
        tmp = Path(td)
        fp = tmp / "FRONTIER.jsonl"
        md = tmp / "FRONTIER.md"
        html_out = tmp / "frontier.html"
        ledger_p = tmp / "ledger.jsonl"

        s_hy4 = compute_score("hy4-sq128-off", {"c1_decode": 14.41, "c4_aggregate": 21.08, "c8_aggregate": 25.04, "prefill_4096": 518.9, "prefill_32000": 451.3})
        assert s_hy4 == 19.149, f"unexpected hy4 score: {s_hy4}"
        s_dsv = compute_score("dsv41-iq2xxs", {"c1_decode": 29.94, "c4_aggregate": 36.62, "prefill_4096": 494.4, "prefill_32000": 459.6})
        assert s_dsv == 30.726, f"unexpected dsv41 score: {s_dsv}"
        s_http_off = compute_score("dsv41-http-off", {"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8})
        assert s_http_off == 23.367, f"unexpected dsv41-http-off score: {s_http_off}"
        s_http_hyb = compute_score("dsv41-http-hybrid", {"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9})
        assert s_http_hyb == 18.195, f"unexpected dsv41-http-hybrid score: {s_http_hyb}"

        ff_high_kld, ff_m = compute_fidelity_factor({"kld_mean": 0.5})
        assert ff_m is True and ff_high_kld < 0.5 and abs(ff_high_kld - round(math.exp(-1.0), 4)) < 1e-4, ff_high_kld

        record_entry(
            fp,
            track="hy4-sq128-off",
            run="base-1",
            commit="aaaa111",
            status="baseline",
            metrics={"c1_decode": 10.0, "c4_aggregate": 12.0, "c8_aggregate": 15.0, "prefill_4096": 200.0, "prefill_32000": 180.0, "peak_vram_mib": 19000.0},
            gates_ok=True,
            notes="baseline",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="acc-2",
            commit="bbbb222",
            status="accepted",
            metrics={"c1_decode": 14.0, "c4_aggregate": 20.0, "c8_aggregate": 24.0, "prefill_4096": 500.0, "prefill_32000": 440.0, "peak_vram_mib": 21100.0, "peak_sys_ram_gib": 135.0, "optane_max_media_c": 71.0},
            gates_ok=True,
            notes="improved",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="rej-3",
            commit="cccc333",
            status="rejected",
            metrics={"c1_decode": 11.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0},
            gates_ok=False,
            notes="regressed trial",
        )

        # Regression on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-reg",
                commit="dddd444",
                status="accepted",
                metrics={"c1_decode": 12.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0},
                gates_ok=True,
            )
            raise AssertionError("expected regression failure")
        except ValueError as exc:
            assert "monotonic regression" in str(exc), str(exc)

        # VRAM cap breach on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-vram",
                commit="eeee555",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, "peak_vram_mib": 21600.0},
                gates_ok=True,
            )
            raise AssertionError("expected VRAM cap failure")
        except ValueError as exc:
            assert "VRAM cap" in str(exc), str(exc)

        # gates_ok=False on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-gate",
                commit="ffff666",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0},
                gates_ok=False,
            )
            raise AssertionError("expected gates_ok failure")
        except ValueError as exc:
            assert "gates_ok" in str(exc), str(exc)

        # Score tampering MUST be caught
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-score",
                commit="1111777",
                status="accepted",
                score=99.0,
                metrics={"c1_decode": 15.0, "c4_aggregate": 21.0, "c8_aggregate": 25.0, "prefill_4096": 520.0, "prefill_32000": 460.0},
                gates_ok=True,
            )
            raise AssertionError("expected score mismatch failure")
        except ValueError as exc:
            assert "formula score" in str(exc), str(exc)

        # DDR4 DIMM temp cap, Optane health, mandatory Engram, Zone-B spill, and quant-fidelity gates
        for bad_name, bad_track, bad_metrics, needle in (
            (
                "bad-dimm",
                "hy4-sq128-off",
                {"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, "ddr4_dimm_max_c": 80.0},
                "DDR4 DIMM temp cap",
            ),
            (
                "bad-optane-health",
                "hy4-sq128-off",
                {"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, "optane_all_ok": False},
                "Optane DIMM health",
            ),
            (
                "bad-no-engram",
                "dsv41-http-off",
                {"c1_decode": 28.0, "c4_aggregate": 35.0, "prefill_4096": 800.0, "prefill_32000": 840.0, "engram_enabled": False},
                "Engram/PLE/N-gram",
            ),
            (
                "bad-missing-fid",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0},
                "quant-fidelity metric",
            ),
            (
                "bad-kld",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.09},
                "KLD cap",
            ),
            (
                "bad-ppl",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "ppl_wikitext2": 5.5, "ppl_ref": 5.0},
                "PPL delta cap",
            ),
            (
                "bad-ppl-tamper",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "ppl_wikitext2": 5.5, "ppl_ref": 5.0, "ppl_delta_pct": 0.5},
                "ppl_delta_pct",
            ),
            (
                "bad-cos",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "logit_cos": 0.91},
                "logit cosine floor",
            ),
            (
                "bad-top1",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.02, "top1_agree_pct": 65.0},
                "top-1 agreement floor",
            ),
            (
                "bad-zone-b",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.02, "zone_b_spill_gib": 1.2},
                "Zone-B spill cap",
            ),
            (
                "bad-optane-bw",
                "glm53-iq2xxs",
                {"c1_decode": 9.0, "c4_aggregate": 16.0, "prefill_4096": 400.0, "prefill_32000": 350.0, "kld_mean": 0.08, "optane_read_gb_s": 14.2},
                "Optane thermal BW cap",
            ),
            (
                "bad-dsv41-optane-bw",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.02, "optane_read_gb_s": 12.5},
                "Optane thermal BW cap",
            ),
        ):
            try:
                record_entry(
                    fp,
                    track=bad_track,
                    run=bad_name,
                    commit="dead999",
                    status="accepted",
                    metrics=bad_metrics,
                    gates_ok=True,
                )
                raise AssertionError(f"expected failure for {bad_name}")
            except ValueError as exc:
                assert needle in str(exc), f"{bad_name}: expected {needle!r} in {exc}"

        # Multi-model fidelity-gated accepted entries + 2D Pareto dominance check
        record_entry(
            fp,
            track="dsv41-iq3s-off",
            run="iq3s-dax-1",
            commit="aabb001",
            status="accepted",
            metrics={
                "c1_decode": 23.0,
                "c4_aggregate": 31.0,
                "prefill_4096": 790.0,
                "prefill_32000": 830.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 122.0,
                "optane_max_media_c": 71.0,
                "ddr4_dimm_max_c": 69.0,
                "optane_all_ok": True,
                "engram_enabled": True,
                "zone_b_spill_gib": 0.0,
                "kld_mean": 0.018,
                "ppl_wikitext2": 5.06,
                "ppl_ref": 5.00,
                "ppl_delta_pct": 1.2,
                "logit_cos": 0.985,
                "top1_agree_pct": 89.5,
                "quality_index": 76.0,
                "quant_bpw": 3.45,
                "quant_tier": "IQ3_S",
            },
            gates_ok=True,
            notes="Optane DAX + 110 GiB Zone-A _R4",
        )
        record_entry(
            fp,
            track="qwen4-35b-iq3s",
            run="qwen4-vram-1",
            commit="aabb002",
            status="accepted",
            metrics={
                "c1_decode": 110.0,
                "c4_aggregate": 240.0,
                "c8_aggregate": 320.0,
                "prefill_4096": 2400.0,
                "prefill_32000": 1800.0,
                "peak_vram_mib": 19200.0,
                "peak_sys_ram_gib": 12.0,
                "optane_max_media_c": 60.0,
                "kld_mean": 0.022,
                "ppl_delta_pct": 1.4,
                "logit_cos": 0.982,
                "top1_agree_pct": 87.0,
                "quality_index": 64.0,
                "quant_bpw": 3.55,
            },
            gates_ok=True,
            notes="Pure VRAM Qwen4-35B-A3B",
        )
        record_entry(
            fp,
            track="glm53-flash-iq4xs",
            run="glm53f-dom-1",
            commit="aabb003",
            status="accepted",
            metrics={
                "c1_decode": 20.0,
                "c4_aggregate": 28.0,
                "prefill_4096": 700.0,
                "prefill_32000": 680.0,
                "peak_vram_mib": 20500.0,
                "peak_sys_ram_gib": 115.0,
                "optane_max_media_c": 70.0,
                "zone_b_spill_gib": 0.0,
                "kld_mean": 0.030,
                "ppl_delta_pct": 1.8,
                "logit_cos": 0.981,
                "top1_agree_pct": 86.0,
                "quality_index": 62.0,
            },
            gates_ok=True,
            notes="Dominated by both dsv41-iq3s-off and qwen4-35b-iq3s",
        )

        # Ledger import helper (including fidelity & thermal fields)
        ledger_p.write_text(
            json.dumps({
                "name": "dsv-run-1",
                "ok": True,
                "c1_decode": 24.0,
                "c4_aggregate": 35.0,
                "prefill_4096": 480.0,
                "prefill_32000": 440.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 105.0,
                "hw_end": {"optane_max_media_c": 66.0, "ddr4_dimm_max_c": 64.0, "optane_all_ok": True},
                "fidelity": {"kld_mean": 0.04, "ppl_delta_pct": 2.1, "quality_index": 70.0},
            }) + "\n",
            encoding="utf-8",
        )
        lrow = json.loads(ledger_p.read_text(encoding="utf-8").strip())
        m, g_ok = ledger_row_to_metrics(lrow)
        assert m["ddr4_dimm_max_c"] == 64.0 and m["kld_mean"] == 0.04 and m["quality_index"] == 70.0, m
        record_entry(fp, track="dsv41-iq2xxs", run="dsv-run-1", commit="1234abc", status="baseline", metrics=m, gates_ok=g_ok)
        record_entry(
            fp,
            track="dsv41-http-off",
            run="http-off-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8, "peak_vram_mib": 20752.0, "peak_sys_ram_gib": 26.9, "optane_max_media_c": 71.0},
            gates_ok=True,
        )
        record_entry(
            fp,
            track="dsv41-http-hybrid",
            run="http-hyb-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9, "peak_vram_mib": 20836.0, "peak_sys_ram_gib": 25.5, "optane_max_media_c": 72.0, "spec_accept_rate_pct": 77.57},
            gates_ok=True,
        )

        rows = load_entries(fp)
        errs, summary = validate_entries(rows)
        assert not errs, f"unexpected errors: {errs}"
        assert "hy4-sq128-off" in summary and "dsv41-iq2xxs" in summary
        assert "dsv41-http-off" in summary and "dsv41-http-hybrid" in summary
        assert "dsv41-iq3s-off" in summary and "qwen4-35b-iq3s" in summary

        # --require-fidelity catches legacy accepted entries lacking fidelity metrics
        fid_errs, _ = validate_entries(rows, require_fidelity=True)
        assert any("quant-fidelity metric" in e for e in fid_errs), fid_errs

        # Verify 2D Pareto dominance on (c1_decode, eff_quality)
        pareto = {p["track"]: p for p in compute_pareto(summary)}
        assert pareto["dsv41-iq3s-off"]["pareto_optimal"] is True, pareto
        assert pareto["qwen4-35b-iq3s"]["pareto_optimal"] is True, pareto
        assert pareto["glm53-flash-iq4xs"]["pareto_optimal"] is False, pareto
        assert "dsv41-iq3s-off" in pareto["glm53-flash-iq4xs"]["dominated_by"], pareto

        md_text = render_markdown(rows)
        md.write_text(md_text, encoding="utf-8")
        assert "acc-2" in md_text and "rej-3" in md_text and "dsv-run-1" in md_text
        assert "http-off-base" in md_text and "http-hyb-base" in md_text
        assert "Quant-Fidelity & Intelligence x Speed Pareto" in md_text and "FRONTIER" in md_text

        ascii_out = render_ascii_curve(rows)
        assert "hy4-sq128-off" in ascii_out and "dsv41-iq2xxs" in ascii_out
        assert "dsv41-http-off" in ascii_out and "dsv41-http-hybrid" in ascii_out

        html_text = render_html_viewer(rows)
        html_out.write_text(html_text, encoding="utf-8")
        assert "<svg" in html_text and "<script src=" not in html_text and "<link href=" not in html_text
        assert "IQxC1=" in html_text

    print("frontier self-test PASSED (schema, monotonicity, caps, fidelity/Pareto, multi-model tracks, render, ASCII+HTML curve)")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(
        rows,
        tolerance=args.tolerance,
        require_fidelity=getattr(args, "require_fidelity", False),
    )
    if errors:
        print(f"FRONTIER CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"FRONTIER CHECK PASSED ({len(rows)} entries across {len(summary)} tracks):")
    for track, info in summary.items():
        b = info["best"]
        c = info["counts"]
        pct = f" ({info['ceiling_pct']:.1f}% ceiling)" if info["ceiling_pct"] is not None else ""
        print(
            f"  {track:22s} best={b['score']:6.3f}{pct:16s} run={b['run']} "
            f"[base={c.get('baseline',0)} acc={c.get('accepted',0)} rej={c.get('rejected',0)}]"
        )
    return 0


def cmd_pareto(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    pareto_rows = compute_pareto(summary)
    if args.json:
        print(json.dumps(pareto_rows, indent=2))
        return 0
    print(f"{'track':24s} {'quant':10s} {'c1':>7s} {'score':>7s} {'kld':>7s} {'dPPL%':>7s} {'effQ':>6s} {'IQxC1':>7s} {'pareto':10s}")
    for pr in pareto_rows:
        p_lbl = "FRONTIER" if pr["pareto_optimal"] is True else ("dominated" if pr["pareto_optimal"] is False else "unscored")
        print(
            f"{pr['track']:24s} {str(pr['quant_tier']):10s} {_fmt(pr['c1_decode']):>7s} {pr['score']:7.3f} "
            f"{_fmt(pr['kld_mean'], digits=4):>7s} {_fmt(pr['ppl_delta_pct'], digits=2):>7s} "
            f"{_fmt(pr['eff_quality'], digits=1):>6s} {_fmt(pr['iq_c1'], digits=2):>7s} {p_lbl:10s}"
        )
    return 0


def cmd_tracks(args: argparse.Namespace) -> int:
    filtered: Dict[str, Dict[str, Any]] = {}
    for name, spec in TRACKS.items():
        if args.crate and spec.get("crate") != args.crate:
            continue
        if args.tier and spec.get("memory_tier") != args.tier:
            continue
        filtered[name] = spec
    if args.json:
        print(json.dumps(filtered, indent=2))
        return 0
    print(f"{'track':24s} {'crate':12s} {'quant':11s} {'formula':7s} {'kld_max':>7s} {'dPPL':>6s} {'tier'}")
    for name, spec in filtered.items():
        kmax = _fmt(spec.get("kld_max"), digits=3)
        pmax = _fmt(spec.get("ppl_delta_max_pct"), "%", digits=1)
        print(
            f"{name:24s} {str(spec.get('crate', '-')):12s} {str(spec.get('quant_tier', '-')):11s} "
            f"{str(spec.get('formula', '-')):7s} {kmax:>7s} {pmax:>6s} {spec.get('memory_tier', '-')}"
        )
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    path = Path(args.file)
    metrics: Dict[str, Any] = {}
    gates_ok: bool = not args.gates_fail
    if args.from_ledger:
        lp = Path(args.from_ledger)
        found = None
        for line in lp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("name") == args.ledger_name:
                found = obj
        if found is None:
            print(f"ERROR: run {args.ledger_name!r} not found in {lp}", file=sys.stderr)
            return 1
        metrics, ledger_ok = ledger_row_to_metrics(found)
        if not args.gates_ok and not args.gates_fail:
            gates_ok = ledger_ok
    if args.metrics_json:
        extra = json.loads(args.metrics_json)
        if not isinstance(extra, dict):
            print("ERROR: --metrics-json must be a JSON object", file=sys.stderr)
            return 1
        metrics.update(extra)
    try:
        entry = record_entry(
            frontier_path=path,
            track=args.track,
            run=args.run,
            commit=args.commit,
            status=args.status,
            metrics=metrics,
            gates_ok=gates_ok,
            score=args.score,
            model=args.model,
            notes=args.notes or "",
            source=args.source or "",
            ts=args.ts,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"RECORDED {entry['track']} {entry['run']} ({entry['status']}) score={entry['score']:.3f}")
    if args.render:
        rows = load_entries(path)
        out_md = Path(args.md_out)
        out_md.write_text(render_markdown(rows), encoding="utf-8")
        print(f"RENDERED {out_md}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: refusing to render invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.write_text(render_markdown(rows), encoding="utf-8")
    print(f"Rendered {out} ({len(rows)} entries)")
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(render_ascii_curve(rows, track_filter=args.track, width=args.width, height=args.height), end="")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_viewer(rows, track_filter=args.track), encoding="utf-8")
        print(f"Wrote interactive HTML frontier viewer to {html_path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="tiberius-infer frontier & loss-curve tracker")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_chk = sub.add_parser("check", help="Validate FRONTIER.jsonl schema, caps, fidelity, and monotonicity")
    p_chk.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_chk.add_argument("--tolerance", type=float, default=0.0)
    p_chk.add_argument(
        "--require-fidelity",
        action="store_true",
        help="Require quant-fidelity metrics (kld_mean, ppl_delta_pct, or logit_cos) on all accepted runs",
    )

    p_rec = sub.add_parser("record", help="Append a verified run to FRONTIER.jsonl")
    p_rec.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_rec.add_argument("--track", required=True)
    p_rec.add_argument("--run", required=True)
    p_rec.add_argument("--commit", required=True)
    p_rec.add_argument("--status", choices=VALID_STATUSES, default="accepted")
    p_rec.add_argument("--score", type=float, default=None)
    p_rec.add_argument("--model", default=None)
    p_rec.add_argument("--metrics-json", default=None)
    p_rec.add_argument("--from-ledger", default=None)
    p_rec.add_argument("--ledger-name", default=None)
    p_rec.add_argument("--gates-ok", action="store_true")
    p_rec.add_argument("--gates-fail", action="store_true")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--source", default="")
    p_rec.add_argument("--ts", default=None)
    p_rec.add_argument("--render", action="store_true")
    p_rec.add_argument("--md-out", default=str(DEFAULT_MARKDOWN))

    p_ren = sub.add_parser("render", help="Regenerate FRONTIER.md from FRONTIER.jsonl")
    p_ren.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_ren.add_argument("--out", default=str(DEFAULT_MARKDOWN))

    p_cur = sub.add_parser("curve", help="Render ASCII frontier curves and optional HTML/SVG viewer")
    p_cur.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_cur.add_argument("--track", default=None)
    p_cur.add_argument("--width", type=int, default=56)
    p_cur.add_argument("--height", type=int, default=10)
    p_cur.add_argument("--html", default=None, help="Output path for self-contained SVG/HTML viewer")

    p_par = sub.add_parser("pareto", help="Compute Intelligence x Speed & quant-fidelity 2D Pareto frontier")
    p_par.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_par.add_argument("--json", action="store_true")

    p_trk = sub.add_parser("tracks", help="List registered multi-model frontier tracks and fidelity gates")
    p_trk.add_argument("--crate", default=None)
    p_trk.add_argument("--tier", default=None)
    p_trk.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "curve":
        return cmd_curve(args)
    if args.cmd == "pareto":
        return cmd_pareto(args)
    if args.cmd == "tracks":
        return cmd_tracks(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
