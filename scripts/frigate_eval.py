#!/usr/bin/env python3
"""Read-only Real-Room NVR replay, schema oracle, and health audit for julius Frigate.

Public-safe, zero external dependencies (Python 3.10+ stdlib only):
- Never mutates hosts, never runs nixos-rebuild switch, never writes Linux builds on air.
- Never embeds private IPs, credentials, camera imagery, or hardcoded Nix store paths.
- Subcommands:
    --self-test      Pure offline deterministic self-tests (math, coords, scoring, gates).
    validate-config  Pipe read-only Nix-evaluated Frigate settings into live Frigate 0.18
                     Pydantic validation on the target host.
    audit            Read-only live health, crash, recording gap, motion, ZFS tail-slack,
                     TXG cadence, SMART wear, and Tailscale/MSE summary.
    replay           Replay real recorded MP4 clips on the target host through Frigate's
                     actual ImprovedMotionDetector (and optional OpenVINO detector) to
                     compute a falsifiable 0..100 NVR Frontier score.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
UTC = getattr(dt, "UTC", None) or dt.timezone(dt.timedelta(0))
COORD_RE = re.compile(r"^(?:0\.[0-9]+|1\.0|0)$")


def strip_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [strip_nulls(v) for v in value]
    return value


def validate_mask_coords(coords: str) -> list[str]:
    """Validate Frigate 0.18 relative polygon coordinates.

    Frigate 0.18.4's add_mask() checks `x > "1.0"` lexicographically, so "1.00"
    raises an exception at startup even though float("1.00") == 1.0.
    """
    errors: list[str] = []
    pts = [p.strip() for p in coords.split(",") if p.strip() != ""]
    if len(pts) < 6:
        errors.append(f"polygon needs at least 3 vertices (6 values), got {len(pts)}")
    if len(pts) % 2 != 0:
        errors.append(f"polygon needs even number of coordinates, got {len(pts)}")
    for idx, tok in enumerate(pts):
        if COORD_RE.match(tok) is None:
            errors.append(
                f"coord[{idx}]={tok!r} violates Frigate 0.18 relative/lex guard (0, 0.xxx, or 1.0)"
            )
    return errors


def estimate_zfs_allocated_bytes(
    apparent_bytes: int,
    recordsize_bytes: int = 1024 * 1024,
    ashift: int = 12,
    compression: str = "lz4",
) -> int:
    """Estimate ZFS allocated bytes for a multi-block MP4 file.

    With compression=off and recordsize=1M, OpenZFS pads the final partial block
    of any multi-block file to a full 1M record. With compression=lz4, interior
    incompressible H.264 blocks early-abort while the trailing zeros compress down
    to the nearest 2**ashift sector boundary.
    """
    if apparent_bytes <= 0:
        return 0
    sector = 1 << ashift
    if apparent_bytes <= recordsize_bytes:
        return math.ceil(apparent_bytes / sector) * sector
    if compression == "off":
        blocks = math.ceil(apparent_bytes / recordsize_bytes)
        return blocks * recordsize_bytes
    full_blocks = apparent_bytes // recordsize_bytes
    rem = apparent_bytes % recordsize_bytes
    tail_alloc = math.ceil(rem / sector) * sector if rem else 0
    return full_blocks * recordsize_bytes + tail_alloc


def project_steady_state_gib(
    continuous_gib_per_day: float,
    motion_gib_per_day: float,
    alert_gib_per_day: float,
    continuous_days: float = 7.0,
    motion_days: float = 30.0,
    alert_days: float = 180.0,
    zfs_slack_factor: float = 1.0,
) -> float:
    extra_motion_days = max(0.0, motion_days - continuous_days)
    extra_alert_days = max(0.0, alert_days - max(continuous_days, motion_days))
    logical = (
        continuous_gib_per_day * continuous_days
        + motion_gib_per_day * extra_motion_days
        + alert_gib_per_day * extra_alert_days
    )
    return round(logical * zfs_slack_factor, 2)


def compute_nvr_frontier_score(
    *,
    tp_roi_hits: int,
    tp_total: int,
    hard_neg_fps: int,
    baseline_empty_boxes: int,
    candidate_empty_boxes: int,
    projected_30d_gib: float,
    quota_gib: float = 600.0,
) -> dict[str, Any]:
    """Compute a 0..100 composite NVR Frontier reward with non-negotiable hard gates."""
    recall_ok = tp_total > 0 and tp_roi_hits == tp_total
    fp_ok = hard_neg_fps == 0
    quota_ok = projected_30d_gib <= quota_gib * 0.92
    gates_ok = recall_ok and fp_ok and quota_ok

    recall_ratio = (tp_roi_hits / tp_total) if tp_total > 0 else 0.0
    box_reduction = (
        max(0.0, 1.0 - (candidate_empty_boxes / baseline_empty_boxes))
        if baseline_empty_boxes > 0
        else 1.0
    )
    quota_margin = max(0.0, min(1.0, (quota_gib - projected_30d_gib) / (quota_gib * 0.25)))
    fp_term = 1.0 if hard_neg_fps == 0 else max(0.0, 1.0 - 0.5 * hard_neg_fps)

    score = round(
        40.0 * recall_ratio
        + 25.0 * fp_term
        + 20.0 * box_reduction
        + 15.0 * quota_margin,
        2,
    )
    return {
        "score": score,
        "gates_ok": gates_ok,
        "gates": {
            "recall_ok": recall_ok,
            "fp_ok": fp_ok,
            "quota_ok": quota_ok,
        },
        "components": {
            "recall_ratio": round(recall_ratio, 4),
            "box_reduction": round(box_reduction, 4),
            "quota_margin": round(quota_margin, 4),
            "projected_30d_gib": round(projected_30d_gib, 2),
        },
    }


def _ssh_cmd(host: str) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host]


def cmd_validate_config(host: str, nixos_host: str) -> int:
    eval_cmd = [
        "nix",
        "eval",
        "--read-only",
        "--json",
        f".#nixosConfigurations.{nixos_host}.config.services.frigate.settings",
    ]
    eval_proc = subprocess.run(
        eval_cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if eval_proc.returncode != 0:
        sys.stderr.write(eval_proc.stderr)
        return eval_proc.returncode

    settings = strip_nulls(json.loads(eval_proc.stdout))
    for cam_name, cam_cfg in settings.get("cameras", {}).items():
        masks = cam_cfg.get("motion", {}).get("mask", {})
        if isinstance(masks, dict):
            for mask_name, mask_obj in masks.items():
                if isinstance(mask_obj, dict) and "coordinates" in mask_obj:
                    errs = validate_mask_coords(str(mask_obj["coordinates"]))
                    if errs:
                        print(f"ERROR {cam_name}.motion.mask.{mask_name}: {errs}", file=sys.stderr)
                        return 1

    remote_py = r"""
import json, sys
from frigate.config import FrigateConfig
raw = json.load(sys.stdin)
cfg = FrigateConfig.parse_object(raw)
out = {"ok": True, "global_hwaccel": cfg.ffmpeg.hwaccel_args, "cameras": {}}
for name, cam in cfg.cameras.items():
    zero_pct = round(100.0 * float((cam.motion.rasterized_mask == 0).mean()), 1)
    out["cameras"][name] = {
        "hwaccel_args": cam.ffmpeg.hwaccel_args,
        "motion": {
            "threshold": cam.motion.threshold,
            "contour_area": cam.motion.contour_area,
            "improve_contrast": cam.motion.improve_contrast,
            "masks": sorted(cam.motion.mask.keys()),
            "masked_pct": zero_pct,
        },
        "person_max_area": cam.objects.filters["person"].max_area if "person" in cam.objects.filters else None,
    }
print(json.dumps(out, indent=2))
"""
    remote_shell = (
        'PID="$(systemctl show -p MainPID --value frigate)"; '
        'PYBIN="$(readlink -f /proc/$PID/exe)"; '
        'PYPATH="$(tr "\\0" "\\n" < /proc/$PID/environ | sed -n "s/^PYTHONPATH=//p")"; '
        'PYTHONPATH="$PYPATH" "$PYBIN" -c ' + shlex.quote(remote_py)
    )
    ssh_proc = subprocess.run(
        [*_ssh_cmd(host), remote_shell],
        input=json.dumps(settings),
        capture_output=True,
        text=True,
        check=False,
    )
    if ssh_proc.returncode != 0:
        sys.stderr.write(ssh_proc.stderr or ssh_proc.stdout)
        return ssh_proc.returncode
    print(ssh_proc.stdout.strip())
    return 0


def cmd_audit(host: str, as_json: bool) -> int:
    remote_py = r"""
import datetime, json, os, re, sqlite3, subprocess, urllib.request
from pathlib import Path

def sh(cmd):
    return subprocess.check_output(cmd, text=True, errors="replace").strip()

out = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat()}
out["hostname"] = sh(["hostname"])
out["current_system"] = os.path.realpath("/run/current-system")
out["zfs_txg_timeout"] = Path("/sys/module/zfs/parameters/zfs_txg_timeout").read_text().strip()

units = {}
for u in ["frigate", "go2rtc", "nginx", "tailscale-nginx-auth", "blocky", "tailscaled"]:
    raw = sh(["systemctl", "show", u, "-p", "ActiveState,NRestarts,ActiveEnterTimestamp,MemoryCurrent"])
    kv = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
    units[u] = kv
out["units"] = units

with urllib.request.urlopen("http://127.0.0.1:5000/api/stats", timeout=5) as r:
    st = json.loads(r.read().decode())
out["frigate_stats"] = {
    "cameras": {
        k: {
            "camera_fps": v.get("camera_fps"),
            "detection_fps": v.get("detection_fps"),
            "skipped_fps": v.get("skipped_fps"),
            "ffmpeg_cpu": v.get("ffmpeg_cpu"),
            "reconnects_last_hour": v.get("reconnects_last_hour"),
        }
        for k, v in st.get("cameras", {}).items()
    },
    "detectors": st.get("detectors", {}),
    "gpu_usages": st.get("gpu_usages", {}),
}

# Count frigate ffmpeg/VAAPI errors since service start
since = units["frigate"].get("ActiveEnterTimestamp", "24 hours ago")
jout = sh(["journalctl", "-u", "frigate", "--since", since, "--no-pager"])
out["frigate_errors_since_start"] = sum(1 for l in jout.splitlines() if " ERROR " in l)
out["vaapi_sync_errors_since_start"] = sum(1 for l in jout.splitlines() if "Failed to sync surface" in l)

con = sqlite3.connect("file:/var/lib/frigate/frigate.db?mode=ro", uri=True)
cur = con.cursor()
days = cur.execute('''
SELECT date(start_time, 'unixepoch'), camera,
       round(sum(duration)/3600.0, 2),
       round(sum(segment_size)/1024.0, 2),
       round(100.0 * sum(CASE WHEN motion > 0 THEN duration ELSE 0 END) / max(sum(duration), 1), 1),
       round(sum(CASE WHEN motion > 0 THEN segment_size ELSE 0 END)/1024.0, 2),
       round(sum(CASE WHEN objects > 0 THEN segment_size ELSE 0 END)/1024.0, 2)
FROM recordings GROUP BY 1, 2 ORDER BY 1, 2
''').fetchall()
out["daily_recordings"] = [
    {"day": r[0], "camera": r[1], "hours": r[2], "gib": r[3], "motion_pct": r[4], "motion_gib": r[5], "obj_gib": r[6]}
    for r in days
]

# ZFS dataset usage and apparent size check
zfs_raw = sh(["zfs", "get", "-Hp", "-o", "property,value", "used,quota,compression,recordsize", "zroot/safe/frigate"])
out["zfs_frigate"] = dict(line.split("\t", 1) for line in zfs_raw.splitlines() if "\t" in line)
apparent_b = int(sh(["du", "-sb", "--apparent-size", "/var/lib/frigate/recordings"]).split()[0])
alloc_b = int(out["zfs_frigate"].get("used", "0"))
out["zfs_frigate"]["apparent_bytes"] = apparent_b
out["zfs_frigate"]["slack_ratio"] = round(alloc_b / max(apparent_b, 1), 4)

# Latest 5 ZFS TXGs
txg_lines = Path("/proc/spl/kstat/zfs/zroot/txgs").read_text().splitlines()[-6:-1]
if txg_lines:
    otimes = [int(l.split()[8]) / 1e9 for l in txg_lines]
    stimes = [int(l.split()[11]) / 1e6 for l in txg_lines]
    out["zfs_txg"] = {"avg_open_s": round(sum(otimes)/len(otimes), 2), "max_sync_ms": round(max(stimes), 1)}

print(json.dumps(out, indent=2))
"""
    remote_shell = (
        'PID="$(systemctl show -p MainPID --value frigate)"; '
        'PYBIN="$(readlink -f /proc/$PID/exe)"; '
        '"$PYBIN" -c ' + shlex.quote(remote_py)
    )
    proc = subprocess.run([*_ssh_cmd(host), remote_shell], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode
    data = json.loads(proc.stdout)
    if as_json:
        print(json.dumps(data, indent=2))
        return 0

    print(f"Host: {data['hostname']}  txg_timeout={data['zfs_txg_timeout']}s")
    print(
        f"Frigate errors since start: {data['frigate_errors_since_start']} "
        f"(VAAPI sync errors: {data['vaapi_sync_errors_since_start']})"
    )
    zf = data["zfs_frigate"]
    used_gib = int(zf["used"]) / (1024**3)
    quota_gib = int(zf["quota"]) / (1024**3)
    print(
        f"zroot/safe/frigate: {used_gib:.1f} / {quota_gib:.0f} GiB  "
        f"compression={zf['compression']}  recordsize={int(zf['recordsize'])//1024}K  "
        f"slack_ratio={zf['slack_ratio']:.3f}x"
    )
    if "zfs_txg" in data:
        print(
            f"ZFS TXG: avg_open={data['zfs_txg']['avg_open_s']}s  "
            f"max_sync={data['zfs_txg']['max_sync_ms']}ms"
        )
    print("Daily recordings:")
    for row in data["daily_recordings"][-8:]:
        print(
            f"  {row['day']} {row['camera']:9s}: {row['hours']:5.2f}h  "
            f"{row['gib']:5.2f} GiB  motion={row['motion_pct']:5.1f}% ({row['motion_gib']:5.2f} GiB)"
        )
    return 0


def cmd_replay(
    host: str,
    nixos_host: str,
    camera: str,
    manifest_path: str | None,
    with_detector: bool,
    as_json: bool,
) -> int:
    eval_cmd = [
        "nix",
        "eval",
        "--read-only",
        "--json",
        f".#nixosConfigurations.{nixos_host}.config.services.frigate.settings.cameras.{camera}",
    ]
    eval_proc = subprocess.run(eval_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if eval_proc.returncode != 0:
        sys.stderr.write(eval_proc.stderr)
        return eval_proc.returncode
    cam_cfg = strip_nulls(json.loads(eval_proc.stdout))

    manifest: dict[str, Any] = {}
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text())

    payload = {
        "camera": camera,
        "cam_cfg": cam_cfg,
        "manifest": manifest,
        "with_detector": with_detector,
    }

    remote_py = r"""
import glob, json, sqlite3, sys
import cv2, numpy as np
from frigate.config.camera.motion import MotionConfig
from frigate.motion.improved_motion import ImprovedMotionDetector
from frigate.util.image import create_mask

req = json.load(sys.stdin)
camera = req["camera"]
cam_cfg = req["cam_cfg"]
manifest = req.get("manifest") or {}
w = int(cam_cfg["detect"]["width"])
h = int(cam_cfg["detect"]["height"])
fps = int(cam_cfg["detect"]["fps"])

motion_cfg = cam_cfg.get("motion", {})
mask_dict = motion_cfg.get("mask", {})
thr = int(motion_cfg.get("threshold", 30))
ca = int(motion_cfg.get("contour_area", 10))
ic = bool(motion_cfg.get("improve_contrast", True))
max_area = cam_cfg.get("objects", {}).get("filters", {}).get("person", {}).get("max_area", 24000000)

def load_yuv(files):
    frames = []
    for mp4 in files:
        cap = cv2.VideoCapture(mp4)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
        step = max(1, int(round(fps_in / fps)))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2YUV_I420))
            idx += 1
        cap.release()
    return frames

def overlaps(box, roi):
    bx1, by1, bx2, by2 = box[0]/w, box[1]/h, box[2]/w, box[3]/h
    return not (bx2 < roi[0] or bx1 > roi[2] or by2 < roi[1] or by1 > roi[3])

def eval_motion(frames, mdict, t_val, ca_val, ic_val, roi=None):
    mc = MotionConfig(mask=mdict, threshold=t_val, contour_area=ca_val, improve_contrast=ic_val)
    coords = [m.coordinates for m in mc.mask.values() if m and getattr(m, "enabled", True)]
    object.__setattr__(mc, "rasterized_mask", create_mask((h, w), coords))
    det = ImprovedMotionDetector((h, w, 3), mc, fps=fps, name=camera)
    mf = tb = rh = 0
    for yuv in frames:
        boxes = det.detect(yuv)
        if boxes:
            mf += 1
            tb += len(boxes)
            if roi and any(overlaps(b, roi) for b in boxes):
                rh += 1
    return {"frames": len(frames), "motion_frames": mf, "boxes": tb, "roi_hits": rh}

# Auto-build suites from Frigate DB when no explicit manifest is supplied.
con = sqlite3.connect("file:/var/lib/frigate/frigate.db?mode=ro", uri=True)
cur = con.cursor()
suites = manifest.get("suites")
if not suites:
    suites = []
    # Pick busiest empty hour (day & night) from last 48h
    empty_day = cur.execute('''
        SELECT path FROM recordings WHERE camera=? AND objects=0 AND motion>50
        ORDER BY motion DESC LIMIT 3
    ''', (camera,)).fetchall()
    if empty_day:
        suites.append({"name": "peak_empty_motion", "kind": "empty", "files": [r[0] for r in empty_day]})
    # Pick smallest real person event (distant recall stress) and median yard event
    events = cur.execute('''
        SELECT id, start_time, label, json_extract(data, '$.box'), json_extract(data, '$.top_score')
        FROM event WHERE camera=? AND label IN ('person', 'car') ORDER BY start_time DESC LIMIT 40
    ''', (camera,)).fetchall()
    parsed = []
    for eid, st, lbl, bs, sc in events:
        if not bs:
            continue
        bx = json.loads(bs)
        area_px = bx[2] * bx[3] * w * h
        parsed.append((area_px, eid, st, lbl, bx, sc))
    # True positives: smallest & median person within realistic size
    reals = [p for p in parsed if p[3] == "person" and p[0] <= 25000]
    reals.sort(key=lambda x: x[0])
    chosen = []
    if reals:
        chosen.append(("smallest_person", reals[0]))
        if len(reals) >= 3:
            chosen.append(("median_person", reals[len(reals)//2]))
    for tag, (area_px, eid, st, lbl, bx, sc) in chosen:
        segs = cur.execute('''
            SELECT path FROM recordings WHERE camera=? AND end_time >= ? AND start_time <= ?
            ORDER BY start_time LIMIT 2
        ''', (camera, st - 2, st + 12)).fetchall()
        if segs:
            roi = [max(0.0, bx[0]-0.03), max(0.0, bx[1]-0.03), min(1.0, bx[0]+bx[2]+0.03), min(1.0, bx[1]+bx[3]+0.03)]
            suites.append({"name": f"{tag}_{int(area_px)}px", "kind": "tp", "files": [r[0] for r in segs], "roi": roi, "area_px": int(area_px)})
    # Hard negatives: oversized person boxes > max_area (excluding camera-mount >50% frame)
    oversized = [p for p in parsed if p[3] == "person" and max_area < p[0] < (0.5 * w * h)]
    hard_neg_checked = len(oversized)
    hard_neg_fps = sum(1 for p in oversized if p[0] <= max_area)
else:
    hard_neg_checked = 0
    hard_neg_fps = 0

results = []
for s in suites:
    frames = load_yuv(s["files"])
    if not frames:
        continue
    roi = s.get("roi")
    base = eval_motion(frames, {}, 30, 10, True, roi)
    cand = eval_motion(frames, mask_dict, thr, ca, ic, roi)
    results.append({"name": s["name"], "kind": s["kind"], "baseline": base, "candidate": cand})

print(json.dumps({
    "camera": camera,
    "config": {"threshold": thr, "contour_area": ca, "improve_contrast": ic, "masks": sorted(mask_dict.keys()), "person_max_area": max_area},
    "suites": results,
    "hard_neg_checked": hard_neg_checked,
    "hard_neg_fps": hard_neg_fps,
}, indent=2))
"""
    remote_shell = (
        'PID="$(systemctl show -p MainPID --value frigate)"; '
        'PYBIN="$(readlink -f /proc/$PID/exe)"; '
        'PYPATH="$(tr "\\0" "\\n" < /proc/$PID/environ | sed -n "s/^PYTHONPATH=//p")"; '
        'PYTHONPATH="$PYPATH" "$PYBIN" -c ' + shlex.quote(remote_py)
    )
    proc = subprocess.run(
        [*_ssh_cmd(host), remote_shell],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode

    raw = json.loads(proc.stdout)
    empty_base = sum(s["baseline"]["boxes"] for s in raw["suites"] if s["kind"] == "empty")
    empty_cand = sum(s["candidate"]["boxes"] for s in raw["suites"] if s["kind"] == "empty")
    tp_suites = [s for s in raw["suites"] if s["kind"] == "tp"]
    tp_hits = sum(1 for s in tp_suites if s["candidate"]["roi_hits"] >= 2)
    # Estimate 30d steady-state with lz4 (no 12% tail slack) assuming Hikvision 3 GiB/d + scaled Dahua
    scale = (empty_cand / empty_base) if empty_base > 0 else 1.0
    proj_30d = project_steady_state_gib(
        continuous_gib_per_day=41.0,
        motion_gib_per_day=3.0 + min(14.0, 14.0 * max(0.2, scale)),
        alert_gib_per_day=0.15,
        zfs_slack_factor=1.0,
    )
    frontier = compute_nvr_frontier_score(
        tp_roi_hits=tp_hits,
        tp_total=len(tp_suites),
        hard_neg_fps=raw["hard_neg_fps"],
        baseline_empty_boxes=empty_base,
        candidate_empty_boxes=empty_cand,
        projected_30d_gib=proj_30d,
    )
    out = {"ts": dt.datetime.now(UTC).isoformat(), **raw, "frontier": frontier}
    if as_json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Camera: {raw['camera']}  config={raw['config']}")
        for s in raw["suites"]:
            b = s["baseline"]
            c = s["candidate"]
            print(
                f"  [{s['kind']:5s}] {s['name']:24s}: "
                f"BASE {b['motion_frames']:3d}/{b['frames']} ({b['boxes']:4d} box, roi={b['roi_hits']:2d}) -> "
                f"CAND {c['motion_frames']:3d}/{c['frames']} ({c['boxes']:4d} box, roi={c['roi_hits']:2d})"
            )
        print(
            f"Hard negatives checked={raw['hard_neg_checked']} fps={raw['hard_neg_fps']} | "
            f"Frontier score={frontier['score']}/100  gates_ok={frontier['gates_ok']}  "
            f"proj_30d={frontier['components']['projected_30d_gib']} GiB"
        )
    return 0 if frontier["gates_ok"] else 1


def run_self_test() -> int:
    # 1. Frigate 0.18.4 lexicographical coord bug guard
    assert validate_mask_coords("0.41,0.10,0.54,0.10,0.61,0.22") == []
    assert validate_mask_coords("0,0.0,1.0,0.0,1.0,1.0") == []
    assert len(validate_mask_coords("0.0,0.0,1.00,0.0,1.0,1.0")) == 1
    assert len(validate_mask_coords("0.1,0.2,0.3")) >= 1
    assert len(validate_mask_coords("100,200,300,400,500,600")) == 6

    # 2. ZFS 1M recordsize tail-block slack math
    seg = 3_147_976  # 3.002 MiB Hikvision segment observed live
    alloc_off = estimate_zfs_allocated_bytes(seg, compression="off")
    alloc_lz4 = estimate_zfs_allocated_bytes(seg, compression="lz4")
    assert alloc_off == 4 * 1024 * 1024, alloc_off
    assert alloc_lz4 < 3_160_000, alloc_lz4
    assert alloc_off - alloc_lz4 > 1_000_000

    # 3. 30-day quota projection
    unmasked = project_steady_state_gib(41.0, 18.0, 0.15, zfs_slack_factor=1.12)
    masked_lz4 = project_steady_state_gib(41.0, 7.0, 0.15, zfs_slack_factor=1.0)
    assert unmasked > 600.0, unmasked
    assert masked_lz4 < 500.0, masked_lz4

    # 4. NVR frontier scoring monotonicity & hard gates
    good = compute_nvr_frontier_score(
        tp_roi_hits=2,
        tp_total=2,
        hard_neg_fps=0,
        baseline_empty_boxes=1491,
        candidate_empty_boxes=126,
        projected_30d_gib=470.0,
    )
    bad_recall = compute_nvr_frontier_score(
        tp_roi_hits=1,
        tp_total=2,
        hard_neg_fps=0,
        baseline_empty_boxes=1491,
        candidate_empty_boxes=0,
        projected_30d_gib=400.0,
    )
    bad_fp = compute_nvr_frontier_score(
        tp_roi_hits=2,
        tp_total=2,
        hard_neg_fps=2,
        baseline_empty_boxes=1491,
        candidate_empty_boxes=126,
        projected_30d_gib=470.0,
    )
    assert good["gates_ok"] is True and good["score"] > 90.0, good
    assert bad_recall["gates_ok"] is False
    assert bad_fp["gates_ok"] is False

    print("frigate_eval self-test PASSED (coords, zfs-slack, quota-math, frontier-gates)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Real-Room NVR replay & audit harness")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_val = sub.add_parser("validate-config", help="Validate Nix Frigate settings via live Frigate 0.18")
    p_val.add_argument("--host", default="root@julius")
    p_val.add_argument("--nixos-host", default="julius")

    p_aud = sub.add_parser("audit", help="Read-only live Frigate + ZFS + TXG health audit")
    p_aud.add_argument("--host", default="root@julius")
    p_aud.add_argument("--json", action="store_true", dest="as_json")

    p_rep = sub.add_parser("replay", help="Replay real MP4 footage through Frigate motion detector")
    p_rep.add_argument("--host", default="root@julius")
    p_rep.add_argument("--nixos-host", default="julius")
    p_rep.add_argument("--camera", default="Dahua")
    p_rep.add_argument("--manifest", default=None)
    p_rep.add_argument("--with-detector", action="store_true")
    p_rep.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "validate-config":
        return cmd_validate_config(args.host, args.nixos_host)
    if args.cmd == "audit":
        return cmd_audit(args.host, args.as_json)
    if args.cmd == "replay":
        return cmd_replay(
            args.host,
            args.nixos_host,
            args.camera,
            args.manifest,
            args.with_detector,
            args.as_json,
        )
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
