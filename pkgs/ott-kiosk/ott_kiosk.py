"""Lean 10-foot TV kiosk controller driving mpv over JSON IPC against ott-rs."""

from __future__ import annotations

import datetime
import glob
import http.server
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ott-kiosk] %(levelname)s %(message)s",
)
LOG = logging.getLogger("ott-kiosk")

CL_EPOCH_OFFSET = 2208988800
VIRTUAL_W = 1920
VIRTUAL_H = 1080
GUIDE_VISIBLE_ROWS = 11
BANNER_TTL_S = 5.5
DIGIT_TTL_S = 1.6
VOL_TTL_S = 2.5
GUIDE_REFRESH_S = 300.0
CATALOG_REFRESH_S = 1800.0
DEFAULT_STARTUP_TIMEOUT_S = 30.0
MIDPLAY_STALL_TIMEOUT_S = 22.0
API_ERRORS = (OSError, RuntimeError, ValueError, urllib.error.URLError)


def ass_escape(text: str) -> str:
    cleaned = text.replace("\r", " ").replace("\n", " ").strip()
    cleaned = cleaned.replace("\\", "\u2216").replace("{", "(").replace("}", ")")
    return cleaned


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def ass_box(x: int, y: int, w: int, h: int, color_bgr: str, alpha_hex: str) -> str:
    return (
        f"{{\\an7\\pos({x},{y})\\p1\\bord0\\shad0"
        f"\\1c&H{color_bgr}&\\1a&H{alpha_hex}&}}"
        f"m 0 0 l {w} 0 {w} {h} 0 {h}{{\\p0}}"
    )


def format_ut_hhmm(universal_time: Any) -> str:
    if not isinstance(universal_time, (int, float)):
        return ""
    unix_ts = float(universal_time) - CL_EPOCH_OFFSET
    try:
        dt = datetime.datetime.fromtimestamp(unix_ts)
    except (OSError, OverflowError, ValueError):
        return ""
    return dt.strftime("%H:%M")


def compute_progress(now_entry: dict[str, Any]) -> int:
    start = now_entry.get("start_universal_time")
    stop = now_entry.get("stop_universal_time")
    if isinstance(start, (int, float)) and isinstance(stop, (int, float)) and stop > start:
        now_ut = time.time() + CL_EPOCH_OFFSET
        pct = round(100.0 * (now_ut - start) / (stop - start))
        return max(0, min(100, pct))
    raw = now_entry.get("progress_percent")
    if isinstance(raw, (int, float)):
        return max(0, min(100, round(raw)))
    return 0


def read_hdmi_connected() -> bool:
    for path in sorted(glob.glob("/sys/class/drm/card*-HDMI*/status")):
        try:
            if Path(path).read_text(encoding="utf-8").strip() == "connected":
                return True
        except OSError:
            continue
    return False


def sync_display_mode() -> None:
    """Lock external HDMI TVs to <=1080p preferring 50 Hz (PT broadcast cadence) and turn eDP off."""
    try:
        proc = subprocess.run(
            ["wlr-randr", "--json"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return
    if proc.returncode != 0 or not proc.stdout.strip():
        return
    try:
        outputs = json.loads(proc.stdout)
    except ValueError:
        return
    if not isinstance(outputs, list):
        return

    hdmi_outputs = [
        o
        for o in outputs
        if isinstance(o, dict) and str(o.get("name", "")).upper().startswith("HDMI")
    ]
    edp_outputs = [
        o
        for o in outputs
        if isinstance(o, dict) and str(o.get("name", "")).upper().startswith("EDP")
    ]

    args: list[str] = []
    if hdmi_outputs:
        for edp in edp_outputs:
            if edp.get("enabled", True):
                args.extend(["--output", str(edp["name"]), "--off"])
        for hdmi in hdmi_outputs:
            name = str(hdmi["name"])
            modes = [m for m in (hdmi.get("modes") or []) if isinstance(m, dict)]
            best = _pick_tv_mode(modes)
            if best is None:
                continue
            cur = next((m for m in modes if m.get("current")), None)
            need_change = not hdmi.get("enabled", False)
            if cur is None or (
                cur.get("width") != best.get("width")
                or cur.get("height") != best.get("height")
                or abs(float(cur.get("refresh", 0)) - float(best.get("refresh", 0))) > 0.5
            ):
                need_change = True
            if need_change:
                w = int(best["width"])
                h = int(best["height"])
                hz = float(best["refresh"])
                mode_str = f"{w}x{h}@{hz:.3f}Hz"
                LOG.info("Setting %s display mode to %s", name, mode_str)
                args.extend(["--output", name, "--on", "--mode", mode_str])
    else:
        for edp in edp_outputs:
            if not edp.get("enabled", True):
                args.extend(["--output", str(edp["name"]), "--on"])

    if args:
        try:
            subprocess.run(["wlr-randr", *args], capture_output=True, timeout=4, check=False)
        except (OSError, subprocess.SubprocessError):
            pass


def _pick_tv_mode(modes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose best <=1080p progressive mode, strongly preferring 50 Hz (then 60 Hz)."""
    valid: list[dict[str, Any]] = []
    for m in modes:
        w = m.get("width")
        h = m.get("height")
        r = m.get("refresh")
        if isinstance(w, int) and isinstance(h, int) and isinstance(r, (int, float)) and r >= 45.0:
            valid.append(m)
    if not valid:
        return None

    def score(m: dict[str, Any]) -> tuple[int, int, int, float]:
        w = int(m["width"])
        h = int(m["height"])
        r = float(m["refresh"])
        le_1080 = 1 if (w <= 1920 and h <= 1080) else 0
        # Prefer 50 Hz (exact 1:1 lock for PT broadcast TV), then 60 Hz.
        if abs(r - 50.0) <= 1.0:
            hz_rank = 3
        elif abs(r - 60.0) <= 1.0:
            hz_rank = 2
        else:
            hz_rank = 1
        # Within <=1080p, prefer highest pixel area (1920x1080 > 1366x768 > 1280x720).
        area = w * h if le_1080 else -w * h
        return (le_1080, hz_rank, area, r)

    return max(valid, key=score)


def sync_audio_output(prefer_hdmi: bool) -> bool:
    """Route PipeWire/PulseAudio to an available HDMI profile when TV is connected."""
    c_env = {**os.environ, "LC_ALL": "C"}
    changed = False
    try:
        proc = subprocess.run(
            ["pactl", "list", "cards"],
            capture_output=True,
            text=True,
            timeout=3,
            env=c_env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False

    card_name: str | None = None
    in_profiles = False
    active_profile = ""
    available_hdmi_stereo: list[str] = []
    available_hdmi_other: list[str] = []
    available_analog: list[str] = []

    def apply_card() -> None:
        nonlocal changed
        if not card_name:
            return
        target: str | None = None
        if prefer_hdmi:
            if available_hdmi_stereo:
                target = available_hdmi_stereo[0]
            elif available_hdmi_other:
                target = available_hdmi_other[0]
        elif available_analog:
            target = available_analog[0]
        if target and target != active_profile:
            LOG.info("Switching audio card %s profile: %s -> %s", card_name, active_profile, target)
            subprocess.run(
                ["pactl", "set-card-profile", card_name, target],
                capture_output=True,
                timeout=3,
                env=c_env,
                check=False,
            )
            changed = True

    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if line.startswith("Name: "):
            apply_card()
            card_name = line.split("Name: ", 1)[1].strip()
            in_profiles = False
            active_profile = ""
            available_hdmi_stereo = []
            available_hdmi_other = []
            available_analog = []
        elif line == "Profiles:":
            in_profiles = True
        elif line.startswith("Active Profile: "):
            in_profiles = False
            active_profile = line.split("Active Profile: ", 1)[1].strip()
        elif in_profiles:
            m = re.match(r"^(\S+):\s+.*\(.*available:\s*(yes|no|unknown)\)$", line)
            if m:
                prof, avail = m.group(1).strip(), m.group(2)
                if avail == "yes" and prof.startswith("output:"):
                    low = prof.lower()
                    if "hdmi-stereo" in low and "+input:" not in low:
                        available_hdmi_stereo.append(prof)
                    elif "hdmi" in low:
                        available_hdmi_other.append(prof)
                    elif "analog-stereo" in low:
                        available_analog.append(prof)
    apply_card()

    try:
        sinks = subprocess.run(
            ["pactl", "list", "short", "sinks"],
            capture_output=True,
            text=True,
            timeout=3,
            env=c_env,
            check=False,
        )
        if sinks.returncode == 0:
            sink_names = [
                parts[1]
                for ln in sinks.stdout.splitlines()
                if len(parts := ln.split("\t")) >= 2
            ]
            chosen: str | None = None
            if prefer_hdmi:
                for name in sink_names:
                    if "hdmi" in name.lower():
                        chosen = name
                        break
            if chosen is None and sink_names:
                chosen = sink_names[0]
            if chosen:
                subprocess.run(
                    ["pactl", "set-default-sink", chosen],
                    capture_output=True,
                    timeout=3,
                    env=c_env,
                    check=False,
                )
                subprocess.run(
                    ["pactl", "set-sink-mute", chosen, "0"],
                    capture_output=True,
                    timeout=3,
                    env=c_env,
                    check=False,
                )
                subprocess.run(
                    ["pactl", "set-sink-volume", chosen, "100%"],
                    capture_output=True,
                    timeout=3,
                    env=c_env,
                    check=False,
                )
    except (OSError, subprocess.SubprocessError):
        pass
    return changed


class OttClient:
    def __init__(self, base_url: str, token_file: str | None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token_file = token_file

    def token(self) -> str | None:
        if not self.token_file:
            return None
        try:
            raw = Path(self.token_file).read_text(encoding="utf-8").strip()
            return raw or None
        except OSError:
            return None

    def _headers(self, has_body: bool = False) -> dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "User-Agent": "ott-kiosk/1",
        }
        tok = self.token()
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        if has_body:
            hdrs["Content-Type"] = "application/json"
        return hdrs

    def request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> tuple[int, dict[str, Any]]:
        url = path if path.startswith(("http://", "https://")) else f"{self.base_url}{path}"
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=payload,
            headers=self._headers(has_body=payload is not None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                data = json.loads(raw.decode("utf-8")) if raw else {}
                return resp.status, data if isinstance(data, dict) else {}
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
                data = json.loads(raw.decode("utf-8")) if raw else {}
            except (OSError, ValueError):
                data = {}
            return exc.code, data if isinstance(data, dict) else {}

    def _paged_collect(self, first_path: str, list_key: str) -> list[dict[str, Any]]:
        for attempt in range(2):
            items: list[dict[str, Any]] = []
            next_path: str | None = first_path
            stale = False
            while next_path:
                status, data = self.request_json("GET", next_path, timeout=15.0)
                if status == 409 and attempt == 0:
                    stale = True
                    break
                if status != 200:
                    raise RuntimeError(f"GET {next_path} failed with HTTP {status}")
                chunk = data.get(list_key)
                if isinstance(chunk, list):
                    items.extend(row for row in chunk if isinstance(row, dict))
                nxt = data.get("next_page")
                next_path = nxt if isinstance(nxt, str) and nxt else None
            if not stale:
                return items
        raise RuntimeError(f"GET {first_path} stayed stale after retry")

    def get_categories(self) -> list[dict[str, Any]]:
        status, data = self.request_json("GET", "/api/v1/categories", timeout=15.0)
        if status != 200:
            raise RuntimeError(f"GET /api/v1/categories returned HTTP {status}")
        cats = data.get("categories")
        return [c for c in cats if isinstance(c, dict)] if isinstance(cats, list) else []

    def get_category_channels(self, category_id: str) -> list[dict[str, Any]]:
        path = f"/api/v1/categories/{urllib.parse.quote(category_id, safe='')}/channels"
        return self._paged_collect(path, "channels")

    def get_guide(self) -> dict[str, dict[str, Any]]:
        rows = self._paged_collect("/api/v1/guide", "channels")
        by_channel: dict[str, dict[str, Any]] = {}
        for row in rows:
            cid = row.get("channel_id")
            if isinstance(cid, str) and cid:
                by_channel[cid] = row
        return by_channel

    def play_channel(self, channel_id: str) -> tuple[int, dict[str, Any]]:
        path = f"/api/v1/channels/{urllib.parse.quote(channel_id, safe='')}/play?profile=android-tv"
        return self.request_json("POST", path, body={}, timeout=20.0)

    def recover(
        self,
        recovery_token: str,
        reason: str,
        healthy_playback_ms: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        payload: dict[str, Any] = {
            "recovery_token": recovery_token,
            "reason": reason,
        }
        if healthy_playback_ms is not None and healthy_playback_ms > 0:
            payload["healthy_playback_ms"] = healthy_playback_ms
        return self.request_json("POST", "/api/v1/playback/recover", body=payload, timeout=20.0)


class MpvIpc:
    def __init__(self, sock_path: str) -> None:
        self.sock_path = sock_path
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._buf = b""

    def connect(self, timeout_s: float = 15.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(self.sock_path)
                sock.settimeout(0.5)
                self._sock = sock
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.1)
        raise RuntimeError(f"Failed to connect to mpv IPC {self.sock_path}: {last_err}")

    def send(self, command: list[Any]) -> None:
        sock = self._sock
        if sock is None:
            return
        line = (json.dumps({"command": command}) + "\n").encode("utf-8")
        with self._send_lock:
            try:
                sock.sendall(line)
            except OSError as exc:
                LOG.warning("mpv IPC send failed: %s", exc)

    def send_named(self, payload: dict[str, Any]) -> None:
        sock = self._sock
        if sock is None:
            return
        line = (json.dumps(payload) + "\n").encode("utf-8")
        with self._send_lock:
            try:
                sock.sendall(line)
            except OSError as exc:
                LOG.warning("mpv IPC send_named failed: %s", exc)

    def read_events(self) -> list[dict[str, Any]]:
        sock = self._sock
        if sock is None:
            return []
        try:
            chunk = sock.recv(65536)
        except TimeoutError:
            return []
        except OSError:
            return []
        if not chunk:
            raise EOFError("mpv IPC socket closed")
        self._buf += chunk
        events: list[dict[str, Any]] = []
        while b"\n" in self._buf:
            raw_line, self._buf = self._buf.split(b"\n", 1)
            if not raw_line.strip():
                continue
            try:
                msg = json.loads(raw_line.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if isinstance(msg, dict):
                events.append(msg)
        return events

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class OttKiosk:
    def __init__(self) -> None:
        self.base_url = os.environ.get("OTT_BASE_URL", "https://ott-web.vaz.ovh").rstrip("/")
        self.token_file = os.environ.get("OTT_TOKEN_FILE") or None
        self.state_dir = Path(os.environ.get("OTT_STATE_DIR", "/var/lib/ott-kiosk"))
        self.state_file = self.state_dir / "state.json"
        self.input_conf = os.environ.get("OTT_INPUT_CONF", "")
        self.mpv_vo = os.environ.get("OTT_MPV_VO", "gpu")
        self.mpv_hwdec = os.environ.get("OTT_MPV_HWDEC", "vaapi")
        self.default_category_name = os.environ.get("OTT_DEFAULT_CATEGORY", "TV")

        runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        self.sock_path = os.path.join(runtime_dir, "ott-kiosk-mpv.sock")

        self.client = OttClient(self.base_url, self.token_file)
        self.ipc = MpvIpc(self.sock_path)
        self.mpv_proc: subprocess.Popen[bytes] | None = None

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        # Catalog & EPG state
        self.categories: list[dict[str, Any]] = []
        self.category_channels: dict[str, list[dict[str, Any]]] = {}
        self.active_cat_idx = 0
        self.guide_cat_idx = 0
        self.guide_by_channel: dict[str, dict[str, Any]] = {}
        self.last_catalog_refresh = 0.0
        self.last_guide_refresh = 0.0

        # Active playback state
        self.current_channel: dict[str, Any] | None = None
        self.current_cat_id: str | None = None
        self.current_index = 0
        self.tune_generation = 0
        self.tune_issued_at = 0.0
        self.playing_since: float | None = None
        self.last_progress_at = 0.0
        self.last_time_pos: float | None = None
        self.startup_timeout_s = DEFAULT_STARTUP_TIMEOUT_S
        self.recovery_token: str | None = None
        self.recovery_in_flight = False
        self.next_recovery_allowed_at = 0.0
        self.consecutive_failures = 0

        # UI state
        self.guide_open = False
        self.guide_cursor = 0
        self.banner_until = 0.0
        self.digit_buf = ""
        self.digit_until = 0.0
        self.volume = 100
        self.muted = False
        self.vol_until = 0.0
        self.status_text = "A iniciar TV…"
        self.status_sub = ""
        self.standby = False
        self.standby_reason = ""
        self.hdmi_ever_connected = read_hdmi_connected()
        self.hdmi_connected = self.hdmi_ever_connected

        self._last_overlay_1 = ""
        self._last_overlay_2 = ""
        self._last_overlay_3 = ""

    def load_saved_state(self) -> tuple[str | None, str | None]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cid = data.get("channel_id")
                cat_id = data.get("category_id")
                return (
                    cid if isinstance(cid, str) else None,
                    cat_id if isinstance(cat_id, str) else None,
                )
        except (OSError, ValueError):
            pass
        return None, None

    def save_state(self, channel_id: str, category_id: str | None) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_dir / ".state.json.tmp"
            payload = json.dumps({"channel_id": channel_id, "category_id": category_id})
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            LOG.warning("Failed to save state: %s", exc)

    def active_channels(self) -> list[dict[str, Any]]:
        if not self.categories or self.active_cat_idx >= len(self.categories):
            return []
        cat_id = str(self.categories[self.active_cat_idx].get("id", ""))
        return self.category_channels.get(cat_id, [])

    def guide_channels(self) -> list[dict[str, Any]]:
        if not self.categories or self.guide_cat_idx >= len(self.categories):
            return []
        cat_id = str(self.categories[self.guide_cat_idx].get("id", ""))
        return self.category_channels.get(cat_id, [])

    def start_mpv(self) -> None:
        try:
            os.unlink(self.sock_path)
        except FileNotFoundError:
            pass

        cmd = [
            "mpv",
            f"--vo={self.mpv_vo}",
            "--profile=fast",
            f"--hwdec={self.mpv_hwdec}",
            "--gpu-context=wayland",
            "--fs",
            "--deinterlace=auto",
            "--video-sync=display-resample",
            "--cursor-autohide=always",
            "--idle=yes",
            "--force-window=yes",
            "--keep-open=no",
            "--osd-level=0",
            "--osc=no",
            "--input-default-bindings=no",
            f"--input-ipc-server={self.sock_path}",
            "--cache=yes",
            "--demuxer-max-bytes=32M",
            "--demuxer-max-back-bytes=8M",
            "--network-timeout=20",
            "--audio-display=no",
            "--ao=pipewire,alsa",
            "--volume=100",
            "--osd-font=DejaVu Sans",
        ]
        if self.input_conf:
            cmd.append(f"--input-conf={self.input_conf}")

        LOG.info("Starting mpv: %s", " ".join(cmd))
        self.mpv_proc = subprocess.Popen(cmd)
        self.ipc.connect(timeout_s=15.0)
        self.ipc.send(["observe_property", 1, "time-pos"])
        self.ipc.send(["observe_property", 2, "volume"])
        self.ipc.send(["observe_property", 3, "mute"])

    def _set_overlay(self, overlay_id: int, ass_lines: list[str]) -> None:
        data = "\n".join(ass_lines)
        cache_attr = f"_last_overlay_{overlay_id}"
        if getattr(self, cache_attr) == data:
            return
        setattr(self, cache_attr, data)
        if not data:
            self.ipc.send_named(
                {
                    "command": {
                        "name": "osd-overlay",
                        "id": overlay_id,
                        "format": "none",
                        "data": "",
                    }
                }
            )
            return
        self.ipc.send_named(
            {
                "command": {
                    "name": "osd-overlay",
                    "id": overlay_id,
                    "format": "ass-events",
                    "res_x": VIRTUAL_W,
                    "res_y": VIRTUAL_H,
                    "data": data,
                }
            }
        )

    def render_overlays(self) -> None:
        now = time.monotonic()
        with self.lock:
            ov1 = self._build_main_overlay(now)
            ov2 = self._build_corner_overlay(now)
            ov3 = self._build_status_overlay()
        self._set_overlay(1, ov1)
        self._set_overlay(2, ov2)
        self._set_overlay(3, ov3)

    def _build_main_overlay(self, now: float) -> list[str]:
        if self.standby:
            return []
        if self.guide_open:
            return self._build_guide_overlay()
        if now <= self.banner_until and self.current_channel is not None:
            return self._build_banner_overlay()
        return []

    def _build_banner_overlay(self) -> list[str]:
        ch = self.current_channel
        if ch is None:
            return []
        cid = str(ch.get("id", ""))
        ch_num = self.current_index + 1
        ch_name = ass_escape(truncate(str(ch.get("display_name", "Canal")), 36))
        cat_name = ""
        if self.categories and self.active_cat_idx < len(self.categories):
            cat_name = ass_escape(str(self.categories[self.active_cat_idx].get("display_name", "")))

        epg = self.guide_by_channel.get(cid, {})
        now_prog = epg.get("now") if isinstance(epg.get("now"), dict) else None
        next_prog = epg.get("next") if isinstance(epg.get("next"), dict) else None

        x, y, w, h = 72, 772, 1776, 246
        lines = [
            ass_box(x, y, w, h, "1B1410", "1E"),
            ass_box(x, y, w, 4, "E8A838", "00"),
            # Channel number badge
            ass_box(x + 28, y + 26, 126, 84, "E8A838", "00"),
            (
                f"{{\\an5\\pos({x + 91},{y + 68})\\fnDejaVu Sans\\fs52\\b1\\bord0\\shad0"
                f"\\1c&H14100C&}}{ch_num:02d}"
            ),
            # Channel title
            (
                f"{{\\an7\\pos({x + 178},{y + 30})\\fnDejaVu Sans\\fs52\\b1\\bord0\\shad0"
                f"\\1c&HFFFFFF&\\q2}}{ch_name}"
            ),
            # Clock top-right
            (
                f"{{\\an9\\pos({x + w - 32},{y + 32})\\fnDejaVu Sans\\fs34\\b0\\bord0\\shad0"
                f"\\1c&HD4CFC9&}}{datetime.datetime.now().strftime('%H:%M')}"
            ),
        ]

        if cat_name:
            lines.append(
                f"{{\\an9\\pos({x + w - 32},{y + 76})\\fnDejaVu Sans\\fs24\\b0\\bord0\\shad0"
                f"\\1c&H9E968E&}}{cat_name}"
            )

        if now_prog:
            title = ass_escape(truncate(str(now_prog.get("title", "")), 68))
            t_start = format_ut_hhmm(now_prog.get("start_universal_time"))
            t_stop = format_ut_hhmm(now_prog.get("stop_universal_time"))
            time_span = f"{t_start} – {t_stop}" if t_start and t_stop else ""
            pct = compute_progress(now_prog)
            bar_w = 560
            fill_w = max(4, int(bar_w * pct / 100)) if pct > 0 else 0
            lines.append(
                f"{{\\an7\\pos({x + 32},{y + 128})\\fnDejaVu Sans\\fs26\\b1\\bord0\\shad0"
                f"\\1c&HE8A838&}}AGORA"
            )
            lines.append(
                f"{{\\an7\\pos({x + 148},{y + 124})\\fnDejaVu Sans\\fs32\\b0\\bord0\\shad0"
                f"\\1c&HF5F5F5&\\q2}}{title}"
            )
            if time_span:
                lines.append(
                    f"{{\\an9\\pos({x + w - 32},{y + 126})\\fnDejaVu Sans\\fs26\\b0\\bord0\\shad0"
                    f"\\1c&HB8B2AC&}}{time_span}"
                )
            lines.append(ass_box(x + 148, y + 166, bar_w, 8, "423A34", "00"))
            if fill_w > 0:
                lines.append(ass_box(x + 148, y + 166, fill_w, 8, "E8A838", "00"))
        else:
            lines.append(
                f"{{\\an7\\pos({x + 32},{y + 132})\\fnDejaVu Sans\\fs28\\b0\\bord0\\shad0"
                f"\\1c&H9E968E&}}Emissão em direto"
            )

        if next_prog:
            ntitle = ass_escape(truncate(str(next_prog.get("title", "")), 72))
            nstart = format_ut_hhmm(next_prog.get("start_universal_time"))
            prefix = f"A SEGUIR ({nstart})" if nstart else "A SEGUIR"
            lines.append(
                f"{{\\an7\\pos({x + 32},{y + 186})\\fnDejaVu Sans\\fs24\\b1\\bord0\\shad0"
                f"\\1c&H9E968E&}}{prefix}   "
                f"{{\\b0\\1c&HD6D2CE&}}{ntitle}"
            )

        lines.append(
            f"{{\\an9\\pos({x + w - 32},{y + h - 14})\\fnDejaVu Sans\\fs21\\b0\\bord0\\shad0"
            f"\\1c&H8C857E&}}▲▼ Canal   ·   OK Guia   ·   0-9 Número   ·   ◀▶ Volume   ·   R Recarregar"
        )
        return lines

    def _build_guide_overlay(self) -> list[str]:
        x, y, w, h = 48, 48, 860, 984
        channels = self.guide_channels()
        cat_label = "Canais"
        if self.categories and self.guide_cat_idx < len(self.categories):
            cat_label = ass_escape(str(self.categories[self.guide_cat_idx].get("display_name", "TV")))
        total = len(channels)
        lines = [
            ass_box(x, y, w, h, "19130F", "14"),
            ass_box(x, y, w, 86, "271E18", "00"),
            ass_box(x, y + 86, w, 3, "E8A838", "00"),
            (
                f"{{\\an7\\pos({x + 28},{y + 22})\\fnDejaVu Sans\\fs40\\b1\\bord0\\shad0"
                f"\\1c&HFFFFFF&}}◀  {cat_label}  ▶"
            ),
            (
                f"{{\\an9\\pos({x + w - 28},{y + 28})\\fnDejaVu Sans\\fs28\\b0\\bord0\\shad0"
                f"\\1c&HB8B2AC&}}{total} canais"
            ),
        ]

        if not channels:
            lines.append(
                f"{{\\an7\\pos({x + 36},{y + 140})\\fnDejaVu Sans\\fs32\\b0\\bord0\\shad0"
                f"\\1c&HB8B2AC&}}A carregar lista de canais…"
            )
        else:
            cursor = max(0, min(self.guide_cursor, total - 1))
            half = GUIDE_VISIBLE_ROWS // 2
            start = max(0, min(cursor - half, max(0, total - GUIDE_VISIBLE_ROWS)))
            end = min(total, start + GUIDE_VISIBLE_ROWS)
            row_h = 74
            base_y = y + 104
            active_id = str(self.current_channel.get("id", "")) if self.current_channel else ""

            for slot, idx in enumerate(range(start, end)):
                ry = base_y + slot * row_h
                ch = channels[idx]
                cid = str(ch.get("id", ""))
                is_sel = idx == cursor
                is_playing = cid == active_id
                if is_sel:
                    lines.append(ass_box(x + 14, ry, w - 28, row_h - 6, "E8A838", "14"))
                    num_c, name_c, epg_c = "14100C", "14100C", "2D241C"
                elif is_playing:
                    lines.append(ass_box(x + 14, ry, w - 28, row_h - 6, "362A20", "30"))
                    num_c, name_c, epg_c = "E8A838", "FFFFFF", "C6C0BA"
                else:
                    num_c, name_c, epg_c = "A8A098", "F0ECE8", "968E86"

                cname = ass_escape(truncate(str(ch.get("display_name", "")), 34))
                epg = self.guide_by_channel.get(cid, {})
                now_prog = epg.get("now") if isinstance(epg.get("now"), dict) else None
                prog_title = (
                    ass_escape(truncate(str(now_prog.get("title", "")), 44)) if now_prog else ""
                )
                marker = "▶ " if is_playing and not is_sel else ""

                lines.append(
                    f"{{\\an7\\pos({x + 30},{ry + 14})\\fnDejaVu Sans\\fs30\\b1\\bord0\\shad0"
                    f"\\1c&H{num_c}&}}{idx + 1:02d}"
                )
                if prog_title:
                    lines.append(
                        f"{{\\an7\\pos({x + 114},{ry + 6})\\fnDejaVu Sans\\fs29\\b1\\bord0\\shad0"
                        f"\\1c&H{name_c}&\\q2}}{marker}{cname}"
                    )
                    lines.append(
                        f"{{\\an7\\pos({x + 114},{ry + 38})\\fnDejaVu Sans\\fs22\\b0\\bord0\\shad0"
                        f"\\1c&H{epg_c}&\\q2}}{prog_title}"
                    )
                else:
                    lines.append(
                        f"{{\\an7\\pos({x + 114},{ry + 16})\\fnDejaVu Sans\\fs30\\b1\\bord0\\shad0"
                        f"\\1c&H{name_c}&\\q2}}{marker}{cname}"
                    )

        lines.append(ass_box(x, y + h - 54, w, 54, "241B15", "00"))
        lines.append(
            f"{{\\an7\\pos({x + 26},{y + h - 39})\\fnDejaVu Sans\\fs22\\b0\\bord0\\shad0"
            f"\\1c&HA8A098&}}▲▼ Mover  ·  PgUp/Dn ±10  ·  ◀▶ Categoria  ·  OK Ver  ·  ESC Fechar"
        )
        return lines

    def _build_corner_overlay(self, now: float) -> list[str]:
        lines: list[str] = []
        if self.digit_buf and now <= self.digit_until:
            lines.append(ass_box(1640, 52, 228, 108, "1B1410", "1A"))
            lines.append(ass_box(1640, 52, 228, 4, "E8A838", "00"))
            lines.append(
                f"{{\\an5\\pos(1754,108)\\fnDejaVu Sans\\fs64\\b1\\bord0\\shad0"
                f"\\1c&HFFFFFF&}}{self.digit_buf}_"
            )
        elif now <= self.vol_until:
            label = "Sem som" if self.muted else f"Volume  {self.volume}%"
            lines.append(ass_box(1510, 52, 358, 92, "1B1410", "1A"))
            lines.append(
                f"{{\\an7\\pos(1536,68)\\fnDejaVu Sans\\fs30\\b1\\bord0\\shad0"
                f"\\1c&HFFFFFF&}}{label}"
            )
            lines.append(ass_box(1536, 114, 306, 12, "423A34", "00"))
            if not self.muted and self.volume > 0:
                fill = max(6, int(306 * min(100, self.volume) / 100))
                lines.append(ass_box(1536, 114, fill, 12, "E8A838", "00"))
        return lines

    def _build_status_overlay(self) -> list[str]:
        if self.standby:
            msg = ass_escape(self.standby_reason or "TV em pausa")
            return [
                ass_box(510, 440, 900, 190, "1B1410", "16"),
                ass_box(510, 440, 900, 4, "E8A838", "00"),
                (
                    f"{{\\an5\\pos(960,512)\\fnDejaVu Sans\\fs46\\b1\\bord0\\shad0"
                    f"\\1c&HFFFFFF&}}{msg}"
                ),
                (
                    "{\\an5\\pos(960,574)\\fnDejaVu Sans\\fs28\\b0\\bord0\\shad0"
                    "\\1c&HB8B2AC&}Prima qualquer tecla para retomar"
                ),
            ]
        if not self.status_text:
            return []
        title = ass_escape(truncate(self.status_text, 58))
        sub = ass_escape(truncate(self.status_sub, 72))
        h = 114 if sub else 76
        lines = [
            ass_box(72, 52, 780, h, "1B1410", "1A"),
            ass_box(72, 52, 6, h, "E8A838", "00"),
            (
                f"{{\\an7\\pos(98,70)\\fnDejaVu Sans\\fs32\\b1\\bord0\\shad0"
                f"\\1c&HFFFFFF&\\q2}}{title}"
            ),
        ]
        if sub:
            lines.append(
                f"{{\\an7\\pos(98,114)\\fnDejaVu Sans\\fs24\\b0\\bord0\\shad0"
                f"\\1c&HB8B2AC&\\q2}}{sub}"
            )
        return lines

    def _ensure_category_loaded(self, cat_idx: int) -> None:
        with self.lock:
            if not self.categories or cat_idx >= len(self.categories):
                return
            cat_id = str(self.categories[cat_idx].get("id", ""))
            if cat_id in self.category_channels:
                return
        try:
            channels = self.client.get_category_channels(cat_id)
        except API_ERRORS as exc:
            LOG.warning("Failed to load category %s: %s", cat_id, exc)
            return
        with self.lock:
            self.category_channels[cat_id] = channels
        self.render_overlays()

    def load_catalog_blocking(self) -> None:
        delay = 1.0
        while not self.stop_event.is_set():
            try:
                cats = self.client.get_categories()
                if not cats:
                    raise RuntimeError("Empty category list from ott-rs")
                default_idx = 0
                for i, cat in enumerate(cats):
                    if str(cat.get("name", "")).upper() == self.default_category_name.upper():
                        default_idx = i
                        break
                default_cat_id = str(cats[default_idx].get("id", ""))
                default_channels = self.client.get_category_channels(default_cat_id)
                if not default_channels:
                    raise RuntimeError("Empty default category channels")

                saved_cid, saved_cat_id = self.load_saved_state()
                extra_channels: dict[str, list[dict[str, Any]]] = {
                    default_cat_id: default_channels
                }
                start_cat_idx = default_idx
                if saved_cat_id and saved_cat_id != default_cat_id:
                    for i, cat in enumerate(cats):
                        if str(cat.get("id", "")) == saved_cat_id:
                            try:
                                loaded = self.client.get_category_channels(saved_cat_id)
                                if loaded:
                                    extra_channels[saved_cat_id] = loaded
                                    start_cat_idx = i
                            except API_ERRORS as exc:
                                LOG.warning("Could not restore saved category %s: %s", saved_cat_id, exc)
                            break

                with self.lock:
                    self.categories = cats
                    self.category_channels.update(extra_channels)
                    self.active_cat_idx = start_cat_idx
                    self.guide_cat_idx = start_cat_idx
                    self.last_catalog_refresh = time.monotonic()

                threading.Thread(target=self.refresh_guide, daemon=True).start()

                start_channels = extra_channels[str(cats[start_cat_idx].get("id", ""))]
                start_idx = 0
                if saved_cid:
                    for i, ch in enumerate(start_channels):
                        if str(ch.get("id", "")) == saved_cid:
                            start_idx = i
                            break
                self.tune_index(start_cat_idx, start_idx)
                return
            except API_ERRORS as exc:
                LOG.warning("Catalog bootstrap failed (%s); retrying in %.0fs", exc, delay)
                with self.lock:
                    self.status_text = "A ligar ao servidor de TV…"
                    self.status_sub = "A aguardar Wi-Fi / Tailscale"
                self.render_overlays()
                self.stop_event.wait(delay)
                delay = min(5.0, delay + 1.0)

    def refresh_guide(self) -> None:
        try:
            guide = self.client.get_guide()
        except API_ERRORS as exc:
            LOG.warning("Guide refresh failed: %s", exc)
            return
        with self.lock:
            self.guide_by_channel = guide
            self.last_guide_refresh = time.monotonic()
        self.render_overlays()

    def refresh_catalog_background(self) -> None:
        try:
            cats = self.client.get_categories()
            if not cats:
                return
            with self.lock:
                loaded_ids = list(self.category_channels.keys())
            refreshed: dict[str, list[dict[str, Any]]] = {}
            for cid in loaded_ids:
                try:
                    refreshed[cid] = self.client.get_category_channels(cid)
                except API_ERRORS as exc:
                    LOG.warning("Category %s refresh failed: %s", cid, exc)
            with self.lock:
                self.categories = cats
                self.category_channels.update(refreshed)
                self.last_catalog_refresh = time.monotonic()
        except API_ERRORS as exc:
            LOG.warning("Catalog refresh failed: %s", exc)

    def tune_index(self, cat_idx: int, index: int, force_fresh: bool = False) -> None:
        with self.lock:
            if not self.categories:
                return
            cat_idx = cat_idx % len(self.categories)
            cat_id = str(self.categories[cat_idx].get("id", ""))
            channels = self.category_channels.get(cat_id, [])
            if not channels:
                return
            index = index % len(channels)
            ch = channels[index]
            self.standby = False
            self.standby_reason = ""
            self.active_cat_idx = cat_idx
            self.guide_cat_idx = cat_idx
            self.current_cat_id = cat_id
            self.current_index = index
            self.current_channel = ch
            self.guide_cursor = index
            self.guide_open = False
            self.banner_until = time.monotonic() + BANNER_TTL_S
            self.tune_generation += 1
            gen = self.tune_generation
            self.tune_issued_at = time.monotonic()
            self.playing_since = None
            self.last_progress_at = time.monotonic()
            self.last_time_pos = None
            self.recovery_token = None
            self.recovery_in_flight = False
            self.consecutive_failures = 0 if not force_fresh else self.consecutive_failures
            ch_name = str(ch.get("display_name", "Canal"))
            self.status_text = f"A sintonizar {index + 1:02d} · {ch_name}…"
            self.status_sub = ""
            cid = str(ch.get("id", ""))

        self.save_state(cid, cat_id)
        self.render_overlays()
        threading.Thread(target=self._do_play, args=(gen, cid, ch_name), daemon=True).start()

    def _apply_playback_ticket(self, gen: int, data: dict[str, Any], ch_name: str) -> bool:
        pb = data.get("playback")
        if not isinstance(pb, dict):
            return False
        raw_url = pb.get("url")
        if not isinstance(raw_url, str) or not raw_url:
            return False
        is_relative = raw_url.startswith("/")
        url = f"{self.base_url}{raw_url}" if is_relative else raw_url

        headers: dict[str, str] = {}
        pb_headers = pb.get("headers")
        if isinstance(pb_headers, dict):
            for k, v in pb_headers.items():
                if isinstance(k, str) and isinstance(v, str):
                    headers[k] = v
        if is_relative:
            tok = self.client.token()
            if tok:
                headers.setdefault("Authorization", f"Bearer {tok}")

        startup_ms = pb.get("startup_timeout_ms")
        timeout_s = DEFAULT_STARTUP_TIMEOUT_S
        if isinstance(startup_ms, (int, float)) and startup_ms > 0:
            timeout_s = max(12.0, min(45.0, float(startup_ms) / 1000.0))

        with self.lock:
            if gen != self.tune_generation or self.standby:
                return True
            self.recovery_token = (
                str(pb.get("recovery_token")) if pb.get("recovery_token") else None
            )
            self.startup_timeout_s = timeout_s
            self.tune_issued_at = time.monotonic()
            self.last_progress_at = time.monotonic()
            self.last_time_pos = None
            self.playing_since = None

        if headers:
            header_list = [f"{k}: {v}" for k, v in headers.items()]
            self.ipc.send(["set_property", "http-header-fields", header_list])
        else:
            self.ipc.send(["set_property", "http-header-fields", []])

        LOG.info("Loading stream for %s (gen=%d, timeout=%.0fs)", ch_name, gen, timeout_s)
        self.ipc.send(["loadfile", url, "replace"])
        return True

    def _do_play(self, gen: int, channel_id: str, ch_name: str) -> None:
        try:
            status, data = self.client.play_channel(channel_id)
        except API_ERRORS as exc:
            LOG.warning("play_channel failed for %s: %s", ch_name, exc)
            self._schedule_retry(gen, f"Sem ligação ({ch_name})", delay_s=4.0)
            return

        if status == 409:
            self._schedule_retry(gen, f"Servidor ocupado ({ch_name})…", delay_s=5.0)
            return
        if status != 200 or not self._apply_playback_ticket(gen, data, ch_name):
            LOG.warning("play_channel returned HTTP %d for %s", status, ch_name)
            self._schedule_retry(gen, f"Canal indisponível ({ch_name})", delay_s=6.0)

    def _schedule_retry(self, gen: int, reason_text: str, delay_s: float) -> None:
        with self.lock:
            if gen != self.tune_generation or self.standby:
                return
            self.consecutive_failures += 1
            backoff = min(20.0, delay_s * min(4, self.consecutive_failures))
            self.status_text = reason_text
            self.status_sub = f"Nova tentativa em {int(backoff)} s…"
            self.next_recovery_allowed_at = time.monotonic() + backoff
            self.recovery_in_flight = False
        self.render_overlays()

    def trigger_recovery(self, reason: str) -> None:
        with self.lock:
            if self.standby or self.current_channel is None or self.recovery_in_flight:
                return
            now = time.monotonic()
            if now < self.next_recovery_allowed_at:
                return
            self.recovery_in_flight = True
            gen = self.tune_generation
            tok = self.recovery_token
            ch = self.current_channel
            cid = str(ch.get("id", ""))
            ch_name = str(ch.get("display_name", "Canal"))
            healthy_ms = (
                int((now - self.playing_since) * 1000.0) if self.playing_since is not None else None
            )
            self.status_text = f"A reconectar {ch_name}…"
            self.status_sub = "A tentar fonte alternativa"
        self.render_overlays()
        threading.Thread(
            target=self._do_recover,
            args=(gen, tok, cid, ch_name, reason, healthy_ms),
            daemon=True,
        ).start()

    def _do_recover(
        self,
        gen: int,
        tok: str | None,
        channel_id: str,
        ch_name: str,
        reason: str,
        healthy_ms: int | None,
    ) -> None:
        try:
            if tok:
                status, data = self.client.recover(tok, reason, healthy_ms)
                if status == 200 and self._apply_playback_ticket(gen, data, ch_name):
                    with self.lock:
                        self.recovery_in_flight = False
                    return
                if status == 409:
                    self._schedule_retry(gen, f"A aguardar vaga ({ch_name})…", delay_s=5.0)
                    return
                LOG.info(
                    "recover(%s) returned HTTP %d for %s; falling back to fresh play",
                    reason,
                    status,
                    ch_name,
                )

            status, data = self.client.play_channel(channel_id)
            if status == 200 and self._apply_playback_ticket(gen, data, ch_name):
                with self.lock:
                    self.recovery_in_flight = False
                return
            self._schedule_retry(gen, f"Sinal instável ({ch_name})", delay_s=5.0)
        except API_ERRORS as exc:
            LOG.warning("Recovery error for %s: %s", ch_name, exc)
            self._schedule_retry(gen, f"Sem ligação ({ch_name})", delay_s=5.0)

    def enter_standby(self, reason: str) -> None:
        with self.lock:
            if self.standby:
                return
            self.standby = True
            self.standby_reason = reason
            self.guide_open = False
            self.banner_until = 0.0
            self.digit_buf = ""
            self.tune_generation += 1
            self.recovery_in_flight = False
            self.status_text = ""
            self.status_sub = ""
        self.ipc.send(["stop"])
        self.render_overlays()

    def wake_from_standby(self) -> None:
        with self.lock:
            if not self.standby:
                return
            cat_idx = self.active_cat_idx
            idx = self.current_index
            has_channels = bool(self.active_channels())
            self.standby = False
            self.standby_reason = ""
        if has_channels:
            self.tune_index(cat_idx, idx)
        else:
            self.render_overlays()

    def handle_action(self, args: list[str]) -> None:
        if not args:
            return
        action = args[0]
        now = time.monotonic()

        with self.lock:
            if self.standby:
                self.wake_from_standby()
                return

        if action == "digit" and len(args) >= 2 and args[1].isdigit():
            with self.lock:
                self.digit_buf = (self.digit_buf + args[1])[-3:]
                self.digit_until = now + DIGIT_TTL_S
            self.render_overlays()
            return

        if action == "standby":
            self.enter_standby("TV em pausa")
            return

        if action == "vol_up":
            self._adjust_volume(+5)
            return
        if action == "vol_down":
            self._adjust_volume(-5)
            return
        if action == "mute":
            self._toggle_mute()
            return

        if action == "reload":
            with self.lock:
                cat_idx, idx = self.active_cat_idx, self.current_index
            self.tune_index(cat_idx, idx, force_fresh=True)
            return

        if action == "info":
            with self.lock:
                if self.guide_open:
                    self.guide_open = False
                elif now <= self.banner_until:
                    self.banner_until = 0.0
                else:
                    self.banner_until = now + BANNER_TTL_S
            self.render_overlays()
            return

        if action == "guide":
            with self.lock:
                self.guide_open = not self.guide_open
                if self.guide_open:
                    self.guide_cat_idx = self.active_cat_idx
                    self.guide_cursor = self.current_index
                    self.banner_until = 0.0
            self.render_overlays()
            return

        if action == "back":
            with self.lock:
                if self.digit_buf:
                    self.digit_buf = ""
                    self.digit_until = 0.0
                elif self.guide_open:
                    self.guide_open = False
                else:
                    self.banner_until = 0.0
            self.render_overlays()
            return

        with self.lock:
            guide_open = self.guide_open
            has_digits = bool(self.digit_buf)

        if has_digits and action == "ok":
            self._commit_digits()
            return

        if guide_open:
            self._handle_guide_action(action)
        else:
            self._handle_watch_action(action)

    def _handle_guide_action(self, action: str) -> None:
        load_cat_idx: int | None = None
        tune_target: tuple[int, int] | None = None

        with self.lock:
            channels = self.guide_channels()
            total = len(channels)
            if action == "up" and total:
                self.guide_cursor = (self.guide_cursor - 1) % total
            elif action == "down" and total:
                self.guide_cursor = (self.guide_cursor + 1) % total
            elif action == "ch_up" and total:
                self.guide_cursor = (self.guide_cursor - 10) % total
            elif action == "ch_down" and total:
                self.guide_cursor = (self.guide_cursor + 10) % total
            elif action in ("left", "right") and self.categories:
                delta = -1 if action == "left" else 1
                self.guide_cat_idx = (self.guide_cat_idx + delta) % len(self.categories)
                self.guide_cursor = 0
                load_cat_idx = self.guide_cat_idx
            elif action == "ok" and total:
                tune_target = (self.guide_cat_idx, self.guide_cursor)

        if load_cat_idx is not None:
            threading.Thread(
                target=self._ensure_category_loaded,
                args=(load_cat_idx,),
                daemon=True,
            ).start()
        if tune_target is not None:
            self.tune_index(tune_target[0], tune_target[1])
        else:
            self.render_overlays()

    def _handle_watch_action(self, action: str) -> None:
        if action in ("up", "ch_up"):
            with self.lock:
                cat_idx, idx = self.active_cat_idx, self.current_index + 1
            self.tune_index(cat_idx, idx)
        elif action in ("down", "ch_down"):
            with self.lock:
                cat_idx, idx = self.active_cat_idx, self.current_index - 1
            self.tune_index(cat_idx, idx)
        elif action == "left":
            self._adjust_volume(-5)
        elif action == "right":
            self._adjust_volume(+5)
        elif action == "ok":
            with self.lock:
                self.guide_open = True
                self.guide_cat_idx = self.active_cat_idx
                self.guide_cursor = self.current_index
                self.banner_until = 0.0
            self.render_overlays()

    def _commit_digits(self) -> None:
        with self.lock:
            raw = self.digit_buf
            self.digit_buf = ""
            self.digit_until = 0.0
            cat_idx = self.guide_cat_idx if self.guide_open else self.active_cat_idx
            channels = self.guide_channels() if self.guide_open else self.active_channels()
        if not raw.isdigit() or not channels:
            self.render_overlays()
            return
        num = int(raw)
        if 1 <= num <= len(channels):
            self.tune_index(cat_idx, num - 1)
        else:
            with self.lock:
                self.status_text = f"Canal {num} não existe"
                self.status_sub = f"Escolha entre 1 e {len(channels)}"
            self.render_overlays()

    def _adjust_volume(self, delta: int) -> None:
        with self.lock:
            self.muted = False
            self.volume = max(0, min(100, self.volume + delta))
            vol = self.volume
            self.vol_until = time.monotonic() + VOL_TTL_S
        self.ipc.send(["set_property", "mute", False])
        self.ipc.send(["set_property", "volume", vol])
        self.render_overlays()

    def _toggle_mute(self) -> None:
        with self.lock:
            self.muted = not self.muted
            muted = self.muted
            self.vol_until = time.monotonic() + VOL_TTL_S
        self.ipc.send(["set_property", "mute", muted])
        self.render_overlays()

    def handle_mpv_event(self, msg: dict[str, Any]) -> None:
        ev = msg.get("event")
        if ev == "client-message":
            args = msg.get("args")
            if isinstance(args, list) and len(args) >= 2 and args[0] == "ott":
                self.handle_action([str(a) for a in args[1:]])
        elif ev == "playback-restart":
            now = time.monotonic()
            with self.lock:
                self.playing_since = now
                self.last_progress_at = now
                self.consecutive_failures = 0
                self.recovery_in_flight = False
                self.status_text = ""
                self.status_sub = ""
                if not self.guide_open:
                    self.banner_until = max(self.banner_until, now + BANNER_TTL_S)
            self.render_overlays()
        elif ev == "property-change":
            name = msg.get("name")
            data = msg.get("data")
            if name == "time-pos" and isinstance(data, (int, float)):
                with self.lock:
                    if self.last_time_pos is None or abs(float(data) - self.last_time_pos) > 0.05:
                        self.last_time_pos = float(data)
                        self.last_progress_at = time.monotonic()
            elif name == "volume" and isinstance(data, (int, float)):
                with self.lock:
                    self.volume = max(0, min(100, round(float(data))))
            elif name == "mute" and isinstance(data, bool):
                with self.lock:
                    self.muted = data
        elif ev == "end-file":
            reason = msg.get("reason")
            if reason in ("error", "eof"):
                now = time.monotonic()
                with self.lock:
                    should_recover = (
                        not self.standby
                        and self.current_channel is not None
                        and (now - self.tune_issued_at) > 0.5
                    )
                if should_recover:
                    LOG.info("mpv end-file (%s); triggering recovery", reason)
                    self.trigger_recovery("player-error")

    def watchdog_loop(self) -> None:
        last_audio_sync = 0.0
        while not self.stop_event.wait(0.5):
            now = time.monotonic()

            if now - last_audio_sync >= 5.0:
                hdmi_now = read_hdmi_connected()
                with self.lock:
                    prev_hdmi = self.hdmi_connected
                    self.hdmi_connected = hdmi_now
                    if hdmi_now:
                        self.hdmi_ever_connected = True
                    ever_hdmi = self.hdmi_ever_connected
                    in_standby = self.standby
                    standby_reason = self.standby_reason
                if hdmi_now != prev_hdmi or last_audio_sync == 0.0:
                    sync_display_mode()
                    if sync_audio_output(prefer_hdmi=hdmi_now):
                        self.ipc.send(["ao-reload"])
                if ever_hdmi and not hdmi_now and not in_standby:
                    LOG.info("HDMI disconnected; pausing playback to save data")
                    self.enter_standby("TV desligada")
                elif hdmi_now and in_standby and standby_reason == "TV desligada":
                    LOG.info("HDMI reconnected; resuming playback")
                    self.wake_from_standby()
                last_audio_sync = now

            commit_digits = False
            recover_reason: str | None = None
            need_guide_refresh = False
            need_catalog_refresh = False

            with self.lock:
                if self.digit_buf and now >= self.digit_until:
                    commit_digits = True

                if self.categories and now - self.last_guide_refresh >= GUIDE_REFRESH_S:
                    self.last_guide_refresh = now
                    need_guide_refresh = True

                if self.categories and now - self.last_catalog_refresh >= CATALOG_REFRESH_S:
                    self.last_catalog_refresh = now
                    need_catalog_refresh = True

                if (
                    not self.standby
                    and self.current_channel is not None
                    and not self.recovery_in_flight
                    and now >= self.next_recovery_allowed_at
                ):
                    if self.playing_since is None:
                        if now - self.tune_issued_at > self.startup_timeout_s:
                            recover_reason = "stalled"
                    else:
                        if now - self.last_progress_at > MIDPLAY_STALL_TIMEOUT_S:
                            recover_reason = "stalled"

            if commit_digits:
                self._commit_digits()
            if need_guide_refresh:
                threading.Thread(target=self.refresh_guide, daemon=True).start()
            if need_catalog_refresh:
                threading.Thread(target=self.refresh_catalog_background, daemon=True).start()
            if recover_reason:
                LOG.info("Watchdog detected stall; recovering")
                self.trigger_recovery(recover_reason)

            self.render_overlays()

    def get_remote_state(self) -> dict[str, Any]:
        with self.lock:
            ch = self.current_channel
            cid = str(ch.get("id", "")) if ch else ""
            epg = self.guide_by_channel.get(cid, {}) if cid else {}
            now_prog = epg.get("now") if isinstance(epg.get("now"), dict) else None
            next_prog = epg.get("next") if isinstance(epg.get("next"), dict) else None
            return {
                "host": socket.gethostname(),
                "standby": self.standby,
                "volume": self.volume,
                "muted": self.muted,
                "guide_open": self.guide_open,
                "active_cat_idx": self.active_cat_idx,
                "channel": {
                    "id": cid,
                    "number": self.current_index + 1,
                    "name": str(ch.get("display_name", "")) if ch else "",
                    "now": str(now_prog.get("title", "")) if now_prog else "",
                    "next": str(next_prog.get("title", "")) if next_prog else "",
                }
                if ch
                else None,
                "categories": [
                    {
                        "idx": i,
                        "id": str(c.get("id", "")),
                        "name": str(c.get("display_name", "")),
                    }
                    for i, c in enumerate(self.categories)
                ],
            }

    def get_remote_channels(self, cat_idx: int) -> list[dict[str, Any]]:
        self._ensure_category_loaded(cat_idx)
        with self.lock:
            if not self.categories or not (0 <= cat_idx < len(self.categories)):
                return []
            cat_id = str(self.categories[cat_idx].get("id", ""))
            channels = self.category_channels.get(cat_id, [])
            out: list[dict[str, Any]] = []
            for idx, ch in enumerate(channels):
                cid = str(ch.get("id", ""))
                epg = self.guide_by_channel.get(cid, {})
                now_prog = epg.get("now") if isinstance(epg.get("now"), dict) else None
                out.append(
                    {
                        "idx": idx,
                        "num": idx + 1,
                        "id": cid,
                        "name": str(ch.get("display_name", "")),
                        "now": str(now_prog.get("title", "")) if now_prog else "",
                    }
                )
            return out

    def start_web_remote(self) -> None:
        port = int(os.environ.get("OTT_WEB_PORT", "8080"))
        if port <= 0:
            return
        kiosk = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def _send(self, status: int, ctype: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/":
                    self._send(200, "text/html; charset=utf-8", WEB_REMOTE_HTML.encode("utf-8"))
                elif parsed.path == "/manifest.json":
                    manifest = json.dumps(
                        {
                            "name": f"Comando TV ({socket.gethostname()})",
                            "short_name": "Comando TV",
                            "start_url": "/",
                            "display": "standalone",
                            "background_color": "#111014",
                            "theme_color": "#111014",
                        }
                    ).encode("utf-8")
                    self._send(200, "application/manifest+json", manifest)
                elif parsed.path == "/api/state":
                    self._send(
                        200,
                        "application/json",
                        json.dumps(kiosk.get_remote_state()).encode("utf-8"),
                    )
                elif parsed.path == "/api/channels":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        cat_idx = int(qs.get("cat", ["0"])[0])
                    except ValueError:
                        cat_idx = 0
                    rows = kiosk.get_remote_channels(cat_idx)
                    self._send(
                        200,
                        "application/json",
                        json.dumps({"channels": rows}).encode("utf-8"),
                    )
                else:
                    self._send(404, "text/plain", b"not found")

            def do_POST(self) -> None:
                length = min(4096, int(self.headers.get("Content-Length", "0") or 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except ValueError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}

                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/api/action":
                    act = str(payload.get("action", "")).strip()
                    if act in {
                        "up",
                        "down",
                        "left",
                        "right",
                        "ok",
                        "back",
                        "guide",
                        "info",
                        "ch_up",
                        "ch_down",
                        "vol_up",
                        "vol_down",
                        "mute",
                        "reload",
                        "standby",
                    }:
                        kiosk.handle_action([act])
                    self._send(
                        200,
                        "application/json",
                        json.dumps(kiosk.get_remote_state()).encode("utf-8"),
                    )
                elif parsed.path == "/api/tune":
                    cat_idx = payload.get("cat_idx")
                    idx = payload.get("idx")
                    if isinstance(cat_idx, int) and isinstance(idx, int):
                        kiosk._ensure_category_loaded(cat_idx)
                        kiosk.tune_index(cat_idx, idx)
                    self._send(
                        200,
                        "application/json",
                        json.dumps(kiosk.get_remote_state()).encode("utf-8"),
                    )
                else:
                    self._send(404, "text/plain", b"not found")

        try:
            server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
        except OSError as exc:
            LOG.warning("Failed to bind web remote on :%d: %s", port, exc)
            return
        LOG.info("Web remote listening on http://0.0.0.0:%d", port)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def run(self) -> int:
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self.stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        sync_display_mode()
        sync_audio_output(prefer_hdmi=read_hdmi_connected())
        self.start_mpv()
        self.render_overlays()
        self.start_web_remote()

        threading.Thread(target=self.load_catalog_blocking, daemon=True).start()
        threading.Thread(target=self.watchdog_loop, daemon=True).start()

        try:
            while not self.stop_event.is_set():
                if self.mpv_proc is not None and self.mpv_proc.poll() is not None:
                    LOG.warning("mpv exited with code %s", self.mpv_proc.returncode)
                    break
                try:
                    events = self.ipc.read_events()
                except EOFError:
                    break
                for ev in events:
                    self.handle_mpv_event(ev)
        finally:
            self.stop_event.set()
            self.ipc.close()
            if self.mpv_proc is not None and self.mpv_proc.poll() is None:
                self.mpv_proc.terminate()
                try:
                    self.mpv_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.mpv_proc.kill()
        return 0


WEB_REMOTE_HTML = """<!doctype html>
<html lang="pt">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="theme-color" content="#111014">
<link rel="manifest" href="/manifest.json">
<title>Comando TV</title>
<style>
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#111014;color:#f3efe9;padding:14px;max-width:520px;margin:0 auto}
.now{background:#1d1916;border-left:4px solid #e8a838;border-radius:12px;padding:12px 14px;margin-bottom:12px}
.now-ch{font-size:20px;font-weight:700}
.now-epg{font-size:14px;color:#b8b0a8;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:12px}
button{background:#26211e;color:#f3efe9;border:1px solid #3a322c;border-radius:12px;padding:15px 8px;font-size:16px;font-weight:600;cursor:pointer}
button:active{background:#e8a838;color:#111014}
.accent{background:#382b18;border-color:#e8a838;color:#f7c96e}
.row{display:flex;gap:8px;margin-bottom:10px}
input,select{background:#1d1916;color:#f3efe9;border:1px solid #3a322c;border-radius:10px;padding:11px 12px;font-size:16px}
input{flex:1}
.list{display:flex;flex-direction:column;gap:6px;max-height:52vh;overflow-y:auto;padding-bottom:24px}
.item{display:flex;align-items:center;gap:12px;background:#1a1715;border:1px solid #2b2520;border-radius:10px;padding:11px 12px;text-align:left;width:100%}
.item.cur{border-color:#e8a838;background:#2a2218}
.num{font-weight:700;color:#e8a838;min-width:34px;font-size:16px}
.meta{min-width:0;flex:1}
.cname{font-weight:600;font-size:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cepg{font-size:13px;color:#9d958d;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style>
</head>
<body>
<div class="now"><div class="now-ch" id="nowCh">A ligar…</div><div class="now-epg" id="nowEpg"></div></div>
<div class="grid">
  <button class="accent" onclick="act('ch_down')">CH −</button>
  <button onclick="act('guide')">Guia TV</button>
  <button class="accent" onclick="act('ch_up')">CH +</button>
  <button onclick="act('vol_down')">Vol −</button>
  <button onclick="act('mute')" id="muteBtn">Mudo</button>
  <button onclick="act('vol_up')">Vol +</button>
  <button onclick="act('info')">Info</button>
  <button onclick="act('reload')">Recarregar</button>
  <button onclick="act('standby')" id="pBtn">Pausa</button>
</div>
<div class="row">
  <select id="catSel" onchange="loadChannels()"></select>
  <input id="q" type="search" placeholder="Procurar canal…" oninput="renderList()">
</div>
<div class="list" id="list"></div>
<script>
let state=null, channels=[], curCat=0;
async function api(p,body){
  const r=await fetch(p,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  return r.json();
}
function renderState(){
  if(!state)return;
  const ch=state.channel;
  document.getElementById('nowCh').textContent=state.standby?'TV em pausa':(ch?`${String(ch.number).padStart(2,'0')} · ${ch.name}`:'Sem canal');
  document.getElementById('nowEpg').textContent=state.standby?'Toque num canal ou em Pausa para retomar':(ch&&ch.now?`Agora: ${ch.now}`:'');
  document.getElementById('muteBtn').textContent=state.muted?'Com som':`Vol ${state.volume}%`;
  document.getElementById('pBtn').textContent=state.standby?'Retomar':'Pausa';
  const sel=document.getElementById('catSel');
  if(sel.options.length!==state.categories.length){
    sel.innerHTML='';
    for(const c of state.categories){
      const o=document.createElement('option');o.value=c.idx;o.textContent=c.name;sel.appendChild(o);
    }
    curCat=state.active_cat_idx||0;sel.value=String(curCat);
    loadChannels();
  }
  renderList();
}
function renderList(){
  const q=document.getElementById('q').value.trim().toLowerCase();
  const activeId=state&&state.channel?state.channel.id:'';
  const box=document.getElementById('list');
  const filtered=q?channels.filter(c=>c.name.toLowerCase().includes(q)||String(c.num)===q||c.now.toLowerCase().includes(q)):channels;
  box.innerHTML=filtered.slice(0,150).map(c=>`<button class="item${c.id===activeId?' cur':''}" onclick="tune(${curCat},${c.idx})"><div class="num">${String(c.num).padStart(2,'0')}</div><div class="meta"><div class="cname">${esc(c.name)}</div><div class="cepg">${esc(c.now)}</div></div></button>`).join('');
}
function esc(s){return String(s||'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));}
async function loadChannels(){
  curCat=Number(document.getElementById('catSel').value||0);
  const d=await api('/api/channels?cat='+curCat);
  channels=d.channels||[];renderList();
}
async function act(a){state=await api('/api/action',{action:a});renderState();}
async function tune(c,i){state=await api('/api/tune',{cat_idx:c,idx:i});renderState();}
async function refresh(){try{state=await api('/api/state');renderState();}catch(e){}}
refresh();setInterval(refresh,5000);
</script>
</body>
</html>
"""


def main() -> int:
    return OttKiosk().run()


if __name__ == "__main__":
    sys.exit(main())
