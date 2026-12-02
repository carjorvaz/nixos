{
  config,
  lib,
  pkgs,
  ...
}:

# Persist the Strata engine's /metrics counters to daily JSONL under /persist and
# emit journald warnings on decode drift, consecutive scrape failures, eviction
# bursts, or GPU thermal excursions. Stores counters only, never request payloads.
let
  cfg = config.services.tiberius-strata-telemetry;
  strataCfg = config.services.tiberius-strata or { };
  strataEnabled = strataCfg.enable or false;
  strataUpstreamPort = strataCfg.upstreamPort or 8081;

  telemetryScript = pkgs.writeText "tiberius-strata-telemetry.py" ''
    #!/usr/bin/env python3
    from __future__ import annotations

    from collections import deque
    from datetime import datetime, timedelta, timezone
    import json
    import os
    from pathlib import Path
    import signal
    import statistics
    import syslog
    import threading
    import time
    import urllib.error
    import urllib.request


    def parse_seconds(raw: str, default: float) -> float:
        text = raw.strip().lower()
        if not text:
            return default
        if text.endswith("s"):
            text = text[:-1]
        return max(1.0, float(text))


    def warn(msg: str) -> None:
        syslog.syslog(syslog.LOG_WARNING, msg)


    def info(msg: str) -> None:
        syslog.syslog(syslog.LOG_INFO, msg)


    def prune_old_files(data_dir: Path, retention_days: int, today: datetime) -> None:
        cutoff = (today - timedelta(days=retention_days)).strftime("%Y-%m-%d") + ".jsonl"
        for path in data_dir.glob("*.jsonl"):
            if path.name < cutoff:
                try:
                    path.unlink()
                except OSError:
                    pass


    def fetch_metrics(url: str) -> dict | None:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None


    def main() -> int:
        data_dir = Path(os.environ["STRATA_TELEMETRY_DATA_DIR"])
        metrics_url = os.environ["STRATA_TELEMETRY_URL"]
        retention_days = int(os.environ.get("STRATA_TELEMETRY_RETENTION_DAYS", "14"))
        interval = parse_seconds(os.environ.get("STRATA_TELEMETRY_INTERVAL", "15s"), 15.0)
        boot_delay = parse_seconds(os.environ.get("STRATA_TELEMETRY_BOOT_DELAY", "60s"), 60.0)

        data_dir.mkdir(parents=True, exist_ok=True)
        syslog.openlog("strata-telemetry", 0, syslog.LOG_DAEMON)

        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda _s, _f: stop.set())

        if stop.wait(boot_delay):
            return 0

        consecutive_fails = 0
        tok_samples: deque[float] = deque(maxlen=20)
        decode_low = False
        evictions_hist: deque[tuple[float, int]] = deque()
        last_eviction_warn = 0.0
        gpu_hot = False
        last_pruned_day: str | None = None

        next_tick = time.monotonic()
        while not stop.is_set():
            now_utc = datetime.now(timezone.utc)
            now_mono = time.monotonic()
            stamp = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            day = now_utc.strftime("%Y-%m-%d")
            out_file = data_dir / f"{day}.jsonl"

            if day != last_pruned_day:
                prune_old_files(data_dir, retention_days, now_utc)
                last_pruned_day = day

            raw = fetch_metrics(metrics_url)
            if raw is None:
                with out_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"ts": stamp, "state": "down"}, separators=(",", ":")) + "\n")
                consecutive_fails += 1
                if consecutive_fails == 2:
                    warn(
                        f"strata /metrics unreachable for two consecutive scrapes "
                        f"(engine down, loading, or {metrics_url} not answering); writing state=down until it returns"
                    )
            else:
                live = raw.get("live") or {}
                engine = raw.get("engine") or {}
                conv_cache = raw.get("conversation_cache") or {}
                hw = raw.get("hardware") or {}
                totals = raw.get("totals") or {}

                record = {
                    "ts": stamp,
                    "state": live.get("state") or "unknown",
                    "tok_s": live.get("tok_s"),
                    "tok_s_mean": live.get("tok_s_mean"),
                    "expert_slots": engine.get("expert_slots"),
                    "vram_free_mib": engine.get("vram_free_mib"),
                    "parks": conv_cache.get("parks"),
                    "restores": conv_cache.get("restores"),
                    "evictions": conv_cache.get("evictions"),
                    "gpu_temp": hw.get("gpu_temp"),
                    "gpu_power": hw.get("gpu_power"),
                    "requests": totals.get("requests"),
                    "output_tokens": totals.get("output_tokens"),
                }
                with out_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")

                if consecutive_fails > 0:
                    if consecutive_fails >= 2:
                        info(f"strata /metrics recovered after {consecutive_fails} consecutive failed scrapes")
                    consecutive_fails = 0

                state = record["state"]
                mean = record["tok_s_mean"]
                if (
                    state == "generating"
                    and isinstance(mean, (int, float))
                    and not isinstance(mean, bool)
                    and mean > 0
                ):
                    if len(tok_samples) == tok_samples.maxlen:
                        med = statistics.median(tok_samples)
                        if med > 0 and mean < 0.70 * med:
                            if not decode_low:
                                warn(
                                    f"strata decode drift: live.tok_s_mean={mean} is below 70% of the "
                                    f"20-answering-sample median {med:.2f} (state=generating); check VRAM pressure "
                                    f"and the conversation cache"
                                )
                                decode_low = True
                        elif decode_low and mean >= 0.80 * med:
                            decode_low = False
                    tok_samples.append(float(mean))

                evictions = record["evictions"]
                if isinstance(evictions, int) and not isinstance(evictions, bool):
                    if evictions_hist and evictions < evictions_hist[-1][1]:
                        evictions_hist.clear()
                    evictions_hist.append((now_mono, evictions))
                    while evictions_hist and evictions_hist[0][0] < now_mono - 1800.0:
                        evictions_hist.popleft()
                    base_ev = None
                    for ts, val in evictions_hist:
                        if ts <= now_mono - 300.0:
                            base_ev = val
                    if base_ev is not None:
                        delta = evictions - base_ev
                        if delta > 5 and (now_mono - last_eviction_warn) >= 300.0:
                            warn(
                                f"strata conversation-cache evictions +{delta} in the last 5 min "
                                "(RAM admission pressure)"
                            )
                            last_eviction_warn = now_mono

                gpu_temp = record["gpu_temp"]
                if isinstance(gpu_temp, (int, float)) and not isinstance(gpu_temp, bool):
                    if gpu_temp >= 82:
                        if not gpu_hot:
                            warn(
                                f"strata GPU temp {gpu_temp} C is at or above 82 C "
                                "(operational limit 89 C, slowdown 91 C); check airflow/fan before a long prefill"
                            )
                            gpu_hot = True
                    elif gpu_hot and gpu_temp < 78:
                        gpu_hot = False

            next_tick += interval
            wait = next_tick - time.monotonic()
            if wait < 0:
                next_tick = time.monotonic()
                wait = 0.0
            if stop.wait(wait):
                break

        return 0


    if __name__ == "__main__":
        raise SystemExit(main())
  '';
in
{
  options.services.tiberius-strata-telemetry = {
    enable = lib.mkEnableOption "persisting the tiberius Strata /metrics counters and warning on engine drift";

    dataDir = lib.mkOption {
      type = lib.types.strMatching "^/[^[:space:]]+$";
      default = "/persist/strata/metrics";
      description = ''
        Directory for daily `YYYY-MM-DD.jsonl` counter logs under `/persist/strata`.
      '';
    };

    interval = lib.mkOption {
      type = lib.types.strMatching "^[1-9][0-9]*s?$";
      default = "15s";
      description = ''
        Time span in seconds between `/metrics` scrapes (e.g. `"15s"` or `"15"`).
      '';
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = strataEnabled;
        message = "services.tiberius-strata-telemetry requires services.tiberius-strata.enable = true.";
      }
    ];

    systemd = {
      tmpfiles.rules = [
        # Preserve root:root ownership for existing 0640 JSONL logs under /persist/strata/metrics.
        "d ${cfg.dataDir} 0755 root root -"
      ];

      services.tiberius-strata-telemetry = {
        description = "Scrape tiberius Strata /metrics into /persist and warn on drift";
        wantedBy = [ "multi-user.target" ];
        # Not ordered after tiberius-strata.service: an engine outage is recorded
        # as {"state":"down"} rather than cascading unit failures.
        serviceConfig = {
          Type = "simple";
          ExecStart = "${pkgs.python312}/bin/python3 ${telemetryScript}";
          Restart = "always";
          RestartSec = "15s";
          UMask = "0027";
          CapabilityBoundingSet = "";
          IPAddressAllow = [ "127.0.0.1/32" ];
          IPAddressDeny = [ "any" ];
          LockPersonality = true;
          NoNewPrivileges = true;
          PrivateDevices = true;
          ProtectSystem = "strict";
          ProtectHome = true;
          PrivateTmp = true;
          ProtectKernelTunables = true;
          ProtectKernelModules = true;
          ProtectControlGroups = true;
          RestrictSUIDSGID = true;
          ReadWritePaths = [ cfg.dataDir ];
          RestrictAddressFamilies = [
            "AF_INET"
            "AF_INET6"
            "AF_UNIX"
          ];
        };
        environment = {
          STRATA_TELEMETRY_DATA_DIR = cfg.dataDir;
          STRATA_TELEMETRY_URL = "http://127.0.0.1:${toString strataUpstreamPort}/metrics";
          STRATA_TELEMETRY_INTERVAL = cfg.interval;
          STRATA_TELEMETRY_BOOT_DELAY = "60s";
          STRATA_TELEMETRY_RETENTION_DAYS = "14";
        };
      };
    };
  };
}
