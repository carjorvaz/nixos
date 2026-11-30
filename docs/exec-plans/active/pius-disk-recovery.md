# pius: reclaim `zsafe` from 98 % full

Status: **resolved 2026-11-18 14:36 UTC.** All seven `zsafe/persist` snapshots were
destroyed (canary first, then the four with media/model). Pool went from `avail 0` to
**496.8 GiB avail**; fragmentation dropped 75 % → 18 %; services recovered. The 13
missing ebooks were re-imported into Calibre (audio books were already in
`/persist/media/audiobooks`). Irreplaceable personal data was rescued and verified
before any destroy (see "Rescue").

This document supersedes an earlier draft whose slop arithmetic was **wrong** (it
assumed `pool_size/32` with no cap, i.e. 349 GiB; the real cap is 128 GiB — see
"Root cause"). The corrected model is empirically verified.

## Symptom

`zsafe` was at 98 % allocated with every dataset reporting `0B` available:

- `zpool list zsafe`: 10.8T allocated / 11.99T size, 98 % CAP, 75 % FRAG
- 2026-11-18 10:20 UTC → 13:38 UTC: `postgresql` failed writes and went `failed`;
  `hindsight` `inactive` (`hindsight.vaz.ovh` → 502); Home Assistant and
  `systemd-journald` logged ENOSPC; Radarr returned HTTP 500 `disk I/O error`.

`zlocal` (NVMe, `/` + `/nix`) is fine: 24.7 GiB of 236 GiB used.

## Outcome (2026-11-18 14:36 UTC)

| | before | after |
|---|---:|---:|
| free | 129.97 GiB | **626.8 GiB** |
| avail | 0 | **496.8 GiB** |
| CAP | 98 % | **94 %** |
| fragmentation | 75 % | **18 %** |
| snapshot-only space | 523.6 GiB | **0** |

Destroyed: `@pre-postgres-recovery-20260922`, `@pre-hindsight-0.10.2`,
`@post-recovery-nextcloud-20260926` (canary), then `@20231203`, `@20240609`,
`@20250306`, `@mac_archive_offload_20260419_predelete`. No clones/holds existed; each
`zfs destroy` returned 0 and the pool is healthy (`zpool status -x` clean).
Services verified after: postgresql, hindsight (external 200), Radarr, Sonarr,
Jellyfin, Jellyseerr, Transmission all active.

Also done: 13 missing ebooks re-imported into Calibre from the live archive copies
(calibre IDs 397–409; ingest folder emptied); the six audiobooks were already in
`/persist/media/audiobooks`; `/persist/archive/backup_persist_commodus_20241206` and
the commodus legacy datasets were left untouched.

Note: 94 % CAP is still high — the live payload is 10.4 TiB. The headroom comes from
the snapshots; the follow-ups below are what keep it from refilling.

## Root cause

ZFS reserves slop space of `MIN(pool_size >> spa_slop_shift, spa_max_slop)`. On this
system `spa_slop_shift = 5` and `spa_max_slop` is **128 GiB**, so for `zsafe`:

    pool size        = 11,991,548,690,432 B (10.9 TiB)
    size/32          = 349 GiB  → capped to spa_max_slop = 128 GiB
    zsafe/reserved   = 2 GiB refreservation
    write threshold  = 128 + 2 = 130 GiB of free space

Empirical proof (2026-11-18, after the canary):

    free = 164,134,854,656 B (152.86 GiB)
    zfs get available zsafe/persist        = 24,551,301,120 B (22.87 GiB)  → diff 129.997 GiB
    zfs get available zsafe/reserved (owns the 2 GiB refreservation)
                                           = 26,698,731,520 B (24.86 GiB)  → diff 127.997 GiB
    zlocal size/32 = 7.37 GiB, free − avail = 7.31 GiB                        → formula holds

Before the canary, free was **129.97 GiB — about 35 MB below the 130 GiB threshold**,
which is why the pool went from "tight" to ENOSPC everywhere with no gradual warning.
(An earlier version of this document claimed 219 GiB had to be freed; that was wrong.)

## Canary result (2026-11-18 13:37 UTC)

Destroyed three recent snapshots — the plan's low-risk step, expected to free ~5.3 GiB
and *not* change `avail`:

| destroyed | nominal `used` |
|---|---:|
| `@pre-postgres-recovery-20260922T142228Z` | 0.11 GiB |
| `@pre-hindsight-0.10.2` | 0.27 GiB |
| `@post-recovery-nextcloud-20260926T205509Z` | 4.96 GiB |

Actual effect: **freed 23.5 GiB**, because the three snapshots shared ~18 GiB of
deleted torrent debris (The.Invite 8.13, Minority.Report 15.65, lisp-corpus.zip 9.27,
Peaky partials) that only frees when all referencing snapshots are gone.

    before: free 129.97 GiB, avail 0
    after:  free 152.86 GiB, avail 22.87 GiB   (pool still 98 % CAP)

Services recovered immediately: `postgresql` restarted cleanly ("ready to accept
connections"), `hindsight` restarted and now answers **200** locally and at
`https://hindsight.vaz.ovh/health`; Radarr/Sonarr/Jellyfin/Jellyseerr all answer 200.

**Caveat: 22.87 GiB is thin.** Time Machine (quota 2T, 1.42T used) can grow another
~470 GiB, and the pool is still 98 % CAP. This is breathing room, not a fix.

## Remaining snapshots (4)

`usedbysnapshots` = 500.05 GiB; sum of per-snapshot `used` = 361.1 GiB (the 138.9 GiB
difference is blocks shared among these four, which free only when all holders go).

| Snapshot | Used | Holds (deleted from live) |
|---|---:|---|
| `@20231203` | 0.54 | Org notes, old books, Face/Off (1.9 GiB, shared) |
| `@20240609` | 65.02 | **Downton Abbey complete ~67 GiB**, books, Org notes |
| `@mac_archive_offload_20260419_predelete` | 118.40 | **Qwen3.5-35B-A3B Q4_K_M GGUF 20.5 GiB**, older versions of rewritten files |
| `@20250306` | 177.15 | **10 deleted movies ~163 GiB**, Taskmaster ~8 GiB, books ~0.8 GiB, Org notes |

The deleted movies are: Conclave 33.6, Bridget Jones's Baby 31.5, The Spectacular
Now 27.5, The Intern 25.0, Bridget Jones's Diary 24.3, Moana 2 7.6, The Wild Robot
6.8, Wicked 2.7, Mufasa 2.2, The Rescue 2.0. All re-downloadable.

No clones, holds, userrefs, bookmarks, or in-flight `zfs send`; `zfs destroy -nv`
succeeds for all four.

## Options (avail = free − 130 GiB)

Current: free 152.86 GiB, avail 22.87 GiB.

| Option | Destroy | Free after | Avail after |
|---|---|---:|---:|
| **A — all four** | all remaining | 652.9 | **522.9** |
| **B — keep the deleted media** | `@mac_archive`, `@20231203` | 271.8–410.8 | **141.8–280.8** |
| **C — keep Downton** | `@20231203`, `@mac_archive`, `@20250306` | 448.9–587.9 | **318.9–457.9** |

Ranges are guaranteed-lower to best-case; the exact value depends on how much of the
138.9 GiB shared set is freed by the destroyed subset. Measure after each destroy.

Recommendation: **A** gives the most headroom and loses only re-downloadable content
(the media is ~230 GiB, the Qwen GGUF 20.5 GiB; personal data is already rescued).
**B** is the compromise if you want to keep the possibility of restoring those movies
or the model from snapshots — it still buys ≥140 GiB of avail.

After any option the pool stays around **94 % CAP** (destroying all four frees
500 GiB of 10.9 TiB), so the follow-ups below matter.

## Runbook

```sh
# 0. pre-checks
for s in $(zfs list -H -o name -t snapshot -r zsafe/persist); do zfs holds "$s"; done
zfs get -H -o name,value clones -r zsafe/persist | grep -v ' -$'
pgrep -x zfs && echo "send/recv in flight — stop"

# 1. destroy one at a time, measure after each (frees are async; wait ~10 s)
zfs destroy zsafe/persist@mac_archive_offload_20260419_predelete
zpool list -o name,size,alloc,free,cap,frag,freeing zsafe
zfs get -H -o value available zsafe/persist

zfs destroy zsafe/persist@20250306
# ...measure...
zfs destroy zsafe/persist@20240609
# ...measure...
zfs destroy zsafe/persist@20231203
```

Then verify: `zpool status -x zsafe`, `zfs get available zsafe/persist`, and re-run
the service checks below. No service restart should be needed if nothing is failing.

## Service recovery (already done after the canary)

```sh
systemctl restart postgresql hindsight radarr sonarr jellyfin
curl -s -o /dev/null -w '%{http_code}\n' https://hindsight.vaz.ovh/health   # expect 200
```

Verified 2026-11-18 13:39 UTC: postgres active, hindsight active (local and external
200), Radarr/Sonarr/Jellyfin/Jellyseerr 200, no `disk I/O error` since the restart.

## Rescue (done, verified before destruction)

116 files / 407.5 MiB existed only inside snapshots: 3 Mafalda videos (388 MiB),
9 Carlos Org/travel notes, 104 Nextcloud file revisions. They are at
**`~/snapshot-rescue/pius-2026-11-18/`** (Mac), with `MANIFEST.tsv` and `raw/`
preserving snapshot provenance; **all 116 sha256 values were re-computed on pius from
the snapshot sources and match 116/116**.

Everything else in the snapshots duplicates live data (`/persist/media/audiobooks`,
`/persist/archive/…`), is re-downloadable media/models, or is junk (torrent partials).

Limits: `/persist/archive` (866,580 files) was checked at directory depth 1–2 only;
media inventory is approximate but re-downloadable.

## Sanity checks performed (2026-11-18)

1. Slop formula and cap verified empirically on `zlocal` and `zsafe` (see "Root
   cause"); the 35 MB margin explains the sudden outage.
2. Sharing semantics verified on a scratch `zlocal` dataset: two snapshots sharing a
   deleted 100 MiB file each report `used ≈ 0`; destroying the first frees ~0, the
   second frees 99 MiB; `usedbysnapshots` equals the settled file size.
3. `zfs destroy -nv` for every snapshot; no clones/holds/userrefs/bookmarks/send.
4. Rescue integrity 116/116 sha256 against snapshot sources.
5. Inventory spot checks (deleted movies absent live/present in `@20250306`, Qwen
   GGUF in `@mac_archive`, rescued personal files in their snapshots).

## Follow-ups (why this happened and how to avoid a repeat)

1. **Free-space alarm at the right threshold.** The pool died 35 MB below 130 GiB
   free. Alert on `free < 200 GiB` (or `avail < 50 GiB`), not on percentage alone.
2. **Time Machine quota (2T) is far larger than the pool can absorb.** Lower it to
   ~1.5T or move TM off this pool; it can eat the 22.9 GiB of headroom in days.
3. **No snapshot policy on `/persist`.** The seven snapshots were ad hoc manual ones
   and pinned 523.6 GiB. Add a bounded sanoid template (e.g. `daily = 7, weekly = 4,
   monthly = 12`, `frequently = 0`) or destroy manual snapshots once served.
4. **Dataset layout.** `/persist/media` and `/persist/archive` share the dataset with
   service state, so every snapshot carries media churn. Split them into
   `zsafe/media` / `zsafe/archive` and keep `/persist` snapshots small. The legacy
   `commodus*/aurelius*/old_mirror*` datasets belong in `zsafe/archive/<host>/<date>`
   on other media — which also addresses the pending filesystem reorg.
5. **Fragmentation** is 75 %; reclaim will not fix that. Scrub is already monthly.
