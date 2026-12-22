#!/usr/bin/env python3
"""Summarize the paired pilot: base / patch / off (patch binary, split disabled).

Group-ready time for a trial = max latency over its readers (all readers start
together; for shared readers that is the TP-rank analogue of "group 0 ready").
Device bytes/ops are /proc/diskstats deltas over the trial window, summed over
the node's nvme*n1 devices (physical reads, direct I/O so no page cache).
"""
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results")


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


trials = defaultdict(lambda: defaultdict(list))  # (arm, cfg) -> round -> [rows]
for path in sorted(glob.glob(os.path.join(root, "*_r*.csv"))):
    rnd = os.path.basename(path).rsplit("_r", 1)[1].split(".")[0]
    with open(path) as f:
        by_trial = defaultdict(list)
        for row in csv.DictReader(f):
            cfg = (row["shape"], int(row["batch"]), int(row["readers"]), int(row["shared"]))
            by_trial[(row["arm"], cfg, int(row["trial"]))].append(row)
        for (arm, cfg, t), rows in by_trial.items():
            trials[(arm, cfg)][rnd].append(rows)

summary = {}
bad = []
for (arm, cfg), rounds in trials.items():
    ready, per_round_median, nv_bytes, nv_ios, logical = [], [], [], [], []
    for rnd, ts in sorted(rounds.items()):
        r_ready = []
        for rows in ts:
            lat = max(float(r["latency_us"]) for r in rows)
            r_ready.append(lat)
            nv_bytes.append(int(rows[0]["nvme_read_bytes"]))
            nv_ios.append(int(rows[0]["nvme_read_ios"]))
            keys_per_reader = cfg[1] * (1 if cfg[0].startswith("synth") else 2)
            logical.append(int(rows[0]["logical_bytes"]) * (1 if cfg[3] else cfg[2]))
            for r in rows:
                if int(r["ok_keys"]) != keys_per_reader or r["verified"] == "0":
                    bad.append((arm, cfg, rnd, r["trial"], r["ok_keys"], r["verified"]))
        ready += r_ready
        per_round_median.append(statistics.median(r_ready))
    summary[(arm, cfg)] = dict(
        n=len(ready),
        p50=statistics.median(ready),
        p99=pct(ready, 99),
        spread=(min(per_round_median), max(per_round_median)),
        bytes=statistics.median(nv_bytes),
        ios=statistics.median(nv_ios),
        logical=statistics.median(logical),
    )


def label(cfg):
    shape, b, r, shared = cfg
    who = "1 reader" if r == 1 else (f"{r} shared" if shared else f"{r} distinct")
    return f"{shape:>12} b={b:<3} {who:<10}"


cfgs = sorted({c for (_, c) in summary}, key=lambda c: (c[0].startswith("synth"),
                                                         int(c[0][5:]) if c[0].startswith("synth") else c[0],
                                                         c[1], c[2], c[3]))
present = {a for (a, _) in summary}
arms = [a for a in ("base", "patch", "off", "min4k") if a in present] + sorted(
    present - {"base", "patch", "off", "min4k"})
ref = "base" if "base" in present else "off"
print(f"{'config':<32} {'arm':<6} {'n':>4} {'p50 ms':>8} {'p99 ms':>8} {'round medians ms':>18} "
      f"{'dev MB':>8} {'dev ops':>8} {'logical MB':>10} {'dev/log':>7}  p50 vs {ref}")
for c in cfgs:
    base = summary.get((ref, c))
    for a in arms:
        s = summary.get((a, c))
        if not s:
            continue
        lo, hi = s["spread"]
        vs = ""
        if base and a != ref:
            vs = f"{(s['p50'] / base['p50'] - 1) * 100:+.1f}%"
        print(f"{label(c):<32} {a:<6} {s['n']:>4} {s['p50']/1e3:>8.2f} {s['p99']/1e3:>8.2f} "
              f"{lo/1e3:>8.2f}-{hi/1e3:<8.2f} {s['bytes']/1e6:>8.2f} {s['ios']:>8.0f} "
              f"{s['logical']/1e6:>10.2f} {s['bytes']/max(s['logical'],1):>7.3f}  {vs}")
    print()
print("trials with failed keys or failed verification:", len(bad))
for b in bad[:20]:
    print("  ", b)
