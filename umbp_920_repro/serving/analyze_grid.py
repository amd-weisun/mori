"""Summarize performance-grid cells: base vs patch, per (prefix, concurrency).

usage: analyze_grid.py <results_root> [--page-tokens 64] [--page-bytes 3579648] [--glob 'grid_*']
Per cell and arm, over the restore turns (turn >= 2):
  TTFT p50/p90, restore req/s, drive GB, drive bytes / restored-object bytes (amplification),
  group-0 wait p50 (linker load-timing log, rows inside the restore window).
Repeats are listed and their mean is compared.
"""

import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100
    f = int(k)
    return xs[f] if f + 1 >= len(xs) else xs[f] + (xs[f + 1] - xs[f]) * (k - f)


def cell_stats(path, timing, page_tokens, page_bytes):
    reqs, phases = [], {}
    for line in open(path):
        r = json.loads(line)
        if "phase_summary" in r:
            phases[r["phase_summary"]] = r
        else:
            reqs.append(r)
    restore = [r for r in reqs if r["turn"] > 0 and not r.get("error")]
    cold = [r for r in reqs if r["turn"] == 0 and not r.get("error")]
    rp = [p for p in phases if p != "turn1"]
    if not restore or not rp:
        return None
    t0 = min(phases[p]["t0"] for p in rp)
    t1 = max(phases[p]["t1"] for p in rp)
    drive = sum(sum(d["rd_bytes"] for d in phases[p]["disk"].values()) for p in rp)
    storage_tok = sum(((r.get("cached_tokens_details") or {}).get("storage") or 0) for r in restore)
    logical = storage_tok / page_tokens * page_bytes
    g0 = [t["group0_ms"] for t in timing if t0 <= t.get("wall", 0) <= t1 + 5 and t.get("group0_ms") is not None]
    out_tok = sum(len(r.get("output_ids") or []) for r in restore)
    return {
        "n": len(restore),
        "ttft_p50": pct([r["ttft"] for r in restore], 50),
        "ttft_p90": pct([r["ttft"] for r in restore], 90),
        "cold_ttft_p50": pct([r["ttft"] for r in cold], 50),
        "req_s": len(restore) / (t1 - t0),
        "out_tok_s": out_tok / (t1 - t0),
        "drive_gb": drive / 1e9,
        "amp": drive / logical if logical else float("nan"),
        "g0_p50": pct(g0, 50),
        "restored_frac": sum(1 for r in restore if ((r.get("cached_tokens_details") or {}).get("storage") or 0) > 0)
        / len(restore),
        "errors": sum(1 for r in reqs if r.get("error")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--glob", default="grid_*")
    ap.add_argument("--page-tokens", type=int, default=64)
    ap.add_argument("--page-bytes", type=int, default=2912256 + 667392)  # GLM-5.2 KV + indexer
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cells = defaultdict(lambda: defaultdict(list))  # (prefix, conc) -> arm -> [stats per repeat]
    for d in sorted(glob.glob(os.path.join(args.root, args.glob))):
        m = re.search(r"_r(\d+)_(base|patch)$", d)
        if not m:
            continue
        arm = m.group(2)
        timing = []
        for t in glob.glob(os.path.join(d, "load_timing.*.jsonl")):
            timing += [json.loads(x) for x in open(t) if x.strip()]
        for f in sorted(glob.glob(os.path.join(d, "cell_*.jsonl"))):
            cm = re.search(r"cell_(p\d+|mixed)_c(\d+)\.jsonl$", f)
            s = cell_stats(f, timing, args.page_tokens, args.page_bytes)
            if s:
                s["rep"] = int(m.group(1))
                cells[(cm.group(1), int(cm.group(2)))][arm].append(s)

    def key(c):
        p, conc = c
        return (1 if p == "mixed" else 0, int(p[1:]) if p != "mixed" else 0, conc)

    def mean(xs):
        xs = [x for x in xs if x == x]
        return statistics.mean(xs) if xs else float("nan")

    hdr = (f"{'cell':>14} | {'TTFT p50 (s) base→patch':>26} {'Δ':>6} | {'p90 base→patch':>17} | "
           f"{'req/s base→patch':>18} {'Δ':>6} | {'g0 wait ms':>15} | {'drive amp':>11} | n")
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for c in sorted(cells, key=key):
        b, p = cells[c].get("base", []), cells[c].get("patch", [])
        if not b or not p:
            continue
        f = {k: (mean([x[k] for x in b]), mean([x[k] for x in p])) for k in b[0] if k != "rep"}
        name = f"{c[0]}/c{c[1]}"
        d_ttft = (f["ttft_p50"][1] / f["ttft_p50"][0] - 1) * 100
        d_rps = (f["req_s"][1] / f["req_s"][0] - 1) * 100
        reps_b = "/".join(f"{x['ttft_p50']:.3f}" for x in sorted(b, key=lambda x: x["rep"]))
        reps_p = "/".join(f"{x['ttft_p50']:.3f}" for x in sorted(p, key=lambda x: x["rep"]))
        print(f"{name:>14} | {f['ttft_p50'][0]:8.3f} → {f['ttft_p50'][1]:8.3f}      {d_ttft:+5.1f}% | "
              f"{f['ttft_p90'][0]:6.3f} → {f['ttft_p90'][1]:6.3f} | {f['req_s'][0]:7.3f} → {f['req_s'][1]:7.3f} "
              f"{d_rps:+5.1f}% | {f['g0_p50'][0]:6.1f} → {f['g0_p50'][1]:5.1f} | "
              f"{f['amp'][0]:4.2f} → {f['amp'][1]:4.2f} | {int(f['n'][0])}  reps b[{reps_b}] p[{reps_p}]")
        summary[name] = {k: {"base": v[0], "patch": v[1]} for k, v in f.items()}
        summary[name]["reps"] = {"base": b, "patch": p}
    if args.json:
        json.dump(summary, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
