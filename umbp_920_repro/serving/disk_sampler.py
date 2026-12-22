"""Sample /proc/diskstats for nvme*n1 every --interval s: bytes read and I/Os in flight.

One JSONL row per sample: {"t": wall, "rd": {dev: bytes_read_total}, "inflight": {dev: n}}.
"""
import argparse, json, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--interval", type=float, default=0.02)
args = ap.parse_args()
with open(args.out, "w", buffering=1) as f:
    while True:
        rd, inflight = {}, {}
        for line in open("/proc/diskstats"):
            p = line.split()
            if p[2].startswith("nvme") and p[2].endswith("n1"):
                rd[p[2]] = int(p[5]) * 512   # sectors read
                inflight[p[2]] = int(p[11])  # I/Os currently in flight
        f.write(json.dumps({"t": time.time(), "rd": rd, "inflight": inflight}) + "\n")
        time.sleep(args.interval)
