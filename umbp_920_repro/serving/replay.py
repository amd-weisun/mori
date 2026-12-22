#!/usr/bin/env python3
"""Seeded multi-turn replay for the #920 TP4 A/B (synthetic stand-in for an agentic trace).

Sessions carry long token-id prefixes; every later turn re-sends the whole
conversation plus new tokens. With the GPU KV pool capped below the working
set, a returning session's prefix is restored from the UMBP SSD tier through
the layer-wise loader -- the path #920 is about.

Phase 1: turn 1 of every session (cold prefill, fills the tier).
Phase 2..T: later turns, shuffled with a fixed seed. The request order, the new
prompt tokens and the lengths are identical across arms; generated tokens (which
later turns re-send) can differ between runs, so prefixes match in length, not
always in content. Without --flush-between-turns, a returning session may still
find its prefix in the GPU cache.

Writes one JSON line per request plus diskstats snapshots at phase boundaries.
"""
import argparse
import json
import random
import threading
import time
from queue import Queue

import requests


def diskstats():
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            name = p[2]
            if name.startswith("nvme") and name.endswith("n1"):
                out[name] = {"rd_ios": int(p[3]), "rd_bytes": int(p[5]) * 512,
                             "wr_ios": int(p[7]), "wr_bytes": int(p[9]) * 512}
    return out


def text_tokens(args):
    """Real text (docs and source) tokenized with the served model's tokenizer."""
    import glob
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    text = []
    for path in sorted(glob.glob(args.text_glob, recursive=True)):
        try:
            with open(path, errors="ignore") as f:
                text.append(f.read())
        except OSError:
            pass
    return tok.encode("\n\n".join(text), add_special_tokens=False)


def build_sessions(args):
    rng = random.Random(args.seed)
    corpus = text_tokens(args) if args.text_glob else None
    cursor = 0

    def take(n):
        nonlocal cursor
        if corpus is None:
            return [rng.randrange(1000, 100000) for _ in range(n)]
        if cursor + n > len(corpus):
            cursor = 0
        out = corpus[cursor:cursor + n]
        cursor += n
        return out

    sessions = []
    for s in range(args.sessions):
        length = rng.choice(args.prefix_lens)
        prefix = take(length)
        turns = [take(args.turn_tokens) for _ in range(args.turns - 1)]
        sessions.append({"id": s, "prefix": prefix, "turns": turns})
    return sessions


def run_request(url, input_ids, max_new_tokens):
    body = {"input_ids": input_ids, "stream": True,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens,
                                "ignore_eos": True}}
    t0 = time.perf_counter()
    ttft = None
    last = None
    with requests.post(url + "/generate", json=body, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw or not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            msg = json.loads(data)
            if ttft is None:
                ttft = time.perf_counter() - t0
            last = msg
    latency = time.perf_counter() - t0
    meta = (last or {}).get("meta_info", {})
    return {"ttft": ttft, "latency": latency, "output_ids": (last or {}).get("output_ids"),
            "text": (last or {}).get("text"), "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"), "completion_tokens": meta.get("completion_tokens"),
            "cached_tokens_details": meta.get("cached_tokens_details"),
            "spec_verify_ct": meta.get("spec_verify_ct"),
            "spec_accept_length": meta.get("spec_accept_length"),
            "spec_accept_rate": meta.get("spec_accept_rate")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=48)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--prefix-lens", type=int, nargs="+", default=[16384, 24576, 32768])
    ap.add_argument("--turn-tokens", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=920)
    ap.add_argument("--text-glob", default=None, help="build prompts from real text files")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--flush-between-turns", action="store_true",
                    help="flush the GPU prefix cache before each turn >= 2, so it restores from storage")
    args = ap.parse_args()

    sessions = build_sessions(args)
    # history[s] = token ids the next turn of session s re-sends.
    history = {s["id"]: list(s["prefix"]) for s in sessions}
    lock = threading.Lock()
    out = open(args.out, "w")

    def phase(name, items):
        q = Queue()
        for it in items:
            q.put(it)
        snap0, t0 = diskstats(), time.time()

        def worker():
            while True:
                try:
                    sid, turn = q.get_nowait()
                except Exception:
                    return
                with lock:
                    ids = list(history[sid])
                    if turn > 0:
                        ids += sessions[sid]["turns"][turn - 1]
                start = time.time()
                try:
                    res = run_request(args.url, ids, args.max_new_tokens)
                    err = None
                except Exception as e:  # noqa: BLE001 - recorded, not fatal
                    res, err = {}, repr(e)
                with lock:
                    if res.get("output_ids"):
                        history[sid] = ids + res["output_ids"]
                    rec = {"phase": name, "session": sid, "turn": turn, "input_len": len(ids),
                           "start": start, "error": err, **{k: v for k, v in res.items()}}
                    out.write(json.dumps(rec) + "\n")
                    out.flush()

        threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        snap1, t1 = diskstats(), time.time()
        out.write(json.dumps({"phase_summary": name, "t0": t0, "t1": t1, "requests": len(items),
                              "disk": {d: {k: snap1[d][k] - snap0[d][k] for k in snap1[d]}
                                       for d in snap1}}) + "\n")
        out.flush()
        print(f"[replay] {name}: {len(items)} requests in {t1 - t0:.1f}s", flush=True)

    rng = random.Random(args.seed + 1)
    phase("turn1", [(s["id"], 0) for s in sessions])
    for turn in range(1, args.turns):
        if args.flush_between_turns:
            time.sleep(5)  # let the previous turn's offloads drain
            for _ in range(120):
                if requests.post(f"{args.url}/flush_cache", timeout=600).status_code == 200:
                    break
                time.sleep(1)
        order = [(s["id"], turn) for s in sessions]
        rng.shuffle(order)
        phase(f"turn{turn + 1}", order)
    out.close()


if __name__ == "__main__":
    main()
