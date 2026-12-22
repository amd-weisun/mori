# Reproducing the #920 SSD gap-split measurements

These scripts produced the numbers in the PR "perf(umbp): skip the gap between range clusters in SSD ranged GETs" (ROCm/mori#920). They are not part of the PR.

There are two levels:

- **Pilot** (`pilot/`): one GPU calls `BatchGetRanges` on objects with SGLang's packed-draft layout, against a local SSD tier. It takes about 3 minutes per A/B.
- **Serving** (`serving/`): GLM-5.2-MXFP4 with EAGLE, TP4, a pure-SSD UMBP tier, and SGLang's direct UMBP linker. It takes about 1.5 hours for the key cells with 2 repeats: the first server launch reads the weights (about 13 minutes from network storage), and later launches take 3–4 minutes.

Both compare a **base** mori tree (`main` at the PR's merge base) with a **patch** tree (the PR).

## 1. Get the scripts and the two trees

This branch is the PR commit plus this directory, so its checkout serves as the patch tree:

```bash
git clone -b umbp/ssd-extent-split-920-repro https://github.com/amd-weisun/mori.git mori-patch
git clone https://github.com/ROCm/mori.git mori-base
git -C mori-base checkout "$(git -C mori-patch rev-parse HEAD~2)"   # the PR's merge base
for t in mori-base mori-patch; do git -C $t submodule update --init 3rdparty/spdlog 3rdparty/msgpack-c; done
export MORI_BASE=$PWD/mori-base MORI_PATCH=$PWD/mori-patch REPRO=$PWD/mori-patch/umbp_920_repro
```

The PR's numbers compare `main` at `8709fb8c` with `e7b257d7`. The PR's final commit has the same read path as `e7b257d7`. It differs in splitting being off by default (the scripts turn it on with `UMBP_SSD_EXTENT_SPLIT_MIN_GAP=262144`, which is what `e7b257d7` did by default), in comments and docs, in an assert that replaces an unreachable branch, in how resolve bytes are counted for local ranged reads with gaps (metrics only), and in a rebase over unrelated upstream commits.

## 2. What you need

- MI355X (gfx950) and a local NVMe volume that supports `O_DIRECT`. The numbers came from one LVM volume striped over 8 drives.
  - The scripts put the SSD tier in a scratch directory on it, mounted as `/nvme` in the containers.
  - Allow up to 720 GB per arm; actual use is far lower.
  - The pilot's drive counters cover every `nvme*n1` on the node, so keep the node otherwise idle.
- The `amd/GLM-5.2-MXFP4` checkpoint at revision `386bd0e4` (serving only). Point `MODEL` at its snapshot directory, or at a plain download directory. The other-model tables also need `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (`3710dfe1`) and `amd/GLM-5.3-Flash-Quark-MXFP4` (`b5688f25`).
- Docker, and the image `rocm/sgl-dev:v0.5.23-rocm720-mi35x-20261122`: SGLang `b34a52fc`, ROCm 7.2, with mori's build dependencies.

## 3. Containers

```bash
export MODEL=/path/to/models--amd--GLM-5.2-MXFP4/snapshots/386bd0e4ec821f7b07975701cec3c3b953a5576a
$REPRO/serving/make_containers.sh /path/on/nvme/scratch
```

This creates `sgl920-base` and `sgl920-patch`, and installs mori from `$MORI_BASE` and `$MORI_PATCH` into them. It stops on a failed build. Re-running it recreates both containers. The containers mount only `$MODEL`'s model directory, so re-run it after pointing `MODEL` at another model.

## 4. Pilot

```bash
docker exec -w "$REPRO" sgl920-base bash pilot/build.sh "$MORI_BASE"  build-base  bench_base
docker exec -w "$REPRO" sgl920-base bash pilot/build.sh "$MORI_PATCH" build-patch bench_patch
docker exec -w "$REPRO" sgl920-base bash pilot/run_ab.sh ./bench_base ./bench_patch /nvme pilot-results
python3 "$REPRO/pilot/analyze.py" "$REPRO/pilot-results"
```

`run_ab.sh` runs two rounds in alternating order (patch, base, base, patch), with 30 trials per configuration in each round.

- **Batch size.** `b=` in the summary is pages per call. Each page is two keys (KV and indexer), so `b=16` is 32 keys per `BatchGetRanges` call.
- **`group0` rows** are the packed head-and-tail reads, with ranges in SGLang's wire order:
  - `p50 ms` compares base with patch;
  - `dev/log` is the drive bytes divided by the requested bytes.
- **Controls:**
  - `group1`, `nodraft` and the small `synth*` gaps are contiguous or below the split threshold;
  - `synth262144` and larger are gaps the patch skips.
- **Checks:**
  - the first trial of every configuration is byte-verified;
  - failed keys are counted on every trial;
  - the summary's last line counts trials with either problem.

## 5. Serving A/B

```bash
$REPRO/serving/ab_key_cells.sh       # base and patch, 2 repeats each, ~1.5 h
python3 $REPRO/serving/analyze_grid.py $REPRO/serving/results --glob 'rk_stock*'   # SGLang's stock loader
python3 $REPRO/serving/analyze_grid.py $REPRO/serving/results --glob 'rk_ord*'     # pipelined loader
```

That reproduces the PR's GLM-5.2 tables at the 30 s read lease. The other tables use the same script with a different tag, so their results don't mix with these:

| PR table | Command | Analyze with `--glob` |
|---|---|---|
| GLM-5.2, default read lease | `TAG=l3 MIXED_ONLY=1 SSD_READ_LEASE_MS=3000 ab_key_cells.sh` | `'l3_stock*'`, `'l3_ord*'` |
| GLM-5.3 | `TAG=g53 SSD_READ_LEASE_MS=3000 ab_key_cells.sh`, with `MODEL` at GLM-5.3 | `'g53_stock*'`, `'g53_ord*'` |
| GLM-5.3-Flash | `TAG=g53f SSD_READ_LEASE_MS=3000 SPEC_ARGS=none EXTRA_SERVER_ARGS="--dsa-prefill-backend tilelang --dsa-decode-backend tilelang" STOCK_PREFIXES="32768 65536 131072" MAX_TOKENS_LONG=300000 ab_key_cells.sh`, with `MODEL` at GLM-5.3-Flash | `'g53f_stock*'`, `'g53f_ord*'` |

GLM-5.3-Flash runs without its draft model, because SGLang `b34a52fc`'s direct linker refuses hybrid-linear pools with packed draft KV, and with the TileLang DSA backends, which its `index_kpool` needs on ROCm. Its objects are not GLM-5.2's size, so read its drive GB, not the amplification column. GLM-5.3's objects are GLM-5.2's size.

**Schedule.** `ab_key_cells.sh` runs the base and patch arms one at a time on GPUs 0–3, so they never share the drives, with two repeats in alternating order. Every launch starts a fresh UMBP standalone server with an empty SSD tier, then SGLang.

**The cells:**

| Tag | Cells |
|---|---|
| `rk_stock` | 64K and 128K prefixes, concurrency 1, stock loader |
| `rk_stockmix` | Synthetic multi-turn replay (48 sessions, 8–64K prefixes, 4 turns), concurrency 16, stock loader |
| `rk_ord`, `rk_ordmix` | The same cells with the pipelined loader |

**GPU cache.** The single-prefix cells flush the GPU cache between turns (`--flush-between-turns`), so every follow-up turn restores its whole prefix from SSD. The replay cells don't flush, so a few follow-up requests (about 5%) are served from the GPU cache.

**Failed runs.** A failed launch is listed at the end and makes the script exit non-zero. The details are in `serving/logs/<tag>_<arm>.log` and `serving/results/<tag>_<arm>/` (the `sglang.log` and `umbp_server.log` files).

**What the analyzer reports**, for each cell and arm:
- restore TTFT p50/p90 over every follow-up turn (including the replay's few GPU-cache hits);
- restore throughput: follow-up requests divided by the time from the first follow-up turn's start to the last one's end. In the single-prefix cells that span includes a fixed pause of about 5 s for the flush between turns, which dilutes the change a little;
- group-0 wait, from the linker's load-timing log;
- drive amplification: drive bytes read, from `/proc/diskstats`, divided by the bytes of the restored objects (stored tokens ÷ 64 × the object bytes per page, `--page-bytes`, GLM-5.2's by default).

### Settings that differ from UMBP's defaults

`run_arm.sh` sets these for both arms:

| Setting | Value | Default |
|---|---|---|
| `UMBP_SSD_EXTENT_SPLIT_MIN_GAP` | 262144, on both arms (`main` ignores it); the pilot sets it too | 0 (splitting off) |
| `UMBP_SSD_READ_LEASE_MS` | 30000 (`SSD_READ_LEASE_MS=3000` selects the default) | 3000 |
| `UMBP_SSD_VERIFY_CRC` | 0 | 1 |
| `UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES` | 268435456 | — |
| `UMBP_SSD_DURABILITY` | strict | strict |
| `UMBP_SSD_TIER_IO_THREADS` | 4 | 4 |

The pilot also runs with CRC off.

### The linker

`serving/linker/umbp_direct_linker.py` is SGLang `b34a52fc`'s direct UMBP linker (SGLang, Apache-2.0), modified for these measurements. Its header lists the changes. `run_arm.sh` copies it into the container's SGLang at each launch.

- **Stock loader:** its defaults reproduce SGLang's stock loader, plus a load-timing log.
- **Pipelined loader:** `UMBP_LOAD_CHUNK_ORDERED=1 UMBP_LOAD_CHUNK_WORKERS=8` issue every chunk of every layer group, in one fixed order, to 8 workers. That loader change is SGLang-side and not part of the PR.

## Files

| File | Purpose |
|---|---|
| `pilot/bench_split.cpp` | The pilot: builds objects with GLM-5.2's KV and indexer sizes, writes them through UMBP, and times ranged reads per layer group |
| `pilot/build.sh` | Builds a mori tree's UMBP test target, then compiles the pilot with that target's exact flags |
| `pilot/run_ab.sh`, `pilot/analyze.py` | The two alternating rounds and their summary |
| `serving/make_containers.sh`, `serving/build_mori.sh` | The two containers, with mori installed editable from each tree |
| `serving/run_pair.sh`, `serving/run_arm.sh` | One server launch per arm: UMBP standalone server with a pure-SSD tier, plus SGLang TP4 with EAGLE 5-1-6 |
| `serving/grid_row.sh`, `serving/replay.py`, `serving/disk_sampler.py` | The multi-turn client and drive sampler |
| `serving/ab_key_cells.sh`, `serving/analyze_grid.py` | The A/B schedule and its summary |
