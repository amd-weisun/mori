# Modified copy of SGLang's python/sglang/srt/mem_cache/storage/umbp/umbp_direct_linker.py
# at SGLang commit b34a52fc (SGLang is licensed under Apache-2.0). Changes for the #920
# measurements, all off by default unless noted:
#   - load-timing log of every layer group (UMBP_LOAD_TIMING_LOG; run_arm.sh turns it on);
#   - a pipelined loader: UMBP_LOAD_CHUNK_ORDERED / UMBP_LOAD_CHUNK_WORKERS /
#     UMBP_LOAD_CHUNK_PARALLEL / UMBP_LOAD_PIPELINE_DEPTH / UMBP_LOAD_G0_FIRST / UMBP_LOAD_SPLIT;
#   - prefetch, KV byte verification and tracing knobs (UMBP_PREFETCH_WORKERS, UMBP_KV_VERIFY*,
#     UMBP_LOAD_TRACE, UMBP_WRAPPER_TRACE, UMBP_RANGES_PER_CALL, UMBP_OFFLOAD_COALESCE_PAGES)
#     used during the investigation, not by ab_key_cells.sh.
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from concurrent.futures import Future
from queue import Empty, Queue
from typing import Any, Callable

import numpy as np
import torch

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    TransferReady,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
)
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()

# Keep every control-plane RPC comfortably below gRPC's message-size limit.
# This is a logical-page count; existence queries carry keys only, no ranges.
CHUNK_PAGES = 64

# Budget by ranges because pool layouts attach different counts per object;
# 8192 stays below gRPC's default message limit.
RANGES_PER_CALL = int(os.getenv("UMBP_RANGES_PER_CALL", "8192"))



def _install_wrapper_trace(tracer) -> None:
    """[harness debug, UMBP_WRAPPER_TRACE=1] Trace SGLang's prefetch lifecycle.

    Per request: the outcome of the enqueue-time prefetch (none / accepted /
    alloc-failed), when it was published, and at admission whether the tree
    node it inserted is still on device and how many tokens the cache evicted
    in between. Class-level patches, installed once per process.
    """
    import time as _time

    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper as W,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as C

    if getattr(W, "_umbp_traced", False):
        return
    W._umbp_traced = True
    st = {"evicted": 0, "finishing": None, "insert": None, "pub": {}}

    orig_prefetch, orig_finish = W.prefetch, W._finish_prefetch
    orig_insert, orig_reclaim, orig_pop = C.insert, C._reclaim, C.pop_prefetch_loaded_span

    def prefetch(self, req):
        out = orig_prefetch(self, req)
        state = self.prefetches.get(req.cache_request_handle)
        if state is not None:
            tracer.event(
                "w_prefetch", rid=req.rid[-12:], key=len(state.key),
                comps=len(state.component_transfers), need=len(self._components),
                accepted=state.future is not None, reason=state.stop_reason,
            )
        return out

    def finish(self, request, *, publish):
        st["finishing"], st["insert"] = request, None
        try:
            return orig_finish(self, request, publish=publish)
        finally:
            res = st["insert"]
            st["finishing"] = None
            if publish and res is not None:
                st["pub"][request] = (_time.time(), res.last_device_node, st["evicted"])
            tracer.event(
                "w_finish", rid=request.rid[-12:], publish=publish,
                inserted=res is not None,
            )

    def insert(self, params):
        res = orig_insert(self, params)
        if st["finishing"] is not None:
            st["insert"] = res
        return res

    def reclaim(self, units, *, windows_first=False):
        res = orig_reclaim(self, units, windows_first=windows_first)
        st["evicted"] += int(getattr(res, "num_tokens_evicted", 0) or 0)
        return res

    def node_gone(cache, node_id):
        # last_device_node is a NodeId here; a node removed from the tree has
        # left the arena, which counts as evicted.
        if node_id is None:
            return None
        try:
            node = cache.tree_core.node_by_id(node_id) if isinstance(node_id, int) else node_id
        except KeyError:
            return True
        return bool(node.evicted or node.parent is None)

    def pop(self, request):
        loaded, start = orig_pop(self, request)
        try:
            pub = st["pub"].pop(request, None)
            if pub is not None or loaded:
                t, node_id, ev0 = pub if pub is not None else (None, None, st["evicted"])
                tracer.event(
                    "w_admit", rid=request.rid[-12:], loaded=loaded,
                    published=pub is not None, node_evicted=node_gone(self, node_id),
                    wait_s=None if t is None else _time.time() - t,
                    evicted_tokens_between=st["evicted"] - ev0,
                )
        except Exception as e:  # tracing must never take the scheduler down
            tracer.event("w_admit_error", err=repr(e))
        return loaded, start

    W.prefetch, W._finish_prefetch = prefetch, finish
    C.insert, C._reclaim, C.pop_prefetch_loaded_span = insert, reclaim, pop

class _LoadTracer:
    """[harness] JSONL timeline of layer-wise loads, enabled by UMBP_LOAD_TRACE=<prefix>.

    Wall-clock timestamps (time.time()) so the events line up with drive samples.
    Events: submit, ready, group_start, rpc, group_end, land (a layer released to
    compute), wait (the forward blocked on a layer), done.
    """

    def __init__(self, prefix: str):
        self.file = open(f"{prefix}.{os.getpid()}.jsonl", "a", buffering=1)
        self.lock = threading.Lock()

    def event(self, kind: str, **fields) -> None:
        fields["ev"] = kind
        fields.setdefault("t", time.time())
        line = json.dumps(fields)
        with self.lock:
            self.file.write(line + "\n")

    def wrap_counter(self, counter) -> None:
        complete, wait_until = counter.complete, counter.wait_until

        def traced_complete(index, layer):
            complete(index, layer)
            self.event("land", b=index, l=layer)

        def traced_wait_until(threshold):
            index = counter.consumer_index
            tracked = counter.futures.get(index) is not None
            t0 = time.time()
            wait_until(threshold)
            if tracked:
                self.event("wait", b=index, l=threshold, t=t0, dur=time.time() - t0)

        counter.complete = traced_complete
        counter.wait_until = traced_wait_until


class _KvVerifier:
    """[e2e harness] Digest every KV range at offload and again after a load.

    Enabled by UMBP_KV_VERIFY=1. Store side digests the GPU source of each
    (key, offset, size) right before the put; load side digests the GPU
    destination right after a successful get and compares. Digests live per
    process (every TP rank writes its own copy of a rank-replicated page).

    A key can be stored more than once with different bits (the same prefix
    prefilled in two batches), so each key keeps a list of versions and a load
    range matches if it equals that range in any version.

    UMBP_KV_VERIFY_SELFTEST=shift digests each load destination shifted by
    4 KiB inside its buffer: every compared range must then mismatch, proving
    the check sees wrong bytes.
    """

    MAX_ELEMS = 1 << 24  # gather budget per kernel (int64 elements)

    def __init__(self, buffers, log_path: str):
        self.allocs = []  # (base, end, uint8 view of the whole allocation)
        seen = set()
        for buffer in buffers:
            storage = buffer.untyped_storage()
            base = int(storage.data_ptr())
            if base in seen:
                continue
            seen.add(base)
            u8 = torch.empty(0, dtype=torch.uint8, device=buffer.device).set_(storage)
            self.allocs.append((base, base + int(storage.nbytes()), u8))
        self.allocs.sort(key=lambda a: a[0])
        self.device = self.allocs[0][2].device if self.allocs else None
        gen = torch.Generator(device="cpu").manual_seed(920)
        max_range = 1 << 22
        self.weights = torch.randint(1, 1 << 31, (max_range,), generator=gen, dtype=torch.int64)
        self.weights = self.weights.to(self.device) if self.device is not None else self.weights
        self.ar = torch.arange(max_range, dtype=torch.int64, device=self.device)
        self.selftest_shift = 4096 if os.getenv("UMBP_KV_VERIFY_SELFTEST") == "shift" else 0
        self.versions: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.by_first: dict[tuple[int, int], str] = {}  # (offset, digest) of an object's first range -> key
        self.stored_at: dict[str, float] = {}
        self.lock = threading.Lock()
        self.streams: dict[int, Any] = {}
        self.counts = defaultdict(int)
        self.by_group = defaultdict(lambda: [0, 0])  # first layer of group -> [verified, mismatched]
        self.mismatch_logged = 0
        self._diag = defaultdict(list)  # thread id -> pending mismatches
        self.log_path = f"{log_path}.{os.getpid()}.jsonl"
        self.last_dump = time.time()
        # Cross-rank mode: every stored version also goes to a binary log so an
        # offline join can test a load against every rank's copy (rank-replicated
        # pools keep one rank's bytes for all ranks).
        self.store_log = open(self.log_path.replace(".jsonl", ".store.bin"), "ab")

    def _alloc_for(self, ptr: int):
        for base, end, u8 in self.allocs:
            if base <= ptr < end:
                return base, end, u8
        raise ValueError(f"KV verify: pointer 0x{ptr:x} is in no registered buffer")

    def _stream(self):
        tid = threading.get_ident()
        stream = self.streams.get(tid)
        if stream is None:
            torch.cuda.set_device(self.device)
            stream = self.streams[tid] = torch.cuda.Stream(device=self.device)
        return stream

    def _digest(self, ptrs, sizes, offsets, shift: int = 0):
        """Per object: (offsets array, digests array), ranges in object order."""
        n_obj = len(ptrs)
        if n_obj == 0:
            return []
        out_off = [np.asarray(offsets[o], dtype=np.int64) for o in range(n_obj)]
        out_dig = [np.zeros(len(sizes[o]), dtype=np.int64) for o in range(n_obj)]
        # Objects sharing the same size list (one per pool component) are
        # digested column by column with one gather per column.
        groups = defaultdict(list)
        for o in range(n_obj):
            groups[id(sizes[o])].append(o)
        stream = self._stream()
        pending = []
        with torch.cuda.stream(stream):
            for objs in groups.values():
                col_sizes = sizes[objs[0]]
                for j, size in enumerate(col_sizes):
                    p = np.fromiter((ptrs[o][j] for o in objs), np.int64, len(objs))
                    base, end, u8 = self._alloc_for(int(p[0]))
                    if int(p.max()) + size > end or int(p.min()) < base:
                        raise ValueError("KV verify: a column spans two buffers")
                    starts = torch.from_numpy(p - base + shift).to(self.device, non_blocking=True)
                    if shift:
                        starts = starts.clamp(0, (end - base) - size)
                    step = max(1, self.MAX_ELEMS // max(1, size))
                    parts = []
                    for a in range(0, len(objs), step):
                        idx = starts[a:a + step, None] + self.ar[None, :size]
                        parts.append((u8[idx].to(torch.int64) * self.weights[None, :size]).sum(dim=1))
                    pending.append((objs, j, torch.cat(parts)))
        stream.synchronize()
        for objs, j, dig in pending:
            values = dig.cpu().numpy()
            for k, o in enumerate(objs):
                out_dig[o][j] = values[k]
        return list(zip(out_off, out_dig))

    def record_store(self, keys, ptrs, sizes, offsets):
        digests = self._digest(ptrs, sizes, offsets)
        with self.lock:
            for key, (off, dig) in zip(keys, digests):
                order = np.argsort(off, kind="stable")
                off, dig = off[order], dig[order]
                versions = self.versions.setdefault(key, [])
                if any(np.array_equal(off, v_off) and np.array_equal(dig, v_dig) for v_off, v_dig in versions):
                    self.counts["store_same"] += 1
                    continue
                if versions:
                    self.counts["store_new_version"] += 1
                versions.append((off, dig))
                kb = key.encode()
                self.store_log.write(np.array([len(kb), len(off)], dtype=np.int64).tobytes())
                self.store_log.write(kb)
                self.store_log.write(off.astype(np.int64).tobytes())
                self.store_log.write(dig.astype(np.int64).tobytes())
                self.by_first[(int(off[0]), int(dig[0]))] = key
                self.stored_at.setdefault(key, time.time())
                self.counts["store_objects"] += 1
                self.counts["store_ranges"] += len(off)
            # Flush per batch: the server is killed at the end of a run, and a
            # store record lost in the buffer makes its later loads look like
            # "equal to no stored copy" in the cross-rank join.
            self.store_log.flush()
        self._maybe_dump()

    def recheck_store(self, keys, ptrs, sizes, offsets):
        """After the put: did the source change while the put was reading it?"""
        digests = self._digest(ptrs, sizes, offsets)
        with self.lock:
            for key, (off, dig) in zip(keys, digests):
                order = np.argsort(off, kind="stable")
                off, dig = off[order], dig[order]
                versions = self.versions.get(key, [])
                if not any(np.array_equal(dig, v_dig) for _, v_dig in versions):
                    self.counts["store_changed_during_put"] += 1
                    versions.append((off, dig))
                    if self.counts["store_changed_during_put"] <= 20:
                        logger.error("KV VERIFY STORE-CHANGED key=%s", key[-24:])

    def check_load(self, keys, ptrs, sizes, offsets, group_first_layer: int, pool: str):
        digests = self._digest(ptrs, sizes, offsets, shift=self.selftest_shift)
        with self.lock:
            for key, (off, dig) in zip(keys, digests):
                versions = self.versions.get(key)
                if not versions:
                    self.counts["load_unverified_ranges"] += len(off)
                    continue
                ok = np.zeros(len(off), dtype=bool)
                matched_any = np.zeros(len(off), dtype=bool)
                for v_off, v_dig in versions:
                    pos = np.searchsorted(v_off, off)
                    pos = np.minimum(pos, len(v_off) - 1)
                    present = v_off[pos] == off
                    matched_any |= present
                    ok |= present & (v_dig[pos] == dig)
                unknown = ~matched_any
                bad = matched_any & ~ok
                self.counts["load_verified_ranges"] += int(ok.sum())
                self.counts["load_mismatched_ranges"] += int(bad.sum())
                self.counts["load_unknown_offset_ranges"] += int(unknown.sum())
                g = self.by_group[f"{pool}:{group_first_layer}"]
                g[0] += int(ok.sum())
                g[1] += int(bad.sum())
                if bad.any():
                    self.counts["load_mismatched_objects"] += 1
                    self.counts["load_mismatched_objects_all_ranges"] += int(bad.all())
                    self._diag[threading.get_ident()].append(
                        (key, off, dig, group_first_layer, pool, int(bad.sum()))
                    )
        self._maybe_dump()

    def diagnose(self, keys, ptrs, sizes, offsets):
        """Classify this chunk's mismatches (called outside the lock)."""
        with self.lock:
            diag = self._diag.pop(threading.get_ident(), [])
        if not diag:
            return
        index = {k: i for i, k in enumerate(keys)}
        first_ptrs = [p[0] for p in ptrs]
        dup_dst = len(set(first_ptrs)) != len(first_ptrs)
        torch.cuda.synchronize(self.device)
        time.sleep(0.02)
        for key, off, dig, group, pool, n_bad in diag:
            i = index[key]
            again = self._digest([ptrs[i]], [sizes[i]], [offsets[i]])[0][1]
            with self.lock:
                versions = self.versions.get(key, [])
                stored = [v for v in versions]
                zero = np.nonzero(off == 0)[0]
                other = self.by_first.get((0, int(dig[zero[0]]))) if len(zero) else None
                age = time.time() - self.stored_at.get(key, time.time())
                later_ok = any(
                    np.array_equal(again, v_dig[np.searchsorted(v_off, off)]) for v_off, v_dig in stored
                )
                kind = (
                    "other_key" if other is not None and other != key
                    else "late_landing" if later_ok
                    else "dup_dst" if dup_dst and first_ptrs.count(ptrs[i][0]) > 1
                    else "unexplained"
                )
                self.counts[f"diag_{kind}"] += 1
                # Per-mismatch record for the cross-rank join: what this rank loaded
                # vs what it stored, per range offset.
                own = {}
                for v_off, v_dig in stored:
                    for o, dg in zip(v_off.tolist(), v_dig.tolist()):
                        own.setdefault(o, []).append(dg)
                with open(self.log_path.replace(".jsonl", ".mismatch.jsonl"), "a") as f:
                    f.write(json.dumps({
                        "key": key, "pool": pool, "group": group,
                        "loaded": dict(zip(map(str, off.tolist()), dig.tolist())),
                        "own": {str(o): own.get(o) for o in off.tolist()},
                    }) + "\n")
                if self.mismatch_logged < 40:
                    self.mismatch_logged += 1
                    logger.error(
                        "KV VERIFY MISMATCH kind=%s key=..%s other=..%s pool=%s group=%d "
                        "bad_ranges=%d/%d versions=%d age_s=%.2f chunk_dup_dst=%s",
                        kind, key[-20:], (other or "")[-20:], pool, group,
                        n_bad, len(off), len(versions), age, dup_dst,
                    )

    def _maybe_dump(self, force: bool = False):
        now = time.time()
        if not force and now - self.last_dump < 30:
            return
        self.last_dump = now
        self.store_log.flush()
        with self.lock:
            record = {"wall": now, "pid": os.getpid(), "keys": len(self.versions),
                      "selftest_shift": self.selftest_shift, **self.counts,
                      "by_group": {k: v for k, v in self.by_group.items()}}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    # A rank-replicated group (MLA / DSA) holds byte-identical pages on every
    # attention TP rank, so a tp term stores tp_size copies of the same page.
    # Only the key collapses -- every rank still writes, because a Local-mode
    # tier is private to its rank and a standalone server is per node.
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _ordered_layers(entry) -> list[int]:
    component_lengths = {len(component) for component in entry.components}
    if len(component_lengths) != 1:
        raise ValueError(
            f"UMBP pool {entry.name} components have different layer counts."
        )
    pool_layer_count = component_lengths.pop()
    by_buffer = {}
    for logical_layer, mapped in entry.layer_mapping.items():
        indices = [mapped] if isinstance(mapped, int) else list(mapped)
        for index in indices:
            if index in by_buffer:
                raise ValueError(
                    f"UMBP pool {entry.name} maps buffer {index} more than once."
                )
            by_buffer[index] = logical_layer
    if sorted(by_buffer) != list(range(pool_layer_count)):
        raise ValueError(
            f"UMBP pool {entry.name} layer mapping is not a contiguous bijection."
        )
    return list(dict.fromkeys(by_buffer[index] for index in range(pool_layer_count)))


@dataclass
class _PoolRangePlan:
    """Object keys and locations for one pool load."""

    name: PoolName
    keys: list[str]
    locations: list[int]
    entries_per_page: int


# One queued offload: the pools it resolved to, and the events gating the read.
_OffloadTask = tuple[list[PoolTransfer], TransferReady]


def _offload_task_pages(expanded: list[PoolTransfer]) -> int:
    """Pages this task puts into its widest pool, which is what sizes a plan."""
    return max((len(transfer.keys or ()) for transfer in expanded), default=0)


def _object_sizes_per_page(entry) -> list[int]:
    """Return per-page object sizes independently of emitted ranges.

    This keeps the tier's exact-tiling validation independent of range generation.
    """
    if entry.packed:
        return [
            sum(size for component in entry.buffer_meta for _, _, size in component)
        ]
    return [sum(size for _, _, size in component) for component in entry.buffer_meta]


def _config_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"UMBP linker config {key!r} must be boolean, got {value!r}.")


def _materialize_cpu_indices(indices: torch.Tensor) -> torch.Tensor:
    """Materialize CPU indices used to derive per-pool row locations."""
    return indices.detach().to(device="cpu", dtype=torch.int64).flatten()


class UMBPDirectLinker(UnifiedCacheLinker):
    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        extra_config=None,
        _storage=None,
        forward_stream=None,
    ):
        extra_config = dict(extra_config or {})
        # [harness prototype] "prefetch" also loads whole prefixes at admission.
        self._prefetch_enabled = extra_config.pop("load_mode", "layer_wise") == "prefetch"
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        # Group layers to amortize per-object RPC overhead; 8 is the measured default.
        self.layer_group = max(1, int(os.getenv("UMBP_LAYER_GROUP", "8")))
        # Coalesce queued offload tasks up to this many pages; offload_nodes
        # queues one task per node, so they arrive a page or two at a time.
        self._offload_coalesce_pages = max(
            1, int(os.getenv("UMBP_OFFLOAD_COALESCE_PAGES", "1024"))
        )
        if _config_bool(os.getenv("UMBP_LOAD_SPLIT") or "0", "UMBP_LOAD_SPLIT"):
            raise ValueError(
                "UMBP_LOAD_SPLIT is not supported by the dedup-after-insert "
                "load flow: ranks may receive different page sets and deadlock."
            )

        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self._async_offload_index_snapshot = True
        self._offload_index_fallback_warned = False
        self._offload_index_stream = None
        self._offload_index_done = None
        self._offload_index_device = None
        self._offload_index_buffers: list[torch.Tensor | None] = []
        distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        tp_rank = 0
        if distributed:
            tp_rank = torch.distributed.get_rank(group=params.tp_cache_group)
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        rank_replicated = self.pool_group.rank_replicated
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        if self.num_layers <= 0:
            raise ValueError("UMBP requires at least one logical layer.")
        self.pool_layers = {
            name: _ordered_layers(entry) for name, entry in self.pools.items()
        }
        invalid_layers = {
            name: [layer for layer in layers if not 0 <= layer < self.num_layers]
            for name, layers in self.pool_layers.items()
        }
        invalid_layers = {
            name: layers for name, layers in invalid_layers.items() if layers
        }
        if invalid_layers:
            raise ValueError(
                f"UMBP pool mappings contain out-of-range logical layers: {invalid_layers}."
            )
        standalone_requested = bool(
            extra_config.get("standalone_address")
            or os.getenv("UMBP_STANDALONE_ADDRESS")
        )
        if "ssd_enabled" in extra_config and _config_bool(
            extra_config["ssd_enabled"], "ssd_enabled"
        ):
            raise ValueError(
                "Direct UMBP requires ssd_enabled=false because its GPU path "
                "cannot use the corresponding host-memory fallback."
            )
        extra_config["ssd_enabled"] = False

        if "cache_remote_fetches" in extra_config and _config_bool(
            extra_config["cache_remote_fetches"], "cache_remote_fetches"
        ):
            raise ValueError(
                "Direct UMBP requires cache_remote_fetches=false because its GPU "
                "path cannot use the corresponding host-memory fallback."
            )
        if standalone_requested:
            extra_config.pop("cache_remote_fetches", None)
        else:
            extra_config["cache_remote_fetches"] = False

        min_object_size = min(
            min(
                pool.get_page_buffer_meta(
                    torch.arange(pool.page_size, dtype=torch.int64)
                )[1]
            )
            for pool in self.pools.values()
        )
        if standalone_requested:
            extra_config.pop("dram_page_size", None)
        else:
            dram_page_size = int(extra_config.get("dram_page_size", min_object_size))
            if not 0 < dram_page_size <= min_object_size:
                raise ValueError(
                    "Direct UMBP requires 0 < dram_page_size <= the smallest "
                    f"per-layer object ({min_object_size} bytes), got {dram_page_size}."
                )
            extra_config["dram_page_size"] = dram_page_size

        # TODO: `tp_rank` is the rank in the cache TP group but `tp_size` is the
        # full TP width, and no `dp_rank` is set, unlike
        # `HiCacheController._generate_storage_config`. Aligning the
        # storage-config producers changes persisted storage keys, so it waits
        # for a storage-key format change.
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=get_parallel().tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )

        if _storage is None:
            from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

            # per_rank_keyspace: every object key this class writes carries a
            # tp{rank} suffix (set just below), so the store must not put the
            # ranks into the shared-SSD leader/follower scheme meant for
            # deduplicating replicated MLA KV.
            self.storage = UMBPStore(
                storage_config, mem_pool_host=None, per_rank_keyspace=True
            )
        else:
            self.storage = _storage

        try:
            client = self.storage.client
            mode = client.get_deployment_mode()
            mode_type = type(mode)
            # What page-granular objects actually need is ranged multi-buffer
            # I/O. That used to be true only of StandaloneProcess, so the gate
            # was written as a mode test -- but mori now implements it in the
            # in-process client too ("Both media behind LocalStorageManager
            # implement ranged I/O now", standalone_client.h), and a mode test
            # would keep rejecting a client that can do the job.
            #
            # So ask the client what it supports instead of inferring it from
            # which mode it is. supports_ranged_io() is the capability this
            # code depends on, it is already consulted below, and a client that
            # answers truthfully cannot be wrongly admitted by it.
            supports_ranged = getattr(client, "supports_ranged_io", None)
            if not callable(supports_ranged) or not bool(supports_ranged()):
                raise ValueError(
                    f"Direct UMBP needs ranged multi-buffer I/O, which this "
                    f"{mode!r} client does not advertise. Upgrade mori; if the "
                    "server has a Distributed inner backend, set "
                    "UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES to a positive value "
                    "(both scratch arenas must be non-zero), and note that a "
                    "read-only SharedSSDFollower is whole-object by design."
                )
            get_backend_mode = getattr(client, "get_backend_mode", None)
            self.backend_mode = (
                get_backend_mode() if callable(get_backend_mode) else None
            )
            self.deployment_mode = mode
            self._standalone_process_mode = mode == mode_type.StandaloneProcess
            if getattr(self.storage, "_disable_zero_copy_register", False):
                raise ValueError(
                    "Direct UMBP cannot disable zero-copy memory registration."
                )

            self.storage.mem_pool_host = self.pool_group
            self.storage._kv_anchor_is_logical = True
            self.storage.registered_pools = self.pools
            rank_suffix = _storage_suffix(
                rank_replicated=rank_replicated,
                tp_rank=tp_rank,
                attn_cp_rank=params.attn_cp_rank,
                pp_rank=params.pp_rank,
            )
            self.storage.kv_rank_suffix = rank_suffix
            self.storage.mha_suffix = rank_suffix
            self._register_buffers()
            self._kv_verify = None
            if os.getenv("UMBP_KV_VERIFY") == "1":
                self._kv_verify = _KvVerifier(
                    [b for pool in self.pools.values() for b in pool.get_hybrid_pool_buffer()],
                    os.getenv("UMBP_KV_VERIFY_LOG", "/tmp/umbp_kv_verify"),
                )
            # Report the mode rather than asserting it in the text: the line is
            # what every acceptance check greps to prove the linker attached at
            # all, and it used to say "standalone_process" unconditionally, so
            # it could not have shown an embedded run for what it was.
            logger.info(
                "UMBPDirectLinker topology=%s+%s ranged_io=yes "
                "rank_replicated=%s suffix=%s",
                mode.name,
                self.backend_mode.name if self.backend_mode is not None else None,
                rank_replicated,
                rank_suffix,
            )
        except BaseException:
            self.storage.close()
            raise

        self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)
        trace_prefix = os.getenv("UMBP_LOAD_TRACE")
        if trace_prefix == "auto":  # next to the load-timing log, i.e. in the run's result dir
            timing = os.getenv("UMBP_LOAD_TIMING_LOG")
            trace_prefix = os.path.join(os.path.dirname(timing), "load_trace") if timing else None
        self._tracer = _LoadTracer(trace_prefix) if trace_prefix else None
        if self._tracer is not None:
            self._tracer.wrap_counter(self.layer_done_counter)
            if os.getenv("UMBP_WRAPPER_TRACE") == "1":
                _install_wrapper_trace(self._tracer)
        self._pending: dict[str, list[PoolTransfer]] = {}
        self._gc_frozen = False
        self._load_queue: Queue[tuple[int, list[_PoolRangePlan], object] | None] = (
            Queue()
        )
        self._offload_queue: Queue[tuple[list[PoolTransfer], object] | None] = Queue()
        self._offload_results: Queue[bool] = Queue()
        self._stats = {
            "lookup": 0,
            "load": 0,
            "offload": 0,
            # offload / offload_batches is the coalescing actually achieved.
            "offload_batches": 0,
        }
        self._load_thread = threading.Thread(
            target=self._load_thread_func,
            daemon=True,
            name=f"umbp-load-tp{tp_rank}",
        )
        self._offload_thread = threading.Thread(
            target=self._offload_thread_func,
            daemon=True,
            name=f"umbp-offload-tp{tp_rank}",
        )
        self._closed = False
        self._load_thread.start()
        self._offload_thread.start()

    def _register_buffers(self) -> None:
        seen = set()
        self._registered: list[tuple[int, int]] = []
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                if not self.storage.client.register_memory(*allocation):
                    raise RuntimeError(
                        "Failed to register a GPU KV buffer with UMBP: "
                        f"ptr=0x{allocation[0]:x}, size={allocation[1]}."
                    )
                self._registered.append(allocation)

    def _object_keys_for_pages(
        self, page_keys: list[str], transfer: PoolTransfer
    ) -> tuple[list[str], int]:
        component_keys, multiplier = self.storage._get_hybrid_page_component_keys(
            page_keys, transfer
        )
        entry = self.pools[transfer.name]
        # One key names one stored object, and a packed entry stores a whole
        # page as one object regardless of how many components it has.
        entries_per_page = 1 if entry.packed else len(entry.components)
        if multiplier != entries_per_page:
            raise ValueError(
                f"UMBP pool {transfer.name} produced {multiplier} keys per page "
                f"but its layout yields {entries_per_page} objects per page "
                f"(packed={entry.packed}, components={len(entry.components)})."
            )
        # No layer suffix: one object per page (or per page component) holds
        # every layer, and a layer is read back as a byte range inside it.
        return component_keys, multiplier

    def _page_exists(self, page_keys: list[str], transfer: PoolTransfer) -> list[bool]:
        entry = self.pools[transfer.name]
        objects_per_page = 1 if entry.packed else len(entry.components)
        max_objects = CHUNK_PAGES * self.num_layers
        pages_per_call = max(1, max_objects // objects_per_page)

        page_exists = []
        for start in range(0, len(page_keys), pages_per_call):
            chunk_pages = page_keys[start : start + pages_per_call]
            object_keys, _ = self._object_keys_for_pages(chunk_pages, transfer)
            exists = list(self.storage.client.batch_exists(object_keys))
            if len(exists) != len(object_keys):
                raise RuntimeError(
                    f"UMBP exists result-size mismatch for pool {transfer.name}: "
                    f"expected={len(object_keys)} actual={len(exists)}."
                )
            page_exists.extend(
                all(exists[index : index + objects_per_page])
                for index in range(0, len(exists), objects_per_page)
            )
        return page_exists

    @staticmethod
    def _apply_hit_policy(
        valid_pages: list[int], page_exists: list[bool], transfer: PoolTransfer
    ) -> list[int]:
        present_prefix = [0]
        for present in page_exists:
            present_prefix.append(present_prefix[-1] + int(present))

        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            return [end for end in valid_pages if present_prefix[end] == end]
        if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
            trailing = max(1, len(transfer.keys or ()))
            return [
                end
                for end in valid_pages
                if present_prefix[end] - present_prefix[max(0, end - trailing)]
                == end - max(0, end - trailing)
            ]
        raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys or [])
        if not page_keys:
            return []

        valid_pages = list(range(1, len(page_keys) + 1))
        for transfer in expanded:
            # Probe only as far as the surviving boundary: no hit policy reads
            # past its own end offset, so pages beyond the longest candidate
            # cannot change the answer. This runs synchronously inside the
            # scheduler's prefill batch build, and DP-attention ranks are
            # lockstep, so every extra key is stall charged to all of them.
            page_exists = self._page_exists(page_keys[: valid_pages[-1]], transfer)
            valid_pages = self._apply_hit_policy(valid_pages, page_exists, transfer)
            if not valid_pages:
                break

        self._stats["lookup"] += 1
        if self._tracer is not None:
            self._tracer.event(
                "lookup", rid=str(rid)[-12:], pages=len(page_keys),
                hit=valid_pages[-1] if valid_pages else 0,
            )
        if valid_pages:
            logger.debug(
                "UMBP direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                valid_pages[-1],
                len(valid_pages),
            )
        return valid_pages

    def prefetch(self, transfers: list[PoolTransfer]) -> Future | None:
        """[harness prototype] Load every layer of a restorable prefix at admission.

        The tree inserts the pages when the future resolves True, so the request
        is then a device hit and takes no layer-wise load.
        """
        if not self._prefetch_enabled:
            return None
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if self._tracer is not None:
            self._tracer.event("prefetch_call", expanded=len(expanded or []))
        if not expanded:
            return None
        self._freeze_gc_once()
        ready = self.record_transfer_ready()
        future: Future = Future()
        if self._tracer is not None:
            self._tracer.event("prefetch_submit", pages=sum(len(t.keys or []) for t in transfers))
        self._prefetch_pool().submit(self._run_prefetch, future, expanded, ready)
        return future

    def _prefetch_pool(self):
        pool = getattr(self, "_prefetch_executor", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(
                max_workers=int(os.getenv("UMBP_PREFETCH_WORKERS", "2")),
                thread_name_prefix="umbp-prefetch",
            )
            self._prefetch_executor = pool
        return pool

    def _run_prefetch(self, future: Future, expanded, ready) -> None:
        if not future.set_running_or_notify_cancel():
            return
        t0 = time.time()
        ok = False
        try:
            ready.synchronize()
            plans = self._build_load_plans([expanded])
            calls = []
            for plan in plans:
                ptrs, sizes, offsets = self._all_layer_ranges(plan)
                step = self._entries_per_call(sizes)
                for start in range(0, len(plan.keys), step):
                    calls.append((plan, ptrs, sizes, offsets, start, start + step))

            def read_call(call):
                plan, ptrs, sizes, offsets, start, end = call
                keys = plan.keys[start:end]
                results = list(
                    self.storage.client.batch_get_ranges_into_ptr(
                        keys, ptrs[start:end], sizes[start:end], offsets[start:end]
                    )
                )
                landed = len(results) == len(keys) and all(results)
                if landed and getattr(self, "_kv_verify", None) is not None:
                    self._kv_verify.check_load(
                        keys, ptrs[start:end], sizes[start:end], offsets[start:end],
                        -1, str(plan.name),
                    )
                    self._kv_verify.diagnose(
                        keys, ptrs[start:end], sizes[start:end], offsets[start:end]
                    )
                return landed

            # Every chunk must finish before the future resolves: the tree frees or
            # publishes these slots on the result.
            ok = all(list(self._chunk_pool().map(read_call, calls)))
        except BaseException:
            logger.exception("UMBP prefetch failed")
            ok = False
        finally:
            if self._tracer is not None:
                self._tracer.event(
                    "prefetch_done", ok=ok, t=t0, dur=time.time() - t0,
                    pages=sum(len(p.locations) for p in plans) if "plans" in locals() else 0,
                )
            future.set_result(ok)

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Lookup establishes a restorable boundary before insert de-duplicates
        # resident pages. The remaining transfer can therefore contain only a
        # side pool such as SWA, with no KV transfer at all.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self._pending:
            raise RuntimeError(f"UMBP load for rid={rid} is already queued.")
        self._pending[rid] = expanded
        return True

    def cancel_queued_load(self, rid: str) -> bool:
        return self._pending.pop(rid, None) is not None

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        return self.layer_done_counter.finish(counter_index)

    def start_layer_wise_loading(self) -> int:
        if not self._pending:
            return -1
        self._freeze_gc_once()
        pending = self._pending
        plans = self._build_load_plans(list(pending.values()))
        ready = self.record_transfer_ready()
        counter_index = self.layer_done_counter.update_producer()
        if self._tracer is not None:
            self._tracer.event(
                "submit", b=counter_index, requests=len(pending),
                pages=sum(len(p.locations) for p in plans),
            )
        # [#920 harness] submit time for the group-0 wait measurement.
        self._load_queue.put((counter_index, plans, ready, time.perf_counter()))
        self._pending = {}
        self._stats["load"] += len(pending)
        return counter_index

    def _build_load_plans(
        self,
        request_transfers: list[list[PoolTransfer]],
        *,
        materialize_indices: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> list[_PoolRangePlan]:
        """Build a batch plan shared by load and offload."""
        grouped: dict[PoolName, list[PoolTransfer]] = {}
        for transfers in request_transfers:
            for transfer in transfers:
                grouped.setdefault(transfer.name, []).append(transfer)

        plans = []
        # One logical source can fan out to several physical pools (for
        # example GLM's KV and INDEXER pools). Snapshot it once, then let each
        # pool independently validate and derive its own row geometry.
        cpu_indices: dict[int, torch.Tensor] = {}
        for name, transfers in grouped.items():
            entry = self.pools[name]
            entries_per_page = 1 if entry.packed else len(entry.components)
            keys: list[str] = []
            locations: list[int] = []
            for transfer in transfers:
                page_keys = list(transfer.keys or [])
                transfer_keys, multiplier = self._object_keys_for_pages(
                    page_keys, transfer
                )
                if multiplier != entries_per_page:
                    raise ValueError(
                        f"UMBP pool {name} emits {multiplier} keys per page but "
                        f"its layout yields {entries_per_page} objects per page "
                        f"(packed={entry.packed})."
                    )
                if len(transfer_keys) != len(page_keys) * entries_per_page:
                    raise ValueError(
                        f"UMBP pool {name} key count mismatch: "
                        f"keys={len(transfer_keys)} pages={len(page_keys)}."
                    )
                keys.extend(transfer_keys)
                indices = transfer.host_indices
                if indices is None:
                    raise ValueError(f"UMBP pool {name} transfer has no indices.")
                source_id = id(indices)
                prepared_indices = cpu_indices.get(source_id)
                if prepared_indices is None:
                    prepared_indices = (
                        materialize_indices(indices)
                        if materialize_indices is not None
                        else _materialize_cpu_indices(indices)
                    )
                    cpu_indices[source_id] = prepared_indices
                locations.extend(entry.prepare_locations(prepared_indices))
            if len(keys) != len(locations) * entries_per_page:
                raise ValueError(
                    f"UMBP pool {name} plan mismatch: keys={len(keys)} "
                    f"rows={len(locations)} per_page={entries_per_page}."
                )
            plans.append(_PoolRangePlan(name, keys, locations, entries_per_page))

        if not plans or not plans[0].keys:
            raise ValueError("Layer-wise UMBP load has no object keys.")
        return plans

    def _materialize_offload_indices(
        self, indices: torch.Tensor, slot: int
    ) -> torch.Tensor:
        if not self._async_offload_index_snapshot or indices.device.type == "cpu":
            return _materialize_cpu_indices(indices)
        if (
            indices.dtype != torch.int64
            or indices.ndim != 1
            or not indices.is_contiguous()
        ):
            return self._fallback_offload_indices(indices, "tensor shape or dtype")
        if (
            self._offload_index_device is not None
            and indices.device != self._offload_index_device
        ):
            return self._fallback_offload_indices(indices, "device mismatch")

        try:
            with device_module.device(indices.device):
                if self._offload_index_stream is None:
                    self._offload_index_device = indices.device
                    self._offload_index_stream = device_module.Stream(
                        device=indices.device
                    )
                    self._offload_index_done = device_module.Event()
                while len(self._offload_index_buffers) <= slot:
                    self._offload_index_buffers.append(None)
                count = indices.numel()
                buffer = self._offload_index_buffers[slot]
                if buffer is None or buffer.numel() < count:
                    buffer = self._allocate_offload_index_buffer(count)
                    self._offload_index_buffers[slot] = buffer
                source = indices.detach()
                with device_module.stream(self._offload_index_stream):
                    # Register before enqueue so a failed copy cannot leave an
                    # untracked side-stream read of the source allocation.
                    source.record_stream(self._offload_index_stream)
                    buffer[:count].copy_(source, non_blocking=True)
                    self._offload_index_done.record(self._offload_index_stream)
                self._offload_index_done.synchronize()
                return buffer[:count]
        except RuntimeError:
            self._async_offload_index_snapshot = False
            logger.exception(
                "UMBP async index snapshot failed; falling back to synchronous D2H"
            )
            return _materialize_cpu_indices(indices)

    @staticmethod
    def _allocate_offload_index_buffer(count: int) -> torch.Tensor:
        return torch.empty(count, dtype=torch.int64, device="cpu", pin_memory=True)

    def _fallback_offload_indices(
        self, indices: torch.Tensor, reason: str
    ) -> torch.Tensor:
        if not self._offload_index_fallback_warned:
            self._offload_index_fallback_warned = True
            logger.warning(
                "UMBP offload index snapshot is using synchronous fallback: "
                "%s (device=%s dtype=%s shape=%s contiguous=%s)",
                reason,
                indices.device,
                indices.dtype,
                tuple(indices.shape),
                indices.is_contiguous(),
            )
        return _materialize_cpu_indices(indices)

    def _load_thread_func(self) -> None:
        while True:
            task = self._load_queue.get()
            try:
                if task is None:
                    return
                counter_index, plans, ready, t_submit = task
                self._run_layer_wise_batch(counter_index, plans, ready, t_submit)
            finally:
                self._load_queue.task_done()

    def _all_layer_ranges(self, plan: _PoolRangePlan):
        """Every layer's ranges, accumulated per object.

        Offload requires one call to carry ranges that tile the object exactly,
        so an object's ranges must never be split across calls.

        The group is the pool's own layer stack, so it always covers the pool
        and the None return is unreachable; rejecting it keeps a future caller
        that passes a foreign plan from failing on a tuple unpack instead.
        """
        meta = self._layer_group_ranges(plan, self.pool_layers[plan.name])
        if meta is None:
            raise ValueError(
                f"UMBP pool {plan.name} covers none of its own layers "
                f"({self.pool_layers[plan.name]})."
            )
        return meta

    @staticmethod
    def _plans_covering(
        by_layer: dict[int, list[_PoolRangePlan]], group: list[int]
    ) -> list[_PoolRangePlan]:
        """Plans touching any layer of the group, each listed once, in order."""
        seen: set[int] = set()
        plans = []
        for logical_layer in group:
            for plan in by_layer.get(logical_layer, ()):
                if id(plan) in seen:
                    continue
                seen.add(id(plan))
                plans.append(plan)
        return plans

    def _range_items(self, plan: _PoolRangePlan, layers: list[int]):
        """(base_ptr, row_stride, size, offset) per emitted range, in wire order.

        Grouped by layer, and within a layer by component. Every object emits
        this same tuple sequence; the only thing that varies across objects is
        the pointer, by ``row * row_stride``. That invariant is what the
        vectorized builder rests on.
        """
        entry = self.pools[plan.name]
        items: list[list[tuple[int, int, int, int]]] = []
        for logical_layer in layers:
            mapped = entry.layer_mapping.get(logical_layer)
            if mapped is None:
                continue
            indices = [mapped] if isinstance(mapped, int) else list(mapped)
            items.append(
                [
                    (*component[index], offsets[index])
                    for component, offsets in zip(
                        entry.buffer_meta, entry._component_offsets
                    )
                    for index in indices
                ]
            )
        return items

    def _layer_group_ranges(self, plan: _PoolRangePlan, layers: list[int]):
        """One group of layers' ranges, one nested list per object.

        Built column-wise rather than object by object. A 256K restore emits
        ~63k ranges across its pools, and assembling those lists one page at a
        time cost ~43 ms per load -- serialized ahead of every group's transfer,
        on the same thread, so it landed directly on TTFT. Two redundancies pay
        for that: ``sizes`` and ``offsets`` do not depend on the row yet were
        rebuilt for every page, and ``ptrs`` is affine in the row so the whole
        column can be computed at once.

        Moving the work to a helper thread was tried and does not pay: the load
        thread has to re-acquire the GIL between blocking transfers and gives the
        saving straight back. It has to go away rather than move.

        Returns None when this pool covers none of the group, so the caller can
        skip the call.
        """
        items = self._range_items(plan, layers)
        if not items:
            return None
        rows = np.asarray(plan.locations, dtype=np.int64)
        if not rows.size:
            return [], [], []
        expected = len(rows) * plan.entries_per_page
        if expected != len(plan.keys):
            # One object per key, so a mismatch means pointers would be paired
            # with the wrong objects rather than anything failing loudly.
            raise ValueError(
                f"UMBP pool {plan.name} has {len(plan.keys)} keys for "
                f"{len(rows)} rows at {plan.entries_per_page} per page."
            )

        if self.pools[plan.name].packed:
            # One object per page, its ranges running (layer, component).
            flat = [item for layer_items in items for item in layer_items]
            base = np.fromiter((item[0] for item in flat), np.int64, len(flat))
            stride = np.fromiter((item[1] for item in flat), np.int64, len(flat))
            ptrs = (rows[:, None] * stride[None, :] + base[None, :]).tolist()
            # One list shared by every object instead of a copy each: the client
            # only reads these.
            sizes = [item[2] for item in flat]
            offsets = [item[3] for item in flat]
            return ptrs, [sizes] * len(rows), [offsets] * len(rows)

        # One object per (page, component), its ranges running over the layers.
        components = len(items[0])
        base = np.array([[i[0] for i in layer] for layer in items], np.int64).T
        stride = np.array([[i[1] for i in layer] for layer in items], np.int64).T
        ptrs = (
            (rows[:, None, None] * stride[None, :, :] + base[None, :, :])
            .reshape(len(rows) * components, -1)
            .tolist()
        )
        sizes = [[layer[index][2] for layer in items] for index in range(components)]
        offsets = [[layer[index][3] for layer in items] for index in range(components)]
        return ptrs, sizes * len(rows), offsets * len(rows)

    @staticmethod
    def _entries_per_call(sizes: list[list[int]]) -> int:
        """Objects per RPC, budgeted by the ranges they actually carry.

        Counted from the ranges that were built, not from the layer count. A
        packed pool puts one range per component per layer on an object, so a
        packed K/V pool carries twice what the layer count suggests and the
        budget would be overshot by that factor.
        """
        ranges_per_object = max((len(entry) for entry in sizes), default=1)
        return max(1, RANGES_PER_CALL // max(1, ranges_per_object))

    def _run_layer_wise_batch(
        self,
        counter_index: int,
        plans: list[_PoolRangePlan],
        ready: TransferReady,
        t_submit: float | None = None,
    ) -> None:
        # [#920 harness] per-batch timing, written only when UMBP_LOAD_TIMING_LOG is set.
        t_dequeue = time.perf_counter()
        t_ready = t_group0 = None
        try:
            ready.synchronize()
            t_ready = time.perf_counter()
            tracer = self._tracer
            if tracer is not None:
                tracer.event(
                    "ready", b=counter_index, depth=self._load_pipeline_depth,
                    g0_first=self._load_g0_first, chunk_parallel=self._load_chunk_parallel, chunk_ordered=self._load_chunk_ordered,
                )
            by_layer: dict[int, list[_PoolRangePlan]] = defaultdict(list)
            for plan in plans:
                for logical_layer in self.pool_layers[plan.name]:
                    by_layer[logical_layer].append(plan)

            def group_calls(group):
                calls = []
                for plan in self._plans_covering(by_layer, group):
                    meta = self._layer_group_ranges(plan, group)
                    if meta is None:
                        continue
                    ptrs, sizes, offsets = meta
                    step = self._entries_per_call(sizes)
                    for start in range(0, len(plan.keys), step):
                        calls.append((plan, ptrs, sizes, offsets, start, start + step))
                return calls

            def read_group(group):
                if tracer is not None:
                    tracer.event("group_start", b=counter_index, g=group[0])
                calls = group_calls(group)
                if len(calls) > 1 and self._load_chunk_parallel:
                    # [harness prototype] a group's RPC chunks in flight together.
                    list(self._chunk_pool().map(lambda c: read_call(group, *c), calls))
                else:
                    for call in calls:
                        read_call(group, *call)
                if tracer is not None:
                    tracer.event("group_end", b=counter_index, g=group[0])

            def read_call(group, plan, ptrs, sizes, offsets, start, end):
                chunk_keys = plan.keys[start:end]
                t_rpc = time.time()
                results = list(
                    self.storage.client.batch_get_ranges_into_ptr(
                        chunk_keys,
                        ptrs[start:end],
                        sizes[start:end],
                        offsets[start:end],
                    )
                )
                if tracer is not None:
                    tracer.event(
                        "rpc", b=counter_index, g=group[0], pool=str(plan.name),
                        keys=len(chunk_keys),
                        bytes=sum(sum(x) for x in sizes[start:end]),
                        t=t_rpc, dur=time.time() - t_rpc,
                    )
                if (
                    getattr(self, "_kv_verify", None) is not None
                    and len(results) == len(chunk_keys)
                    and all(results)
                ):
                    self._kv_verify.check_load(
                        chunk_keys,
                        ptrs[start:end],
                        sizes[start:end],
                        offsets[start:end],
                        group[0],
                        str(plan.name),
                    )
                    self._kv_verify.diagnose(
                        chunk_keys, ptrs[start:end], sizes[start:end], offsets[start:end]
                    )
                if len(results) != len(chunk_keys) or not all(results):
                    where = (
                        f"layer={group[0]}"
                        if len(group) == 1
                        else f"layers={group[0]}..{group[-1]}"
                    )
                    raise RuntimeError(
                        f"UMBP get failed for pool={plan.name}, {where}: "
                        f"success={sum(bool(value) for value in results)}/"
                        f"{len(chunk_keys)}."
                    )

            groups = self._layer_groups()
            depth = self._load_pipeline_depth
            ordered = None
            if self._load_chunk_ordered:
                # [harness prototype] every chunk of every group goes into the FIFO
                # chunk pool from this one thread, group by group, so all TP ranks
                # start the same reads in the same order. A rank that falls behind
                # lands on reads still in flight on the others, joins them, and
                # catches up; per-group threads interleave differently per rank.
                pool = self._chunk_pool()
                ordered = []
                for group in groups:
                    if tracer is not None:
                        tracer.event("group_start", b=counter_index, g=group[0])
                    ordered.append(
                        [
                            pool.submit(read_call, group, *call)
                            for call in group_calls(group)
                        ]
                    )
                pending = None
            elif depth <= 1:
                pending = None
            else:
                # [harness prototype] up to `depth` groups' reads in flight; each
                # group is still released to the forward pass in order, as soon
                # as its own bytes have landed.
                pool = self._group_pool()
                if self._load_g0_first:
                    # Groups 1+ start only once group 0 has landed.
                    pending = [pool.submit(read_group, groups[0])] + [None] * (len(groups) - 1)
                else:
                    pending = [pool.submit(read_group, g) for g in groups]
            try:
                for index, group in enumerate(groups):
                    if ordered is not None:
                        for future in ordered[index]:
                            future.result()
                        if tracer is not None:
                            tracer.event("group_end", b=counter_index, g=group[0])
                    elif pending is None:
                        read_group(group)
                    else:
                        pending[index].result()
                        if index == 0 and pending[1:] and pending[1] is None:
                            for k in range(1, len(groups)):
                                pending[k] = pool.submit(read_group, groups[k])
                    # Only now is every layer in the group readable, so they are
                    # released together. A group wider than 1 trades overlap
                    # granularity for fewer times each object is named on the wire.
                    for logical_layer in group:
                        self.layer_done_counter.complete(counter_index, logical_layer)
                    if t_group0 is None:
                        t_group0 = time.perf_counter()
            except BaseException:
                for future in pending or ():
                    if future is not None:
                        future.cancel()
                for futures in ordered or ():
                    for future in futures:
                        future.cancel()
                    # Running reads still write device memory: wait them out.
                    for future in futures:
                        if not future.cancelled():
                            try:
                                future.result()
                            except BaseException:
                                pass
                raise
            self._log_load_timing(plans, t_submit, t_dequeue, t_ready, t_group0)
            if tracer is not None:
                tracer.event("done", b=counter_index)
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("UMBP layer-wise load batch failed")

    @property
    def _load_pipeline_depth(self) -> int:
        return max(1, int(os.getenv("UMBP_LOAD_PIPELINE_DEPTH", "1")))

    @property
    def _load_g0_first(self) -> bool:
        return os.getenv("UMBP_LOAD_G0_FIRST") == "1"

    @property
    def _load_chunk_ordered(self) -> bool:
        return os.getenv("UMBP_LOAD_CHUNK_ORDERED") == "1"

    @property
    def _load_chunk_parallel(self) -> bool:
        return os.getenv("UMBP_LOAD_CHUNK_PARALLEL") == "1"

    def _chunk_pool(self):
        pool = getattr(self, "_chunk_pool_executor", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(
                max_workers=int(os.getenv("UMBP_LOAD_CHUNK_WORKERS", "4")),
                thread_name_prefix="umbp-chunk-load",
            )
            self._chunk_pool_executor = pool
        return pool

    def _group_pool(self):
        # Created on first use; one pool per linker, sized to the pipeline depth.
        pool = getattr(self, "_group_pool_executor", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(
                max_workers=self._load_pipeline_depth, thread_name_prefix="umbp-group-load"
            )
            self._group_pool_executor = pool
        return pool

    def _log_load_timing(self, plans, t_submit, t_dequeue, t_ready, t_group0) -> None:
        path = os.getenv("UMBP_LOAD_TIMING_LOG")
        if not path:
            return
        t_end = time.perf_counter()
        record = {
            "pid": os.getpid(),
            "wall": time.time(),
            "submit": t_submit,
            "queue_ms": (t_dequeue - t_submit) * 1e3 if t_submit else None,
            "ready_ms": (t_ready - t_dequeue) * 1e3,
            "group0_ms": (t_group0 - t_submit) * 1e3 if t_submit else None,
            "group0_io_ms": (t_group0 - t_ready) * 1e3,
            "all_ms": (t_end - t_submit) * 1e3 if t_submit else None,
            "keys": {plan.name: len(plan.keys) for plan in plans},
            "pages": sum(len(plan.locations) for plan in plans),
            "layer_group": self.layer_group,
            "pipeline_depth": self._load_pipeline_depth,
            "g0_first": self._load_g0_first,
            "chunk_parallel": self._load_chunk_parallel,
            "chunk_ordered": self._load_chunk_ordered,
        }
        with open(f"{path}.{os.getpid()}.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def _layer_groups(self) -> list[list[int]]:
        return [
            list(range(start, min(start + self.layer_group, self.num_layers)))
            for start in range(0, self.num_layers, self.layer_group)
        ]

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self._freeze_gc_once()
        ready = self.record_transfer_ready()
        self._offload_queue.put((expanded, ready))
        return True

    def _take_offload_batch(self) -> tuple[list[_OffloadTask], bool]:
        """Block for one task, then take whatever else is already queued.

        Returns the tasks and whether the stop sentinel came with them; each
        item taken here needs one ``task_done()`` from the caller. Taking only
        what is already queued keeps a task from waiting on an unsubmitted peer.
        """
        first = self._offload_queue.get()
        if first is None:
            return [], True
        tasks = [first]
        pages = _offload_task_pages(first[0])
        while pages < self._offload_coalesce_pages:
            try:
                task = self._offload_queue.get_nowait()
            except Empty:
                break
            if task is None:
                return tasks, True
            tasks.append(task)
            pages += _offload_task_pages(task[0])
        return tasks, False

    def _offload_thread_func(self) -> None:
        while True:
            tasks, stopping = self._take_offload_batch()
            taken = len(tasks) + int(stopping)
            try:
                if tasks:
                    self._offload_batch(tasks)
            finally:
                for _ in range(taken):
                    self._offload_queue.task_done()
            if stopping:
                return

    def _offload_batch(self, tasks: list[_OffloadTask]) -> None:
        success = False
        try:
            success = self._run_offload(tasks)
        except BaseException:
            logger.exception("UMBP offload failed")
            success = False
        finally:
            # One result per task in submission order: the tree pairs them
            # positionally. A batch resolves as a unit because the first failed
            # pool stops the rest, leaving every task in it incomplete.
            for _ in tasks:
                self._offload_results.put(success)

    def _run_offload(self, tasks: list[_OffloadTask]) -> bool:
        for _, ready in tasks:
            ready.synchronize()
        next_slot = 0

        def materialize_indices(indices: torch.Tensor) -> torch.Tensor:
            nonlocal next_slot
            slot = next_slot
            next_slot += 1
            return self._materialize_offload_indices(indices, slot)

        plans = self._build_load_plans(
            [expanded for expanded, _ in tasks],
            materialize_indices=materialize_indices,
        )
        # Over plans, not transfers: a plan already carries every task's keys
        # for its pool, so walking transfers would put that pool once per task.
        for plan in plans:
            entry = self.pools[plan.name]
            # From the pool layout, never from the ranges below: see
            # _object_sizes_per_page.
            per_page = _object_sizes_per_page(entry)
            if len(per_page) != plan.entries_per_page:
                raise ValueError(
                    f"UMBP pool {plan.name} declares {len(per_page)} object "
                    f"sizes per page but yields {plan.entries_per_page} objects."
                )
            object_sizes = [
                per_page[index % plan.entries_per_page]
                for index in range(len(plan.keys))
            ]
            ptrs, sizes, offsets = self._all_layer_ranges(plan)

            # Preserve page order so the tier can collapse a layer into a strided copy.

            # An object's ranges must tile it exactly, so a chunk boundary may
            # fall between objects but never inside one.
            step = self._entries_per_call(sizes)
            for start in range(0, len(plan.keys), step):
                end = start + step
                chunk_keys = plan.keys[start:end]
                if getattr(self, "_kv_verify", None) is not None:
                    self._kv_verify.record_store(
                        chunk_keys, ptrs[start:end], sizes[start:end], offsets[start:end]
                    )
                results = list(
                    self.storage.client.batch_put_ranges_from_ptr(
                        chunk_keys,
                        object_sizes[start:end],
                        ptrs[start:end],
                        sizes[start:end],
                        offsets[start:end],
                    )
                )
                if getattr(self, "_kv_verify", None) is not None:
                    self._kv_verify.recheck_store(
                        chunk_keys, ptrs[start:end], sizes[start:end], offsets[start:end]
                    )
                if len(results) != len(chunk_keys) or not all(results):
                    logger.warning(
                        "UMBP offload failed: pool=%s object_range=[%d,%d) "
                        "success=%d/%d returned=%d",
                        plan.name,
                        start,
                        min(end, len(plan.keys)),
                        sum(bool(value) for value in results),
                        len(chunk_keys),
                        len(results),
                    )
                    return False

        self._stats["offload"] += len(tasks)
        self._stats["offload_batches"] += 1
        return True

    def _freeze_gc_once(self) -> None:
        if self._gc_frozen:
            return
        freeze_gc("UMBP direct linker")
        self._gc_frozen = True

    def num_completed_offloads(self) -> int:
        # The tree agrees on the drain count across ranks before calling pop.
        return self._offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self._offload_results.get_nowait()

    def reset(self) -> None:
        pool = getattr(self, "_prefetch_executor", None)
        if pool is not None:
            pool.shutdown(wait=True)  # no device writes may outlive a reset
            self._prefetch_executor = None
        self._pending.clear()
        self._load_queue.join()
        self._offload_queue.join()
        while True:
            try:
                self._offload_results.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        if self._closed:
            return
        self.reset()
        for thread, queue in (
            (self._offload_thread, self._offload_queue),
            (self._load_thread, self._load_queue),
        ):
            if thread.is_alive():
                queue.put(None)
                thread.join()
        if self._standalone_process_mode and self._registered:
            # StandaloneProcess deregistration is client-wide; one call tears
            # down every registered region. Keep the GPU tensors alive until
            # the synchronous RPC has completed successfully.
            self.storage.client.deregister_memory(self._registered[0][0])
        logger.info("UMBP direct linker stats: %s", self._stats)
        if getattr(self, "_kv_verify", None) is not None:
            self._kv_verify._maybe_dump(force=True)
        self.storage.close()
        self._closed = True
