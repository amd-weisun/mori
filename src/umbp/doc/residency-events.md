# UMBP residency event stream

The master publishes every change to where keys live: a copy of a key became
resident on a node and tier (**PUT**), a copy went away (**EVICT**), and nodes
joining and leaving (**NODE_UP**, **NODE_DOWN**). A consumer, such as a
cache-aware router's index, subscribes to one gRPC stream on the master and
learns the location of every key on every node and every tier (HBM, DRAM,
SSD), without reading the master's tables or talking to each node.

The stream is off by default. The SGLang KV Indexer export
([kv-indexer-export.md](kv-indexer-export.md)) is separate and unchanged: it
reports DRAM blocks by logical hash from the client, while this stream reports
physical keys on every tier from the master.

## Turning it on

```bash
UMBP_RESIDENCY_EVENT_BUFFER=1000000 umbp_master 0.0.0.0:50051 9091
```

`UMBP_RESIDENCY_EVENT_BUFFER` is how many recent events the master keeps for
consumers that reconnect (see below); `0` or unset leaves the stream off and
`WatchResidency` answers `FAILED_PRECONDITION`. A kept event takes about 200
bytes, plus its key when that is longer than 15 characters, so a million
events is a few hundred MB.

Cost: off, nothing measurable. On, every location change is also appended to
one log under one sequence, which the store's index shards otherwise do not
share. `bench_umbp_master_metadata_store --workload heartbeat --batch 128
[--residency-events 1000000]` on an MI355X host:

| Heartbeat-applying threads | off (keys/s) | on (keys/s) |
| --- | --- | --- |
| 1 | 0.88 M | 0.82 M (-7%) |
| 8 | 2.03 M | 1.01 M |
| 16 | 2.12 M | 1.05 M |

So a saturated master applies heartbeats about half as fast with the stream
on; that is still around a million key changes per second. Route lookups are
unaffected.

The in-memory metadata store (the default) publishes events. The Redis store
does not yet: with `UMBP_METADATA_BACKEND=redis` the master logs a warning and
the stream stays off. Several masters sharing a Redis store would each see only
the heartbeats they serve, so that case needs a different design.

## Where events come from

Peers report what they hold to the master in heartbeats (`KvEvent` ADD /
REMOVE). The master's metadata store publishes an event at the moment it
changes its location index, in the same critical section, so the stream is
exactly the master's view: what `RouteGet` can route to. In particular:

| Store change | Event |
| --- | --- |
| a heartbeat ADD creates a location | `PUT`, reason `HEARTBEAT` |
| a heartbeat REMOVE deletes one | `EVICT`, reason `HEARTBEAT` |
| a full-sync heartbeat replaces a node's set | `EVICT` for locations it dropped, `PUT` for new ones (or a new size), reason `FULL_SYNC`; nothing for unchanged ones |
| a node registers | `NODE_UP` (reason `REGISTERED`) with its `node_address` and `peer_address` |
| a node unregisters, or the reaper expires it | `NODE_DOWN`, then an `EVICT` for each of its locations, reason `NODE_UNREGISTERED` / `NODE_EXPIRED` (an already-expired node that then unregisters publishes nothing more) |
| an expired node's full-sync heartbeat revives it | `NODE_UP` (reason `FULL_SYNC`), then a `PUT` for each location it reports |

Nothing is published for changes that change nothing: a re-sent ADD, a
REMOVE of an unknown location, a heartbeat the master rejects (sequence gap,
unknown node).

Peers queue an ADD only after the write committed (`PageBackend` for HBM and
DRAM, `PeerSsdManager` for SSD), and a REMOVE only once the bytes are freed, so
a failed put never produces a PUT. A peer sends its queue at its next
heartbeat (every 5 s by default, or sooner once
`UMBP_AUTO_FLUSH_EVENT_THRESHOLD` changes are queued), which is the stream's
latency. A copy that appears and disappears between two heartbeats, such as a
key demoted out of HBM before the master heard of it, never reaches the master
and is not published.

## Schema

`ResidencyEvent` in `src/umbp/distributed/proto/umbp.proto`, streamed by
`UMBPMaster.WatchResidency`:

| Field | |
| --- | --- |
| `seq` | position in the master's log, gapless from 1; `0` on snapshot entries |
| `kind` | `PUT`, `EVICT`, `NODE_UP`, `NODE_DOWN`, `SNAPSHOT_END` |
| `reason` | `HEARTBEAT`, `FULL_SYNC`, `NODE_UNREGISTERED`, `NODE_EXPIRED`, `SNAPSHOT`, `REGISTERED` |
| `key` | the physical key as stored (the strings `BatchPut` / `PrefetchRequest` use) |
| `node_id` | the storage node holding the copy, as registered |
| `tier` | the copy's physical tier: `TIER_HBM`, `TIER_DRAM`, `TIER_SSD` |
| `logical_tier` | the node's named tier from its backend policy, `""` without one |
| `size` | bytes (`PUT`, `EVICT`) |
| `node_address`, `peer_address` | `NODE_UP`, `NODE_DOWN`: where the node and its peer service are |
| `time_ms` | when the master applied the change (Unix epoch ms) |
| `epoch` | the log's identity; it changes when the master restarts |

A **location** is `(key, node_id, tier, logical_tier)`. `PUT` says the location
is resident (with this size), `EVICT` that it is not. Events are absolute, not
increments: applying one twice is harmless, and for each location the latest
event decides. One node can hold two copies of a key on the same physical tier
only in different logical tiers (two DRAM tiers chained by `offload_to`, for
example), and those are different locations, evicted independently. Within one
logical tier the peer reports a key once, and only reports its REMOVE when no
backend of that tier holds it any more, so the location stays present until
its last copy goes.

Logical-block metadata (SGLang's block hash, parent, component keys) stays
with the integration that has it; one logical block is several physical keys.

## Ordering and guarantees

- **Per location, events come in the order the master applied them.** Across
  keys, the order is the master's order of application, which within one
  heartbeat groups keys by index shard, not by the order the peer queued them.
- **A move between tiers** is two events for the same key: `PUT` on the new
  tier and `EVICT` on the old one, in either order (the peer reports them in
  one heartbeat sorted by logical tier and tier). The key ends up on the new
  tier; a consumer that needs to bridge the gap can treat an `EVICT` followed
  by a `PUT` of the same key on the same node in the same heartbeat
  (`time_ms`) as a move.
- **NODE_DOWN precedes the EVICTs** of that node's locations. A heartbeat
  the master was applying when the node left can still land after them; its
  `PUT`s then follow the `NODE_DOWN`, and the master keeps those locations
  too (a snapshot lists them), so the consumer still matches the master.
- **The master never blocks on a consumer.** It keeps the last
  `UMBP_RESIDENCY_EVENT_BUFFER` events; a consumer that falls further behind,
  or reconnects too late, gets `OUT_OF_RANGE` and must start over with a
  snapshot. Nothing is persisted: after a master restart the log starts again
  under a new `epoch`.

## Subscribing

`WatchResidencyRequest`:

| Request | Stream |
| --- | --- |
| `{}` | live events from now on |
| `{snapshot: true}` | `NODE_UP` for every live node and a `PUT` for every location (reason `SNAPSHOT`, `seq` 0), then `SNAPSHOT_END` whose `seq` is where live events resume, then live events. `FAILED_PRECONDITION` instead of `SNAPSHOT_END` if the metadata backend cannot list its locations |
| `{after_seq: N, epoch: E}` | resume: every event after `N` (`N` may be 0, as after the snapshot of an empty master). `OUT_OF_RANGE` when those are no longer kept, or when `E` is another log (the master restarted); `INVALID_ARGUMENT` when `N` is past the end of this log |
| `{after_seq: N}`, `N` > 0, no `epoch` | `INVALID_ARGUMENT`: without the epoch a restarted master cannot be told apart |

A consumer starts with a snapshot, applies every event in order, remembers the
last `seq` and the `epoch`, and after a disconnect resumes from them; on
`OUT_OF_RANGE` it discards its state and takes a new snapshot. The snapshot is
read while the master keeps changing, but live events resume from the `seq`
taken *before* reading it, so every change that raced the snapshot is replayed
afterwards; since events are absolute, the consumer converges on the master's
state (`ResidencyConvergenceTest` checks this under concurrent heartbeats).

The buffer must hold every change the master makes while one snapshot
streams to the consumer. If it does not, the stream ends with `OUT_OF_RANGE`
right after `SNAPSHOT_END`, the message says so, and a retry is likely to fail
the same way; raise `UMBP_RESIDENCY_EVENT_BUFFER`. The example consumer backs
off (1 s doubling to 30 s) while no live event gets through.

Each open stream holds one master thread for as long as it is open.
`UMBP_MASTER_MAX_POLLERS` caps idle polling threads, not streams
(`OpenStreamsAreNotCappedByMaxPollers` keeps six streams live with two), so
the count is not bounded by the master: subscribe a few indexers, not one
consumer per request.

## Consumer example

`umbp_residency_watch` (built with UMBP, from
`src/umbp/distributed/bin/residency_watch_main.cpp`) does exactly the above
with `ResidencyView` (`umbp/distributed/master/residency_view.h`), the
location set and node table a consumer holds. It prints every event as a JSON
line and, when stopped, the set it holds:

```bash
umbp_residency_watch <master>:50051 [--duration SEC] [--quiet]
```

The final line carries `"complete"`. If the watcher stopped while a snapshot
was still arriving (it never subscribed, or it was resubscribing after
`OUT_OF_RANGE`), the set is only part of the state: `"complete": false` and
exit status 3. It exits 1 if the master refuses the subscription (the stream
is off, or the request is invalid).

A trace from one master with two servers: `srv-a` with a three-tier policy
(HBM `hot` -> DRAM `warm` -> SSD `cold`, 4 MiB, 4 MiB and 256 MiB) and
`srv-b` with plain DRAM. 56 keys of 256 KiB were put through `srv-a`, so keys
moved down its tiers; then `srv-b` joined and read eight of them, keeping
copies; then `srv-b` was killed.

```text
{"seq":1,"kind":"NODE_UP","reason":"REASON_REGISTERED","node_id":"srv-a","peer_address":"10.0.0.5:36001","time_ms":1796814924551}
{"seq":24,"kind":"PUT","reason":"REASON_HEARTBEAT","key":"t-0000","node_id":"srv-a","tier":"DRAM","logical_tier":"warm","size":262144,"time_ms":1796814939554}
{"seq":46,"kind":"EVICT","reason":"REASON_HEARTBEAT","key":"t-0005","node_id":"srv-a","tier":"HBM","logical_tier":"hot","size":262144,"time_ms":1796814969556}
{"seq":49,"kind":"PUT","reason":"REASON_HEARTBEAT","key":"t-0005","node_id":"srv-a","tier":"DRAM","logical_tier":"warm","size":262144,"time_ms":1796814969556}
{"seq":69,"kind":"PUT","reason":"REASON_HEARTBEAT","key":"t-0000","node_id":"srv-a","tier":"SSD","logical_tier":"cold","size":262144,"time_ms":1796814969556}
{"seq":70,"kind":"EVICT","reason":"REASON_HEARTBEAT","key":"t-0000","node_id":"srv-a","tier":"DRAM","logical_tier":"warm","size":262144,"time_ms":1796814969556}
{"seq":88,"kind":"NODE_UP","reason":"REASON_REGISTERED","node_id":"srv-b","peer_address":"10.0.0.5:36101","time_ms":1796815010618}
{"seq":90,"kind":"PUT","reason":"REASON_FULL_SYNC","key":"t-0005","node_id":"srv-b","tier":"DRAM","logical_tier":"","size":262144,"time_ms":1796815015619}
{"seq":97,"kind":"NODE_DOWN","reason":"REASON_NODE_EXPIRED","node_id":"srv-b","peer_address":"10.0.0.5:36101","time_ms":1796815057732}
{"seq":99,"kind":"EVICT","reason":"REASON_NODE_EXPIRED","key":"t-0005","node_id":"srv-b","tier":"DRAM","logical_tier":"","size":262144,"time_ms":1796815057732}
```

`t-0005` moved HBM -> DRAM (EVICT first) and `t-0000` DRAM -> SSD (PUT first),
each in one heartbeat. `srv-b`'s copies arrived with its first heartbeat after
registering, a full sync. A put of a value no node could hold failed and
published nothing. A second watcher that subscribed later with a snapshot,
and a third that lived through a master restart (resubscribing after
`OUT_OF_RANGE` on the old epoch), ended with the same set as the first: 56
keys, each on `srv-a` alone.

## For a router

The stream answers "which nodes hold key K, on which tier", with the node's
`peer_address` from its `NODE_UP`, which is the endpoint prefetch requests
go to. It does not answer whether a particular prefetch succeeded:
that is the prefetch request's own status (`GetPrefetchStatus`). Several
workers sharing one storage node's pool see the same locations; choosing among
them, and finding a prefetch-control endpoint other than the peer service, is
the router's business. The master keeps no prefix index; a consumer that needs
longest-prefix matching builds it from these events.
