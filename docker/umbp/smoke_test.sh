#!/bin/bash
# smoke_test.sh — Smoke test of the UMBP service images (docker/umbp/Dockerfile):
# start the master and three storage servers, one of them without a GPU, and
# check that the master sees all three under their own identities, drops one
# that is stopped, and expires one that is killed (no unregister) once it
# misses its heartbeats.
#
# Usage: smoke_test.sh MASTER_IMAGE SERVER_IMAGE
#   e.g.: ./docker/umbp/smoke_test.sh rocm/mori:umbp-master-ci rocm/mori:umbp-server-ci
#
# Servers need an RDMA device and start through docker/ci_run.sh to get it;
# server-0 and -1 also get the GPUs, server-2 none (MORI_CI_NO_GPU=1): a DRAM
# server does not need one. Everything runs on the host network. This checks registration
# only; how to check a data transfer is in src/umbp/doc/kubernetes-deployment.md.
#
# Environment:
#   CONTAINER_RUNTIME     — docker (default) or podman
#   UMBP_SMOKE_PREFIX     — Container name prefix (default umbp_smoke); the
#                           containers are <prefix>-master, <prefix>-server-<n>
#   UMBP_SMOKE_PORT_BASE  — First host port (default 25500); uses 16 from there
#   UMBP_SMOKE_RUN        — Server launcher instead of docker/ci_run.sh (same
#                           arguments and MORI_CI_NO_GPU)
#   MORI_RDMA_DEVICES, MORI_RDMA_SL, MORI_RDMA_TC — Passed to the servers
set -euo pipefail

MASTER_IMAGE=${1:?usage: smoke_test.sh <master-image> <server-image>}
SERVER_IMAGE=${2:?usage: smoke_test.sh <master-image> <server-image>}
CT=${CONTAINER_RUNTIME:-docker}
PREFIX=${UMBP_SMOKE_PREFIX:-umbp_smoke}
BASE=${UMBP_SMOKE_PORT_BASE:-25500}
GRPC_PORT=$BASE
METRICS_PORT=$((BASE + 1))
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IP=$(hostname -I | awk '{print $1}')
RUN=${UMBP_SMOKE_RUN:-$SCRIPT_DIR/../ci_run.sh}
NAMES=("$PREFIX-master" "$PREFIX-server-0" "$PREFIX-server-1" "$PREFIX-server-2")

cleanup() {
    local rc=$?
    if [[ $rc -ne 0 ]]; then
        for c in "${NAMES[@]}"; do
            echo "---- logs: $c"
            $CT logs "$c" 2>&1 | tail -30 || true
        done
    fi
    for c in "${NAMES[@]}"; do $CT rm -f "$c" >/dev/null 2>&1 || true; done
    exit $rc
}
trap cleanup EXIT

metric() {  # metric <series, e.g. name{label="v"}>: its value, or empty
    curl -sf --max-time 5 "http://127.0.0.1:$METRICS_PORT/metrics" |
        awk -v s="$1 " 'index($0, s) == 1 {print $NF}'
}

wait_for() {  # wait_for <seconds> <description> <command...>
    local deadline=$((SECONDS + $1)) what=$2
    shift 2
    until "$@"; do
        if ((SECONDS >= deadline)); then
            echo "[smoke] FAIL: timed out waiting for $what" >&2
            return 1
        fi
        sleep 1
    done
    echo "[smoke] ok: $what"
}

client_count_is() { [[ "$(metric mori_umbp_client_count)" == "$1" ]]; }
node_registered() { [[ -n "$(metric "mori_umbp_client_capacity_total_bytes{node=\"$1\",tier=\"DRAM\"}")" ]]; }

for c in "${NAMES[@]}"; do $CT rm -f "$c" >/dev/null 2>&1 || true; done

# The master needs no device: started without any. Short heartbeat expiry
# (2 s x 2 missed, reaper every 1 s) so the killed server is expired quickly.
$CT run -d --name "$PREFIX-master" --network host \
    -e UMBP_HEARTBEAT_TTL_SEC=2 -e UMBP_MAX_MISSED_HEARTBEATS=2 -e UMBP_REAPER_INTERVAL_SEC=1 \
    "$MASTER_IMAGE" \
    "0.0.0.0:$GRPC_PORT" "$METRICS_PORT" >/dev/null
wait_for 60 "master serves /metrics" client_count_is 0

for r in 0 1 2; do
    # POD_NAME / POD_IP are what the Kubernetes manifests pass; the image
    # entrypoint turns them into the node id and advertised address.
    MORI_CI_NO_GPU=$((r == 2)) MORI_CI_CACHE_VOLUME="" CONTAINER_RUNTIME=$CT "$RUN" \
        --name "$PREFIX-server-$r" \
        -e POD_NAME="$PREFIX-server-$r" -e POD_IP="$IP" \
        -e UMBP_MASTER_ADDRESS="127.0.0.1:$GRPC_PORT" \
        -e UMBP_DISTRIBUTED_MEDIUM=DRAM -e UMBP_DRAM_CAPACITY=$((1 << 30)) \
        -e UMBP_DRAM_USE_HUGEPAGES=0 -e UMBP_SSD_ENABLED=0 \
        -e UMBP_DISTRIBUTED_DRAM_PAGE_SIZE=65536 \
        -e UMBP_IO_ENGINE_PORT=$((BASE + 10 + 2 * r)) \
        -e UMBP_PEER_SERVICE_PORT=$((BASE + 11 + 2 * r)) \
        ${MORI_RDMA_DEVICES:+-e MORI_RDMA_DEVICES="$MORI_RDMA_DEVICES"} \
        ${MORI_RDMA_SL:+-e MORI_RDMA_SL="$MORI_RDMA_SL"} \
        ${MORI_RDMA_TC:+-e MORI_RDMA_TC="$MORI_RDMA_TC"} \
        "$SERVER_IMAGE" >/dev/null
done

wait_for 120 "all three servers registered" client_count_is 3
for r in 0 1 2; do
    wait_for 10 "$PREFIX-server-$r registered under its own id" node_registered "$PREFIX-server-$r"
done

# Scale down: a stopped server unregisters on SIGTERM.
$CT stop -t 30 "$PREFIX-server-1" >/dev/null
wait_for 30 "stopped server unregistered" client_count_is 2

# A crash: no SIGTERM, so no unregister; the reaper has to expire it.
$CT kill -s KILL "$PREFIX-server-0" >/dev/null
wait_for 30 "killed server expired" client_count_is 1
# The master keeps a node's capacity series after it leaves, so node_registered cannot tell
# that server-2 is the one left: one client while server-2 still runs can.
server_2_left() {
    [[ "$($CT inspect -f '{{.State.Running}}' "$PREFIX-server-2" 2>/dev/null)" == true ]] && client_count_is 1
}
wait_for 10 "the server without a GPU is the one still registered" server_2_left
echo "[smoke] PASS"
