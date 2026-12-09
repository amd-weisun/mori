#!/bin/bash
# Entrypoint of the umbp-server image (docker/umbp/Dockerfile).
#
# A master-backed umbp_standalone_server refuses to start without
# UMBP_NODE_ID, UMBP_NODE_ADDRESS and UMBP_IO_ENGINE_HOST. Every replica must
# advertise a distinct id and an address its peers can reach, so a replicated
# deployment cannot hardcode them. When unset, they are derived here:
#
#   UMBP_NODE_ID         $POD_NAME, else the hostname (the pod name in Kubernetes,
#                        unique among the replicas of a StatefulSet)
#   UMBP_NODE_ADDRESS    $POD_IP, else the first address of `hostname -I`; a
#                        loopback address is refused (peers cannot dial it)
#   UMBP_IO_ENGINE_HOST  UMBP_NODE_ADDRESS
#
# Set any of them explicitly to override. Arguments are passed through to
# umbp_standalone_server (its first argument is the client listen address;
# default unix:///run/umbp/standalone/<node id>.grpc.sock).
set -euo pipefail

if [[ -n "${UMBP_MASTER_ADDRESS:-}" ]]; then
    export UMBP_NODE_ID="${UMBP_NODE_ID:-${POD_NAME:-$(hostname)}}"
    if [[ -z "${UMBP_NODE_ADDRESS:-}" ]]; then
        # Not `hostname -i`: with the host network it resolves the hostname
        # through /etc/hosts, which on many hosts maps it to 127.0.0.1/127.0.1.1.
        UMBP_NODE_ADDRESS="${POD_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
        export UMBP_NODE_ADDRESS
    fi
    if [[ -z "${UMBP_NODE_ADDRESS}" || "${UMBP_NODE_ADDRESS}" == 127.* || "${UMBP_NODE_ADDRESS}" == "::1" ]]; then
        echo "[umbp-server] no routable address (got '${UMBP_NODE_ADDRESS}'): set POD_IP" \
             "or UMBP_NODE_ADDRESS to an address the other servers can reach" >&2
        exit 1
    fi
    export UMBP_IO_ENGINE_HOST="${UMBP_IO_ENGINE_HOST:-${UMBP_NODE_ADDRESS}}"
    echo "[umbp-server] node_id=${UMBP_NODE_ID} address=${UMBP_NODE_ADDRESS}" \
         "io_engine=${UMBP_IO_ENGINE_HOST}:${UMBP_IO_ENGINE_PORT:-?}" \
         "peer_port=${UMBP_PEER_SERVICE_PORT:-?} master=${UMBP_MASTER_ADDRESS}"
fi

exec umbp_standalone_server "$@"
