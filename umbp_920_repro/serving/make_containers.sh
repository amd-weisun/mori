#!/bin/bash
# Two SGLang containers (sgl920-base, sgl920-patch) with the same image, mori installed in each
# from its tree. The pilot and the serving A/B both run in them.
# usage: make_containers.sh <scratch-dir-on-the-nvme-volume>
# env: MORI_BASE, MORI_PATCH, MODEL (each is mounted at the same path inside the containers)
set -eo pipefail
NVME=$(realpath "${1:?scratch dir on the NVMe volume}")
REPRO=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-rocm/sgl-dev:v0.5.23-rocm720-mi35x-20261122}   # SGLang b34a52fc, ROCm 7.2
# A Hugging Face snapshot's files are symlinks into ../../blobs: mount the whole model repo.
MODEL_MOUNT=${MODEL:?}
case "$MODEL" in */snapshots/*) MODEL_MOUNT=$(realpath "$MODEL/../..") ;; esac
IB=(); [ -e /dev/infiniband ] && IB=(--device=/dev/infiniband)
for arm in base patch; do
  docker rm -f sgl920-$arm >/dev/null 2>&1 || true
  docker run -d --name sgl920-$arm --group-add video --network=host \
    --device=/dev/kfd --device=/dev/dri "${IB[@]}" --ipc=host --shm-size=64g \
    --cap-add=IPC_LOCK --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --init \
    -v "$REPRO:$REPRO" -v "${MORI_BASE:?}:$MORI_BASE" -v "${MORI_PATCH:?}:$MORI_PATCH" \
    -v "$MODEL_MOUNT:$MODEL_MOUNT:ro" -v "$NVME:/nvme" --entrypoint sleep "$IMG" infinity
done
for arm in base patch; do
  docker exec -e MORI_BASE="$MORI_BASE" -e MORI_PATCH="$MORI_PATCH" sgl920-$arm \
    bash "$REPRO/serving/build_mori.sh" $arm
done
echo "containers ready: sgl920-base ($MORI_BASE), sgl920-patch ($MORI_PATCH)"
