#!/bin/bash
# Build one mori tree with UMBP tests, then compile bench_split.cpp against it with the
# exact compile and link flags of test_umbp_ssd_ranged_io.
# usage (in a ROCm 7.2 container with gRPC/protobuf/msgpack/liburing/ibverbs/numa dev packages):
#   build.sh <mori-source-dir> <build-dir> <output-binary>
set -e
SRC=$(realpath "$1"); B=$(realpath -m "$2"); OUT=$(realpath -m "$3")
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$B/build.ninja" ]; then
  cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx950 -DGPU_TARGETS=gfx950 \
    -DBUILD_TESTS=ON -DBUILD_UMBP=ON -DBUILD_IO=ON -DBUILD_SHMEM=ON -DBUILD_APPLICATION=ON \
    -DBUILD_PYBINDS=OFF -DBUILD_OPS=OFF -DBUILD_OPS_DEVICE=OFF -DBUILD_CCO=OFF \
    -DBUILD_COLLECTIVE=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF -DBUILD_UMBP_L1_PYTHON=OFF
fi
cd "$B"
ninja tests/cpp/umbp/distributed/test_umbp_ssd_ranged_io
T=tests/cpp/umbp/distributed/CMakeFiles/test_umbp_ssd_ranged_io.dir/test_ssd_ranged_io.cpp.o
cmds=$(ninja -t commands tests/cpp/umbp/distributed/test_umbp_ssd_ranged_io)
compile=$(echo "$cmds" | grep -F "test_ssd_ranged_io.cpp.o -c" | tail -1)
link=$(echo "$cmds" | tail -1)
compile=${compile//$T/$OUT.o}
compile=$(echo "$compile" | sed -E "s# -c [^ ]*test_ssd_ranged_io.cpp# -c $HERE/bench_split.cpp#; s#-MF [^ ]*#-MF /dev/null#; s#-MD##")
link=${link//$T/$OUT.o}
link=${link//-o tests\/cpp\/umbp\/distributed\/test_umbp_ssd_ranged_io/-o $OUT}
link=$(echo "$link" | sed -E 's#[^ ]*libgtest[^ ]*\.a##g')
eval "$compile"
eval "$link"
echo "built $OUT"
