#!/bin/bash
# Inside an sgl920-<arm> container: install mori (with UMBP) from that arm's tree, editable.
set -xeo pipefail
arm=$1
src=${MORI_PATCH:?}; [ "$arm" = base ] && src=${MORI_BASE:?}
cd $src
git config --global --add safe.directory '*'
export BUILD_UMBP=ON BUILD_TESTS=OFF GPU_ARCHS=gfx950 MORI_GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 MAX_JOBS=96
pip uninstall -y amd_mori >/dev/null 2>&1 || true
pip install --no-build-isolation -e . > /tmp/build_mori_$arm.log 2>&1 || { tail -40 /tmp/build_mori_$arm.log; exit 1; }
tail -5 /tmp/build_mori_$arm.log
python3 -c "import mori, os; print('mori at', os.path.dirname(mori.__file__)); from mori import umbp; print('umbp ok', [n for n in dir(umbp) if 'Standalone' in n][:5])"
ls -la $src/python/mori/umbp_standalone_server
git -C $src log -1 --format='%H %s'
