#!/bin/bash
# Job wrapper, runs inside the drdiag container on the execute node.
#   run.sh <python script + args...>     e.g. run.sh scripts/m2_determinism.py --config configs/m1_friction_h15.json --out out/x.json
# Unpacks the code tarball made by package_code.sh, records the GPU, runs the script.
set -euo pipefail

tar xzf drdiag_code.tar.gz
export PYTHONPATH="$PWD/src"
export DRDIAG_GIT_COMMIT="$(cat COMMIT)"
export HOME="$PWD"                      # the container's home is not writable (JAX / warp caches)
mkdir -p out

echo "commit $DRDIAG_GIT_COMMIT  host $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python -c "import jax; print(jax.devices())"

python "$@"
