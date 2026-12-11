#!/usr/bin/env bash
set -euo pipefail

project=${1:?source directory}
data=${2:?array directory}
output=${3:?results directory}
device=${4:?cpu or cuda}
stage=${5:?controls, pilot, official, test, or presentation}
cd "$project"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$output/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="$output/.matplotlib"
python=/opt/tljh/user/bin/python
mkdir -p "$output/logs"
exec > >(tee -a "$output/logs/$stage-$device.log") 2>&1
set -x
date -u +'%Y-%m-%dT%H:%M:%SZ'
hostname
printf 'Nomad allocation %s\n' "${NOMAD_ALLOC_ID:-unavailable}"
uname -a
"$python" --version
if [[ "$device" == cuda ]]; then
    nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.used --format=csv
fi

run() {
    "$python" -u -m part1 "$@" --data "$data" --output "$output" --device "$device"
}

case "$stage" in
    preflight)
        "$python" -c 'import os, torch, numpy, matplotlib; print(torch.__version__, numpy.__version__, matplotlib.__version__, os.getenv("NVIDIA_VISIBLE_DEVICES")); print(torch.cuda.is_available(), torch.cuda.device_count())'
        ;;
    controls) run controls ;;
    pilot)
        run inspect
        run pilot
        ;;
    official)
        run freeze
        run labels
        run search
        run refit
        ;;
    test) run test ;;
    presentation)
        run plots
        run report
        run audit
        ;;
    *) exit 2 ;;
esac
date -u +'%Y-%m-%dT%H:%M:%SZ'
