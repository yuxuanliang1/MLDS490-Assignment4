#!/usr/bin/env bash
set -euo pipefail

project=${1:?source directory}
data=${2:?array directory}
output=${3:?BO results directory}
device=${4:?cpu or cuda}
stage=${5:?stage}
cd "$project"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$output/deps:$project/bo_results/deps:$project/results/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="$output/.matplotlib"
python=/opt/tljh/user/bin/python
mkdir -p "$output/logs"
exec > >(tee -a "$output/logs/$stage-$device.log") 2>&1
set -x
date -u +'%Y-%m-%dT%H:%M:%SZ'
hostname
printf 'Nomad allocation %s\n' "${NOMAD_ALLOC_ID:?}"
uname -a
"$python" --version
if [[ "$device" == cuda ]]; then
    nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.used --format=csv
fi

run() {
    "$python" -u -m part2 "$@" --ga "$project/results" --data "$data" --output "$output" --device "$device"
}

case "$stage" in
    cap-audit)
        [[ "$device" == cpu ]]
        "$python" -u -m part2.cap_review --ga "$project/results" --bo "$project/bo_results" \
            --data "$data" --output "$output"
        ;;
    paired|random|review|alternative)
        [[ "$device" == cpu ]]
        "$python" -u -m part2.supplement "$stage" --ga "$project/results" --bo "$project/bo_results" \
            --data "$data" --output "$output"
        ;;
    pilot|controls|diagnostics|test) run "$stage" ;;
    official)
        run freeze
        run search
        run refit
        ;;
    presentation)
        run plots
        run report
        run audit
        ;;
    *) exit 2 ;;
esac
date -u +'%Y-%m-%dT%H:%M:%SZ'
