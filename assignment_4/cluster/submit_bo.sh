#!/usr/bin/env bash
set -euo pipefail

job=${1:?job ID}
device=${2:?cpu or cuda}
stage=${3:?BO or supplemental stage}
data=$(realpath "${4:?input directory}")
output=$(realpath "${5:?output directory}")
project=$(cd "$(dirname "$0")/.." && pwd -P)
[[ "$job" =~ ^[a-z0-9-]+$ ]]
case "$stage" in pilot|controls|official|diagnostics|test|presentation|paired|random|review|alternative|cap-audit) ;; *) exit 2 ;; esac
mkdir -p "$output/scheduler"
spec="$output/scheduler/$job.nomad.hcl"
sed -e "s/__JOB_ID__/$job/" -e 's|/cluster/run.sh|/cluster/run_bo.sh|; s/group "part1"/group "part2"/' \
    "$project/cluster/job.nomad.hcl" > "$spec"
if [[ "$device" == cuda ]]; then
    sed -i 's/# GPU_RUNTIME/runtime = "nvidia"/; s/# GPU_DEVICE/device "nvidia\/gpu" { count = 1 }/' "$spec"
elif [[ "$device" != cpu ]]; then
    exit 2
fi
vars=(-var "project=$project" -var "data=$data" -var "output=$output" -var "device=$device"
      -var "stage=$stage" -var "uid_gid=$(id -u):$(id -g)")
{
    printf '%q ' nomad job run -detach "${vars[@]}" "$spec"
    printf '\n'
} > "$output/scheduler/$job.command"
set +e
nomad job plan "${vars[@]}" "$spec" 2>&1 | tee "$output/scheduler/$job.plan.log"
plan_status=${PIPESTATUS[0]}
set -e
if (( plan_status > 1 )); then
    exit "$plan_status"
fi
if [[ "${PLAN_ONLY:-0}" != 1 ]]; then
    nomad job run -detach "${vars[@]}" "$spec" 2>&1 | tee "$output/scheduler/$job.submit.log"
fi
