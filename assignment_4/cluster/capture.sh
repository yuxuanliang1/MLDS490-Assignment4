#!/usr/bin/env bash
set -euo pipefail

job=${1:?job ID}
output=${2:?results directory}
python=/opt/tljh/user/bin/python
[[ "$job" =~ ^[a-z0-9-]+$ ]]
mkdir -p "$output/scheduler"
alloc=$(nomad job allocs -json "$job" | "$python" -c '
import json, sys
rows = sorted(json.load(sys.stdin), key=lambda row: row["CreateIndex"])
if not rows or rows[-1]["ClientStatus"] != "complete":
    raise SystemExit("Wait for the current allocation to complete and check its job status")
print(rows[-1]["ID"])
')
path="$output/scheduler/$job.alloc.json"
nomad alloc status -json "$alloc" > "$path"
"$python" -c '
import json, sys
with open(sys.argv[1]) as stream:
    allocation = json.load(stream)
if allocation["NodeName"] != "mlds-deepdish5" or allocation["ClientStatus"] != "complete":
    raise SystemExit("Allocation did not complete on mlds-deepdish5")
print(allocation["ID"], allocation["NodeName"], allocation["ClientStatus"])
' "$path"
nomad alloc logs "$alloc" pipeline > "$output/scheduler/$job.nomad.log"
