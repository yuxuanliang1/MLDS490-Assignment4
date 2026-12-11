# Assignment 4 supplemental review

These controls use the official fitting and validation tensors, saved split manifest, and CPU environment. The study design lives in [`config/supplement.json`](config/supplement.json). It fixes the five paired initialization seeds, shuffle seed, three uniform-search seeds, matched fit budgets, and ReLU cluster bounds before any supplemental fit. No stage opens the test array.

## Run on deepdish5

Use the existing release containing `part1/`, `part2/`, `config/`, `cluster/`, and the completed `results/` and `bo_results/` folders. The BO dependency pins are the same as for the original run. The commands below run from that release. For a separate deployment, stage the instructor's `train_data.npy` at `supp_input/train_data.npy` and retain the original split and official run outputs.

```bash
mkdir -p supp_input supp_results
cp input/train_data.npy supp_input/train_data.npy
bash cluster/submit_bo.sh a4-rev-paired-1211 cpu paired supp_input supp_results
bash cluster/submit_bo.sh a4-rev-random-1211 cpu random supp_input supp_results
bash cluster/submit_bo.sh a4-rev-review-1211 cpu review supp_input supp_results
bash cluster/submit_bo.sh a4-rev-alt-1211 cpu alternative supp_input supp_results
mkdir -p cap_results
bash cluster/submit_bo.sh a4-final-cap-1211 cpu cap-audit supp_input cap_results
```

Use fresh job IDs and a fresh output directory for a new reproduction. The submit script pins `mlds-deepdish5` using the existing CPU Nomad job. After each job completes, verify its actual node and save its metadata and task log.

```bash
for stage in paired random review alt; do
  bash cluster/capture.sh "a4-rev-$stage-1211" supp_results || break
done
bash cluster/capture.sh a4-final-cap-1211 cap_results
```

## Saved evidence

| Stage | Outputs |
| --- | --- |
| `paired` | [`paired_fits.json`](supp_results/paired_fits.json) contains epochs, SGD updates, stopping status, and validation measurements. [`paired_summary.json`](supp_results/paired_summary.json) includes per-seed differences, statistics, and the direct eight-epoch GA protocol check. |
| `random` | [`random_search.json`](supp_results/random_search.json) includes all uniform draws, unique-fit prefixes, and the official GA historical and final scores. |
| `review` | [`trace_audit.json`](supp_results/trace_audit.json) records every maximum and roulette probability, all capped trials, the original and replacement proposals, and an acquisition replay over the official BO observations. [`failure_checks.json`](supp_results/failure_checks.json) records the actual NaN and Inf path checks, and [`figures/`](supp_results/figures/) holds the trial-order plot and its data. |
| `alternative` | [`alternative.json`](supp_results/alternative.json) records the separate plateau-or-cap objective with the official budget, anchors, kernel settings, and acquisition seed. The result compares cluster visits against the official validation trace. |
| `cap-audit` | [`cap_audit.json`](cap_results/cap_audit.json) compares the six official ReLU cap replays. The [`cap_results/`](cap_results/) directory also has the per-fit logs, weights, logits, predictions, confusion matrices, actual batch sizes, and allocation record. |

The [`scheduler/`](supp_results/scheduler/) and [`logs/`](supp_results/logs/) folders contain the allocation metadata and executed commands. The official BO trial log is [`bo_results/progress.jsonl`](bo_results/progress.jsonl). The official result directories provide the fixed performance and held-out comparisons in the report.
