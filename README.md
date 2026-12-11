# MLDS 490 Assignment 4 · AutoML

This project tunes mini-batch size and hidden activation for a neural network that classifies Federated EMNIST digits. Part 1 uses a genetic algorithm (GA). Part 2 uses Bayesian optimization (BO) with Expected Improvement. Both use the same stratified split, preprocessing, and 784–64–10 network. The [submitted PDF](report/MLDS_490_Assignment4.pdf) and its [LaTeX source](report/main.tex) contain the methods, figures, controls, and discussion for both parts.

## Results

| Search | Selected batch size and activation | Official validation macro-F1 | Matched plateau validation macro-F1 | Held-out macro-F1 | Unique search fits |
| --- | --- | --- | --- | --- | --- |
| GA | 176, ReLU | 0.867336 at 8 epochs | 0.961021 at 255 epochs | 0.909231 | 46 |
| BO | 16, sigmoid | 0.963490 at the plateau checkpoint | 0.963490 at 174 epochs | 0.928671 | 22 |

The official validation scores reflect different search protocols. The matched column uses the BO plateau rule for both pairs, with the GA pair evaluated separately. Each selected model was refit from scratch for 16 epochs on all 9,517 development digits and evaluated once on the same 1,049 held-out digits. The runs used CPU allocations on `mlds-deepdish5` after Nomad found no matching GPU. [Saved comparison](assignment_4/bo_results/comparison.json) · [GA audit](assignment_4/results/audit.json) · [BO audit](assignment_4/bo_results/audit.json)

The supplemental review adds paired seed comparisons, a matched-budget uniform search on digit data, a replay of the official search traces, non-finite fit controls, and an exact-protocol audit of the six capped ReLU fits. [Supplemental commands and evidence](assignment_4/SUPPLEMENT.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [`report/`](report/) | Standalone Overleaf project. Use `main.tex` as the root file with pdfLaTeX. |
| [`assignment_4/part1/`](assignment_4/part1/) | GA, shared data and training code, and Part 1 controls. |
| [`assignment_4/part2/`](assignment_4/part2/) | BO, convergence diagnostics, and Part 2 controls. |
| [`assignment_4/config/`](assignment_4/config/) and [`assignment_4/cluster/`](assignment_4/cluster/) | Protocol settings, package pins, and Nomad job scripts. |
| [`assignment_4/results/`](assignment_4/results/) and [`assignment_4/bo_results/`](assignment_4/bo_results/) | Saved trials, metrics, scheduler records, and figures. |
| [`assignment_4/supp_results/`](assignment_4/supp_results/) and [`assignment_4/cap_results/`](assignment_4/cap_results/) | Validation-only supplemental results and their Nomad records. |

## Dataset and dependencies

Obtain the instructor-distributed `train_data.npy` and `test_data.npy` and place them in `Assignment3-data/` at the repository root. The loader pools the training clients, retains labels 0–9, and creates one stratified split using seed 490. The split contains 7,614 fitting and 1,903 validation examples. BO reuses the GA split manifest. The holdout file is staged after training and validation diagnostics.

The verified shared environment used Python 3.12.6, PyTorch 2.14.0+cu130, NumPy 2.5.3, Matplotlib 3.11.2, SciPy 1.17.1, and scikit-learn 1.9.1. The Nomad Docker tasks mount `/opt/tljh/user` from deepdish5. The release-local dependencies are `bayesian-optimization==3.4.0`, `colorama==0.4.6`, `reportlab==5.1.3`, `pymupdf==2.2`, and `charset-normalizer==3.5.3`. The install commands below keep the shared environment intact. [BO requirements](assignment_4/config/requirements-bo.txt)

## Reproduce both parts on deepdish5

Connect to `mlds-deepdish5.ads.northwestern.edu` with your authorized cluster account and start in the root of a clean checkout in Bash, with the course files staged as described above. The commands create a fresh release from source. Keep the same shell for all blocks. The jobs request CPU resources and constrain placement to `mlds-deepdish5`.

```bash
repo_root=$PWD
train_source="$repo_root/Assignment3-data/train_data.npy"
test_source="$repo_root/Assignment3-data/test_data.npy"
run_dir=$(mktemp -d "$repo_root/a4-replay.XXXXXX")
run_id="a4-$(date -u +%y%m%d%H%M%S)-$$"
cp -R assignment_4/{part1,part2,config,cluster} "$run_dir/"
cd "$run_dir"
mkdir -p ga_input bo_input supp_input results/deps bo_results/deps supp_results cap_results
cp "$train_source" ga_input/train_data.npy
cp "$train_source" bo_input/train_data.npy
cp "$train_source" supp_input/train_data.npy
python_bin=/opt/tljh/user/bin/python
"$python_bin" -m pip install --target results/deps \
  reportlab==5.1.3 pymupdf==2.2 charset-normalizer==3.5.3
"$python_bin" -m pip install --no-deps --target bo_results/deps \
  -r config/requirements-bo.txt
```

The helper below submits one stage at a time, waits for its allocation, then saves the logs and verifies the node. If a job remains unplaced, `nomad job status <job-id>` shows the scheduler's placement details.

```bash
run_stage() {
  local script=$1 job=$2 stage=$3 input=$4 output=$5 status
  bash "cluster/$script" "$job" cpu "$stage" "$input" "$output" || return 1
  set -o pipefail
  while true; do
    status=$(nomad job allocs -json "$job" | "$python_bin" -c '
import json, sys
allocations = json.load(sys.stdin)
latest = max(allocations or [], key=lambda a: a["CreateIndex"], default={})
print(latest.get("ClientStatus", "unplaced"))
') || return 1
    case "$status" in
      complete) bash cluster/capture.sh "$job" "$output"; return $? ;;
      pending|running|unplaced) sleep 5 ;;
      *) nomad job status "$job"; return 1 ;;
    esac
  done
}

ga() { run_stage submit.sh "$run_id-ga-$1" "$1" ga_input results; }
bo() { run_stage submit_bo.sh "$run_id-bo-$1" "$1" bo_input bo_results; }
supp() {
  local output=supp_results
  if [[ "$1" == cap-audit ]]; then output=cap_results; fi
  run_stage submit_bo.sh "$run_id-s-$1" "$1" supp_input "$output"
}
```

Run GA first. `controls` verifies roulette selection, replacement, mutation on a known objective, and macro-F1 edge cases. `pilot` inspects the data, records the split and preprocessing, and runs the pilot fits. `official` freezes the pilot settings, runs the label-permutation control, searches, and refits the generation-12 winner. Copy the held-out array after refitting, then run `test` and `presentation`. The latter builds the figures and audits the saved results. [Detailed GA instructions](assignment_4/README.md#reproduce-through-nomad-on-deepdish5)

```bash
ga controls && ga pilot && ga official &&
cp "$test_source" ga_input/test_data.npy &&
ga test && ga presentation
```

From the same release, BO `pilot` checks practical stopping times and `controls` checks the driver and synthetic known-optimum search. `official` freezes the plateau rule, searches, and refits the selected pair. `diagnostics` measures post-plateau continuations and reruns the GA pair at the matched plateau checkpoint. [Detailed BO instructions](assignment_4/part2/README.md#cluster-commands)

```bash
bo pilot && bo controls && bo official && bo diagnostics
```

Next run the validation-only stages. `paired` fixes shuffle seed and compares the eight-epoch and plateau checkpoints over five initialization seeds. `random` compares real-data eight-epoch search at a matched fit count. `review` replays recorded proposals, verifies injected NaN/Inf failures, and builds the trial-order plot. `cap-audit` replays the six capped ReLU fits and compares actual batch lengths, stopping traces, weights, logits, and predictions. `alternative` tests the separate plateau-or-cap objective. The supplemental input remains training-only. [Supplemental descriptions and commands](assignment_4/SUPPLEMENT.md)

```bash
supp paired && supp random && supp review && supp cap-audit && supp alternative
```

After BO refitting and validation, stage the BO held-out array and evaluate. `presentation` generates the official plots and builds and audits the official combined report from the saved results.

```bash
cp "$test_source" bo_input/test_data.npy &&
bo test && bo presentation
```

Expected outputs are `results/search.json` and `results/final_test.json` for GA, `bo_results/search.json`, `bo_results/continuation.json`, and `bo_results/final_test.json` for BO, `supp_results/` for the paired and driver controls, and `cap_results/cap_audit.json` plus six `.npz` files for the cap replay. Each output directory contains scheduler metadata and task logs. The submission LaTeX source is [`report/main.tex`](report/main.tex) at the checkout root.
