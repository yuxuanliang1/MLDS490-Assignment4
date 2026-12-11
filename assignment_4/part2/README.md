# Part 2 · Bayesian optimization

Run from the `assignment_4` release on `mlds-deepdish5`. Part 2 writes to `bo_results/` and reads the completed Part 1 `results/`. Its exact split hash is recorded in `bo_results/official.json`. The Part 1 data loader, fitting-only pixel transform, model initialization, SGD settings, and ten-class macro-F1 are shared. The candidate stopping policy differs. Final refits both run 16 epochs on the pooled fitting and validation digits.

## Cluster commands

Deploy `part2/`, `config/bo.json`, `cluster/submit_bo.sh` and `cluster/run_bo.sh` into the existing Part 1 release. Use fresh Nomad job IDs for each reproduction. `training_source` and `test_source` are shell variables pointing to the original instructor files on the cluster, and `bo_input` is a fresh training-only staging directory.

```bash
mkdir -p bo_input bo_results/deps
cp "$training_source" bo_input/train_data.npy
test ! -f bo_input/test_data.npy
/opt/tljh/user/bin/python -m pip install --no-deps --target bo_results/deps \
  -r config/requirements-bo.txt
PLAN_ONLY=1 bash cluster/submit_bo.sh a4-bo-gpu-run cuda pilot bo_input bo_results
bash cluster/submit_bo.sh a4-bo-pilot-run cpu pilot bo_input bo_results
bash cluster/submit_bo.sh a4-bo-controls-run cpu controls bo_input bo_results
```

The Nomad scripts use the existing Docker image, shared `/opt/tljh/user` runtime, and node-name constraint. Use `cuda` for the pilot, official, diagnostics and test stages when a GPU allocation is available. The measured run's GPU plan returned `devices: no devices match request`, and the CPU allocations completed on the target node. The PDF stage reuses ReportLab and PyMuPDF from `results/deps` as installed for Part 1. See the pinned [BayesianOptimization release](https://pypi.org/project/bayesian-optimization/3.4.0/) and [upstream source repository](https://github.com/bayesian-optimization/BayesianOptimization).

Use `nomad job status <job>` to monitor each stage and `bash cluster/capture.sh <job> bo_results` after it completes. Capture the pilot and controls, then submit the full search and refit.

```bash
bash cluster/capture.sh a4-bo-pilot-run bo_results
bash cluster/capture.sh a4-bo-controls-run bo_results
bash cluster/submit_bo.sh a4-bo-official-run cpu official bo_input bo_results
```

When the official allocation is complete, capture it and run the training-only diagnostics. Only after diagnostics complete, stage the test file and submit the held-out evaluation. The test command records checkpoint and data hashes and skips evaluation if a completed result already exists.

```bash
bash cluster/capture.sh a4-bo-official-run bo_results
bash cluster/submit_bo.sh a4-bo-diagnostics-run cpu diagnostics bo_input bo_results
```

```bash
bash cluster/capture.sh a4-bo-diagnostics-run bo_results
cp "$test_source" bo_input/test_data.npy
bash cluster/submit_bo.sh a4-bo-test-run cpu test bo_input bo_results
```

After capturing the test allocation, build the figures, both report PDFs and the audit. Capture that allocation after it completes.

```bash
bash cluster/capture.sh a4-bo-test-run bo_results
bash cluster/submit_bo.sh a4-bo-report-run cpu presentation bo_input bo_results
```

```bash
bash cluster/capture.sh a4-bo-report-run bo_results
```

## Individual stages and predictions

Use `python -m part2 <stage> --ga results --data bo_input --output bo_results --device cpu` in the allocated environment. The installer requirements pin the published distribution. The runtime, actual installed version and command are recorded with each result. `config/bo.json` freezes the search settings and lists the predeclared controls. `freeze` also records the exact Part 1 training settings and revised pilot hash. The initial relative-only pilot is archived as `bo_results/initial_pilot.json`.

| Stage | Operation and evidence |
| --- | --- |
| `pilot` | Run `(16, relu)`, `(96, tanh)` and `(1024, sigmoid)` through the proposed rule. Record elapsed time, RSS, epoch-wise loss and each stop or cap. |
| `freeze` | Accept the proposed 22-fit run if the representative pilot pairs converge and the slowest observed fit times 22 is at most 45 minutes. |
| `controls` | Force duplicate, tied, interrupted and unresolved outcomes through the production driver. Run a deliberately six-epoch cap on the official fitting data to exercise the hard-cap branch. Enumerate the known synthetic optimum and predict lower mean final gap and at least as many tanh winners for BO versus uniform random search. |
| `search` | Evaluate six fixed mixed anchors and 16 adaptive or fallback points. The pinned package runs Expected Improvement with xi 0.01 over 4,096 package-sampled legal points for each adaptive proposal. Its fixed Matérn-5/2 kernel uses batch-size length scale 160 and category length scales 1. |
| `refit` | Verify earliest-trial tie-breaking among converged observations, then refit the saved winner on all 9,517 development digits using the shared fixed 16-epoch Part 1 protocol. |
| `diagnostics` | Replay the selected BO and predeclared slow `(1024, sigmoid)` trajectories, then continue each for 48 epochs from its stopping checkpoint. Predict at most 0.005 absolute F1 movement and at most 10% relative movement in the final eight-epoch mean loss. Independently train the GA winner on exactly the same BO stopping protocol. |
| `test` | Predict the official held-out test split once with the frozen model and compute the ten-class macro-F1. |
| `plots` | Generate progress, three-panel full-history GP posterior and training figures with their plotted CSV values. Compute the GA-versus-BO table from saved artifacts. |
| `report` | Generate the editable Markdown and PDFs. The combined report includes the original Part 1 pages and the new Part 2 pages. |
| `audit` | Verify trial selection, stopping traces, counts and updates, the official test F1 from the confusion matrix, plotted observations, PDF measurements, and allocation metadata. |

The first cap at 96 epochs extends the same fit up to 384 epochs. A hard-cap score is diagnostic and remains outside the GP and the final selection. The sampler recognizes all previously evaluated legal points, including unresolved ones. A duplicate is logged and replaced with one seeded uniform choice from the finite unseen set. `optimizer_journal.json` commits native package state, the pending proposal, and completed trials atomically. Re-run `search` in the same output directory after an interruption to restore the exact adaptive sequence. A partial model fit restarts with the same seeds and the journal counts each start. Full search selection only uses converged, committed outcomes.

## Saved evidence

- `pilot.json`, `initial_pilot.json` and `official.json` record pilot and frozen protocol evidence.
- `progress.jsonl`, `optimizer_journal.json` and `search.json` record proposals, duplicate attempts, unique fits, elapsed time, convergence traces and the selected pair.
- `validation_controls.json` contains mechanical checks and per-seed random-search comparisons, including each prefix's optimality gap. `continuation.json` contains the actual continuation trajectories and the matched-protocol GA re-evaluation.
- `comparison.json`, `refit.json`, `final_weights.pt`, `refit_epochs.jsonl` and `final_test.json` record the final comparison and held-out results.
- `figures/` contains all three Part 2 PNGs and their CSV data. The [final submission](../../report/MLDS_490_Assignment4.pdf) includes Part 2. The `report` stage generates standalone and combined drafts locally.
- `audit.json`, `scheduler/` and `logs/` document the compute node, execution environment, commands, and agreement of the saved artifacts. The audit reads the executed Part 2 commands directly from the shell logs. Early result metadata inherited the Part 1 helper's module name in its command field.
