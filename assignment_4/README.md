# MLDS 490 Assignment 4 · Part 1

[Part 2 Bayesian optimization and combined report instructions](part2/README.md)

`part1/` contains the two-gene genetic algorithm, the digit-data loader and MLP, the quantitative controls, and the plot and report builders. `config/` records the settings used to reproduce them. `results/` contains the deepdish5 evidence.

## Inputs and environment

Use the instructor-distributed `../Assignment3-data/` files designated for this run. The loader pools the original federated training clients and retains digit IDs 0–9. The separate test stage retains those same IDs from the original aggregate test array. The original `.npy` files are read-only. The CLI also accepts four flat digit arrays named `train_X.npy`, `train_y.npy`, `test_X.npy`, and `test_y.npy` in `--data`.

The source handout and Week 11 GA slides are in the workspace's `../references/`. The report follows roulette selection, the single cut in a two-gene chromosome, and the age-based replacement illustrated on slide 22.

The completed release used Nomad, Docker `debian:trixie-slim`, the cluster's `/opt/tljh/user/bin/python`, NumPy, PyTorch, Matplotlib and Pillow. The pipeline uses two PyTorch threads. PDF output also requires ReportLab and PyMuPDF. An isolated installation on deepdish5 is sufficient for those packages:

```bash
/opt/tljh/user/bin/python -m pip install --target results/deps reportlab pymupdf
```

Exact versions and commands for the measured run are recorded in the result JSONs and stage logs. The job files pin the node with `${node.unique.name}` set to `mlds-deepdish5`. The GPU job takes one Nomad device through the NVIDIA runtime. The two GPU plans in this run reported `devices: no devices match request`, so all work ran in CPU allocations on the same node.

## Reproduce through Nomad on deepdish5

Deploy `part1/`, `config/` and `cluster/` to a fresh release directory. Run below from that release. Choose a fresh suffix for job IDs when reproducing. `training_source` and `test_source` refer to the instructor files on the cluster.

```bash
mkdir -p input results
cp "$training_source" input/train_data.npy
bash cluster/submit.sh a4-ga-controls-run cpu controls input results
bash cluster/submit.sh a4-ga-pilot-run cpu pilot input results
```

Capture the completed allocation for each named job before starting the dependent stage. The pilot runs `inspect` and `pilot`, in that order. It creates the shared split and fits the pixel transform on the fitting examples. `official` freezes the configuration, runs the label control, executes the full GA and refits the selected configuration.

```bash
bash cluster/capture.sh a4-ga-controls-run results
bash cluster/capture.sh a4-ga-pilot-run results
bash cluster/submit.sh a4-ga-official-run cpu official input results
```

After that job completes, stage the held-out file and evaluate the fixed checkpoint. Staging the test file at this point keeps it out of every earlier allocation. An existing `final_test.json` causes a repeated `test` command to return the previously completed result.

```bash
bash cluster/capture.sh a4-ga-official-run results
cp "$test_source" input/test_data.npy
bash cluster/submit.sh a4-ga-test-run cpu test input results
```

After test completes, collect its metadata, then launch the build. After the build completes, capture its allocation as well.

```bash
bash cluster/capture.sh a4-ga-test-run results
bash cluster/submit.sh a4-ga-report-run cpu presentation input results
```

```bash
bash cluster/capture.sh a4-ga-report-run results
```

For GPU placement, use `PLAN_ONLY=1 bash cluster/submit.sh <job> cuda pilot input results` to inspect the scheduler response. When placement succeeds, use `cuda` for the pilot, official run, and test, and `cpu` for controls and presentation. Keep separate output directories for different official training runs, since a frozen protocol checks the split and device. A completed candidate cache may be reused by the same search after interruption. The seed regenerates the same genealogy and generation logs, while each cached fitness is checked against its data, protocol, code and runtime signature.

## Reproduce individual stages within the deepdish5 allocation

Add `--data input` in the deployed release, or use the default `../Assignment3-data` from the original workspace structure. Supply `--output results` to select the shared output directory and `--device cuda` for training in a GPU allocation. The default device is CPU.

| Command | Output and prediction |
| --- | --- |
| `python -m part1 inspect` | Training-only source hashes, shapes, types, ranges, class counts and one stratified 80/20 split with seed 490. |
| `python -m part1 controls` | 60,000 roulette draws per arm, deterministic age and crossover cases, endpoint and duplicate controls, a paired known-optimum study, and the constant-predictor F1 and remainder checks. Settings and thresholds are in `config/validation.json`. |
| `python -m part1 pilot` | Two epochs each for `(16,relu)`, `(128,sigmoid)` and `(1024,tanh)`. Record update counts, throughput and memory. |
| `python -m part1 freeze` | Match the pilot and the split, then record `config/official_proposed.json` as the official protocol if the worst observed pilot per-epoch time projects to at most 30 minutes for the whole search. |
| `python -m part1 labels` | Fit `(64,relu)` with true or seeded-permuted labels and matching eight-epoch budgets. Predict a validation macro-F1 decrease of at least 0.15. |
| `python -m part1 search` | At seed 49001, evolve 12 members for 12 generations with four offspring per generation. Train fresh candidates for eight epochs at initialization seed 49004 and shuffle seed 49005. |
| `python -m part1 refit` | Take the highest-fitness individual in the final population, break ties by earliest ID, initialize afresh, and train on the combined development set for 16 epochs. |
| `python -m part1 test` | Evaluate the frozen weights once on the held-out digit subset after validating the checkpoint and search hashes. |
| `python -m part1 plots` | Generate all three PNG figures and their CSV data. |
| `python -m part1 report` | Generate the English Markdown, Letter PDF and PDF page renders from the saved results. |
| `python -m part1 audit` | Check genealogy, eviction order, final selection, update counts, stored metrics, plots, report and completed allocation metadata. |

The optimum control starts without tanh and compares the same 48 offspring attempts per seed with both mutation probabilities enabled or both set to zero. It predicts no tanh recovery without mutation, recovery on at least 10 of 12 seeds with mutation, smaller gaps and more evaluated configurations. `results/validation_controls.json` records the measured outcomes and per-seed results. `results/initial_pilot/` preserves the preliminary raw-pixel smoke. The complete search uses the matched pilot with the fitting-only polarity rule.

## Results and evidence

- `results/split.json` and `inspection.json` record the development inputs, fitting-only pixel transform and realized split.
- `results/pilot_cpu.json` and `official.json` record the corrected pilot and the frozen official settings.
- `results/validation_controls.json` and `validation_labels.json` contain the quantitative controls.
- `results/search.json` and `generations.jsonl` record every population, lineage, replacement and fitness statistic. `candidate_cache/` holds unique evaluations, epoch losses and optimizer update counts.
- `results/refit.json`, `refit_epochs.jsonl`, `final_weights.pt` and `final_test.json` contain the final training and test results.
- `results/figures/` contains the population, training and coverage plots and their plotted values.
- The [final submission](../report/MLDS_490_Assignment4.pdf) includes Part 1. The `report` stage generates a standalone Part 1 report locally.
- `results/audit.json`, `logs/` and `scheduler/` contain the consistency checks and run provenance. Nomad allocation metadata maps the containers' recorded allocation IDs to the actual node name.
