"""Derive figures, comparative results, and the cross-artifact audit."""

import csv
from collections import Counter
from math import ceil, isclose
from shlex import split
from statistics import mean

from part1.ga import ACTIVATIONS
from part1.io import read_json, sha256, write_json
from part1.presentation import write_csv

from .__main__ import provenance
from .convergence import StopRule
from .driver import optimizer, parameters, winner


COLORS = {"relu": "#147d77", "sigmoid": "#8a4d96", "tanh": "#b25a2d"}
LABELS = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh"}


def comparison(args):
    ga = read_json(args.ga / "search.json")
    ga_refit = read_json(args.ga / "refit.json")
    ga_test = read_json(args.ga / "final_test.json")
    ga_selected = min(ga["history"][-1]["population"], key=lambda row: (-row["fitness"], row["id"]))
    assert ga_selected == ga["final_winner"] == ga_refit["selected"] == ga_test["selected"]
    assert sha256(args.ga / "refit.json") == ga_test["refit_sha256"]
    assert sha256(args.ga / "search.json") == ga_refit["search_sha256"]
    bo = read_json(args.output / "search.json")
    bo_refit = read_json(args.output / "refit.json")
    bo_test = read_json(args.output / "final_test.json")
    matched = read_json(args.output / "continuation.json")["matched_ga"]
    assert ga_test["source_sha256"] == bo_test["test_source_sha256"]
    assert ga_refit["protocol"] == bo_refit["protocol"] and ga_refit["training_size"] == bo_refit["training_size"]
    assert bo["split_sha256"] == sha256(args.ga / "split.json")
    ga_trials = [read_json(path)["candidate"] for path in (args.ga / "candidate_cache").glob("*.json")]
    assert len(ga_trials) == ga["history"][-1]["unique_evaluated"]
    ga_pair = [ga_selected["batch_size"], ga_selected["activation"]]
    assert ga_pair == matched["pair"]
    bo_selected = bo["winner"]
    result = {
        "ga": {"pair": ga_pair, "validation_macro_f1": ga_selected["fitness"],
               "validation_protocol": f"{ga['settings']['candidate']['epochs']} fixed epochs",
               "matched_validation_macro_f1": matched["score"], "matched_epochs": matched["epochs"],
               "matched_stop_reason": matched["stop_reason"], "matched_capped_macro_f1": matched["capped_score"],
               "test_macro_f1": ga_test["metrics"]["macro_f1"],
               "unique_model_fits": len(ga_trials), "search_updates": sum(row["updates"] for row in ga_trials),
               "winner_updates": next(row["updates"] for row in ga_trials
                                      if [row["batch_size"], row["activation"]] == ga_pair),
               "candidate_training_seconds": sum(row["seconds"] for row in ga_trials)},
        "bo": {"pair": bo_selected["pair"], "validation_macro_f1": bo_selected["score"],
               "validation_protocol": "Training-loss plateau", "matched_validation_macro_f1": bo_selected["score"],
               "matched_epochs": bo_selected["epochs"], "test_macro_f1": bo_test["metrics"]["macro_f1"],
               "unique_model_fits": len(bo["trials"]), "search_updates": sum(row["updates"] for row in bo["trials"]),
               "winner_updates": bo_selected["updates"],
               "candidate_training_and_evaluation_seconds": sum(row["seconds"] for row in bo["trials"])},
        "refit_protocol": bo_refit["protocol"], "split_sha256": bo["split_sha256"],
        "test_size": bo_test["metrics"]["size"], "test_source_sha256": bo_test["test_source_sha256"],
        "sources": {"ga_search": sha256(args.ga / "search.json"), "ga_test": sha256(args.ga / "final_test.json"),
                    "bo_search": sha256(args.output / "search.json"), "bo_test": sha256(args.output / "final_test.json")},
    }
    write_json(args.output / "comparison.json", result)
    return result


def plots(args, device):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    output = args.output
    search = read_json(output / "search.json")
    refit = read_json(output / "refit.json")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    trials = search["trials"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#172b3a", "legend.frameon": False})
    progress = [{"trial": row["trial"], "source": row["source"], "batch_size": row["pair"][0],
                 "activation": row["pair"][1], "epochs": row["epochs"], "updates": row["updates"],
                 "stop_reason": row["stop_reason"], "elapsed_seconds": row["seconds"],
                 "observed_macro_f1": row["score"], "capped_macro_f1": row["capped_score"],
                 "running_best": row["running_best"]} for row in trials]
    write_csv(figures / "progress.csv", progress)
    selected = search["winner"]
    fig, ax = plt.subplots(figsize=(7.3, 2.65), layout="constrained")
    ax.step([row["trial"] for row in progress], [row["running_best"] for row in progress], where="post",
            color="#172b3a", linewidth=1.5, label="Best converged score")
    for activation in ACTIVATIONS:
        values = [row for row in progress if row["activation"] == activation and row["observed_macro_f1"] is not None]
        ax.scatter([row["trial"] for row in values], [row["observed_macro_f1"] for row in values],
                   color=COLORS[activation], s=25, label=LABELS[activation], zorder=3)
    capped = [row for row in progress if row["capped_macro_f1"] is not None]
    if capped:
        ax.scatter([row["trial"] for row in capped], [row["capped_macro_f1"] for row in capped],
                   marker="x", color="#687277", label="Unresolved cap")
    ax.scatter(selected["trial"], selected["score"], marker="*", s=160, facecolor="none",
               edgecolor="#b25a2d", linewidth=1.45, zorder=5)
    ax.axvline(len(search["settings"]["initial"]) + .5, color="#6a7d91", linestyle=":", linewidth=1)
    ax.set(xlabel="Completed unique trial", ylabel="Validation macro-F1", xlim=(.5, len(trials) + .5),
           xticks=[1, *range(4, len(trials) + 1, 4), len(trials)])
    ax.grid(axis="y", alpha=.24)
    fig.legend(ncols=5, fontsize=8.5, loc="outside upper center")
    fig.savefig(figures / "progress.png", dpi=240)
    plt.close(fig)

    # fit_gp=True refits the package GP on every accepted observation, including the last.
    model = optimizer(search["settings"], search["package_state"])
    batch_sizes = list(range(16, 1025))
    pairs = [(batch, activation) for activation in ACTIVATIONS for batch in batch_sizes]
    mu, std = model.predict([parameters(pair) for pair in pairs], return_std=True, fit_gp=True)
    assert len(model.space) == len(search["registered"])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    observations = {tuple(row["pair"]): row for row in trials}
    predictions = [{"batch_size": pair[0], "activation": pair[1], "mean": float(m), "standard_deviation": float(s),
                    "lower_mean_minus_sd": float(m - s), "upper_mean_plus_sd": float(m + s),
                    "observed_macro_f1": observations.get(pair, {}).get("score"),
                    "capped_macro_f1": observations.get(pair, {}).get("capped_score"),
                    "selected": list(pair) == selected["pair"]} for pair, m, s in zip(pairs, mu, std)]
    write_csv(figures / "surrogate.csv", predictions)
    fig, axes = plt.subplots(1, 3, figsize=(8.15, 3.15), sharey=True, layout="constrained")
    observed_by_activation = {}
    for ax, activation in zip(axes, ACTIVATIONS):
        color = COLORS[activation]
        panel = [row for row in predictions if row["activation"] == activation]
        observed = [row for row in panel if row["observed_macro_f1"] is not None]
        observed_by_activation[activation] = {"count": len(observed),
                                              "min_observed_sd": min((row["standard_deviation"] for row in observed), default=None),
                                              "max_grid_sd": max(row["standard_deviation"] for row in panel),
                                              "largest_sd_batch": max(panel, key=lambda row: row["standard_deviation"])["batch_size"]}
        ax.fill_between(batch_sizes, [row["lower_mean_minus_sd"] for row in panel],
                        [row["upper_mean_plus_sd"] for row in panel], color=color, alpha=.20)
        ax.plot(batch_sizes, [row["mean"] for row in panel], color=color, linewidth=1.65)
        ax.scatter([row["batch_size"] for row in observed], [row["observed_macro_f1"] for row in observed],
                   color="#233949", edgecolor="white", linewidth=.55, s=22, zorder=4)
        unresolved = [row for row in panel if row["capped_macro_f1"] is not None]
        if unresolved:
            ax.scatter([row["batch_size"] for row in unresolved], [row["capped_macro_f1"] for row in unresolved],
                       color="#5b6570", marker="x", s=27)
        if selected["pair"][1] == activation:
            ax.scatter(selected["pair"][0], selected["score"], marker="*", color="#dc6d24", s=120,
                       edgecolor="#824418", linewidth=.7, zorder=5)
        ax.set(title=LABELS[activation], xlim=(-12, 1052), xticks=[16, 256, 512, 768, 1024])
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Validation macro-F1")
    fig.supxlabel("Batch size")
    handles = [Line2D([], [], color="#456e78", label="GP mean"),
               Patch(facecolor="#456e78", alpha=.20, label="±1 posterior SD (model uncertainty)"),
               Line2D([], [], marker="o", color="#233949", linestyle="none", label="Observed"),
               Line2D([], [], marker="*", color="#dc6d24", linestyle="none", markersize=10, label="Selected")]
    if capped:
        handles.append(Line2D([], [], marker="x", color="#5b6570", linestyle="none", label="Unresolved cap"))
    fig.legend(handles=handles, loc="outside upper center", ncols=4, fontsize=9)
    fig.savefig(figures / "surrogate.png", dpi=240)
    plt.close(fig)

    write_csv(figures / "training.csv", refit["epochs"])
    fig, ax = plt.subplots(figsize=(7.3, 2.2), layout="constrained")
    ax.plot([row["epoch"] for row in refit["epochs"]], [row["training_macro_f1"] for row in refit["epochs"]],
            "o-", color="#147d77", markersize=4)
    ax.set(xlabel="Refit epoch", ylabel="Training macro-F1", xticks=[1, *range(2, len(refit["epochs"]) + 1, 2)])
    ax.grid(axis="y", alpha=.24)
    fig.savefig(figures / "training.png", dpi=240)
    plt.close(fig)
    write_json(figures / "provenance.json", {"execution": provenance(device), "registered": len(model.space),
               "observed_by_activation": observed_by_activation, "plotting_grid": len(predictions),
               "search_sha256": sha256(output / "search.json"), "refit_sha256": sha256(output / "refit.json")})
    comparison(args)


def report(args, device):
    from .report import build

    build(args, device)


def executed_commands(output):
    commands = {}
    for path in sorted((output / "logs").glob("*.log")):
        allocation = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("Nomad allocation "):
                allocation = line.split()[-1]
            elif line.startswith("+ ") and " -u -m part2 " in line:
                command = line[2:]
                command_tokens = split(command)
                index = command_tokens.index("-m")
                stage = command_tokens[index + 2]
                commands[allocation, stage] = command
    return commands


def audit(args, device):
    import json
    from PIL import Image
    import pymupdf

    output = args.output
    search = read_json(output / "search.json")
    config = read_json(output / "official.json")
    pilot = read_json(output / "pilot.json")
    controls = read_json(output / "validation_controls.json")
    diagnostic = read_json(output / "continuation.json")
    refit = read_json(output / "refit.json")
    test = read_json(output / "final_test.json")
    comparison = read_json(output / "comparison.json")
    plots_meta = read_json(output / "figures" / "provenance.json")
    report_meta = read_json(output / "report" / "provenance.json")
    trials = search["trials"]
    assert len(trials) == config["config"]["search"]["budget"] == len({tuple(row["pair"]) for row in trials})
    assert [row["trial"] for row in trials] == list(range(1, len(trials) + 1))
    assert search["winner"] == refit["selected"] == test["selected"] == winner(trials)
    assert search["registered"] == [{"pair": row["pair"], "score": row["score"]} for row in trials if row["converged"]]
    assert len(search["package_state"]["target"]) == plots_meta["registered"] == len(search["registered"])
    assert {event["before_trial"] for event in search["duplicate_proposals"]} == {
        row["trial"] for row in trials if row["source"] == "duplicate_fallback"}
    assert search["split_sha256"] == config["split_sha256"] == sha256(args.ga / "split.json")
    assert sha256(output / "refit.json") == test["refit_sha256"]
    assert sha256(output / "search.json") == refit["search_sha256"] == diagnostic["search_sha256"]
    assert sha256(output / "final_weights.pt") == refit["checkpoint_sha256"] == test["checkpoint_sha256"]
    assert pilot["execution"]["bayesian-optimization"] == config["config"]["package_version"]
    assert config["pilot_sha256"] == sha256(output / "pilot.json")
    fitting_size = sum(read_json(args.ga / "split.json")["fitting_counts"])
    rule = StopRule(**config["config"]["stopping"])
    for index, row in enumerate(trials, 1):
        best = winner(trials[:index])
        assert row["running_best"] == (best["score"] if best else None)
        assert row["epochs"] == len(row["epoch_log"]) <= config["config"]["stopping"]["hard_cap"]
        assert row["updates"] == row["epochs"] * ceil(fitting_size / row["pair"][0])
        assert row["converged"] == (row["stop_reason"] == "plateau")
        previous, losses = 0, []
        for record in row["epoch_log"]:
            losses.append(record["mean_loss"])
            window, previous = rule.observe(losses, previous)
            assert window == record["window"] and previous == record["plateau_streak"]
            assert previous < rule.patience or record["epoch"] == row["epochs"]
        assert row["converged"] == (previous >= rule.patience)
        assert row["converged"] or row["epochs"] == rule.hard_cap
    selected = search["winner"]
    assert refit["protocol"] == read_json(args.ga / "refit.json")["protocol"]
    for row in refit["epochs"]:
        assert row["updates"] == row["epoch"] * ceil(refit["training_size"] / selected["pair"][0])
    matrix = test["metrics"]["confusion_matrix"]
    assert sum(map(sum, matrix)) == test["metrics"]["size"]
    denominators = [sum(matrix[i]) + sum(row[i] for row in matrix) for i in range(10)]
    score = mean(2 * matrix[i][i] / count if count else 0 for i, count in enumerate(denominators))
    assert isclose(score, test["metrics"]["macro_f1"], abs_tol=1e-14)
    assert comparison["bo"]["test_macro_f1"] == test["metrics"]["macro_f1"]
    assert comparison["ga"]["test_macro_f1"] == read_json(args.ga / "final_test.json")["metrics"]["macro_f1"]
    assert controls["edge"]["resume"]["same_trials_and_winner"] and not controls["real_cap_trial"]["converged"]
    assert diagnostic["selected_bo"]["score"] == selected["score"]
    with (output / "progress.jsonl").open(encoding="utf-8") as stream:
        assert [json.loads(line)["trial"] for line in stream] == list(range(1, len(trials) + 1))
    with (output / "figures" / "surrogate.csv").open(encoding="utf-8", newline="") as stream:
        grid = list(csv.DictReader(stream))
    assert len(grid) == 3027 and Counter(row["activation"] for row in grid) == dict.fromkeys(ACTIVATIONS, 1009)
    assert {int(row["batch_size"]) for row in grid} == set(range(16, 1025))
    assert sum(row["selected"] == "True" for row in grid) == 1
    assert {(int(row["batch_size"]), row["activation"]): float(row["observed_macro_f1"]) for row in grid
            if row["observed_macro_f1"]} == {tuple(row["pair"]): row["score"] for row in search["registered"]}
    dimensions = {}
    for name in ("progress", "surrogate", "training"):
        with Image.open(output / "figures" / f"{name}.png") as image:
            image.load()
            assert min(image.size) >= 400
            dimensions[name] = list(image.size)

    path = output / "report" / "assignment4.pdf"
    with pymupdf.open(path) as pdf, pymupdf.open(args.ga / "report" / "part1.pdf") as ga_pdf:
        pages = len(pdf)
        assert len(ga_pdf) < pages <= 10
        assert all((page.rect.width, page.rect.height) == (612, 792) for page in pdf)
        assert all(pdf[i].get_text() == page.get_text() for i, page in enumerate(ga_pdf))
        new_pages = [pdf[i] for i in range(len(ga_pdf), pages)]
        images = [info for page in new_pages for info in page.get_image_info()]
        assert len(images) == 3
        for info in images:
            x0, y0, x1, y1 = info["bbox"]
            assert 72 <= x0 < x1 <= 540 and 72 <= y0 < y1 <= 720
            assert isclose((x1 - x0) / (y1 - y0), info["width"] / info["height"], rel_tol=1e-5)
        text = " ".join(" ".join(page.get_text().split()) for page in new_pages)
    for method in ("bo", "ga"):
        for key in ("test_macro_f1", "validation_macro_f1", "matched_validation_macro_f1"):
            value = comparison[method][key]
            assert value is None or f"{value:.6f}" in text
    assert sha256(path) == report_meta["combined_pdf_sha256"]
    allocations = {}
    for meta in (output / "scheduler").glob("*.alloc.json"):
        allocation = read_json(meta)
        assert allocation["NodeName"] == "mlds-deepdish5" and allocation["ClientStatus"] == "complete"
        allocations[allocation["ID"]] = allocation["NodeName"]
    for source in (pilot, controls, search, config, diagnostic, refit, test):
        assert source["execution"]["allocation"] in allocations
    assert report_meta["execution"]["allocation"] == plots_meta["execution"]["allocation"]
    commands = executed_commands(output)
    stages = {"pilot": pilot, "controls": controls, "search": search, "freeze": config,
              "diagnostics": diagnostic, "refit": refit, "test": test, "plots": plots_meta, "report": report_meta}
    command_evidence = {stage: commands[artifact["execution"]["allocation"], stage] for stage, artifact in stages.items()}
    write_json(output / "audit.json", {"status": "passed", "execution": provenance(device), "pages": pages,
               "winner": selected, "test_macro_f1": score, "figure_pixels": dimensions,
               "prior_verified_allocations": allocations, "ga_artifact_hashes": comparison["sources"],
               "verified_stage_commands": command_evidence})
