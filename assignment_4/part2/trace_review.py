"""Audit the saved official traces and exercise the numerical failure paths."""

import csv
import inspect
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from part1 import __main__ as ga_cli, model
from part1.errors import NonFiniteFit
from part1.io import read_json, sha256, write_json

from . import convergence
from .__main__ import dev_data
from .driver import SPACE, configuration, optimize, optimizer, parameters


def coverage(pairs):
    batches = [pair[0] for pair in pairs]
    return {"count": len(batches), "below64": sum(b < 64 for b in batches), "above256": sum(b > 256 for b in batches)}


def audit_ga(search):
    generations = []
    for snapshot in search["history"]:
        top = [row for row in snapshot["population"] if row["fitness"] == snapshot["max_fitness"]]
        winner = min(top, key=lambda row: row["id"])
        assert winner["id"] == snapshot["winner_id"]
        total = fsum(row["fitness"] for row in snapshot["population"])
        generations.append({"generation": snapshot["generation"], "top_fitness": winner["fitness"],
                            "top_probability": winner["fitness"] / total if total else 1 / len(snapshot["population"]),
                            "uniform_probability": 1 / len(snapshot["population"]),
                            "maximizers": [{"id": row["id"], "pair": [row["batch_size"], row["activation"]],
                                            "birth": row["birth"], "parents": row["parents"]} for row in top],
                            "evicted_ids": snapshot["evicted_ids"]})
    pairs = list(dict.fromkeys((row["batch_size"], row["activation"]) for row in search["individuals"]))
    initial = [(row["batch_size"], row["activation"]) for row in search["history"][0]["population"]]
    max_initial = generations[0]["top_fitness"]
    above = [row for row in search["individuals"] if row["fitness"] > max_initial]
    return {"generations": generations, "initial_coverage": coverage(initial), "unique_coverage": coverage(pairs),
            "exceeded_initial": above}


def audit_bo(args, bo):
    search = read_json(args.bo / "search.json")
    progress = [json.loads(line) for line in (args.bo / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    if [(r["trial"], r["pair"], r["score"], r["capped_score"]) for r in progress] != [
            (r["trial"], r["pair"], r["score"], r["capped_score"]) for r in search["trials"]]:
        raise ValueError("Official BO progress and full trace disagree")
    duplicates = {row["before_trial"]: row["rejected_pair"] for row in search["duplicate_proposals"]}
    trials = [{key: row[key] for key in ("trial", "pair", "source", "epochs", "updates", "score", "capped_score", "stop_reason")}
              for row in search["trials"]]
    model_gp = optimizer(bo["config"]["search"])
    source_types = model_gp.space.params_config
    implementations = {key: inspect.getsource(type(value).random_sample) for key, value in source_types.items()}
    replay = []
    for row in trials:
        if row["source"] != "initial":
            proposal = list(configuration(model_gp.suggest()))
            expected = duplicates.get(row["trial"], row["pair"])
            entry = {"trial": row["trial"], "logged_proposal": expected, "replayed_proposal": proposal,
                     "proposal_matches": proposal == expected}
            if not entry["proposal_matches"]:
                replay.append(entry)
                break
            m, sd = model_gp.predict([parameters(proposal)], return_std=True, fit_gp=False)
            ei = model_gp.acquisition_function.base_acq(np.atleast_1d(m), np.atleast_1d(sd))
            entry.update(posterior_mean=float(np.atleast_1d(m)[0]), posterior_sd=float(np.atleast_1d(sd)[0]),
                         acquisition=float(ei[0]))
            replay.append(entry)
        if row["score"] is not None:
            model_gp.register(params=parameters(row["pair"]), target=row["score"])
    return {"trials": trials, "replaced_duplicates": [
                {"before_trial": index, "rejected_pair": pair, "replacement": trials[index - 1]["pair"]}
                for index, pair in duplicates.items()],
            "capped_trials": [row for row in trials if row["stop_reason"] == "unresolved_at_hard_cap"],
            "anchor_coverage": coverage([row["pair"] for row in trials if row["source"] == "initial"]),
            "evaluated_coverage": coverage([row["pair"] for row in trials]),
            "post_anchor_coverage": coverage([row["pair"] for row in trials if row["source"] != "initial"]),
            "package_sampler_source": implementations, "acquisition_replay": replay,
            "progress_sha256": sha256(args.bo / "progress.jsonl")}


def failure_checks(args, ga, bo):
    fitting, validation, _ = dev_data(args, ga, args.device)
    # Real training code on fixed subsets of the saved fitting and validation tensors.
    fitting = tuple(array[:32] for array in fitting)
    validation = tuple(array[:64] for array in validation)
    protocol = model.Protocol(**ga["settings"]["candidate"])
    pair = (16, "relu")
    other = (64, "sigmoid")
    normal_network = model.network
    original_loss = model.nn.CrossEntropyLoss.forward

    def nan_loss(self, logits, labels):
        return original_loss(self, logits, labels) * float("nan")

    def inf_evaluation(activation, settings):
        net = normal_network(activation, settings)

        def inject(module, inputs, output):
            return output if module.training else model.torch.full_like(output, float("inf"))

        net.register_forward_hook(inject)
        return net

    rule = convergence.StopRule(minimum_epochs=2, window=1, relative_tolerance=0.9,
                                patience=1, initial_cap=2, hard_cap=3, absolute_tolerance=1.0)
    bo_settings = {**bo["config"]["search"], "initial": [list(pair), list(other)], "budget": 2}
    rows = []

    def checked_bo(genes):
        if genes == pair:
            return convergence.fit(genes, fitting, validation, protocol, args.device, rule)
        return {"score": 0.0, "converged": True, "capped_score": None, "stop_reason": "valid_zero_control",
                "epochs": 0, "updates": 0, "seconds": 0.0}

    for stage, bad in (("training_loss", "NaN"), ("evaluation_logits", "Inf"), ("objective_score", "NaN")):
        with TemporaryDirectory(dir=args.output) as directory:
            scratch = Path(directory)
            (scratch / "split.json").write_bytes((args.ga / "split.json").read_bytes())
            settings = {**ga["settings"], "ga": {**ga["settings"]["ga"], "population_size": 2,
                                                 "offspring": 2, "generations": 0}}
            write_json(scratch / "official.json", {**ga, "settings": settings})
            if stage == "training_loss":
                inject_ga = patch.object(model.nn.CrossEntropyLoss, "forward", nan_loss)
                inject_bo = patch.object(model.nn.CrossEntropyLoss, "forward", nan_loss)
                evaluate_bo = checked_bo
            elif stage == "evaluation_logits":
                inject_ga = patch.object(model, "network", inf_evaluation)
                inject_bo = patch.object(convergence, "network", inf_evaluation)
                evaluate_bo = checked_bo
            else:
                inject_ga = patch.object(ga_cli, "candidate", return_value={"validation": {"macro_f1": float("nan")}, "updates": 16})
                inject_bo = patch.object(convergence, "fit", return_value={"score": float("nan"), "epochs": 2, "updates": 4})
                evaluate_bo = checked_bo
            with inject_ga, patch.object(ga_cli, "development", return_value=(fitting, validation, None)), \
                    patch("part1.ga.random_population", return_value=[pair, other]):
                try:
                    ga_cli.run_search(SimpleNamespace(output=scratch), args.device)
                except NonFiniteFit as error:
                    assert error.stage == stage
                else:
                    raise AssertionError("GA accepted an injected non-finite fit")
            ga_event = json.loads((scratch / "fit_failures.jsonl").read_text(encoding="utf-8"))
            assert not (scratch / "search.json").exists()
            assert not list(scratch.glob("candidate_cache/*.json"))
            with inject_bo:
                run = optimize(bo_settings, evaluate_bo, journal=scratch / "journal.json", progress=scratch / "progress.jsonl")
            failure = run["trials"][0]
            assert failure["pair"] == list(pair) and failure["failure"]["stage"] == stage and failure["score"] is None
            assert run["winner"]["pair"] == list(other) and run["registered"] == [{"pair": list(other), "score": 0.0}]
            rows.append({"stage": stage, "injected_value": bad, "ga_failure": ga_event, "ga_selected": None,
                         "bo_failure": failure, "bo_registered": run["registered"], "bo_winner": run["winner"]})
    from part1.ga import search

    # A genuinely finite zero can occupy a slot and participate in normal selection.
    valid_zero = model.metrics_from_predictions(np.array([1]), np.array([0]))["macro_f1"]
    result = search(lambda genes: valid_zero if genes == pair else 0.25, seed=1, population_size=2,
                    offspring=2, generations=0, batch_mutation=0, activation_mutation=0, initial=[pair, other])
    assert len(result["individuals"]) == 2 and result["individuals"][0]["fitness"] == 0.0
    assert result["final_winner"]["batch_size"] == other[0]
    try:
        model.metrics_from_predictions(np.array([1]), np.array([np.inf]))
    except NonFiniteFit as exc:
        assert exc.stage == "predictions"
        predictions_check = exc.record()
    else:
        raise AssertionError("The evaluator accepted a non-finite prediction")
    return {"injected_pair": pair, "fitting_rows": len(fitting[1]), "validation_rows": len(validation[1]),
            "trials": rows, "ga_valid_zero_control": result, "prediction_array_check": predictions_check}


def figure(args, trials):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator

    directory = args.output / "figures"
    directory.mkdir(exist_ok=True)
    colors = {"relu": "#007a73", "sigmoid": "#974d9f", "tanh": "#bd542c"}
    markers = {"relu": "o", "sigmoid": "s", "tanh": "^"}
    names = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh"}
    fig, ax = plt.subplots(figsize=(7.6, 2.50), layout="constrained")
    ax.axvspan(0.5, 6.5, color="#e9edf0")
    ax.axhspan(512, 524, color="#007a73", alpha=0.11)
    data = []
    for row in trials:
        batch, activation = row["pair"]
        capped = row["stop_reason"] == "unresolved_at_hard_cap"
        ax.scatter(row["trial"], batch, s=39, marker="x" if capped else markers[activation], color=colors[activation],
                   linewidths=1.5 if capped else None, zorder=4)
        data.append({"trial": row["trial"], "batch_size": batch, "activation": activation, "at_hard_cap": capped,
                     "score": row["score"], "capped_score": row["capped_score"]})
    handles = [Line2D([], [], color=colors[key], marker=markers[key], linestyle="none", label=names[key]) for key in names]
    handles += [Line2D([], [], linestyle="none", marker="x", color=colors["relu"], label="ReLU at hard cap"),
                Line2D([], [], color="#e9edf0", linewidth=7, label="Initial design")]
    fig.legend(handles=handles, ncols=5, loc="outside upper center", fontsize=9, frameon=False, columnspacing=1.35)
    ax.set(xlim=(0.5, 22.5), ylim=(-25, 1080), xlabel="Attempted fit", ylabel="Batch size")
    ax.xaxis.set_major_locator(FixedLocator([1, 4, 6, 9, 12, 15, 18, 22]))
    ax.yaxis.set_major_locator(FixedLocator([16, 256, 512, 768, 1024]))
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "bo-trial-order.png", dpi=240)
    plt.close(fig)
    with (directory / "bo-trial-order.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def review(args, plan, ga, bo):
    ga_search = read_json(args.ga / "search.json")
    b = audit_bo(args, bo)
    figure(args, b["trials"])
    write_json(args.output / "trace_audit.json", {"execution": args.runtime,
               "ga": audit_ga(ga_search), "bo": b, "uniform_theoretical": coverage([(batch, "") for batch in range(16, 1025)]),
               "ga_search_sha256": sha256(args.ga / "search.json"), "bo_search_sha256": sha256(args.bo / "search.json")})
    write_json(args.output / "failure_checks.json", {"execution": args.runtime, **failure_checks(args, ga, bo)})
