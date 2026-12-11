"""Known-objective controls and deterministic continuation on the official split."""

from math import exp
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from bayes_opt import BayesianOptimization

from part1.io import read_json, sha256, write_json
from part1.model import Protocol

from .__main__ import dev_data, frozen_settings, ga_settings, provenance
from .convergence import StopRule, fit
from .driver import SPACE, optimize, parameters


def deterministic(genes):
    batch, activation = genes
    center, width, bonus = {"relu": (700, 180, 0), "sigmoid": (180, 130, .06),
                            "tanh": (317, 140, .12)}[activation]
    return .60 + bonus + .28 * exp(-((batch - center) / width) ** 2)


def cheap_result(score):
    return {"score": score, "converged": score is not None, "epochs": 0, "updates": 0}


def objective_control(settings, seeds):
    optimum = max(SPACE, key=deterministic)
    optimum_score = deterministic(optimum)
    runs = []
    for seed in seeds:
        bo = optimize({**settings, "seed": seed}, lambda pair: cheap_result(deterministic(pair)))
        random_pairs = Random(seed).sample(SPACE, settings["budget"])
        rows = [("bo", [(tuple(row["pair"]), row["score"]) for row in bo["trials"]]),
                ("random", [(pair, deterministic(pair)) for pair in random_pairs])]
        for method, scores in rows:
            best = max(scores, key=lambda item: item[1])
            gap = []
            running = float("-inf")
            for pair, score in scores:
                running = max(running, score)
                gap.append(optimum_score - running)
            runs.append({"seed": seed, "method": method, "evaluations": scores, "best": best,
                         "gaps": gap, "chose_activation": best[0][1] == optimum[1],
                         "visited_activation": any(pair[1] == optimum[1] for pair, _ in scores),
                         "exact_pair": best[0] == optimum,
                         "duplicate_proposals": len(bo["duplicate_proposals"]) if method == "bo" else 0})
        print(f"Synthetic seed {seed}: BO gap {runs[-2]['gaps'][-1]:.6f}, random gap {runs[-1]['gaps'][-1]:.6f}",
              flush=True)
    summary = {}
    for method in ("bo", "random"):
        arm = [row for row in runs if row["method"] == method]
        summary[method] = {"mean_gaps": [mean(prefix) for prefix in zip(*(row["gaps"] for row in arm))],
                           "chose_activation": sum(row["chose_activation"] for row in arm),
                           "visited_activation": sum(row["visited_activation"] for row in arm),
                           "exact_pair": sum(row["exact_pair"] for row in arm)}
    return {"space_size": len(SPACE), "optimum": optimum, "optimum_score": optimum_score, "seeds": seeds,
            "unique_budget": settings["budget"], "runs": runs, "summary": summary,
            "prediction": "BO will have a lower mean final gap and select tanh at least as often as uniform random search.",
            "matched": (summary["bo"]["mean_gaps"][-1] < summary["random"]["mean_gaps"][-1]
                        and summary["bo"]["chose_activation"] >= summary["random"]["chose_activation"])}


def edge_controls(settings):
    initial = [[16, "relu"], [1024, "sigmoid"], [16, "tanh"]]
    fixture = {**settings, "budget": 4, "initial": initial}
    calls = []

    def tied(genes):
        calls.append(genes)
        return cheap_result(None if genes == (16, "tanh") else .5)

    with patch.object(BayesianOptimization, "suggest", return_value=parameters(initial[0])):
        result = optimize(fixture, tied)
    assert len(set(calls)) == 4 and len(result["registered"]) == 3
    assert result["trials"][3]["source"] == "duplicate_fallback"
    assert result["duplicate_proposals"] == [{"before_trial": 4, "rejected_pair": initial[0]}]
    assert result["winner"]["trial"] == 1 and result["winner"]["score"] == .5
    assert all(row["pair"] != initial[2] for row in result["registered"])

    resume_fixture = {**settings, "budget": 8, "seed": 808}
    baseline = optimize(resume_fixture, lambda pair: cheap_result(deterministic(pair)))
    completed = len(resume_fixture["initial"])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "journal.json"
        prior_calls = []

        def interrupt(pair):
            if len(prior_calls) == completed:
                raise InterruptedError("Controlled interruption on first adaptive proposal")
            prior_calls.append(pair)
            return cheap_result(deterministic(pair))

        try:
            optimize(resume_fixture, interrupt, journal=path)
        except InterruptedError:
            saved = read_json(path)
        resumed = optimize(resume_fixture, lambda pair: cheap_result(deterministic(pair)), journal=path)
    assert len(saved["trials"]) == completed and saved["pending"]["trial"] == completed + 1
    assert resumed["registered"] == baseline["registered"] and resumed["winner"] == baseline["winner"]
    assert resumed["trials"][completed]["fit_starts"] == 2
    return {"forced_duplicate": result["duplicate_proposals"][0], "fallback_pair": result["trials"][-1]["pair"],
            "objective_calls": len(calls), "pairs": calls, "tie_winner": result["winner"],
            "unresolved_excluded_pair": initial[2], "register_count": len(result["registered"]),
            "resume": {"committed_before_interrupt": completed, "interrupted_trial": completed + 1,
                       "replayed_pair": saved["pending"]["pair"], "same_trials_and_winner": True,
                       "starts_for_replayed_trial": resumed["trials"][completed]["fit_starts"]}}


def controls(args, config, device):
    settings = config["search"]
    edge = edge_controls(settings)
    ga = ga_settings(args)
    fitting, validation, _ = dev_data(args, ga, device)
    cap = StopRule(minimum_epochs=4, window=2, relative_tolerance=1e-9, patience=2, initial_cap=4, hard_cap=6)
    protocol = Protocol(**ga["settings"]["candidate"])
    forced = fit((1024, "sigmoid"), fitting, validation, protocol, device, cap)
    assert not forced["converged"] and forced["epochs"] == 6 and forced["score"] is None
    assert forced["initial_cap_event"]["epoch"] == 4
    objective = objective_control(settings, config["validation"]["objective_seeds"])
    write_json(args.output / "validation_controls.json", {"edge": edge, "real_cap_rule": cap.__dict__,
               "real_cap_pair": [1024, "sigmoid"], "real_cap_trial": forced, "objective": objective,
               "settings": settings, "execution": provenance(device)})


def diagnostics(args, device):
    frozen, ga = frozen_settings(args, device)
    path = args.output / "search.json"
    search = read_json(path)
    fitting, validation, _ = dev_data(args, ga, device)
    protocol = Protocol(**frozen["training"])
    rule = StopRule(**frozen["config"]["stopping"])
    settings = frozen["config"]["validation"]
    ga_search = read_json(args.ga / "search.json")
    ga_refit = read_json(args.ga / "refit.json")
    ga_winner = min(ga_search["history"][-1]["population"], key=lambda row: (-row["fitness"], row["id"]))
    if ga_winner != ga_search["final_winner"] or ga_winner != ga_refit["selected"]:
        raise RuntimeError("Part 1 selection provenance did not verify")
    selected = search["winner"]
    results = {}
    cases = (("selected_bo", selected["pair"], settings["continuation_epochs"]),
             ("slow", settings["slow"], settings["continuation_epochs"]),
             ("matched_ga", [ga_winner["batch_size"], ga_winner["activation"]], 0))
    for role, genes, extra in cases:
        results[role] = {"pair": genes, **fit(tuple(genes), fitting, validation, protocol, device, rule, extra_epochs=extra)}
        print(f"{role}: {genes}, stop {results[role]['epochs']} epochs, F1 {results[role]['score']}", flush=True)
    for role in ("selected_bo", "slow"):
        trial = results[role]
        reference = next((row for row in search["trials"] if row["pair"] == trial["pair"]), None)
        if reference and any(reference[key] != trial[key] for key in ("epochs", "score", "epoch_log")):
            raise RuntimeError(f"Continuation replay differs from the official search for {role}")
        trial["replay_check"] = bool(reference)
        extra = trial["continuation"]
        trial["within_predeclared_tolerances"] = (
            trial["converged"] and abs(extra["macro_f1_change"]) <= settings["material_f1_change"]
            and abs(extra["relative_window_loss_change"]) <= settings["material_loss_relative_change"])
    write_json(args.output / "continuation.json", {**results, "settings": settings, "ga_selected": ga_winner,
               "search_sha256": sha256(path), "execution": provenance(device)})
