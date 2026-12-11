"""Predeclared controls using the production GA, metric and training routines."""

from collections import Counter
from random import Random
from statistics import mean

from .ga import (ACTIVATIONS, MAX_BATCH, MIN_BATCH, Individual, crossover, draw_parents,
                 random_population, random_reset, replace_oldest, roulette_probabilities, search, winner)


class ResetDraws:
    """Force legal boundary draws through the production mutation operator."""

    def __init__(self, upper):
        self.upper = upper

    def random(self):
        return 0.0

    def randint(self, lower, upper):
        return upper if self.upper else lower

    def choice(self, items):
        return items[-1]


def algorithm_controls(config):
    draws = config["parent_draws"]
    tolerance = config["probability_tolerance"]
    roulette = []
    for offset, scores in enumerate(((0, .25, .75), (0, 0, 0), (.5, .5, .5))):
        seed = config["roulette_seed"] + offset
        members = [Individual(i, 64, "relu", score, 0) for i, score in enumerate(scores)]
        pairs = draw_parents(Random(seed), members, draws // 2)
        counts = Counter(item.id for pair in pairs for item in pair)
        empirical = [counts[i] / draws for i in range(3)]
        theoretical = [0, .25, .75] if offset == 0 else [1 / 3] * 3
        assert roulette_probabilities(list(scores)) == theoretical
        error = max(abs(a - b) for a, b in zip(empirical, theoretical))
        roulette.append({"scores": scores, "seed": seed, "counts": [counts[i] for i in range(3)],
                         "empirical": empirical, "theoretical": theoretical, "max_error": error,
                         "identical_parent_pairs": sum(left.id == right.id for left, right in pairs),
                         "matched": error <= tolerance and (offset != 0 or counts[0] == 0)})
    left, right = (16, "relu"), (1024, "sigmoid")
    crossed = crossover(left, right)
    expected_crossed = ((16, "sigmoid"), (1024, "relu"))
    resets = [random_reset((128, "relu"), ResetDraws(upper), 1, 1) for upper in (False, True)]
    incumbents = [Individual(i, 64, "relu", score, birth)
                  for i, (score, birth) in enumerate(((.99, 0), (.35, 0), (.75, 0), (.75, 1)))]
    children = [Individual(i, 64, "relu", score, 2, (0, 0)) for i, score in enumerate((.2, .3), 4)]
    final, evicted = replace_oldest(incumbents, children)
    observed = {"evicted": evicted, "survivors": [item.id for item in final],
                "ages": [2 - item.birth for item in final], "final_winner": winner(final).id,
                "history_winner": winner(incumbents + children).id}
    expected = {"evicted": [0, 1], "survivors": [2, 3, 4, 5], "ages": [2, 1, 0, 0],
                "final_winner": 2, "history_winner": 0}
    calls = []

    def constant(genes):
        calls.append(genes)
        return .5

    duplicate = search(constant, seed=2204, population_size=4, offspring=2, generations=1,
                       batch_mutation=0, activation_mutation=0, initial=[(64, "relu")] * 4)
    end = duplicate["history"][-1]
    return {
        "roulette": roulette, "draws": draws, "tolerance": tolerance,
        "age": {"expected": expected, "observed": observed, "matched": expected == observed,
                "incumbents": [item.record(1) for item in incumbents],
                "offspring": [item.record(2) for item in children]},
        "crossover": {"parents": [left, right], "observed": crossed, "expected": expected_crossed,
                      "identical_parent_observed": crossover(left, left), "matched": crossed == expected_crossed},
        "forced_resets": {"observed": resets, "expected": [(16, "tanh"), (1024, "tanh")],
                          "matched": resets == [(16, "tanh"), (1024, "tanh")]},
        "duplicates": {"seed": 2204, "fitness_calls": len(calls), "population": end["population"],
                       "mean": end["mean_fitness"], "max": end["max_fitness"],
                       "matched": ([item["id"] for item in end["population"]] == [2, 3, 4, 5]
                                   and end["mean_fitness"] == end["max_fitness"] == .5 and len(calls) == 1)},
    }


def known_optimum(config):
    def objective(genes):
        batch, activation = genes
        return {"relu": .60, "sigmoid": .70, "tanh": 1.0}[activation] - abs(batch - 317) / 2048

    space = [(batch, activation) for batch in range(MIN_BATCH, MAX_BATCH + 1) for activation in ACTIVATIONS]
    optimum = max(space, key=objective)
    optimum_score = objective(optimum)
    settings = config["objective_ga"]
    rows = []
    for seed in config["objective_seeds"]:
        initial = random_population(Random(seed + 10000), settings["population_size"], ("relu", "sigmoid"))
        for enabled in (False, True):
            arm = settings if enabled else {**settings, "batch_mutation": 0, "activation_mutation": 0}
            result = search(objective, seed=seed, initial=initial, **arm)
            final, best = result["final_winner"], result["historical_best"]
            members = result["individuals"]
            rows.append({"seed": seed, "initial_seed": seed + 10000, "initial": initial,
                         "mutation": enabled, "offspring_attempts": len(members) - len(initial),
                         "recovered": any(item["activation"] == optimum[1] for item in members),
                         "final_has_activation": any(item["activation"] == optimum[1]
                                                     for item in result["history"][-1]["population"]),
                         "final_gap": optimum_score - final["fitness"], "best_gap": optimum_score - best["fitness"],
                         "final_winner": final, "historical_best": best,
                         "unique_evaluated": result["history"][-1]["unique_evaluated"]})
    summary = {}
    for enabled in (False, True):
        arm = [row for row in rows if row["mutation"] == enabled]
        summary["enabled" if enabled else "disabled"] = {
            "recovered": sum(row["recovered"] for row in arm),
            "final_has_activation": sum(row["final_has_activation"] for row in arm),
            "mean_final_gap": mean(row["final_gap"] for row in arm),
            "mean_best_gap": mean(row["best_gap"] for row in arm),
            "mean_unique_evaluated": mean(row["unique_evaluated"] for row in arm),
            "exact_final": sum(row["final_gap"] == 0 for row in arm),
            "exact_visited": sum(row["best_gap"] == 0 for row in arm),
        }
    return {"optimum": optimum, "optimum_fitness": optimum_score, "enumerated": len(space),
            "settings": settings, "rows": rows, "summary": summary,
            "matched": (summary["disabled"]["recovered"] == 0
                        and summary["enabled"]["recovered"] >= config["expected_activation_recovery_min_seeds"]
                        and summary["enabled"]["mean_best_gap"] < summary["disabled"]["mean_best_gap"]
                        and summary["enabled"]["mean_final_gap"] < summary["disabled"]["mean_final_gap"]
                        and summary["enabled"]["mean_unique_evaluated"]
                        > summary["disabled"]["mean_unique_evaluated"])}


def metric_control():
    import numpy as np
    import torch
    from .model import batches, metrics_from_predictions

    labels = np.array([0] * 8 + [1] + [2])
    result = metrics_from_predictions(labels, np.zeros(10, dtype=int))
    expected = (16 / 18) / 10
    partial = [len(batch) for batch in batches(torch.arange(35), 16)]
    return {"constant_macro_f1": result["macro_f1"], "expected": expected,
            "per_class": result["per_class_f1"], "class_counts": [8, 1, 1] + [0] * 7,
            "partial_batches": partial, "matched": (abs(result["macro_f1"] - expected) < 1e-12
                                                   and result["per_class_f1"][1:] == [0] * 9
                                                   and partial == [16, 16, 3])}
