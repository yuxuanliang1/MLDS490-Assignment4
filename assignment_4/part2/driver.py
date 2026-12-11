"""Package-backed mixed Bayesian optimization and a resumable trial journal."""

from math import isfinite
from random import Random
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import ExpectedImprovement
from sklearn.gaussian_process.kernels import Matern

from part1.errors import NonFiniteFit
from part1.ga import ACTIVATIONS, MAX_BATCH, MIN_BATCH, validate
from part1.io import read_json, write_json
from part1.__main__ import record_event


PBOUNDS = {"batch_size": (16, 1024, int), "activation": ("relu", "sigmoid", "tanh")}
SPACE = tuple((batch, activation) for batch in range(MIN_BATCH, MAX_BATCH + 1) for activation in ACTIVATIONS)


class SampledEI(ExpectedImprovement):
    """Use package EI and its legal mixed-space sampler with a fixed proposal budget."""

    def __init__(self, xi, samples):
        super().__init__(xi=xi)
        self.samples = samples

    def suggest(self, gp, target_space, n_random=10_000, n_smart=10, fit_gp=True, random_state=None):
        return super().suggest(gp, target_space, n_random=self.samples, n_smart=0,
                               fit_gp=fit_gp, random_state=random_state)


def parameters(genes):
    return {"batch_size": genes[0], "activation": genes[1]}


def configuration(params):
    batch = int(params["batch_size"])
    activation = str(params["activation"])
    if batch != params["batch_size"]:
        raise ValueError(f"Package proposed a noninteger batch size: {params}")
    validate((batch, activation))
    return batch, activation


def optimizer(settings, state=None):
    ei = SampledEI(settings["xi"], settings["acquisition_samples"])
    model = BayesianOptimization(f=None, pbounds=PBOUNDS, acquisition_function=ei,
                                 random_state=settings["seed"], verbose=0)
    model.set_gp_params(kernel=Matern(length_scale=tuple(settings["length_scales"]),
                                      length_scale_bounds="fixed", nu=2.5),
                        alpha=settings["diagonal_alpha"], normalize_y=True, optimizer=None,
                        n_restarts_optimizer=0)
    if state is not None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "package_state.json"
            write_json(path, state)
            model.load_state(path)
    return model


def package_state(model):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "package_state.json"
        model.save_state(path)
        return read_json(path)


def winner(trials):
    possible = [row for row in trials if row["score"] is not None]
    if not possible:
        return None
    best = min(possible, key=lambda row: (-row["score"], row["trial"]))
    return {key: best[key] for key in ("trial", "pair", "score", "epochs", "updates")}


def choose(model, settings, trials, duplicate_events):
    index = len(trials) + 1
    seen = {tuple(row["pair"]) for row in trials}
    initial = settings["initial"]
    if index <= len(initial):
        return tuple(initial[index - 1]), "initial"
    if len(model.space):
        pair = configuration(model.suggest())
        if pair not in seen:
            return pair, "expected_improvement"
        duplicate_events.append({"before_trial": index, "rejected_pair": list(pair)})
        source = "duplicate_fallback"
    else:
        source = "unseen_without_observations"
    unseen = [pair for pair in SPACE if pair not in seen]
    return Random(settings["seed"] + 100_000 + index).choice(unseen), source


def progress_row(row):
    keys = ("trial", "source", "pair", "epochs", "updates", "stop_reason", "seconds", "score", "capped_score",
            "running_best", "fit_starts", "proposal_seconds", "failure", "registered_at_cap")
    return {key: row[key] for key in keys if key in row}


def optimize(settings, evaluate, *, journal=None, signature=None, progress=None, register_capped=False):
    initial = list(map(tuple, settings["initial"]))
    if (len(set(initial)) != len(initial) or not len(initial) <= settings["budget"] <= len(SPACE)
            or any(pair not in SPACE for pair in initial)):
        raise ValueError("Initial points must be distinct, legal, and within the unique-evaluation budget")
    state = {"settings": settings, "signature": signature, "trials": [], "duplicates": [],
             "pending": None, "package_state": None}
    if journal is not None and journal.exists():
        state = read_json(journal)
        if state["settings"] != settings or state["signature"] != signature:
            raise RuntimeError("Existing optimizer journal belongs to a different protocol")
    model = optimizer(settings, state["package_state"])
    if progress is not None:
        progress.write_text("", encoding="utf-8")
        for row in state["trials"]:
            record_event(progress, progress_row(row))

    while len(state["trials"]) < settings["budget"]:
        if state["pending"] is None:
            started = perf_counter()
            pair, source = choose(model, settings, state["trials"], state["duplicates"])
            state["pending"] = {"pair": list(pair), "trial": len(state["trials"]) + 1, "source": source,
                                "fit_starts": 0, "proposal_seconds": perf_counter() - started}
            if journal is not None:
                state["package_state"] = package_state(model)
        pending = state["pending"]
        pending["fit_starts"] += 1
        if journal is not None:
            write_json(journal, state)
        if progress is not None:
            print(f"Start trial {pending['trial']:02d}: {pending['pair']} ({pending['source']})", flush=True)
        started = perf_counter()
        try:
            evidence = evaluate(tuple(pending["pair"]))
            score = evidence["score"]
            capped = evidence.get("capped_score")
            if any(value is not None and not isfinite(value) for value in (score, capped)):
                raise NonFiniteFit("objective_score", epoch=evidence.get("epochs"), updates=evidence.get("updates"))
        except NonFiniteFit as exc:
            score = None
            capped = None
            evidence = {"score": None, "capped_score": None, "converged": False,
                        "stop_reason": "failed_nonfinite", "epochs": exc.epoch, "updates": exc.updates,
                        "seconds": perf_counter() - started, "failure": exc.record()}
        if register_capped and score is None and capped is not None and evidence["stop_reason"] == "unresolved_at_hard_cap":
            evidence = {**evidence, "score": capped, "registered_at_cap": True}
            score = capped
        if score is not None:
            if not evidence["converged"] and not evidence.get("registered_at_cap"):
                raise ValueError("Only finite, converged outcomes can be registered")
            model.register(params=parameters(pending["pair"]), target=score)
        elif evidence["converged"]:
            raise ValueError("A converged evaluation must provide its score")
        row = {**pending, **evidence}
        state["trials"].append(row)
        best = winner(state["trials"])
        row["running_best"] = best["score"] if best else None
        state["pending"] = None
        if journal is not None:
            state["package_state"] = package_state(model)
            write_json(journal, state)
        if progress is not None:
            if pending["source"] == "duplicate_fallback":
                print(f"Duplicate skipped: {state['duplicates'][-1]['rejected_pair']}", flush=True)
            record_event(progress, progress_row(row))

    registered = [{"pair": list(configuration(row["params"])), "score": float(row["target"])} for row in model.res]
    return {"trials": state["trials"], "duplicate_proposals": state["duplicates"],
            "winner": winner(state["trials"]), "registered": registered,
            "package_state": package_state(model) if journal is not None else None}
