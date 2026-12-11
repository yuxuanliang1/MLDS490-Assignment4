"""Command-line stages for the Bayesian optimization study."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
from pathlib import Path
from shlex import join
import sys
from types import SimpleNamespace

from part1.__main__ import development, environment, record_event
from part1.io import read_json, sha256, write_json
from part1.model import Protocol, setup_device

from .convergence import StopRule, fit


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "freeze", "controls", "search", "diagnostics", "refit",
                                          "test", "plots", "report", "audit"))
    parser.add_argument("--output", type=Path, default=Path("bo_results"))
    parser.add_argument("--ga", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("../Assignment3-data"))
    parser.add_argument("--config", type=Path, default=Path("config/bo.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f".{args.stage}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def provenance(device):
    return {**environment(device), "command": join([sys.executable, "-m", "part2", *sys.argv[1:]]),
            "bayesian-optimization": version("bayesian-optimization"),
            "scipy": version("scipy"), "scikit-learn": version("scikit-learn")}


def ga_settings(args):
    ga = read_json(args.ga / "official.json")
    if sha256(args.ga / "split.json") != ga["split_sha256"]:
        raise RuntimeError("Part 1 split has changed")
    return ga


def dev_data(args, ga, device):
    return development(SimpleNamespace(data=args.data, output=args.ga), ga["settings"], device)


def pilot(args, config, device):
    import resource

    ga = ga_settings(args)
    protocol = Protocol(**ga["settings"]["candidate"])
    fitting, validation, _ = dev_data(args, ga, device)
    rows = []
    for genes in config["pilot"]:
        result = fit(tuple(genes), fitting, validation, protocol, device, StopRule(**config["stopping"]))
        row = {"pair": genes, **result, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        rows.append(row)
        print({k: row[k] for k in ("pair", "epochs", "updates", "stop_reason", "score", "seconds", "peak_rss_kib")},
              flush=True)
    write_json(args.output / "pilot.json", {"config": config, "training": asdict(protocol),
               "split_sha256": ga["split_sha256"], "trials": rows, "execution": provenance(device)})


def freeze(args, config, device):
    ga = ga_settings(args)
    pilot_path = args.output / "pilot.json"
    evidence = read_json(pilot_path)
    if (evidence["config"] != config or evidence["split_sha256"] != ga["split_sha256"]
            or evidence["execution"]["device"] != device.type or len(evidence["trials"]) != len(config["pilot"])):
        raise RuntimeError("A matching completed pilot is required")
    worst = config["search"]["budget"] * max(row["seconds"] for row in evidence["trials"])
    if not all(row["converged"] for row in evidence["trials"]) or worst > 2700:
        raise RuntimeError(f"Review pilot convergence and runtime before freezing (worst projection {worst:.2f}s)")
    path = args.output / "official.json"
    frozen = {"config": config, "training": ga["settings"]["candidate"], "refit_epochs": ga["settings"]["refit_epochs"],
              "pilot_sha256": sha256(pilot_path), "split_sha256": ga["split_sha256"], "device": device.type,
              "worst_pilot_projection_seconds": worst,
              "decision": "Keep the proposed plateau and BO settings if all pilot pairs converge and the "
                          "slowest pilot fit times the unique-fit budget projects to at most 45 minutes.",
              "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "execution": provenance(device)}
    if path.exists():
        previous = read_json(path)
        if any(previous[key] != frozen[key] for key in frozen if key not in ("frozen_at_utc", "execution")):
            raise RuntimeError("An incompatible official run is already frozen")
        return
    write_json(path, frozen)


def frozen_settings(args, device):
    frozen = read_json(args.output / "official.json")
    ga = ga_settings(args)
    if (frozen["split_sha256"] != ga["split_sha256"] or frozen["device"] != device.type
            or frozen["training"] != ga["settings"]["candidate"]
            or frozen["refit_epochs"] != ga["settings"]["refit_epochs"]):
        raise RuntimeError("The official protocol, fixed split and device must match the frozen run")
    return frozen, ga


def search(args, device):
    from .driver import optimize

    path = args.output / "search.json"
    if path.exists():
        return
    frozen, ga = frozen_settings(args, device)
    fitting, validation, _ = dev_data(args, ga, device)
    protocol = Protocol(**frozen["training"])
    rule = StopRule(**frozen["config"]["stopping"])
    runtime = provenance(device)
    signature = {"official_sha256": sha256(args.output / "official.json"),
                 "code": {name: sha256(path) for name, path in {
                     "model": Path("part1/model.py"), "data": Path("part1/data.py"),
                     "driver": Path("part2/driver.py"), "convergence": Path("part2/convergence.py")}.items()},
                 "runtime": {key: runtime[key] for key in ("device", "python", "torch", "numpy", "scipy",
                                                           "scikit-learn", "bayesian-optimization")}}
    result = optimize(frozen["config"]["search"], lambda genes: fit(genes, fitting, validation, protocol, device, rule),
                      journal=args.output / "optimizer_journal.json", signature=signature,
                      progress=args.output / "progress.jsonl")
    if result["winner"] is None:
        raise RuntimeError("The full budget completed with no converged trial")
    write_json(path, {**result, "settings": frozen["config"]["search"], "split_sha256": ga["split_sha256"],
                      "execution": runtime, "signature": signature, "tie_rule": "Highest score, then earliest trial"})


def refit(args, device):
    from part1.data import flatten, load_development
    from part1.model import tensors, torch, train
    from .driver import winner

    path = args.output / "refit.json"
    if path.exists():
        return
    frozen, ga = frozen_settings(args, device)
    search_path = args.output / "search.json"
    result = read_json(search_path)
    selected = result["winner"]
    if (selected != winner(result["trials"]) or len(result["trials"]) != frozen["config"]["search"]["budget"]
            or result["signature"]["official_sha256"] != sha256(args.output / "official.json")):
        raise RuntimeError("Refit requires a frozen winner from the complete search")
    x, y, _, _, manifest = load_development(args.data, args.ga, ga["settings"]["split_seed"])
    all_digits = tensors(flatten(x, manifest["pixel_divisor"], manifest["invert_pixels"]), y, device)
    protocol = replace(Protocol(**frozen["training"]), epochs=frozen["refit_epochs"])
    events = args.output / "refit_epochs.jsonl"
    events.write_text("", encoding="utf-8")
    model, history = train(tuple(selected["pair"]), all_digits, protocol, device, epoch_metrics=all_digits,
                           on_epoch=lambda row: record_event(events, row))
    weights = args.output / "final_weights.pt"
    temporary = weights.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(weights)
    write_json(path, {**history, "selected": selected, "training_size": len(y), "protocol": asdict(protocol),
                      "search_sha256": sha256(search_path), "checkpoint_sha256": sha256(weights),
                      "pixel_divisor": manifest["pixel_divisor"], "invert_pixels": manifest["invert_pixels"],
                      "execution": provenance(device)})


def test(args, device):
    from part1.data import describe, flatten, load_arrays, source_files
    from part1.model import evaluate, network, tensors, torch

    path = args.output / "final_test.json"
    if path.exists():
        print("Reusing completed final_test.json", flush=True)
        return
    frozen_settings(args, device)
    refit_path = args.output / "refit.json"
    final = read_json(refit_path)
    weights = args.output / "final_weights.pt"
    if (final["search_sha256"] != sha256(args.output / "search.json")
            or final["checkpoint_sha256"] != sha256(weights)):
        raise RuntimeError("Refit and search artifacts must match before opening held-out data")
    protocol = Protocol(**final["protocol"])
    model = network(final["selected"]["pair"][1], protocol).to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    x, y = load_arrays(args.data, "test")
    data = tensors(flatten(x, final["pixel_divisor"], final["invert_pixels"]), y.reshape(-1).astype("int64"), device)
    result = evaluate(model, data, protocol.eval_batch)
    write_json(path, {"selected": final["selected"], "metrics": result, "dataset": describe(x, y),
                      "test_source_sha256": {file.name: sha256(file) for file in source_files(args.data, "test")},
                      "refit_sha256": sha256(refit_path), "checkpoint_sha256": sha256(weights),
                      "execution": provenance(device)})
    print(f"Official BO test macro-F1 {result['macro_f1']:.9f}", flush=True)


def run(args):
    device = setup_device(args.device)
    if args.stage in ("pilot", "freeze", "controls"):
        config = read_json(args.config)
        if version("bayesian-optimization") != config["package_version"]:
            raise RuntimeError("Install the pinned BayesianOptimization distribution")
        if args.stage == "controls":
            from .validation import controls

            controls(args, config, device)
        else:
            {"pilot": pilot, "freeze": freeze}[args.stage](args, config, device)
    elif args.stage in ("search", "refit", "test"):
        {"search": search, "refit": refit, "test": test}[args.stage](args, device)
    elif args.stage == "diagnostics":
        from .validation import diagnostics

        diagnostics(args, device)
    else:
        from . import presentation

        getattr(presentation, args.stage)(args, device)


if __name__ == "__main__":
    cli()
