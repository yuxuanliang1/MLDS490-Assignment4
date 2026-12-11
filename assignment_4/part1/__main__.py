"""Reproducible stages. Only the test stage opens official test arrays."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import importlib.metadata
from math import ceil, isfinite
from pathlib import Path
import platform
import resource
import sys

from .errors import NonFiniteFit
from .ga import search
from .io import execution, read_json, sha256, write_json


def record_event(path, row):
    import json

    print(json.dumps(row, allow_nan=False), flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def environment(device):
    import numpy as np
    import torch

    details = {**execution(), "os": platform.platform(), "python": sys.version,
               "numpy": np.__version__, "torch": torch.__version__, "cuda_build": torch.version.cuda,
               "matplotlib": importlib.metadata.version("matplotlib"),
               "torch_threads": torch.get_num_threads(), "device": str(device),
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        details["gpu"] = {"name": properties.name, "memory_bytes": properties.total_memory,
                          "capability": [properties.major, properties.minor]}
    return details


def development(args, config, device):
    from .data import flatten, load_development
    from .model import tensors

    x, y, fitting, validation, manifest = load_development(args.data, args.output, config["split_seed"])
    scaled = flatten(x, manifest["pixel_divisor"], manifest["invert_pixels"])
    fit = tensors(scaled[fitting], y[fitting], device)
    valid = tensors(scaled[validation], y[validation], device)
    return fit, valid, manifest


def candidate(genes, fit, valid, protocol, device):
    from .model import evaluate, train

    model, record = train(genes, fit, protocol, device)
    expected_updates = protocol.epochs * ceil(len(fit[1]) / genes[0])
    if record["updates"] != expected_updates:
        raise RuntimeError("Unexpected number of SGD updates")
    return {"batch_size": genes[0], "activation": genes[1], **record,
            "validation": evaluate(model, valid, protocol.eval_batch,
                                   epoch=protocol.epochs, updates=record["updates"])}


def run_pilot(args, config, device):
    from .model import Protocol

    fit, valid, _ = development(args, config, device)
    protocol = Protocol(**config["training"])
    results = []
    for genes in config["chromosomes"]:
        row = candidate(tuple(genes), fit, valid, protocol, device)
        row["training_examples_per_second"] = len(fit[1]) * protocol.epochs / row["seconds"]
        row["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results.append(row)
        record_event(args.output / "pilot_events.jsonl", row)
    write_json(args.output / f"pilot_{device.type}.json", {"execution": environment(device),
               "split_sha256": sha256(args.output / "split.json"), "settings": config, "results": results})


def freeze(args, config, device):
    pilot_path = args.output / f"pilot_{device.type}.json"
    pilot = read_json(pilot_path)
    if len(pilot["results"]) != 3 or pilot["split_sha256"] != sha256(args.output / "split.json"):
        raise ValueError("A complete matching pilot is required before freezing official settings")
    if pilot["settings"]["split_seed"] != config["split_seed"]:
        raise ValueError("Pilot and official split seeds differ")
    estimate = ((config["ga"]["population_size"] + config["ga"]["generations"] * config["ga"]["offspring"])
                * config["candidate"]["epochs"] * max(row["seconds"] for row in pilot["results"])
                / pilot["settings"]["training"]["epochs"])
    if estimate > 1800:
        raise RuntimeError(f"Pilot worst-case estimate ({estimate:.1f}s) exceeds the proposed 30-minute search budget")
    path = args.output / "official.json"
    if path.exists():
        frozen = read_json(path)
        if frozen["settings"] != config or frozen["pilot_sha256"] != sha256(pilot_path):
            raise RuntimeError("Use a new output directory to freeze a changed protocol")
        return
    write_json(path, {"settings": config, "device": device.type, "pilot_sha256": sha256(pilot_path),
                     "split_sha256": pilot["split_sha256"], "worst_pilot_extrapolation_seconds": estimate,
                     "decision": "Keep proposed budgets when all pilot endpoints finish and the worst measured "
                                 "per-epoch time times the full attempt budget extrapolates to 30 minutes or less.",
                     "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "execution": execution()})


def run_validation(args, config, device):
    import numpy as np
    from . import controls
    from .data import class_counts
    from .model import Protocol

    if args.stage == "controls":
        results = {"algorithm": controls.algorithm_controls(config), "objective": controls.known_optimum(config),
                   "metric": controls.metric_control(), "settings": config, "execution": environment(device)}
        write_json(args.output / "validation_controls.json", results)
        mechanical = results["algorithm"]
        if not all([*(row["matched"] for row in mechanical["roulette"]),
                    *(mechanical[name]["matched"] for name in ("age", "crossover", "forced_resets", "duplicates")),
                    results["objective"]["matched"], results["metric"]["matched"]]):
            raise RuntimeError("One or more validation predictions failed; measured outcomes were saved")
        return

    frozen = read_json(args.output / "official.json")["settings"]
    fit, valid, _ = development(args, frozen, device)
    settings = config["real_control"]
    protocol = replace(Protocol(**frozen["candidate"]), epochs=settings["epochs"])
    genes = tuple(settings["chromosome"])
    from .model import torch

    rng = np.random.default_rng(settings["permutation_seed"])
    permutation = torch.from_numpy(rng.permutation(len(fit[1]))).to(device)
    permuted = fit[1][permutation]
    original_counts = class_counts(fit[1].cpu().numpy())
    permuted_counts = class_counts(permuted.cpu().numpy())
    if permuted_counts != original_counts:
        raise RuntimeError("Permutation changed training class counts")
    normal = candidate(genes, fit, valid, protocol, device)
    shuffled = candidate(genes, (fit[0], permuted), valid, protocol, device)
    drop = normal["validation"]["macro_f1"] - shuffled["validation"]["macro_f1"]
    write_json(args.output / "validation_labels.json", {
        "settings": settings, "protocol": asdict(protocol), "original_counts": original_counts,
        "permuted_counts": permuted_counts, "unchanged_labels": int((permuted == fit[1]).sum().item()),
        "correct_labels": normal, "permuted_labels": shuffled, "f1_drop": drop,
        "matched": drop >= settings["expected_minimum_drop"], "execution": environment(device),
    })


def verify_frozen(args, device):
    frozen = read_json(args.output / "official.json")
    if frozen["device"] != device.type or frozen["split_sha256"] != sha256(args.output / "split.json"):
        raise RuntimeError("Frozen official settings require the same device type and development split")
    return frozen["settings"]


def run_search(args, device):
    from .model import Protocol

    settings = verify_frozen(args, device)
    fit, valid, _ = development(args, settings, device)
    protocol = Protocol(**settings["candidate"])
    runtime = environment(device)
    signature = {"split_sha256": sha256(args.output / "split.json"), "protocol": asdict(protocol),
                 "model_source_sha256": sha256(Path(__file__).with_name("model.py")),
                 "data_source_sha256": sha256(Path(__file__).with_name("data.py")),
                 "runtime": {key: runtime.get(key) for key in ("python", "torch", "numpy", "device", "gpu")}}
    cache_dir = args.output / "candidate_cache"

    def evaluate(genes):
        path = cache_dir / f"{genes[0]}_{genes[1]}.json"
        if path.exists():
            cached = read_json(path)
            if cached["signature"] != signature:
                raise ValueError(f"Cache protocol mismatch at {path}")
            row = cached["candidate"]
        try:
            if not path.exists():
                row = candidate(genes, fit, valid, protocol, device)
            score = row["validation"]["macro_f1"]
            if not isfinite(score):
                raise NonFiniteFit("objective_score", epoch=protocol.epochs, updates=row["updates"])
        except NonFiniteFit as exc:
            record_event(args.output / "fit_failures.jsonl", {"pair": list(genes), "status": "failed_nonfinite",
                         "failure": exc.record(), "execution": execution()})
            raise
        if not path.exists():
            write_json(path, {"candidate": row, "signature": signature, "execution": execution()})
        print(f"Candidate {genes}: F1={score:.6f}, updates={row['updates']}", flush=True)
        return score

    events = args.output / "generations.jsonl"
    events.write_text("", encoding="utf-8")
    result = search(evaluate, **settings["ga"], on_generation=lambda row: record_event(events, row))
    write_json(args.output / "search.json", {**result, "execution": runtime, "settings": settings,
               "tie_rule": "Highest fitness, then earliest insertion ID"})


def refit(args, device):
    from .data import flatten, load_development
    from .model import Protocol, tensors, torch, train

    settings = verify_frozen(args, device)
    search_path = args.output / "search.json"
    result = read_json(search_path)
    if result["settings"] != settings or result["history"][-1]["generation"] != settings["ga"]["generations"]:
        raise RuntimeError("Completed search with frozen settings required")
    selected = result["final_winner"]
    if selected != min(result["history"][-1]["population"], key=lambda row: (-row["fitness"], row["id"])):
        raise RuntimeError("Selected individual is not the winner of the final population")
    x, y, _, _, manifest = load_development(args.data, args.output, settings["split_seed"])
    full = tensors(flatten(x, manifest["pixel_divisor"], manifest["invert_pixels"]), y, device)
    protocol = replace(Protocol(**settings["candidate"]), epochs=settings["refit_epochs"])
    events = args.output / "refit_epochs.jsonl"
    events.write_text("", encoding="utf-8")
    model, history = train((selected["batch_size"], selected["activation"]), full, protocol, device,
                           epoch_metrics=full, on_epoch=lambda row: record_event(events, row))
    model_path = args.output / "final_weights.pt"
    temporary = model_path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(model_path)
    write_json(args.output / "refit.json", {**history, "selected": selected, "training_size": len(y),
               "class_counts": manifest["raw"]["class_counts"], "protocol": asdict(protocol),
               "checkpoint_sha256": sha256(model_path), "search_sha256": sha256(search_path),
               "pixel_divisor": manifest["pixel_divisor"], "invert_pixels": manifest["invert_pixels"],
               "execution": environment(device)})


def official_test(args, device):
    from .data import describe, flatten, load_arrays, source_files
    from .model import Protocol, evaluate, network, tensors, torch

    verify_frozen(args, device)
    refit_result = read_json(args.output / "refit.json")
    model_path = args.output / "final_weights.pt"
    if (sha256(model_path) != refit_result["checkpoint_sha256"]
            or sha256(args.output / "search.json") != refit_result["search_sha256"]):
        raise RuntimeError("Final checkpoint or search result differs from completed refit")
    protocol = Protocol(**refit_result["protocol"])
    model = network(refit_result["selected"]["activation"], protocol).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    x, raw_y = load_arrays(args.data, "test")
    prepared = flatten(x, refit_result["pixel_divisor"], refit_result["invert_pixels"])
    held_out = tensors(prepared, raw_y.reshape(-1).astype("int64"), device)
    metrics = evaluate(model, held_out, protocol.eval_batch)
    write_json(args.output / "final_test.json", {"metrics": metrics, "dataset": describe(x, raw_y),
               "source_sha256": {path.name: sha256(path) for path in source_files(args.data, "test")},
               "checkpoint_sha256": refit_result["checkpoint_sha256"], "selected": refit_result["selected"],
               "refit_sha256": sha256(args.output / "refit.json"), "execution": environment(device)})
    print(f"Official test macro-F1 = {metrics['macro_f1']:.9f}", flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "controls", "pilot", "freeze", "labels", "search",
                                          "refit", "test", "plots", "report", "audit"))
    parser.add_argument("--data", type=Path, default=Path("../Assignment3-data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".stage.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    if args.stage in ("plots", "report", "audit"):
        from . import presentation

        getattr(presentation, args.stage)(args.output)
        return
    config_default = {"controls": "validation", "labels": "validation", "inspect": "pilot",
                      "pilot": "pilot", "freeze": "official_proposed"}.get(args.stage)
    config = read_json(args.config or Path("config") / f"{config_default}.json") if config_default else None
    if args.stage == "inspect":
        from .data import load_development

        _, _, fitting, validation, manifest = load_development(args.data, args.output, config["split_seed"],
                                                               initialize=True)
        write_json(args.output / "inspection.json", {"execution": execution(), "raw": manifest["raw"],
                   "fitting_size": len(fitting), "validation_size": len(validation),
                   "fitting_counts": manifest["fitting_counts"], "validation_counts": manifest["validation_counts"],
                   "pixel_divisor": manifest["pixel_divisor"], "fitting_pixel_range": manifest["fitting_pixel_range"],
                   "fitting_border_mean_scaled": manifest["fitting_border_mean_scaled"],
                   "invert_pixels": manifest["invert_pixels"]})
        return
    from .model import setup_device

    device = setup_device(args.device)
    if args.stage in ("controls", "labels"):
        run_validation(args, config, device)
    elif args.stage == "pilot":
        run_pilot(args, config, device)
    elif args.stage == "freeze":
        freeze(args, config, device)
    elif args.stage in ("search", "refit", "test"):
        target = {"search": "search.json", "refit": "refit.json", "test": "final_test.json"}[args.stage]
        if (args.output / target).exists():
            print(f"Reusing completed {target}", flush=True)
            return
        {"search": run_search, "refit": refit, "test": official_test}[args.stage](args, device)


if __name__ == "__main__":
    cli()
