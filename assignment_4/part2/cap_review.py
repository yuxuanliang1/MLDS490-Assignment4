"""Replay the six official capped ReLU fits and compare their actual outputs."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from shlex import join
import sys
from unittest.mock import patch

import numpy as np
import torch

from part1.__main__ import record_event
from part1.io import read_json, sha256 as file_sha256, write_json
from part1.model import Protocol, metrics_from_predictions, network, setup_device

from . import convergence
from .__main__ import dev_data, ga_settings, provenance


CAP_TRIALS = (3, 14, 16, 17, 20, 22)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def stopping_summary(row, rule):
    streak = 0
    for epoch in row["epoch_log"]:
        if epoch["window"] is not None:
            window = epoch["window"]
            eligible = abs(window["absolute_change"]) <= window["tolerance"]
            streak = streak + 1 if eligible else 0
        assert epoch["plateau_streak"] == streak
    last = row["epoch_log"][-1]
    summary = {"pair": row["pair"], "epoch": row["epochs"], "updates": row["updates"],
               "updates_per_epoch": row["updates"] // row["epochs"], "status": row["stop_reason"],
               "patience_required": rule.patience, "last_epoch_loss": last["mean_loss"],
               "last_window": last["window"], "last_streak": last["plateau_streak"],
               "longest_streak": max(epoch["plateau_streak"] for epoch in row["epoch_log"]),
               "qualifying_checks": sum(epoch["plateau_streak"] > 0 for epoch in row["epoch_log"])}
    assert (summary["longest_streak"] >= rule.patience) == row["converged"]
    return summary


def replay(args, row, fitting, validation, protocol, rule):
    pair = tuple(row["pair"])
    trained = None
    lengths = []

    def instrument(activation, settings):
        nonlocal trained
        trained = network(activation, settings)

        def observe(module, inputs):
            if module.training:
                lengths.append(len(inputs[0]))

        trained.register_forward_pre_hook(observe)
        return trained

    with patch.object(convergence, "network", instrument):
        result = convergence.fit(pair, fitting, validation, protocol, args.device, rule,
                                 shuffle_seed=protocol.seed + 1)
    steps = result["updates"] // result["epochs"]
    assert steps == 15 and len(lengths) == result["updates"]
    batches = np.array(lengths).reshape(-1, steps)
    assert np.all(batches[:, :-1] == pair[0])
    assert np.all(batches[:, -1] == len(fitting[1]) - pair[0] * (steps - 1))
    assert np.array_equal(batches.sum(axis=1), np.full(result["epochs"], len(fitting[1])))
    assert batches[:, -1].tolist() == [x["last_batch_size"] for x in result["epoch_log"]]

    trained.eval()
    with torch.inference_mode():
        logits = torch.cat([trained(x) for x in validation[0].split(protocol.eval_batch)]).cpu().numpy()
    predictions = logits.argmax(axis=1)
    truth = validation[1].cpu().numpy()
    terminal = metrics_from_predictions(truth, predictions)
    assert terminal == result["validation"]
    weights = {key: value.detach().cpu().numpy().copy() for key, value in trained.state_dict().items()}
    weights_flat = np.concatenate([value.ravel() for value in weights.values()])
    confusion = np.array(terminal["confusion_matrix"])
    name = f"trial-{row['trial']:02d}-B{pair[0]}.npz"
    np.savez_compressed(args.output / name, logits=logits, predictions=predictions, truth=truth,
                        confusion=confusion, batch_lengths=batches, **weights)
    detailed = {"trial": row["trial"], "pair": list(pair), "initialization_seed": protocol.seed,
                "shuffle_seed": protocol.seed + 1, "artifact": name,
                "first_batch_length": int(batches[0, 0]), "final_batch_length": int(batches[-1, -1]),
                "official_epoch_log_exact": result["epoch_log"] == row["epoch_log"],
                "official_epoch384_macro_f1": row["capped_score"],
                "replay_epoch384_macro_f1": terminal["macro_f1"],
                "official_confusion_exact": terminal["confusion_matrix"] == row["validation"]["confusion_matrix"],
                "hashes": {"weights": digest(weights_flat), "logits": digest(logits), "predictions": digest(predictions),
                           "confusion": digest(confusion)},
                "stopping": stopping_summary({"pair": list(pair), **result}, rule), "replay": result}
    record_event(args.output / "progress.jsonl", {k: v for k, v in detailed.items() if k != "replay"})
    write_json(args.output / f"trial-{row['trial']:02d}.json", detailed)
    return detailed, (weights_flat, logits, predictions, confusion)


def compare(left, right):
    a, x = left
    b, y = right
    weight_a, logit_a, pred_a, confusion_a = x
    weight_b, logit_b, pred_b, confusion_b = y
    return {"trials": [a["trial"], b["trial"]], "batch_sizes": [a["pair"][0], b["pair"][0]],
            "same_unrounded_f1": a["replay_epoch384_macro_f1"] == b["replay_epoch384_macro_f1"],
            "weights_exact": np.array_equal(weight_a, weight_b), "logits_exact": np.array_equal(logit_a, logit_b),
            "prediction_differences": int(np.sum(pred_a != pred_b)),
            "confusion_exact": np.array_equal(confusion_a, confusion_b),
            "confusion_l1_difference": int(np.abs(confusion_a - confusion_b).sum()),
            "max_abs_weight_difference": float(np.abs(weight_a - weight_b).max()),
            "max_abs_logit_difference": float(np.abs(logit_a - logit_b).max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ga", type=Path, required=True)
    parser.add_argument("--bo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.device = setup_device("cpu")
    runtime = {**provenance(args.device), "command": join([sys.executable, "-m", "part2.cap_review", *sys.argv[1:]])}
    if not runtime["allocation"] or args.output.resolve() in (args.ga.resolve(), args.bo.resolve()):
        raise ValueError("Use a deepdish5 Nomad allocation and a separate output directory")
    ga = ga_settings(args)
    frozen = read_json(args.bo / "official.json")
    path = args.bo / "search.json"
    official = read_json(path)
    if (frozen["split_sha256"] != ga["split_sha256"] or frozen["training"] != ga["settings"]["candidate"]
            or frozen["device"] != "cpu" or frozen["config"]["package_version"] != runtime["bayesian-optimization"]
            or any(runtime[key] != official["execution"][key] for key in ("torch", "numpy", "torch_threads"))):
        raise ValueError("This audit requires the original split, protocol, and CPU runtime")
    capped = [row for row in official["trials"] if row["stop_reason"] == "unresolved_at_hard_cap"]
    assert tuple(row["trial"] for row in capped) == CAP_TRIALS
    assert all(row["pair"][1] == "relu" for row in capped)
    assert args.data.is_dir() and not (args.data / "test_data.npy").exists()
    args.output.mkdir(parents=True, exist_ok=True)
    fitting, validation, _ = dev_data(args, ga, args.device)
    protocol = Protocol(**frozen["training"])
    rule = convergence.StopRule(**frozen["config"]["stopping"])
    results = [replay(args, row, fitting, validation, protocol, rule) for row in capped]
    comparisons = [compare(left, right) for left, right in combinations(results, 2)]
    small = next(row for row in official["trials"] if row["pair"] == [16, "relu"])
    write_json(args.output / "cap_audit.json", {
        "execution": runtime, "official_search_sha256": file_sha256(path), "split_sha256": ga["split_sha256"],
        "official_stopping_rule": frozen["config"]["stopping"],
        "small_relu_official": stopping_summary(small, rule), "small_relu_epoch_log": small["epoch_log"],
        "replays": [row for row, _ in results], "pairwise_comparisons": comparisons,
    })


if __name__ == "__main__":
    main()
