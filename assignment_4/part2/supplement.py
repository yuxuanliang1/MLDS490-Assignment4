"""Review controls using the original validation split and CPU environment."""

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from shlex import join
from statistics import mean, stdev
import sys

from part1.__main__ import candidate, record_event
from part1.io import read_json, sha256, write_json
from part1.model import Protocol, setup_device

from .__main__ import dev_data, ga_settings, provenance
from .convergence import StopRule, fit
from .driver import SPACE, optimize


def save(args, name, payload):
    write_json(args.output / name, {**payload, "execution": args.runtime})


def paired(args, plan, ga, bo):
    fitting, validation, _ = dev_data(args, ga, args.device)
    base = Protocol(**ga["settings"]["candidate"])
    official_seed = plan["official_seed"]
    seeds = plan["paired_initialization_seeds"]
    if (official_seed != base.seed or len(set(seeds)) != 5 or official_seed not in seeds
            or base.seed + 1 != plan["shuffle_seed"]):
        raise ValueError("The predeclared paired seeds must include the official protocol")
    rule = StopRule(**bo["config"]["stopping"])
    early_epoch = plan["early_epoch"]
    results = []
    for seed in seeds:
        for genes in plan["pairs"]:
            result = fit(tuple(genes), fitting, validation, replace(base, seed=seed), args.device, rule,
                         shuffle_seed=plan["shuffle_seed"], score_epochs=(early_epoch,))
            row = {"seed": seed, "pair": genes, **result,
                   "epoch8_score": result["checkpoints"][0]["validation"]["macro_f1"]}
            results.append(row)
            record_event(args.output / "paired_progress.jsonl", {key: row[key] for key in (
                "seed", "pair", "epoch8_score", "epochs", "updates", "stop_reason", "score", "capped_score", "seconds")})
            save(args, "paired_fits.json", {"plan": plan, "split_sha256": ga["split_sha256"], "trials": results})

    direct = candidate(tuple(plan["pairs"][0]), fitting, validation, base, args.device)
    anchor = {tuple(row["pair"]): row for row in results if row["seed"] == official_seed}
    bo_search = read_json(args.bo / "search.json")
    ga_pick = read_json(args.ga / "search.json")["final_winner"]
    ga_pair = (ga_pick["batch_size"], ga_pick["activation"])
    comparison = read_json(args.bo / "comparison.json")
    assert direct["validation"] == anchor[tuple(plan["pairs"][0])]["checkpoints"][0]["validation"]
    assert anchor[ga_pair]["epoch8_score"] == ga_pick["fitness"]
    assert anchor[ga_pair]["score"] == comparison["ga"]["matched_validation_macro_f1"]
    for row in bo_search["trials"]:
        if tuple(row["pair"]) in anchor:
            assert anchor[tuple(row["pair"])]["score"] == row["score"]
    indexed = {(row["seed"], tuple(row["pair"])): row for row in results}
    chosen, *baselines = map(tuple, plan["pairs"])
    summary = []
    for pair in baselines:
        for key in ("epoch8_score", "score"):
            differences = []
            for seed in seeds:
                left, right = indexed[seed, chosen][key], indexed[seed, pair][key]
                differences.append({"seed": seed, "delta": None if left is None or right is None else left - right})
            complete = [row["delta"] for row in differences if row["delta"] is not None]
            summary.append({"baseline": pair, "objective": key, "differences": differences,
                            "mean": mean(complete) if complete else None,
                            "sample_sd": stdev(complete) if len(complete) > 1 else None,
                            "wins": sum(v > 0 for v in complete), "ties": sum(v == 0 for v in complete),
                            "losses": sum(v < 0 for v in complete), "unresolved_pairs": len(seeds) - len(complete)})
    save(args, "paired_summary.json", {"plan": plan, "anchor": [
        {"pair": genes, "epoch8_score": anchor[tuple(genes)]["epoch8_score"],
         "plateau_score": anchor[tuple(genes)]["score"], "plateau_epoch": anchor[tuple(genes)]["epochs"]}
        for genes in plan["pairs"]], "differences": summary, "direct_ga_protocol": direct})


def ga_evaluations(search):
    unique = {}
    for row in search["individuals"]:
        unique.setdefault((row["batch_size"], row["activation"]), row)
    return list(unique.values())


def random_search(args, plan, ga):
    fitting, validation, _ = dev_data(args, ga, args.device)
    protocol = Protocol(**ga["settings"]["candidate"])
    official = read_json(args.ga / "search.json")
    budget = plan["random_search_unique_budget"]
    evaluations = ga_evaluations(official)
    if len(evaluations) != budget:
        raise ValueError("Random baseline budget must equal the observed number of unique GA fits")
    rows = []
    prefixes = plan["random_prefixes"]
    for seed in plan["random_search_seeds"]:
        trials = []
        for index, genes in enumerate(Random(seed).sample(SPACE, budget), 1):
            result = candidate(genes, fitting, validation, protocol, args.device)
            trials.append({"fit": index, "pair": genes, "score": result["validation"]["macro_f1"],
                           "updates": result["updates"], "seconds": result["seconds"]})
            record_event(args.output / "random_progress.jsonl", {"seed": seed, **trials[-1]})
        rows.append({"seed": seed, "trials": trials, "best": max(trials, key=lambda row: row["score"]),
                     "best_prefix": {n: max(row["score"] for row in trials[:n]) for n in prefixes}})
        save(args, "random_search.json", {"plan": plan, "runs": rows, "split_sha256": ga["split_sha256"],
             "ga_best_prefix": {n: max(row["fitness"] for row in evaluations[:n]) for n in prefixes},
             "ga_final_winner": official["final_winner"], "ga_historical_best": official["historical_best"]})


def cluster_visits(result, plan):
    low, high = plan["relu_cluster_min"], plan["relu_cluster_max"]
    return [row["trial"] for row in result["trials"] if row["pair"][1] == "relu" and low <= row["pair"][0] <= high]


def alternative(args, plan, ga, bo):
    fitting, validation, _ = dev_data(args, ga, args.device)
    protocol = Protocol(**bo["training"])
    rule = StopRule(**bo["config"]["stopping"])
    signature = {"objective": "plateau or cap", "split_sha256": ga["split_sha256"],
                 "official_sha256": sha256(args.bo / "official.json"),
                 "source_sha256": {name: sha256(Path(name)) for name in (
                     "part1/model.py", "part2/convergence.py", "part2/driver.py")}}
    result = optimize(bo["config"]["search"], lambda pair: fit(pair, fitting, validation, protocol, args.device, rule),
                      register_capped=True, journal=args.output / "alternative_journal.json", signature=signature,
                      progress=args.output / "alternative_progress.jsonl")
    official = read_json(args.bo / "search.json")
    save(args, "alternative.json", {**result, "signature": signature,
         "official_cluster_visits": cluster_visits(official, plan), "alternative_cluster_visits": cluster_visits(result, plan)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("paired", "random", "review", "alternative"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ga", type=Path, default=Path("results"))
    parser.add_argument("--bo", type=Path, default=Path("bo_results"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("config/supplement.json"))
    args = parser.parse_args()
    args.device = setup_device("cpu")
    args.runtime = {**provenance(args.device), "command": join([sys.executable, "-m", "part2.supplement", *sys.argv[1:]])}
    if not args.runtime["allocation"]:
        raise RuntimeError("The supplemental workflow runs in a deepdish5 Nomad allocation")
    if args.output.resolve() in (args.ga.resolve(), args.bo.resolve()):
        raise ValueError("Use an output directory separate from both official runs")
    args.output.mkdir(parents=True, exist_ok=True)
    plan = read_json(args.plan)
    ga = ga_settings(args)
    bo = read_json(args.bo / "official.json")
    if (bo["split_sha256"] != ga["split_sha256"] or ga["settings"]["candidate"] != bo["training"]
            or ga["device"] != bo["device"] or bo["device"] != args.device.type
            or args.runtime["bayesian-optimization"] != bo["config"]["package_version"]):
        raise ValueError("Supplement requires the original split, protocol, CPU and pinned BO package")
    if args.stage == "review":
        from .trace_review import review

        review(args, plan, ga, bo)
    elif args.stage == "random":
        random_search(args, plan, ga)
    else:
        {"paired": paired, "alternative": alternative}[args.stage](args, plan, ga, bo)


if __name__ == "__main__":
    main()
