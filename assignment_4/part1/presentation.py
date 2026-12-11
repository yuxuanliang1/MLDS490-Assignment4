"""Plot official results, build the English report, and audit cross-file evidence."""

import csv
from collections import Counter
from math import ceil, isclose
from statistics import mean

from .ga import ACTIVATIONS, MAX_BATCH, MIN_BATCH
from .io import execution, read_json, sha256, write_json


def genes(row):
    return row["batch_size"], row["activation"]


def coverage(search):
    final = search["history"][-1]["population"]
    final_counts = Counter(genes(row) for row in final)
    firsts = {}
    for row in search["individuals"]:
        firsts.setdefault(genes(row), row)
    return [
        {"batch_size": batch, "activation": activation, "validation_macro_f1": row["fitness"],
         "first_generation": row["birth"], "final_count": final_counts[batch, activation],
         "final_winner": (batch, activation) == genes(search["final_winner"]),
         "historical_best": (batch, activation) == genes(search["historical_best"])}
        for (batch, activation), row in sorted(firsts.items(), key=lambda item: (item[0][1], item[0][0]))
    ]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    search = read_json(output / "search.json")
    refit = read_json(output / "refit.json")
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#172b3a", "text.color": "#172b3a", "legend.frameon": False})

    generation_rows = [{key: row[key] for key in ("generation", "mean_fitness", "max_fitness")}
                       for row in search["history"]]
    write_csv(folder / "population.csv", generation_rows)
    xs = [row["generation"] for row in generation_rows]
    fig, ax = plt.subplots(figsize=(7.1, 2.75), layout="constrained")
    ax.plot(xs, [row["mean_fitness"] for row in generation_rows], "o-", color="#006d77", label="Population mean")
    ax.plot(xs, [row["max_fitness"] for row in generation_rows], "D-", color="#ad4829", label="Population maximum")
    ax.set(xlabel="Generation", ylabel="Validation macro-F1", xticks=xs)
    ax.grid(axis="y", alpha=.25)
    ax.legend(loc="lower right", ncols=2, fontsize=10)
    fig.savefig(folder / "population.png", dpi=240)
    plt.close(fig)

    refit_rows = refit["epochs"]
    write_csv(folder / "training.csv", refit_rows)
    fig, ax = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
    ax.plot([row["epoch"] for row in refit_rows], [row["training_macro_f1"] for row in refit_rows],
            "o-", color="#006d77", linewidth=2)
    ax.set(xlabel="Refit epoch", ylabel="Training macro-F1", xticks=[1, *range(2, len(refit_rows) + 1, 2)])
    ax.grid(axis="y", alpha=.25)
    fig.savefig(folder / "training.png", dpi=240)
    plt.close(fig)

    points = coverage(search)
    write_csv(folder / "coverage.csv", points)
    fig, ax = plt.subplots(figsize=(7.1, 2.95), layout="constrained")

    def coordinates(rows):
        return [row["batch_size"] for row in rows], [ACTIVATIONS.index(row["activation"]) for row in rows]

    cloud = ax.scatter(*coordinates(points), c=[row["validation_macro_f1"] for row in points],
                       cmap="viridis", vmin=0, vmax=1, s=36, edgecolors="#1b263b", linewidths=.30,
                       label="Evaluated")
    final = [row for row in points if row["final_count"]]
    ax.scatter(*coordinates(final), facecolors="none", edgecolors="#172b3a", s=120, linewidths=1.15,
               label="In final population")
    historical = [row for row in points if row["historical_best"] and not row["final_winner"]]
    if historical:
        ax.scatter(*coordinates(historical), marker="D", facecolors="none", edgecolors="#93376c", s=145,
                   linewidths=1.65, label="Historical best")
    final_winner = [row for row in points if row["final_winner"]]
    ax.scatter(*coordinates(final_winner), marker="*", facecolors="none", edgecolors="#ad4829", s=265,
               linewidths=1.55, label="Final winner")
    legend = ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, fontsize=9, handletextpad=.5)
    legend.legend_handles[0].set_facecolor("#658d79")
    ax.set(xscale="log", xlim=(13.5, 1213), xticks=[16, 32, 64, 128, 256, 512, 1024], ylim=(-.5, 2.5),
           xlabel="Batch size (log scale)", yticks=[0, 1, 2], yticklabels=["ReLU", "Sigmoid", "Tanh"])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    fig.colorbar(cloud, ax=ax, label="Validation macro-F1", pad=.035)
    fig.savefig(folder / "coverage.png", dpi=240)
    plt.close(fig)
    write_json(folder / "provenance.json", {"execution": execution(), "search_sha256": sha256(output / "search.json"),
                                           "refit_sha256": sha256(output / "refit.json")})


def report(output):
    from .report import build

    build(output)


def audit(output):
    from PIL import Image
    import pymupdf

    search = read_json(output / "search.json")
    config = read_json(output / "official.json")
    refit = read_json(output / "refit.json")
    test = read_json(output / "final_test.json")
    controls = read_json(output / "validation_controls.json")
    labels = read_json(output / "validation_labels.json")
    settings = config["settings"]["ga"]
    history = search["history"]
    individuals = search["individuals"]
    selected = min(history[-1]["population"], key=lambda row: (-row["fitness"], row["id"]))
    assert selected == search["final_winner"] == refit["selected"] == test["selected"]
    assert min(individuals, key=lambda row: (-row["fitness"], row["id"]))["id"] == search["historical_best"]["id"]
    assert config["split_sha256"] == sha256(output / "split.json")
    assert refit["search_sha256"] == sha256(output / "search.json")
    assert test["refit_sha256"] == sha256(output / "refit.json")
    assert test["checkpoint_sha256"] == refit["checkpoint_sha256"] == sha256(output / "final_weights.pt")
    assert len(individuals) == settings["population_size"] + settings["offspring"] * settings["generations"]
    assert len(history) == settings["generations"] + 1
    assert [item["id"] for item in individuals] == list(range(len(individuals)))
    for generation, current in enumerate(history):
        members = current["population"]
        assert current["generation"] == generation and len(members) == settings["population_size"]
        assert all(member["age"] == generation - member["birth"] for member in members)
        assert current["mean_fitness"] == mean(member["fitness"] for member in members)
        assert current["max_fitness"] == max(member["fitness"] for member in members)
        if generation:
            previous = history[generation - 1]["population"]
            oldest = sorted(previous, key=lambda row: (row["birth"], row["id"]))[:settings["offspring"]]
            assert current["evicted_ids"] == [item["id"] for item in oldest]
            new = [item for item in members if item["birth"] == generation]
            assert len(new) == settings["offspring"]
            assert all(set(item["parents"]) <= {member["id"] for member in previous} for item in new)
    expected_configs = {genes(row): row["fitness"] for row in individuals}
    cached = [read_json(path)["candidate"] for path in (output / "candidate_cache").glob("*.json")]
    assert len(cached) == len(expected_configs)
    assert {genes(row): row["validation"]["macro_f1"] for row in cached} == expected_configs
    fitting_size = sum(read_json(output / "split.json")["fitting_counts"])
    assert all(row["updates"] == config["settings"]["candidate"]["epochs"] * ceil(fitting_size / row["batch_size"])
               for row in cached)
    assert len(refit["epochs"]) == config["settings"]["refit_epochs"]
    assert all(row["updates"] == row["epoch"] * ceil(refit["training_size"] / selected["batch_size"])
               for row in refit["epochs"])
    matrix = test["metrics"]["confusion_matrix"]
    assert sum(map(sum, matrix)) == test["metrics"]["size"]
    assert [sum(row) for row in matrix] == test["dataset"]["class_counts"]
    denominators = [sum(matrix[i]) + sum(row[i] for row in matrix) for i in range(10)]
    score = mean(2 * matrix[i][i] / total if total else 0 for i, total in enumerate(denominators))
    assert isclose(score, test["metrics"]["macro_f1"], abs_tol=1e-14)
    assert controls["objective"]["matched"] and controls["metric"]["matched"]
    assert labels["original_counts"] == labels["permuted_counts"]
    figures = output / "figures"
    with (figures / "coverage.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{key: str(value) for key, value in row.items()}
                                               for row in coverage(search)]
    with (figures / "population.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{key: str(row[key]) for key in ("generation", "mean_fitness", "max_fitness")}
                                               for row in history]
    with (figures / "training.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{key: str(value) for key, value in row.items()} for row in refit["epochs"]]
    dimensions = {}
    for name in ("population", "training", "coverage"):
        with Image.open(figures / f"{name}.png") as image:
            image.load()
            assert min(image.size) >= 400
            dimensions[name] = list(image.size)
    with pymupdf.open(output / "report" / "part1.pdf") as pdf:
        pages = len(pdf)
        assert pages <= 5
        assert all((page.rect.width, page.rect.height) == (612, 792) for page in pdf)
        embedded = [info for page in pdf for info in page.get_image_info()]
        assert len(embedded) == 3
        for info in embedded:
            x0, y0, x1, y1 = info["bbox"]
            assert 72 <= x0 < x1 <= 540 and 72 <= y0 < y1 <= 720
            assert isclose((x1 - x0) / (y1 - y0), info["width"] / info["height"], rel_tol=1e-5)
        text = " ".join(" ".join(page.get_text().split()) for page in pdf)
    for token in (f"{score:.6f}", f"{selected['fitness']:.6f}", f"{labels['f1_drop']:.6f}"):
        assert token in text, f"Report missing {token}"
    allocation_map = {}
    for path in (output / "scheduler").glob("*.alloc.json"):
        rec = read_json(path)
        assert rec["NodeName"] == "mlds-deepdish5" and rec["ClientStatus"] == "complete"
        allocation_map[rec["ID"]] = rec["NodeName"]
    for item in (search, refit, test, controls, labels, config, read_json(output / f"pilot_{config['device']}.json")):
        assert item["execution"]["allocation"] in allocation_map
    write_json(output / "audit.json", {"execution": execution(), "status": "passed", "pages": pages,
               "figures_pixels": dimensions, "final_generation": history[-1]["generation"],
               "final_winner": selected, "test_macro_f1": score, "verified_allocations": allocation_map})
