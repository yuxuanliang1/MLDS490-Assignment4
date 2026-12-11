"""Generate the editable English section and its Letter-size PDF from run outputs."""

from collections import Counter
from html import escape

from .ga import ACTIVATIONS
from .io import execution, read_json, sha256, write_json
from .presentation import coverage, genes


def document(output):
    data = read_json(output / "inspection.json")
    config = read_json(output / "official.json")
    pilot = read_json(output / f"pilot_{config['device']}.json")
    search = read_json(output / "search.json")
    validation = read_json(output / "validation_controls.json")
    labels = read_json(output / "validation_labels.json")
    refit = read_json(output / "refit.json")
    test = read_json(output / "final_test.json")
    g = config["settings"]["ga"]
    protocol = config["settings"]["candidate"]
    history = search["history"]
    selected = search["final_winner"]
    historical = search["historical_best"]
    algo = validation["algorithm"]
    objective = validation["objective"]
    metric = validation["metric"]
    real_config = labels["settings"]
    together = refit["training_size"]
    points = coverage(search)
    point_counts = Counter(row["activation"] for row in points)
    ending = sum(bool(row["final_count"]) for row in points)
    revisits = len(search["individuals"]) - len(points)
    final_epoch = refit["epochs"][-1]
    pilot_times = [row["seconds"] for row in pilot["results"]]
    pilot_rss = max(row["process_peak_rss_kib"] for row in pilot["results"]) / 1024**2
    activation_counts = "/".join(str(point_counts[name]) for name in ACTIVATIONS)
    best_small = max((row["validation_macro_f1"] for row in points if row["batch_size"] <= 256), default=None)
    best_large = max((row["validation_macro_f1"] for row in points if row["batch_size"] > 256), default=None)
    batch_comparison = ""
    if best_small is not None and best_large is not None:
        batch_comparison = (f"The best point at B ≤ 256 scored {best_small:.3f}, and the best above 256 "
                            f"scored {best_large:.3f}. ")
    initial_path = output / "initial_pilot" / "pilot_cpu.json"
    pilot_comparison = ""
    if initial_path.exists():
        initial_relu = read_json(initial_path)["results"][0]["validation"]["macro_f1"]
        inverted_relu = pilot["results"][0]["validation"]["macro_f1"]
        pilot_comparison = (f"The initial raw-pixel pilot gave ReLU F1 {initial_relu:.3f}. Applying the fitting-only "
                            f"polarity rule gave {inverted_relu:.3f} in the matched pilot. ")
    config_description = f"B={selected['batch_size']}, {selected['activation']}"
    same_configuration = genes(historical) == genes(selected)
    if same_configuration:
        best_comparison = (f"The historical best and final winner share the same configuration. Historical ID "
                           f"{historical['id']} and final ID {selected['id']} identify their population entries.")
        historical_caption = "The historical and final winner markers coincide."
    else:
        in_final = any(row["historical_best"] and row["final_count"] for row in points)
        historical_presence = ("The configuration reappeared in the final population." if in_final else
                               "The configuration was absent from the final population.")
        best_comparison = (f"The historical best was ID {historical['id']} (B={historical['batch_size']}, "
                           f"{historical['activation']}, F1 {historical['fitness']:.6f}, born in generation "
                           f"{historical['birth']}). {historical_presence}")
        historical_caption = "The diamond marks the historical best configuration."

    def comma(values):
        return ", ".join(map(str, values))

    p1 = [
        ("title", "Part 1. Genetic algorithm"),
        ("p", "GitHub username [SUBMISSION PLACEHOLDER] · Repository name [SUBMISSION PLACEHOLDER] · "
              "Public source URL [SUBMISSION PLACEHOLDER]"),
        ("heading", "Data and fitness"),
        ("p", f"I retained digit IDs 0-9 from the supplied federated training array. The images were float32 "
              f"with shape {tuple(data['raw']['images']['shape'])} and range [0, 1]. Labels were int32. "
              f"The stratified split (seed 490) assigned {data['fitting_size']:,} images to fitting and "
              f"{data['validation_size']:,} to validation. Counts below are in digit order."),
        ("p", f"Original training counts ({together:,} total) — {comma(data['raw']['class_counts'])}.\n"
              f"Fitting counts — {comma(data['fitting_counts'])}.\nValidation counts — {comma(data['validation_counts'])}."),
        ("p", f"The fitting-set border mean was {data['fitting_border_mean_scaled']:.8f} on the unit scale. "
              "The preprocessing rule inverts grayscale values when that mean exceeds 0.5, then flattens to "
              "784 float32 features. The resulting 1 − x transform was reused for every stage. The 784–64–10 "
              "MLP used Xavier-uniform weights, zero biases, cross-entropy and plain SGD at learning rate "
              f"{protocol['learning_rate']:.2f}. Candidate training reset the initialization (seed "
              f"{protocol['seed']}) and shuffle stream (seed {protocol['seed'] + 1}) and ran {protocol['epochs']} "
              "epochs for every configuration. An epoch uses ceil(N/B) updates, including the final partial batch. "
              "Fitness is macro-F1 from all validation predictions over digits 0-9. Undefined class F1 contributes zero."),
        ("heading", "Search and replacement"),
        ("p", f"Seed {g['seed']} initialized {g['population_size']} members uniformly over integer batch sizes 16–1024 "
              "and ReLU, sigmoid and tanh. Each generation draws parents with replacement in proportion to fitness, "
              "uses the sole one-point cut to swap activation genes, and randomly resets the two genes independently "
              f"with probabilities {g['batch_mutation']:.2f} and {g['activation_mutation']:.2f}. A reset samples "
              "uniformly from the full gene domain, including the original value. "
              f"After evaluating {g['offspring']} children, I evicted the {g['offspring']} oldest incumbents as in "
              "Week 11 GA, slide 22. Earlier insertion breaks age and winner-fitness ties. Children start at age zero. "
              "Repeated configurations reuse matched fitness but each member has its own ID, age and weight in summaries."),
        ("figure", "population", f"Figure 1. All {len(history)} populations, including generation 0. The mean fitness "
                                   f"moves from {history[0]['mean_fitness']:.3f} to {history[-1]['mean_fitness']:.3f}. "
                                   f"The generation-{history[-1]['generation']} maximum is {selected['fitness']:.6f}."),
    ]
    roulette_rows = [["Fitness vector", "Seed", "Expected probabilities", "Observed probabilities"]]
    for item in algo["roulette"]:
        roulette_rows.append(["(" + comma(item["scores"]) + ")", str(item["seed"]),
                              ", ".join(f"{value:.4f}" for value in item["theoretical"]),
                              ", ".join(f"{value:.4f}" for value in item["empirical"])])
    p2 = [
        ("heading", "Edge cases"),
        ("table", [126, 158, 184], [
            ["Case", "Expected behavior and decision", "Measured evidence"],
            ["Zero or tied fitness", "Zero total uses uniform draws. Equal positive fitness gives equal weights.",
             f"All {len(algo['roulette'])} roulette arms met the {algo['tolerance']:.2f} tolerance."],
            ["Identical parents and duplicate chromosomes", "Draw with replacement. Crossover may copy genes. "
             "Keep distinct IDs and count all slots.", f"{algo['roulette'][0]['identical_parent_pairs']:,} identical-parent pairs "
             "with weighted roulette. Four duplicate slots shared one fitness call. Mean and maximum were both 0.5."],
            ["Missing activation", "Crossover inherits alleles. Activation reset draws from all three choices.",
             f"Tanh recovered in {objective['summary']['enabled']['recovered']}/12 mutation runs and "
             f"{objective['summary']['disabled']['recovered']}/12 crossover-only runs."],
            ["Age ties and strong incumbents", "Evict by birth then insertion ID. Newborns have age zero.",
             "IDs 0 and 1 were evicted. ID 0 scored 0.99 and remained the historical winner."],
            ["Batch endpoints and partial batch", "Uniform reset includes 16 and 1024. Retain the last batch.",
             f"Forced resets reached both ends. The pilot used final batches of {pilot['results'][0]['epochs'][0]['last_batch_size']} "
             f"and {pilot['results'][-1]['epochs'][0]['last_batch_size']}, respectively."],
            ["Constant classifier", "Use all ten digit F1s. Undefined classes contribute zero.",
             f"The all-zero predictor scored {metric['constant_macro_f1']:.8f} on the hand-calculation example."],
        ]),
        ("heading", "Roulette, crossover and replacement controls"),
        ("p", f"I predicted the probabilities below before drawing {algo['draws']:,} parents per arm. "
              f"Each empirical probability had to be within {algo['tolerance']:.2f} of theory. "
              f"The largest deviation was {max(row['max_error'] for row in algo['roulette']):.4f}, "
              "and the zero-weight individual in the first arm was never selected."),
        ("table", [101, 49, 159, 159], roulette_rows),
        ("p", "As predicted, (16, ReLU) × (1024, sigmoid) produced (16, sigmoid) and (1024, ReLU). "
              "In the controlled age transition, IDs 0–2 tied for oldest. Children 4 and 5 scored 0.20 and 0.30. "
              "The expected and observed survivors were IDs 2, 3, 4, 5 with ages 2, 1, 0, 0. The final tie "
              "at 0.75 went to ID 2. Historical winner ID 0 was evicted despite its 0.99 fitness."),
    ]
    opt_table = [["Mutation", "Tanh seen / final", "Mean final gap", "Mean best gap", "Mean unique"]]
    for key in ("disabled", "enabled"):
        row = objective["summary"][key]
        opt_table.append([key.capitalize(), f"{row['recovered']}/12 · {row['final_has_activation']}/12",
                          f"{row['mean_final_gap']:.5f}", f"{row['mean_best_gap']:.5f}",
                          f"{row['mean_unique_evaluated']:.2f}"])
    p3 = [
        ("heading", "Known-optimum search"),
        ("p", f"I used f(B, a) = c(a) − |B − 317|/2048, with c = 0.60, 0.70 and 1.00 for ReLU, sigmoid "
              f"and tanh. Enumeration of {objective['enumerated']:,} chromosomes found the unique optimum at "
              "(317, tanh) with a score of 1.000. Each seed 410–421 shared the same initial 12 ReLU/sigmoid "
              "members across arms (initial seed = search seed + 10,000) and 48 offspring attempts. I predicted "
              "zero tanh recovery with crossover alone, at least ten recoveries with mutation, smaller mean gaps "
              "and more distinct evaluations. Crossover alone can only inherit an activation already present."),
        ("table", [77, 99, 98, 98, 96], opt_table),
        ("p", f"The predictions {'matched' if objective['matched'] else 'did not match'} the measurements. "
              f"Mutation reached the exact optimum in {objective['summary']['enabled']['exact_visited']}/12 runs "
              f"and finished there in {objective['summary']['enabled']['exact_final']}/12. Gaps are measured from 1.000."),
        ("heading", "Whole-split F1 and label control"),
        ("p", f"For true counts (8, 1, 1, 0, …, 0) and all predictions equal to zero, only class 0 contributes. "
              f"Its F1 is 16/18 and the ten-class macro-F1 is 16/180. The measured value, "
              f"{metric['constant_macro_f1']:.8f}, matched. The 35-item batch check gave sizes 16, 16 and 3."),
        ("p", f"I predicted a validation F1 drop of at least {real_config['expected_minimum_drop']:.2f} when fitting labels "
              f"were permuted. Both arms used B=64, ReLU, {real_config['epochs']} epochs, the same initialization and "
              f"shuffle seeds, and the original validation labels. Permutation seed {real_config['permutation_seed']} "
              f"preserved every fitting count and left {labels['unchanged_labels']} examples with their original label. "
              f"Correct-label F1 was {labels['correct_labels']['validation']['macro_f1']:.6f}. Permuted-label F1 was "
              f"{labels['permuted_labels']['validation']['macro_f1']:.6f}. The measured drop of {labels['f1_drop']:.6f} "
              f"{'met' if labels['matched'] else 'missed'} the prediction. Each arm used "
              f"{labels['correct_labels']['updates']} updates and its own evaluation outside the GA cache."),
        ("figure", "coverage", f"Figure 2. Each dot marks one evaluated configuration. Rings indicate final-population "
                                 f"membership and the star marks the final winner. {historical_caption}"),
    ]
    p4 = [
        ("heading", "Coverage and final model"),
        ("p", f"The GA evaluated {len(points)}/3,027 configurations ({len(points) / 3027:.1%}), with "
              f"{activation_counts} unique ReLU/sigmoid/tanh configurations and {revisits} reused scores. "
              f"{batch_comparison}The final {g['population_size']} slots held {ending} distinct configurations. "
              f"Every original member was evicted. {best_comparison}"),
        ("p", f"The generation-{history[-1]['generation']} winner was ID {selected['id']} ({config_description}), with "
              f"validation macro-F1 {selected['fitness']:.6f}. I reinitialized and fit on all {together:,} development "
              f"images for {len(refit['epochs'])} epochs and {refit['updates']} updates. The final training macro-F1 was "
              f"{final_epoch['training_macro_f1']:.6f}. One evaluation of the frozen weights on the {test['metrics']['size']:,} "
              f"held-out digit images gave test macro-F1 {test['metrics']['macro_f1']:.6f}."),
        ("figure", "training", "Figure 3. Training macro-F1 uses predictions over the combined development set after every refit epoch."),
        ("heading", "Execution and reproduction"),
        ("p", f"Nomad placed the CPU runs on mlds-deepdish5 after its GPU plan found no device. Two-epoch pilots at "
              f"B = 16, 128, 1024 took {min(pilot_times):.3f}–{max(pilot_times):.3f} s and peaked at {pilot_rss:.2f} GiB RSS. "
              f"{pilot_comparison}The worst-pilot projection was {config['worst_pilot_extrapolation_seconds']:.1f} s, "
              "within the 30-minute limit for freezing the settings. The README gives the Nomad and test staging commands."),
        ("code", "python -m part1 inspect && python -m part1 controls\n"
                 "python -m part1 pilot && python -m part1 freeze\n"
                 "python -m part1 labels && python -m part1 search\n"
                 "python -m part1 refit && python -m part1 test\n"
                 "python -m part1 plots && python -m part1 report"),
        ("heading", "Three more months"),
        ("p", "I would measure rank correlation and top-k overlap across five stratified splits and five initialization "
              "seeds. I would compare batch sizes at matched updates and matched epochs, then compare GA with uniform "
              "random search across seeds at matched wall time and matched counts of trained configurations."),
    ]
    return [p1, p2, p3, p4]


def build(output):
    from PIL import Image as RasterImage
    import pymupdf
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

    folder = output / "report"
    folder.mkdir(exist_ok=True)
    pdf_path = folder / "part1.pdf"
    pages = document(output)
    styles = {
        "p": ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=13.2, spaceAfter=5),
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=22, leading=24, spaceAfter=7),
        "heading": ParagraphStyle("heading", fontName="Times-Bold", fontSize=14, leading=16,
                                 textColor=colors.HexColor("#164e56"), spaceBefore=4, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=12, leading=13, spaceAfter=7),
        "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=12, leading=13),
        "column": ParagraphStyle("column", fontName="Times-Bold", fontSize=12, leading=13,
                                  textColor=colors.white, alignment=TA_LEFT),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=12, leading=13, spaceAfter=6),
    }
    markdown = []
    flow = []
    for index, blocks in enumerate(pages):
        if index:
            flow.append(PageBreak())
        for kind, *content in blocks:
            if kind == "table":
                widths, rows = content
                table = Table([[Paragraph(escape(cell), styles["column" if i == 0 else "cell"])
                                for cell in row] for i, row in enumerate(rows)], colWidths=widths, repeatRows=1)
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#164e56")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#edf3f3"), colors.white]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                flow.extend([table, Spacer(1, 6)])
                markdown.append("\n".join(["| " + " | ".join(rows[0]) + " |",
                                           "| " + " | ".join(["---"] * len(rows[0])) + " |",
                                           *("| " + " | ".join(row) + " |" for row in rows[1:])]))
            elif kind == "figure":
                name, caption = content
                path = output / "figures" / f"{name}.png"
                with RasterImage.open(path) as raster:
                    width, height = raster.size
                picture = Image(str(path), width=424, height=424 * height / width)
                flow.extend([picture, Paragraph(escape(caption), styles["caption"])])
                markdown.append(f"![{caption}](../figures/{name}.png)\n\n*{caption}*")
            elif kind == "code":
                flow.append(Preformatted(content[0], styles["code"]))
                markdown.append(f"```bash\n{content[0]}\n```")
            else:
                flow.append(Paragraph(escape(content[0]).replace("\n", "<br/>"), styles[kind]))
                prefix = {"title": "# ", "heading": "## ", "p": ""}[kind]
                markdown.append(prefix + content[0])

    def footer(canvas, doc):
        canvas.setFont("Times-Roman", 12)
        canvas.setFillColor(colors.HexColor("#2d565e"))
        canvas.drawRightString(540, 49, str(doc.page))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                            topMargin=72, bottomMargin=72, title="MLDS 490 Assignment 4 — Part 1")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    (folder / "part1.md").write_text("\n\n".join(markdown) + "\n", encoding="utf-8")
    rendered = folder / "rendered"
    rendered.mkdir(exist_ok=True)
    with pymupdf.open(pdf_path) as pdf:
        for i, page in enumerate(pdf, 1):
            page.get_pixmap(matrix=pymupdf.Matrix(1.35, 1.35)).save(rendered / f"page-{i}.png")
        for path in rendered.glob("page-*.png"):
            if path.stem.removeprefix("page-").isdigit() and int(path.stem.removeprefix("page-")) > len(pdf):
                path.unlink()
    write_json(folder / "provenance.json", {"execution": execution(), "pdf_sha256": sha256(pdf_path),
               "source_hashes": {name: sha256(output / name) for name in (
                   "inspection.json", "official.json", "search.json", "refit.json", "final_test.json",
                   "validation_controls.json", "validation_labels.json")}})
