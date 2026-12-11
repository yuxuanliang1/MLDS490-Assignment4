"""Create the editable Part 2 section and combine it with the audited Part 1 PDF."""

from html import escape

from part1.io import read_json, sha256, write_json

from .__main__ import provenance


def score(value):
    return "Unresolved" if value is None else f"{value:.6f}"


def pair(genes):
    activation = {"relu": "ReLU", "sigmoid": "sigmoid", "tanh": "tanh"}[genes[1]]
    return f"{genes[0]}, {activation}"


def pages(args):
    output = args.output
    official = read_json(output / "official.json")
    config = official["config"]
    stop = config["stopping"]
    settings = config["search"]
    pilot = read_json(output / "pilot.json")
    search = read_json(output / "search.json")
    refit = read_json(output / "refit.json")
    comparison = read_json(output / "comparison.json")
    controls = read_json(output / "validation_controls.json")
    continuations = read_json(output / "continuation.json")
    panels = read_json(output / "figures" / "provenance.json")["observed_by_activation"]
    trials = search["trials"]
    winner = search["winner"]
    first = next(row for row in trials if row["converged"])
    cap_count = sum(row["initial_cap_event"] is not None for row in trials)
    unresolved = sum(not row["converged"] for row in trials)
    duplicates = len(search["duplicate_proposals"])
    initial_pilot_path = output / "initial_pilot.json"
    pilot_revision = ""
    if initial_pilot_path.exists():
        initial_pilot = read_json(initial_pilot_path)
        n = sum(not row["converged"] for row in initial_pilot["trials"])
        pilot_revision = f"The relative-only pilot left {n} fits unresolved and motivated the absolute tolerance. "
    pilot_text = ", ".join(f"({pair(row['pair'])}) at epoch {row['epochs']}" for row in pilot["trials"])
    minimum = next(row for row in trials if row["pair"] == [16, "relu"])
    maximum = next(row for row in trials if row["pair"] == [1024, "sigmoid"])

    intro = [
        ("title", "Part 2. Bayesian optimization"),
        ("heading", "Objective and convergence"),
        ("p", f"I reused the Part 1 split, pixel transform, 784–64–10 network and plain mini-batch SGD. "
              f"Each fit started with Xavier weights from seed {official['training']['seed']} and a fresh shuffle "
              f"stream at seed {official['training']['seed'] + 1}. At the stopping checkpoint I predicted every "
              "validation image and computed macro-F1 across all ten digits."),
        ("p", f"From epoch {stop['minimum_epochs']}, I compared mean training cross-entropy in two adjacent "
              f"{stop['window']}-epoch windows. A plateau required {stop['patience']} consecutive comparisons whose "
              f"absolute difference stayed within the larger of {stop['absolute_tolerance']:.4f} and "
              f"{stop['relative_tolerance']:.1%} of the older window mean. At epoch {stop['initial_cap']}, "
              f"unfinished fits kept their weights, SGD state and shuffle stream through at most epoch {stop['hard_cap']}. "
              "Scores from fits still unresolved at that cap were logged separately and excluded from the GP and selection."),
        ("p", f"{pilot_revision}The frozen-rule CPU pilot stopped {pilot_text}. The slowest took "
              f"{max(row['seconds'] for row in pilot['trials']):.1f} s. The worst-pilot estimate for "
              f"{settings['budget']} fits was {official['worst_pilot_projection_seconds']:.0f} s, within the 45-minute limit."),
        ("heading", "Surrogate and proposals"),
        ("p", f"BayesianOptimization {config['package_version']} used native integer batch sizes 16–1024 and "
              "one-hot encoded activations. The fixed Matérn-5/2 kernel used length scales 160 batch units and "
              "1 per category coordinate, with standardized targets and diagonal regularization 0.00001. "
              f"Expected Improvement used xi={settings['xi']:.2f} and ranked {settings['acquisition_samples']:,} legal "
              f"samples per adaptive proposal (seed {settings['seed']}). The first {len(settings['initial'])} points "
              "covered each activation. A duplicate proposal triggered one seeded draw from the remaining legal pairs. "
              "The highest converged score won, with the earliest trial breaking exact ties."),
        ("figure", "progress", f"Figure 4. BO progress across {len(trials)} unique fits. The dotted line ends the "
                                 f"initial design. The running best moved from {score(first['score'])} at trial "
                                 f"{first['trial']} to {score(winner['score'])} at trial {winner['trial']} (star). "
                                 "The full per-trial output is saved in progress.jsonl."),
    ]

    edge = controls["edge"]
    capped = controls["real_cap_trial"]
    objective = controls["objective"]
    seeds = len(objective["seeds"])
    n = objective["unique_budget"]
    prefix = [len(settings["initial"]), 12, n]
    opt_table = [["Method", *(f"Gap at {i}" for i in prefix), "Tanh winner", "Exact pair"]]
    for name in ("bo", "random"):
        row = objective["summary"][name]
        opt_table.append(["BO" if name == "bo" else "Uniform random",
                          *(f"{row['mean_gaps'][i - 1]:.6f}" for i in prefix),
                          f"{row['chose_activation']}/{seeds}", f"{row['exact_pair']}/{seeds}"])
    validation = [
        ("heading", "Edge cases"),
        ("table", [98, 165, 205], [
            ["Case", "Expected behavior and decision", "Measured evidence"],
            ["Batch endpoints", "16 and 1024 are legal integers. SGD keeps the tail batch.",
             f"Trials {minimum['trial']} and {maximum['trial']} used final batch sizes "
             f"{minimum['epoch_log'][0]['last_batch_size']} and {maximum['epoch_log'][0]['last_batch_size']}, "
             f"with {minimum['updates']:,} and {maximum['updates']:,} updates."],
            ["Categorical genes", "ReLU, sigmoid and tanh are distinct native categories.",
             f"The GP registered {panels['relu']['count']}, {panels['sigmoid']['count']} and "
             f"{panels['tanh']['count']} converged trials, respectively."],
            ["Duplicate suggestion", "An evaluated pair is skipped. Draw once from the unseen set.",
             f"The forced duplicate (16, ReLU) was replaced by ({pair(edge['fallback_pair'])}). "
             f"The real search skipped {duplicates} duplicate proposals."],
            ["Tied objective", "Equal valid scores may coexist. Earliest trial wins.",
             f"Three 0.5 scores were registered in the controlled test. Trial {edge['tie_winner']['trial']} won."],
            ["Epoch cap", "Continue from the same state at the first cap. Exclude unresolved hard-cap scores.",
             f"{cap_count} official fits crossed the first cap and {unresolved} remained unresolved. "
             f"A short-cap digit control stopped at epoch {capped['epochs']} with unregistered F1 {capped['capped_score']:.4f}."],
            ["Interrupted trial", "Restore acquired observations and the pending proposal.",
             f"An interruption at trial {edge['resume']['interrupted_trial']} replayed the same pair and matched "
             "the complete uninterrupted observation sequence."],
        ]),
        ("heading", "Known optimum and random-search control"),
        ("p", f"I enumerated all {objective['space_size']:,} mixed pairs on a smooth synthetic objective with "
              "one Gaussian bump per activation. The global optimum was (317, tanh) with score 1.000000. "
              f"Across seeds {objective['seeds'][0]}–{objective['seeds'][-1]}, the production BO driver began with "
              f"the same six anchors as the official run. The uniform arm sampled {n} pairs without replacement "
              f"from the whole domain. Both arms spent {n} unique evaluations. I predicted a lower final mean gap "
              "for BO and at least as many tanh winners."),
        ("table", [107, 76, 74, 74, 70, 67], opt_table),
        ("p", f"The prediction {'matched' if objective['matched'] else 'missed'} the measured results. The table "
              "gives mean best-so-far gaps at the specified evaluation counts and outcomes at the budget. "
              f"BO visited tanh on {objective['summary']['bo']['visited_activation']}/{seeds} seeds and random search "
              f"on {objective['summary']['random']['visited_activation']}/{seeds}. This comparison includes the fixed "
              "BO design, and the smooth synthetic objective favors a smooth surrogate."),
    ]
    extension = [["Configuration", "Stop epoch", "Loss at stop to later", "Validation F1 at stop to later", "F1 change"]]
    for role in ("selected_bo", "slow"):
        row = continuations[role]
        extra = row["continuation"]
        extension.append([pair(row["pair"]), str(row["epochs"]),
                          f"{row['stop_window_loss']:.5f} to {extra['final_window_loss']:.5f}",
                          f"{row['validation']['macro_f1']:.6f} to {extra['validation']['macro_f1']:.6f}",
                          f"{extra['macro_f1_change']:+.6f}"])
    checks = [continuations[role]["within_predeclared_tolerances"] for role in ("selected_bo", "slow")]
    if all(checks):
        extension_interpretation = "Both cases met the stability thresholds, supporting this checkpoint rule on the two tested trajectories."
    else:
        chosen_delta = continuations["selected_bo"]["continuation"]["relative_window_loss_change"]
        slow_delta = continuations["slow"]["continuation"]["relative_window_loss_change"]
        extension_interpretation = (f"{sum(checks)} of two cases met both thresholds. Relative loss changed by "
                                    f"{chosen_delta:+.1%} and {slow_delta:+.1%}. The slow pair's F1 also moved beyond "
                                    "the tolerance, supporting a checkpoint-specific interpretation of the validation scores.")
    settings_val = config["validation"]
    widest_category = max(panels, key=lambda name: panels[name]["max_grid_sd"])
    widest = panels[widest_category]
    crossed_caption = "Crosses show capped, unregistered scores. " if unresolved else ""
    capped_region = ""
    if unresolved:
        capped_batches = [row["pair"][0] for row in trials if not row["converged"] and row["pair"][1] == "relu"]
        if capped_batches:
            capped_region = (f"ReLU had {len(capped_batches)} unregistered fits at batches "
                             f"{min(capped_batches)}–{max(capped_batches)}. Those attempts leave the GP dependent on "
                             "the surrounding converged trials in that region. ")
    surrogate = [
        ("heading", "Did the loss plateau hold up?"),
        ("p", f"I replayed the stopping checkpoints and then continued the selected pair and the predeclared slow "
              f"pair ({pair(settings_val['slow'])}) for {settings_val['continuation_epochs']} more epochs without "
              "resetting the optimizer or shuffle stream. Both stopping traces matched the official runs. "
              f"I expected an absolute validation F1 change of at most {settings_val['material_f1_change']:.3f} and "
              f"an absolute relative training-loss change of at most {settings_val['material_loss_relative_change']:.0%}. "
              f"Losses in the table use the last {stop['window']} epochs at each checkpoint."),
        ("table", [100, 62, 104, 132, 70], extension),
        ("p", f"{extension_interpretation} The continuations were held outside the optimization and winner selection."),
        ("heading", "What the Gaussian process inferred"),
        ("figure", "surrogate", f"Figure 5. Posterior mean and one posterior standard deviation after fitting all "
                                  f"{len(search['registered'])} converged observations. Dots are observed validation F1 "
                                  f"and the star marks the selected pair. {crossed_caption}The band shows model uncertainty."),
        ("p", f"Observed points constrain the mean and shrink the band locally. The largest grid standard "
              f"deviation was {widest['max_grid_sd']:.4f} at batch {widest['largest_sd_batch']} for "
              f"{widest_category}, where the estimate relies on the kernel and distant observations. {capped_region}The band "
              "reflects GP uncertainty under one split, one seed and the fixed kernel."),
    ]

    ga, bo = comparison["ga"], comparison["bo"]
    ga_matched = f"{score(ga['matched_validation_macro_f1'])} ({ga['matched_epochs']} epochs)"
    if ga["matched_capped_macro_f1"] is not None:
        ga_matched = f"Unresolved at {ga['matched_epochs']}, capped F1 {ga['matched_capped_macro_f1']:.6f}"
    test_delta = bo["test_macro_f1"] - ga["test_macro_f1"]
    table = [["Measurement", "Genetic algorithm", "Bayesian optimization"],
             ["Selected batch and activation", pair(ga["pair"]), pair(bo["pair"])],
             ["Official validation macro-F1", f"{score(ga['validation_macro_f1'])} (8 epochs)",
              f"{score(bo['validation_macro_f1'])} (plateau)"],
             ["Matched plateau validation F1", ga_matched,
              f"{score(bo['validation_macro_f1'])} ({bo['matched_epochs']} epochs)"],
             ["Held-out test macro-F1", score(ga["test_macro_f1"]), score(bo["test_macro_f1"])],
             ["Unique official fits", str(ga["unique_model_fits"]), str(bo["unique_model_fits"])],
             ["Total search SGD updates", f"{ga['search_updates']:,}", f"{bo['search_updates']:,}"]]
    final = [
        ("heading", "Final refit and comparison"),
        ("table", [164, 152, 152], table),
        ("p", f"I verified GA against the saved final population and test artifacts. Its original validation "
              f"used eight epochs, and the matched result is from a separate plateau fit. Both final models ran "
              f"16 refit epochs on all {refit['training_size']:,} training digits. BO used {refit['updates']:,} refit updates "
              f"and scored {test_delta:+.6f} above GA on the same {comparison['test_size']:,} test digits."),
        ("figure", "training", f"Figure 6. Macro-F1 on all combined training digits after each BO refit epoch. "
                                 f"It ended at {refit['epochs'][-1]['training_macro_f1']:.6f}."),
        ("p", "In these single runs, BO spent fewer fits and more SGD updates under its longer protocol. "
              "The GP assumes smoothness and shares information across activations. EI needed sequential "
              "observations, while GA can evaluate offspring in parallel within a generation."),
        ("heading", "Reproduction on deepdish5"),
        ("p", "Nomad ran on mlds-deepdish5 CPU after its GPU plan found no device. The Part 2 README gives "
              "allocation commands and held-out staging order."),
        ("code", "python -m part2 pilot && python -m part2 freeze\n"
                 "python -m part2 controls && python -m part2 search\n"
                 "python -m part2 refit && python -m part2 diagnostics\n"
                 "python -m part2 test\n"
                 "python -m part2 plots && python -m part2 report"),
        ("heading", "Three more months"),
        ("p", "I would compare BO, GA and random search across several splits and seeds at matched SGD updates and "
              "wall time. I would vary kernel scales and estimate calibration on withheld trials, then repeat the "
              "continuation test across batch sizes and compare sequential EI with batch proposals."),
    ]
    return [intro, validation, surrogate, final]


def build(args, device):
    from PIL import Image as RasterImage
    import pymupdf
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

    output = args.output
    folder = output / "report"
    folder.mkdir(exist_ok=True)
    ga_pdf = args.ga / "report" / "part1.pdf"
    with pymupdf.open(ga_pdf) as source:
        page_offset = len(source)
    styles = {
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=22, leading=23, spaceAfter=6),
        "heading": ParagraphStyle("heading", fontName="Times-Bold", fontSize=14, leading=16, spaceBefore=4,
                                  spaceAfter=5, textColor=colors.HexColor("#164e56")),
        "p": ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=13.2, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=12, leading=13, spaceAfter=6),
        "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=12, leading=13),
        "column": ParagraphStyle("column", fontName="Times-Bold", fontSize=12, leading=13, textColor=colors.white),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=12, leading=13, spaceAfter=5),
    }
    flow, markdown = [], []
    for i, blocks in enumerate(pages(args)):
        if i:
            flow.append(PageBreak())
        for kind, *content in blocks:
            if kind == "table":
                widths, rows = content
                body = [[Paragraph(escape(cell), styles["column" if j == 0 else "cell"]) for cell in row]
                        for j, row in enumerate(rows)]
                table = Table(body, colWidths=widths, repeatRows=1, style=TableStyle([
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
                draw_width = 446 if name == "surrogate" else 421
                flow.extend([Image(str(path), width=draw_width, height=draw_width * height / width),
                             Paragraph(escape(caption), styles["caption"])])
                markdown.append(f"![{caption}](../figures/{name}.png)\n\n*{caption}*")
            elif kind == "code":
                flow.append(Preformatted(content[0], styles[kind]))
                markdown.append(f"```bash\n{content[0]}\n```")
            else:
                flow.append(Paragraph(escape(content[0]), styles[kind]))
                markdown.append({"title": "# ", "heading": "## ", "p": ""}[kind] + content[0])

    def footer(canvas, doc):
        canvas.setFont("Times-Roman", 12)
        canvas.setFillColor(colors.HexColor("#2d565e"))
        canvas.drawRightString(540, 49, str(doc.page + page_offset))

    part2_pdf = folder / "part2.pdf"
    doc = SimpleDocTemplate(str(part2_pdf), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                            topMargin=72, bottomMargin=72, title="MLDS 490 Assignment 4 - Part 2")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    text = "\n\n".join(markdown) + "\n"
    (folder / "part2.md").write_text(text, encoding="utf-8")
    part1_text = (args.ga / "report" / "part1.md").read_text(encoding="utf-8")
    (folder / "assignment4.md").write_text(part1_text.replace("](../figures/", "](../../results/figures/")
                                            + "\n\n" + text, encoding="utf-8")
    combined_path = folder / "assignment4.pdf"
    rendered = folder / "rendered"
    rendered.mkdir(exist_ok=True)
    with pymupdf.open() as combined, pymupdf.open(ga_pdf) as ga, pymupdf.open(part2_pdf) as bo:
        combined.insert_pdf(ga)
        combined.insert_pdf(bo)
        combined.set_metadata({"title": "MLDS 490 Assignment 4 - AutoML"})
        combined.set_toc([[1, "Part 1. Genetic algorithm", 1], [1, "Part 2. Bayesian optimization", page_offset + 1]])
        combined.save(combined_path)
        for i, page in enumerate(combined, 1):
            page.get_pixmap(matrix=pymupdf.Matrix(1.35, 1.35)).save(rendered / f"page-{i}.png")
        for path in rendered.glob("page-*.png"):
            number = path.stem.removeprefix("page-")
            if number.isdigit() and int(number) > len(combined):
                path.unlink()
    write_json(folder / "provenance.json", {"execution": provenance(device), "combined_pdf_sha256": sha256(combined_path),
               "part2_pdf_sha256": sha256(part2_pdf), "part1_pdf_sha256": sha256(ga_pdf),
               "comparison_sha256": sha256(output / "comparison.json")})
