"""Turn the individual runs in results/ into the comparison artifacts.

Usage:
    python compare.py                    # summary.md + comparison.png from existing JSONs
    python compare.py --data-efficiency  # ALSO retrain nb and bert at several train sizes

The plain mode just reads whatever results/*.json already exist, so it's instant.

`--data-efficiency` is the slow one: it retrains both models at each train size in
DATA_EFFICIENCY_SIZES to answer the question the headline table can't — *how does
each approach behave as labelled data gets scarce?* That's the sharpest
distinction between the two eras, so it gets its own figure. It calls
`train.run()` directly (same code path as `train.py`, with save=False so the
smaller runs don't overwrite the headline JSONs).
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import run

# Train sizes for the sweep. Spans two orders of magnitude so the low-data end
# (where the bag-of-words model is competitive) is visible alongside the
# high-data end (where pretraining pays off).
DATA_EFFICIENCY_SIZES = [100, 500, 2000, 10000]

# Fewer epochs than the headline bert run: this sweep fine-tunes DistilBERT four
# times, so it dominates total runtime.
SWEEP_BERT_EPOCHS = 2

# Display names and a stable ordering (classical first, then neural).
LABELS = {
    "nb": "TF-IDF + Naive Bayes",
    "logreg": "TF-IDF + Logistic Regression",
    "bert": "DistilBERT (fine-tuned)",
}
ORDER = ["nb", "logreg", "bert"]

PROS_CONS = {
    "nb": (
        "**TF-IDF + Naive Bayes** — fits in about a second on a CPU, the fitted "
        "weights are directly readable (you can list the most positive and most "
        "negative terms), and it degrades gracefully when labelled data is scarce. "
        "The cost is a hard accuracy ceiling: a bag of words has no notion of "
        "context, so negation, sarcasm and long-range structure are invisible to it."
    ),
    "logreg": (
        "**TF-IDF + Logistic Regression** — the same hand-crafted features with a "
        "discriminative linear classifier instead of a generative one. It relaxes "
        "Naive Bayes' independence assumption and usually buys a point or two of "
        "accuracy for the same negligible training cost, but it inherits the same "
        "bag-of-words ceiling."
    ),
    "bert": (
        "**DistilBERT (fine-tuned)** — starts from a Transformer that has already "
        "learned English from a large corpus, so self-attention gives it the "
        "context that the bag-of-words models lack, and it reaches the highest "
        "accuracy. The costs are real: ~67M parameters to store, a GPU and minutes "
        "(not seconds) to fine-tune, per-review inference that is orders of "
        "magnitude more expensive, and effectively no interpretability."
    ),
}


def load_results(results_dir="results"):
    """Read the per-run results/*.json files into a dict keyed by model name.

    Files without a "model" key (data_efficiency.json) are sweep output, not a
    single run, so they're skipped rather than added to the table.
    """
    results = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            data = json.load(f)
        if "model" in data:
            results[data["model"]] = data
    return results


def sorted_models(results):
    """Known models in a stable order, then anything unexpected alphabetically."""
    known = [m for m in ORDER if m in results]
    return known + sorted(m for m in results if m not in ORDER)


def format_size(result):
    """Human-readable 'size' column — the two model families aren't comparable."""
    n = result["num_parameters"]
    if n is None:
        return "—"
    if result["model"] == "bert":
        return f"{n / 1e6:.1f}M parameters"
    return f"{n:,} TF-IDF features"


def write_summary(results, out_path="results/summary.md"):
    """Write the metrics table + per-model pros/cons + embedded plots."""
    models = sorted_models(results)
    any_result = results[models[0]]

    lines = [
        "# Results",
        "",
        "IMDB binary sentiment classification. Every model is fitted on a shuffled "
        f"subset of the **train** split ({any_result['train_size']:,} reviews) and scored on a "
        f"fixed held-out slice of the **test** split ({any_result['test_size']:,} reviews) that is "
        "identical across all runs. Device: Apple MPS. Seed 42.",
        "",
        "| Model | Params / size | Train time | Test accuracy | Macro-F1 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for m in models:
        r = results[m]
        lines.append(
            f"| {LABELS.get(m, m)} | {format_size(r)} | {r['train_seconds']:.1f}s | "
            f"{r['test_accuracy']:.2%} | {r['test_macro_f1']:.4f} |"
        )

    lines += ["", "## Pros and cons", ""]
    for m in models:
        lines.append(f"- {PROS_CONS.get(m, '')}")

    lines += ["", "## Plots", ""]
    if os.path.exists("results/comparison.png"):
        lines += ["Test accuracy by model:", "", "![Model comparison](comparison.png)", ""]
    if os.path.exists("results/data_efficiency.png"):
        lines += [
            "Accuracy vs. training-set size — the key comparison. Naive Bayes is "
            "competitive when labels are scarce; DistilBERT pulls away as data grows:",
            "",
            "![Data efficiency](data_efficiency.png)",
            "",
        ]
    if os.path.exists("results/bert_curve.png"):
        lines += ["DistilBERT fine-tuning curve:", "", "![BERT curve](bert_curve.png)", ""]

    lines.append("Raw numbers for each run are in the matching `*.json` files.")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


def save_comparison_chart(results, out_path="results/comparison.png"):
    """Bar chart of test accuracy per model."""
    models = sorted_models(results)
    accuracies = [100.0 * results[m]["test_accuracy"] for m in models]
    names = [LABELS.get(m, m).replace(" + ", "\n+ ").replace(" (", "\n(") for m in models]
    colors = ["tab:orange" if m != "bert" else "tab:blue" for m in models]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, accuracies, color=colors)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.4, f"{acc:.1f}%", ha="center")

    ax.set_ylabel("test accuracy (%)")
    # Start the axis below the lowest bar rather than at 0 so the gap is legible,
    # and leave headroom for the value labels.
    ax.set_ylim(min(accuracies) - 8, min(100, max(accuracies) + 5))
    ax.set_title("IMDB sentiment: test accuracy by model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")


def run_data_efficiency(test_size, sizes=None, out_path="results/data_efficiency.png"):
    """Retrain nb and bert at each train size, then plot accuracy vs. train size."""
    sizes = sizes or DATA_EFFICIENCY_SIZES
    curves = {"nb": [], "bert": []}

    for model_name in ("nb", "bert"):
        for n in sizes:
            print(f"\n--- data-efficiency: {model_name} @ train_size={n} ---")
            result = run(
                model_name,
                train_size=n,
                test_size=test_size,
                epochs=SWEEP_BERT_EPOCHS if model_name == "bert" else None,
                save=False,          # don't clobber the headline results/<model>.json
                verbose=True,
            )
            curves[model_name].append(100.0 * result["test_accuracy"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, curves["nb"], "o-", color="tab:orange", label=LABELS["nb"])
    ax.plot(sizes, curves["bert"], "s-", color="tab:blue", label=LABELS["bert"])
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:,}" for n in sizes])
    ax.set_xlabel("training reviews (log scale)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"Data efficiency (scored on the same {test_size:,} held-out reviews)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\nWrote {out_path}")

    # Keep the raw sweep numbers so the write-up can quote them without a rerun.
    sweep_path = "results/data_efficiency.json"
    with open(sweep_path, "w") as f:
        json.dump(
            {
                "task": "imdb-sentiment",
                "test_size": test_size,
                "bert_epochs": SWEEP_BERT_EPOCHS,
                "train_sizes": sizes,
                "test_accuracy": {m: [a / 100.0 for a in accs] for m, accs in curves.items()},
            },
            f,
            indent=2,
        )
    print(f"Wrote {sweep_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare the IMDB sentiment runs.")
    parser.add_argument(
        "--data-efficiency",
        action="store_true",
        help="retrain nb and bert at several train sizes (slow: fine-tunes DistilBERT 4x)",
    )
    parser.add_argument("--test-size", type=int, default=5000, help="held-out test size for the sweep")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    if args.data_efficiency:
        run_data_efficiency(args.test_size)

    results = load_results()
    if not results:
        raise SystemExit("No results/*.json found — run train.py first.")

    save_comparison_chart(results)
    write_summary(results)


if __name__ == "__main__":
    main()
