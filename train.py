"""Train and test one IMDB sentiment classifier.

Usage:
    python train.py --model nb          # classical: TF-IDF + Naive Bayes
    python train.py --model logreg      # classical: TF-IDF + Logistic Regression
    python train.py --model bert        # neural: fine-tune DistilBERT

The script:
  1. loads IMDB (train split for training, test split for evaluation),
  2. trains the chosen model on a subset of the train split,
  3. measures accuracy + macro-F1 on a fixed held-out slice of the test split,
  4. saves the results (numbers, and for bert a training-curve plot) into results/.

`run()` is the reusable entry point: it trains one model at one train size and
returns the metrics dict. `main()` is a thin argparse wrapper around it, and
`compare.py --data-efficiency` imports `run()` directly rather than shelling out.
"""

import argparse
import json
import os
import random
import time

import matplotlib

matplotlib.use("Agg")  # non-interactive backend so plots save to file without a display
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

from models import build_classical, build_neural

# The seed used to shuffle IMDB before subsetting. Deliberately a separate
# constant from --seed (which controls *training* randomness): the train/test
# slices must be byte-for-byte identical across every run and every
# data-efficiency point, otherwise the models would be scored on different
# test data and the comparison would be meaningless.
DATA_SEED = 42

# Default number of fine-tuning epochs for the neural model. The classical
# models are fitted in one shot, so epochs don't apply to them.
DEFAULT_BERT_EPOCHS = 3

CLASSICAL_MODELS = ("nb", "logreg")


def get_device() -> torch.device:
    """Prefer Apple's MPS GPU, otherwise fall back to CUDA, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seeds(seed: int) -> None:
    """Seed every source of randomness we touch, for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clean(text: str) -> str:
    """IMDB reviews are scraped HTML, so they contain stray <br /> tags."""
    return text.replace("<br />", " ")


def load_split(split: str, size: int):
    """Return (texts, labels) for `size` examples of an IMDB split.

    The raw IMDB splits are *sorted by label* — all 12,500 negatives, then all
    12,500 positives. Taking the first N rows would therefore hand back a single
    class and silently break training (the classifier would score ~50% and look
    merely bad rather than broken). So we always shuffle with a fixed seed
    first, then take the subset, then assert the result is roughly balanced.
    """
    ds = load_dataset("stanfordnlp/imdb")[split]
    if size > len(ds):
        raise ValueError(f"Requested {size} rows but IMDB '{split}' has only {len(ds)}.")

    subset = ds.shuffle(seed=DATA_SEED).select(range(size))
    texts = [clean(t) for t in subset["text"]]
    labels = list(subset["label"])

    positive_fraction = sum(labels) / len(labels)
    assert 0.4 < positive_fraction < 0.6, (
        f"{split} subset is {positive_fraction:.1%} positive — expected ~50%. "
        "Did the shuffle-before-subset step get dropped?"
    )
    return texts, labels


class ReviewDataset(torch.utils.data.Dataset):
    """Wraps already-tokenized reviews so a DataLoader can batch them."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_one_epoch(model, loader, optimizer, device):
    """Run one full pass over the training data; return the average loss.

    HuggingFace models compute the loss themselves when you pass `labels`, so
    there's no separate criterion here — otherwise this is the same
    zero_grad -> forward -> backward -> step loop as any PyTorch model.
    """
    model.train()
    running_loss = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()             # clear gradients from the previous step
        outputs = model(**batch)          # forward pass -> loss + class scores
        outputs.loss.backward()           # backprop -> gradients
        optimizer.step()                  # update weights

        running_loss += outputs.loss.item() * batch["labels"].size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Predict on a dataset (no weight updates); return (accuracy, macro-F1)."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.tolist())
    return accuracy_score(all_labels, all_preds), f1_score(all_labels, all_preds, average="macro")


def save_curve(history, run_name, out_path):
    """Plot train loss + test accuracy over epochs and save to a PNG."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(7, 4))

    ax1.plot(epochs, history["train_loss"], "o-", color="tab:red", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    # Accuracy is stored as a 0-1 fraction; show it as a percentage.
    ax2.plot(epochs, [100.0 * a for a in history["test_acc"]], "s-", color="tab:blue")
    ax2.set_ylabel("test accuracy (%)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    plt.title(f"{run_name}: training curve")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run(
    model_name: str,
    train_size: int = 5000,
    test_size: int = 5000,
    epochs: int | None = None,
    seed: int = 42,
    lr: float = 2e-5,
    batch_size: int = 16,
    max_len: int = 256,
    save: bool = True,
    verbose: bool = True,
) -> dict:
    """Train one model at one train size and return its metrics.

    This is the single place training happens. `main()` wraps it for the CLI and
    `compare.py --data-efficiency` calls it in a loop over train sizes, so the
    two paths can never drift apart.

    `save=False` skips writing results/<model>.json — the sweep trains the same
    model names at smaller train sizes and must not clobber the headline runs.

    Accuracy and macro-F1 are returned as 0-1 fractions (sklearn's convention);
    they're formatted as percentages for display in tables and plots.
    """
    set_seeds(seed)

    # Both the train and test slices come from the shuffled splits. The test
    # slice is identical for every model and every train size.
    train_texts, train_labels = load_split("train", train_size)
    test_texts, test_labels = load_split("test", test_size)

    if verbose:
        print(f"Run '{model_name}' | train={train_size} | test={test_size} (held out)")

    if model_name in CLASSICAL_MODELS:
        metrics = _run_classical(model_name, train_texts, train_labels, test_texts, test_labels, verbose)
    elif model_name == "bert":
        metrics = _run_bert(
            train_texts, train_labels, test_texts, test_labels,
            epochs=epochs or DEFAULT_BERT_EPOCHS,
            lr=lr, batch_size=batch_size, max_len=max_len, verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: nb, logreg, bert.")

    result = {
        "model": model_name,
        "task": "imdb-sentiment",
        "train_size": train_size,
        "test_size": test_size,
        **metrics,
    }

    if verbose:
        print(
            f"\nDone. Test accuracy: {result['test_accuracy']:.2%} | "
            f"macro-F1: {result['test_macro_f1']:.4f} | "
            f"train time: {result['train_seconds']:.1f}s"
        )

    if save:
        os.makedirs("results", exist_ok=True)
        json_path = os.path.join("results", f"{model_name}.json")
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)
        saved = [json_path]

        # Only the neural model has epochs, so only it gets a training curve.
        if result["history"]:
            curve_path = os.path.join("results", f"{model_name}_curve.png")
            save_curve(result["history"], model_name, curve_path)
            saved.append(curve_path)

        if verbose:
            print("Saved " + " and ".join(saved))

    return result


def _run_classical(kind, train_texts, train_labels, test_texts, test_labels, verbose):
    """Fit the TF-IDF pipeline on the train subset, score it on the test slice."""
    pipeline = build_classical(kind)

    start = time.perf_counter()
    pipeline.fit(train_texts, train_labels)   # vectorizer is fitted on TRAIN ONLY
    train_seconds = time.perf_counter() - start

    # .transform (not .fit_transform) on test: the vocabulary and IDF weights
    # come from the training data, so no test information leaks into the model.
    preds = pipeline.predict(test_texts)
    accuracy = accuracy_score(test_labels, preds)
    macro_f1 = f1_score(test_labels, preds, average="macro")

    # A bag-of-words model has no "parameters" in the neural sense; its size is
    # driven by how many terms ended up in the fitted vocabulary.
    vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    if verbose:
        print(f"Fitted vocabulary: {vocab_size:,} TF-IDF features.")

    return {
        "epochs": 1,
        "num_parameters": vocab_size,
        "train_seconds": train_seconds,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "history": {},
    }


def _run_bert(train_texts, train_labels, test_texts, test_labels, epochs, lr, batch_size, max_len, verbose):
    """Fine-tune DistilBERT end-to-end with an explicit AdamW training loop."""
    device = get_device()
    model, tokenizer = build_neural()
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"device={device.type} | epochs={epochs} | batch={batch_size} | max_len={max_len} | lr={lr}")
        print(f"DistilBERT has {n_params:,} trainable parameters.\n")

    # Truncate/pad every review to a fixed length so batches stack cleanly.
    # 256 word-pieces cuts off long reviews, which is a real accuracy cost but
    # keeps fine-tuning on a laptop GPU to minutes rather than hours.
    def encode(texts):
        return tokenizer(
            texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt"
        )

    train_loader = torch.utils.data.DataLoader(
        ReviewDataset(encode(train_texts), train_labels), batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        ReviewDataset(encode(test_texts), test_labels), batch_size=batch_size, shuffle=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = {"train_loss": [], "test_acc": []}
    train_seconds = 0.0
    for epoch in range(1, epochs + 1):
        # Time the optimisation only, not the evaluation pass, so this number is
        # comparable with the classical model's fit time.
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        train_seconds += time.perf_counter() - start

        accuracy, macro_f1 = evaluate(model, test_loader, device)
        history["train_loss"].append(train_loss)
        history["test_acc"].append(accuracy)
        if verbose:
            print(
                f"epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
                f"test acc {accuracy:.2%} | macro-F1 {macro_f1:.4f}"
            )

    # Report the final epoch rather than the best one: picking the best epoch
    # would let the test set influence model selection, which it must not.
    return {
        "epochs": epochs,
        "num_parameters": n_params,
        "train_seconds": train_seconds,
        "test_accuracy": history["test_acc"][-1],
        "test_macro_f1": macro_f1,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Train an IMDB sentiment classifier.")
    parser.add_argument("--model", choices=["nb", "logreg", "bert"], required=True)
    parser.add_argument("--subset", type=int, default=5000, help="train-set size")
    parser.add_argument("--test-size", type=int, default=5000, help="held-out test size")
    parser.add_argument("--epochs", type=int, default=None, help="bert only; default 3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5, help="bert only")
    parser.add_argument("--batch-size", type=int, default=16, help="bert only")
    parser.add_argument("--max-len", type=int, default=256, help="bert only; word-pieces per review")
    args = parser.parse_args()

    run(
        args.model,
        train_size=args.subset,
        test_size=args.test_size,
        epochs=args.epochs,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )


if __name__ == "__main__":
    main()
