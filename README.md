# ai-midterm-summer-2026

Midterm — **NLP: binary sentiment classification on IMDB movie reviews**, comparing
a pre-Deep-Learning solution against a neural one.

Two eras of NLP, same task and same test set:

1. **Classical (pre-DL):** TF-IDF bag-of-words features + **Multinomial Naive Bayes**
   (with **Logistic Regression** as an optional second classical baseline).
2. **Neural:** a fine-tuned **DistilBERT** Transformer.

Every model is fitted on a shuffled subset of the **train** split and evaluated on a
fixed held-out slice of the **test** split — never the other way around. The IMDB
splits are stored sorted by label, so the code always shuffles with a fixed seed
*before* subsetting (otherwise a subset would contain a single class).

Dataset sources:
- [Hugging Face `stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb)
- [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011)

## Project layout

```
.
├── models.py          # both solutions: classical (sklearn Pipeline) + neural (DistilBERT)
├── train.py           # loads IMDB, trains a chosen model, tests it, saves results/
├── compare.py         # results/*.json -> summary.md, comparison chart, data-efficiency plot
├── requirements.txt
└── results/           # metrics JSON + plots for each run
```

## Setup

```bash
pip install -r requirements.txt
```

IMDB (~130 MB) and the `distilbert-base-uncased` checkpoint are downloaded
automatically the first time you train.

## How to run

Each model is one command:

```bash
python train.py --model nb          # classical: TF-IDF + Naive Bayes
python train.py --model logreg      # classical: TF-IDF + Logistic Regression
python train.py --model bert        # neural: fine-tune DistilBERT
```

Useful flags:
- `--model {nb,logreg,bert}` — which solution to train.
- `--subset N` — training-set size (default 5000), drawn from the shuffled train split.
- `--test-size N` — held-out test size (default 5000), constant across all runs.
- `--epochs N`, `--lr`, `--batch-size`, `--max-len` — `bert` only.

Then build the comparison artifacts:

```bash
python compare.py                    # results/summary.md + results/comparison.png
python compare.py --data-efficiency  # ALSO retrains nb and bert at 4 train sizes (slow)
```

Each run writes `results/<model>.json`; `bert` additionally writes
`results/bert_curve.png`.

## Results

Trained on 5,000 shuffled IMDB train reviews, evaluated on the same 5,000 held-out
test reviews (Apple MPS, seed 42; DistilBERT: 3 epochs, AdamW lr 2e-5, batch 16,
max 256 word-pieces):

| Model                        | Params / size          | Train time | Test accuracy | Macro-F1 |
| ---------------------------- | ---------------------- | ---------: | ------------: | -------: |
| TF-IDF + Naive Bayes         | 50,000 TF-IDF features |      1.1 s |        83.64% |   0.8363 |
| TF-IDF + Logistic Regression | 50,000 TF-IDF features |      1.1 s |        85.02% |   0.8501 |
| DistilBERT (fine-tuned)      | 66.9M parameters       |   1,042.0 s |        89.58% |   0.8957 |

DistilBERT wins by **5.9 accuracy points** over Naive Bayes, but costs roughly
**930× more training time** and ~670× more parameters (66.9M weights against the
~100k log-probabilities Naive Bayes stores). The classical models fit in about a
second on a CPU and stay far more interpretable, which is exactly the trade-off the
write-up examines.

Accuracy vs. training-set size (both models scored on the same 5,000 held-out
reviews; DistilBERT 2 epochs per point) is the sharpest distinction between the two
approaches:

| Training reviews | 100 | 500 | 2,000 | 10,000 |
| ---------------- | ---: | ---: | ---: | ---: |
| TF-IDF + Naive Bayes | 66.94% | 78.48% | 82.06% | 84.56% |
| DistilBERT (fine-tuned) | 50.20% | 79.30% | 88.46% | 89.96% |

![Accuracy vs. training-set size](results/data_efficiency.png)

The ranking reverses at the low end: with only 100 labelled reviews DistilBERT gets
just 14 gradient steps and collapses to predicting a single class (50.20%), while
Naive Bayes still reaches 66.94%. The two cross over around 500 reviews.

See [results/summary.md](results/summary.md) for the full comparison and all plots.
