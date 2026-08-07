# Results

IMDB binary sentiment classification. Every model is fitted on a shuffled subset of the **train** split (5,000 reviews) and scored on a fixed held-out slice of the **test** split (5,000 reviews) that is identical across all runs. Device: Apple MPS. Seed 42.

| Model | Params / size | Train time | Test accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| TF-IDF + Naive Bayes | 50,000 TF-IDF features | 1.1s | 83.64% | 0.8363 |
| TF-IDF + Logistic Regression | 50,000 TF-IDF features | 1.1s | 85.02% | 0.8501 |
| DistilBERT (fine-tuned) | 67.0M parameters | 1042.0s | 89.58% | 0.8957 |

## Pros and cons

- **TF-IDF + Naive Bayes** — fits in about a second on a CPU, the fitted weights are directly readable (you can list the most positive and most negative terms), and it degrades gracefully when labelled data is scarce. The cost is a hard accuracy ceiling: a bag of words has no notion of context, so negation, sarcasm and long-range structure are invisible to it.
- **TF-IDF + Logistic Regression** — the same hand-crafted features with a discriminative linear classifier instead of a generative one. It relaxes Naive Bayes' independence assumption and usually buys a point or two of accuracy for the same negligible training cost, but it inherits the same bag-of-words ceiling.
- **DistilBERT (fine-tuned)** — starts from a Transformer that has already learned English from a large corpus, so self-attention gives it the context that the bag-of-words models lack, and it reaches the highest accuracy. The costs are real: ~67M parameters to store, a GPU and minutes (not seconds) to fine-tune, per-review inference that is orders of magnitude more expensive, and effectively no interpretability.

## Plots

Test accuracy by model:

![Model comparison](comparison.png)

Accuracy vs. training-set size — the key comparison. Naive Bayes is competitive when labels are scarce; DistilBERT pulls away as data grows:

![Data efficiency](data_efficiency.png)

DistilBERT fine-tuning curve:

![BERT curve](bert_curve.png)

Raw numbers for each run are in the matching `*.json` files.
