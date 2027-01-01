# Experiment log: Banking77 intent classification

Data: PolyAI/banking77, 77 intents. Train 9,002 / validation 1,001 (stratified 10% of the original training set, seed 42) / test 3,080.
Metrics: accuracy and macro-F1. All choices were made on the validation set; the test set was used only for the final runs.

## 1. Baseline

| Model | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 | Train time |
|---|---|---|---|---|---|
| TF-IDF (1-2 grams) + logistic regression | 0.8821 | 0.8772 | 0.8896 | 0.8897 | 12 s (CPU) |

## 2. Single-seed experiments (seed 42, validation only)

Each score is from the best epoch (chosen by validation macro-F1).

| Run | Model | Learning rate | Epochs | Val accuracy | Val macro-F1 | Train time |
|---|---|---|---|---|---|---|
| distilbert | DistilBERT | 5e-5 | 5 | 0.9191 | 0.9173 | 103 s |
| lr2e-5 | DistilBERT | 2e-5 | 5 | 0.8691 | 0.8459 | 93 s |
| lr1e-4 | DistilBERT | 1e-4 | 5 | 0.9251 | 0.9233 | 106 s |
| ep8 | DistilBERT | 5e-5 | 8 | 0.9321 | 0.9327 | 174 s |
| roberta | RoBERTa-base | 2e-5 | 5 | 0.9201 | 0.9183 | 444 s |

Observations
- 2e-5 was under-trained: validation accuracy was still rising at epoch 5 and training loss was still 0.74.
- RoBERTa-base matched DistilBERT but trained about four times slower and its weights are larger (499 MB vs 268 MB download), so it was not chosen.
- The raw JSON files for these five runs were lost when the Colab session disconnected; the numbers above are copied from the training logs.

## 3. Seed stability (DistilBERT, 5e-5, 8 epochs, validation)

| Seed | Val accuracy | Val macro-F1 |
|---|---|---|
| 42 | 0.9321 | 0.9327 |
| 1 | 0.9191 | 0.9199 |
| 2 | 0.9171 | 0.9176 |
| Mean (sd) | 0.9228 (0.0081) | 0.9234 (0.0081) |

The spread across seeds (1.5 points) is as large as the differences between the settings in section 2, so those settings cannot be ranked with this validation set (1,001 examples).

## 4. Final results (DistilBERT, 5e-5, 8 epochs, three seeds)

| Seed | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| 42 | 0.9321 | 0.9327 | 0.9244 | 0.9245 |
| 1 | 0.9191 | 0.9199 | 0.9256 | 0.9255 |
| 2 | 0.9171 | 0.9176 | 0.9312 | 0.9311 |
| **Mean (sd)** | 0.9228 (0.0081) | 0.9234 (0.0081) | **0.9271 (0.0036)** | **0.9270 (0.0036)** |

- Gain over the TF-IDF baseline on the test set: +3.7 points accuracy and +3.7 points macro-F1 (lowest seed: +3.5 points).
- Sampling error of the test set itself is roughly ±0.9 points (95%) at 3,080 examples.
- Re-running each seed with `--test` reproduced the earlier validation scores exactly, so runs with a fixed seed are repeatable on this setup.
- The seed with the best validation score (42) had the lowest test score, a reminder that differences this small are noise.
