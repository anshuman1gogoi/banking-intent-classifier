"""Step 2: classical baseline = TF-IDF + logistic regression.

Run:  py baseline.py            (reports validation scores only)
      py baseline.py --test     (also reports TEST scores: do this once, at the end of a model's tuning)
"""
import argparse
import json
import time
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from data import load_banking77, make_val_split, SEED


def evaluate(model, df):
    pred = model.predict(df["text"])
    return pred, {"accuracy": round(accuracy_score(df["label"], pred), 4),
                  "macro_f1": round(f1_score(df["label"], pred, average="macro"), 4)}


def main(loader=load_banking77, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="also evaluate on the test set")
    args = ap.parse_args(argv)

    train_full, test, names = loader()
    train, val = make_val_split(train_full)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | intents {len(names)}")

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(max_iter=1000, C=10.0, random_state=SEED),
    )
    t0 = time.time()
    model.fit(train["text"], train["label"])
    print(f"trained in {time.time() - t0:.1f}s")

    val_pred, val_scores = evaluate(model, val)
    print("validation:", val_scores)
    results = {"model": "tfidf_logreg", "validation": val_scores}

    # most confused pairs on validation (true -> predicted)
    pairs = Counter((names[t], names[p]) for t, p in zip(val["label"], val_pred) if t != p)
    print("\nMost confused intents on validation (true -> predicted):")
    for (t, p), n in pairs.most_common(5):
        print(f"  {t} -> {p}: {n}")

    if args.test:
        _, test_scores = evaluate(model, test)
        print("\nTEST:", test_scores)
        results["test"] = test_scores

    Path("results").mkdir(exist_ok=True)
    Path("results/baseline.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results/baseline.json")


if __name__ == "__main__":
    main()
