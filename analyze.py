"""Error analysis and confidence threshold, from the logits saved by train.py (no GPU needed).

    py analyze.py                                  # uses results/final_s42_{val,test}_logits.npz
    py analyze.py --run final_s1 --target-acc 0.98

What it reports
  1. Weakest intents (per-class F1) and the most confused intent pairs on the TEST set
  2. Calibration: does a confidence of 0.9 really mean about 90% correct? (ECE + reliability table)
  3. A "send to a human" threshold chosen on VALIDATION data, then reported on TEST data:
     what share of queries the model handles alone, and how accurate it is on those
Writes: results/error_analysis.json, results/misclassified_test.csv, results/confidence_analysis.png
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_run(run, split):
    d = np.load(f"results/{run}_{split}_logits.npz")
    return softmax(d["logits"]), d["labels"]


def reliability(conf, correct, bins=10):
    """Rows of (low, high, n, mean confidence, accuracy) plus the expected calibration error."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        mc, acc = float(conf[m].mean()), float(correct[m].mean())
        rows.append((round(lo, 2), round(hi, 2), int(m.sum()), round(mc, 3), round(acc, 3)))
        ece += m.mean() * abs(acc - mc)
    return rows, float(ece)


def threshold_curve(conf, correct, thresholds):
    out = []
    for t in thresholds:
        handled = conf >= t
        n = int(handled.sum())
        out.append({"threshold": round(float(t), 2),
                    "coverage": round(float(handled.mean()), 4),
                    "accuracy_on_handled": round(float(correct[handled].mean()), 4) if n else None,
                    "errors_left": int((~correct[handled]).sum())})
    return out


def choose_threshold(conf, correct, target_acc):
    """Smallest threshold whose accuracy on the queries it keeps reaches target_acc (on validation data)."""
    for t in np.arange(0.30, 1.0, 0.01):
        handled = conf >= t
        if handled.sum() >= 20 and correct[handled].mean() >= target_acc:
            return round(float(t), 2)
    return None


def main(loader=None, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="final_s42")
    ap.add_argument("--target-acc", type=float, default=0.98,
                    help="accuracy wanted on the queries the model answers alone")
    args = ap.parse_args(argv)

    if loader is None:
        from data import load_banking77, make_val_split

        def loader():
            train_full, test, names = load_banking77()
            _, val = make_val_split(train_full)
            return val, test, names
    val_df, test_df, names = loader()

    val_p, val_y = load_run(args.run, "val")
    test_p, test_y = load_run(args.run, "test")
    # the saved labels must line up with the rows we rebuild; otherwise texts would be mismatched
    assert np.array_equal(val_df["label"].values, val_y), "validation labels do not match the logits file"
    assert np.array_equal(test_df["label"].values, test_y), "test labels do not match the logits file"

    test_pred, test_conf = test_p.argmax(1), test_p.max(1)
    val_pred, val_conf = val_p.argmax(1), val_p.max(1)
    test_ok, val_ok = test_pred == test_y, val_pred == val_y
    print(f"run {args.run}: test accuracy {test_ok.mean():.4f} ({(~test_ok).sum()} errors of {len(test_y)})")

    # 1. weakest intents and confusions --------------------------------------------------
    K = len(names)
    p, r, f1, sup = precision_recall_fscore_support(test_y, test_pred, labels=list(range(K)), average=None, zero_division=0)
    order = np.argsort(f1)
    print("\nWeakest intents on test (F1, precision, recall, support):")
    for i in order[:8]:
        print(f"  {names[i]:<45} F1 {f1[i]:.2f}  P {p[i]:.2f}  R {r[i]:.2f}  n={sup[i]}")
    pairs = Counter((names[t], names[q]) for t, q, ok in zip(test_y, test_pred, test_ok) if not ok)
    print("\nMost confused pairs on test (true -> predicted):")
    for (t, q), n in pairs.most_common(8):
        print(f"  {t} -> {q}: {n}")

    wrong = pd.DataFrame({"text": test_df["text"].values,
                          "true": [names[i] for i in test_y],
                          "predicted": [names[i] for i in test_pred],
                          "confidence": np.round(test_conf, 3)})[~test_ok].sort_values("confidence", ascending=False)
    Path("results").mkdir(exist_ok=True)
    wrong.to_csv("results/misclassified_test.csv", index=False)
    print(f"\nMistakes the model was MOST sure about (often ambiguous or noisy labels; read these):")
    for _, row in wrong.head(5).iterrows():
        print(f"  [{row['confidence']:.2f}] {row['text']}\n        true: {row['true']} | predicted: {row['predicted']}")

    # 2. calibration ---------------------------------------------------------------------
    rel, ece_test = reliability(test_conf, test_ok)
    _, ece_val = reliability(val_conf, val_ok)
    print(f"\nCalibration: expected calibration error  val {ece_val:.3f} | test {ece_test:.3f}  (0 = perfect)")
    print("  confidence bin   n    mean conf   accuracy")
    for lo, hi, n, mc, acc in rel:
        print(f"  {lo:.1f}-{hi:.1f}        {n:>5}   {mc:.3f}      {acc:.3f}")

    # 3. human-handoff threshold: choose on validation, report on test ---------------------
    t = choose_threshold(val_conf, val_ok, args.target_acc)
    curve = threshold_curve(test_conf, test_ok, [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99])
    print(f"\nTEST accuracy if low-confidence queries go to a human (threshold chosen on validation):")
    print("  threshold   handled by model   accuracy on handled   errors left")
    for c in curve:
        acc = "-" if c["accuracy_on_handled"] is None else f"{c['accuracy_on_handled']:.4f}"
        print(f"  {c['threshold']:<10}  {c['coverage']:<17.1%}  {acc:<20}  {c['errors_left']}")
    summary = {"run": args.run, "test_accuracy": round(float(test_ok.mean()), 4),
               "ece_val": round(ece_val, 4), "ece_test": round(ece_test, 4),
               "target_accuracy_on_handled": args.target_acc, "chosen_threshold": t,
               "threshold_curve_test": curve}
    if t is None:
        print(f"\nNo threshold on validation reached {args.target_acc:.0%} accuracy on handled queries.")
    else:
        h = test_conf >= t
        res = {"threshold": t, "test_coverage": round(float(h.mean()), 4),
               "test_accuracy_on_handled": round(float(test_ok[h].mean()), 4),
               "test_errors_before": int((~test_ok).sum()), "test_errors_after": int((~test_ok[h]).sum())}
        summary["at_chosen_threshold"] = res
        print(f"\nChosen on validation for {args.target_acc:.0%} accuracy: threshold {t}")
        print(f"  on TEST: model answers {res['test_coverage']:.1%} of queries alone at "
              f"{res['test_accuracy_on_handled']:.1%} accuracy; errors {res['test_errors_before']} -> {res['test_errors_after']}")

    Path(f"results/error_analysis.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax[0].plot([r_[3] for r_ in rel], [r_[4] for r_ in rel], "o-", label="model (test)")
    ax[0].set_xlabel("mean confidence")
    ax[0].set_ylabel("accuracy")
    ax[0].set_title("Reliability diagram")
    ax[0].legend()
    ts = np.linspace(0, 0.99, 100)
    cv = [(test_conf >= x).mean() for x in ts]
    ac = [test_ok[test_conf >= x].mean() if (test_conf >= x).sum() else np.nan for x in ts]
    ax[1].plot(cv, ac)
    ax[1].set_xlabel("share of queries the model answers alone")
    ax[1].set_ylabel("accuracy on those queries")
    ax[1].set_title("Coverage vs accuracy (test)")
    plt.tight_layout()
    plt.savefig("results/confidence_analysis.png", dpi=120)
    print("\nSaved results/error_analysis.json, results/misclassified_test.csv, results/confidence_analysis.png")


if __name__ == "__main__":
    main()
