"""Temperature scaling: make the model's confidence numbers mean what they say.

    py calibrate.py                  # uses results/final_s42_{val,test}_logits.npz
    py calibrate.py --run final_s1

A single number T is fitted on the VALIDATION logits (probabilities = softmax(logits / T)).
T > 1 softens an over-confident model. The predicted intent never changes, so accuracy stays the same;
only the confidence values change. Results are then reported on the TEST set.

Writes: results/temperature.json, results/calibration_before_after.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import softmax, reliability, choose_threshold


def nll(logits, y, T):
    p = softmax(logits / T)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(val_logits, val_y):
    grid = np.linspace(0.3, 5.0, 471)
    scores = [nll(val_logits, val_y, T) for T in grid]
    return float(grid[int(np.argmin(scores))])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="final_s42")
    ap.add_argument("--target-acc", type=float, default=0.98)
    args = ap.parse_args(argv)

    v = np.load(f"results/{args.run}_val_logits.npz")
    t = np.load(f"results/{args.run}_test_logits.npz")
    vl, vy, tl, ty = v["logits"], v["labels"], t["logits"], t["labels"]

    T = fit_temperature(vl, vy)
    print(f"run {args.run}: fitted temperature T = {T:.2f}  (fitted on validation only)")

    summary = {"run": args.run, "temperature": round(T, 3)}
    rows = {}
    for name, temp in [("before", 1.0), ("after", T)]:
        vp, tp = softmax(vl / temp), softmax(tl / temp)
        v_conf, t_conf = vp.max(1), tp.max(1)
        v_ok, t_ok = vp.argmax(1) == vy, tp.argmax(1) == ty
        rel, ece_t = reliability(t_conf, t_ok)
        _, ece_v = reliability(v_conf, v_ok)
        thr = choose_threshold(v_conf, v_ok, args.target_acc)
        res = {"nll_val": round(nll(vl, vy, temp), 4), "nll_test": round(nll(tl, ty, temp), 4),
               "ece_val": round(ece_v, 4), "ece_test": round(ece_t, 4),
               "test_accuracy": round(float(t_ok.mean()), 4), "threshold": thr}
        if thr is not None:
            h = t_conf >= thr
            res.update({"test_coverage_at_threshold": round(float(h.mean()), 4),
                        "test_accuracy_on_handled": round(float(t_ok[h].mean()), 4)})
        summary[name] = res
        rows[name] = rel

    b, a = summary["before"], summary["after"]
    print("\n                      before     after")
    print(f"  NLL (test)          {b['nll_test']:<10} {a['nll_test']}")
    print(f"  ECE (test)          {b['ece_test']:<10} {a['ece_test']}")
    print(f"  accuracy (test)     {b['test_accuracy']:<10} {a['test_accuracy']}   (must be identical)")
    print(f"\nHuman-handoff threshold for {args.target_acc:.0%} accuracy on handled queries (chosen on validation):")
    for name in ("before", "after"):
        r = summary[name]
        if r["threshold"] is None:
            print(f"  {name}: not reachable")
        else:
            print(f"  {name}: threshold {r['threshold']} -> on TEST the model answers "
                  f"{r['test_coverage_at_threshold']:.1%} alone at {r['test_accuracy_on_handled']:.1%} accuracy")

    print("\nReliability on TEST after scaling (confidence bin, n, mean confidence, accuracy):")
    for lo, hi, n, mc, acc in rows["after"]:
        print(f"  {lo:.1f}-{hi:.1f}  {n:>5}  {mc:.3f}  {acc:.3f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/temperature.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a_, name in zip(ax, ("before", "after")):
        a_.plot([0, 1], [0, 1], "--", color="gray")
        a_.plot([r[3] for r in rows[name]], [r[4] for r in rows[name]], "o-")
        a_.set_title(f"{name} scaling (test)  ECE {summary[name]['ece_test']}")
        a_.set_xlabel("mean confidence")
    ax[0].set_ylabel("accuracy")
    plt.tight_layout()
    plt.savefig("results/calibration_before_after.png", dpi=120)
    print("\nSaved results/temperature.json and results/calibration_before_after.png")


if __name__ == "__main__":
    main()
