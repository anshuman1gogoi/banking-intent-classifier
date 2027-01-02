"""Turn raw model scores into an answer. numpy only, so it can be tested without torch."""
import numpy as np


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def decide(logits, id2label, temperature, threshold, top_k=3):
    """One result per row of logits.

    temperature: fitted by calibrate.py; probabilities = softmax(logits / temperature)
    threshold:   answers with confidence below this are flagged for a human
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = np.asarray(logits, dtype=float)
    if logits.ndim == 1:
        logits = logits[None, :]
    probs = softmax(logits / temperature)
    results = []
    for p in probs:
        order = np.argsort(-p)[:top_k]
        top = [{"intent": id2label[int(i)], "confidence": round(float(p[i]), 4)} for i in order]
        results.append({"intent": top[0]["intent"],
                        "confidence": top[0]["confidence"],
                        "needs_human_review": bool(p[order[0]] < threshold),
                        "top_intents": top})
    return results
