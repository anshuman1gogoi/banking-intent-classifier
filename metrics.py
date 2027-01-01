"""Scores shared by every model in this project (numpy + scikit-learn only, no torch needed)."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_scores(y_true, y_pred):
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def compute_metrics(eval_pred):
    """Hugging Face Trainer hook: takes (logits, labels)."""
    logits, labels = eval_pred
    return classification_scores(labels, np.argmax(logits, axis=-1))
