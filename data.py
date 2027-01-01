"""Load Banking77 and make the train / validation / test splits used everywhere in this project."""
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def load_banking77():
    """Return (train_df, test_df, label_names). Columns: text, label (int)."""
    from datasets import load_dataset          # imported here so tests can run without it
    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    train = pd.DataFrame(ds["train"])
    test = pd.DataFrame(ds["test"])
    return train, test, names


def make_val_split(train_df, val_frac=0.1, seed=SEED):
    """Hold out part of the training set for tuning. The test set is touched only for final numbers."""
    tr, val = train_test_split(train_df, test_size=val_frac, stratify=train_df["label"], random_state=seed)
    return tr.reset_index(drop=True), val.reset_index(drop=True)
