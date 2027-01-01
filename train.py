"""Fine-tune DistilBERT on Banking77. Designed for a free Colab / Kaggle GPU.

    python train.py               # trains, reports VALIDATION scores
    python train.py --test        # also reports TEST scores (do this once per final model)

Uses exactly the same train/validation split and metrics as baseline.py, so results are comparable.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from data import load_banking77, make_val_split, SEED
from metrics import compute_metrics, classification_scores


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--name", default="distilbert", help="run name, used in output file names")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--test", action="store_true", help="also evaluate on the test set")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # heavy imports live here so metrics.py / data.py stay importable without torch
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    train_full, test, names = load_banking77()
    train, val = make_val_split(train_full)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | intents {len(names)}")
    print("GPU available:", torch.cuda.is_available())

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def to_dataset(df):
        ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
        ds = ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=args.max_length), batched=True)
        return ds.remove_columns(["text"])

    train_ds, val_ds, test_ds = to_dataset(train), to_dataset(val), to_dataset(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(names),
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})

    model_dir = Path("models") / args.name
    steps_per_epoch = -(-len(train_ds) // args.batch_size)          # ceil division
    warmup_steps = int(0.1 * steps_per_epoch * args.epochs)          # warm up for the first 10% of training
    targs = TrainingArguments(
        output_dir=str(model_dir),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=64,
        weight_decay=0.01, warmup_steps=warmup_steps, seed=args.seed,
        fp16=torch.cuda.is_available(), logging_steps=50, report_to="none")

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)

    t0 = time.time()
    trainer.train()
    train_seconds = round(time.time() - t0, 1)

    Path("results").mkdir(exist_ok=True)
    results = {"model": args.model, "run": args.name, "train_seconds": train_seconds,
              "parameters": int(sum(p.numel() for p in model.parameters())),
              "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                                  "max_length": args.max_length, "seed": args.seed}}

    val_out = trainer.predict(val_ds)
    results["validation"] = classification_scores(val_out.label_ids, val_out.predictions.argmax(-1))
    print("validation:", results["validation"])
    np.savez(f"results/{args.name}_val_logits.npz", logits=val_out.predictions, labels=val_out.label_ids)

    if args.test:
        test_out = trainer.predict(test_ds)
        results["test"] = classification_scores(test_out.label_ids, test_out.predictions.argmax(-1))
        print("TEST:", results["test"])
        np.savez(f"results/{args.name}_test_logits.npz", logits=test_out.predictions, labels=test_out.label_ids)

    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    Path(f"results/{args.name}.json").write_text(json.dumps(results, indent=2))
    print(f"Saved model to {model_dir} and results to results/{args.name}.json")


if __name__ == "__main__":
    main()