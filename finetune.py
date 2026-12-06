#!/usr/bin/env python3
"""
ISOM5160 Homework 3 - Fine-tune a web-attack text classifier.

Dataset: YangYang-Research/web-attack-detection
    Fields: Sentence (request / log-like text), Label (0/1), Idx.
    Label mapping (verified against the dataset card):
        0 = benign  (normal request / non-attack text)
        1 = payload  (web-attack payload: SQLi, XSS, command injection, LFI, ...)

This script:
    1. loads the Hub dataset and holds out a non-overlapping, class-balanced
       validation split;
    2. prints token-length statistics to help choose max_length;
    3. fine-tunes one or more candidate text-classification models on CPU,
       keeping the best checkpoint by validation loss (early-stopping style);
    4. records per-epoch validation loss / accuracy / F1 (overfitting view);
    5. saves each fine-tuned model in Hugging Face format (Hub-upload compatible);
    6. appends one row per run to training_results.jsonl for the evidence note.

Generalisation-focused choices (aligned with the hidden benchmark):
    - balanced per-class train/val sampling (hidden set is 50/50);
    - best checkpoint selected on validation loss, not the final epoch;
    - weight decay and a conservative learning rate to resist overfitting;
    - per-class payload recall reported alongside accuracy.

Safety: classroom / research prototype only. The output is NOT a production
security control; human review is required for any real decision.

NOTE (academic integrity): this script is a personal training run. You must run
it yourself on your own machine and report the numbers you actually obtain.
"""

import inspect
import json
import os
import re
from pathlib import Path

# Silence the tokenizers fork-parallelism warning on CPU (best practice).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from datasets import concatenate_datasets, load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# ---------------------------------------------------------------------------
# Configuration - module-level constants
# ---------------------------------------------------------------------------
PATCH_VERSION = "Patch v2"

DATASET_ID = "YangYang-Research/web-attack-detection"
TEXT_COLUMN = "Sentence"
LABEL_COLUMN = "Label"

# Verified mapping: 0 = benign, 1 = payload.
LABEL2ID = {"benign": 0, "payload": 1}
ID2LABEL = {0: "benign", 1: "payload"}

# Candidate models to compare. The first is the course baseline; the second is
# a meaningfully different architecture/size for the required comparison.
CANDIDATES = [
    "distilbert/distilbert-base-uncased",
    "distilroberta-base",
]
# Which candidates to run in this invocation.
# Second formal pass: distilroberta only, appended to the saved distilbert
# record in training_results.jsonl for the comparison. To rerun both from
# scratch, restore: RUN_CANDIDATES = CANDIDATES
RUN_CANDIDATES = [CANDIDATES[1]]

# Data slice (CPU-friendly), per-class balanced.
# Formal pass: 8000 train / 1600 val. Raise toward 15000/3000 if the machine
# and time budget allow; more balanced data is the strongest generalisation lever.
SEED = 42
MAX_TRAIN_ROWS = 8000
MAX_VAL_ROWS = 1600

# Hyperparameters (record every one of these in the evidence note).
NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
# Token stats from the smoke run: median 30, p90 323, p95 364, p99 443.
# 256 covers the bulk of long requests while staying under the model's 512
# position limit; raise toward 320 only if CPU time allows.
MAX_LENGTH = 256
WEIGHT_DECAY = 0.01

OUTPUT_ROOT = Path("models")
RESULTS_FILE = Path("training_results.jsonl")
LENGTH_SAMPLE_CAP = 20000


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def _balanced_per_class(raw, label_id, train_per, val_per, seed):
    """Take a non-overlapping train/val slice for one class, shuffled by seed.

    Returns:
        tuple[Dataset, Dataset, int, int]: (train, val, n_train, n_val).
    """
    sub = raw.filter(lambda x: x["label"] == label_id).shuffle(seed=seed)
    n_train = min(train_per, len(sub))
    n_val = min(val_per, max(0, len(sub) - n_train))
    train = sub.select(range(n_train))
    val = sub.select(range(n_train, n_train + n_val))
    return train, val, n_train, n_val


def load_split():
    """Load the Hub dataset, normalise columns, and hold out a balanced split.

    The validation rows are taken from positions after the training rows within
    each class, so train and val never overlap.

    Returns:
        tuple[Dataset, Dataset, dict]: (train_raw, val_raw, split_info).
    """
    bundle = load_dataset(DATASET_ID)
    # The dataset ships a single "train" split; normalise to text/label columns.
    raw = bundle["train"] if hasattr(bundle, "keys") else bundle

    if TEXT_COLUMN not in raw.column_names or LABEL_COLUMN not in raw.column_names:
        raise ValueError(
            f"Expected columns {TEXT_COLUMN!r} and {LABEL_COLUMN!r}; "
            f"got {raw.column_names}."
        )

    raw = raw.rename_column(TEXT_COLUMN, "text").rename_column(LABEL_COLUMN, "label")

    train_per = MAX_TRAIN_ROWS // 2
    val_per = MAX_VAL_ROWS // 2
    train_parts, val_parts = [], []
    per_class = {}

    for label_id in (0, 1):
        train, val, n_train, n_val = _balanced_per_class(
            raw, label_id, train_per, val_per, SEED
        )
        train_parts.append(train)
        val_parts.append(val)
        per_class[ID2LABEL[label_id]] = {"train": n_train, "val": n_val}

    train_raw = concatenate_datasets(train_parts)
    val_raw = concatenate_datasets(val_parts)

    split_info = {
        "dataset_id": DATASET_ID,
        "source": "single train split; per-class balanced, non-overlapping hold-out",
        "seed": SEED,
        "train_n": len(train_raw),
        "val_n": len(val_raw),
        "per_class": per_class,
        "label2id": LABEL2ID,
    }
    return train_raw, val_raw, split_info


def tokenize_dataset(ds, tokenizer):
    """Tokenise text and keep the label column for the Trainer."""

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    drop_cols = [c for c in ds.column_names if c != "label"]
    return ds.map(tokenize, batched=True, remove_columns=drop_cols)


def summarize_token_lengths(ds, tokenizer):
    """Report token-length percentiles so max_length can be set from the data.

    Args:
        ds: unprepared Dataset with a "text" column.
        tokenizer: loaded tokenizer for the candidate model.

    Returns:
        dict: sample size and min / median / p90 / p95 / p99 / max token counts.
    """
    n = min(LENGTH_SAMPLE_CAP, len(ds))
    sample = ds.select(range(n))
    lengths = sorted(
        len(tokenizer(text, truncation=False)["input_ids"]) for text in sample["text"]
    )

    def percentile(p):
        idx = min(len(lengths) - 1, int(round(p / 100 * (len(lengths) - 1))))
        return lengths[idx]

    return {
        "sample_n": n,
        "min": lengths[0],
        "median": percentile(50),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
        "max": lengths[-1],
    }


# ---------------------------------------------------------------------------
# Trainer helpers
# ---------------------------------------------------------------------------
def compute_metrics(eval_pred):
    """Return accuracy, weighted precision/recall/F1 and payload recall.

    No raw tensor or logit is printed; only scalar metrics are returned.
    """
    logits, labels = eval_pred
    preds = np.argmax(np.asarray(logits), axis=-1)
    labels = np.asarray(labels)
    return {
        "accuracy": float((preds == labels).mean()),
        "precision": float(precision_score(labels, preds, average="weighted", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="weighted", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "payload_recall": float(
            recall_score(labels, preds, pos_label=1, zero_division=0)
        ),
    }


class PrintEpochValCallback(TrainerCallback):
    """Print a short validation line after each epoch to watch overfitting."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        acc = metrics.get("eval_accuracy")
        f1 = metrics.get("eval_f1")
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
        f1_s = f"{f1:.4f}" if isinstance(f1, (int, float)) else "n/a"
        epoch_s = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(
            f"  Epoch {epoch_s}  val_loss={metrics['eval_loss']:.4f}  "
            f"val_acc={acc_s}  val_f1={f1_s}"
        )


def build_training_arguments(output_dir):
    """Build TrainingArguments; keep the best checkpoint on validation loss.

    Handles the eval_strategy rename across transformers versions.
    """
    kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        logging_strategy="epoch",
        save_strategy="epoch",
        # Keep the checkpoint with the lowest validation loss (not the last epoch).
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        use_cpu=True,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def slugify(model_name):
    """Turn a Hub id into a safe local folder name."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name)


def _scalar(metrics, key):
    """Safely read a scalar metric that may be absent."""
    value = metrics.get(key)
    return round(float(value), 4) if isinstance(value, (int, float)) else None


def train_candidate(model_name, train_raw, val_raw, split_info, report_length=False):
    """Fine-tune one candidate, save the best model, and return a results record.

    Args:
        model_name: exact Hugging Face Hub id of the base model.
        train_raw: unprepared training Dataset.
        val_raw: unprepared validation Dataset.
        split_info: data split metadata from ``load_split``.
        report_length: print token-length statistics once for the first candidate.

    Returns:
        dict: settings, per-epoch history, and held-out validation metrics.
    """
    print(f"\n=== Candidate: {model_name} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    if report_length:
        stats = summarize_token_lengths(train_raw, tokenizer)
        print("  Token-length stats (training sample):", stats)
        if stats["p95"] > MAX_LENGTH:
            print(
                f"  Note: p95 token length {stats['p95']} > MAX_LENGTH "
                f"{MAX_LENGTH}; consider raising MAX_LENGTH if CPU allows."
            )

    train_ds = tokenize_dataset(train_raw, tokenizer)
    val_ds = tokenize_dataset(val_raw, tokenizer)

    output_dir = OUTPUT_ROOT / slugify(model_name)
    args = build_training_arguments(output_dir)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[PrintEpochValCallback()],
    )

    print("Starting trainer.train() ...")
    trainer.train()

    # Per-epoch validation history from the trainer log (overfitting evidence).
    history = []
    for row in trainer.state.log_history:
        if "eval_loss" in row:
            history.append(
                {
                    "epoch": round(float(row.get("epoch", 0)), 2),
                    "eval_loss": round(float(row["eval_loss"]), 4),
                    "eval_accuracy": _scalar(row, "eval_accuracy"),
                    "eval_f1": _scalar(row, "eval_f1"),
                    "payload_recall": _scalar(row, "eval_payload_recall"),
                }
            )

    final_metrics = trainer.evaluate()
    val_acc = float(final_metrics.get("eval_accuracy", float("nan")))
    best_epoch = (
        min(history, key=lambda h: h["eval_loss"])["epoch"] if history else None
    )

    # Save the best checkpoint (loaded at the end of training) in HF format.
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    model.config.save_pretrained(str(output_dir))

    record = {
        "base_model": model_name,
        "training_segment": split_info["source"],
        "seed": split_info["seed"],
        "train_n": split_info["train_n"],
        "val_n": split_info["val_n"],
        "per_class": split_info["per_class"],
        "epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "weight_decay": WEIGHT_DECAY,
        "best_epoch_by_val_loss": best_epoch,
        "per_epoch_history": history,
        "held_out_val_accuracy": round(val_acc, 4),
        "held_out_val_f1": _scalar(final_metrics, "eval_f1"),
        "held_out_payload_recall": _scalar(final_metrics, "eval_payload_recall"),
        "precision": _scalar(final_metrics, "eval_precision"),
        "recall": _scalar(final_metrics, "eval_recall"),
        "output_dir": str(output_dir),
    }
    print(f"  Best epoch by validation loss: {best_epoch}")
    print(f"  Saved model to: {output_dir}")
    print(
        f"  Held-out -> accuracy={val_acc:.4f}  "
        f"F1={record['held_out_val_f1']}  "
        f"payload_recall={record['held_out_payload_recall']}"
    )
    return record


def append_results(record):
    """Append one run record to the JSONL results file for the evidence note."""
    with RESULTS_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_run_log(records):
    """Print the comparison run log table used in the evidence note."""
    header = [
        "Run", "Base model", "Train n", "Val n", "Epochs", "LR", "Batch",
        "Val acc.", "Val F1", "Payload recall",
    ]
    rows = []
    for i, rec in enumerate(records, start=1):
        rows.append(
            [
                str(i),
                rec["base_model"],
                str(rec["train_n"]),
                str(rec["val_n"]),
                str(rec["epochs"]),
                f"{rec['learning_rate']:g}",
                str(rec["batch_size"]),
                f"{rec['held_out_val_accuracy']:.4f}",
                f"{rec['held_out_val_f1']}",
                f"{rec['held_out_payload_recall']}",
            ]
        )
    widths = [max(len(h), *(len(r[j]) for r in rows)) for j, h in enumerate(header)]
    print("\nRun log")
    print("  ".join(h.ljust(widths[j]) for j, h in enumerate(header)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(r[j].ljust(widths[j]) for j in range(len(header))))


def main():
    """Entry point: load data, run each selected candidate, save and log results."""
    print(f"ISOM5160 Homework 3 fine-tuning - {PATCH_VERSION}")
    print("Safety: classroom / research prototype; not a production security control.\n")

    train_raw, val_raw, split_info = load_split()
    print(
        f"Training rows: {split_info['train_n']}  |  Validation rows: "
        f"{split_info['val_n']}  |  seed={SEED}"
    )
    print(f"Per-class counts: {split_info['per_class']}")

    records = []
    for index, model_name in enumerate(RUN_CANDIDATES):
        record = train_candidate(
            model_name,
            train_raw,
            val_raw,
            split_info,
            report_length=(index == 0),
        )
        append_results(record)
        records.append(record)

    print_run_log(records)
    print(f"\nDone. Results appended to {RESULTS_FILE}.")
    print("Next: inspect the per-epoch history for overfitting, then upload the")
    print("chosen model folder to the Hugging Face Hub.")


if __name__ == "__main__":
    main()
