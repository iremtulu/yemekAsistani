import argparse
import inspect
import os
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)


def read_csv_dataset(csv_path: Path) -> Dataset:
    import csv

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["input_text", "target_text"]:
            raise ValueError(f"Expected header ['input_text','target_text'], got: {reader.fieldnames}")
        rows = [{"input_text": (r["input_text"] or "").strip(), "target_text": (r["target_text"] or "").strip()} for r in reader]

    rows = [r for r in rows if r["input_text"] and r["target_text"]]
    return Dataset.from_list(rows)


def postprocess_text(preds, labels):
    preds = [p.strip() for p in preds]
    labels = [l.strip() for l in labels]
    return preds, labels


def _supports_param(cls, param_name: str) -> bool:
    sig = inspect.signature(cls.__init__)
    return param_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune mT5 on Turk Mutfagi CSV dataset.")
    ap.add_argument("--train_csv", required=True, type=Path, help="CSV with columns: input_text,target_text")
    ap.add_argument("--model_name", default="google/mt5-base", help="Base model (mt5-base for 580M params)")
    ap.add_argument("--output_dir", default=Path("./mt5_turk_mutfagi_out"), type=Path, help="Where to save checkpoints/model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_source_len", type=int, default=256)
    ap.add_argument("--max_target_len", type=int, default=256)
    ap.add_argument("--test_size", type=float, default=0.05)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--num_train_epochs", type=float, default=5.0)
    ap.add_argument("--per_device_train_batch_size", type=int, default=2)
    ap.add_argument("--per_device_eval_batch_size", type=int, default=2)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--predict_with_generate", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)

    raw = read_csv_dataset(args.train_csv)
    split = raw.train_test_split(test_size=args.test_size, seed=args.seed, shuffle=True)
    dsd = DatasetDict(train=split["train"], eval=split["test"])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=args.max_source_len,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=args.max_target_len,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dsd.map(preprocess, batched=True, remove_columns=dsd["train"].column_names)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

        em = np.mean([1.0 if p == l else 0.0 for p, l in zip(decoded_preds, decoded_labels)]) if decoded_labels else 0.0
        avg_pred_len = float(np.mean([len(p.split()) for p in decoded_preds])) if decoded_preds else 0.0
        avg_label_len = float(np.mean([len(l.split()) for l in decoded_labels])) if decoded_labels else 0.0
        return {"exact_match": float(em), "avg_pred_len": avg_pred_len, "avg_label_len": avg_label_len}

    use_fp16 = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))

    eval_key = "eval_strategy" if _supports_param(Seq2SeqTrainingArguments, "eval_strategy") else "evaluation_strategy"
    training_kwargs = {
        "output_dir": str(args.output_dir),
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        eval_key: "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "predict_with_generate": args.predict_with_generate,
        "generation_max_length": args.max_target_len,
        "fp16": use_fp16,
        "report_to": "none",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss" if not args.predict_with_generate else "exact_match",
        "greater_is_better": False if not args.predict_with_generate else True,
    }
    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    tok_key = "processing_class" if _supports_param(Seq2SeqTrainer, "processing_class") else "tokenizer"
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized["eval"],
        tok_key: tokenizer,
        "data_collator": collator,
        "compute_metrics": compute_metrics if args.predict_with_generate else None,
    }
    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))
    tokenizer.save_pretrained(str(args.output_dir / "final"))

    print(f"Saved final model to: {args.output_dir / 'final'}")


if __name__ == "__main__":
    main()
