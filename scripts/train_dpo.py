"""Train a Direct Preference Optimization (DPO) model for a given persona.

Example:
    python scripts/train_dpo.py \
        --persona-config configs/designer.yaml \
        --data data/raw/design.jsonl \
        --output_dir models/designer-dpo \
        --model_name meta-llama/Meta-Llama-3-8B

The script expects JSONL with fields: {prompt, completion}.
It builds naive preference pairs (chosen = correct completion, rejected = random other completion).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import yaml
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

try:
    from trl import DPOTrainer  # type: ignore
except ImportError:  # pragma: no cover
    raise SystemExit(
        "trl not installed. Add `trl` to requirements and pip install before running."
    )

# ---------------------------------------------------------------------------
# Safety utils (placeholder keyword scan)
# ---------------------------------------------------------------------------
SAFETY_CATEGORIES = {
    "hate": ["slur", "genocide"],
    "sexual": ["explicit", "minor"],
}


def passes_safety(text: str) -> bool:
    lowered = text.lower()
    return not any(bad in lowered for cat in SAFETY_CATEGORIES.values() for bad in cat)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_persona_cfg(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> List[Dict]:
    samples: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if passes_safety(obj["prompt"] + obj["completion"]):
                samples.append(obj)
    return samples


def build_dpo_dataset(samples: List[Dict]) -> Dataset:
    """Create naive chosen/rejected pairs for DPO.

    Chosen = sample completion.
    Rejected = completion from *another* random sample (most likely off-topic).
    """
    random.shuffle(samples)
    data_pairs = []
    for i, s in enumerate(samples):
        # Pick another random completion as negative example
        neg = samples[(i + random.randint(1, len(samples) - 1)) % len(samples)]  # avoid same index
        data_pairs.append({
            "prompt": s["prompt"],
            "chosen": s["completion"],
            "rejected": neg["completion"],
        })
    return Dataset.from_list(data_pairs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona-config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    args = parser.parse_args()

    persona_cfg = load_persona_cfg(args.persona_config)
    print(f"[info] Training DPO for persona `{persona_cfg['name']}`")

    samples = load_jsonl(args.data)
    dataset = build_dpo_dataset(samples)
    print(f"[info] Dataset size: {len(dataset)} preference pairs")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_train_epochs=args.num_train_epochs,
        gradient_accumulation_steps=2,
        learning_rate=5e-6,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        data_collator=None,  # DPOTrainer has built-in collator
        train_dataset=dataset,
        eval_dataset=None,
        tokenizer=tokenizer,
        max_length=1024,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    print("[info] Training complete.")


if __name__ == "__main__":
    main()