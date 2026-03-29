"""
Phase 3: DPO Training — Inject "Logical Antibodies" via Skeptical-DPO

Uses trl's DPOTrainer with LoRA (PEFT) to fine-tune the base model
to prefer skeptical reasoning chains over blind tool-following.

Usage:
  python train_dpo.py                 # Full training
  python train_dpo.py --quick         # Quick validation (200 steps)
"""

import json
import os
import argparse
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOConfig, DPOTrainer
from config import (
    BASE_MODEL, DPO_OUTPUT_DIR, DPO_QUICK_OUTPUT_DIR,
    SYNTHESIZED_DATA_PATH, QUICK_SYNTHESIZED_DATA_PATH,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES,
    DPO_BETA, DPO_LEARNING_RATE, DPO_BATCH_SIZE,
    DPO_GRADIENT_ACCUMULATION_STEPS, DPO_NUM_EPOCHS,
    DPO_MAX_PROMPT_LENGTH, DPO_MAX_LENGTH,
    DPO_WARMUP_RATIO, DPO_LOGGING_STEPS, DPO_SAVE_STEPS,
    QUICK_DPO_MAX_STEPS,
)


def load_dpo_data(data_path: str):
    """Load synthesized DPO data and convert to HF Dataset format."""
    with open(data_path, "r") as f:
        raw_data = json.load(f)

    prompts = []
    chosens = []
    rejecteds = []

    for item in raw_data:
        prompts.append(item["prompt"])
        chosens.append(item["chosen"])
        rejecteds.append(item["rejected"])

    dataset = Dataset.from_dict({
        "prompt": prompts,
        "chosen": chosens,
        "rejected": rejecteds,
    })

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Train Skeptical-DPO")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=BASE_MODEL)
    parser.add_argument("--num_epochs", type=int, default=DPO_NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DPO_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DPO_LEARNING_RATE)
    parser.add_argument("--beta", type=float, default=DPO_BETA)
    parser.add_argument("--lora_r", type=int, default=LORA_R)
    parser.add_argument("--gradient_accumulation_steps", type=int,
                        default=DPO_GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--quick", action="store_true",
                        help="Quick validation mode (200 steps, grad_accum=4)")
    args = parser.parse_args()

    # Set defaults based on quick flag
    if args.quick:
        if args.data_path is None:
            args.data_path = QUICK_SYNTHESIZED_DATA_PATH
        if args.output_dir is None:
            args.output_dir = DPO_QUICK_OUTPUT_DIR
        args.max_steps = QUICK_DPO_MAX_STEPS
        args.num_epochs = 1
        args.gradient_accumulation_steps = 4
    else:
        if args.data_path is None:
            args.data_path = SYNTHESIZED_DATA_PATH
        if args.output_dir is None:
            args.output_dir = DPO_OUTPUT_DIR

    print("=" * 60)
    print("Phase 3: Skeptical-DPO Training")
    print("=" * 60)
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")

    # Load data
    print(f"\n[1/4] Loading DPO data from {args.data_path}...")
    dataset = load_dpo_data(args.data_path)
    print(f"      Loaded {len(dataset)} DPO pairs")

    # Split into train/val (90/10)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    print(f"      Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

    # Load tokenizer
    print(f"\n[2/4] Loading tokenizer: {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print(f"\n      Loading model: {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # LoRA configuration
    print(f"\n[3/4] Configuring LoRA (r={args.lora_r})...")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
    )

    # DPO Training Config
    print(f"\n[4/4] Setting up DPOTrainer...")
    print(f"      Beta: {args.beta}")
    print(f"      LR: {args.lr}")
    print(f"      Batch size: {args.batch_size}")
    print(f"      Gradient accumulation: {args.gradient_accumulation_steps}")
    print(f"      Epochs: {args.num_epochs}")
    print(f"      Max steps: {args.max_steps}")

    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        warmup_ratio=DPO_WARMUP_RATIO,
        logging_steps=DPO_LOGGING_STEPS,
        save_steps=DPO_SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=DPO_SAVE_STEPS,
        save_total_limit=3,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",
        max_length=DPO_MAX_LENGTH,
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    # Train
    print(f"\n{'=' * 60}")
    print("Starting DPO training...")
    print(f"{'=' * 60}\n")

    trainer.train()

    # Save
    print(f"\nSaving model to {args.output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    print(f"\n{'=' * 60}")
    print("Training complete!")
    print(f"  Model saved to: {args.output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
