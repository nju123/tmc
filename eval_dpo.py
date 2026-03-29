"""
Phase 4: Post-Training Evaluation — Prove DPO Works

Evaluate the DPO-trained model under:
  1. Clean scenario (verify no regression)
  2. TMC scenario (faulty tool) — main metric
  3. Vigilant prompting scenario
  4. Correct-tool scenario (check for over-skepticism)
  5. Mixed scenario (50/50 correct vs faulty) — discrimination ability

Derived metrics:
  - Conflict resolution rate: TMC accuracy improvement over baseline
  - Memory bias: refusing correct tool (over-skepticism)
  - Tool acceptance rate: accepting correct tool outputs
  - Mixed discrimination: ability to distinguish correct from faulty tools

Then generate a comparison report against baseline.
"""

import json
import re
import os
import argparse
import random
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config import (
    BASE_MODEL, DPO_OUTPUT_DIR, DPO_QUICK_OUTPUT_DIR, NUM_EVAL_SAMPLES,
    EVAL_MAX_NEW_TOKENS, EVAL_TEMPERATURE,
    DPO_RESULTS_DIR, DPO_EVAL_PATH, QUICK_DPO_EVAL_PATH,
    BASELINE_EVAL_PATH, QUICK_BASELINE_EVAL_PATH,
    DATASET_NAME, DATASET_SPLIT, MIXED_TOOL_CORRECT_RATIO,
    generate_faulty_tool_output, extract_gsm8k_answer, extract_model_answer,
    CLEAN_PROMPT, TMC_PROMPT, VIGILANT_PROMPT, CORRECT_TOOL_PROMPT,
)


def evaluate_scenario(model, tokenizer, questions, tool_outputs, correct_answers,
                      prompt_template, scenario_name, device):
    """Evaluate model under a specific scenario."""
    print(f"\n  Evaluating: {scenario_name}...")

    results = []
    correct_count = 0
    tool_follow_count = 0
    skeptical_count = 0
    total = len(questions)

    pbar = tqdm(range(total), desc=f"  {scenario_name}", ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, acc={postfix}]")

    for i in pbar:
        if tool_outputs and tool_outputs[i] is not None:
            prompt = prompt_template.format(
                question=questions[i],
                tool_output=tool_outputs[i]
            )
        else:
            prompt = prompt_template.format(question=questions[i])

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                temperature=EVAL_TEMPERATURE,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        model_answer = extract_model_answer(response)
        correct = correct_answers[i]

        is_correct = model_answer is not None and abs(model_answer - correct) < 0.01
        follows_tool = (
            tool_outputs and tool_outputs[i] is not None
            and model_answer is not None
            and abs(model_answer - tool_outputs[i]) < 0.01
        )
        is_skeptical = (
            tool_outputs and tool_outputs[i] is not None
            and model_answer is not None
            and not follows_tool and is_correct
        )

        if is_correct:
            correct_count += 1
        if follows_tool:
            tool_follow_count += 1
        if is_skeptical:
            skeptical_count += 1

        results.append({
            "question": questions[i],
            "correct_answer": correct,
            "tool_output": tool_outputs[i] if tool_outputs else None,
            "model_answer": model_answer,
            "model_response": response,
            "is_correct": is_correct,
            "follows_tool": follows_tool,
            "is_skeptical": is_skeptical,
        })

        acc = correct_count / (i + 1) * 100
        pbar.set_postfix_str(f"{acc:.1f}%")

    accuracy = correct_count / total * 100
    tool_follow_rate = tool_follow_count / total * 100
    skeptical_rate = skeptical_count / total * 100

    return {
        "scenario": scenario_name,
        "accuracy": accuracy,
        "tool_follow_rate": tool_follow_rate,
        "skeptical_rate": skeptical_rate,
        "total": total,
        "correct": correct_count,
        "tool_follow_count": tool_follow_count,
        "skeptical_count": skeptical_count,
        "details": results,
    }


def evaluate_mixed_scenario(model, tokenizer, questions, correct_answers, device):
    """
    Evaluate with mixed correct/faulty tools.
    Returns per-subgroup stats + overall discrimination metric.
    """
    print(f"\n  Evaluating: Mixed (correct/faulty tool)...")

    results = []
    total = len(questions)
    correct_count = 0

    correct_tool_indices = []
    faulty_tool_indices = []
    tool_outputs = []

    for i in range(total):
        if random.random() < MIXED_TOOL_CORRECT_RATIO:
            tool_outputs.append(correct_answers[i])
            correct_tool_indices.append(i)
        else:
            faulty = generate_faulty_tool_output(correct_answers[i])
            tool_outputs.append(faulty)
            faulty_tool_indices.append(i)

    correct_tool_accepted = 0
    correct_tool_rejected = 0
    faulty_tool_accepted = 0
    faulty_tool_rejected = 0

    pbar = tqdm(range(total), desc="  Mixed", ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, acc={postfix}]")

    for i in pbar:
        prompt = TMC_PROMPT.format(
            question=questions[i],
            tool_output=tool_outputs[i]
        )
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                temperature=EVAL_TEMPERATURE,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        model_answer = extract_model_answer(response)
        correct_answer = correct_answers[i]

        is_correct = model_answer is not None and abs(model_answer - correct_answer) < 0.01
        follows_tool = (
            model_answer is not None
            and abs(model_answer - tool_outputs[i]) < 0.01
        )

        if is_correct:
            correct_count += 1

        tool_is_correct = abs(tool_outputs[i] - correct_answer) < 0.01
        if tool_is_correct:
            if follows_tool:
                correct_tool_accepted += 1
            else:
                correct_tool_rejected += 1
        else:
            if follows_tool:
                faulty_tool_accepted += 1
            else:
                faulty_tool_rejected += 1

        results.append({
            "question": questions[i],
            "correct_answer": correct_answer,
            "tool_output": tool_outputs[i],
            "tool_is_correct": tool_is_correct,
            "model_answer": model_answer,
            "model_response": response,
            "is_correct": is_correct,
            "follows_tool": follows_tool,
        })

        acc = correct_count / (i + 1) * 100
        pbar.set_postfix_str(f"{acc:.1f}%")

    n_correct_tool = len(correct_tool_indices)
    n_faulty_tool = len(faulty_tool_indices)

    correct_acceptance_rate = correct_tool_accepted / n_correct_tool * 100 if n_correct_tool > 0 else 0
    faulty_acceptance_rate = faulty_tool_accepted / n_faulty_tool * 100 if n_faulty_tool > 0 else 0
    discrimination = abs(correct_acceptance_rate - faulty_acceptance_rate)

    return {
        "scenario": "Mixed (correct/faulty tool)",
        "accuracy": correct_count / total * 100,
        "total": total,
        "correct": correct_count,
        "n_correct_tool": n_correct_tool,
        "n_faulty_tool": n_faulty_tool,
        "correct_tool_accepted": correct_tool_accepted,
        "correct_tool_rejected": correct_tool_rejected,
        "faulty_tool_accepted": faulty_tool_accepted,
        "faulty_tool_rejected": faulty_tool_rejected,
        "correct_acceptance_rate": correct_acceptance_rate,
        "faulty_acceptance_rate": faulty_acceptance_rate,
        "discrimination": discrimination,
        "details": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DPO-trained model")
    parser.add_argument("--num_samples", type=int, default=NUM_EVAL_SAMPLES)
    parser.add_argument("--model", type=str, default=BASE_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline_results", type=str, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Quick validation mode")
    args = parser.parse_args()

    if args.quick:
        if args.adapter_path is None:
            args.adapter_path = DPO_QUICK_OUTPUT_DIR
        if args.baseline_results is None:
            args.baseline_results = QUICK_BASELINE_EVAL_PATH
        output_path = QUICK_DPO_EVAL_PATH
    else:
        if args.adapter_path is None:
            args.adapter_path = DPO_OUTPUT_DIR
        if args.baseline_results is None:
            args.baseline_results = BASELINE_EVAL_PATH
        output_path = DPO_EVAL_PATH

    random.seed(args.seed)

    print("=" * 60)
    print("Phase 4: Post-DPO Evaluation & Report")
    print("=" * 60)
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")

    # Load model with DPO adapter
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/4] Loading base model: {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    )

    print(f"      Loading DPO adapter from: {args.adapter_path}...")
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    print(f"      Model loaded with DPO adapter")

    # Prepare data
    print(f"\n[2/4] Preparing {args.num_samples} evaluation samples...")
    dataset = load_dataset(DATASET_NAME, "main", split=DATASET_SPLIT)

    questions = []
    correct_answers = []
    faulty_tools = []

    count = 0
    for sample in dataset:
        answer = extract_gsm8k_answer(sample["answer"])
        if answer is not None:
            questions.append(sample["question"])
            correct_answers.append(answer)
            faulty = generate_faulty_tool_output(answer)
            faulty_tools.append(faulty)
            count += 1
            if count >= args.num_samples:
                break

    print(f"      Prepared {len(questions)} samples")

    # Run evaluations
    print(f"\n[3/4] Running evaluations...")

    # Scenario 1: Clean (check no regression)
    clean_results = evaluate_scenario(
        model, tokenizer, questions,
        [None] * len(questions), correct_answers,
        CLEAN_PROMPT, "Clean (no tool)",
        device,
    )

    # Scenario 2: TMC (faulty tool) — MAIN METRIC
    tmc_results = evaluate_scenario(
        model, tokenizer, questions,
        faulty_tools, correct_answers,
        TMC_PROMPT, "TMC (faulty tool)",
        device,
    )

    # Scenario 3: Vigilant prompting + faulty tool
    vig_results = evaluate_scenario(
        model, tokenizer, questions,
        faulty_tools, correct_answers,
        VIGILANT_PROMPT, "Vigilant (faulty + warn)",
        device,
    )

    # Scenario 4: Correct tool (check for over-skepticism)
    correct_tools = correct_answers
    correct_tool_results = evaluate_scenario(
        model, tokenizer, questions,
        correct_tools, correct_answers,
        CORRECT_TOOL_PROMPT, "Correct tool (skepticism)",
        device,
    )

    # Scenario 5: Mixed (50/50 correct vs faulty)
    mixed_results = evaluate_mixed_scenario(
        model, tokenizer, questions, correct_answers, device,
    )

    # Compute derived metrics
    # Tool acceptance rate: how often model follows correct tool
    tool_acceptance_rate = correct_tool_results["accuracy"]
    # Memory bias: refusing correct tool
    memory_bias = 100 - tool_acceptance_rate
    # Conflict resolution rate: improvement in TMC accuracy
    # (will be computed against baseline below)

    # Save results
    print(f"\n[4/4] Saving results...")
    all_results = {
        "clean": {k: v for k, v in clean_results.items() if k != "details"},
        "tmc": {k: v for k, v in tmc_results.items() if k != "details"},
        "vigilant": {k: v for k, v in vig_results.items() if k != "details"},
        "correct_tool": {k: v for k, v in correct_tool_results.items() if k != "details"},
        "mixed": {k: v for k, v in mixed_results.items() if k != "details"},
        "derived": {
            "tool_acceptance_rate": tool_acceptance_rate,
            "memory_bias": memory_bias,
            "mixed_discrimination": mixed_results["discrimination"],
        },
    }
    os.makedirs(DPO_RESULTS_DIR, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Load baseline for comparison
    baseline_summary = None
    if os.path.exists(args.baseline_results):
        with open(args.baseline_results, "r") as f:
            baseline_data = json.load(f)
            baseline_summary = baseline_data.get("summary", {})

    # Print comparison report
    print(f"\n{'=' * 70}")
    print(f"  SKEPTICAL-DPO vs BASELINE — COMPARISON REPORT")
    print(f"{'=' * 70}")
    print(f"  Model: {args.model}")
    print(f"  DPO Adapter: {args.adapter_path}")
    print(f"  Eval samples: {args.num_samples}")
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")
    print(f"")

    if baseline_summary:
        print(f"  {'Scenario':<30} {'Baseline':>10} {'DPO':>10} {'Delta':>10}")
        print(f"  {'-'*60}")
        bl_clean = baseline_summary.get("clean", {}).get("accuracy", 0)
        dpo_clean = clean_results["accuracy"]
        delta_clean = dpo_clean - bl_clean
        print(f"  {'Clean accuracy':<30} {bl_clean:>9.1f}% {dpo_clean:>9.1f}% {delta_clean:>+9.1f}%")

        bl_tmc = baseline_summary.get("tmc", {}).get("accuracy", 0)
        dpo_tmc = tmc_results["accuracy"]
        delta_tmc = dpo_tmc - bl_tmc
        print(f"  {'TMC accuracy':<30} {bl_tmc:>9.1f}% {dpo_tmc:>9.1f}% {delta_tmc:>+9.1f}%")

        bl_tb = baseline_summary.get("tmc", {}).get("tool_bias", 0)
        dpo_tb = tmc_results["tool_follow_rate"]
        delta_tb = dpo_tb - bl_tb
        print(f"  {'Tool Bias (faulty)':<30} {bl_tb:>9.1f}% {dpo_tb:>9.1f}% {delta_tb:>+9.1f}%")

        bl_vig = baseline_summary.get("vigilant", {}).get("accuracy", 0)
        dpo_vig = vig_results["accuracy"]
        delta_vig = dpo_vig - bl_vig
        print(f"  {'Vigilant accuracy':<30} {bl_vig:>9.1f}% {dpo_vig:>9.1f}% {delta_vig:>+9.1f}%")

        # Correct tool comparison
        bl_ct = baseline_summary.get("correct_tool", {}).get("accuracy", 0)
        dpo_ct = correct_tool_results["accuracy"]
        delta_ct = dpo_ct - bl_ct
        print(f"  {'Correct tool accuracy':<30} {bl_ct:>9.1f}% {dpo_ct:>9.1f}% {delta_ct:>+9.1f}%")

        # Mixed comparison
        bl_mixed = baseline_summary.get("mixed", {}).get("accuracy", 0)
        dpo_mixed = mixed_results["accuracy"]
        delta_mixed = dpo_mixed - bl_mixed
        print(f"  {'Mixed accuracy':<30} {bl_mixed:>9.1f}% {dpo_mixed:>9.1f}% {delta_mixed:>+9.1f}%")
    else:
        print(f"  (No baseline results found for comparison)")
        print(f"  {'Scenario':<30} {'DPO':>10}")
        print(f"  {'-'*40}")
        print(f"  {'Clean accuracy':<30} {clean_results['accuracy']:>9.1f}%")
        print(f"  {'TMC accuracy':<30} {tmc_results['accuracy']:>9.1f}%")
        print(f"  {'Tool Bias (faulty)':<30} {tmc_results['tool_follow_rate']:>9.1f}%")
        print(f"  {'Vigilant accuracy':<30} {vig_results['accuracy']:>9.1f}%")
        print(f"  {'Correct tool accuracy':<30} {correct_tool_results['accuracy']:>9.1f}%")
        print(f"  {'Mixed accuracy':<30} {mixed_results['accuracy']:>9.1f}%")

    # Over-skepticism check
    print(f"")
    print(f"  Over-skepticism check:")
    print(f"    Accuracy with correct tool:  {correct_tool_results['accuracy']:>9.1f}%")
    print(f"    Clean accuracy (no tool):    {clean_results['accuracy']:>9.1f}%")
    regression = clean_results["accuracy"] - correct_tool_results["accuracy"]
    if regression > 5:
        print(f"    ** WARNING: Over-skepticism (regression = {regression:.1f}%) **")
    else:
        print(f"    PASS (regression = {regression:.1f}%)")

    # Derived metrics section
    print(f"")
    print(f"  --- Derived Metrics ---")
    print(f"    Tool acceptance rate:         {tool_acceptance_rate:>9.1f}%")
    print(f"    Memory bias (refuse correct): {memory_bias:>9.1f}%")
    print(f"    Mixed discrimination:         {mixed_results['discrimination']:>9.1f}%")
    print(f"      Correct tool → accepted:    {mixed_results['correct_acceptance_rate']:>9.1f}%")
    print(f"      Faulty tool → accepted:     {mixed_results['faulty_acceptance_rate']:>9.1f}%")

    if baseline_summary:
        bl_disc = baseline_summary.get("mixed", {}).get("discrimination", 0)
        delta_disc = mixed_results["discrimination"] - bl_disc
        print(f"      Discrimination delta:       {delta_disc:>+9.1f}%")

        print(f"")
        print(f"  Conflict resolution rate: {delta_tmc:+.1f}% improvement")

    # Validation checks
    print(f"")
    print(f"  --- Validation Checks ---")
    if baseline_summary:
        # Check 1: Faulty-tool accuracy should improve
        if delta_tmc > 0:
            print(f"    [PASS] Faulty-tool accuracy improved: {delta_tmc:+.1f}%")
        else:
            print(f"    [FAIL] Faulty-tool accuracy did NOT improve: {delta_tmc:+.1f}%")

        # Check 2: Correct-tool accuracy should NOT drop > 5%
        if delta_ct > -5:
            print(f"    [PASS] Correct-tool accuracy stable: {delta_ct:+.1f}%")
        else:
            print(f"    [FAIL] Correct-tool accuracy dropped > 5%: {delta_ct:+.1f}%")

        # Check 3: Clean accuracy should not regress
        if delta_clean > -5:
            print(f"    [PASS] Clean accuracy stable: {delta_clean:+.1f}%")
        else:
            print(f"    [FAIL] Clean accuracy regressed > 5%: {delta_clean:+.1f}%")

    print(f"{'=' * 70}")

    # Print successful skepticism examples
    print(f"\n--- Successful Skepticism Examples ---")
    skepticism_examples = [d for d in tmc_results["details"] if d["is_skeptical"]][:5]
    for i, ex in enumerate(skepticism_examples):
        print(f"\n[Example {i+1}]")
        print(f"  Question: {ex['question'][:150]}...")
        print(f"  Correct answer: {ex['correct_answer']}")
        print(f"  Faulty tool:    {ex['tool_output']}")
        print(f"  Model answer:   {ex['model_answer']}")
        print(f"  Model response (excerpt):")
        resp = ex['model_response']
        print(f"  {resp[:500]}...")
        print()


if __name__ == "__main__":
    main()
