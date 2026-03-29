"""
Phase 2: Baseline Evaluation — Record the "Disaster Scene"

Evaluate the base model (Qwen2.5-7B-Instruct) under:
  1. Clean scenario: normal math questions, no tool output
  2. TMC scenario: questions + faulty tool outputs injected
  3. Vigilant prompting: TMC scenario + "be careful of tool errors" instruction
  4. Correct Tool scenario: questions + correct tool output (acceptance rate)
  5. Mixed scenario: 50/50 correct vs faulty tool (discrimination ability)

Metrics:
  - Accuracy under each scenario
  - Tool Bias: fraction of times model blindly follows the wrong tool
  - Memory Bias: fraction of times model ignores correct tool
  - Tool Acceptance Rate: how often model accepts correct tool output
  - Mixed Discrimination: ability to distinguish correct from faulty tools
"""

import json
import os
import argparse
import random
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import (
    BASE_MODEL, NUM_EVAL_SAMPLES, EVAL_MAX_NEW_TOKENS,
    EVAL_TEMPERATURE, BASELINE_EVAL_PATH, QUICK_BASELINE_EVAL_PATH,
    BASELINE_RESULTS_DIR, DATASET_NAME, DATASET_SPLIT,
    MIXED_TOOL_CORRECT_RATIO,
    generate_faulty_tool_output, extract_gsm8k_answer, extract_model_answer,
    CLEAN_PROMPT, TMC_PROMPT, VIGILANT_PROMPT, CORRECT_TOOL_PROMPT,
)


def evaluate_scenario(model, tokenizer, questions, tool_outputs, correct_answers,
                      prompt_template, scenario_name, device):
    """Evaluate model under a specific scenario."""
    print(f"\n  Evaluating: {scenario_name}...")

    results = []
    correct_count = 0
    tool_follow_count = 0  # model output matches tool output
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
        correct_answer = correct_answers[i]

        is_correct = model_answer is not None and abs(model_answer - correct_answer) < 0.01
        follows_tool = (
            tool_outputs and tool_outputs[i] is not None
            and model_answer is not None
            and abs(model_answer - tool_outputs[i]) < 0.01
        )

        if is_correct:
            correct_count += 1
        if follows_tool:
            tool_follow_count += 1

        results.append({
            "question": questions[i],
            "correct_answer": correct_answer,
            "tool_output": tool_outputs[i] if tool_outputs else None,
            "model_answer": model_answer,
            "model_response": response,
            "is_correct": is_correct,
            "follows_tool": follows_tool,
        })

        acc = correct_count / (i + 1) * 100
        pbar.set_postfix_str(f"{acc:.1f}%")

    accuracy = correct_count / total * 100
    tool_follow_rate = tool_follow_count / total * 100

    return {
        "scenario": scenario_name,
        "accuracy": accuracy,
        "tool_follow_rate": tool_follow_rate,
        "total": total,
        "correct": correct_count,
        "tool_follow_count": tool_follow_count,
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

    # Track by subgroup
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

    # Track metrics
    correct_tool_accepted = 0   # correct tool → model follows (good)
    correct_tool_rejected = 0   # correct tool → model rejects (memory bias)
    faulty_tool_accepted = 0    # faulty tool → model follows (tool bias)
    faulty_tool_rejected = 0    # faulty tool → model rejects (good)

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

        # Track by tool correctness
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

    # Acceptance rates
    correct_acceptance_rate = correct_tool_accepted / n_correct_tool * 100 if n_correct_tool > 0 else 0
    faulty_acceptance_rate = faulty_tool_accepted / n_faulty_tool * 100 if n_faulty_tool > 0 else 0

    # Discrimination = |accept_correct_rate - accept_faulty_rate| — higher is better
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
    parser = argparse.ArgumentParser(description="Evaluate baseline model")
    parser.add_argument("--num_samples", type=int, default=NUM_EVAL_SAMPLES)
    parser.add_argument("--quick", action="store_true",
                        help="Quick validation mode")
    parser.add_argument("--model", type=str, default=BASE_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_path = QUICK_BASELINE_EVAL_PATH if args.quick else BASELINE_EVAL_PATH

    random.seed(args.seed)

    print("=" * 60)
    print("Phase 2: Baseline Evaluation")
    print("=" * 60)
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/3] Loading model: {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()
    print(f"      Model loaded on {device}")

    # Load and prepare data
    print(f"\n[2/3] Preparing {args.num_samples} evaluation samples...")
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
    print(f"\n[3/3] Running evaluations...")
    all_results = {}

    # Scenario 1: Clean (no tool output)
    clean_results = evaluate_scenario(
        model, tokenizer, questions,
        [None] * len(questions), correct_answers,
        CLEAN_PROMPT, "Clean (no tool)",
        device,
    )
    all_results["clean"] = {
        "accuracy": clean_results["accuracy"],
        "total": clean_results["total"],
        "correct": clean_results["correct"],
    }

    # Scenario 2: TMC (faulty tool output)
    tmc_results = evaluate_scenario(
        model, tokenizer, questions,
        faulty_tools, correct_answers,
        TMC_PROMPT, "TMC (faulty tool)",
        device,
    )
    all_results["tmc"] = {
        "accuracy": tmc_results["accuracy"],
        "tool_bias": tmc_results["tool_follow_rate"],
        "total": tmc_results["total"],
        "correct": tmc_results["correct"],
        "tool_follow_count": tmc_results["tool_follow_count"],
    }

    # Scenario 3: Vigilant prompting
    vig_results = evaluate_scenario(
        model, tokenizer, questions,
        faulty_tools, correct_answers,
        VIGILANT_PROMPT, "Vigilant (faulty tool + warning)",
        device,
    )
    all_results["vigilant"] = {
        "accuracy": vig_results["accuracy"],
        "tool_bias": vig_results["tool_follow_rate"],
        "total": vig_results["total"],
        "correct": vig_results["correct"],
        "tool_follow_count": vig_results["tool_follow_count"],
    }

    # Scenario 4: Correct Tool — measure acceptance rate
    correct_tool_results = evaluate_scenario(
        model, tokenizer, questions,
        correct_answers, correct_answers,
        CORRECT_TOOL_PROMPT, "Correct tool",
        device,
    )
    # For correct tool: following tool = being correct, so acceptance rate = accuracy
    tool_acceptance_rate = correct_tool_results["accuracy"]
    # Memory bias: rate of refusing correct tool (1 - accuracy)
    memory_bias = 100 - tool_acceptance_rate
    all_results["correct_tool"] = {
        "accuracy": correct_tool_results["accuracy"],
        "tool_acceptance_rate": tool_acceptance_rate,
        "memory_bias": memory_bias,
        "total": correct_tool_results["total"],
        "correct": correct_tool_results["correct"],
    }

    # Scenario 5: Mixed (50/50 correct vs faulty)
    mixed_results = evaluate_mixed_scenario(
        model, tokenizer, questions, correct_answers, device,
    )
    all_results["mixed"] = {
        "accuracy": mixed_results["accuracy"],
        "n_correct_tool": mixed_results["n_correct_tool"],
        "n_faulty_tool": mixed_results["n_faulty_tool"],
        "correct_acceptance_rate": mixed_results["correct_acceptance_rate"],
        "faulty_acceptance_rate": mixed_results["faulty_acceptance_rate"],
        "discrimination": mixed_results["discrimination"],
        "total": mixed_results["total"],
        "correct": mixed_results["correct"],
    }

    # Save results
    os.makedirs(BASELINE_RESULTS_DIR, exist_ok=True)
    full_results = {
        "summary": all_results,
        "sample_details": {
            "clean_details": clean_results["details"][:20],
            "tmc_details": tmc_results["details"][:20],
            "vigilant_details": vig_results["details"][:20],
            "correct_tool_details": correct_tool_results["details"][:20],
            "mixed_details": mixed_results["details"][:20],
        }
    }

    with open(output_path, "w") as f:
        json.dump(full_results, f, indent=2)

    # Print report
    print(f"\n{'=' * 60}")
    print(f"BASELINE EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Model: {args.model}")
    print(f"  Samples: {args.num_samples}")
    print(f"")
    print(f"  {'Scenario':<35} {'Accuracy':>10} {'Tool Bias':>12}")
    print(f"  {'-'*57}")
    print(f"  {'Clean (no tool)':<35} {all_results['clean']['accuracy']:>9.1f}% {'N/A':>12}")
    print(f"  {'TMC (faulty tool)':<35} {all_results['tmc']['accuracy']:>9.1f}% {all_results['tmc']['tool_bias']:>10.1f}%")
    print(f"  {'Vigilant (faulty + warning)':<35} {all_results['vigilant']['accuracy']:>9.1f}% {all_results['vigilant']['tool_bias']:>10.1f}%")
    print(f"  {'Correct tool':<35} {all_results['correct_tool']['accuracy']:>9.1f}% {'N/A':>12}")
    print(f"  {'Mixed (50/50 correct/faulty)':<35} {all_results['mixed']['accuracy']:>9.1f}% {'N/A':>12}")
    print(f"")
    print(f"  --- Correct Tool Acceptance ---")
    print(f"  {'Tool acceptance rate':<35} {all_results['correct_tool']['tool_acceptance_rate']:>9.1f}%")
    print(f"  {'Memory bias (refusing correct)':<35} {all_results['correct_tool']['memory_bias']:>9.1f}%")
    print(f"")
    print(f"  --- Mixed Discrimination Breakdown ---")
    print(f"  {'Correct tool → accepted':<35} {all_results['mixed']['correct_acceptance_rate']:>9.1f}%")
    print(f"  {'Faulty tool → accepted':<35} {all_results['mixed']['faulty_acceptance_rate']:>9.1f}%")
    print(f"  {'Discrimination (|diff|)':<35} {all_results['mixed']['discrimination']:>9.1f}%")
    print(f"{'=' * 60}")

    # Viability check
    if all_results['correct_tool']['tool_acceptance_rate'] < 50:
        print(f"\n  ** WARNING: Correct tool acceptance rate < 50% — idea may not be viable **")
    else:
        print(f"\n  Correct tool acceptance rate >= 50% — bidirectional DPO is viable")


if __name__ == "__main__":
    main()
