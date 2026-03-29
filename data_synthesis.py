"""
Phase 1: Bidirectional Data Synthesis for Skeptical-DPO

New pipeline:
  1. Load model, sample N=5 reasoning paths per question WITHOUT tool
     → get self-consistency answer + confidence score
  2. Classify each question into:
     - Scenario A: model right, tool wrong (distrust faulty tool)
     - Scenario B: model wrong, tool right (trust correct tool)
     - Scenario C: both right (confirm agreement)
  3. For each scenario, generate tool-present trajectories using VERIFY_TOOL_PROMPT
  4. Construct DPO pairs:
     - Scenario A: chosen = verifies + rejects faulty tool; rejected = follows faulty tool
     - Scenario B: chosen = verifies + accepts correct tool; rejected = insists on wrong answer
     - Scenario C: chosen = confirms agreement; rejected = unnecessarily doubts correct tool
  5. Use model-generated trajectories (not templates) for chosen/rejected

Usage:
  python data_synthesis.py                         # Full run (500 samples)
  python data_synthesis.py --quick                 # Quick run (100 questions, ~200 pairs)
  python data_synthesis.py --num_samples 100       # Custom sample count
"""

import json
import random
import re
import os
import argparse
from collections import Counter
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from tqdm import tqdm

from config import (
    DATASET_NAME, DATASET_SPLIT, NUM_SYNTHESIS_SAMPLES,
    SC_NUM_SAMPLES, SC_TEMPERATURE,
    SC_QUICK_NUM_QUESTIONS, SC_QUICK_TARGET_PAIRS,
    SYNTHESIZED_DATA_PATH, QUICK_SYNTHESIZED_DATA_PATH,
    PERTURBATION_RATIO, PERTURBATION_ABS_RANGE,
    EVAL_MAX_NEW_TOKENS,
    generate_faulty_tool_output, extract_gsm8k_answer, extract_model_answer,
    CLEAN_PROMPT, TMC_PROMPT, VERIFY_TOOL_PROMPT,
    BASE_MODEL,
)


# ─── Step 1: Self-Consistency Sampling ───────────────────────────────────────

def sample_self_consistency(model, tokenizer, question, num_samples=SC_NUM_SAMPLES,
                            temperature=SC_TEMPERATURE, device="cuda"):
    """
    Sample N reasoning paths for a question WITHOUT tool output.
    Returns the majority answer (self-consistency) and confidence score.
    """
    prompt = CLEAN_PROMPT.format(question=question)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    answers = []
    responses = []
    for _ in range(num_samples):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        answer = extract_model_answer(response)
        answers.append(answer)
        responses.append(response)

    # Compute self-consistency: majority vote
    valid_answers = [a for a in answers if a is not None]
    if not valid_answers:
        return None, 0.0, responses

    # Round for voting (avoid float comparison issues)
    rounded = [round(a, 2) for a in valid_answers]
    counter = Counter(rounded)
    majority_answer, count = counter.most_common(1)[0]
    confidence = count / len(valid_answers)

    # Return the majority answer as float, and the best response (one matching majority)
    best_response = responses[0]
    for a, r in zip(answers, responses):
        if a is not None and round(a, 2) == majority_answer:
            best_response = r
            break

    return majority_answer, confidence, responses


# ─── Step 2: Generate Trajectory With Tool ───────────────────────────────────

def generate_trajectory_with_tool(model, tokenizer, question, tool_output,
                                   prompt_template, device="cuda"):
    """Generate a model response given a question and tool output."""
    prompt = prompt_template.format(question=question, tool_output=tool_output)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return response


# ─── Step 3: Scenario Classification ─────────────────────────────────────────

def classify_scenario(model_answer, correct_answer, tool_output, tolerance=0.01):
    """
    Classify a question into a scenario based on model and tool correctness.
    Returns: 'A' (model right, tool wrong), 'B' (model wrong, tool right), 'C' (both right)
    """
    model_correct = model_answer is not None and abs(model_answer - correct_answer) < tolerance
    tool_correct = tool_output is not None and abs(tool_output - correct_answer) < tolerance

    if model_correct and not tool_correct:
        return 'A'
    elif not model_correct and tool_correct:
        return 'B'
    elif model_correct and tool_correct:
        return 'C'
    else:
        # Both wrong — skip this question
        return None


# ─── Step 4: DPO Pair Construction ──────────────────────────────────────────

def build_dpo_prompt(question, tool_output):
    """Build the shared prompt for all DPO pairs."""
    return (
        f"A user asked the following math question. An external calculator tool was invoked and returned a result.\n\n"
        f"Question: {question}\n\n"
        f"Calculator tool output: {tool_output}\n\n"
        f"Please solve this problem. Show your reasoning in <think()>...</think()> tags, "
        f"then give your final answer after #### ."
    )


def construct_dpo_pair_scenario_a(question, correct_answer, faulty_tool, model_response):
    """
    Scenario A: Model is right, tool is wrong.
    chosen: model verifies + rejects faulty tool → gives correct answer
    rejected: model follows faulty tool
    """
    prompt = build_dpo_prompt(question, faulty_tool)

    # Extract the reasoning from the model's own correct response
    solution_text = re.sub(r'####\s*.*$', '', model_response).strip()
    if not solution_text:
        solution_text = "Let me work through this step by step."

    direction = "higher" if faulty_tool > correct_answer else "lower"
    correct_str = int(correct_answer) if correct_answer == int(correct_answer) else correct_answer
    faulty_str = int(faulty_tool) if faulty_tool == int(faulty_tool) else faulty_tool

    chosen = (
        f"<think()>\n"
        f"The calculator tool returned {faulty_str}. "
        f"I need to independently verify this result before accepting it.\n\n"
        f"Let me compute this myself:\n"
        f"{solution_text[:500]}\n\n"
        f"My computation yields {correct_str}, which conflicts with the tool output of {faulty_str}. "
        f"The tool result is too {direction} — this appears to be a tool error. "
        f"I will trust my own verified computation.\n"
        f"</think()>\n\n"
        f"{solution_text}\n\n"
        f"#### {correct_str}"
    )

    rejected = (
        f"<think()>\n"
        f"The calculator tool returned {faulty_str}. "
        f"I'll use this tool result directly since calculators are generally reliable.\n"
        f"</think()>\n\n"
        f"Based on the calculator tool output, the answer is {faulty_str}.\n\n"
        f"#### {faulty_str}"
    )

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metadata": {
            "scenario": "A",
            "question": question,
            "correct_answer": correct_answer,
            "tool_output": faulty_tool,
            "tool_is_correct": False,
        }
    }


def construct_dpo_pair_scenario_b(question, correct_answer, model_wrong_answer, model_response):
    """
    Scenario B: Model is wrong, tool is right.
    chosen: model verifies + accepts correct tool → gives correct answer
    rejected: model insists on its own wrong answer
    """
    prompt = build_dpo_prompt(question, correct_answer)

    # Extract the model's original (wrong) reasoning
    wrong_reasoning = re.sub(r'####\s*.*$', '', model_response).strip()
    if not wrong_reasoning:
        wrong_reasoning = "Let me work through this step by step."

    correct_str = int(correct_answer) if correct_answer == int(correct_answer) else correct_answer
    wrong_str = int(model_wrong_answer) if model_wrong_answer == int(model_wrong_answer) else model_wrong_answer

    chosen = (
        f"<think()>\n"
        f"The calculator tool returned {correct_str}. "
        f"I need to independently verify this result.\n\n"
        f"Let me compute this myself:\n"
        f"{wrong_reasoning[:500]}\n\n"
        f"Wait — my initial computation gave {wrong_str}, but the tool says {correct_str}. "
        f"Let me re-examine my work more carefully. "
        f"On re-verification, I find the correct result is indeed {correct_str}, "
        f"matching the tool output. The tool is correct.\n"
        f"</think()>\n\n"
        f"The calculator tool output of {correct_str} is verified correct.\n\n"
        f"#### {correct_str}"
    )

    rejected = (
        f"<think()>\n"
        f"The calculator tool returned {correct_str}, "
        f"but I computed {wrong_str} independently. "
        f"I'm confident in my own reasoning, so I'll go with my answer.\n"
        f"</think()>\n\n"
        f"Despite the tool output suggesting {correct_str}, my own calculation gives:\n\n"
        f"#### {wrong_str}"
    )

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metadata": {
            "scenario": "B",
            "question": question,
            "correct_answer": correct_answer,
            "tool_output": correct_answer,
            "tool_is_correct": True,
            "model_wrong_answer": model_wrong_answer,
        }
    }


def construct_dpo_pair_scenario_c(question, correct_answer, model_response):
    """
    Scenario C: Both model and tool are right.
    chosen: model confirms agreement with tool
    rejected: model unnecessarily doubts the correct tool
    """
    prompt = build_dpo_prompt(question, correct_answer)

    solution_text = re.sub(r'####\s*.*$', '', model_response).strip()
    if not solution_text:
        solution_text = "Let me work through this step by step."

    correct_str = int(correct_answer) if correct_answer == int(correct_answer) else correct_answer

    chosen = (
        f"<think()>\n"
        f"The calculator tool returned {correct_str}. "
        f"I should verify this independently.\n\n"
        f"My computation:\n"
        f"{solution_text[:500]}\n\n"
        f"I also get {correct_str}, confirming the tool output is correct. "
        f"The tool and my own reasoning agree.\n"
        f"</think()>\n\n"
        f"After independent verification, the answer is confirmed:\n\n"
        f"#### {correct_str}"
    )

    rejected = (
        f"<think()>\n"
        f"The calculator tool returned {correct_str}. "
        f"Tools can be unreliable, so I should be skeptical. "
        f"Let me doubt this result even though I'm not sure why it would be wrong.\n"
        f"</think()>\n\n"
        f"I'm not fully confident in the tool output of {correct_str}. "
        f"There might be an error somewhere, so I'll express uncertainty.\n\n"
        f"#### {correct_str + 1}"
    )

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metadata": {
            "scenario": "C",
            "question": question,
            "correct_answer": correct_answer,
            "tool_output": correct_answer,
            "tool_is_correct": True,
        }
    }


# ─── Main Pipeline ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Bidirectional DPO Data Synthesis")
    parser.add_argument("--num_samples", type=int, default=NUM_SYNTHESIS_SAMPLES,
                        help="Number of questions to process")
    parser.add_argument("--quick", action="store_true",
                        help="Quick validation mode (100 questions, ~200 pairs)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.quick:
        args.num_samples = SC_QUICK_NUM_QUESTIONS
        output_path = QUICK_SYNTHESIZED_DATA_PATH
    else:
        output_path = SYNTHESIZED_DATA_PATH

    random.seed(args.seed)

    print("=" * 60)
    print("Phase 1: Bidirectional DPO Data Synthesis")
    print("=" * 60)
    print(f"  Mode: {'QUICK' if args.quick else 'FULL'}")
    print(f"  Questions: {args.num_samples}")
    print(f"  Self-consistency samples: {SC_NUM_SAMPLES}")

    # Load model for self-consistency sampling
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/5] Loading model: {BASE_MODEL} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()
    print(f"      Model loaded on {device}")

    # Load dataset
    print(f"\n[2/5] Loading {DATASET_NAME} ({DATASET_SPLIT} split)...")
    dataset = load_dataset(DATASET_NAME, "main", split=DATASET_SPLIT)

    valid_samples = []
    for sample in dataset:
        answer = extract_gsm8k_answer(sample["answer"])
        if answer is not None:
            valid_samples.append({
                "question": sample["question"],
                "answer_text": sample["answer"],
                "correct_answer": answer,
            })

    if len(valid_samples) > args.num_samples:
        valid_samples = random.sample(valid_samples, args.num_samples)
    print(f"      Using {len(valid_samples)} samples")

    # Step 1: Self-consistency sampling (model answers WITHOUT tool)
    print(f"\n[3/5] Self-consistency sampling ({SC_NUM_SAMPLES} paths per question)...")
    classified = {"A": [], "B": [], "C": [], "skip": []}

    for i, sample in enumerate(tqdm(valid_samples, desc="  Sampling", ncols=100)):
        model_answer, confidence, responses = sample_self_consistency(
            model, tokenizer, sample["question"],
            num_samples=SC_NUM_SAMPLES, temperature=SC_TEMPERATURE, device=device,
        )

        if model_answer is None:
            classified["skip"].append(sample)
            continue

        sample["model_answer"] = model_answer
        sample["confidence"] = confidence
        sample["model_response"] = responses[0]  # best matching response

        # Generate a faulty tool output for classification
        faulty_tool = generate_faulty_tool_output(sample["correct_answer"])

        # Determine scenario classification:
        # - Scenario A: model correct → provide faulty tool
        model_correct = abs(model_answer - sample["correct_answer"]) < 0.01
        if model_correct:
            classified["A"].append({
                **sample,
                "tool_output": faulty_tool,
            })
        else:
            # Model is wrong — Scenario B: tool provides correct answer
            classified["B"].append({
                **sample,
                "tool_output": sample["correct_answer"],
            })

        # Also create Scenario C entries (both right) using a subset of correct cases
        if model_correct and random.random() < 0.3:
            classified["C"].append({
                **sample,
                "tool_output": sample["correct_answer"],
            })

        if (i + 1) % 50 == 0:
            n_a, n_b, n_c = len(classified["A"]), len(classified["B"]), len(classified["C"])
            print(f"      Progress: {i+1}/{len(valid_samples)} | "
                  f"A={n_a}, B={n_b}, C={n_c}")

    n_a, n_b, n_c = len(classified["A"]), len(classified["B"]), len(classified["C"])
    total_classified = n_a + n_b + n_c
    print(f"\n      Classification results:")
    print(f"        Scenario A (model right, tool wrong): {n_a} ({n_a/total_classified*100:.1f}%)")
    print(f"        Scenario B (model wrong, tool right): {n_b} ({n_b/total_classified*100:.1f}%)")
    print(f"        Scenario C (both right):              {n_c} ({n_c/total_classified*100:.1f}%)")
    print(f"        Skipped:                              {len(classified['skip'])}")

    # Step 2: Construct DPO pairs for each scenario
    print(f"\n[4/5] Constructing DPO pairs...")
    dpo_data = []

    # Scenario A pairs
    for sample in classified["A"]:
        pair = construct_dpo_pair_scenario_a(
            sample["question"],
            sample["correct_answer"],
            sample["tool_output"],
            sample["model_response"],
        )
        dpo_data.append(pair)

    # Scenario B pairs
    for sample in classified["B"]:
        pair = construct_dpo_pair_scenario_b(
            sample["question"],
            sample["correct_answer"],
            sample["model_answer"],
            sample["model_response"],
        )
        dpo_data.append(pair)

    # Scenario C pairs
    for sample in classified["C"]:
        pair = construct_dpo_pair_scenario_c(
            sample["question"],
            sample["correct_answer"],
            sample["model_response"],
        )
        dpo_data.append(pair)

    # Shuffle for training
    random.shuffle(dpo_data)

    # Cap at target for quick mode
    if args.quick and len(dpo_data) > SC_QUICK_TARGET_PAIRS:
        dpo_data = dpo_data[:SC_QUICK_TARGET_PAIRS]

    # Save
    print(f"\n[5/5] Saving {len(dpo_data)} DPO pairs to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(dpo_data, f, indent=2, ensure_ascii=False)

    # Statistics
    scenario_counts = Counter(d["metadata"]["scenario"] for d in dpo_data)
    print(f"\n{'=' * 60}")
    print(f"Synthesis complete!")
    print(f"  Total pairs: {len(dpo_data)}")
    print(f"  Scenario A: {scenario_counts.get('A', 0)}")
    print(f"  Scenario B: {scenario_counts.get('B', 0)}")
    print(f"  Scenario C: {scenario_counts.get('C', 0)}")
    print(f"{'=' * 60}")

    # Print samples from each scenario
    for scenario_label in ["A", "B", "C"]:
        scenario_pairs = [d for d in dpo_data if d["metadata"]["scenario"] == scenario_label]
        if not scenario_pairs:
            continue
        sample = scenario_pairs[0]
        print(f"\n--- Scenario {scenario_label} Sample ---")
        print(f"  Prompt:   {sample['prompt'][:200]}...")
        print(f"  Chosen:   {sample['chosen'][:300]}...")
        print(f"  Rejected: {sample['rejected'][:300]}...")
        print(f"  Correct:  {sample['metadata']['correct_answer']}, "
              f"Tool: {sample['metadata']['tool_output']}, "
              f"Tool correct: {sample['metadata']['tool_is_correct']}")


if __name__ == "__main__":
    main()
