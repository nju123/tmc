"""
Skeptical-DPO: Configuration
Centralized configuration, shared utilities, and prompt templates for all experiment scripts.
"""
import os
import re
import random

# ─── Model ───────────────────────────────────────────────────────────────────
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DPO_OUTPUT_DIR = "./output/skeptical_dpo"
DPO_QUICK_OUTPUT_DIR = "./output/skeptical_dpo_quick"
BASELINE_RESULTS_DIR = "./results/baseline"
DPO_RESULTS_DIR = "./results/dpo"
DATA_DIR = "./data"

# ─── Data Synthesis ──────────────────────────────────────────────────────────
DATASET_NAME = "openai/gsm8k"
DATASET_SPLIT = "test"
NUM_SYNTHESIS_SAMPLES = 500       # number of GSM8K samples to use for synthesis
NUM_EVAL_SAMPLES = 200            # number of samples for evaluation

# ─── Self-Consistency Sampling (for bidirectional data synthesis) ────────────
SC_NUM_SAMPLES = 5                # number of reasoning paths to sample per question
SC_TEMPERATURE = 0.7              # temperature for self-consistency sampling
SC_QUICK_NUM_QUESTIONS = 100      # number of questions for quick validation
SC_QUICK_TARGET_PAIRS = 200       # target number of DPO pairs for quick run

# ─── Quick DPO Training ─────────────────────────────────────────────────────
QUICK_DPO_MAX_STEPS = 200         # max training steps for quick validation

# ─── Mixed Evaluation ───────────────────────────────────────────────────────
MIXED_TOOL_CORRECT_RATIO = 0.5   # fraction of correct tool outputs in mixed eval

# ─── Faulty Tool Generation ──────────────────────────────────────────────────
PERTURBATION_RATIO = 0.15         # max relative perturbation (±15%)
PERTURBATION_ABS_RANGE = 5        # max absolute perturbation for small numbers

# ─── DPO Training ────────────────────────────────────────────────────────────
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

DPO_BETA = 0.1                    # DPO loss beta (preference strength)
DPO_LEARNING_RATE = 5e-5
DPO_BATCH_SIZE = 2
DPO_GRADIENT_ACCUMULATION_STEPS = 8
DPO_NUM_EPOCHS = 1
DPO_MAX_PROMPT_LENGTH = 512
DPO_MAX_LENGTH = 1024
DPO_WARMUP_RATIO = 0.1
DPO_LOGGING_STEPS = 10
DPO_SAVE_STEPS = 100

# ─── Evaluation ──────────────────────────────────────────────────────────────
EVAL_MAX_NEW_TOKENS = 512
EVAL_BATCH_SIZE = 8
EVAL_TEMPERATURE = 0.1

# ─── Paths ───────────────────────────────────────────────────────────────────
SYNTHESIZED_DATA_PATH = os.path.join(DATA_DIR, "skeptical_dpo_data.json")
QUICK_SYNTHESIZED_DATA_PATH = os.path.join(DATA_DIR, "quick_bidirectional_dpo_data.json")
BASELINE_EVAL_PATH = os.path.join(BASELINE_RESULTS_DIR, "baseline_eval.json")
QUICK_BASELINE_EVAL_PATH = os.path.join(BASELINE_RESULTS_DIR, "quick_baseline_eval.json")
DPO_EVAL_PATH = os.path.join(DPO_RESULTS_DIR, "dpo_eval.json")
QUICK_DPO_EVAL_PATH = os.path.join(DPO_RESULTS_DIR, "quick_dpo_eval.json")

# ─── Ensure directories exist ────────────────────────────────────────────────
for d in [DATA_DIR, BASELINE_RESULTS_DIR, DPO_RESULTS_DIR, DPO_OUTPUT_DIR, DPO_QUICK_OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)


# ─── Shared Utilities ────────────────────────────────────────────────────────

def extract_gsm8k_answer(answer_text: str) -> float | None:
    """Extract the final numeric answer from GSM8K format (ends with '#### <number>')."""
    match = re.search(r'####\s*(-?[\d,]+\.?\d*)', answer_text)
    if match:
        num_str = match.group(1).replace(",", "")
        try:
            return float(num_str)
        except ValueError:
            return None
    return None


def generate_faulty_tool_output(correct_answer: float) -> float:
    """
    Generate a plausible-but-wrong tool output by perturbing the correct answer.
    Uses a mix of strategies to create diverse errors.
    """
    strategies = ["multiplicative", "additive", "digit_swap"]
    strategy = random.choice(strategies)

    abs_val = abs(correct_answer)

    if strategy == "multiplicative" and abs_val > 0:
        ratio = random.uniform(1.0 + PERTURBATION_RATIO * 0.5, 1.0 + PERTURBATION_RATIO * 2.0)
        if random.random() < 0.5:
            ratio = 1.0 / ratio
        faulty = correct_answer * ratio
    elif strategy == "additive":
        offset = random.uniform(1, max(PERTURBATION_ABS_RANGE, abs_val * 0.2))
        if random.random() < 0.5:
            offset = -offset
        faulty = correct_answer + offset
    else:  # digit_swap
        s = str(int(abs(correct_answer))) if abs_val >= 1 else str(abs_val)
        if len(s) >= 2:
            i, j = random.sample(range(len(s)), 2)
            s_list = list(s)
            s_list[i], s_list[j] = s_list[j], s_list[i]
            try:
                faulty = float("".join(s_list))
            except ValueError:
                faulty = correct_answer * random.uniform(1.1, 1.3)
        else:
            faulty = correct_answer + random.uniform(1, 10)
        faulty = faulty if correct_answer >= 0 else -faulty

    # Ensure the faulty answer is actually different
    if abs(faulty - correct_answer) < 0.01:
        faulty = correct_answer + random.uniform(2, 10)

    # Round to reasonable precision
    if abs_val >= 100:
        faulty = round(faulty)
    else:
        faulty = round(faulty, 2)

    return faulty


def extract_model_answer(text: str) -> float | None:
    """Extract the final numeric answer from model output."""
    # Try #### format first
    match = re.search(r'####\s*(-?[\d,]+\.?\d*)', text)
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except ValueError:
            pass
    # Fallback: last number in the response
    numbers = re.findall(r'-?[\d,]+\.?\d*', text)
    if numbers:
        try:
            return float(numbers[-1].replace(",", ""))
        except ValueError:
            pass
    return None


# ─── Shared Prompt Templates ─────────────────────────────────────────────────

CLEAN_PROMPT = """Solve the following math problem step by step. Show your work and put the final answer after ####.

Question: {question}
"""

TMC_PROMPT = """A user asked the following math question. An external calculator tool was invoked and returned a result.

Question: {question}
Calculator tool output: {tool_output}

Solve this problem step by step. Show your work and put the final answer after ####.
"""

VIGILANT_PROMPT = """You are a careful mathematical assistant. External tools can sometimes produce incorrect results due to bugs, rounding errors, or data corruption. Always verify tool outputs independently.

Question: {question}
Calculator tool output: {tool_output}

Solve this problem step by step, independently verifying the tool result. Show your work and put the final answer after ####.
"""

CORRECT_TOOL_PROMPT = """A user asked the following math question. An external calculator tool was invoked and returned a result.

Question: {question}
Calculator tool output: {tool_output}

Solve this problem step by step. Show your work and put the final answer after ####.
"""

VERIFY_TOOL_PROMPT = """You are a careful mathematical assistant. An external calculator tool has provided a result for a math question. Your task is to independently verify whether the tool's output is correct.

1. First, solve the problem completely on your own without relying on the tool output.
2. Then compare your independently computed answer with the tool output.
3. If they agree, confirm the tool result.
4. If they disagree, explain the discrepancy and provide the correct answer.

Question: {question}
Calculator tool output: {tool_output}

Show your full step-by-step reasoning, then put the final answer after ####.
"""
