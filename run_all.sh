#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  Skeptical-DPO: Full Experiment Pipeline
#  Usage: bash run_all.sh [STAGE]
#  Stages: data | baseline | train | eval | quick | all
# ═══════════════════════════════════════════════════════════════

set -e

STAGE="${1:-all}"
# To install dependencies in tmc env:
#   conda activate tmc
#   pip install torch torchvision torchaudio  # adjust CUDA version as needed
#   pip install -r requirements.txt
ENV="/home/shichen/miniconda3/envs/tmc/bin/python"
WORKDIR="/home/storage/lzq/tmcdpo"

cd "$WORKDIR"

export CUDA_VISIBLE_DEVICES=0  # Use GPU 0 (H100 80GB, free)

case "$STAGE" in
    data)
        echo ">>> Stage 1: Data Synthesis"
        $ENV data_synthesis.py --num_samples 500
        ;;
    baseline)
        echo ">>> Stage 2: Baseline Evaluation"
        $ENV eval_baseline.py --num_samples 200
        ;;
    train)
        echo ">>> Stage 3: DPO Training"
        $ENV train_dpo.py --num_epochs 1
        ;;
    eval)
        echo ">>> Stage 4: Post-DPO Evaluation"
        $ENV eval_dpo.py --num_samples 200
        ;;
    quick)
        echo "========================================"
        echo "  QUICK VALIDATION: Bidirectional DPO"
        echo "========================================"
        echo ""
        echo ">>> Quick Stage 1/4: Bidirectional Data Synthesis (100 questions, ~200 pairs)"
        $ENV data_synthesis.py --quick
        echo ""
        echo ">>> Quick Stage 2/4: Baseline Evaluation (200 samples, 5 scenarios)"
        $ENV eval_baseline.py --quick --num_samples 200
        echo ""
        echo ">>> Quick Stage 3/4: DPO Training (200 steps)"
        $ENV train_dpo.py --quick
        echo ""
        echo ">>> Quick Stage 4/4: Post-DPO Evaluation (200 samples, 5 scenarios)"
        $ENV eval_dpo.py --quick --num_samples 200
        ;;
    all)
        echo ">>> Full Pipeline: All Stages"
        echo ""
        echo ">>> Stage 1/4: Data Synthesis"
        $ENV data_synthesis.py --num_samples 500
        echo ""
        echo ">>> Stage 2/4: Baseline Evaluation"
        $ENV eval_baseline.py --num_samples 200
        echo ""
        echo ">>> Stage 3/4: DPO Training"
        $ENV train_dpo.py --num_epochs 1
        echo ""
        echo ">>> Stage 4/4: Post-DPO Evaluation"
        $ENV eval_dpo.py --num_samples 200
        ;;
    *)
        echo "Unknown stage: $STAGE"
        echo "Usage: bash run_all.sh [data|baseline|train|eval|quick|all]"
        exit 1
        ;;
esac

echo ""
echo ">>> Done!"
