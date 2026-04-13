#!/usr/bin/env bash
# scripts/run_all_experiments.sh
# ─────────────────────────────────────────────────────────────────────────────
# Reproduces all ACDI-ICS paper results end-to-end.
# Assumes preprocessed data exists in data/processed/.
#
# Usage:
#   bash scripts/run_all_experiments.sh [--dataset swat|wadi] [--gpu 0]
# ─────────────────────────────────────────────────────────────────────────────

set -e  # Exit on any error

DATASET=${1:-swat}
GPU=${2:-0}

export CUDA_VISIBLE_DEVICES=$GPU

echo "══════════════════════════════════════════════════════"
echo " ACDI-ICS Full Experiment Pipeline"
echo " Dataset: $DATASET  |  GPU: $GPU"
echo "══════════════════════════════════════════════════════"

CFG="configs/ddpm_${DATASET}.yaml"

# ── Step 1: Train Conditional DDPM ───────────────────────────────────────────
echo ""
echo "[ 1/6 ] Training Conditional DDPM..."
python experiments/train_ddpm.py --config "$CFG"

# ── Step 2: Generate Synthetic Failures ──────────────────────────────────────
echo ""
echo "[ 2/6 ] Generating Synthetic Failure Sequences..."
python experiments/generate_synthetic.py \
    --checkpoint "checkpoints/ddpm_${DATASET}_best.pt" \
    --config "$CFG" \
    --n_samples 5000 \
    --output "data/synthetic/${DATASET}_synth.pt"

# ── Step 3: Train Baseline PdM (M1 — real only) ──────────────────────────────
echo ""
echo "[ 3/6 ] Training Baseline PdM (M1 — real only)..."
python experiments/train_pdm.py \
    --config "$CFG" \
    --mode baseline \
    --checkpoint_out "checkpoints/pdm_M1_${DATASET}.pt"

# ── Step 4: Train PdM + Synthetic (M2) ───────────────────────────────────────
echo ""
echo "[ 4/6 ] Training PdM + Synthetic (M2)..."
python experiments/train_pdm.py \
    --config "$CFG" \
    --mode synth \
    --synthetic "data/synthetic/${DATASET}_synth.pt" \
    --checkpoint_out "checkpoints/pdm_M2_${DATASET}.pt"

# ── Step 5: Train ACDI-ICS (M3 — adversarial-aware) ─────────────────────────
echo ""
echo "[ 5/6 ] Training ACDI-ICS (M3 — adversarial-aware + TRADES)..."
python experiments/train_pdm.py \
    --config "$CFG" \
    --mode acdi_ics \
    --synthetic "data/synthetic/${DATASET}_synth.pt" \
    --checkpoint_out "checkpoints/pdm_M3_acdi_ics_${DATASET}.pt"

# ── Step 6: Full Robustness Evaluation ───────────────────────────────────────
echo ""
echo "[ 6/6 ] Evaluating Robustness Across All Models..."

for MODEL in M1 M2 "M3_acdi_ics"; do
    echo "  → Evaluating $MODEL..."
    python experiments/evaluate_robustness.py \
        --checkpoint "checkpoints/pdm_${MODEL}_${DATASET}.pt" \
        --data       "data/processed/${DATASET}/test.pt" \
        --attacks    fgsm pgd \
        --epsilons   0.01569 0.03137 \
        --output     "results/metrics/${DATASET}_${MODEL}_robustness.json"
done

# ── Step 7: Certified Robustness ─────────────────────────────────────────────
echo ""
echo "[ Bonus ] Randomized Smoothing Certification (M3)..."
python experiments/certify.py \
    --checkpoint "checkpoints/pdm_M3_acdi_ics_${DATASET}.pt" \
    --data       "data/processed/${DATASET}/test.pt" \
    --sigma      0.12 \
    --n          10000 \
    --output     "results/metrics/${DATASET}_certified.json"

echo ""
echo "══════════════════════════════════════════════════════"
echo " All experiments complete!"
echo " Results → results/metrics/"
echo " Figures → results/figures/"
echo "══════════════════════════════════════════════════════"
