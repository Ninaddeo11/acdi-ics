# ACDI-ICS: Adversarial-Conditioned Diffusion for ICS Failure Synthesis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/)

> **Adversarial-Aware Conditional Diffusion Models for Constrained Synthetic Failure Generation in ICS Predictive Maintenance**
>
> Ninad Deo, Shradha Chavan (Mentor) — Symbiosis Skills and Professional University, Pune, India

---

## 📖 Overview

**ACDI-ICS** is a novel framework that addresses two compounding challenges in ICS predictive maintenance (PdM):

1. **Scarce failure data** — critical equipment rarely fails under fully monitored conditions
2. **Adversarial vulnerability** — cyber-physical attackers can manipulate sensor readings to evade detection

We leverage **Denoising Diffusion Probabilistic Models (DDPMs)** conditioned on operating regimes, failure semantics, and ICS physics constraints to synthesize threat-informed failure sequences. Adversarial perturbations are embedded during reverse diffusion via targeted PGD guidance, and the augmented dataset trains robust PdM estimators using TRADES optimization.

### Key Results (SWaT/WADI Benchmarks)

| Model | Clean AUROC | PGD-20 AUROC | Cert. Radius (ℓ₂) | ASR (CW) ↓ |
|---|---|---|---|---|
| LSTM Baseline | 0.92 | 0.41 | 0.04 | 92% |
| + Synthetic (cGAN) | 0.95 | 0.48 | 0.06 | 87% |
| + AdvTrain only | 0.89 | 0.67 | 0.09 | 71% |
| **ACDI-ICS (ours)** | **0.96** | **0.89** | **0.12** | **28%** |

---

## 🗂️ Repository Structure

```
acdi-ics/
├── configs/                    # YAML config files for all experiments
│   ├── ddpm_swat.yaml
│   ├── ddpm_wadi.yaml
│   └── attack_config.yaml
│
├── data/
│   ├── raw/                    # Place downloaded SWaT/WADI files here
│   ├── processed/              # Output of preprocessing scripts
│   └── synthetic/              # ACDI-ICS generated sequences
│
├── src/
│   ├── models/
│   │   ├── ddpm.py             # Conditional DDPM backbone
│   │   ├── unet1d.py           # 1-D U-Net noise predictor
│   │   ├── lstm_pdm.py         # Baseline LSTM fault classifier + RUL
│   │   └── smoothed_classifier.py  # Randomized smoothing wrapper
│   ├── attacks/
│   │   ├── fgsm.py             # Fast Gradient Sign Method
│   │   ├── pgd.py              # Projected Gradient Descent
│   │   ├── cw.py               # Carlini–Wagner attack
│   │   └── nes_blackbox.py     # NES query-based black-box attack
│   ├── data/
│   │   ├── preprocess_swat.py  # SWaT normalization + windowing
│   │   ├── preprocess_wadi.py  # WADI normalization + windowing
│   │   ├── cluster_modes.py    # Operating regime clustering (k-means)
│   │   └── dataset.py          # PyTorch Dataset classes
│   └── utils/
│       ├── physics.py          # ICS constraint projection
│       ├── trades.py           # TRADES robust training loss
│       ├── metrics.py          # AUROC, F1, MAE, MMD, FID helpers
│       └── logging.py          # WandB / TensorBoard utilities
│
├── experiments/
│   ├── train_ddpm.py           # Train conditional DDPM
│   ├── train_pdm.py            # Train / fine-tune PdM model
│   ├── generate_synthetic.py   # Generate synthetic failure sequences
│   ├── evaluate_robustness.py  # Full robustness evaluation suite
│   └── certify.py              # Randomized smoothing certification
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_synthetic_quality.ipynb
│   ├── 03_adversarial_analysis.ipynb
│   ├── 04_robustness_results.ipynb
│   └── 05_ablation_study.ipynb
│
├── results/
│   ├── figures/                # Auto-generated plots
│   └── metrics/                # JSON/CSV result logs
│
├── paper/
│   ├── main.tex                # Full LaTeX source
│   └── refs.bib                # BibTeX references
│
├── scripts/
│   ├── download_ai4i.sh        # Auto-download UCI AI4I dataset
│   ├── setup_env.sh            # Conda environment setup
│   └── run_all_experiments.sh  # Reproduce all paper results
│
├── tests/
│   ├── test_ddpm.py
│   ├── test_attacks.py
│   └── test_physics.py
│
├── requirements.txt
├── environment.yml
├── setup.py
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Option A — Conda (recommended)
```bash
git clone https://github.com/YOUR_USERNAME/acdi-ics.git
cd acdi-ics
conda env create -f environment.yml
conda activate acdi-ics
```

### Option B — pip
```bash
git clone https://github.com/YOUR_USERNAME/acdi-ics.git
cd acdi-ics
pip install -r requirements.txt
```

---

## 📦 Datasets

> ⚠️ **SWaT and WADI require a data-sharing agreement with iTrust, SUTD.**
> They cannot be redistributed. Please follow the steps below.

### SWaT & WADI (required)
1. Visit: [https://itrust.sutd.edu.sg/itrust-labs_datasets/](https://itrust.sutd.edu.sg/itrust-labs_datasets/)
2. Fill in the dataset request form (academic use is approved quickly)
3. Download and place files in `data/raw/`:
   ```
   data/raw/
   ├── SWaT_Dataset_Normal_v1.xlsx
   ├── SWaT_Dataset_Attack_v0.xlsx
   ├── WADI_attackdata.csv
   └── WADI_14 days no attack.csv
   ```
4. Run preprocessing:
   ```bash
   python src/data/preprocess_swat.py --input data/raw --output data/processed
   python src/data/preprocess_wadi.py --input data/raw --output data/processed
   ```

### UCI AI4I (auto-download)
```bash
bash scripts/download_ai4i.sh
```

---

## 🚀 Quick Start

### 1. Train the Conditional DDPM
```bash
python experiments/train_ddpm.py --config configs/ddpm_swat.yaml
```

### 2. Generate Synthetic Failure Sequences
```bash
python experiments/generate_synthetic.py \
    --checkpoint checkpoints/ddpm_swat_best.pt \
    --n_samples 5000 \
    --output data/synthetic/swat_synth.pt
```

### 3. Train Robust PdM Model (ACDI-ICS)
```bash
python experiments/train_pdm.py \
    --config configs/ddpm_swat.yaml \
    --mode acdi_ics \
    --synthetic data/synthetic/swat_synth.pt
```

### 4. Evaluate Robustness
```bash
python experiments/evaluate_robustness.py \
    --checkpoint checkpoints/pdm_acdi_ics.pt \
    --attacks fgsm pgd cw nes \
    --dataset swat
```

### 5. Certify with Randomized Smoothing
```bash
python experiments/certify.py \
    --checkpoint checkpoints/pdm_acdi_ics.pt \
    --sigma 0.12 --n 10000
```

---

## 📊 Reproducing Paper Results

Run the full pipeline end-to-end:
```bash
bash scripts/run_all_experiments.sh
```

Results are saved to `results/metrics/` and figures to `results/figures/`.

---

## 📓 Notebooks

| Notebook | Description |
|---|---|
| `01_data_exploration` | SWaT/WADI signal visualization, class balance, operating mode clusters |
| `02_synthetic_quality` | MMD, FID, real-vs-synthetic classifier, trajectory plots |
| `03_adversarial_analysis` | Attack success rates, perturbation magnitude vs. stealthiness |
| `04_robustness_results` | AUROC/F1 tables, certified radius curves, RUL error comparisons |
| `05_ablation_study` | λ sweep, noise schedule σ, adversarial data ratio trade-offs |

---

## 📄 Citation

If you use ACDI-ICS in your research, please cite:

```bibtex
@inproceedings{deo2025acdiics,
  title     = {Adversarial-Aware Conditional Diffusion Models for Constrained
               Synthetic Failure Generation in ICS Predictive Maintenance},
  author    = {Deo, Ninad and Chavan, Shradha},
  booktitle = {Proceedings of the IEEE Conference on ...},
  year      = {2025},
  institution = {Symbiosis Skills and Professional University, Pune, India}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

> **Dataset Licenses:** SWaT and WADI are subject to iTrust's data-sharing agreement and are **not** included in this repository. The UCI AI4I dataset is publicly available under CC BY 4.0.
