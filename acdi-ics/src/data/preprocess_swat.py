"""
src/data/preprocess_swat.py
----------------------------
Preprocessing pipeline for the SWaT (Secure Water Treatment) dataset.

Expected input files (place in data/raw/):
  - SWaT_Dataset_Normal_v1.xlsx
  - SWaT_Dataset_Attack_v0.xlsx

Outputs (saved to data/processed/swat/):
  - train.pt  — dict with keys: windows (N,D,T), labels (N,), modes (N,)
  - val.pt
  - test.pt
  - stats.yaml — normalisation statistics

Usage:
  python src/data/preprocess_swat.py --input data/raw --output data/processed/swat
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path


NORMAL_FILE  = "SWaT_Dataset_Normal_v1.xlsx"
ATTACK_FILE  = "SWaT_Dataset_Attack_v0.xlsx"
N_SENSORS    = 51
WINDOW_SIZE  = 128
STRIDE       = 32
N_CLUSTERS   = 5
TRAIN_SPLIT  = 0.70
VAL_SPLIT    = 0.15


def load_swat(raw_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    normal_path = os.path.join(raw_dir, NORMAL_FILE)
    attack_path = os.path.join(raw_dir, ATTACK_FILE)

    if not os.path.exists(normal_path) or not os.path.exists(attack_path):
        raise FileNotFoundError(
            f"SWaT files not found in {raw_dir}.\n"
            "Please download from https://itrust.sutd.edu.sg/itrust-labs_datasets/"
        )

    print("Loading Normal data...")
    df_normal = pd.read_excel(normal_path, header=1)
    print("Loading Attack data...")
    df_attack = pd.read_excel(attack_path, header=1)
    return df_normal, df_attack


def extract_sensor_columns(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return sensor values (N, D) and binary labels (N,)."""
    label_col = [c for c in df.columns if "Normal" in str(c) or "Attack" in str(c)]
    if not label_col:
        label_col = df.columns[-1]
    else:
        label_col = label_col[0]

    labels = (df[label_col].astype(str).str.strip() == "Attack").astype(int).values
    sensor_cols = [c for c in df.columns if c != label_col and c != " Timestamp"]
    # Drop non-numeric
    numeric_df = df[sensor_cols].select_dtypes(include=[np.number])
    return numeric_df.values.astype(np.float32), labels


def sliding_windows(
    data: np.ndarray, labels: np.ndarray, window: int, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for i in range(0, len(data) - window, stride):
        X.append(data[i : i + window])
        # Label window by majority vote
        Y.append(int(labels[i : i + window].mean() >= 0.5))
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.int64)


def cluster_modes(
    windows: np.ndarray, n_clusters: int = N_CLUSTERS
) -> tuple[np.ndarray, KMeans]:
    """k-means operating-mode clustering on temporal mean+std features."""
    feats = np.concatenate(
        [windows.mean(axis=1), windows.std(axis=1)], axis=1
    )
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    modes = km.fit_predict(feats)
    return modes, km


def main(args):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load & parse
    df_n, df_a = load_swat(args.input)
    data_n, lbl_n = extract_sensor_columns(df_n)
    data_a, lbl_a = extract_sensor_columns(df_a)

    # Combine
    data = np.concatenate([data_n, data_a], axis=0)
    lbls = np.concatenate([lbl_n, lbl_a], axis=0)

    # Normalise
    scaler = StandardScaler()
    data = scaler.fit_transform(data)

    # Save normalisation stats
    stats = {
        "mean": scaler.mean_.tolist(),
        "std": scaler.scale_.tolist(),
        "n_sensors": data.shape[1],
    }
    with open(out_dir / "stats.yaml", "w") as f:
        yaml.dump(stats, f)
    print(f"Normalisation stats saved → {out_dir / 'stats.yaml'}")

    # Sliding windows  →  (N, T, D)
    windows, labels = sliding_windows(data, lbls, WINDOW_SIZE, STRIDE)
    print(f"Total windows: {len(windows)}  |  Faults: {labels.sum()}")

    # Transpose to (N, D, T) for conv models
    windows = windows.transpose(0, 2, 1)

    # Operating mode clustering
    modes, km = cluster_modes(windows.transpose(0, 2, 1), N_CLUSTERS)

    # Train / val / test split (chronological)
    n = len(windows)
    n_train = int(n * TRAIN_SPLIT)
    n_val   = int(n * VAL_SPLIT)

    splits = {
        "train": (0, n_train),
        "val":   (n_train, n_train + n_val),
        "test":  (n_train + n_val, n),
    }

    for split, (s, e) in splits.items():
        torch.save(
            {
                "windows": torch.tensor(windows[s:e], dtype=torch.float32),
                "labels":  torch.tensor(labels[s:e],  dtype=torch.long),
                "modes":   torch.tensor(modes[s:e],   dtype=torch.long),
            },
            out_dir / f"{split}.pt",
        )
        print(f"Saved {split}.pt  ({e-s} samples)")

    print("SWaT preprocessing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="data/raw",             help="Raw data directory")
    parser.add_argument("--output", default="data/processed/swat",  help="Output directory")
    main(parser.parse_args())
