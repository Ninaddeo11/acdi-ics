"""
src/data/dataset.py
--------------------
PyTorch Dataset classes for ACDI-ICS.

Datasets:
  - ICSWindowDataset       : base class for pre-processed .pt files
  - AugmentedICSDataset    : merges real + synthetic + adversarial splits
  - SyntheticOnlyDataset   : wraps generated synthetic sequences
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Tuple


class ICSWindowDataset(Dataset):
    """
    Loads a pre-processed split .pt file.

    .pt file must contain dict keys:
        'windows' : (N, D, T) float32 tensor
        'labels'  : (N,)      int64  tensor
        'modes'   : (N,)      int64  tensor   (operating mode cluster id)
    """

    def __init__(self, pt_path: str, transform=None):
        data = torch.load(pt_path)
        self.windows = data["windows"]     # (N, D, T)
        self.labels  = data["labels"]      # (N,)
        self.modes   = data["modes"]       # (N,)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.windows[idx]
        if self.transform:
            x = self.transform(x)
        return x, self.labels[idx], self.modes[idx]


class AugmentedICSDataset(Dataset):
    """
    Merges four data sources into a balanced corpus:
      1. Real healthy sequences
      2. Real failure sequences
      3. Synthetic natural failures (from generative model)
      4. Synthetic adversarial failures (adversarially guided)

    Each sample returns: (window, fault_label, mode, is_adversarial)
    """

    def __init__(
        self,
        real_pt: str,
        synth_pt: Optional[str] = None,
        adv_ratio: float = 0.30,
    ):
        real_data  = torch.load(real_pt)
        self.windows = [real_data["windows"]]
        self.labels  = [real_data["labels"]]
        self.modes   = [real_data["modes"]]
        self.is_adv  = [torch.zeros(len(real_data["labels"]), dtype=torch.bool)]

        if synth_pt is not None:
            synth = torch.load(synth_pt)
            n_adv   = int(len(synth["windows"]) * adv_ratio)
            n_nat   = len(synth["windows"]) - n_adv

            self.windows.append(synth["windows"][:n_nat])
            self.labels.append(synth["labels"][:n_nat])
            self.modes.append(synth["modes"][:n_nat])
            self.is_adv.append(torch.zeros(n_nat, dtype=torch.bool))

            if n_adv > 0:
                self.windows.append(synth["windows"][n_nat:])
                self.labels.append(synth["labels"][n_nat:])
                self.modes.append(synth["modes"][n_nat:])
                self.is_adv.append(torch.ones(n_adv, dtype=torch.bool))

        self.windows = torch.cat(self.windows, dim=0)
        self.labels  = torch.cat(self.labels,  dim=0)
        self.modes   = torch.cat(self.modes,   dim=0)
        self.is_adv  = torch.cat(self.is_adv,  dim=0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.windows[idx],
            self.labels[idx],
            self.modes[idx],
            self.is_adv[idx],
        )

    def class_weights(self) -> torch.Tensor:
        """Return inverse-frequency weights for balanced sampling."""
        counts = torch.bincount(self.labels)
        weights = 1.0 / counts.float()
        return weights[self.labels]
