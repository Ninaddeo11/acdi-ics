"""
src/utils/logging.py
---------------------
Unified logging utility supporting WandB and TensorBoard.
"""

import os
import logging
from typing import Optional, Dict, Any


def get_logger(name: str = "acdi-ics", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(message)s", datefmt="%H:%M:%S"
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class ExperimentLogger:
    """
    Thin wrapper around WandB / TensorBoard.
    Falls back gracefully if neither is available.
    """

    def __init__(self, cfg: dict):
        self.use_wandb = cfg.get("logging", {}).get("wandb", False)
        self.run = None

        if self.use_wandb:
            try:
                import wandb
                self.run = wandb.init(
                    project=cfg["logging"].get("project", "acdi-ics"),
                    name=cfg["logging"].get("run_name", "run"),
                    config=cfg,
                )
            except Exception as e:
                print(f"WandB init failed ({e}). Logging to stdout only.")
                self.use_wandb = False

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        if self.use_wandb and self.run is not None:
            self.run.log(metrics, step=step)
        else:
            msg = "  ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                            for k, v in metrics.items())
            print(f"[step={step}] {msg}")

    def finish(self):
        if self.use_wandb and self.run is not None:
            self.run.finish()
