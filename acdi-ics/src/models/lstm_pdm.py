"""
src/models/lstm_pdm.py
----------------------
LSTM-based Predictive Maintenance model.
Supports:
  - Binary fault classification (healthy vs. failure)
  - Remaining Useful Life (RUL) regression
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMPdM(nn.Module):
    """
    Bidirectional LSTM with multi-task heads for:
      - Fault classification  (logits over n_classes)
      - RUL regression        (scalar output)

    Args:
        input_dim   : number of sensor channels D
        hidden_dim  : LSTM hidden state size
        num_layers  : stacked LSTM layers
        n_classes   : number of fault classes (2 = binary)
        dropout     : dropout probability
        bidirectional: use BiLSTM
    """

    def __init__(
        self,
        input_dim: int = 51,
        hidden_dim: int = 256,
        num_layers: int = 3,
        n_classes: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        D = hidden_dim * (2 if bidirectional else 1)

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, num_heads=8, batch_first=True, dropout=dropout)

        # Fault classification head
        self.clf_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(D // 2, n_classes),
        )

        # RUL regression head
        self.rul_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(D // 2, 1),
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x : (B, T, D) sensor window

        Returns:
            clf_logits : (B, n_classes)
            rul_pred   : (B, 1)
        """
        out, _ = self.lstm(x)                      # (B, T, D)
        out = self.norm(out)
        out, _ = self.attn(out, out, out)           # self-attention over time
        pooled = out.mean(dim=1)                    # (B, D)
        return self.clf_head(pooled), self.rul_head(pooled)

    def predict(self, x: torch.Tensor):
        """Convenience wrapper returning (fault_proba, rul) in eval mode."""
        self.eval()
        with torch.no_grad():
            logits, rul = self.forward(x)
            return F.softmax(logits, dim=-1), rul
