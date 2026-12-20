"""Small sequence LSTM for federated supervised learning (FedAvg on ``state_dict``)."""

from __future__ import annotations

import torch
from torch import nn


class TabularSequenceLSTM(nn.Module):
    """Binary classifier on ``(batch, seq_len, n_features)`` tensors."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        lstm_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.bidirectional = bool(bidirectional)
        self.num_directions = 2 if self.bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=int(input_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=self.bidirectional,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(int(hidden_size) * self.num_directions, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        _out, (h_n, _c_n) = self.lstm(x)
        if self.bidirectional:
            last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last_hidden = h_n[-1]
        z = self.dropout(last_hidden)
        return self.fc(z).squeeze(-1)
