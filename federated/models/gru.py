"""Small sequence GRU for federated supervised learning (FedAvg on ``state_dict``).

Mirrors :class:`federated.models.lstm.TabularSequenceLSTM` exactly so the two
architectures are an apples-to-apples ablation under the same federated loop:
same input shape ``(batch, seq_len, n_features)``, same binary-logit output,
same hyperparameter surface (``hidden_size``, ``num_layers``, ``dropout``,
``bidirectional``).

GRU vs LSTM in this context:

- GRU has one gate fewer than LSTM and no cell state, so its parameter count
  for the same hidden size is ~25 % smaller; this is helpful in cross-device
  FedAvg where each client uploads ``|w|`` bytes per round.
- Empirically GRUs converge faster than LSTMs on short sequences, which
  matches the ``seq_len=10`` flow window used by the gateway env.
- The recurrent block is the only difference; the read-out head is identical
  (linear → 1 logit, sigmoid in the loss).
"""

from __future__ import annotations

import torch
from torch import nn


class TabularSequenceGRU(nn.Module):
    """Binary classifier on ``(batch, seq_len, n_features)`` tensors.

    Drop-in replacement for :class:`TabularSequenceLSTM`. Uses
    :class:`torch.nn.GRU` instead of :class:`torch.nn.LSTM`. The forward
    contract (input shape, output shape, dtype) is identical so the same
    federated training loop can dispatch on a string tag without further
    branching.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        gru_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.bidirectional = bool(bidirectional)
        self.num_directions = 2 if self.bidirectional else 1

        self.gru = nn.GRU(
            input_size=int(input_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=self.bidirectional,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(int(hidden_size) * self.num_directions, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) — GRU returns (output, h_n); we use the last layer's hidden state.
        _out, h_n = self.gru(x)
        if self.bidirectional:
            last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last_hidden = h_n[-1]
        z = self.dropout(last_hidden)
        return self.fc(z).squeeze(-1)
