import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .constants import RNNType


class RNNEncoder(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int,
                 rnn_type: str = RNNType.LSTM, bidirectional: bool = False):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        rnn_cls = nn.LSTM if rnn_type == RNNType.LSTM else nn.GRU
        self.rnn = rnn_cls(
            embed_dim, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True, bidirectional=bidirectional
        )
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim) if bidirectional else None

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        if self.rnn_type == RNNType.LSTM:
            packed_out, (hidden, cell) = self.rnn(packed)
        else:
            packed_out, hidden = self.rnn(packed)
            cell = hidden
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True)
        if self.bidirectional and self.fc is not None:
            hidden = self._combine(hidden)
            cell = self._combine(cell) if self.rnn_type == RNNType.LSTM else hidden
            outputs = self.fc(outputs)
        return outputs, hidden, cell

    def _combine(self, state: torch.Tensor) -> torch.Tensor:
        state = state.view(self.num_layers, 2, -1, self.hidden_dim)
        state = torch.cat([state[:, 0, :, :], state[:, 1, :, :]], dim=2)
        return torch.tanh(self.fc(state))
