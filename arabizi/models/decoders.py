import torch
import torch.nn as nn

from .attention import BahdanauAttention, LuongAttention
from .constants import RNNType


class RNNDecoder(nn.Module):
    def __init__(self, output_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int, rnn_type: str):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.rnn_type = rnn_type
        rnn_cls = nn.LSTM if rnn_type == RNNType.LSTM else nn.GRU
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers,
                           dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input_tok: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor):
        embedded = self.dropout(self.embedding(input_tok.unsqueeze(1)))
        if self.rnn_type == RNNType.LSTM:
            output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        else:
            output, hidden = self.rnn(embedded, hidden)
            cell = hidden
        return self.fc_out(output.squeeze(1)), hidden, cell


class BahdanauAttentionDecoder(nn.Module):
    def __init__(self, output_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int, rnn_type: str):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.rnn_type = rnn_type
        self.attention = BahdanauAttention(hidden_dim)
        rnn_cls = nn.LSTM if rnn_type == RNNType.LSTM else nn.GRU
        self.rnn = rnn_cls(embed_dim + hidden_dim, hidden_dim, num_layers,
                           dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim * 2 + embed_dim, output_dim)

    def forward(self, input_tok: torch.Tensor, hidden: torch.Tensor,
                cell: torch.Tensor, encoder_outputs: torch.Tensor):
        embedded = self.dropout(self.embedding(input_tok.unsqueeze(1)))
        context, attn_w = self.attention(hidden, encoder_outputs)
        rnn_in = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        if self.rnn_type == RNNType.LSTM:
            output, (hidden, cell) = self.rnn(rnn_in, (hidden, cell))
        else:
            output, hidden = self.rnn(rnn_in, hidden)
            cell = hidden
        combined = torch.cat([output.squeeze(1), context, embedded.squeeze(1)], dim=1)
        return self.fc_out(combined), hidden, cell, attn_w


class LuongAttentionDecoder(nn.Module):
    def __init__(self, output_dim: int, embed_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float, pad_idx: int, rnn_type: str):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.rnn_type = rnn_type
        self.attention = LuongAttention(hidden_dim)
        rnn_cls = nn.LSTM if rnn_type == RNNType.LSTM else nn.GRU
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers,
                           dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, input_tok: torch.Tensor, hidden: torch.Tensor,
                cell: torch.Tensor, encoder_outputs: torch.Tensor):
        embedded = self.dropout(self.embedding(input_tok.unsqueeze(1)))
        if self.rnn_type == RNNType.LSTM:
            output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        else:
            output, hidden = self.rnn(embedded, hidden)
            cell = hidden
        context, attn_w = self.attention(hidden, encoder_outputs)
        combined = torch.cat([output.squeeze(1), context], dim=1)
        return self.fc_out(combined), hidden, cell, attn_w
