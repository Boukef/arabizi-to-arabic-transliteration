import random

import torch
import torch.nn as nn


class Seq2Seq(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor,
                tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=self.device)
        _, hidden, cell = self.encoder(src, src_lens)
        inp = tgt[:, 0]
        for t in range(1, tgt_len):
            out, hidden, cell = self.decoder(inp, hidden, cell)
            outputs[:, t] = out
            inp = tgt[:, t] if random.random() < teacher_forcing_ratio else out.argmax(1)
        return outputs


class Seq2SeqWithAttention(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor,
                tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=self.device)
        enc_out, hidden, cell = self.encoder(src, src_lens)
        inp = tgt[:, 0]
        for t in range(1, tgt_len):
            out, hidden, cell, _ = self.decoder(inp, hidden, cell, enc_out)
            outputs[:, t] = out
            inp = tgt[:, t] if random.random() < teacher_forcing_ratio else out.argmax(1)
        return outputs
