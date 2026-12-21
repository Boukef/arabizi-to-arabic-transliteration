# ============================================================
# 🏗️ MODEL ARCHITECTURES (13 VARIANTS)
# ============================================================

from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn as nn

from .constants import AttentionType, RNNType
from .decoders import BahdanauAttentionDecoder, LuongAttentionDecoder, RNNDecoder
from .encoder import RNNEncoder
from .seq2seq import Seq2Seq, Seq2SeqWithAttention
from .transformer import TransformerModel


@dataclass
class ModelArchitecture:
    name: str
    rnn_type: str = RNNType.LSTM
    bidirectional: bool = False
    attention: str = AttentionType.NONE


class ModelFactory:
    ARCHITECTURES = {
        "LSTM": ModelArchitecture("LSTM", RNNType.LSTM, False, AttentionType.NONE),
        "BiLSTM": ModelArchitecture("BiLSTM", RNNType.LSTM, True, AttentionType.NONE),
        "LSTM-Luong": ModelArchitecture("LSTM-Luong", RNNType.LSTM, False, AttentionType.LUONG),
        "BiLSTM-Luong": ModelArchitecture("BiLSTM-Luong", RNNType.LSTM, True, AttentionType.LUONG),
        "LSTM-Bahdanau": ModelArchitecture("LSTM-Bahdanau", RNNType.LSTM, False, AttentionType.BAHDA),
        "BiLSTM-Bahdanau": ModelArchitecture("BiLSTM-Bahdanau", RNNType.LSTM, True, AttentionType.BAHDA),
        "GRU": ModelArchitecture("GRU", RNNType.GRU, False, AttentionType.NONE),
        "BiGRU": ModelArchitecture("BiGRU", RNNType.GRU, True, AttentionType.NONE),
        "GRU-Luong": ModelArchitecture("GRU-Luong", RNNType.GRU, False, AttentionType.LUONG),
        "BiGRU-Luong": ModelArchitecture("BiGRU-Luong", RNNType.GRU, True, AttentionType.LUONG),
        "GRU-Bahdanau": ModelArchitecture("GRU-Bahdanau", RNNType.GRU, False, AttentionType.BAHDA),
        "BiGRU-Bahdanau": ModelArchitecture("BiGRU-Bahdanau", RNNType.GRU, True, AttentionType.BAHDA),
        "Transformer": ModelArchitecture("Transformer"),
    }

    @staticmethod
    def create_model(arch_name: str, src_vocab_size: int, tgt_vocab_size: int,
                     pad_idx: int, params: Dict[str, Any], device: torch.device) -> nn.Module:
        if arch_name == "Transformer":
            return TransformerModel(
                src_vocab_size=src_vocab_size,
                tgt_vocab_size=tgt_vocab_size,
                d_model=params["EMBED_DIM"],
                nhead=params["NHEAD"],
                num_encoder_layers=params["NUM_ENCODER_LAYERS"],
                num_decoder_layers=params["NUM_DECODER_LAYERS"],
                dim_feedforward=params["DIM_FEEDFORWARD"],
                dropout=params["DROPOUT"],
                max_seq_length=params["MAX_LEN"],
                pad_idx=pad_idx,
            ).to(device)

        spec = ModelFactory.ARCHITECTURES[arch_name]
        encoder = RNNEncoder(
            src_vocab_size, params["EMBED_DIM"], params["HIDDEN_DIM"],
            params["NUM_LAYERS"], params["DROPOUT"], pad_idx,
            spec.rnn_type, spec.bidirectional
        )
        if spec.attention == AttentionType.NONE:
            decoder = RNNDecoder(
                tgt_vocab_size, params["EMBED_DIM"], params["HIDDEN_DIM"],
                params["NUM_LAYERS"], params["DROPOUT"], pad_idx, spec.rnn_type
            )
            return Seq2Seq(encoder, decoder, device).to(device)
        elif spec.attention == AttentionType.LUONG:
            decoder = LuongAttentionDecoder(
                tgt_vocab_size, params["EMBED_DIM"], params["HIDDEN_DIM"],
                params["NUM_LAYERS"], params["DROPOUT"], pad_idx, spec.rnn_type
            )
            return Seq2SeqWithAttention(encoder, decoder, device).to(device)
        else:
            decoder = BahdanauAttentionDecoder(
                tgt_vocab_size, params["EMBED_DIM"], params["HIDDEN_DIM"],
                params["NUM_LAYERS"], params["DROPOUT"], pad_idx, spec.rnn_type
            )
            return Seq2SeqWithAttention(encoder, decoder, device).to(device)
