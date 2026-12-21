# ============================================================
# ⚙️ CONFIGURATION
# ============================================================

import random
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch
import torch.optim as optim


@dataclass
class DataConfig:
    data_path: str = "/content/arabizi.csv"
    val_size: float = 0.1
    test_size: float = 0.1
    max_len: int = 128
    batch_size: int = 64
    bucket_size: int = 256
    num_workers: int = 0  # Safe default for Colab
    augment: bool = False
    aug_per_sample: int = 1
    seed: int = 42


@dataclass
class VocabularyConfig:
    pad_token: str = "<PAD>"
    sos_token: str = "<SOS>"
    eos_token: str = "<EOS>"
    unk_token: str = "<UNK>"

    @property
    def special_tokens(self) -> List[str]:
        return [self.pad_token, self.sos_token, self.eos_token, self.unk_token]


@dataclass
class TrainingConfig:
    epochs: int = 15
    clip: float = 1.0
    teacher_forcing_ratio: float = 0.5
    patience: int = 3
    chances: int = 1
    monitor_metric: str = "loss"  # 'loss' or 'accuracy'
    reset_optimizer_on_revive: bool = True
    reduce_lr_on_revive: bool = True
    lr_reduce_factor: float = 0.5
    min_lr: float = 1e-6
    save_to_disk: bool = True
    plot_figsize: Tuple[int, int] = (12, 4)
    plot_dpi: int = 150
    show_plots: bool = False
    optimizer_name: str = "Adam"
    loss_reduction: str = "mean"

    @property
    def optimizer_class(self):
        return {
            "Adam": optim.Adam,
            "AdamW": optim.AdamW,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop,
        }.get(self.optimizer_name, optim.Adam)


@dataclass
class RNNHyperparameterGrid:
    """Keep lists small for fast Colab runs; expand later for full tuning."""
    embed_dim: List[int] = field(default_factory=lambda: [64])
    hidden_dim: List[int] = field(default_factory=lambda: [128])
    num_layers: List[int] = field(default_factory=lambda: [1])
    dropout: List[float] = field(default_factory=lambda: [0.2])
    learning_rate: List[float] = field(default_factory=lambda: [1e-3])
    teacher_forcing_ratio: List[float] = field(default_factory=lambda: [0.5])
    monitor_metric: List[str] = field(default_factory=lambda: ["loss"])
    patience: List[int] = field(default_factory=lambda: [3])
    chances: List[int] = field(default_factory=lambda: [1])


@dataclass
class TransformerHyperparameterGrid:
    embed_dim: List[int] = field(default_factory=lambda: [64])
    nhead: List[int] = field(default_factory=lambda: [4])
    num_encoder_layers: List[int] = field(default_factory=lambda: [2])
    num_decoder_layers: List[int] = field(default_factory=lambda: [2])
    dim_feedforward: List[int] = field(default_factory=lambda: [256])
    dropout: List[float] = field(default_factory=lambda: [0.1])
    learning_rate: List[float] = field(default_factory=lambda: [1e-3])
    teacher_forcing_ratio: List[float] = field(default_factory=lambda: [0.5])
    monitor_metric: List[str] = field(default_factory=lambda: ["loss"])
    patience: List[int] = field(default_factory=lambda: [3])
    chances: List[int] = field(default_factory=lambda: [1])


class Config:
    def __init__(self):
        self.data = DataConfig()
        self.vocab = VocabularyConfig()
        self.training = TrainingConfig()
        self.grid_rnn = RNNHyperparameterGrid()
        self.grid_transformer = TransformerHyperparameterGrid()
        self.arabizi_groups = {
            "a": "àâ", "e": "èê", "i": "îï", "o": "ôœ", "u": "ûù", "y": "ÿ", "n": "ñ"
        }

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def setup_seeds(self):
        np.random.seed(self.data.seed)
        torch.manual_seed(self.data.seed)
        random.seed(self.data.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.data.seed)
        torch.backends.cudnn.deterministic = True

    def get_grid_for_architecture(self, arch_name: str):
        return self.grid_transformer if arch_name == "Transformer" else self.grid_rnn
