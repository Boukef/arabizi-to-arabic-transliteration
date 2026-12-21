# ============================================================
# 📦 DATASETS & DATALOADERS
# ============================================================

import random
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, Sampler

from ..config import Config
from .vocabulary import Vocabulary


class ArabiziSeqDataset(Dataset):
    def __init__(self, df: pd.DataFrame, src_vocab: Vocabulary, tgt_vocab: Vocabulary, max_len: int):
        self.src_ids = [src_vocab.encode(t, max_len=max_len) for t in df["Arabizi"]]
        self.tgt_ids = [tgt_vocab.encode(t, max_len=max_len) for t in df["Arab"]]
        self.src_lens = [len(s) for s in self.src_ids]

    def __len__(self):
        return len(self.src_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.src_ids[idx], "labels": self.tgt_ids[idx]}


class Seq2SeqCollator:
    def __init__(self, pad_idx_src: int, pad_idx_tgt: int):
        self.pad_idx_src = pad_idx_src
        self.pad_idx_tgt = pad_idx_tgt

    def __call__(self, batch: List[dict]) -> dict:
        src_b = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
        tgt_b = [torch.tensor(item["labels"], dtype=torch.long) for item in batch]
        src_lens = torch.tensor([len(x) for x in src_b], dtype=torch.long)
        tgt_lens = torch.tensor([len(x) for x in tgt_b], dtype=torch.long)
        return {
            "src": pad_sequence(src_b, batch_first=True, padding_value=self.pad_idx_src),
            "tgt": pad_sequence(tgt_b, batch_first=True, padding_value=self.pad_idx_tgt),
            "src_lens": src_lens,
            "tgt_lens": tgt_lens,
        }


class BucketBatchSampler(Sampler):
    def __init__(self, lengths: List[int], batch_size: int, bucket_size: int,
                 shuffle: bool = True, seed: int = 42):
        sorted_idx = np.argsort(lengths)
        buckets = [sorted_idx[i:i + bucket_size].tolist() for i in range(0, len(sorted_idx), bucket_size)]
        rng = random.Random(seed)
        indices = []
        for b in buckets:
            if shuffle:
                rng.shuffle(b)
            indices.extend(b)
        self.batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        if shuffle:
            random.Random(seed + 1).shuffle(self.batches)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class DatasetManager:
    def __init__(self, config: Config):
        self.config = config

    def prepare_dataloaders(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
                            test_df: pd.DataFrame, src_vocab: Vocabulary,
                            tgt_vocab: Vocabulary) -> Dict[str, DataLoader]:
        collator = Seq2SeqCollator(src_vocab.pad_idx, tgt_vocab.pad_idx)
        return {
            "train": self._make_loader(train_df, src_vocab, tgt_vocab, collator, shuffle=True),
            "val": self._make_loader(val_df, src_vocab, tgt_vocab, collator, shuffle=False),
            "test": self._make_loader(test_df, src_vocab, tgt_vocab, collator, shuffle=False),
        }

    def _make_loader(self, df: pd.DataFrame, src_vocab: Vocabulary,
                     tgt_vocab: Vocabulary, collator: Seq2SeqCollator, shuffle: bool) -> DataLoader:
        ds = ArabiziSeqDataset(df, src_vocab, tgt_vocab, self.config.data.max_len)
        sampler = BucketBatchSampler(
            lengths=ds.src_lens,
            batch_size=self.config.data.batch_size,
            bucket_size=self.config.data.bucket_size,
            shuffle=shuffle,
            seed=self.config.data.seed,
        )
        return DataLoader(ds, batch_sampler=sampler, collate_fn=collator,
                          num_workers=self.config.data.num_workers)
