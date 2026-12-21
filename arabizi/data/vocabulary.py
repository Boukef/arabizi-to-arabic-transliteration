# ============================================================
# 📚 VOCABULARY
# ============================================================

import json
from collections import Counter
from pathlib import Path
from typing import List, Optional, Union

from ..config import Config


class Vocabulary:
    def __init__(self, texts: Optional[List[str]] = None, config: Optional[Config] = None):
        self.config = config or Config()
        self.specials = self.config.vocab.special_tokens
        if texts:
            self.build(texts)
        else:
            self.token_to_idx = {t: i for i, t in enumerate(self.specials)}
            self.idx_to_token = {i: t for t, i in self.token_to_idx.items()}
            self._set_special_indices()

    def build(self, texts: List[str]):
        freq = Counter()
        for text in texts:
            freq.update(text)
        sorted_chars = [ch for ch, _ in freq.most_common()]
        self.token_to_idx = {t: i for i, t in enumerate(self.specials + sorted_chars)}
        self.idx_to_token = {i: t for t, i in self.token_to_idx.items()}
        self._set_special_indices()

    def _set_special_indices(self):
        self.pad_idx = self.token_to_idx[self.config.vocab.pad_token]
        self.sos_idx = self.token_to_idx[self.config.vocab.sos_token]
        self.eos_idx = self.token_to_idx[self.config.vocab.eos_token]
        self.unk_idx = self.token_to_idx[self.config.vocab.unk_token]

    def encode(self, text: str, add_sos: bool = True, add_eos: bool = True,
               max_len: Optional[int] = None) -> List[int]:
        tokens = [self.token_to_idx.get(c, self.unk_idx) for c in text]
        if add_sos:
            tokens = [self.sos_idx] + tokens
        if add_eos:
            tokens = tokens + [self.eos_idx]
        if max_len:
            tokens = tokens[:max_len]
        return tokens

    def decode(self, indices: List[int], remove_specials: bool = True) -> str:
        tokens = [self.idx_to_token.get(idx, "?") for idx in indices]
        if remove_specials:
            tokens = [t for t in tokens if t not in self.specials]
        return "".join(tokens)

    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "specials": self.specials,
                "token_to_idx": self.token_to_idx,
                "idx_to_token": {str(k): v for k, v in self.idx_to_token.items()},
            }, f, ensure_ascii=False, indent=2)

    def __len__(self) -> int:
        return len(self.token_to_idx)
