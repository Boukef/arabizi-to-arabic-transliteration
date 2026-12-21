# ============================================================
# 🔀 DATA AUGMENTATION
# ============================================================

import random
from typing import Optional

import pandas as pd
from tqdm.auto import tqdm

from ..config import Config


class DataAugmentor:
    def __init__(self, config: Config):
        self.config = config.data
        self.random = random.Random(config.data.seed)

    def augment_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config.augment or len(df) == 0:
            return df
        augmented_rows = []
        existing = set(df["Arabizi"].str.lower().str.strip())
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Augmenting", leave=False):
            base, arabic = row["Arabizi"].strip().lower(), row["Arab"]
            for _ in range(self.config.aug_per_sample):
                aug = self._augment_single(base)
                if aug and aug != base and aug not in existing:
                    augmented_rows.append({"Arabizi": aug, "Arab": arabic})
                    existing.add(aug)
        aug_df = pd.DataFrame(augmented_rows)
        print(f"✅ Generated {len(aug_df)} augmented samples")
        return pd.concat([df, aug_df], ignore_index=True) if len(aug_df) > 0 else df

    def _augment_single(self, text: str) -> Optional[str]:
        if len(text) < 2:
            return None
        vowels = set("aeiouy")
        chars = list(text)
        op = self.random.choice(["delete", "duplicate", "swap", "none"])
        if op == "delete" and len(chars) > 2:
            pos = [i for i, c in enumerate(chars) if c in vowels]
            if pos:
                del chars[self.random.choice(pos)]
        elif op == "duplicate" and len(chars) > 2:
            idx = self.random.randint(0, len(chars) - 1)
            chars.insert(idx, chars[idx])
        elif op == "swap" and len(chars) > 3:
            idx = self.random.randint(0, len(chars) - 2)
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        res = "".join(chars)
        return res if res != text and len(res) > 1 else None
