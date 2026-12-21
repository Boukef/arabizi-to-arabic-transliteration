# ============================================================
# 📂 DATA LOADING, CLEANING & SPLITTING
# ============================================================

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import Config
from .augmentor import DataAugmentor
from .normalizer import TextNormalizer


class DataManager:
    def __init__(self, config: Config, folder_paths: Dict[str, Path]):
        self.config = config
        self.folder_paths = folder_paths
        self.normalizer = TextNormalizer(config)
        self.augmentor = DataAugmentor(config)

    def load_and_preprocess(self) -> pd.DataFrame:
        path = Path(self.config.data.data_path)
        if not path.exists():
            raise FileNotFoundError(f"❌ File not found: {path}")

        # Auto-detect tab vs comma delimiter
        df = pd.read_csv(path, sep="\t", encoding="utf-8")
        if len(df.columns) < 2:
            df = pd.read_csv(path, sep=",", encoding="utf-8")

        # Normalize column names to ['Arabizi', 'Arab']
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower()
            if "arabizi" in cl:
                col_map[c] = "Arabizi"
            elif "arab" in cl:
                col_map[c] = "Arab"
        df = df.rename(columns=col_map)

        if "Arabizi" not in df.columns or "Arab" not in df.columns:
            # Fallback to first 2 columns if headers differ
            df = df.iloc[:, :2].copy()
            df.columns = ["Arabizi", "Arab"]

        df = df[["Arabizi", "Arab"]].dropna()
        print(f"📂 Loaded {len(df):,} raw samples from {path.name}")

        df["Arabizi"] = df["Arabizi"].astype(str).apply(self.normalizer.normalize_arabizi)
        df["Arab"] = df["Arab"].astype(str).apply(self.normalizer.normalize_arabic)
        df = df[(df["Arabizi"].str.len() > 1) & (df["Arab"].str.len() > 1)]

        initial_len = len(df)
        df = df.drop_duplicates(subset=["Arabizi", "Arab"]).reset_index(drop=True)
        print(f"🧹 Cleaned data: {initial_len:,} → {len(df):,} unique samples")
        return df

    def create_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_val, test = train_test_split(
            df, test_size=self.config.data.test_size,
            random_state=self.config.data.seed, shuffle=True
        )
        val_ratio = self.config.data.val_size / (1 - self.config.data.test_size)
        train, val = train_test_split(
            train_val, test_size=val_ratio,
            random_state=self.config.data.seed, shuffle=True
        )

        # Augment ONLY training split to avoid data leakage into val/test
        train = self.augmentor.augment_dataset(train).reset_index(drop=True)
        val = val.reset_index(drop=True)
        test = test.reset_index(drop=True)

        splits_dir = self.folder_paths["data.splits"]
        train.to_csv(splits_dir / "train.csv", index=False, encoding="utf-8")
        val.to_csv(splits_dir / "val.csv", index=False, encoding="utf-8")
        test.to_csv(splits_dir / "test.csv", index=False, encoding="utf-8")
        print(f"📊 Splits saved → Train: {len(train):,}, Val: {len(val):,}, Test: {len(test):,}")
        return train, val, test
