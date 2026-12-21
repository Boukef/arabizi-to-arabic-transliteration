# ============================================================
# 💾 CHECKPOINT MANAGER
# ============================================================

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from filelock import FileLock


class CheckpointManager:
    def __init__(self, folder_paths: Dict[str, Path], filename: str = "experiments_checkpoint.csv"):
        self.checkpoints_dir = folder_paths["checkpoints"]
        self.checkpoint_path = self.checkpoints_dir / filename
        self.lock_path = self.checkpoints_dir / f"{filename}.lock"
        self.columns = [
            "experiment_id", "experiment_hash", "architecture", "status",
            "embed_dim", "hidden_dim", "num_layers", "dropout",
            "nhead", "num_encoder_layers", "num_decoder_layers", "dim_feedforward",
            "learning_rate", "teacher_forcing_ratio", "monitor_metric", "patience", "chances",
            "best_val_loss", "best_val_acc", "test_cer", "test_wer", "test_accuracy", "test_bleu",
            "num_epochs", "num_revivals", "total_params", "results_path", "timestamp", "error_message"
        ]
        if self.checkpoint_path.exists():
            self.checkpoint_df = pd.read_csv(self.checkpoint_path, encoding="utf-8")
            print(f"📂 Loaded checkpoint with {len(self.checkpoint_df)} rows")
        else:
            self.checkpoint_df = pd.DataFrame(columns=self.columns)
            self._save()

    def _save(self):
        with FileLock(str(self.lock_path), timeout=10):
            self.checkpoint_df.to_csv(self.checkpoint_path, index=False, encoding="utf-8")

    @staticmethod
    def _hash(arch_name: str, params: Dict[str, Any]) -> str:
        relevant = sorted((k, v) for k, v in params.items() if v is not None)
        s = f"{arch_name}_" + "_".join(f"{k}:{v}" for k, v in relevant)
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    def is_completed(self, arch_name: str, params: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        h = self._hash(arch_name, params)
        m = self.checkpoint_df[self.checkpoint_df["experiment_hash"] == h]
        if len(m) > 0 and m.iloc[-1]["status"] == "SUCCESS":
            return True, m.iloc[-1]["experiment_id"]
        return False, None

    def mark_started(self, exp_id: str, arch_name: str, params: Dict[str, Any]):
        row = {
            "experiment_id": exp_id, "experiment_hash": self._hash(arch_name, params),
            "architecture": arch_name, "status": "RUNNING",
            "embed_dim": params.get("EMBED_DIM"), "hidden_dim": params.get("HIDDEN_DIM"),
            "num_layers": params.get("NUM_LAYERS"), "dropout": params.get("DROPOUT"),
            "nhead": params.get("NHEAD"), "num_encoder_layers": params.get("NUM_ENCODER_LAYERS"),
            "num_decoder_layers": params.get("NUM_DECODER_LAYERS"), "dim_feedforward": params.get("DIM_FEEDFORWARD"),
            "learning_rate": params.get("LEARNING_RATE"), "teacher_forcing_ratio": params.get("TEACHER_FORCING_RATIO"),
            "monitor_metric": params.get("MONITOR_METRIC"), "patience": params.get("PATIENCE"),
            "chances": params.get("CHANCES"), "timestamp": datetime.now().isoformat(),
        }
        self.checkpoint_df = pd.concat([self.checkpoint_df, pd.DataFrame([row])], ignore_index=True)
        self._save()

    def mark_completed(self, exp_id: str, result: Dict[str, Any]):
        mask = self.checkpoint_df["experiment_id"] == exp_id
        if mask.any():
            for col in ["status", "best_val_loss", "best_val_acc", "test_cer", "test_wer",
                        "test_accuracy", "test_bleu", "num_epochs", "num_revivals",
                        "total_params", "results_path"]:
                if col in result:
                    self.checkpoint_df.loc[mask, col] = result[col]
            if "error" in result:
                self.checkpoint_df.loc[mask, "error_message"] = result["error"]
            self.checkpoint_df.loc[mask, "timestamp"] = datetime.now().isoformat()
            self._save()
