# ============================================================
# 🔎 HYPERPARAMETER GRID SEARCH
# ============================================================

import json
import traceback
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import Config
from ..data import Vocabulary
from ..evaluation import ModelEvaluator, plot_training_history
from ..models import ModelFactory
from ..training import Trainer
from .checkpoint import CheckpointManager


class HyperparameterGridSearch:
    def __init__(self, config: Config, data_loaders: Dict[str, DataLoader],
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary, folder_paths: Dict[str, Path]):
        self.config = config
        self.data_loaders = data_loaders
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = config.device
        self.folder_paths = folder_paths
        self.checkpoint_manager = CheckpointManager(folder_paths)
        self.test_inputs = ["100g", "14ans", "salma", "bonjour", "chokran"]

    def generate_combinations(self, arch_name: str) -> List[Dict[str, Any]]:
        grid = self.config.get_grid_for_architecture(arch_name)
        if arch_name == "Transformer":
            names = ["EMBED_DIM", "NHEAD", "NUM_ENCODER_LAYERS", "NUM_DECODER_LAYERS",
                     "DIM_FEEDFORWARD", "DROPOUT", "LEARNING_RATE", "TEACHER_FORCING_RATIO",
                     "MONITOR_METRIC", "PATIENCE", "CHANCES"]
        else:
            names = ["EMBED_DIM", "HIDDEN_DIM", "NUM_LAYERS", "DROPOUT",
                     "LEARNING_RATE", "TEACHER_FORCING_RATIO", "MONITOR_METRIC",
                     "PATIENCE", "CHANCES"]
        vals = [getattr(grid, n.lower()) for n in names]
        combos = []
        for v in product(*vals):
            c = dict(zip(names, v))
            c["MAX_LEN"] = self.config.data.max_len
            combos.append(c)
        return combos

    def run_grid_search(self, architectures: List[str]):
        all_results = []
        total = sum(len(self.generate_combinations(a)) for a in architectures)
        counter = 0
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_df = pd.read_csv(self.folder_paths["data.splits"] / "test.csv")

        print(f"\n🎯 Running {total} experiment(s) across {len(architectures)} architecture(s) on {self.device}")
        for arch_name in architectures:
            combos = self.generate_combinations(arch_name)
            for params in combos:
                counter += 1
                done, existing_id = self.checkpoint_manager.is_completed(arch_name, params)
                if done:
                    print(f"⏭️ [{counter}/{total}] Skipping completed: {existing_id}")
                    row = self.checkpoint_manager.checkpoint_df[
                        self.checkpoint_manager.checkpoint_df["experiment_id"] == existing_id
                    ].iloc[-1].to_dict()
                    all_results.append(row)
                    continue

                exp_id = f"{arch_name}_exp{counter:03d}_{ts}"
                print(f"\n🧪 [{counter}/{total}] {exp_id} | {params}")
                res = self._run_single(arch_name, params, exp_id, test_df)
                all_results.append(res)

        self._print_summary(all_results)
        return all_results

    def _run_single(self, arch_name: str, params: Dict[str, Any], exp_id: str, test_df: pd.DataFrame) -> Dict[str, Any]:
        self.checkpoint_manager.mark_started(exp_id, arch_name, params)
        try:
            model = ModelFactory.create_model(
                arch_name, len(self.src_vocab), len(self.tgt_vocab),
                self.src_vocab.pad_idx, params, self.device
            )
            total_params = sum(p.numel() for p in model.parameters())
            criterion = nn.CrossEntropyLoss(ignore_index=self.tgt_vocab.pad_idx, reduction=self.config.training.loss_reduction)
            optimizer = self.config.training.optimizer_class(model.parameters(), lr=params["LEARNING_RATE"])

            trainer = Trainer(model, self.config.training, self.device)
            history = trainer.train(
                self.data_loaders["train"], self.data_loaders["val"],
                criterion, optimizer, self.tgt_vocab.pad_idx, params
            )

            evaluator = ModelEvaluator(model, self.src_vocab, self.tgt_vocab)
            sample_preds = {txt: evaluator.predict(txt) for txt in self.test_inputs}
            test_metrics, results_df = evaluator.evaluate_dataset(test_df, "test")

            arch_folder = self.folder_paths[f"session.arch.{arch_name}"]
            results_df.to_csv(arch_folder / f"{exp_id}_predictions.csv", index=False, encoding="utf-8")

            if self.config.training.save_to_disk:
                m_dir = self.folder_paths["models"] / arch_name.replace("-", "_")
                m_dir.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(), "config": params, "history": history
                }, m_dir / f"{exp_id}.pt")

            results_json_path = arch_folder / f"{exp_id}_results.json"
            with open(results_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "experiment_id": exp_id, "architecture": arch_name, "params": params,
                    "history": history, "test_predictions": sample_preds,
                    "test_metrics": test_metrics, "total_params": total_params,
                }, f, indent=2, ensure_ascii=False)

            plot_training_history(
                history, trainer.revival_points, title=arch_name,
                save_path=str(arch_folder / f"{exp_id}_plot.png"),
                figsize=self.config.training.plot_figsize,
                dpi=self.config.training.plot_dpi,
                show=self.config.training.show_plots,
            )

            result = {
                "experiment_id": exp_id, "architecture": arch_name, "status": "SUCCESS",
                "best_val_loss": min(history["val_loss"]),
                "best_val_acc": max(history["val_acc"]),
                "test_cer": test_metrics["cer"], "test_wer": test_metrics["wer"],
                "test_accuracy": test_metrics["accuracy"], "test_bleu": test_metrics["bleu"],
                "num_epochs": len(history["epochs"]), "num_revivals": len(trainer.revival_points),
                "total_params": total_params, "results_path": str(results_json_path),
            }
            self.checkpoint_manager.mark_completed(exp_id, result)
            print(f"   ✅ ValLoss={result['best_val_loss']:.4f} | TestCER={result['test_cer']:.4f} | TestBLEU={result['test_bleu']:.4f} | Samples={sample_preds}")
            return result
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            traceback.print_exc()
            res = {"experiment_id": exp_id, "architecture": arch_name, "status": "FAILED", "error": str(e)}
            self.checkpoint_manager.mark_completed(exp_id, res)
            return res

    def _print_summary(self, results: List[Dict]):
        df = pd.DataFrame(results)
        summary_csv = self.folder_paths["session.results"] / "summary.csv"
        df.to_csv(summary_csv, index=False, encoding="utf-8")
        succ = df[df["status"] == "SUCCESS"]
        print("\n" + "=" * 70)
        print("🏆 FINAL BENCHMARK SUMMARY")
        print("=" * 70)
        if len(succ) > 0:
            cols = ["architecture", "best_val_loss", "test_cer", "test_wer", "test_bleu", "test_accuracy", "total_params"]
            print(succ.sort_values("test_cer")[cols].to_string(index=False))
            best = succ.loc[succ["test_cer"].idxmin()]
            print(f"\n🥇 Best model by Test CER: {best['architecture']} (CER={best['test_cer']:.4f})")
            if "results_path" in best and pd.notna(best["results_path"]) and Path(best["results_path"]).exists():
                with open(best["results_path"], encoding="utf-8") as f:
                    preds = json.load(f).get("test_predictions", {})
                print("   Sample predictions:", preds)
        print(f"\n📁 Summary saved to: {summary_csv}")
