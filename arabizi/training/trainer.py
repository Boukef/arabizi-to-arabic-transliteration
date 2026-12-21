# ============================================================
# 🏋️ TRAINER (WITH EARLY STOPPING & REVIVAL)
# ============================================================

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..config import TrainingConfig
from ..models import TransformerModel


class Trainer:
    def __init__(self, model: nn.Module, config: TrainingConfig, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epochs": [], "learning_rates": []}
        self.revival_points = []
        self.best_state = None
        self.best_epoch = 0

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              criterion: nn.Module, optimizer: optim.Optimizer,
              pad_idx: int, params: Dict[str, Any]) -> Dict:
        epochs = self.config.epochs
        patience = params.get("PATIENCE", self.config.patience)
        chances = params.get("CHANCES", self.config.chances)
        monitor_metric = params.get("MONITOR_METRIC", self.config.monitor_metric)
        tf_ratio = params.get("TEACHER_FORCING_RATIO", self.config.teacher_forcing_ratio)

        self.best_metric = float("inf") if monitor_metric == "loss" else 0.0
        patience_counter = 0
        chance_used = 0

        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = self._train_epoch(train_loader, criterion, optimizer, pad_idx, tf_ratio)
            va_loss, va_acc = self._validate_epoch(val_loader, criterion, pad_idx)

            self.history["epochs"].append(epoch)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(va_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(va_acc)
            self.history["learning_rates"].append(optimizer.param_groups[0]["lr"])

            current = va_loss if monitor_metric == "loss" else va_acc
            improved = (current < self.best_metric - 1e-4) if monitor_metric == "loss" else (current > self.best_metric + 1e-4)

            if improved:
                self.best_metric = current
                self.best_epoch = epoch
                self.best_state = {
                    "model_state": {k: v.cpu().clone() for k, v in self.model.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                }
                patience_counter = 0
                chance_used = 0
            else:
                patience_counter += 1

            print(f"   Ep {epoch:02d}/{epochs:02d} | TrLoss: {tr_loss:.4f} | VaLoss: {va_loss:.4f} | VaAcc: {va_acc:.4f}")

            if patience_counter >= patience:
                if chance_used < chances and self.best_state is not None:
                    print(f"   🔄 Revival #{chance_used + 1} at epoch {epoch}")
                    self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_state["model_state"].items()})
                    if self.config.reset_optimizer_on_revive:
                        base_p = {k: v for k, v in optimizer.param_groups[0].items() if k != "params"}
                        optimizer = optimizer.__class__(self.model.parameters(), **base_p)
                    if self.config.reduce_lr_on_revive:
                        for pg in optimizer.param_groups:
                            pg["lr"] = max(pg["lr"] * self.config.lr_reduce_factor, self.config.min_lr)
                    self.revival_points.append(epoch)
                    chance_used += 1
                    patience_counter = 0
                else:
                    print(f"   ⏹️ Early stopping at epoch {epoch}")
                    break

        if self.best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_state["model_state"].items()})
            print(f"   ✅ Restored best model (epoch {self.best_epoch})")
        return self.history

    def _train_epoch(self, loader, criterion, optimizer, pad_idx, tf_ratio):
        self.model.train()
        total_loss, total_acc, count = 0.0, 0.0, 0
        for batch in tqdm(loader, desc="Training", leave=False):
            src, tgt = batch["src"].to(self.device), batch["tgt"].to(self.device)
            src_lens = batch["src_lens"].to(self.device)
            optimizer.zero_grad()

            if isinstance(self.model, TransformerModel):
                tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
                if tgt_in.size(1) == 0:
                    continue
                output = self.model(src, tgt_in)
            else:
                output = self.model(src, src_lens, tgt, teacher_forcing_ratio=tf_ratio)[:, 1:, :]
                tgt_out = tgt[:, 1:]

            loss = criterion(output.reshape(-1, output.size(-1)), tgt_out.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip)
            optimizer.step()

            total_loss += loss.item()
            total_acc += self._compute_acc(output, tgt_out, pad_idx)
            count += 1
        return total_loss / max(count, 1), total_acc / max(count, 1)

    def _validate_epoch(self, loader, criterion, pad_idx):
        self.model.eval()
        total_loss, total_acc, count = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in loader:
                src, tgt = batch["src"].to(self.device), batch["tgt"].to(self.device)
                src_lens = batch["src_lens"].to(self.device)
                if isinstance(self.model, TransformerModel):
                    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
                    if tgt_in.size(1) == 0:
                        continue
                    output = self.model(src, tgt_in)
                else:
                    output = self.model(src, src_lens, tgt, teacher_forcing_ratio=0.0)[:, 1:, :]
                    tgt_out = tgt[:, 1:]
                loss = criterion(output.reshape(-1, output.size(-1)), tgt_out.reshape(-1))
                total_loss += loss.item()
                total_acc += self._compute_acc(output, tgt_out, pad_idx)
                count += 1
        return total_loss / max(count, 1), total_acc / max(count, 1)

    @staticmethod
    def _compute_acc(pred, target, pad_idx):
        mask = target != pad_idx
        denom = mask.sum().item()
        return ((pred.argmax(2) == target) & mask).sum().item() / denom if denom > 0 else 0.0
