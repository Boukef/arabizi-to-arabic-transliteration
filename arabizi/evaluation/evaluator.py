# ============================================================
# 📊 EVALUATION
# ============================================================

import editdistance
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from jiwer import wer, cer
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from tqdm.auto import tqdm

from ..data import Vocabulary
from ..models import Seq2SeqWithAttention, TransformerModel


class ModelEvaluator:
    def __init__(self, model: nn.Module, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.model = model
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = next(model.parameters()).device

    def predict(self, text: str, max_len: int = 100) -> str:
        self.model.eval()
        with torch.no_grad():
            src_tokens = self.src_vocab.encode(str(text), max_len=max_len)
            src = torch.tensor([src_tokens], dtype=torch.long, device=self.device)

            if isinstance(self.model, TransformerModel):
                tgt = torch.tensor([[self.tgt_vocab.sos_idx]], dtype=torch.long, device=self.device)
                for _ in range(max_len):
                    out = self.model(src, tgt)
                    nxt = out[:, -1, :].argmax(1).item()
                    if nxt == self.tgt_vocab.eos_idx:
                        break
                    tgt = torch.cat([tgt, torch.tensor([[nxt]], device=self.device)], dim=1)
                return self.tgt_vocab.decode(tgt[0].tolist())

            src_len = torch.tensor([len(src_tokens)], dtype=torch.long)
            enc_out, hidden, cell = self.model.encoder(src, src_len)
            inp = torch.tensor([self.tgt_vocab.sos_idx], dtype=torch.long, device=self.device)
            out_tokens = []
            use_attn = isinstance(self.model, Seq2SeqWithAttention)
            for _ in range(max_len):
                if use_attn:
                    out, hidden, cell, _ = self.model.decoder(inp, hidden, cell, enc_out)
                else:
                    out, hidden, cell = self.model.decoder(inp, hidden, cell)
                nxt = out.argmax(1).item()
                if nxt == self.tgt_vocab.eos_idx:
                    break
                out_tokens.append(nxt)
                inp = torch.tensor([nxt], dtype=torch.long, device=self.device)
            return self.tgt_vocab.decode(out_tokens)

    def evaluate_dataset(self, df: pd.DataFrame, dataset_name: str = "test"):
        sources = df["Arabizi"].tolist()
        targets = df["Arab"].tolist()
        predictions = [self.predict(s) for s in tqdm(sources, desc=f"Predicting {dataset_name}", leave=False)]

        valid_pairs = [(p, t) for p, t in zip(predictions, targets) if p and t]
        if not valid_pairs:
            metrics = {
                "cer": 1.0, "wer": 1.0, "levenshtein": float(np.mean([len(t) for t in targets])),
                "bleu": 0.0, "accuracy": 0.0, "num_samples": len(targets), "num_empty": len(predictions)
            }
        else:
            preds, tgts = zip(*valid_pairs)
            cer_score = cer(list(tgts), list(preds))
            wer_score = wer(list(tgts), list(preds))
            avg_lev = float(np.mean([editdistance.eval(str(t), str(p)) for t, p in zip(tgts, preds)]))
            smooth = SmoothingFunction()
            bleu_score = corpus_bleu([[list(t)] for t in tgts], [list(p) for p in preds], smoothing_function=smooth.method1)
            exact_acc = sum(1 for p, t in zip(predictions, targets) if p == t) / len(targets)
            metrics = {
                "cer": cer_score, "wer": wer_score, "levenshtein": avg_lev,
                "bleu": bleu_score, "accuracy": exact_acc,
                "num_samples": len(targets), "num_empty": len(predictions) - len(valid_pairs)
            }

        results_df = pd.DataFrame({
            "Arabizi": sources,
            "Arab": targets,
            "Prediction": predictions,
            "Correct": [p == t for p, t in zip(predictions, targets)]
        })
        return metrics, results_df
