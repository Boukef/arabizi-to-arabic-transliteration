# Arabizi to Arabic Transliteration: Seq2Seq Benchmark

Character-level neural models that convert **Arabizi** (Arabic written with Latin letters and numbers, e.g. `chokran`) into **Arabic script** (`شكران`).

The project trains and compares **13 architectures** under identical conditions: LSTM and GRU variants, each with or without bidirectionality and attention, plus a Transformer.

## Highlights
- 13 models benchmarked: {LSTM, GRU} × {unidirectional, bidirectional} × {no attention, Luong, Bahdanau} + Transformer
- Early stopping with a "revival" mechanism (restore the best weights, halve the learning rate, reset the optimizer)
- Experiment checkpointing: finished runs are skipped when you rerun
- Length-bucketed batching for faster CPU training
- Evaluation with CER, WER, BLEU and exact-match accuracy
- Fully reproducible (fixed seeds) and modular code

## Dataset
15,200 raw Arabizi/Arabic pairs, cleaned to 14,993 unique samples.

| Split | Samples |
|-------|---------|
| Train | 11,993 |
| Validation | 1,500 |
| Test | 1,500 |

Vocabulary: 41 source characters, 57 target characters.

*The dataset is not publicly available yet.*

## Results (test set, 1,500 samples)
Sorted by Character Error Rate (lower is better). All models trained 15 epochs on CPU with the same default hyperparameters.

| Model | Params | CER ↓ | WER ↓ | BLEU ↑ | Exact match ↑ |
|-------|-------:|------:|------:|-------:|--------------:|
| BiLSTM-Luong | 368,185 | **0.1298** | 0.4406 | 0.7364 | 56.5% |
| BiGRU-Bahdanau | 363,001 | **0.1298** | 0.4360 | 0.7392 | 57.0% |
| BiGRU-Luong | 293,689 | 0.1313 | 0.4387 | 0.7392 | 56.8% |
| BiLSTM-Bahdanau | 453,881 | 0.1352 | 0.4393 | 0.7324 | 56.7% |
| Transformer | 243,705 | 0.1357 | 0.4380 | 0.7299 | 56.8% |
| GRU-Bahdanau | 255,609 | 0.1377 | 0.4551 | 0.7215 | 55.1% |
| LSTM-Bahdanau | 321,657 | 0.1411 | 0.4637 | 0.7097 | 54.2% |
| LSTM-Luong | 235,961 | 0.1457 | 0.4723 | 0.7083 | 53.3% |
| GRU-Luong | 186,297 | 0.1498 | 0.4908 | 0.6972 | 51.5% |
| GRU | 162,617 | 0.1824 | 0.5112 | 0.6465 | 49.5% |
| BiGRU | 270,009 | 0.1894 | 0.5224 | 0.6326 | 48.3% |
| BiLSTM | 344,505 | 0.1938 | 0.5303 | 0.6176 | 47.5% |
| LSTM | 212,281 | 0.1950 | 0.5343 | 0.6279 | 47.1% |

### Key findings
- **Attention helps a lot.** Every attention model reaches CER 0.13 to 0.15, while models without attention sit at 0.18 to 0.20.
- **The top five are very close.** BiLSTM-Luong, BiGRU-Bahdanau, BiGRU-Luong, BiLSTM-Bahdanau and the Transformer are all within about 0.007 CER. This was a single run per model, so I do not claim a clear winner among them.
- **The Transformer is efficient.** It matches the best recurrent models using the fewest parameters of that top group (243,705).
- **Exact match is about 57%** for the best models. Word-level errors (WER about 0.44) remain high because Arabizi spelling is ambiguous: one Arabic word can be written many ways.

### Sample predictions (BiLSTM-Luong)
| Arabizi | Prediction |
|---------|-----------|
| chokran | شكران |
| bonjour | بونجور |
| salma | سلمة |
| 100g | 100ج |

## Project structure
```
.
├── main.py                 # entry point
├── requirements.txt
└── arabizi/
    ├── config.py           # all configuration dataclasses
    ├── folders.py          # experiment folder management
    ├── data/               # normalization, augmentation, vocabulary, datasets
    ├── models/             # encoders, decoders, attention, Transformer, factory
    ├── training/           # trainer with early stopping and revival
    ├── evaluation/         # metrics and plots
    └── experiments/        # grid search and checkpointing
```

## How to run
```bash
pip install -r requirements.txt
python main.py
```
1. Prepare a CSV/TSV with two columns: `Arabizi` and `Arab`.
2. Set its location in `DataConfig.data_path` inside `arabizi/config.py` (default: `/content/arabizi.csv`, for Google Colab).
3. Results, models, plots and a `summary.csv` are saved under `experiments/`.

To run only some architectures or tune hyperparameters, edit the `architectures` list in `main.py` and the grids in `arabizi/config.py`.

## Limitations and future work
- One run and one seed per model, so small differences are not statistically tested
- Default hyperparameters only; the grid search is built but kept small
- Greedy decoding only (beam search would likely help)
- Word-level evaluation is harsh for ambiguous Arabizi spellings

## Tech stack
Python, PyTorch, pandas, scikit-learn, NLTK, jiwer

## Author
Boukef Mohamed Lamine · [www.linkedin.com/in/boukef]
