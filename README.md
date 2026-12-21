# Arabizi → Arabic Translation System

Character-level seq2seq benchmark (13 architectures: LSTM / GRU, bidirectional,
Luong / Bahdanau attention, Transformer).

## Layout

```
arabizi_translation/
├── main.py                      # entry point
├── requirements.txt
└── arabizi/
    ├── config.py                # all dataclass configs + Config
    ├── folders.py               # experiment folder management
    ├── data/
    │   ├── normalizer.py        # TextNormalizer
    │   ├── augmentor.py         # DataAugmentor
    │   ├── manager.py           # DataManager (load / clean / split)
    │   ├── vocabulary.py        # Vocabulary
    │   └── datasets.py          # Dataset, collator, sampler, DatasetManager
    ├── models/
    │   ├── constants.py         # RNNType, AttentionType
    │   ├── attention.py         # Luong / Bahdanau attention
    │   ├── encoder.py           # RNNEncoder
    │   ├── decoders.py          # plain / Bahdanau / Luong decoders
    │   ├── transformer.py       # PositionalEncoding, TransformerModel
    │   ├── seq2seq.py           # Seq2Seq, Seq2SeqWithAttention
    │   └── factory.py           # ModelArchitecture, ModelFactory
    ├── training/
    │   └── trainer.py           # Trainer (early stopping + revival)
    ├── evaluation/
    │   ├── evaluator.py         # ModelEvaluator
    │   └── plotting.py          # plot_training_history
    └── experiments/
        ├── checkpoint.py        # CheckpointManager
        └── grid_search.py       # HyperparameterGridSearch
```

## Run

```bash
pip install -r requirements.txt
python main.py
```

In Colab, upload the dataset to `/content/arabizi.csv` (see `DataConfig.data_path`)
and run `!python main.py`.
