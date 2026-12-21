# ============================================================
# 🏗️ ARABIZI-ARABIC TRANSLATION SYSTEM
# ============================================================

# 0. Auto-install missing packages in Colab
import sys, subprocess
for pkg in ["jiwer", "editdistance", "filelock"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

from arabizi.config import Config
from arabizi.folders import FolderStructureConfig, FolderManager
from arabizi.data import DataManager, Vocabulary, DatasetManager
from arabizi.experiments import HyperparameterGridSearch


def main():
    config = Config()
    config.setup_seeds()

    # Choose which architectures to run (all 13 work out of the box)
    architectures = [
        "LSTM", "BiLSTM", "LSTM-Luong", "BiLSTM-Luong", "LSTM-Bahdanau", "BiLSTM-Bahdanau",
        "GRU", "BiGRU", "GRU-Luong", "BiGRU-Luong", "GRU-Bahdanau", "BiGRU-Bahdanau",
        "Transformer",
    ]

    folder_mgr = FolderManager(FolderStructureConfig(root_dir="./experiments"))
    folder_paths = folder_mgr.setup_folders(architectures)

    data_mgr = DataManager(config, folder_paths)
    df = data_mgr.load_and_preprocess()
    train_df, val_df, test_df = data_mgr.create_splits(df)

    src_vocab = Vocabulary(train_df["Arabizi"].tolist(), config)
    tgt_vocab = Vocabulary(train_df["Arab"].tolist(), config)
    src_vocab.save(folder_paths["data.vocab"] / "vocab_src.json")
    tgt_vocab.save(folder_paths["data.vocab"] / "vocab_tgt.json")
    print(f"📚 Vocab sizes → Source: {len(src_vocab)}, Target: {len(tgt_vocab)}")

    ds_mgr = DatasetManager(config)
    loaders = ds_mgr.prepare_dataloaders(train_df, val_df, test_df, src_vocab, tgt_vocab)
    print(f"📦 Batches → Train: {len(loaders['train'])}, Val: {len(loaders['val'])}, Test: {len(loaders['test'])}")

    grid = HyperparameterGridSearch(config, loaders, src_vocab, tgt_vocab, folder_paths)
    grid.run_grid_search(architectures)


if __name__ == "__main__":
    main()
