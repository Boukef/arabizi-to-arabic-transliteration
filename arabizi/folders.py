# ============================================================
# 📁 FOLDER MANAGER
# ============================================================

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List


@dataclass
class FolderStructureConfig:
    root_dir: str = "./experiments"


class FolderManager:
    def __init__(self, config: FolderStructureConfig):
        self.root = Path(config.root_dir)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def setup_folders(self, architectures: List[str]) -> Dict[str, Path]:
        paths = {
            "root": self.root,
            "data": self.root / "data",
            "data.vocab": self.root / "data" / "vocabularies",
            "data.splits": self.root / "data" / "data_splits",
            "models": self.root / "models",
            "results": self.root / "results",
            "session.results": self.root / "results" / self.session_id,
            "checkpoints": self.root / "checkpoints",
            "logs": self.root / "logs" / self.session_id,
            "configs": self.root / "configs",
        }
        for p in paths.values():
            p.mkdir(parents=True, exist_ok=True)

        for arch in architectures:
            arch_dir = paths["session.results"] / arch.replace("-", "_")
            arch_dir.mkdir(parents=True, exist_ok=True)
            paths[f"session.arch.{arch}"] = arch_dir

        return paths
