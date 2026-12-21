# ============================================================
# 🧹 TEXT NORMALIZATION
# ============================================================

import unicodedata
from typing import Dict, Optional

from ..config import Config


class TextNormalizer:
    def __init__(self, config: Config):
        self.config = config

    def normalize_arabizi(self, text: str) -> str:
        return self._normalize(text, self.config.arabizi_groups, strip_accents=True)

    def normalize_arabic(self, text: str) -> str:
        # Keep Arabic letters/marks clean; strip Latin accents if any
        return self._normalize(text, groups=None, strip_accents=False)

    def _normalize(self, text: str, groups: Optional[Dict[str, str]] = None,
                   lower: bool = True, strip_accents: bool = True) -> str:
        if not isinstance(text, str):
            text = str(text)
        text = unicodedata.normalize("NFD", text)
        if strip_accents:
            text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        text = unicodedata.normalize("NFKC", text)
        if lower:
            text = text.lower()
        if groups:
            mapping = {ord(c): rep for rep, chars in groups.items() for c in chars}
            text = text.translate(mapping)
        text = " ".join(text.split())
        text = "".join(c for c in text if c.isprintable())
        return text.strip()
