"""Centralized Persian Unicode normalization shared by indexing and retrieval."""
from __future__ import annotations
import re
import unicodedata

def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(str.maketrans({
        "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه",
        "ھ": "ه", "ہ": "ه", "ؤ": "و", "إ": "ا", "أ": "ا", "ٱ": "ا",
    }))
    # Make half-space searchable as an ordinary boundary in this baseline.
    text = text.replace("\u200c", " ").replace("\u200f", " ").replace("\u200e", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
