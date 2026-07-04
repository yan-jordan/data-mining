"""
dataset.py
----------
Loading data from two sources:
    1. A folder of plain text files (.txt) for the `corpus` command
    2. A labeled pairs CSV file (like Quora Question Pairs or Stack
       Exchange Duplicates) for the `pairs` command
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, List, Tuple


def load_corpus(folder: str) -> Dict[str, str]:
    """
    Load every .txt file found in a folder.
    Returns a dictionary {doc_id: raw_text} where doc_id is the file
    name without its extension.
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Data folder not found: {folder}")

    documents: Dict[str, str] = {}
    for file_path in sorted(folder_path.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        documents[file_path.stem] = text
    return documents


def iter_labeled_pairs(
    csv_path: str,
    text_col_a: str,
    text_col_b: str,
    label_col: str,
    limit: int | None = None,
) -> Iterator[Tuple[str, str, int]]:
    """
    Stream a labeled pairs CSV file row by row and yield
    (text_a, text_b, label) tuples, so memory usage for large datasets
    (e.g. Quora with ~400k pairs) stays low.
    """
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                break
            text_a = row.get(text_col_a, "") or ""
            text_b = row.get(text_col_b, "") or ""
            raw_label = row.get(label_col, "0")
            try:
                label = int(float(raw_label))
            except (TypeError, ValueError):
                label = 0
            yield text_a, text_b, label
