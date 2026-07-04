"""
evaluation.py
-------------
Computes evaluation metrics (Precision, Recall, F1) and compares
speed/accuracy between the two project paths: (Shingling + MinHash +
LSH) versus (TF-IDF Weighted SimHash).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass
class ClassificationMetrics:
    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0

    def update(self, predicted: int, actual: int) -> None:
        if predicted == 1 and actual == 1:
            self.true_positive += 1
        elif predicted == 1 and actual == 0:
            self.false_positive += 1
        elif predicted == 0 and actual == 0:
            self.true_negative += 1
        else:
            self.false_negative += 1

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1_score(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r) / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = (
            self.true_positive
            + self.false_positive
            + self.true_negative
            + self.false_negative
        )
        return (self.true_positive + self.true_negative) / total if total else 0.0

    def as_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d.update(
            {
                "precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "f1_score": round(self.f1_score, 4),
                "accuracy": round(self.accuracy, 4),
            }
        )
        return d


def compare_methods_summary(
    minhash_metrics: ClassificationMetrics,
    simhash_metrics: ClassificationMetrics,
    minhash_time_sec: float,
    simhash_time_sec: float,
    n_pairs: int,
) -> List[Dict]:
    """Build the summary table comparing both methods, for the final report and metrics.csv."""
    rows = []
    for name, metrics, elapsed in (
        ("MinHash+LSH", minhash_metrics, minhash_time_sec),
        ("TFIDF-SimHash", simhash_metrics, simhash_time_sec),
    ):
        row = metrics.as_dict()
        row["method"] = name
        row["n_pairs"] = n_pairs
        row["total_time_sec"] = round(elapsed, 4)
        row["avg_time_per_pair_ms"] = (
            round((elapsed / n_pairs) * 1000, 6) if n_pairs else 0.0
        )
        rows.append(row)
    return rows
