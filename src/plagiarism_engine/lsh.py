"""
lsh.py
------
Locality Sensitive Hashing (LSH) implemented on top of MinHash signatures.

Goal: reduce the number of required comparisons from O(n^2) to something
much smaller by splitting each signature into several bands and hashing
each band into a bucket. Only documents that share at least one bucket
are treated as "candidates" for a more precise comparison (e.g. the
actual MinHash similarity).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple


def _hash_band(band: Tuple[int, ...]) -> str:
    """Hash a single band (a sub-vector of the signature) into a stable bucket id."""
    band_bytes = ",".join(map(str, band)).encode("utf-8")
    return hashlib.md5(band_bytes).hexdigest()


class LSHIndex:
    """
    LSH index that groups documents based on bands of their MinHash
    signatures.

    num_perm must be divisible by the number of bands (num_bands). The
    more bands used, the higher the recall and the lower the precision
    (the well-known LSH S-curve trade-off).
    """

    def __init__(self, num_perm: int = 128, num_bands: int = 32):
        if num_perm % num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands.")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        # buckets[band_index][bucket_hash] -> list of document ids
        self.buckets: List[Dict[str, List[str]]] = [
            defaultdict(list) for _ in range(num_bands)
        ]
        self._signatures: Dict[str, Sequence[int]] = {}

    def add(self, doc_id: str, signature: Sequence[int]) -> None:
        """Add a document's signature to the index."""
        if len(signature) != self.num_perm:
            raise ValueError("Signature length does not match index num_perm.")
        self._signatures[doc_id] = signature
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band = tuple(signature[start:end])
            bucket_key = _hash_band(band)
            self.buckets[band_idx][bucket_key].append(doc_id)

    def candidate_pairs(self) -> Set[Tuple[str, str]]:
        """
        Extract all candidate document pairs (documents that fall into
        at least one shared bucket). These are the pairs that should
        later be confirmed or rejected using an exact similarity score.
        """
        pairs: Set[Tuple[str, str]] = set()
        for band_buckets in self.buckets:
            for doc_ids in band_buckets.values():
                if len(doc_ids) < 2:
                    continue
                unique_ids = sorted(set(doc_ids))
                for i in range(len(unique_ids)):
                    for j in range(i + 1, len(unique_ids)):
                        pairs.add((unique_ids[i], unique_ids[j]))
        return pairs

    def candidates_for(self, doc_id: str) -> Set[str]:
        """Extract candidate documents for a single given document."""
        result: Set[str] = set()
        signature = self._signatures.get(doc_id)
        if signature is None:
            return result
        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band = tuple(signature[start:end])
            bucket_key = _hash_band(band)
            for other_id in self.buckets[band_idx][bucket_key]:
                if other_id != doc_id:
                    result.add(other_id)
        return result

    @property
    def num_documents(self) -> int:
        return len(self._signatures)
