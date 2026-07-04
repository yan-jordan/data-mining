"""
minhash.py
----------
MinHash implemented from scratch (no datasketch or other pre-built library).

Idea: instead of applying n real permutations over the whole shingle
space (which is impractical), we use a family of linear-modular hash
functions (universal hashing) of the form:

    h_i(x) = (a_i * x + b_i) mod p mod num_buckets

where x is a stable numeric hash of each shingle. This is mathematically
equivalent to simulating a random permutation.
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, List, Sequence, Set

# A large prime number (Mersenne prime) for the modular arithmetic
_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def stable_hash(token: str) -> int:
    """
    Deterministic numeric hash for a string, independent of the Python
    process (Python's built-in hash() varies between runs because of
    PYTHONHASHSEED, so md5 is used here for full stability).
    """
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


class MinHasher:
    """Generates a MinHash signature for a set of shingles."""

    def __init__(self, num_perm: int = 128, seed: int = 42):
        if num_perm not in (128, 256) and num_perm <= 0:
            raise ValueError("num_perm must be a positive integer.")
        self.num_perm = num_perm
        self._seed = seed
        self._a, self._b = self._generate_hash_params(num_perm, seed)

    @staticmethod
    def _generate_hash_params(num_perm: int, seed: int):
        rng = random.Random(seed)
        a = [rng.randint(1, _MERSENNE_PRIME - 1) for _ in range(num_perm)]
        b = [rng.randint(0, _MERSENNE_PRIME - 1) for _ in range(num_perm)]
        return a, b

    def signature(self, shingles: Iterable[str]) -> List[int]:
        """
        Compute a MinHash signature vector of length self.num_perm for a
        document (a set of shingles). If the document is empty, a
        vector filled with "infinity" (MAX_HASH) is returned.
        """
        sig = [_MAX_HASH] * self.num_perm
        shingle_hashes = [stable_hash(s) for s in shingles]

        if not shingle_hashes:
            return sig

        for i in range(self.num_perm):
            a_i, b_i = self._a[i], self._b[i]
            min_val = _MAX_HASH
            for x in shingle_hashes:
                h = ((a_i * x + b_i) % _MERSENNE_PRIME) % (_MAX_HASH + 1)
                if h < min_val:
                    min_val = h
            sig[i] = min_val
        return sig


def minhash_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """
    Estimate the Jaccard similarity of two documents from their MinHash
    signatures: the fraction of matching positions between the two
    signature vectors.
    """
    if len(sig_a) != len(sig_b) or len(sig_a) == 0:
        return 0.0
    equal = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return equal / len(sig_a)


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Exact Jaccard similarity for two shingle sets: |A∩B| / |A∪B|."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    intersection = set_a & set_b
    return len(intersection) / len(union)
