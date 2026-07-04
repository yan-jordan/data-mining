"""
simhash.py
----------
Second project path: TF-IDF Weighted SimHash (implemented from scratch).

Algorithm:
    1. Each document is converted into tokens.
    2. For every token across the whole document collection, a TF-IDF
       weight is computed.
    3. Each token is mapped to a 64-bit vector via a stable 64-bit hash
       function (each bit is 0 or 1).
    4. For each dimension of the 64-dimensional vector, if the token's
       corresponding bit is 1, its TF-IDF weight is added to that
       dimension; otherwise it is subtracted.
    5. The sign of each dimension of the final vector determines the
       final SimHash bit (positive -> 1, negative or zero -> 0).

Similar documents should end up with SimHashes that have a low Hamming
distance.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Dict, List, Sequence

SIMHASH_BITS = 64


def _token_hash_bits(token: str) -> List[int]:
    """Stable 64-bit hash of a token, returned as a list of bits (0/1)."""
    digest = hashlib.md5(token.encode("utf-8")).digest()
    as_int = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return [(as_int >> i) & 1 for i in range(SIMHASH_BITS)]


def compute_idf(documents_tokens: Sequence[List[str]]) -> Dict[str, float]:
    """
    Compute IDF for every token across the whole document collection:
        idf(t) = log( (N + 1) / (df(t) + 1) ) + 1
    (smoothed version to avoid division by zero - similar to scikit-learn)
    """
    n_docs = len(documents_tokens)
    df: Counter = Counter()
    for tokens in documents_tokens:
        for term in set(tokens):
            df[term] += 1

    idf = {
        term: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for term, freq in df.items()
    }
    return idf


def simhash_signature(tokens: List[str], idf: Dict[str, float]) -> int:
    """
    Compute the 64-bit SimHash signature for a document, weighted by
    TF-IDF. The output is a 64-bit integer.
    """
    if not tokens:
        return 0

    tf = Counter(tokens)
    weighted_vector = [0.0] * SIMHASH_BITS

    for term, term_freq in tf.items():
        weight = term_freq * idf.get(term, 1.0)
        bits = _token_hash_bits(term)
        for i, bit in enumerate(bits):
            if bit == 1:
                weighted_vector[i] += weight
            else:
                weighted_vector[i] -= weight

    fingerprint = 0
    for i, value in enumerate(weighted_vector):
        if value > 0:
            fingerprint |= (1 << i)
    return fingerprint


def hamming_distance(sig_a: int, sig_b: int) -> int:
    """Hamming distance between two SimHash signatures."""
    return bin(sig_a ^ sig_b).count("1")


def hamming_similarity(sig_a: int, sig_b: int, bits: int = SIMHASH_BITS) -> float:
    """
    Convert a Hamming distance into a normalized similarity score in
    the range [0, 1]:
        similarity = 1 - (hamming_distance / bits)
    """
    distance = hamming_distance(sig_a, sig_b)
    return 1.0 - (distance / bits)
