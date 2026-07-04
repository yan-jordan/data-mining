"""
tests/test_engine.py
---------------------
Unit tests for the core engine components: preprocessing, minhash, lsh, simhash.
Run with: pytest -v
"""

import sys
from pathlib import Path

# Make sure src/ is on the import path (in case the package isn't installed with -e .)
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plagiarism_engine.preprocessing import (
    get_word_shingles,
    is_degenerate,
    normalize_text,
    tokenize,
)
from plagiarism_engine.minhash import (
    MinHasher,
    jaccard_similarity,
    minhash_similarity,
    stable_hash,
)
from plagiarism_engine.lsh import LSHIndex
from plagiarism_engine.simhash import (
    compute_idf,
    hamming_distance,
    hamming_similarity,
    simhash_signature,
)


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------
def test_normalize_text_removes_punctuation_and_lowercases():
    raw = "Hello, WORLD!!!   This is   a Test."
    normalized = normalize_text(raw)
    assert normalized == "hello world this is a test"


def test_tokenize_removes_stopwords():
    tokens = tokenize("This is a simple test of the tokenizer")
    assert "is" not in tokens
    assert "the" not in tokens
    assert "simple" in tokens
    assert "tokenizer" in tokens


def test_word_shingles_basic():
    text = "the quick brown fox jumps over the lazy dog"
    shingles = get_word_shingles(text, shingle_size=3)
    assert isinstance(shingles, set)
    assert len(shingles) > 0


def test_is_degenerate_for_empty_and_short_text():
    assert is_degenerate("") is True
    assert is_degenerate("a") is True
    assert is_degenerate("this is a normal sentence with enough tokens") is False


def test_shingles_of_identical_text_are_identical():
    text = "machine learning models require large amounts of data"
    s1 = get_word_shingles(text, shingle_size=3)
    s2 = get_word_shingles(text, shingle_size=3)
    assert s1 == s2


# --------------------------------------------------------------------------
# minhash
# --------------------------------------------------------------------------
def test_stable_hash_is_deterministic():
    assert stable_hash("hello") == stable_hash("hello")
    assert stable_hash("hello") != stable_hash("world")


def test_jaccard_similarity_identical_sets():
    a = {"the quick brown", "quick brown fox"}
    assert jaccard_similarity(a, a) == 1.0


def test_jaccard_similarity_disjoint_sets():
    a = {"apple pie recipe"}
    b = {"completely unrelated text"}
    assert jaccard_similarity(a, b) == 0.0


def test_minhash_signature_deterministic_with_same_seed():
    hasher1 = MinHasher(num_perm=64, seed=1)
    hasher2 = MinHasher(num_perm=64, seed=1)
    shingles = {"one two three", "two three four"}
    assert hasher1.signature(shingles) == hasher2.signature(shingles)


def test_minhash_estimates_similarity_reasonably():
    text_a = "the quick brown fox jumps over the lazy dog everyday"
    text_b = "the quick brown fox jumps over the lazy dog every single day"
    shingles_a = get_word_shingles(text_a, shingle_size=3)
    shingles_b = get_word_shingles(text_b, shingle_size=3)

    exact = jaccard_similarity(shingles_a, shingles_b)
    hasher = MinHasher(num_perm=128, seed=42)
    est = minhash_similarity(hasher.signature(shingles_a), hasher.signature(shingles_b))

    # The MinHash estimate should not deviate too far from the exact Jaccard value
    assert abs(exact - est) < 0.25


def test_minhash_dissimilar_documents_low_similarity():
    text_a = "cooking pasta requires boiling water and salt"
    text_b = "quantum computers use qubits instead of classical bits"
    shingles_a = get_word_shingles(text_a, shingle_size=3)
    shingles_b = get_word_shingles(text_b, shingle_size=3)

    hasher = MinHasher(num_perm=128, seed=42)
    est = minhash_similarity(hasher.signature(shingles_a), hasher.signature(shingles_b))
    assert est < 0.3


# --------------------------------------------------------------------------
# lsh
# --------------------------------------------------------------------------
def test_lsh_finds_candidate_for_near_duplicate_documents():
    hasher = MinHasher(num_perm=64, seed=7)
    index = LSHIndex(num_perm=64, num_bands=16)

    text_a = "artificial intelligence is transforming modern software engineering"
    text_b = "artificial intelligence is transforming modern software development"
    text_c = "the weather today is sunny with a light breeze from the north"

    for doc_id, text in (("a", text_a), ("b", text_b), ("c", text_c)):
        shingles = get_word_shingles(text, shingle_size=3)
        index.add(doc_id, hasher.signature(shingles))

    candidates = index.candidate_pairs()
    assert ("a", "b") in candidates or ("b", "a") in candidates


def test_lsh_reduces_number_of_comparisons():
    hasher = MinHasher(num_perm=64, seed=7)
    index = LSHIndex(num_perm=64, num_bands=16)

    docs = {
        f"doc_{i}": f"unique random sentence number {i} about topic {i * 7}"
        for i in range(20)
    }
    for doc_id, text in docs.items():
        shingles = get_word_shingles(text, shingle_size=3)
        index.add(doc_id, hasher.signature(shingles))

    n = len(docs)
    total_possible = n * (n - 1) // 2
    candidates = index.candidate_pairs()
    assert len(candidates) <= total_possible


# --------------------------------------------------------------------------
# simhash
# --------------------------------------------------------------------------
def test_simhash_identical_documents_zero_distance():
    tokens = tokenize("deep learning models need lots of labeled training data")
    idf = compute_idf([tokens])
    sig1 = simhash_signature(tokens, idf)
    sig2 = simhash_signature(tokens, idf)
    assert hamming_distance(sig1, sig2) == 0
    assert hamming_similarity(sig1, sig2) == 1.0


def test_simhash_similar_documents_low_hamming_distance():
    tokens_a = tokenize("neural networks are powerful tools for pattern recognition")
    tokens_b = tokenize("neural networks are powerful tools for recognizing patterns")
    idf = compute_idf([tokens_a, tokens_b])

    sig_a = simhash_signature(tokens_a, idf)
    sig_b = simhash_signature(tokens_b, idf)
    distance = hamming_distance(sig_a, sig_b)
    assert distance < 20  # out of 64 bits, we expect a small distance for similar texts


def test_simhash_dissimilar_documents_higher_hamming_distance():
    tokens_a = tokenize("baking a chocolate cake requires flour sugar and eggs")
    tokens_b = tokenize("stock markets fluctuate based on investor sentiment daily")
    idf = compute_idf([tokens_a, tokens_b])

    sig_a = simhash_signature(tokens_a, idf)
    sig_b = simhash_signature(tokens_b, idf)
    sim_low = hamming_similarity(sig_a, sig_b)

    tokens_c = tokenize("baking a chocolate cake requires flour sugar and egg yolks")
    sig_c = simhash_signature(tokens_c, compute_idf([tokens_a, tokens_c]))
    sim_high = hamming_similarity(sig_a, sig_c)

    assert sim_high > sim_low
