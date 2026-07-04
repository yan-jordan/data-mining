"""
cli.py
------
Command-line interface with the three required commands:

    compare  - compare two text files using both methods (MinHash and SimHash)
    corpus   - find near-duplicate documents in a folder using LSH
    pairs    - evaluate on a labeled pairs dataset (e.g. Quora)

Usage:
    python -m plagiarism_engine.cli <command> [options]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

from . import dataset, evaluation
from .lsh import LSHIndex
from .minhash import MinHasher, jaccard_similarity, minhash_similarity
from .preprocessing import get_word_shingles, is_degenerate, tokenize
from .simhash import compute_idf, hamming_similarity, simhash_signature


# --------------------------------------------------------------------------
# compare command
# --------------------------------------------------------------------------
def cmd_compare(args: argparse.Namespace) -> None:
    text_a = Path(args.file_a).read_text(encoding="utf-8", errors="ignore")
    text_b = Path(args.file_b).read_text(encoding="utf-8", errors="ignore")

    degenerate = is_degenerate(text_a) or is_degenerate(text_b)

    shingles_a = get_word_shingles(text_a, shingle_size=args.shingle_size)
    shingles_b = get_word_shingles(text_b, shingle_size=args.shingle_size)

    exact_jaccard = jaccard_similarity(shingles_a, shingles_b)

    hasher = MinHasher(num_perm=args.num_perm, seed=args.seed)
    sig_a = hasher.signature(shingles_a)
    sig_b = hasher.signature(shingles_b)
    minhash_est = minhash_similarity(sig_a, sig_b)

    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    idf = compute_idf([tokens_a, tokens_b])
    sh_a = simhash_signature(tokens_a, idf)
    sh_b = simhash_signature(tokens_b, idf)
    simhash_sim = hamming_similarity(sh_a, sh_b)

    result = {
        "file_a": args.file_a,
        "file_b": args.file_b,
        "degenerate_input_detected": degenerate,
        "shingle_size": args.shingle_size,
        "exact_jaccard_similarity": round(exact_jaccard, 4),
        "minhash_estimated_similarity": round(minhash_est, 4),
        "num_perm": args.num_perm,
        "simhash_similarity": round(simhash_sim, 4),
        "simhash_hamming_distance": 64 - round(simhash_sim * 64),
    }

    _write_json(result, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------
# corpus command
# --------------------------------------------------------------------------
def cmd_corpus(args: argparse.Namespace) -> None:
    documents = dataset.load_corpus(args.data)
    doc_ids = list(documents.keys())

    if len(doc_ids) < 2:
        print("At least two documents are required in the folder.", file=sys.stderr)
        sys.exit(1)

    shingles_by_doc = {
        doc_id: get_word_shingles(text, shingle_size=args.shingle_size)
        for doc_id, text in documents.items()
    }

    hasher = MinHasher(num_perm=args.num_perm, seed=args.seed)
    signatures = {
        doc_id: hasher.signature(shingles) for doc_id, shingles in shingles_by_doc.items()
    }

    index = LSHIndex(num_perm=args.num_perm, num_bands=args.num_bands)
    for doc_id, sig in signatures.items():
        index.add(doc_id, sig)

    candidate_pairs = index.candidate_pairs()

    rows = []
    for doc_a, doc_b in sorted(candidate_pairs):
        est_sim = minhash_similarity(signatures[doc_a], signatures[doc_b])
        if est_sim >= args.threshold:
            exact_sim = jaccard_similarity(
                shingles_by_doc[doc_a], shingles_by_doc[doc_b]
            )
            rows.append(
                {
                    "doc_a": doc_a,
                    "doc_b": doc_b,
                    "minhash_estimated_similarity": round(est_sim, 4),
                    "exact_jaccard_similarity": round(exact_sim, 4),
                }
            )

    rows.sort(key=lambda r: r["minhash_estimated_similarity"], reverse=True)

    total_possible = len(doc_ids) * (len(doc_ids) - 1) // 2
    print(
        f"Documents: {len(doc_ids)} | Full pairwise comparisons (n choose 2): "
        f"{total_possible} | LSH candidate comparisons: {len(candidate_pairs)} | "
        f"Final pairs above threshold: {len(rows)}"
    )

    _write_csv(rows, args.output, fieldnames=[
        "doc_a", "doc_b", "minhash_estimated_similarity", "exact_jaccard_similarity"
    ])


# --------------------------------------------------------------------------
# pairs command
# --------------------------------------------------------------------------
def cmd_pairs(args: argparse.Namespace) -> None:
    pairs = list(
        dataset.iter_labeled_pairs(
            args.pairs,
            args.text_col_a,
            args.text_col_b,
            args.label_col,
            limit=args.limit,
        )
    )
    if not pairs:
        print("No pairs were read from the CSV file.", file=sys.stderr)
        sys.exit(1)

    all_tokens = []
    for text_a, text_b, _ in pairs:
        all_tokens.append(tokenize(text_a))
        all_tokens.append(tokenize(text_b))
    idf = compute_idf(all_tokens)

    hasher = MinHasher(num_perm=args.num_perm, seed=args.seed)

    minhash_metrics = evaluation.ClassificationMetrics()
    simhash_metrics = evaluation.ClassificationMetrics()

    t0 = time.perf_counter()
    minhash_predictions = []
    for text_a, text_b, _ in pairs:
        sh_a = get_word_shingles(text_a, shingle_size=args.shingle_size)
        sh_b = get_word_shingles(text_b, shingle_size=args.shingle_size)
        sim = minhash_similarity(hasher.signature(sh_a), hasher.signature(sh_b))
        minhash_predictions.append(1 if sim >= args.threshold else 0)
    minhash_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    simhash_predictions = []
    for text_a, text_b, _ in pairs:
        tok_a, tok_b = tokenize(text_a), tokenize(text_b)
        sim = hamming_similarity(
            simhash_signature(tok_a, idf), simhash_signature(tok_b, idf)
        )
        simhash_predictions.append(1 if sim >= args.simhash_threshold else 0)
    simhash_time = time.perf_counter() - t0

    for (_, _, label), pred in zip(pairs, minhash_predictions):
        minhash_metrics.update(pred, label)
    for (_, _, label), pred in zip(pairs, simhash_predictions):
        simhash_metrics.update(pred, label)

    rows = evaluation.compare_methods_summary(
        minhash_metrics, simhash_metrics, minhash_time, simhash_time, len(pairs)
    )

    for row in rows:
        print(
            f"{row['method']:<14} | precision={row['precision']:.3f} "
            f"recall={row['recall']:.3f} f1={row['f1_score']:.3f} "
            f"total_time={row['total_time_sec']:.3f}s"
        )

    fieldnames = list(rows[0].keys())
    _write_csv(rows, args.output, fieldnames=fieldnames)


# --------------------------------------------------------------------------
# helper functions
# --------------------------------------------------------------------------
def _write_json(data: Dict, output_path: str) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(rows: List[Dict], output_path: str, fieldnames: List[str]) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Output saved to: {out}")


# --------------------------------------------------------------------------
# argument parser definition
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plagiarism_engine",
        description="Semantic Duplicate & Near-Plagiarism Detection Engine (MinHash+LSH and TF-IDF SimHash)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # compare
    p_compare = subparsers.add_parser("compare", help="Compare two text files")
    p_compare.add_argument("--file-a", required=True)
    p_compare.add_argument("--file-b", required=True)
    p_compare.add_argument("--shingle-size", type=int, default=4)
    p_compare.add_argument("--num-perm", type=int, default=128)
    p_compare.add_argument("--seed", type=int, default=42)
    p_compare.add_argument("--output", default="outputs/two_file_compare.json")
    p_compare.set_defaults(func=cmd_compare)

    # corpus
    p_corpus = subparsers.add_parser("corpus", help="Find near-duplicate documents in a folder")
    p_corpus.add_argument("--data", required=True)
    p_corpus.add_argument("--threshold", type=float, default=0.25)
    p_corpus.add_argument("--shingle-size", type=int, default=3)
    p_corpus.add_argument("--num-perm", type=int, default=128)
    p_corpus.add_argument("--num-bands", type=int, default=32)
    p_corpus.add_argument("--seed", type=int, default=42)
    p_corpus.add_argument("--output", default="outputs/candidates.csv")
    p_corpus.set_defaults(func=cmd_corpus)

    # pairs
    p_pairs = subparsers.add_parser("pairs", help="Evaluate on a labeled pairs dataset")
    p_pairs.add_argument("--pairs", required=True)
    p_pairs.add_argument("--text-col-a", required=True)
    p_pairs.add_argument("--text-col-b", required=True)
    p_pairs.add_argument("--label-col", required=True)
    p_pairs.add_argument("--limit", type=int, default=None)
    p_pairs.add_argument("--shingle-size", type=int, default=4)
    p_pairs.add_argument("--num-perm", type=int, default=128)
    p_pairs.add_argument("--seed", type=int, default=42)
    p_pairs.add_argument("--threshold", type=float, default=0.5)
    p_pairs.add_argument("--simhash-threshold", type=float, default=0.85)
    p_pairs.add_argument("--output", default="outputs/metrics.csv")
    p_pairs.set_defaults(func=cmd_pairs)

    return parser


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
