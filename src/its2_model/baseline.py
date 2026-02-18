from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

from its2_model.preprocessing import SequenceRecord, load_csv_records, normalize_sequence


@dataclass
class SearchResult:
    species: str
    score: float


def kmer_set(sequence: str, k: int = 6) -> set[str]:
    return {sequence[i : i + k] for i in range(max(0, len(sequence) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def nearest_neighbor_predict(query: str, db: Iterable[SequenceRecord], k: int = 6) -> SearchResult:
    q = kmer_set(normalize_sequence(query), k=k)
    best_species, best_score = "unknown", -1.0
    for rec in db:
        score = jaccard(q, kmer_set(rec.sequence, k=k))
        if score > best_score:
            best_species, best_score = rec.species, score
    return SearchResult(species=best_species, score=best_score)


def evaluate_baseline(records: List[SequenceRecord], k: int = 6, holdout_every: int = 5) -> float:
    refs, queries = [], []
    for i, rec in enumerate(records):
        (queries if i % holdout_every == 0 else refs).append(rec)
    correct = 0
    for q in queries:
        pred = nearest_neighbor_predict(q.sequence, refs, k=k)
        correct += int(pred.species == q.species)
    return correct / max(len(queries), 1)


def export_predictions(records: List[SequenceRecord], output_csv: str, k: int = 6) -> None:
    refs = records
    rows = []
    for rec in records:
        pred = nearest_neighbor_predict(rec.sequence, refs, k=k)
        rows.append({"sequence": rec.sequence, "true_species": rec.species, "pred_species": pred.species, "score": pred.score})

    with open(output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "true_species", "pred_species", "score"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline nearest-neighbor for ITS2")
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--export", default="")
    args = parser.parse_args()

    records = load_csv_records(args.data)
    acc = evaluate_baseline(records, k=args.k)
    species_counts = Counter([r.species for r in records])

    print(f"records={len(records)} species={len(species_counts)} nn_accuracy={acc:.4f}")

    if args.export:
        export_predictions(records, args.export, k=args.k)
        print(f"predictions saved to {args.export}")


if __name__ == "__main__":
    main()
