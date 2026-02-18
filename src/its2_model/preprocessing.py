from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class SequenceRecord:
    sequence: str
    species: str


def normalize_sequence(seq: str) -> str:
    seq = seq.upper().strip()
    return "".join(base if base in {"A", "C", "G", "T"} else "N" for base in seq)


def load_csv_records(path: str) -> List[SequenceRecord]:
    """Expected CSV columns: sequence,species."""
    records: List[SequenceRecord] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            seq = normalize_sequence(row["sequence"])
            species = row["species"].strip()
            if seq and species:
                records.append(SequenceRecord(sequence=seq, species=species))
    return records


def split_records(
    records: Sequence[SequenceRecord], train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 7
) -> Tuple[List[SequenceRecord], List[SequenceRecord], List[SequenceRecord]]:
    """Stratified split by species for closed-set evaluation."""
    rng = random.Random(seed)
    by_species: Dict[str, List[SequenceRecord]] = defaultdict(list)
    for rec in records:
        by_species[rec.species].append(rec)

    train_records: List[SequenceRecord] = []
    val_records: List[SequenceRecord] = []
    test_records: List[SequenceRecord] = []

    for species_items in by_species.values():
        rng.shuffle(species_items)
        n = len(species_items)
        n_train = max(1, int(n * train_ratio))
        n_val = int(n * val_ratio)
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        train_records.extend(species_items[:n_train])
        val_records.extend(species_items[n_train : n_train + n_val])
        test_records.extend(species_items[n_train + n_val :])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    rng.shuffle(test_records)
    return train_records, val_records, test_records
