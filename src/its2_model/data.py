from __future__ import annotations

from typing import Dict, Iterable, Sequence

import torch
from torch.utils.data import Dataset

from its2_model.preprocessing import SequenceRecord, load_csv_records, normalize_sequence, split_records

DNA_VOCAB = {"[PAD]": 0, "[CLS]": 1, "A": 2, "C": 3, "G": 4, "T": 5, "N": 6}


def build_label_map(records: Iterable[SequenceRecord]) -> Dict[str, int]:
    labels = sorted({r.species for r in records})
    return {label: i for i, label in enumerate(labels)}


class ITS2Dataset(Dataset):
    def __init__(self, records: Sequence[SequenceRecord], label_map: Dict[str, int], max_len: int = 256):
        self.records = [r for r in records if r.species in label_map]
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        token_ids = [DNA_VOCAB["[CLS]"]] + [DNA_VOCAB.get(base, DNA_VOCAB["N"]) for base in rec.sequence]
        token_ids = token_ids[: self.max_len]
        attn = [1] * len(token_ids)
        while len(token_ids) < self.max_len:
            token_ids.append(DNA_VOCAB["[PAD]"])
            attn.append(0)
        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "label": torch.tensor(self.label_map[rec.species], dtype=torch.long),
        }


__all__ = [
    "SequenceRecord",
    "load_csv_records",
    "normalize_sequence",
    "split_records",
    "DNA_VOCAB",
    "build_label_map",
    "ITS2Dataset",
]
