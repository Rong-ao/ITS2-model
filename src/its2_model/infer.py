from __future__ import annotations

import argparse
import json

import torch

from its2_model.data import DNA_VOCAB, normalize_sequence
from its2_model.model import ITS2TransformerClassifier


def encode(sequence: str, max_len: int):
    seq = normalize_sequence(sequence)
    token_ids = [DNA_VOCAB["[CLS]"]] + [DNA_VOCAB.get(base, DNA_VOCAB["N"]) for base in seq]
    token_ids = token_ids[:max_len]
    mask = [1] * len(token_ids)
    while len(token_ids) < max_len:
        token_ids.append(DNA_VOCAB["[PAD]"])
        mask.append(0)
    return torch.tensor([token_ids], dtype=torch.long), torch.tensor([mask], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="ITS2 inference")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label-map", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    with open(args.label_map, "r", encoding="utf-8") as handle:
        label_map = json.load(handle)
    inv_label = {v: k for k, v in label_map.items()}

    model = ITS2TransformerClassifier(vocab_size=len(DNA_VOCAB), num_classes=len(label_map), max_len=args.max_len)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()

    input_ids, mask = encode(args.sequence, args.max_len)
    logits = model(input_ids, mask)
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(torch.argmax(probs))
    print(json.dumps({"prediction": inv_label[idx], "confidence": float(probs[idx])}, indent=2))


if __name__ == "__main__":
    main()
