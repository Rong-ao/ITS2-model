from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from its2_model.data import DNA_VOCAB, ITS2Dataset, build_label_map, load_csv_records, split_records
from its2_model.model import ITS2TransformerClassifier


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids, mask)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ITS2 transformer classifier")
    parser.add_argument("--data", required=True, help="CSV with sequence,species")
    parser.add_argument("--output", default="artifacts", help="Output directory")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_csv_records(args.data)
    train_records, val_records, test_records = split_records(records)
    label_map = build_label_map(train_records)

    train_ds = ITS2Dataset(train_records, label_map, max_len=args.max_len)
    val_ds = ITS2Dataset(val_records, label_map, max_len=args.max_len)
    test_ds = ITS2Dataset(test_records, label_map, max_len=args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ITS2TransformerClassifier(vocab_size=len(DNA_VOCAB), num_classes=len(label_map), max_len=args.max_len).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        val_acc = evaluate(model, val_loader, device)
        print(f"epoch={epoch} val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), output_dir / "best_model.pt")

    test_acc = evaluate(model, test_loader, device)
    print(f"test_acc={test_acc:.4f}")

    with open(output_dir / "label_map.json", "w", encoding="utf-8") as handle:
        json.dump(label_map, handle, indent=2)


if __name__ == "__main__":
    main()
