# ITS2-model

A research-oriented codebase for plant species identification using ITS2 sequences and a DNA language-model-inspired transformer classifier.

## What is included
- `docs/research_proposal.md`: Full project proposal, methodology, benchmarks, and timeline.
- `src/its2_model/train.py`: Training pipeline for species classification.
- `src/its2_model/infer.py`: Inference CLI for unknown ITS2 sequences.
- `src/its2_model/baseline.py`: Nearest-neighbor baseline (k-mer Jaccard proxy for database searching).
- `data/its2_example.csv`: Tiny sample dataset for smoke tests.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Train
```bash
python -m its2_model.train --data data/its2_example.csv --output artifacts --epochs 3
```

### Inference
```bash
python -m its2_model.infer \
  --model artifacts/best_model.pt \
  --label-map artifacts/label_map.json \
  --sequence ATGCGTACGTTAGC
```

### Baseline benchmark
```bash
python -m its2_model.baseline --data data/its2_example.csv --k 4
```

## Next steps for real research
1. Replace sample data with curated ITS2 from BOLD/GenBank.
2. Add held-out genus split and calibration analysis.
3. Compare against BLAST and k-mer ML baselines at scale.
