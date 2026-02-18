# Research Proposal: ITS2 DNA Language Modeling for Plant Species Identification

## 1. Background and Motivation
ITS2 (Internal Transcribed Spacer 2) is widely used in plant molecular taxonomy, yet standardized and robust species classification remains difficult. Existing approaches have key bottlenecks:

- **Absolute distance thresholds** are unstable across clades and sequencing quality.
- **Phylogenetic workflows** depend on reliable outgroup assumptions and expert curation.
- **Database search (best-hit) pipelines** often underperform on closely related taxa, short/noisy reads, and growing databases.

With large ITS2 repositories (e.g., BOLD/GenBank), sequence-level deep learning can learn compositional and contextual signals beyond pairwise alignment scores.

## 2. Core Hypothesis
A DNA language model trained on ITS2 sequences can learn latent sequence representations that improve species-level identification accuracy and robustness compared with distance-threshold, tree-based, and nearest-hit database methods.

## 3. Objectives
1. Build a reproducible ITS2 ML pipeline for species classification.
2. Compare deep models vs. baselines (BLAST-like nearest neighbor and k-mer logistic regression).
3. Quantify performance under realistic challenges:
   - Class imbalance
   - Closely related species
   - Sequence truncation/noise
   - Incremental database growth
4. Produce a deployable inference service for unknown ITS2 sequences.

## 4. Data Plan
### 4.1 Data Sources
- Public ITS2 records from BOLD/GenBank (FASTA + taxonomy metadata).
- Optional in-house validated sequences for external test.

### 4.2 Inclusion/Quality Rules
- Keep plant ITS2 entries with species-level labels.
- Remove duplicates, ambiguous taxonomy, and low-quality sequences.
- Normalize bases to `A/C/G/T/N`; trim flanking artifacts.

### 4.3 Splits (Leakage-aware)
- **Train/Validation/Test** split by species-aware stratification.
- Additional **genus-held-out** split for generalization tests.
- Optional temporal split (old vs newly deposited sequences).

## 5. Methods
### 5.1 Model Family
- Character-level DNA encoder using transformer blocks (PyTorch).
- Learned positional embedding + `[CLS]` token for sequence-level output.
- Species softmax head for supervised classification.

### 5.2 Input Representation
- Vocabulary: `A,C,G,T,N,[PAD],[CLS]`.
- Length normalization with truncation/padding (configurable max length).
- Optional reverse-complement augmentation.

### 5.3 Training Strategy
- Cross-entropy with class-weighting / focal loss for imbalance.
- Early stopping on macro-F1.
- AdamW + cosine decay.
- Deterministic seed control.

### 5.4 Baselines
1. **Nearest-neighbor database search** (edit distance proxy in code; BLAST in future).
2. **k-mer TF-IDF + logistic regression**.
3. Optional random forest on k-mer counts.

### 5.5 Evaluation Metrics
- Top-1 accuracy, macro-F1, per-genus confusion.
- Top-k accuracy for downstream manual review.
- Rejection option by confidence threshold (calibration/ECE).

## 6. Why DNA Language Modeling is Better
Compared with threshold/tree/database-search workflows, language models offer:

1. **Feature learning beyond hand-crafted distance**  
   Learns nonlinear motifs, positional effects, and co-occurrence patterns.
2. **Scalability to large reference sets**  
   Training cost is front-loaded; inference is fast and constant-time per sequence.
3. **Robustness to noise/partial reads**  
   Contextual embeddings degrade gracefully compared with strict alignment matching.
4. **No outgroup dependency**  
   Avoids practical bottlenecks in phylogenetic reconstruction.
5. **Unified confidence scoring**  
   Softmax probabilities + calibration enable abstention for uncertain cases.
6. **Transferability**  
   Encoder can be fine-tuned for genus/family classification or anomaly detection.

## 7. Risk and Mitigation
- **Label noise in public databases**: taxonomy cleaning, synonym resolution, confidence-weighted training.
- **Class imbalance**: reweighting, oversampling, focal loss.
- **Overfitting to lab-specific artifacts**: augmentation + external validation.
- **Interpretability concerns**: attention/saliency on motif regions; SHAP on k-mer baseline.

## 8. Deliverables
1. Reproducible codebase (data prep, train, evaluate, infer).
2. Benchmark report vs baselines.
3. Trained model artifacts + label map.
4. Manuscript-ready methods/figures template.

## 9. Milestones (12 weeks)
- **W1–W2**: Data ingestion and QC.
- **W3–W4**: Baseline implementations.
- **W5–W8**: Transformer model training and ablation.
- **W9–W10**: Robustness and held-out genus tests.
- **W11**: Model calibration + deployment packaging.
- **W12**: Report/manuscript draft.

## 10. Success Criteria
- >=5% macro-F1 gain over nearest-neighbor baseline on species test set.
- Reduced failure rate on ambiguous/short sequences.
- Stable performance under increasing species count.
