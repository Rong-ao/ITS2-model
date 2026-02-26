# Research Proposal: ITS2 DNA Language Modeling for Plant Species Identification

## Executive Summary
This project proposes a **data-centric, model-driven framework** for species identification from plant ITS2 sequences using DNA language modeling. The central idea is to replace brittle one-size-fits-all thresholds and labor-intensive phylogenetic decision workflows with a model that learns sequence semantics from large public repositories (e.g., BOLD/GenBank). The model is expected to provide higher species-level discriminative power, better robustness to noisy/partial reads, and calibrated confidence for practical deployment.

---

## 1. Scientific Background and Problem Statement
### 1.1 Why ITS2 is both promising and difficult
ITS2 is widely used in molecular taxonomy because it is:
- Conserved enough to amplify across taxa,
- Variable enough to discriminate many species,
- Abundant in public databases.

However, ITS2-based classification in practice remains challenging because biological divergence is **heterogeneous across lineages**:
- Some genera show large intraspecific variation.
- Some species complexes show small interspecific divergence.
- Sequencing artifacts, short reads, and annotation noise add additional uncertainty.

### 1.2 Limits of dominant approaches
1. **Absolute genetic distance threshold methods**
   - Assume separability by fixed cutoffs (e.g., barcode gap).
   - Fail when intraspecific/inter-specific distributions overlap.
   - Become unstable as class count and phylogenetic breadth increase.

2. **Phylogeny-driven approaches**
   - Require reliable alignments and outgroup assumptions.
   - Sensitive to tree model choice and branch support uncertainty.
   - Hard to standardize at high throughput and large scale.

3. **Database best-hit search (alignment similarity)**
   - Strong but local and pairwise; often struggles with ambiguous top hits.
   - Performance can degrade for short/noisy reads and rapidly growing references.
   - Not optimized end-to-end for species decision-making under uncertainty.

### 1.3 Opportunity
Given the scale of available ITS2 sequences, a transformer-style DNA language model can learn **contextual sequence representations** (motifs + positional dependencies + compositional interactions) that may generalize better than direct pairwise similarity.

---

## 2. Core Hypothesis and Research Questions
## Core Hypothesis
A DNA language model trained on curated ITS2 data will outperform threshold-based and nearest-hit baselines in species classification, especially under realistic stressors (noise, truncation, close relatives, class growth), while providing calibrated uncertainty for safer taxonomic assignment.

## Research Questions
- **RQ1**: Can learned sequence embeddings improve macro-F1 and balanced accuracy over nearest-neighbor search?
- **RQ2**: Is model performance more stable than distance-threshold approaches as the number of species increases?
- **RQ3**: Does confidence calibration enable a useful abstain/review policy with better precision at fixed coverage?
- **RQ4**: Which sequence regions or motifs drive model decisions, and do they align with known taxonomic signal?

---

## 3. Theoretical Rationale
### 3.1 Representation learning vs handcrafted distance
Distance methods map a sequence pair to one scalar similarity; language models map each sequence to a high-dimensional embedding that can preserve richer information:
- Long-range co-occurrence patterns,
- Position-aware motif interactions,
- Nonlinear decision boundaries across many species.

Formally, rather than using a fixed function `d(x_i, x_j)` for classification, we learn `f_theta(x)` and a classifier `g_phi(f_theta(x))`, where `theta, phi` are optimized for species prediction risk minimization.

### 3.2 Statistical decision perspective
The practical objective is not simply nearest similarity but minimizing expected classification error under noisy observations. A supervised model directly optimizes this objective:

\[
\min_{\theta,\phi}\ \mathbb{E}_{(x,y)\sim\mathcal{D}}\left[\ell\left(g_\phi(f_\theta(x)), y\right)\right]
\]

This is theoretically better aligned with species assignment than heuristic cutoffs.

### 3.3 Open-set and uncertainty
Real-world taxonomy contains unknown/underrepresented taxa. A calibrated posterior (or calibrated confidence proxy) enables abstention:
- Predict when `max p(y|x) >= tau`,
- Otherwise flag for manual review or deeper phylogenetic analysis.

This creates a **hybrid human-AI workflow** instead of forced overconfident classification.

---

## 4. Objectives and Deliverables
## 4.1 Objectives
1. Build a reproducible ITS2 machine-learning benchmark pipeline.
2. Train and evaluate transformer-based species classifiers.
3. Compare against database-style and k-mer statistical baselines.
4. Evaluate robustness under biologically realistic perturbations.
5. Deliver deployable inference with confidence scoring.

## 4.2 Deliverables
- Cleaned dataset artifacts and data processing logs.
- Baseline + deep model benchmark tables.
- Error analysis by genus/species complex.
- Trained checkpoint + label map + inference CLI.
- Manuscript-ready methods, figures, and ablations.

---

## 5. Data Strategy
### 5.1 Data sources
- Public plant ITS2 sequences from BOLD and GenBank.
- Optional external validation set from curated institutional/lab collections.

### 5.2 Curation and quality control
- Keep only records with species-level labels and valid taxonomy lineage.
- Resolve synonyms and suspicious labels where possible.
- Remove exact duplicates and near-duplicates when needed.
- Normalize bases to `A/C/G/T/N`; trim adapters/artifacts.
- Track provenance and filtering decisions for reproducibility.

### 5.3 Leakage-aware split design
1. **Closed-set stratified split** (train/val/test by species proportions).
2. **Genus-held-out split** to measure transfer/generalization.
3. **Temporal split** (older records train, newer records test) for deployment realism.

### 5.4 Class imbalance policy
- Minimum sample thresholds for inclusion experiments.
- Class-weighted loss and/or focal loss.
- Balanced reporting (macro-F1, balanced accuracy), not only micro accuracy.

---

## 6. Methods
### 6.1 Model family
- Character-level transformer encoder over ITS2 sequences.
- Token vocabulary: `A, C, G, T, N, [PAD], [CLS]`.
- `[CLS]` representation feeds species classification head.


### 6.1.1 Detailed architecture specification
To ensure reproducibility and interpretability, the proposed model architecture is explicitly defined as follows.

**Input and tokenization**
- Raw ITS2 sequence `x = (b_1, ..., b_L)` where each base `b_i \in {A,C,G,T,N}`.
- Add sequence-level classification token `[CLS]` at the start.
- Final token stream length is `L+1`, then padded/truncated to `L_max`.

**Data embedding layer**
- Token embedding matrix `E_tok \in R^{|V| \times d_model}` where `|V|=7` (`A,C,G,T,N,[PAD],[CLS]`).
- Positional embedding matrix `E_pos \in R^{L_max \times d_model}` (learned, absolute positions).
- Embedded input for position `t`: `h_t^0 = E_tok(token_t) + E_pos(t)`.
- Optional embedding dropout applied after summation.

**Encoder composition (Transformer stack)**
- `N` repeated encoder blocks.
- Each block: Multi-Head Self-Attention (MHSA) -> residual + layer norm -> feed-forward network (FFN) -> residual + layer norm.
- FFN dimensions: `d_model -> d_ff -> d_model` with nonlinearity (e.g., GELU/ReLU).
- Attention mask hides `[PAD]` tokens to prevent padding leakage.

**Sequence representation and prediction head**
- Use final hidden state of `[CLS]` token: `z = h_[CLS]^N` as global sequence representation.
- Classification head: `LayerNorm(z) -> Dropout -> Linear(d_model, C)` where `C` is number of species.
- Logits `o \in R^C`; class probability via softmax: `p(y=c|x)=exp(o_c)/sum_j exp(o_j)`.
- Prediction: `argmax_c p(y=c|x)`; uncertainty handling via threshold `max_c p(y=c|x) < tau` => abstain/review.

**Default starter hyperparameters (for benchmark baseline)**
- `d_model=128`, `N=3` encoder layers, `nhead=4`, `d_ff=256`, `dropout=0.1`, `L_max=256`.
- These are baseline values for comparability; final values selected via validation.

**Computational notes**
- Time complexity per layer scales approximately as `O(L_max^2 * d_model)` for full attention.
- For very long loci or multi-locus extension, evaluate efficient attention variants.

### 6.2 Training design
- Optimizer: AdamW.
- LR schedule: warmup + cosine decay.
- Regularization: dropout + weight decay + early stopping.
- Augmentation: truncation perturbation, random substitution noise, reverse-complement (optional ablation).
- Deterministic seeds and logged hyperparameters.

### 6.3 Baselines for fair comparison
1. **Database-search proxy** (k-mer Jaccard nearest neighbor now; BLAST/MMseqs as stronger follow-up).
2. **k-mer TF-IDF + logistic regression**.
3. **k-mer count + tree-based classifier** (optional).
4. **Distance threshold strategy** tuned on validation set.

### 6.4 Evaluation metrics
- Top-1 accuracy, Top-k accuracy.
- Macro-F1, weighted-F1, balanced accuracy.
- Calibration metrics: ECE/Brier score.
- Coverage-vs-precision for abstention policies.
- Per-genus confusion and species-complex breakdown.

---

## 7. Why DNA Language Modeling Improves Over Alternatives
### Advantage 1: Learns discriminative biology beyond pairwise distance
Model captures motif context and interactions not represented by global percent identity.

### Advantage 2: Better scaling behavior
Once trained, inference is efficient and does not require exhaustive pairwise alignment per query.

### Advantage 3: Robustness to partial/noisy sequences
Contextual modeling can remain informative when local errors disrupt exact matching.

### Advantage 4: Reduced reliance on outgroup and manual tree curation
Avoids one major practical bottleneck in routine taxonomy workflows.

### Advantage 5: Operational uncertainty handling
Calibrated confidence allows abstention and triage, improving reliability for production pipelines.

### Advantage 6: Reusability and transfer learning
Encoder can be adapted to genus/family prediction, anomaly detection, and multi-locus fusion.

---

## 8. Experimental Design and Logical Analysis
### 8.1 Primary benchmark
Train all methods on identical splits and compare species-level macro-F1.

### 8.2 Stress tests
- **Read truncation:** test at 30%, 50%, 70%, and 100% length.
- **Noise injection:** synthetic substitution error rates (e.g., 0.5%, 1%, 2%).
- **Class growth:** progressively increase species count to evaluate failure-rate trends.
- **Close-relative challenge set:** species complexes with known low divergence.

### 8.3 Ablations
- Remove positional embedding.
- Replace transformer with shallow CNN/RNN.
- Toggle augmentation and class weighting.
- Compare model sizes for accuracy/latency tradeoff.

### 8.4 Error taxonomy
Classify errors into likely causes:
- Label noise,
- Sequence quality issues,
- Genuine biological overlap,
- Underrepresented species.

This supports targeted data/model improvements rather than blind tuning.

---

## 9. Risk Assessment and Mitigation
1. **Noisy labels in public databases**
   - Mitigation: taxonomy cleaning, synonym mapping, confidence-based sample weighting.

2. **Long-tail class imbalance**
   - Mitigation: reweighting, data augmentation, long-tail-aware metrics.

3. **Overfitting to dataset artifacts**
   - Mitigation: external validation, temporal split, and cross-database evaluation.

4. **Interpretability concerns for taxonomy acceptance**
   - Mitigation: attention/saliency maps, motif enrichment analysis, baseline comparators.

5. **Open-set unknown taxa in deployment**
   - Mitigation: confidence thresholding and abstain pipeline.

---

## 10. Deployment and Reproducibility Plan
- Versioned data preprocessing scripts and config snapshots.
- Deterministic seeds and explicit environment dependencies.
- Model card: training data scope, known limitations, uncertainty policy.
- Inference CLI/API with confidence and optional top-k outputs.

---

## 11. Timeline (12 Weeks)
- **W1–W2:** data ingestion, taxonomy harmonization, QC rules.
- **W3–W4:** baseline implementations and initial benchmark.
- **W5–W6:** transformer training + first hyperparameter sweep.
- **W7–W8:** ablation and robustness stress tests.
- **W9–W10:** calibration, abstention policy, error analysis.
- **W11:** deployment packaging and reproducibility checklist.
- **W12:** manuscript/report drafting and figure finalization.

---

## 12. Success Criteria
- >=5% macro-F1 improvement over nearest-neighbor baseline on closed-set test.
- Better robustness under truncation/noise at matched coverage.
- Lower failure growth slope as species count increases.
- Practical abstention setting with improved precision at acceptable coverage.

---

## 13. Expected Scientific and Practical Impact
If successful, this project will provide:
- A more standardized, data-driven ITS2 classification framework,
- A scalable alternative to rigid thresholding and difficult phylogenetic workflows,
- A practical decision-support tool for molecular taxonomy with explicit uncertainty handling.
