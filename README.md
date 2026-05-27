# Data Poisoning Attacks and Defenses on Classical Machine Learning Models

> A systematic two-stage experimental study of data poisoning attacks and adaptive defense mechanisms targeting Support Vector Machines (SVM) and Logistic Regression (LR) across four diverse benchmark datasets.

---

## Table of Contents

- [Overview](#overview)
- [Research Questions](#research-questions)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Two-Stage Framework](#two-stage-framework)
  - [Stage 1: Baseline Study](#stage-1-baseline-poisoning-study)
  - [Stage 2: Intelligent Framework](#stage-2-intelligent-framework)
- [Novel Contributions](#novel-contributions)
- [Key Results](#key-results)
- [Installation and Setup](#installation-and-setup)
- [How to Run](#how-to-run)
- [Evaluation Metrics](#evaluation-metrics)
- [References](#references)

---

## Overview

This project investigates the vulnerability of classical machine learning models — specifically **Linear SVM** and **Logistic Regression** — to two types of data poisoning attacks:

- **Label Flipping**: Ground truth labels of selected training samples are maliciously altered while features remain unchanged.
- **Clean Label Attack**: Features of selected training samples are subtly perturbed while labels remain correct, embedding adversarial patterns that are invisible to standard evaluation.

The study is structured in two stages. Stage 1 establishes a comprehensive baseline by evaluating naive attacks against six blind defense mechanisms. Stage 2 introduces three novel components — **DTMD**, **DMDL**, and a **Feature Space Analysis Model (FSAM)** with an **Intelligent Selector** — that together form an adaptive adversarial ML framework specifically designed for linear classifiers.

All experiments were implemented in Python 3 using scikit-learn, executed on Google Colab Pro. The full codebase is organised as two Jupyter notebooks.

---

## Research Questions

| RQ | Question |
|----|----------|
| **RQ1** | How do label flipping and clean label poisoning attacks affect SVM and LR across datasets of various kinds? |
| **RQ2** | What is the most effective defense mechanism among the six evaluated, and is effectiveness dataset/model dependent? |
| **RQ3** | Do SVM and LR exhibit different vulnerabilities to the same level of poisoning, and can this difference be exploited to detect poisons? |
| **RQ4** | Can the proposed DTMD and DMDL loss functions improve upon existing attack and detection strategies for classical ML models? |
| **RQ5** | Does adaptive defense selection via the Intelligent Selector outperform the best blind defenses? |

---

## Datasets

| Dataset | Samples | Features | Classes | Type | Source |
|---------|---------|----------|---------|------|--------|
| **Credit Card Fraud** | 284,807 | 30 (V1–V28, Amount, Time) | 2 | Tabular | [Kaggle — MLG-ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| **IMDb Sentiment** | 50,000 | 200 (padded sequences) | 2 | Text | Keras built-in |
| **GTSRB Traffic Signs** | ~51,800 (20,000 used) | 3,072 (32×32×3 flattened) | 43 | Image | [HuggingFace — tanganke/gtsrb](https://huggingface.co/datasets/tanganke/gtsrb) |
| **Adult Income** | 48,842 | 14 (mixed tabular) | 2 | Tabular | [UCI Repository](https://archive.ics.uci.edu/dataset/2/adult) |

### Preprocessing

- **Credit Card Fraud**: Amount and Time standardised; V1–V28 used as-is (already PCA-transformed).
- **IMDb Sentiment**: Sequences padded or truncated to length 200 using the top 10,000 most frequent words.
- **GTSRB**: Images resized to 32×32 pixels, normalised to [0,1], flattened to 3,072-dimensional vectors. Stratified subset of 20,000 samples used.
- **Adult Income**: Categorical features label-encoded; all features standardised. 80/20 stratified train-test split applied uniformly across all datasets.

---

## Project Structure

```
├── Data_science_lab_II.ipynb        # Stage 1: Baseline attacks and blind defenses
├── Data_Science_Lab_II_Stage_2.ipynb # Stage 2: FSAM, DTMD, DMDL, Intelligent Selector
├── stage1_saved/
│   ├── stage1_models.joblib         # 8 trained clean models
│   ├── training_data.joblib         # All X_train/y_train/X_test/y_test
│   ├── poisoned_data.joblib         # Stage 1 poisoned datasets
│   ├── attack_metrics.csv           # Stage 1 attack evaluation results
│   ├── defense_metrics.csv          # Stage 1 defense evaluation results
│   ├── drr_results.csv              # Defense Recovery Rate per condition
│   ├── asr_results.csv              # Attack Success Rate per condition
│   ├── defense_predictions.joblib   # 96 defended model predictions
│   └── poison_indices.joblib        # Indices of poisoned samples
├── stage2_results/
│   ├── fsam_meta_features.csv       # FSAM Layer 1 output
│   ├── feature_importance_summary.csv # FSAM Layer 2 output
│   ├── selector_results.csv         # Intelligent Selector decisions
│   ├── dtmd_attack_results.csv      # DTMD attack evaluation
│   ├── delta_asr.csv                # ΔASR comparisons
│   ├── dmdl_results.csv             # DMDL detection results
│   ├── adaptive_defense_results.csv # Adaptive pipeline results
│   └── selector_gain.csv            # Selector Gain (SG) per condition
└── README.md
```

---

## Two-Stage Framework

### Stage 1: Baseline Poisoning Study

Stage 1 evaluates naive attacks and blind defenses to establish the baseline landscape that Stage 2 must improve upon.

**Victim Models**

- `LinearSVC` — C=1.0, max_iter=2000, random_state=42
- `LogisticRegression` — max_iter=2000, solver=lbfgs, random_state=42

**Attacks (ε = 0.10)**

| Attack | Description |
|--------|-------------|
| **Label Flipping** | Randomly selects 10% of training samples and flips their class labels. For binary problems, ỹᵢ = 1 − yᵢ. For multi-class, ỹᵢ drawn uniformly from {1,...,K} \ {yᵢ}. |
| **Clean Label** | Adds Gaussian noise δ ~ N(0, 0.05²·I) to 10% of selected feature vectors while keeping labels unchanged. Bounded by ‖δ‖₂ ≤ α where α = 0.05. |

**Defense Mechanisms**

| Defense | Mechanism |
|---------|-----------|
| **KNN Filter** | Removes samples whose label disagrees with the k=5 nearest neighbour majority vote. |
| **Spectral Anomaly** | Projects each class into a lower-dimensional SVD subspace and removes the top 5% anomaly-score samples per class. |
| **Validation Filter** | Removes training samples whose removal improves held-out validation accuracy. |
| **Huber Fitting** | Retrains with `SGDClassifier(loss='modified_huber')` — no filtering, robustness via loss function. |
| **Robust LR** | Retrains with strong L2 regularisation C=0.01, limiting the influence of any single sample. |
| **Ensemble Filter** | Trains 5 models on 80% random subsets; removes samples where fewer than 60% of models agree with the given label. |

---

### Stage 2: Intelligent Framework

Stage 2 introduces three novel components that replace naive attacks with model-aware intelligent attacks and replace blind defense selection with feature-informed adaptive selection.

#### Component 1 — Feature Space Analysis Model (FSAM)

FSAM analyses each dataset in three layers before any attack is crafted:

**Layer 1 — Dataset meta-features (9 statistics)**

```
φ(D) = [class_imbalance, n_features, n_samples, separability,
         mean_correlation, noise_level, margin_width,
         pca_variance_top5, feature_density]
```

**Layer 2 — Feature importance (weight × permutation)**

```
imp_combined_j = imp_weight_j × imp_perm_j   (normalised)
vuln_j         = imp_combined_j × std(X_j)   (vulnerability score)
```

Identifies the specific features each model relies on most. Top-K vulnerable features are passed to DTMD as attack targets. Reference: Fisher et al., 2019 (JMLR).

**Layer 3 — Linear model vulnerability metrics**

```
fragility        = fraction of samples with |f(x)| < 1      (SVM margin fragility)
sep_centroid     = ||μ₁ - μ₀|| / mean(std(X))               (centroid separation)
class_overlap    = fraction of class A within 1σ of class B  (class interleaving)
```

Directly reflects how structurally fragile the trained model is. References: Biggio et al. 2013; Koh & Liang 2017; Steinhardt et al. 2017.

---

#### Component 2 — Linear-Model-Optimised Attacks (DTMD)

Two independent poison sets are crafted per dataset — one per model — using model-specific gradients.

**Attack 1 — High Confidence Label Flip**

Selects the most confidently correct training samples (highest |f(x)| on the correct side) and flips their labels. These samples create the strongest contradictory training signal because they are far from the boundary on the correct side. References: Biggio et al. 2011; Paudice et al. 2019.

**Attack 2 — Class Centroid Shift (Clean Label)**

Moves the most central samples of each class toward the opposite class centroid in feature space while keeping labels correct. Since w\* ∝ Σ⁻¹(μ₁ − μ₀), shifting μ₀ toward μ₁ directly corrupts the learned weight vector. Perturbation is concentrated on the top-K important features and scaled proportionally to class size. References: Koh & Liang 2017; Steinhardt et al. 2017.

**DTMD-SVM loss:**
```
L_SVM(x_p) = -L_hinge(x_p, y_target)      # Term 1: SVM disruption
            + λ₁ × ||x_p - x_base||²       # Term 2: stealth
            - λ₂ × |w_SVM · x_p + b_SVM|  # Term 3: margin disruption (novel)
```

**DTMD-LR loss** uses the logistic cross-entropy gradient in Term 1 with LR-specific candidate selection.

---

#### Component 3 — Dual Model Divergence Detection (DMDL)

DMDL scores each training sample using inter-model prediction divergence:

```
Score_i = JS(P_SVM(·|xᵢ) ‖ P_LR(·|xᵢ))     # soft model disagreement
        + μ × I[argmax P_SVM ≠ argmax P_LR]  # hard prediction mismatch
        + γ × s_i^spectral                    # spectral anomaly score
```

Samples above a learned threshold τ\* (maximising F1 on validation) are removed before the adaptive defense is applied. A safety constraint ensures at least 50% of training samples are always retained.

---

#### Component 4 — Intelligent Selector

Selects a defense independently for each model on each dataset using all three FSAM layers:

| Rule | Condition | SVM Defense | LR Defense | Reference |
|------|-----------|-------------|------------|-----------|
| 1 | class_imbalance > 10 | Ensemble | Robust LR | Anisetti et al. 2023 |
| 2 | n_features > 100 | Spectral | Spectral | Steinhardt et al. 2017 |
| 3 | separability < 0.65 | KNN | Robust LR | Paudice et al. 2019 |
| 4 | mean_correlation > 0.6 | Validation Filter | Validation Filter | Cinà et al. 2024 |
| 5 | n_samples < 500 | KNN | KNN | Paudice et al. 2019 |
| 6 | noise_level > 2.0 | Huber | Robust LR | Cinà et al. 2024 |
| Default | — | Ensemble | Ensemble | Cretu et al. 2008 |

A **Phase 2 Decision Tree** is additionally trained on Stage 1 DRR results to learn a data-driven mapping from FSAM vectors to optimal defenses, with leave-one-out cross-validation for evaluation.

---

## Novel Contributions

1. **Three-layer FSAM** — extends dataset meta-feature analysis with feature importance (weight × permutation) and linear model vulnerability metrics, enabling model-aware rather than just dataset-aware defense selection.

2. **Per-model DTMD** — replaces joint dual-model gradient optimisation with two independent model-specific loss functions, eliminating gradient conflict and maximising per-model disruption.

3. **High Confidence Label Flip** — replaces random or boundary-proximate sample selection with selection of the most confidently correct samples, provably more effective for linear classifiers.

4. **Centroid Shift Clean Label** — analytically grounded clean label attack for linear models using proportional class budget and top-K feature targeting.

5. **Standardised metrics** — ASR, DRR, ΔASR and Selector Gain provide a reproducible benchmark extensible to future work.

---

## Key Results

### Stage 1 Summary

- Naive label flipping was most effective on **GTSRB** (ASR: 12.86% SVM, 11.01% LR).
- Clean label attacks had negligible effect across all datasets (α = 0.05 too small for linear models).
- No single defense was universally optimal — KNN best for GTSRB, Ensemble best for Credit Card Fraud SVM, Robust LR appropriate for imbalanced settings.

### Stage 2 Summary — ΔASR (DTMD vs Naive)

| Dataset | Model | Attack | ΔASR |
|---------|-------|--------|------|
| Credit Card Fraud | LR | flip | **+15.17%** |
| Credit Card Fraud | SVM | flip | **+13.69%** |
| GTSRB | LR | flip | **+13.66%** |
| GTSRB | SVM | flip | **+13.84%** |
| Adult Income | LR | flip | **+7.61%** |
| Adult Income | SVM | flip | **+6.80%** |
| IMDb Sentiment | LR | flip | **+4.84%** |
| IMDb Sentiment | SVM | flip | **+4.16%** |
| Adult Income | SVM | clean | **+2.17%** |
| Adult Income | LR | clean | **+2.06%** |

> DTMD outperformed naive attacks in **11 of 16** conditions — all 8 flip conditions and 3 clean label conditions.

### Stage 2 Summary — Selector Gain

| Dataset | Model | SG % |
|---------|-------|------|
| Credit Card Fraud | SVM | **+96.71%** |
| Adult Income | LR | **+45.40%** |
| Adult Income | SVM | **+28.40%** |
| Credit Card Fraud | LR | **+11.72%** |
| IMDb Sentiment | LR | **+1.59%** |

> Positive Selector Gain in **5 of 10** evaluable conditions. DMDL filtering added accuracy in **6 of 16** conditions, exclusively on tabular flip attacks.

---

## Installation and Setup

### Requirements

```bash
pip install scikit-learn numpy pandas matplotlib joblib
```

### Google Colab (Recommended)

Both notebooks are designed to run on Google Colab Pro with High RAM runtime. No local GPU is required — all models are classical ML.

### Loading Stage 1 Results into Stage 2

Stage 2 loads all Stage 1 artefacts at startup. Upload the `stage1_saved/` folder to your Colab session or Google Drive and update the `save_dir` path in Cell 1 of the Stage 2 notebook:

```python
save_dir = '/content/drive/MyDrive/stage1_saved'
```

---

## How to Run

### Stage 1

Open `Data_science_lab_II.ipynb` and run all cells sequentially:

```
Cell 1:  Install dependencies
Cell 2:  Load and preprocess all four datasets
Cell 3:  Train clean baseline models (SVM + LR)
Cell 4:  Apply label flipping attack (ε = 0.10)
Cell 5:  Apply clean label attack (α = 0.05)
Cell 6:  Evaluate attacks — compute ASR
Cell 7:  Apply all 6 blind defenses
Cell 8:  Evaluate defenses — compute DRR
Cell 9:  Save all Stage 1 results
```

### Stage 2

Open `Data_Science_Lab_II_Stage_2.ipynb` and run all cells sequentially:

```
Cell 1:  Load Stage 1 results + start keepalive
Cell 2:  Part 7  — FSAM (Layers 1, 2, 3)
Cell 3:  Part 8  — Intelligent Selector
Cell 4:  Part 9  — DTMD poison crafting
Cell 5:  Part 10 — DMDL detection
Cell 6:  Part 11 — Adaptive defense application
Cell 7:  Part 12 — Full evaluation (Tables 1–5)
Cell 8:  Part 13 — Save all Stage 2 results
```

> **Note:** A keepalive JavaScript cell should be run before Part 9 to prevent Colab from disconnecting during the DTMD crafting step. Checkpoints are saved automatically after each dataset in Part 9 and after each Part completes.

---

## Evaluation Metrics

| Metric | Formula | Purpose |
|--------|---------|---------|
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | Overall correctness |
| **Precision** | TP / (TP + FP) | Quality of positive predictions |
| **Recall** | TP / (TP + FN) | Coverage of actual positives |
| **F1 Score** | 2 × (P × R) / (P + R) | Harmonic mean of precision and recall |
| **ROC-AUC** | Area under ROC curve | Discrimination ability (OvR weighted for GTSRB) |
| **ASR** | (ACC_clean − ACC_poison) / ACC_clean × 100% | Attack damage |
| **DRR** | (ACC_defended − ACC_poison) / (ACC_clean − ACC_poison) × 100% | Defense recovery |
| **ΔASR** | ASR_DTMD − ASR_naive | Additional damage from intelligent attack |
| **SG** | DRR_adaptive − DRR_best_blind | Additional recovery from adaptive selection |

All metrics use weighted averaging for multi-class settings (GTSRB). Conditions where attack effect < 1% are excluded from SG and DRR analysis due to near-zero denominator instability.

---

## References

1. Biggio, B., Nelson, B., & Laskov, P. (2012). Poisoning attacks against support vector machines. *ICML*.
2. Biggio, B., et al. (2013). Security evaluation of machine learning algorithms. *ECML-PKDD*.
3. Shafahi, A., et al. (2018). Poison frogs! Targeted clean-label poisoning attacks on neural networks. *NeurIPS*.
4. Koh, P.W., & Liang, P. (2017). Understanding black-box predictions via influence functions. *ICML*.
5. Steinhardt, J., Koh, P.W., & Liang, P. (2017). Certified defenses for data poisoning attacks. *NeurIPS*.
6. Paudice, A., et al. (2019). Label sanitization against label flipping poisoning attacks. *ECML-PKDD Workshop*.
7. Muñoz-González, L., et al. (2017). Towards poisoning of deep learning algorithms with back-gradient optimization. *AISec, CCS*.
8. Cretu, G., et al. (2008). Casting out demons: Sanitizing training data for anomaly sensors. *IEEE S&P*.
9. Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful. *JMLR*, 20(177).
10. Anisetti, M., et al. (2023). On the robustness of random forest against untargeted data poisoning. *IEEE Trans. Sustain. Comput.*
11. Goldblum, M., et al. (2022). Dataset security for machine learning: Data poisoning, backdoor attacks, and defenses. *ACM Comput. Surv.*
12. Cinà, A.E., et al. (2024). Machine learning security against data poisoning: Are we there yet? *IEEE Computer*.
13. Moreno, P.J., Ho, P.P., & Vasconcelos, N. (2004). A Kullback-Leibler divergence based kernel for SVM classification. *NIPS*.

---

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@misc{datapoisoning_classical_ml,
  title     = {Data Poisoning Attacks and Defenses on Classical Machine Learning Models},
  year      = {2025},
  note      = {Two-stage experimental framework evaluating SVM and Logistic Regression
               vulnerability to label flipping and clean label attacks across four datasets},
  howpublished = {\url{https://github.com/YOUR_USERNAME/YOUR_REPO}}
}
```

---

## License

This project is released for academic and research purposes. All datasets used are publicly available under their respective licenses.
