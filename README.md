# Handwritten Digit Recognition with Classical Machine Learning

**AI/ML Campus Recruitment 2026, Technical Assessment Set C**

| | |
|---|---|
| **Task** | Classify handwritten digits (0 to 9) from 8 × 8 grayscale pixel grids |
| **Final model** | `MinMaxScaler → KNeighborsClassifier(n_neighbors=5)` (scikit-learn Pipeline) |
| **Held-out test result** | Accuracy **0.9833** (95% CI 0.969 to 0.994), macro F1 **0.9830**, 6 / 360 images misclassified |
| **Runs on** | Python 3.10 or later, CPU only, about 4 s to train |

> **About the numbers.** Every number in this document is produced by `python train.py` and saved under `reports/`. They are deterministic (fixed seeds) and were reproduced exactly on Python 3.10 and Python 3.14. Only runtimes vary slightly between machines.

## Table of contents
1. [Project Overview](#1-project-overview)
2. [Dataset Description](#2-dataset-description)
3. [Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
4. [Statistical Evaluation](#4-statistical-evaluation)
5. [Data Preprocessing & Feature Engineering](#5-data-preprocessing--feature-engineering)
6. [Model Selection & Justification](#6-model-selection--justification)
7. [Methodology](#7-methodology)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Results & Model Comparison](#9-results--model-comparison)
10. [Insights & Key Findings](#10-insights--key-findings)
11. [Conclusion & Recommendations](#11-conclusion--recommendations)
12. [Installation & Usage](#12-installation--usage)
13. [Project Structure](#13-project-structure)
- [Appendix A: Special reasoning question](#appendix-a-special-reasoning-question)
- [Appendix B: Assessment checklist](#appendix-b-assessment-checklist)
- [Appendix C: References and AI-assistance disclosure](#appendix-c-references-and-ai-assistance-disclosure)

---

## 1. Project Overview

### 1.1 Problem statement
Given an 8 × 8 grayscale image of a handwritten digit, predict which digit (0 to 9) it shows. This is a **10-class supervised classification** problem.

### 1.2 Objectives
1. Explore the data and state its valid input range.
2. Build a workflow in which **no information from validation or test data leaks into training**.
3. Compare a trivial baseline with two interpretable classical models using 5-fold stratified cross-validation.
4. Evaluate the chosen model **once** on a held-out test set and explain every error.
5. Ship the full preprocessing + model pipeline as one file, with a command-line predictor (and an optional REST API) that rejects invalid input.

### 1.3 Context
Recognising handwritten digits is a classic step in document automation: postal codes, bank cheques, forms and meter readings. This project is a small, well-controlled version of that problem. The assessment values **working, understandable and defensible engineering over peak accuracy**, so every decision below is justified, and every misclassification can be reproduced with one command.

---

## 2. Dataset Description

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_digits()`, a copy of the **test split** of the UCI *Optical Recognition of Handwritten Digits* dataset (Alpaydin & Kaynak, 1998) |
| Records | **1,797** images |
| Features | **64** numerical features = 8 × 8 pixels, flattened **row-major** (feature `k` = pixel at row `k // 8`, column `k % 8`) |
| Data type | Numerical, discrete: integers **0 to 16** (stored as `float64`). There are no categorical or text features |
| Target | `digit` ∈ {0, 1, …, 9}, 10 classes, 174 to 183 images each |
| Missing values | None |
| Duplicates | None (0 identical images) |

**Why pixel values range from 0 to 16.** The original forms were scanned as 32 × 32 black-and-white bitmaps and divided into 64 non-overlapping 4 × 4 blocks. Each feature **counts the inked pixels in one block**, so it can only be a whole number from 0 (no ink) to 16 (all 16 pixels inked). The inference code therefore rejects any value outside [0, 16].

**Known limitations and biases**
* **Few writers:** this split was written by only 13 people (out of 43 in the full UCI collection), so handwriting styles are limited.
* **Old and region-specific:** forms were collected in the 1990s. Modern handwriting, pens and capture devices (phone cameras) are not represented.
* **Heavy preprocessing already applied:** digits are size-normalised, centred and downsampled to 8 × 8. Any new input must go through the same steps (see Appendix A).
* **Small:** 1,797 images, so the 360 test images give about 36 per class, and per-class metrics are uncertain (one error ≈ 2.8 points of recall).

---

## 3. Exploratory Data Analysis (EDA)

EDA was carried out on the full dataset. It is purely descriptive: no model or preprocessing parameter was chosen from it. All figures are in `figures/`, and the numbers are in `reports/eda_summary.json` and `reports/statistics.json`.

| Step | Figure | What it shows | Main finding |
|---|---|---|---|
| Example images | `sample_images.png` | 20 images, 2 of every digit | Digits are centred, upright and fill the frame. Writing styles vary (e.g. 1s with and without a foot, open and closed 4s) |
| Class balance | `class_distribution.png` | Bar chart of counts with percentages | 174 to 183 images per class (9.7% to 10.2%), so **essentially balanced** (confirmed by a χ² test, §4) |
| Pixel distribution | `pixel_intensity.png` (left) | Histogram of all 115,008 pixel values | **Two peaks:** 48.9% of pixels are 0 (background) and 9.1% are 16 (solid stroke). Values in between are stroke edges |
| Spatial layout | `pixel_intensity.png` (right), `mean_digit_images.png` | Mean value at each pixel position; average image of each class | Ink is concentrated in columns 2 to 5. Pixels 0, 32 and 39 are **always 0** (no information). Average images are recognisable digit shapes, so the classes are spatially distinct |
| Missing values / duplicates | (console + JSON) | Counts | None of either. Train and test share no identical image (checked after the split) |
| Outliers | `statistics.png` (left) | Box plot of total ink per image, by class | Only **3 images (0.17%)** are outliers by the within-class IQR rule, all of them 1s (rows 818 and 1747 are very heavy; row 1626 is very light). They are kept, because they are valid handwriting, not errors |
| Correlations | `statistics.png` (middle) | 64 × 64 pixel–pixel Pearson correlation | Neighbouring pixels are correlated (mean \|r\| = 0.41 vs 0.11 for non-neighbours), which is expected for strokes. Only 2 pairs have \|r\| > 0.8 (pixels 2↔58 with r = 0.94, and 1↔57). These link the top and bottom rows of the same column: tall digits ink both |
| Feature relevance | `statistics.png` (right) | ANOVA F-score of each pixel against the label | 56 of 64 pixels are significantly related to the digit. The most informative pixels are in the centre-left (row 4, col 1: F = 313) and the centre. The border columns are uninformative |

---

## 4. Statistical Evaluation

### 4.1 Descriptive statistics

| Statistic | Value |
|---|---|
| Pixel value, all pixels | mean 4.88, std 6.02, min 0, max 16 |
| Fraction of zero pixels | 48.9% |
| Total ink per image (sum of 64 pixels) | mean 312.6, median 313, std 34.5 |

Total ink by digit (from `reports/statistics.json`):

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean ink | 316.9 | 313.2 | 313.9 | 306.8 | 310.7 | 307.2 | 311.2 | 303.3 | **329.9** | 313.3 |
| Std | 37.7 | **45.5** | 29.7 | 32.9 | 26.8 | 29.4 | 34.0 | 29.6 | 34.2 | 35.0 |

### 4.2 Hypothesis tests and checks

| # | Question | Test | Result | Interpretation |
|---|---|---|---|---|
| 1 | Are the classes balanced? | χ² goodness-of-fit against a uniform distribution | χ² = 0.38, df = 9, **p = 1.00** | No evidence of imbalance. Accuracy is a fair headline metric, and no resampling or class weighting is needed |
| 2 | Does the amount of ink differ between digits? | Kruskal–Wallis H test (non-parametric, because ink is not normal within each class) | H = 63.2, **p = 3.2 × 10⁻¹⁰** | Yes, statistically. But the means differ by only about 27 units against a std of about 35, so total ink alone is a **weak** feature. The shape (which pixels are inked) carries the signal, which justifies using all 64 pixels |
| 3 | Which pixels relate to the label? | One-way ANOVA F-test per pixel, Bonferroni-corrected α = 0.05 / 64 | **56 of 64** pixels significant | Nearly every pixel carries information, so no feature selection is needed (§5) |
| 4 | Are features redundant? | Pearson correlation between pixel pairs | Only 2 of 1,830 pairs have \|r\| > 0.8 | Low redundancy, so dimensionality reduction is not required |
| 5 | Is KNN better than Logistic Regression? | Corrected resampled t-test and exact McNemar test | See §9.3 | — |
| 6 | How precise is the test score? | Bootstrap (2,000 resamples of the test set) | Accuracy 95% CI **[0.969, 0.994]** | See §9.2 |

---

## 5. Data Preprocessing & Feature Engineering

| Step | Decision | Reasoning |
|---|---|---|
| Cleaning | **None needed** | No missing values, no duplicates, no invalid values (everything is within 0 to 16). The 3 outliers are valid handwriting and were kept |
| Encoding | **None needed** | All features are numeric. The target is already an integer 0 to 9 |
| Feature representation | **Raw 64 flattened pixels** (row-major) | This is the representation the assessment requires. The ANOVA and correlation checks show the pixels are informative and not redundant |
| Feature selection | **None** (the 3 constant pixels are kept) | They are always 0, so they add nothing to KNN distances and get zero weight in Logistic Regression. Dropping them would break the "exactly 8 × 8 input" contract for no gain |
| Feature engineering | **None** | It's not needed at this accuracy. Hand-made features (e.g. loop counts) would reduce transparency. Listed as future work |
| Scaling | **KNN: MinMaxScaler. Logistic Regression: StandardScaler** | Chosen from the comparison below, using training-data CV only |
| Leakage control | **Every fitted step lives inside a scikit-learn `Pipeline`** | During CV the scaler is refitted on each training fold. The saved `model.joblib` carries the scaler, so inference uses exactly the training-time preprocessing |

**Scaling comparison (5-fold CV on the training set, macro F1, `reports/scaling_comparison.csv`)**

| Model | No scaling | MinMaxScaler | StandardScaler |
|---|---|---|---|
| KNN (k = 5) | 0.9875 ± 0.0074 | 0.9867 ± 0.0074 | 0.9756 ± 0.0098 |
| Logistic Regression (C = 1) | 0.9630 ± 0.0078 | 0.9638 ± 0.0088 | **0.9679 ± 0.0073** |

* **KNN:** all pixels already share a unit (ink count), so "none" and MinMax are equivalent (a difference of 0.0008, about a tenth of a standard deviation). MinMax was kept because it bounds every feature to [0, 1] without changing the geometry. **StandardScaler hurts KNN by 1.1 points:** it divides rarely-inked border pixels by a tiny standard deviation, which magnifies their noise in the distance.
* **Logistic Regression:** StandardScaler gives the best score, fits about 4× faster than unscaled data (16 ms vs 62 ms) and makes the L2 penalty treat all pixels equally.

---

## 6. Model Selection & Justification

| Candidate | Why it was included | Assumptions / suitability | Interpretability | Complexity |
|---|---|---|---|---|
| **DummyClassifier** (`most_frequent`) | A lower bound: any useful model must clearly beat it | None. Ignores the input | Trivial | O(1) |
| **K-Nearest Neighbours** | Similar-looking digits should have similar pixel vectors. Works well with low dimensionality (64), many examples per class and centred images | Assumes Euclidean distance on pixels reflects visual similarity. No training phase | **Case-based:** each prediction is explained exactly by its 5 nearest training images | Training: just stores the data. Prediction: compares with all 1,437 stored images |
| **Logistic Regression** (multinomial, L2) | A strong, standard linear baseline with smooth probabilities | Assumes classes are (roughly) linearly separable in pixel space | **Global:** one 8 × 8 weight map per digit shows where ink helps or hurts | 650 parameters. Prediction is one matrix product |

**Selection criterion (fixed before seeing any test data):** the highest **mean 5-fold CV macro F1** on the training set. Accuracy and runtime were reported as secondary information. The test set played no part in the choice.

**Why not deep learning (CNN)?** The assessment asks for these three models. With 1,437 training images of 8 × 8 pixels, classical models already reach about 98.7%, train in milliseconds and are easier to explain.

---

## 7. Methodology

| Item | Setting |
|---|---|
| Train/test split | `train_test_split(test_size=0.20, stratify=y, random_state=42)` → **1,437 train / 360 test** (35 to 37 per class) |
| Test-set policy | Used **once**, for the final model only, after selection |
| Cross-validation | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set only. Each fold has about 1,150 training and 287 validation images |
| Hyperparameter tuning | A small, transparent grid evaluated with the same CV: KNN `n_neighbors` ∈ {1, 3, 5, 7, 9}, LogReg `C` ∈ {0.01, 0.1, 1, 10} (`reports/hyperparam_sensitivity.csv`) |
| Final fit | The selected pipeline is refit on all 1,437 training images |
| Reproducibility | Fixed seeds (`random_state=42` everywhere, including the bootstrap). The dataset ships with scikit-learn, so nothing is downloaded. Library versions are listed in `requirements.txt` (ranges) and `requirements-lock.txt` (exact). The code was run on Python 3.10 and 3.14 with identical results. `train.py` reloads `model.joblib` and checks that its predictions match |

**Hyperparameter sensitivity (CV macro F1)**

| KNN `n_neighbors` | 1 | 3 | **5 (chosen)** | 7 | 9 |
|---|---|---|---|---|---|
| Macro F1 | 0.9854 | 0.9874 | **0.9867** | 0.9811 | 0.9783 |

| LogReg `C` | 0.01 | 0.1 | **1 (chosen)** | 10 |
|---|---|---|---|---|
| Macro F1 | 0.9436 | 0.9631 | **0.9679** | 0.9666 |

`k = 3` and `k = 5` are within noise of each other (difference 0.0007, std about 0.006). `k = 5` was kept: it is the library default, averages more neighbours (more robust), and gives finer probabilities (steps of 0.2 instead of 0.33).

---

## 8. Evaluation Metrics

| Metric | Definition | Why it is used here | How to read it |
|---|---|---|---|
| **Accuracy** | Correct predictions / all predictions | The classes are balanced (χ² p = 1.0), so accuracy is a fair summary | 0.98 = 98 of 100 digits right. Compare with the 0.10 baseline |
| **Macro precision** | Mean over the 10 digits of TP / (TP + FP) | Every digit counts equally | "When the model says 8, how often is it really an 8?", averaged over digits |
| **Macro recall** | Mean over the 10 digits of TP / (TP + FN) | Shows whether a particular digit is often missed | "Of all real 8s, how many were found?", averaged over digits |
| **Macro F1** | Mean over the 10 digits of the harmonic mean of precision and recall | **Primary selection metric:** it penalises a model that does badly on any one digit, even if overall accuracy is high | 1.0 = perfect for every digit |
| **Confusion matrix** (10 × 10) | Counts of actual (rows) vs predicted (columns) | Shows *which* digits are confused, which feeds the error analysis | Off-diagonal cells are errors |
| **Fit / predict time** | Mean seconds per CV fold | Practical cost of training and serving | Lower is better. It depends on the machine |
| **Confidence intervals and p-values** | Bootstrap CI; corrected t-test; McNemar | Separates real differences from noise in a small test set | A CI shows the plausible range; p < 0.05 means the difference is unlikely to be noise |

Weighted averages are not reported as headline numbers: with balanced classes they are almost identical to macro averages.

---

## 9. Results & Model Comparison

### 9.1 Cross-validation (training data only, 5 folds, mean ± std)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Fit (ms) | Predict (ms) |
|---|---|---|---|---|---|---|
| Dummy (most_frequent) | 0.1009 ± 0.0002 | 0.0101 ± 0.0000 | 0.1000 ± 0.0000 | 0.0183 ± 0.0000 | 0.6 | 4.4 |
| **🏆 KNN (k=5, MinMax)** | **0.9868 ± 0.0074** | **0.9873 ± 0.0071** | **0.9867 ± 0.0074** | **0.9867 ± 0.0074** | 1.3 | 19.5 |
| Logistic Regression (C=1, Std) | 0.9680 ± 0.0074 | 0.9691 ± 0.0071 | 0.9680 ± 0.0074 | 0.9679 ± 0.0073 | 16.0 | 4.8 |

(`reports/cv_results.csv`, `figures/cv_comparison.png`. Runtimes are per fold and vary by machine; scores do not.)

### 9.2 Final evaluation on the held-out test set (KNN, run once)

| Metric (n = 360) | Value | 95% bootstrap CI |
|---|---|---|
| Accuracy | **0.9833** | [0.9694, 0.9944] |
| Macro precision | **0.9834** | – |
| Macro recall | **0.9831** | – |
| Macro F1 | **0.9830** | [0.9672, 0.9946] |
| Misclassified | **6 / 360** | – |

The test result is inside the CV range (0.987 ± 0.007), so the cross-validation estimate held up on unseen data. Per class: digits 0, 2, 3 and 5 are perfect, and **8 is the weakest (recall 0.914, F1 0.928)** (`reports/classification_report.txt`).

![Confusion matrix](figures/confusion_matrix.png)

Errors in the matrix: 8→1 (2), 8→7 (1), 6→8 (1), 9→4 (1), 9→8 (1).

### 9.3 Is KNN significantly better than Logistic Regression?

This was tested on the **training set only**, so the test set stays untouched (`reports/statistics.json`).

| Test | What it compares | Result |
|---|---|---|
| Corrected resampled t-test (Nadeau & Bengio, 2003) | The 5 paired fold accuracies. The correction accounts for overlapping training sets, which make an ordinary t-test over-confident | Mean difference **+1.88 points**, t = 2.72, df = 4, **p = 0.053** |
| Exact McNemar test | Out-of-fold predictions for all 1,437 training images (each predicted by a model that never saw it) | KNN right / LogReg wrong: **32**; the reverse: **5**; **p = 7.4 × 10⁻⁶** |

**Interpretation:** On the same images, KNN fixes 32 of Logistic Regression's errors and introduces only 5 new ones, which is a highly significant difference (McNemar). The stricter fold-level test is borderline (p = 0.053). It has only 4 degrees of freedom and deliberately inflates the variance, so it cannot quite reach p < 0.05. Overall, KNN is consistently better on this data, but the exact size of the advantage (about 2 points) is uncertain.

---

## 10. Insights & Key Findings

### 10.1 Error analysis: every misclassified test image, with evidence
KNN's prediction is exactly the majority label of the 5 nearest training images. So instead of guessing why an error happened, `train.py` plots the 5 neighbours that voted (`figures/misclassified_neighbours.png`).

![Misclassified images and their neighbours](figures/misclassified_neighbours.png)

| Test row | Actual → predicted | 5 nearest neighbours' labels (closest first) | Vote (true : predicted) | Explanation |
|---|---|---|---|---|
| 1553 | 8 → 1 | 1, 1, 1, 1, 1 | 0 : 5 | A very narrow 8 whose loops collapse into one dark vertical band. Many 1s in this dataset have a top flag and a foot, which match that silhouette |
| 129 | 8 → 1 | 1, 1, **8**, 1, 1 | 1 : 4 | The same failure: a tall, thin 8 with unresolved loops |
| 1100 | 9 → 8 | 8, 8, 8, **9**, **9** | 2 : 3 | The 9's tail curls back left and partly closes a lower loop |
| 69 | 9 → 4 | 4, 4, 7, **9**, 4 | 1 : 3 | A flat-topped 9 with a straight tail: the classic 4/9 ambiguity |
| 492 | 6 → 8 | **6**, 8, **6**, 8, 8 | 2 : 3 | **The closest image is a 6**, but the 6's curled top looks like a second loop |
| 1666 | 8 → 7 | **8**, **8**, 7, 7, 7 | 2 : 3 | **The two closest images are 8s**, but the open top and diagonal stroke match three 7s |

Every case can be reproduced with `python predict.py --dataset-index <row>`.

### 10.2 Key findings
1. **8 is the hardest digit (3 of 6 errors).** It has the most ink (mean 329.9) and overlaps the strokes of 1, 6, 7 and 9.
2. **Most confusions depend on whether a loop is closed** (6/8/9, 4/9). At 8 × 8, one or two pixel blocks decide this, and pixel-distance models have no concept of loops.
3. **Four of the six errors are genuine look-alikes** (all or most neighbours disagree with the true label). **Two are narrow 3–2 votes** where the closest image was correct. `k = 1` would have fixed those two, but it scored lower in CV, and changing `k` now would mean tuning on the test set.
4. **Low confidence flags errors.** 4 of the 6 errors had confidence ≤ 0.6. Sending such predictions to a human would flag 9 of 360 images (2.5%) and catch 4 of the 6 errors. (This is descriptive only; a production threshold must be tuned on validation data.)
5. **The data is clean and balanced** (no missing values, no duplicates, χ² p = 1.0, 0.17% outliers), so no cleaning or rebalancing was needed.

### 10.3 Explainability
* **Logistic Regression coefficients** (`figures/logreg_weights.png`): each digit's 64 weights, drawn as an 8 × 8 map, show where ink supports (red) or argues against (blue) that digit. For example, digit 1 rewards ink in the centre column, and digit 9 penalises ink in the lower left, where a 9 has none.
* **ANOVA F-score map** (`figures/statistics.png`): a model-independent view of which pixel positions separate the digits (centre and centre-left).
* **KNN neighbour evidence** (§10.1): an exact, per-prediction explanation.
* **SHAP/LIME were not used.** For KNN, the neighbour list *is* the full explanation of a prediction, and for Logistic Regression the coefficients are directly readable. Approximate explainers would add complexity without adding insight here.

### 10.4 Limitations
* The model **only works on preprocessed 8 × 8 ink-count grids.** It has no shift, scale or rotation invariance (Appendix A).
* **No "not a digit" option:** any valid 8 × 8 matrix, even noise, gets a digit prediction.
* **KNN probabilities are vote fractions** (0, 0.2, …, 1.0), not calibrated probabilities.
* **KNN prediction cost grows** with the training set size, and the model file stores the training data (about 0.7 MB here).
* **Small, old, few-writer dataset.** The test set has about 36 images per class, so per-class metrics have wide uncertainty.
* **No production monitoring:** there is no drift detection, logging or retraining loop.

---

## 11. Conclusion & Recommendations

**Verdict:** A scaled 5-nearest-neighbour classifier is the best of the required models. It reaches **98.3% test accuracy (95% CI 96.9% to 99.4%)** and a macro F1 of 0.983, against 10% for the baseline. It beats Logistic Regression with strong paired evidence (McNemar p < 10⁻⁵). Its errors are few, concentrated on 8s and loop-shaped digits, and fully explainable from the voting neighbours.

**Deployment considerations**
* Ship `model.joblib` (preprocessing included) behind the validated `predict.py` or the `app.py` API. Both reject anything that is not an 8 × 8 matrix with values from 0 to 16.
* Load the model with the same scikit-learn version that saved it (`requirements-lock.txt`), or retrain (about 4 s).
* Route **low-confidence predictions (e.g. ≤ 0.6) to human review**, with the threshold tuned on validation data.
* Real-world images (scans or photos) need a preprocessing front end that reproduces the dataset's format (Appendix A).
* If latency or memory matter more than about 2 points of accuracy, **Logistic Regression** is the compact, fast alternative: 650 parameters and roughly 4× faster prediction.

**Future work**
1. A small CNN with data augmentation (shifts, rotations, thickness changes) to gain shift invariance, trained on a larger dataset such as MNIST or EMNIST.
2. Distance-weighted KNN, or features that capture loops and strokes (e.g. HOG), to target the 6/8/9 and 4/9 confusions.
3. Calibrated probabilities (e.g. calibrated Logistic Regression or an SVM) and an explicit "reject / not a digit" option.
4. An image-to-8 × 8 preprocessing module with tests, plus monitoring of input drift in production.

---

## 12. Installation & Usage

### 12.1 Requirements
* **Python 3.10 or later**, CPU only, about 300 MB RAM. Training takes about 4 s.
* Tested on Linux with:

  | Python | numpy | scipy | pandas | scikit-learn | matplotlib |
  |---|---|---|---|---|---|
  | 3.10.22 | 2.2.6 | 1.15.3 | 2.3.3 | 1.7.2 | 3.10.9 |
  | 3.14.9 (built the committed `model.joblib`) | 2.5.5 | 1.18.1 | 3.1.2 | 1.9.1 | 3.11.2 |

  Both give identical metrics. Windows and macOS should work (portable libraries, no absolute paths) but were not tested.

### 12.2 Setup
```bash
git clone <repository-url> Handwritten-Digitsx
cd Handwritten-Digitsx
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # any Python >= 3.10
# or, on Python >= 3.12, the exact versions that built model.joblib:
# pip install -r requirements-lock.txt
```

### 12.3 Reproduce all results
```bash
python train.py      # about 4 s: rewrites figures/, reports/, examples/ and model.joblib
```
If your scikit-learn version differs from the one that saved `model.joblib`, scikit-learn prints an `InconsistentVersionWarning` when loading it. Running `python train.py` once rebuilds an equivalent model for your environment.

### 12.4 Make a prediction
```bash
python predict.py --input examples/digit_3.json          # JSON: {"pixels": [[...8 values...], ...8 rows...]}
python predict.py --input examples/digit_3.csv --json    # CSV: 8 lines x 8 values; JSON output
python predict.py --pixels "[[0,0,9,16,16,7,0,0], ...8 rows of 8 values...]"
cat examples/digit_7.json | python predict.py --input -  # read from stdin
python predict.py --dataset-index 1553                   # re-run a dataset row (e.g. a test error)
```
Example output:
```
Predicted digit: 3  (confidence 1.00)
Class probabilities:
  0: 0.0000
  ...
  3: 1.0000  ########################################
```

**Input validation:** the input must be exactly 8 × 8, every value numeric (booleans and strings are rejected), finite and within [0, 16]. Anything else, including a flat list of 64 values, an empty input, a missing file or a missing model, gets a clear message and a non-zero exit status: **2** = invalid input, **3** = model missing or unloadable.
```bash
python predict.py --input examples/invalid_7x8.json
# Invalid input: Invalid dimensions (7, 8): expected exactly 8 rows x 8 columns (64 values).
```

### 12.5 Optional REST API (bonus)
```bash
uvicorn app:app --host 127.0.0.1 --port 8000         # interactive docs at http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/digit_3.json
curl http://127.0.0.1:8000/health
```
The API uses the **same validation as `predict.py`**: strict JSON numbers only (`"5"` and `true` are rejected), then the shared 8 × 8 / [0, 16] check. It returns **422** for invalid input and **503** if the model file is missing, and it does not crash. It was tested both in-process (FastAPI `TestClient`) and as a live `uvicorn` server with `curl`.

---

## 13. Project Structure

```
Handwritten-Digitsx/
├── README.md                 # this document
├── train.py                  # end-to-end pipeline: EDA → split → scaling comparison → CV → test → save
├── stats_checks.py           # statistical tests: χ², Kruskal-Wallis, ANOVA F, correlation,
│                             #   corrected t-test, McNemar, bootstrap CIs
├── digits_utils.py           # shared constants and input validation (used by predict.py and app.py)
├── predict.py                # command-line prediction for ONE 8x8 matrix
├── app.py                    # optional FastAPI service: POST /predict, GET /health
├── model.joblib              # the whole fitted Pipeline (MinMaxScaler + KNN)
├── requirements.txt          # compatible version ranges (Python >= 3.10)
├── requirements-lock.txt     # exact versions that built model.joblib (Python >= 3.12)
├── examples/                 # inputs for predict.py and the API
│   ├── digit_3.json          #   valid: real held-out test image (label 3), JSON
│   ├── digit_3.csv           #   valid: the same image as 8 lines of 8 values
│   ├── digit_7.json          #   valid: label 7
│   └── invalid_7x8.json      #   invalid on purpose (7 rows): shows that bad input is rejected
├── figures/                  # all plots referenced in this README
│   ├── sample_images.png             # 20 example digits, 2 per class
│   ├── class_distribution.png        # class counts and percentages
│   ├── pixel_intensity.png           # pixel-value histogram; mean value per position
│   ├── mean_digit_images.png         # average image of each digit
│   ├── statistics.png                # ink box plot; correlation matrix; ANOVA F map
│   ├── cv_comparison.png             # CV metrics per model (mean ± std)
│   ├── logreg_weights.png            # LogReg coefficients as 8x8 maps
│   ├── confusion_matrix.png          # labelled 10x10 test confusion matrix
│   ├── misclassified.png             # every misclassified test image
│   └── misclassified_neighbours.png  # each error with its 5 voting neighbours
└── reports/                  # machine-readable results
    ├── eda_summary.json              # data checks: range, missing values, duplicates, class counts
    ├── statistics.json               # all hypothesis tests and descriptive statistics
    ├── scaling_comparison.csv        # with vs. without scaling
    ├── hyperparam_sensitivity.csv    # k and C sweeps
    ├── cv_results.csv / cv_results.md  # model comparison table
    ├── test_metrics.json             # final test metrics, confusion matrix, bootstrap CIs
    ├── classification_report.txt     # per-class precision / recall / F1
    ├── confusion_pairs.csv           # off-diagonal confusion counts
    ├── misclassified.csv             # each test error with probabilities
    ├── misclassified_neighbours.csv  # the 5 voting neighbours of each error
    ├── model_info.json               # pipeline description, input format, sklearn version
    └── train_log.txt                 # console output of the last training run
```

---

## Appendix A: Special reasoning question

> *Explain why a random phone-camera photo of a handwritten digit is not directly compatible with this trained 8 × 8 input format.*

The model learned one specific, heavily preprocessed representation. A raw photo differs from it in almost every respect, so passing one in directly would ask the model to predict on data unlike anything it was trained on:

1. **Resolution and shape.** A photo has millions of RGB values (e.g. 3000 × 4000 × 3), while the model expects **exactly 64 numbers**. Shrinking the whole photo to 8 × 8 would mostly keep background, and the digit would vanish.
2. **Meaning and range of values.** Training features are **ink counts from 0 to 16** (0 = background). Photo pixels are 0 to 255 brightness values with **dark ink on light paper** (the reverse polarity), and they shift with lighting, exposure, white balance and shadows.
3. **Background and noise.** Paper texture, ruled lines, shadows, other marks, blur and JPEG artefacts would all count as "ink". The training images have clean, empty backgrounds (49% of pixels are exactly 0).
4. **Localisation and centring.** A photo may contain several digits or other objects. Each digit must be found, cropped and **centred and size-normalised** like the training data, whose ink sits in columns 2 to 5. Pixel-based models have **no shift invariance**: moving a digit by one pixel changes most of its 64 features.
5. **Aspect ratio and size.** The digit must be scaled into the box consistently, keeping its proportions (pad, don't stretch). Otherwise a 1 becomes a bar and an 8 a blob.
6. **Stroke thickness and rotation.** Marker versus pen width, camera tilt and perspective all change the ink count per block and the orientation. The training digits are scanned form entries and nearly upright.
7. **Distribution shift.** Even after all of this, the writers, pens and capture process differ from 1990s scanned forms (13 writers). Accuracy on photos would be lower than the 98% measured here and must be re-measured on labelled photos.

**What would be needed:** grayscale → denoise and threshold (e.g. Otsu) → invert so ink is high → find the digit (bounding box or connected component) → crop, pad to a square, centre by centre of mass → downsample with area averaging to 32 × 32 and count ink per 4 × 4 block (or resize to 8 × 8) → rescale to 0 to 16 → validate with `predict.py`. For real camera input, a CNN trained with augmentation is the more robust long-term solution.

---

## Appendix B: Assessment checklist

| Task (marks) | Requirement | Where |
|---|---|---|
| 1. EDA (15) | 8 × 8 → 64 features explained; ≥ 10 example images covering all classes; class frequencies; pixel distribution; valid range stated | §2, §3, §4; `sample_images.png`, `class_distribution.png`, `pixel_intensity.png` |
| 2. Preprocessing (10) | Stratified 80/20 split with `random_state=42`; 64 flattened features; scaling compared and kept inside the Pipeline | §5, §7 |
| 3. Model development (15) | Dummy, KNN, LogReg; 5-fold StratifiedKFold (shuffle, seed 42); CV results, runtime, interpretability compared | §6, §7, §9.1, §9.3 |
| 4. Evaluation (15) | Accuracy, macro P/R/F1; labelled 10 × 10 confusion matrix; ≥ 5 misclassified images; confusion patterns with explanations | §9.2, §10.1, §10.2; `confusion_matrix.png`, `misclassified*.png` |
| 5. Inference (10) | Full pipeline saved with joblib; `predict.py` takes an 8 × 8 matrix, reshapes to 64, returns digit and probabilities, rejects invalid input | §12.4; `model.joblib`, `predict.py` |
| 6. Documentation (5) | System requirements, installation, exact commands, dataset source, CV and test results, decisions, limitations | §2, §5–§12 |
| Special question | Phone photo vs 8 × 8 format | Appendix A |
| Bonus (+5) | FastAPI `/predict` with validation | §12.5; `app.py` |

---

## Appendix C: References and AI-assistance disclosure

* Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C50P49>
* scikit-learn: `load_digits` documentation, <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html>; Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12, 2825–2830.
* Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52, 239–281. (Corrected resampled t-test.)
* McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12, 153–157.
* SciPy (statistical tests) <https://scipy.org/>; FastAPI <https://fastapi.tiangolo.com/>.
* No external code was copied.

**AI assistance:** this project was developed with substantial help from an AI coding assistant (Claude, Anthropic), which drafted the code structure, validation logic, statistical checks and documentation. All results, figures and conclusions come from running the code in this repository, and the submitter has reviewed them and can explain them.
