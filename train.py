"""Train, cross-validate, evaluate and serialize a handwritten-digit classifier.

Run:  python train.py

Pipeline of work (maps to assessment tasks):
  Task 1  data exploration       -> figures/sample_images.png, class_distribution.png,
                                    pixel_intensity.png, mean_digit_images.png,
                                    statistics.png + reports/statistics.json (tests)
  Task 2  stratified 80/20 split -> scaling lives *inside* sklearn Pipelines
  Task 2b scaling with/without   -> reports/scaling_comparison.csv
  Task 3  5-fold stratified CV   -> reports/cv_results.csv (+ .md), cv_comparison.png,
          Dummy / KNN / LogReg      reports/hyperparam_sensitivity.csv, logreg_weights.png
  Task 4  one-shot test eval     -> reports/test_metrics.json, classification_report.txt,
                                    confusion_matrix.png, misclassified.png,
                                    misclassified_neighbours.png (+ .csv),
                                    reports/confusion_pairs.csv
  Task 5  serialization          -> model.joblib (full Pipeline), examples/*.json
"""

from __future__ import annotations

import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # headless: write figures to disk, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from stats_checks import bootstrap_ci, compare_models, data_statistics
from digits_utils import (
    EXAMPLES_DIR,
    FIGURES_DIR,
    IMAGE_SHAPE,
    MODEL_PATH,
    N_FEATURES,
    PIXEL_MAX,
    PIXEL_MIN,
    RANDOM_STATE,
    REPORTS_DIR,
)

TEST_SIZE = 0.20
N_SPLITS = 5

# Macro-averaged metrics weight all ten digits equally. zero_division=0 keeps the
# Dummy baseline (which never predicts 9 of the 10 classes) from raising warnings.
SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


# ----------------------------------------------------------------------------
# Task 1 - data exploration
# ----------------------------------------------------------------------------
def explore(images: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict:
    """Produce EDA figures and return summary statistics."""
    n, h, w = images.shape
    print(f"images: {images.shape}  ->  X (features): {X.shape}  y: {y.shape}")
    # Each 8x8 image flattened row by row gives the 64-feature row used for training.
    assert np.array_equal(images.reshape(n, h * w), X), "flattening mismatch"
    print("Verified: X[i] == images[i].reshape(64) (row-major), feature k = pixel(row=k//8, col=k%8)")

    # --- 20 example images: two of every digit -----------------------------
    fig, axes = plt.subplots(2, 10, figsize=(13, 3.2))
    for digit in range(10):
        idx = np.flatnonzero(y == digit)[:2]
        for row, i in enumerate(idx):
            ax = axes[row, digit]
            ax.imshow(images[i], cmap="gray_r", vmin=PIXEL_MIN, vmax=PIXEL_MAX, interpolation="nearest")
            ax.set_title(f"label {y[i]}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Example images (2 per class, 8x8 pixels, 0=white .. 16=black)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sample_images.png", dpi=120)
    plt.close(fig)

    # --- class frequencies ---------------------------------------------------
    counts = pd.Series(y).value_counts().sort_index()
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    for bar, c, p in zip(bars, counts.values, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 2, f"{c}\n{p:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Digit class")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Class frequencies (n={n}); nearly balanced")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)

    # --- pixel intensity distribution ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    values, freq = np.unique(X, return_counts=True)
    bars = axes[0].bar(values, freq, color="#55A868")
    for bar, f in zip(bars, freq):
        axes[0].text(bar.get_x() + bar.get_width() / 2, f, f"{f / freq.sum() * 100:.1f}%",
                     ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_xticks(range(PIXEL_MIN, PIXEL_MAX + 1))
    axes[0].set_ylim(0, freq.max() * 1.15)
    axes[0].set_xlabel("Pixel value (integer 0..16)")
    axes[0].set_ylabel("Count over all 1797 x 64 pixels")
    axes[0].set_title("Distribution of all pixel values")
    im = axes[1].imshow(X.mean(axis=0).reshape(IMAGE_SHAPE), cmap="viridis")
    axes[1].set_title("Mean value per pixel position")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pixel_intensity.png", dpi=120)
    plt.close(fig)

    # --- class-average images (helps explain confusions later) ---------------
    fig, axes = plt.subplots(1, 10, figsize=(13, 1.8))
    for digit in range(10):
        axes[digit].imshow(X[y == digit].mean(axis=0).reshape(IMAGE_SHAPE), cmap="gray_r",
                           vmin=PIXEL_MIN, vmax=PIXEL_MAX, interpolation="nearest")
        axes[digit].set_title(str(digit))
        axes[digit].axis("off")
    fig.suptitle("Mean image per class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mean_digit_images.png", dpi=120)
    plt.close(fig)

    zero_var_pixels = [int(k) for k in np.flatnonzero(X.std(axis=0) == 0)]
    n_unique_rows = len(np.unique(X, axis=0))
    summary = {
        "n_images": int(n),
        "image_shape": list(images.shape[1:]),
        "n_features": int(X.shape[1]),
        "pixel_dtype_in_sklearn": str(X.dtype),
        "pixel_min_observed": float(X.min()),
        "pixel_max_observed": float(X.max()),
        "all_pixels_integer_valued": bool(np.all(X == np.round(X))),
        "valid_pixel_range": [PIXEL_MIN, PIXEL_MAX],
        "fraction_zero_pixels": round(float((X == 0).mean()), 4),
        "constant_zero_variance_pixels": zero_var_pixels,
        "missing_values": int(np.isnan(X).sum()),
        "exact_duplicate_images": int(n - n_unique_rows),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "class_percent": {str(k): round(float(v), 2) for k, v in pct.items()},
    }
    print("Pixel range observed:", summary["pixel_min_observed"], "to", summary["pixel_max_observed"],
          "| integer valued:", summary["all_pixels_integer_valued"])
    print("Missing values:", summary["missing_values"], "| exact duplicate images:", summary["exact_duplicate_images"])
    print("Zero-variance pixels (always 0):", zero_var_pixels)
    print("Class counts:", summary["class_counts"])
    return summary


# ----------------------------------------------------------------------------
# Task 2/3 - models (all preprocessing inside Pipelines => leakage-safe CV)
# ----------------------------------------------------------------------------
def build_models() -> dict[str, Pipeline]:
    return {
        # Always predicts the most frequent training class: the floor any real model must beat.
        "Dummy (most_frequent)": Pipeline([
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        # KNN is distance-based. MinMaxScaler maps 0..16 to 0..1 and keeps every pixel on
        # the same footing; StandardScaler was rejected because it divides near-constant
        # border pixels by a tiny std and amplifies their noise in the distance (see README).
        "KNN (k=5, MinMax)": Pipeline([
            ("scaler", MinMaxScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        # Linear model with L2 penalty; standardization speeds convergence and makes the
        # penalty treat every pixel equally. Multinomial softmax over 10 classes.
        "Logistic Regression (C=1, Std)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=5000, random_state=RANDOM_STATE)),
        ]),
    }


def cross_validate_models(models: dict[str, Pipeline], X_train, y_train, cv) -> pd.DataFrame:
    rows = []
    for name, pipe in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)  # Dummy: undefined precision
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for metric in SCORING:
            scores = res[f"test_{metric}"]
            row[f"{metric}_mean"] = scores.mean()
            row[f"{metric}_std"] = scores.std()
        row["fit_time_s_mean"] = res["fit_time"].mean()
        row["predict_time_s_mean"] = res["score_time"].mean()
        rows.append(row)
        print(f"  {name:32s} acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"macroF1={row['f1_macro_mean']:.4f}±{row['f1_macro_std']:.4f} "
              f"fit={row['fit_time_s_mean']*1000:.1f}ms predict={row['predict_time_s_mean']*1000:.1f}ms")
    return pd.DataFrame(rows)


def scaling_comparison(X_train, y_train, cv) -> pd.DataFrame:
    """Task 2: justify the scaler choice per model with/without scaling (training CV only)."""
    scalers = {"none": "passthrough", "MinMaxScaler": MinMaxScaler(), "StandardScaler": StandardScaler()}
    estimators = {
        "KNN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression (C=1)": lambda: LogisticRegression(C=1.0, max_iter=5000, random_state=RANDOM_STATE),
    }
    rows = []
    for est_name, make_est in estimators.items():
        for sc_name, scaler in scalers.items():
            pipe = Pipeline([("scaler", scaler), ("clf", make_est())])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"])
            rows.append({"model": est_name, "scaling": sc_name,
                         "accuracy_mean": res["test_accuracy"].mean(), "accuracy_std": res["test_accuracy"].std(),
                         "f1_macro_mean": res["test_f1_macro"].mean(), "f1_macro_std": res["test_f1_macro"].std(),
                         "fit_time_s_mean": res["fit_time"].mean()})
    return pd.DataFrame(rows)


def plot_logreg_weights(X_train, y_train) -> None:
    """Interpretability: each class's 64 LogReg coefficients reshaped back to 8x8."""
    pipe = build_models()["Logistic Regression (C=1, Std)"].fit(X_train, y_train)
    coef = pipe.named_steps["clf"].coef_  # shape (10, 64), in standardized-pixel units
    lim = np.abs(coef).max()
    fig, axes = plt.subplots(1, 10, figsize=(14, 1.9))
    for d in range(10):
        axes[d].imshow(coef[d].reshape(IMAGE_SHAPE), cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[d].set_title(str(d))
        axes[d].axis("off")
    fig.suptitle("Logistic Regression weights per class (red = ink here supports the class, blue = opposes)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "logreg_weights.png", dpi=120)
    plt.close(fig)


def hyperparam_sensitivity(X_train, y_train, cv) -> pd.DataFrame:
    """Small, transparent sweep (training CV only) to show the chosen settings are not cherry-picked."""
    rows = []
    for k in (1, 3, 5, 7, 9):
        pipe = Pipeline([("scaler", MinMaxScaler()), ("clf", KNeighborsClassifier(n_neighbors=k))])
        s = cross_validate(pipe, X_train, y_train, cv=cv, scoring="f1_macro")["test_score"]
        rows.append({"model": "KNN (MinMax)", "param": f"n_neighbors={k}", "f1_macro_mean": s.mean(), "f1_macro_std": s.std()})
    for C in (0.01, 0.1, 1.0, 10.0):
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(C=C, max_iter=5000, random_state=RANDOM_STATE))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            s = cross_validate(pipe, X_train, y_train, cv=cv, scoring="f1_macro")["test_score"]
        rows.append({"model": "LogReg (Std)", "param": f"C={C}", "f1_macro_mean": s.mean(), "f1_macro_std": s.std()})
    return pd.DataFrame(rows)


def plot_cv_comparison(cv_df: pd.DataFrame) -> None:
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metrics))
    width = 0.8 / len(cv_df)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (_, row) in enumerate(cv_df.iterrows()):
        ax.bar(x + i * width, [row[f"{m}_mean"] for m in metrics], width,
               yerr=[row[f"{m}_std"] for m in metrics], capsize=3, label=row["model"])
    ax.set_xticks(x + width * (len(cv_df) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (mean ± std over 5 folds)")
    ax.set_title("5-fold stratified CV on the training set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cv_comparison.png", dpi=120)
    plt.close(fig)


def explain_errors_with_neighbours(model: Pipeline, X_train, y_train, idx_train,
                                   X_test, y_test, idx_test) -> None:
    """Evidence for each KNN error: the k training images that actually cast the votes.

    For a KNN pipeline the prediction is *exactly* the majority label of these
    neighbours, so this figure shows why each image was misclassified instead of
    leaving it to guesswork. Skipped for non-KNN models.
    """
    clf = model.steps[-1][1]
    if not isinstance(clf, KNeighborsClassifier):
        print("Final model is not KNN; neighbour evidence skipped.")
        return
    y_pred = model.predict(X_test)
    wrong = np.flatnonzero(y_pred != y_test)
    if not len(wrong):
        return
    k = clf.n_neighbors
    # Apply every pipeline step except the classifier, then query the fitted index.
    X_wrong = model[:-1].transform(X_test[wrong])
    dist, nbr = clf.kneighbors(X_wrong)  # nbr indexes the training split (fit order)

    rows = []
    fig, axes = plt.subplots(len(wrong), k + 1, figsize=(1.6 * (k + 1), 1.9 * len(wrong)), squeeze=False)
    for r, i in enumerate(wrong):
        ax = axes[r, 0]
        ax.imshow(X_test[i].reshape(IMAGE_SHAPE), cmap="gray_r", vmin=PIXEL_MIN, vmax=PIXEL_MAX, interpolation="nearest")
        ax.set_title(f"TEST idx={idx_test[i]}\ntrue {y_test[i]} -> pred {y_pred[i]}", fontsize=8, color="red")
        ax.axis("off")
        for c, (j, d) in enumerate(zip(nbr[r], dist[r]), start=1):
            lab = int(y_train[j])
            ax = axes[r, c]
            ax.imshow(X_train[j].reshape(IMAGE_SHAPE), cmap="gray_r", vmin=PIXEL_MIN, vmax=PIXEL_MAX,
                      interpolation="nearest")
            colour = "green" if lab == y_test[i] else "black"
            ax.set_title(f"nbr {c}: label {lab}\nd={d:.2f} idx={idx_train[j]}", fontsize=7, color=colour)
            ax.axis("off")
            rows.append({"test_dataset_index": int(idx_test[i]), "actual": int(y_test[i]),
                         "predicted": int(y_pred[i]), "neighbour_rank": c,
                         "neighbour_dataset_index": int(idx_train[j]), "neighbour_label": lab,
                         "distance": round(float(d), 4)})
    fig.suptitle(f"Misclassified test images and their {k} nearest training neighbours "
                 "(green title = neighbour has the true label)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "misclassified_neighbours.png", dpi=110)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "misclassified_neighbours.csv", index=False)


# ----------------------------------------------------------------------------
# Task 4 - final, one-shot evaluation on the held-out test set
# ----------------------------------------------------------------------------
def evaluate_on_test(model: Pipeline, name: str, X_test, y_test, idx_test) -> dict:
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    labels = list(range(10))

    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    metrics = {
        "model": name,
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "n_misclassified": int((y_pred != y_test).sum()),
        "confusion_matrix": cm.tolist(),
    }
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    (REPORTS_DIR / "classification_report.txt").write_text(report)
    print(report)

    # --- labelled 10x10 confusion matrix ------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("Actual digit")
    ax.set_title(f"Test confusion matrix - {name}\n(n={len(y_test)}, accuracy={metrics['accuracy']:.4f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # --- every misclassified test image -------------------------------------
    wrong = np.flatnonzero(y_pred != y_test)
    records = []
    for i in wrong:
        records.append({
            "dataset_index": int(idx_test[i]),  # row in load_digits(): lets anyone reproduce the case
            "actual": int(y_test[i]),
            "predicted": int(y_pred[i]),
            "p_predicted": round(float(proba[i, y_pred[i]]), 3),
            "p_actual": round(float(proba[i, y_test[i]]), 3),
        })
    pd.DataFrame(records).to_csv(REPORTS_DIR / "misclassified.csv", index=False)

    if len(wrong):
        ncols = min(len(wrong), 6)
        nrows = int(np.ceil(len(wrong) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.1 * ncols, 2.5 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, rec, i in zip(axes.ravel(), records, wrong):
            ax.imshow(X_test[i].reshape(IMAGE_SHAPE), cmap="gray_r", vmin=PIXEL_MIN, vmax=PIXEL_MAX,
                      interpolation="nearest")
            ax.set_title(f"true {rec['actual']} -> pred {rec['predicted']}\n"
                         f"p={rec['p_predicted']:.2f}  idx={rec['dataset_index']}", fontsize=8)
        fig.suptitle(f"All {len(wrong)} misclassified test images ({name})")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "misclassified.png", dpi=120)
        plt.close(fig)

    # --- recurring confusion pairs (off-diagonal cells, largest first) ------
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [{"actual": a, "predicted": b, "count": int(off[a, b])}
             for a in labels for b in labels if off[a, b] > 0]
    pairs_df = pd.DataFrame(pairs).sort_values("count", ascending=False) if pairs else pd.DataFrame(
        columns=["actual", "predicted", "count"])
    pairs_df.to_csv(REPORTS_DIR / "confusion_pairs.csv", index=False)
    print("Confusion pairs (actual -> predicted):")
    print(pairs_df.to_string(index=False))
    return metrics


def save_examples(X_test, y_test, idx_test) -> None:
    """Write valid example inputs for predict.py / the API (real held-out test images)."""
    EXAMPLES_DIR.mkdir(exist_ok=True)
    for digit in (3, 7):
        i = int(np.flatnonzero(y_test == digit)[0])
        matrix = X_test[i].reshape(IMAGE_SHAPE).astype(int).tolist()
        path = EXAMPLES_DIR / f"digit_{digit}.json"
        path.write_text(json.dumps({"source": f"load_digits() row {int(idx_test[i])}", "label": digit,
                                    "pixels": matrix}, indent=2))
        if digit == 3:  # same image as plain CSV: 8 lines x 8 comma-separated values
            (EXAMPLES_DIR / "digit_3.csv").write_text("\n".join(",".join(map(str, r)) for r in matrix) + "\n")
    # A deliberately invalid input (7x8) to demonstrate rejection.
    bad = X_test[0].reshape(IMAGE_SHAPE).astype(int).tolist()[:7]
    (EXAMPLES_DIR / "invalid_7x8.json").write_text(json.dumps({"pixels": bad}, indent=2))


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # ---- Task 1 -------------------------------------------------------------
    print("=" * 70, "\nTask 1 - Data exploration\n" + "=" * 70)
    digits = load_digits()  # bundled with scikit-learn: no download required
    images, X, y = digits.images, digits.data, digits.target
    eda = explore(images, X, y)
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda, indent=2))
    statistics = {"data": data_statistics(X, y, plt, FIGURES_DIR)}
    d = statistics["data"]
    print(f"Class balance chi-square p={d['class_balance_chi2']['p_value']} | "
          f"ink Kruskal-Wallis p={d['total_ink_kruskal_wallis']['p_value']} | "
          f"ink outliers (IQR, per class)={d['ink_outliers_iqr_within_class']['count']}")

    # ---- Task 2 -------------------------------------------------------------
    print("=" * 70, "\nTask 2 - Stratified 80/20 split\n" + "=" * 70)
    idx = np.arange(len(y))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, idx, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"train: {X_train.shape}  test: {X_test.shape}")
    print("train class counts:", np.bincount(y_train).tolist())
    print("test  class counts:", np.bincount(y_test).tolist())
    train_rows = {row.tobytes() for row in X_train}
    overlap = sum(row.tobytes() in train_rows for row in X_test)
    print(f"Identical images shared between train and test: {overlap}")
    assert overlap == 0

    # ---- Task 3 -------------------------------------------------------------
    print("=" * 70, f"\nTask 3 - {N_SPLITS}-fold StratifiedKFold CV (training data only)\n" + "=" * 70)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    scal = scaling_comparison(X_train, y_train, cv)
    scal.to_csv(REPORTS_DIR / "scaling_comparison.csv", index=False)
    print("Scaling comparison (training CV):")
    print(scal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    models = build_models()
    cv_df = cross_validate_models(models, X_train, y_train, cv)
    cv_df.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    (REPORTS_DIR / "cv_results.md").write_text(format_cv_markdown(cv_df))
    plot_cv_comparison(cv_df)
    plot_logreg_weights(X_train, y_train)

    sens = hyperparam_sensitivity(X_train, y_train, cv)
    sens.to_csv(REPORTS_DIR / "hyperparam_sensitivity.csv", index=False)
    print("Hyperparameter sensitivity (macro F1, training CV):")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Selection rule decided in advance: highest mean CV macro-F1 (never test data).
    best_name = cv_df.sort_values("f1_macro_mean", ascending=False).iloc[0]["model"]
    print(f"Selected model (highest CV macro F1): {best_name}")

    # Is the winner significantly better than the runner-up? (training CV only)
    runner_up = cv_df.sort_values("f1_macro_mean", ascending=False).iloc[1]["model"]
    statistics["model_comparison"] = compare_models(models, best_name, runner_up, X_train, y_train, cv)
    mc = statistics["model_comparison"]
    print(f"{best_name} vs {runner_up}: corrected t-test (accuracy) p={mc['corrected_t_test_accuracy']['p_value']}, "
          f"McNemar (out-of-fold) p={mc['mcnemar_out_of_fold']['p_value']}")

    # ---- Task 4 -------------------------------------------------------------
    print("=" * 70, "\nTask 4 - Final evaluation on held-out test set (single use)\n" + "=" * 70)
    final_model = models[best_name]
    t0 = time.perf_counter()
    final_model.fit(X_train, y_train)  # refit on the full training split
    fit_seconds = time.perf_counter() - t0
    test_metrics = evaluate_on_test(final_model, best_name, X_test, y_test, idx_test)
    explain_errors_with_neighbours(final_model, X_train, y_train, idx_train, X_test, y_test, idx_test)
    test_metrics["final_fit_seconds"] = round(fit_seconds, 4)
    test_metrics["bootstrap"] = bootstrap_ci(y_test, final_model.predict(X_test))
    print(f"Bootstrap 95% CI: accuracy {test_metrics['bootstrap']['accuracy_95ci']}, "
          f"macro F1 {test_metrics['bootstrap']['f1_macro_95ci']}")
    (REPORTS_DIR / "statistics.json").write_text(json.dumps(statistics, indent=2))
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    print(f"TEST accuracy={test_metrics['accuracy']:.4f} macroP={test_metrics['precision_macro']:.4f} "
          f"macroR={test_metrics['recall_macro']:.4f} macroF1={test_metrics['f1_macro']:.4f}")

    # ---- Task 5 -------------------------------------------------------------
    print("=" * 70, "\nTask 5 - Serialization\n" + "=" * 70)
    # The *whole* Pipeline (scaler + classifier) is saved, so inference applies the
    # exact preprocessing learned on the training split.
    joblib.dump(final_model, MODEL_PATH)
    (REPORTS_DIR / "model_info.json").write_text(json.dumps({
        "model": best_name,
        "pipeline": str(final_model),
        "trained_on": "80% stratified split of sklearn.datasets.load_digits (random_state=42)",
        "input": f"{IMAGE_SHAPE[0]}x{IMAGE_SHAPE[1]} matrix, values in [{PIXEL_MIN}, {PIXEL_MAX}], "
                 f"flattened row-major to {N_FEATURES} features",
        "sklearn_version": sklearn.__version__,
    }, indent=2))
    save_examples(X_test, y_test, idx_test)
    reloaded = joblib.load(MODEL_PATH)
    assert np.array_equal(reloaded.predict(X_test), final_model.predict(X_test))
    print(f"Saved {MODEL_PATH.name}; reload check passed. Examples written to {EXAMPLES_DIR.name}/")


def format_cv_markdown(cv_df: pd.DataFrame) -> str:
    lines = ["| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Fit time (ms) | Predict time (ms) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in cv_df.iterrows():
        cells = [f"{r[f'{m}_mean']:.4f} ± {r[f'{m}_std']:.4f}" for m in SCORING]
        lines.append(f"| {r['model']} | " + " | ".join(cells) +
                     f" | {r['fit_time_s_mean']*1000:.1f} | {r['predict_time_s_mean']*1000:.1f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
