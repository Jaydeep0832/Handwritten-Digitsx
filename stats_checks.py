"""Statistical checks used by train.py (README section 4 and 9).

Everything here is descriptive or comparative; none of it feeds back into model
fitting, so it cannot leak test information into training decisions.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict, cross_validate

from digits_utils import IMAGE_SHAPE, RANDOM_STATE


# ----------------------------------------------------------------------------
# Data-level statistics (EDA / statistical evaluation)
# ----------------------------------------------------------------------------
def data_statistics(X: np.ndarray, y: np.ndarray, plt, figures_dir) -> dict:
    n_classes = len(np.unique(y))
    counts = np.bincount(y)

    # 1. Class balance: chi-square goodness-of-fit against a uniform distribution.
    chi2, chi2_p = stats.chisquare(counts)

    # 2. "Total ink" per image (sum of the 64 pixels): descriptive stats per class.
    ink = X.sum(axis=1)
    ink_df = pd.DataFrame({"digit": y, "ink": ink})
    ink_by_class = ink_df.groupby("digit")["ink"].agg(["mean", "median", "std", "min", "max"]).round(1)

    # Kruskal-Wallis: does total ink differ between digits? (non-parametric; ink is not normal per class)
    kw_h, kw_p = stats.kruskal(*[ink[y == d] for d in range(n_classes)])

    # 3. Outliers: Tukey IQR rule on total ink, applied within each class.
    outlier_rows = []
    for d in range(n_classes):
        v = ink[y == d]
        q1, q3 = np.percentile(v, [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        idx = np.flatnonzero((y == d) & ((ink < lo) | (ink > hi)))
        outlier_rows.extend(int(i) for i in idx)

    # 4. Pixel-pixel correlation (constant pixels excluded: correlation undefined).
    varying = np.flatnonzero(X.std(axis=0) > 0)
    corr = np.corrcoef(X[:, varying], rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    pair_r = corr[iu]
    a, b = varying[iu[0]], varying[iu[1]]
    horiz_adjacent = (a // 8 == b // 8) & (np.abs(a - b) == 1)
    vert_adjacent = (np.abs(a - b) == 8)
    adjacent = horiz_adjacent | vert_adjacent
    top = np.argsort(-np.abs(pair_r))[:5]

    # 5. Univariate pixel relevance: ANOVA F-test of each pixel against the digit label.
    with warnings.catch_warnings():  # the 3 constant pixels give NaN; handled just below
        warnings.simplefilter("ignore")
        f_scores, f_p = f_classif(X, y)
    f_map = np.nan_to_num(f_scores, nan=0.0).reshape(IMAGE_SHAPE)
    n_sig = int(np.sum(np.nan_to_num(f_p, nan=1.0) < 0.05 / X.shape[1]))  # Bonferroni

    # ---- figures -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].boxplot([ink[y == d] for d in range(n_classes)], tick_labels=[str(d) for d in range(n_classes)])
    axes[0].set_xlabel("Digit")
    axes[0].set_ylabel("Total ink (sum of 64 pixels)")
    axes[0].set_title(f"Total ink per class (Kruskal-Wallis p={kw_p:.1e})")

    full_corr = np.full((X.shape[1], X.shape[1]), np.nan)
    full_corr[np.ix_(varying, varying)] = corr
    im = axes[1].imshow(full_corr, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_title("Pixel-pixel Pearson correlation (64 x 64)")
    axes[1].set_xlabel("Pixel index (row-major)")
    axes[1].set_ylabel("Pixel index")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    im = axes[2].imshow(f_map, cmap="magma")
    axes[2].set_title("ANOVA F-score per pixel vs. digit label")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(figures_dir / "statistics.png", dpi=120)
    plt.close(fig)

    return {
        "class_balance_chi2": {"statistic": round(float(chi2), 3), "p_value": round(float(chi2_p), 4),
                               "df": n_classes - 1},
        "total_ink_by_class": ink_by_class.reset_index().to_dict(orient="records"),
        "total_ink_overall": {"mean": round(float(ink.mean()), 1), "median": float(np.median(ink)),
                              "std": round(float(ink.std()), 1)},
        "total_ink_kruskal_wallis": {"H": round(float(kw_h), 1), "p_value": float(f"{kw_p:.3g}")},
        "ink_outliers_iqr_within_class": {"count": len(outlier_rows),
                                          "percent": round(100 * len(outlier_rows) / len(y), 2),
                                          "dataset_rows": outlier_rows},
        "pixel_mean_overall": round(float(X.mean()), 3),
        "pixel_std_overall": round(float(X.std()), 3),
        "pixel_correlation": {
            "n_varying_pixels": int(len(varying)),
            "mean_abs_r_adjacent_pixels": round(float(np.abs(pair_r[adjacent]).mean()), 3),
            "mean_abs_r_non_adjacent_pixels": round(float(np.abs(pair_r[~adjacent]).mean()), 3),
            "pairs_abs_r_over_0.8": int((np.abs(pair_r) > 0.8).sum()),
            "top_pairs": [{"pixel_a": int(a[t]), "pixel_b": int(b[t]), "r": round(float(pair_r[t]), 3)}
                          for t in top],
        },
        "anova_f": {
            "pixels_significant_bonferroni_0.05": n_sig,
            "top_pixels": [{"pixel": int(k), "row": int(k // 8), "col": int(k % 8),
                            "F": round(float(f_scores[k]), 1)}
                           for k in np.argsort(-np.nan_to_num(f_scores, nan=-1))[:5]],
        },
    }


# ----------------------------------------------------------------------------
# Model-comparison significance (training data only)
# ----------------------------------------------------------------------------
def corrected_resampled_ttest(scores_a, scores_b, n_train: int, n_val: int) -> dict:
    """Nadeau & Bengio (2003) corrected paired t-test for k-fold CV scores.

    A plain paired t-test is over-confident with CV because the training sets of
    different folds overlap; the (1/k + n_val/n_train) factor inflates the variance.
    """
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_val / n_train) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return {"mean_diff": round(float(d.mean()), 4), "t": round(float(t), 3), "df": k - 1, "p_value": round(float(p), 4)}


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on paired predictions (only discordant pairs matter)."""
    a_right, b_right = pred_a == y, pred_b == y
    n01 = int(np.sum(a_right & ~b_right))   # A right, B wrong
    n10 = int(np.sum(~a_right & b_right))   # A wrong, B right
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": float(f"{p:.3g}")}


def compare_models(models: dict, name_a: str, name_b: str, X_train, y_train, cv) -> dict:
    n_val = len(y_train) // cv.get_n_splits()
    n_tr = len(y_train) - n_val
    out = {}
    for metric in ("accuracy", "f1_macro"):
        sa = cross_validate(models[name_a], X_train, y_train, cv=cv, scoring=metric)["test_score"]
        sb = cross_validate(models[name_b], X_train, y_train, cv=cv, scoring=metric)["test_score"]
        out[f"corrected_t_test_{metric}"] = corrected_resampled_ttest(sa, sb, n_tr, n_val)
    # Out-of-fold predictions: every training image predicted once by a model that never saw it.
    pa = cross_val_predict(models[name_a], X_train, y_train, cv=cv)
    pb = cross_val_predict(models[name_b], X_train, y_train, cv=cv)
    out["mcnemar_out_of_fold"] = mcnemar_exact(y_train, pa, pb)
    out["out_of_fold_accuracy"] = {name_a: round(float(accuracy_score(y_train, pa)), 4),
                                   name_b: round(float(accuracy_score(y_train, pb)), 4)}
    out["models"] = [name_a, name_b]
    return out


def bootstrap_ci(y_true, y_pred, n_boot: int = 2000, seed: int = RANDOM_STATE) -> dict:
    """95% percentile bootstrap intervals for test accuracy and macro F1 (resampling test images)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc, f1 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        acc.append(accuracy_score(y_true[i], y_pred[i]))
        f1.append(f1_score(y_true[i], y_pred[i], average="macro", zero_division=0))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
    return {"n_bootstrap": n_boot, "accuracy_95ci": q(acc), "f1_macro_95ci": q(f1)}
