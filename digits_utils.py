"""Shared helpers for the handwritten-digit project.

Used by train.py, predict.py and app.py so that input validation and
file locations are defined in exactly one place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# --- Project-relative locations (no absolute paths) -------------------------
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
FIGURES_DIR = PROJECT_DIR / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"
EXAMPLES_DIR = PROJECT_DIR / "examples"

# --- Data contract of sklearn.datasets.load_digits ---------------------------
IMAGE_SHAPE = (8, 8)          # each image is an 8 x 8 grid
N_FEATURES = 64               # flattened row-major: feature k = pixel (k // 8, k % 8)
PIXEL_MIN, PIXEL_MAX = 0, 16  # each pixel counts "on" bits in a 4x4 block -> 0..16

RANDOM_STATE = 42


class InputValidationError(ValueError):
    """Raised when a pixel matrix does not match the training input format."""


def validate_pixels(pixels: Any) -> np.ndarray:
    """Validate an 8x8 pixel matrix and return it as a (1, 64) float array.

    Rules (all mirror the training data, see README "Input format"):
      * must be a 2-D matrix of exactly 8 rows x 8 columns;
      * every value must be a finite real number (no bools, strings, NaN, inf);
      * every value must lie in the closed range [0, 16].
    """
    if pixels is None:
        raise InputValidationError("No input provided: expected an 8x8 matrix of pixel values.")
    if isinstance(pixels, (str, bytes)):
        raise InputValidationError("Input must be an 8x8 matrix of numbers, not a string.")

    try:
        arr = np.asarray(pixels, dtype=object)
    except Exception as exc:  # ragged nested lists on some numpy versions
        raise InputValidationError(f"Input could not be read as a matrix: {exc}") from exc

    if arr.ndim != 2 or arr.shape != IMAGE_SHAPE:
        raise InputValidationError(
            f"Invalid dimensions {arr.shape if arr.ndim else '()'}: expected exactly "
            f"{IMAGE_SHAPE[0]} rows x {IMAGE_SHAPE[1]} columns (64 values)."
        )

    # Reject bools explicitly: numpy would silently treat True as 1.
    for value in arr.ravel():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise InputValidationError(f"Non-numeric value {value!r}: every pixel must be a number.")

    values = arr.astype(float)
    if not np.all(np.isfinite(values)):
        raise InputValidationError("Pixel values must be finite numbers (no NaN or infinity).")
    if values.min() < PIXEL_MIN or values.max() > PIXEL_MAX:
        raise InputValidationError(
            f"Pixel values must be in [{PIXEL_MIN}, {PIXEL_MAX}]; got min={values.min():g}, max={values.max():g}."
        )

    # Row-major flatten matches how load_digits builds its 64 features.
    return values.reshape(1, N_FEATURES)


def predict_digit(model: Any, pixels: Any) -> dict:
    """Validate input, run the fitted pipeline and return a JSON-friendly result."""
    x = validate_pixels(pixels)
    proba = model.predict_proba(x)[0]
    classes = [int(c) for c in model.classes_]
    best = int(np.argmax(proba))
    return {
        "predicted_digit": classes[best],
        "confidence": round(float(proba[best]), 4),
        "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, proba)},
    }
