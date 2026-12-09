"""Predict the digit in ONE 8x8 pixel-value matrix with the saved pipeline.

Usage examples
--------------
  python predict.py --input examples/digit_3.json    # JSON file ({"pixels": [[...]]} or a bare 8x8 list)
  python predict.py --input examples/digit_3.csv     # CSV/TXT: 8 lines x 8 numbers (comma or space separated)
  python predict.py --pixels "[[0,0,5,13,9,1,0,0], ... 8 rows ...]"
  cat examples/digit_7.json | python predict.py -    # read from stdin
  python predict.py examples/digit_3.json --json     # positional path also works; JSON output
  python predict.py --dataset-index 1553             # re-run a load_digits() row, e.g. a test-set error

Exit codes: 0 success | 2 invalid input | 3 model file missing/unloadable
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from digits_utils import MODEL_PATH, InputValidationError, predict_digit

EXIT_BAD_INPUT = 2
EXIT_NO_MODEL = 3


def parse_matrix_text(text: str):
    """Parse JSON ({"pixels": ...} or a bare list) or 8 lines of comma/space separated numbers."""
    text = text.strip()
    if not text:
        raise InputValidationError("Input is empty: expected an 8x8 matrix of pixel values.")
    if text[0] in "[{":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputValidationError(f"Could not parse JSON input: {exc}") from exc
        if isinstance(data, dict):
            if "pixels" not in data:
                raise InputValidationError('JSON object must contain a "pixels" key holding an 8x8 matrix.')
            data = data["pixels"]
        return data

    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append([float(tok) for tok in line.replace(",", " ").split()])
        except ValueError as exc:
            raise InputValidationError(f"Line {line_no} contains a non-numeric value: {line.strip()!r}") from exc
    lengths = {len(r) for r in rows}
    if len(lengths) > 1:
        raise InputValidationError(f"Rows have different lengths {sorted(lengths)}: expected 8 values per row.")
    return rows


def read_input(args: argparse.Namespace):
    """Return (pixels, true_label_or_None) from whichever input option was used."""
    given = [o for o in (args.input, args.source, args.pixels, args.dataset_index) if o is not None]
    if len(given) > 1:
        raise InputValidationError("Give exactly one input: --input FILE, a positional FILE/'-', --pixels or --dataset-index.")
    if args.dataset_index is not None:
        from sklearn.datasets import load_digits

        digits = load_digits()
        if not 0 <= args.dataset_index < len(digits.target):
            raise InputValidationError(f"--dataset-index must be in [0, {len(digits.target) - 1}].")
        return digits.images[args.dataset_index].tolist(), int(digits.target[args.dataset_index])
    return _read_matrix(args), None


def _read_matrix(args: argparse.Namespace):
    if args.input is not None:
        args.source = args.input
    if args.pixels is not None:
        return parse_matrix_text(args.pixels)
    if args.source is None:
        raise InputValidationError("No input given. Use --input FILE (or '-' for stdin), --pixels '<8x8 JSON>' or --dataset-index N.")
    if args.source == "-":
        return parse_matrix_text(sys.stdin.read())
    path = Path(args.source)
    if not path.is_file():
        raise InputValidationError(f"Input file not found: {path}")
    return parse_matrix_text(path.read_text())


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at '{path}'. Run 'python train.py' first to create it.")
    import joblib  # imported lazily so input errors are reported fast

    try:
        return joblib.load(path)
    except Exception as exc:  # corrupted file / incompatible library versions
        raise RuntimeError(f"Could not load model from '{path}': {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict a handwritten digit from an 8x8 pixel matrix (values 0-16).")
    parser.add_argument("source", nargs="?", help="Path to a .json/.csv/.txt file with an 8x8 matrix, or '-' for stdin")
    parser.add_argument("--input", "-i", help="Path to a .json/.csv/.txt file with an 8x8 matrix ('-' = stdin)")
    parser.add_argument("--dataset-index", type=int,
                        help="Use row N of load_digits() (handy for explaining a misclassified test image)")
    parser.add_argument("--pixels", help="8x8 matrix given inline as JSON, e.g. '[[0,0,...],...]'")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Path to the saved pipeline (default: model.joblib)")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)

    try:
        pixels, true_label = read_input(args)
        model = load_model(Path(args.model))
        result = predict_digit(model, pixels)
    except InputValidationError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return EXIT_NO_MODEL

    if true_label is not None:
        result["true_label"] = true_label
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Predicted digit: {result['predicted_digit']}  (confidence {result['confidence']:.2f})")
        if true_label is not None:
            verdict = "correct" if true_label == result["predicted_digit"] else "MISCLASSIFIED"
            print(f"True label (dataset row {args.dataset_index}): {true_label}  -> {verdict}")
        print("Class probabilities:")
        for digit, p in result["probabilities"].items():
            print(f"  {digit}: {p:.4f}  {'#' * round(p * 40)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
