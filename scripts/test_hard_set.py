"""Run the model on every photo in test_photos/ and print a results table.

Usage (from the project root, with .venv active):
    python scripts/test_hard_set.py

Tip: rename your photos to say what they ARE, e.g.
    dog__malamute_howling_snow.avif
    dog__black_shepherd_forest.jpg
    wolf__urban.jpg
If a name starts with "wolf__" or "dog__", the table also marks whether the
model got it right (it counts "Northern" and "Other dog" both as dog).

Each run is also appended to reports/hard_set_history.csv, so you can compare
model versions over time (great for your README).
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import DEFAULT_CHECKPOINT, PROJECT_ROOT  # noqa: E402
from wolfcheck.predict import READABLE_NAMES, UNSURE_THRESHOLD, Predictor  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"}


def expected_group(filename: str) -> str | None:
    lower = filename.lower()
    if lower.startswith("wolf__"):
        return "wolf"
    if lower.startswith("dog__"):
        return "dog"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=PROJECT_ROOT / "test_photos")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit(f"No photos in {args.folder}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = Predictor(args.checkpoint, device=device)
    metrics = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("metrics", {})

    rows = []
    name_width = min(45, max(len(p.name) for p in files))
    print(f"\n{'photo':<{name_width}}  {'top guess':<16} {'conf':>5}   "
          + "  ".join(f"{READABLE_NAMES.get(c, c)[:10]:>10}" for c in predictor.classes) + "   ok?")
    for path in files:
        try:
            probs = predictor.predict(Image.open(path))
        except OSError as err:
            print(f"{path.name[:name_width]:<{name_width}}  could not open: {err}")
            continue
        top, conf = next(iter(probs.items()))
        label = "unsure" if conf < UNSURE_THRESHOLD else READABLE_NAMES.get(top, top)[:16]

        expected = expected_group(path.name)
        if expected is None or conf < UNSURE_THRESHOLD:
            ok = "-" if expected is None else "?"
        else:
            ok = "yes" if (top == "wolf") == (expected == "wolf") else "NO"

        print(f"{path.name[:name_width]:<{name_width}}  {label:<16} {conf:5.0%}   "
              + "  ".join(f"{probs[c]:10.1%}" for c in predictor.classes) + f"   {ok}")
        rows.append([path.name, top, f"{conf:.3f}", ok] + [f"{probs[c]:.3f}" for c in predictor.classes])

    history = PROJECT_ROOT / "reports" / "hard_set_history.csv"
    history.parent.mkdir(parents=True, exist_ok=True)
    new_file = not history.exists()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    model_info = f"epoch {metrics.get('epoch', '?')}, val_acc {metrics.get('val_acc', 0):.3f}"
    with history.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["run", "model", "photo", "top", "confidence", "ok"]
                            + [f"p_{c}" for c in predictor.classes])
        for row in rows:
            writer.writerow([stamp, model_info] + row)

    print(f"\nModel: {model_info} ({device}). Results appended to {history}")
    print("'-' = no wolf__/dog__ prefix in the file name, '?' = model was unsure.")


if __name__ == "__main__":
    main()
