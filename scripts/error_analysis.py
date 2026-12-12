"""Copy every photo the model gets wrong into a folder so you can look at them.

Usage (from the project root, with .venv active):
    python scripts/error_analysis.py                # validation set
    python scripts/error_analysis.py --split test   # final check only (see below)

Output: reports/errors/<split>/
    true-wolf__pred-other_dog__81pct__inatcap-123.jpg
    ...
    errors.csv   (the same info as a table, plus every class's probability)

Files are sorted so the most confident mistakes come first: those are the most
interesting ones (the model was sure, and wrong).

About --split test: the test set is your final, untouched exam. If you look at
its mistakes and then change things to fix them, it stops being a fair test.
Do your error analysis on the validation set, and only run the test set once
you're done improving the model.
"""

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import DEFAULT_CHECKPOINT, PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from wolfcheck.data import build_transforms  # noqa: E402
from wolfcheck.model import load_checkpoint  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "errors")
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    split_dir = args.data_dir / args.split
    if not split_dir.exists():
        sys.exit(f"{split_dir} not found. Run scripts/split_dataset.py first.")
    if not args.checkpoint.exists():
        sys.exit(f"No model at {args.checkpoint}. Run `python -m wolfcheck.train` first.")

    model, classes = load_checkpoint(args.checkpoint)
    dataset = datasets.ImageFolder(split_dir)  # just for the file list + labels
    if dataset.classes != classes:
        sys.exit(f"Class mismatch: model={classes} data={dataset.classes}")
    transform = build_transforms(train=False)

    out_dir = args.out / args.split
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    mistakes = []
    with torch.no_grad():
        for i, (path, true_idx) in enumerate(dataset.samples, 1):
            image = Image.open(path).convert("RGB")
            probs = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0].tolist()
            pred_idx = max(range(len(probs)), key=probs.__getitem__)
            if pred_idx != true_idx:
                mistakes.append((probs[pred_idx], Path(path), classes[true_idx],
                                 classes[pred_idx], probs))
            if i % 100 == 0:
                print(f"  checked {i}/{len(dataset.samples)}")

    mistakes.sort(key=lambda m: m[0], reverse=True)  # most confident mistakes first
    with (out_dir / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "file", "true", "predicted", "confidence"]
                        + [f"p_{c}" for c in classes])
        for rank, (conf, path, true_c, pred_c, probs) in enumerate(mistakes, 1):
            name = f"{rank:03d}__true-{true_c}__pred-{pred_c}__{conf:.0%}__{path.name}"
            shutil.copy2(path, out_dir / name.replace("%", "pct"))
            writer.writerow([rank, path.name, true_c, pred_c, f"{conf:.3f}"]
                            + [f"{p:.3f}" for p in probs])

    total = len(dataset.samples)
    print(f"\n{len(mistakes)} mistakes out of {total} {args.split} photos "
          f"({1 - len(mistakes) / total:.1%} accuracy)")
    by_type = {}
    for _, _, t, p, _ in mistakes:
        by_type[(t, p)] = by_type.get((t, p), 0) + 1
    for (t, p), n in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {t:>15} -> {p:<15} {n}")
    print(f"\nPhotos copied to {out_dir}")
    print("Tip: also check whether the 'mistake' is actually a LABEL error, e.g. a "
          "wolfdog in the wolf folder, or a husky the sorter put in other_dog.")


if __name__ == "__main__":
    main()
