"""Split data/raw/<class>/ images into data/processed/{train,val,test}/<class>/.

Usage (from the project root):
    python scripts/split_dataset.py --val 0.15 --test 0.15

Tip: if you have several photos of the SAME dog, keep them all in one split
(e.g. name files dogname_1.jpg, dogname_2.jpg and use --group-by-prefix).
Otherwise the model can "cheat" by memorising individual dogs and your
validation score will look better than it really is.
"""

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import PROCESSED_DIR, RAW_DIR, SEED  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def group_key(path: Path, by_prefix: bool) -> str:
    return path.stem.rsplit("_", 1)[0] if by_prefix else path.stem


def split_class(files, val_frac, test_frac, by_prefix, rng):
    groups = defaultdict(list)
    for f in files:
        groups[group_key(f, by_prefix)].append(f)
    keys = sorted(groups)
    rng.shuffle(keys)

    n = len(keys)
    n_test = round(n * test_frac)
    n_val = round(n * val_frac)
    splits = {
        "test": keys[:n_test],
        "val": keys[n_test:n_test + n_val],
        "train": keys[n_test + n_val:],
    }
    return {name: [f for k in ks for f in groups[k]] for name, ks in splits.items()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--group-by-prefix", action="store_true")
    args = parser.parse_args(argv)

    # Folders starting with "_" (like _review) are not classes
    class_dirs = sorted(d for d in args.raw.iterdir()
                        if d.is_dir() and not d.name.startswith("_")) if args.raw.exists() else []
    if not class_dirs:
        sys.exit(f"No class folders found in {args.raw}. See data/README.md.")

    if args.out.exists():
        shutil.rmtree(args.out)

    rng = random.Random(SEED)
    for class_dir in class_dirs:
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        splits = split_class(files, args.val, args.test, args.group_by_prefix, rng)
        for split_name, split_files in splits.items():
            dest = args.out / split_name / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(f, dest / f.name)
        counts = ", ".join(f"{k}={len(v)}" for k, v in splits.items())
        print(f"{class_dir.name:<16} {counts}")

    print(f"\nDone. Output in {args.out}")


if __name__ == "__main__":
    main()
