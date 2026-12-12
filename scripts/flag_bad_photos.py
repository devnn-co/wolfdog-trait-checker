"""Find photos that probably don't show a clear canid and move them aside for review.

Usage (from the project root, with .venv active):
    python scripts/flag_bad_photos.py                 # checks data/raw/wolf
    python scripts/flag_bad_photos.py --dry-run       # just report, move nothing
    python scripts/flag_bad_photos.py --threshold 0.5 # stricter

How it works
The ImageNet model already knows ~130 dog/wolf/fox categories. For each photo
we add up how much probability it gives to ANY of them. Photos of tracks, scat,
empty landscapes or a tiny dot on a hill score low, so they get MOVED (not
deleted) to data/raw/_review/<class>/.

Then open that folder: move any good photos back, and delete the rest.
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import RAW_DIR  # noqa: E402

# ImageNet-1k indices: 151-268 dog breeds, 269-272 wolves/coyote, 273 dingo,
# 274 dhole, 275 African hunting dog, 277-280 foxes.
CANID_CLASSES = list(range(151, 276)) + list(range(277, 281))
DOG_CLASSES = list(range(151, 269))
NORTHERN_CLASSES = [248, 249, 250]          # Eskimo dog, malamute, Siberian husky
WOLF_CLASSES = [269, 270, 271, 272]         # timber, white, red wolf, coyote
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_SIDE_PX = 100


def imagenet_probs(model, preprocess, path: Path) -> torch.Tensor | None:
    """ImageNet class probabilities for a photo, or None if it's too small to judge."""
    image = Image.open(path).convert("RGB")
    if min(image.size) < MIN_SIDE_PX:
        return None
    with torch.no_grad():
        return torch.softmax(model(preprocess(image).unsqueeze(0)), dim=1)[0]


def canid_score(model, preprocess, path: Path) -> float:
    probs = imagenet_probs(model, preprocess, path)
    return 0.0 if probs is None else probs[CANID_CLASSES].sum().item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=RAW_DIR / "wolf")
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Photos scoring below this are moved for review (0-1)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", action="store_true",
                        help="Move every photo still in the review folder back (after "
                             "you've deleted the bad ones)")
    args = parser.parse_args(argv)

    review_dir = args.folder.parent / "_review" / args.folder.name
    if args.restore:
        restore(review_dir, args.folder)
        return

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit(f"No images in {args.folder}")

    print("Loading the ImageNet model (downloads once)...")
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights).eval()
    preprocess = weights.transforms()

    flagged = []
    for i, path in enumerate(files, 1):
        try:
            score = canid_score(model, preprocess, path)
        except (UnidentifiedImageError, OSError):
            score = 0.0  # broken file
        if score < args.threshold:
            flagged.append((score, path))
        if i % 50 == 0:
            print(f"  checked {i}/{len(files)}")

    print(f"\n{len(flagged)} of {len(files)} photos look doubtful (score < {args.threshold}).")
    if args.dry_run:
        for score, path in sorted(flagged):
            print(f"  {score:.2f}  {path.name}")
        print("Dry run: nothing moved.")
        return

    review_dir.mkdir(parents=True, exist_ok=True)
    for score, path in flagged:
        # Prefix the score so the folder sorts worst-first in File Explorer
        shutil.move(str(path), review_dir / f"{score:.2f}__{path.name}")
    print(f"Moved them to {review_dir}")
    print("Next: open that folder and DELETE the bad photos. Then run\n"
          "    python scripts/flag_bad_photos.py --restore\n"
          "to put the good ones you kept back where they belong.")


def restore(review_dir: Path, folder: Path) -> None:
    if not review_dir.exists():
        sys.exit(f"Nothing to restore: {review_dir} doesn't exist.")
    moved = 0
    for path in sorted(review_dir.iterdir()):
        if path.is_file():
            original_name = path.name.split("__", 1)[-1]
            shutil.move(str(path), folder / original_name)
            moved += 1
    review_dir.rmdir()
    if not any(review_dir.parent.iterdir()):
        review_dir.parent.rmdir()
    print(f"Restored {moved} photos to {folder}")


if __name__ == "__main__":
    main()
