"""Save a grid showing what the training augmentation does to a few photos.

Usage (from the project root, with .venv active):
    python scripts/preview_augmentation.py

Writes reports/augmentation_preview.png: each row is one training photo, the
first column is the original, the rest are random augmented versions. Use it
to sanity-check the augmentation (is the animal still recognisable?) and as a
figure for your README.
"""

import argparse
import random
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from wolfcheck.data import build_transforms  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def to_pil(tensor: torch.Tensor) -> Image.Image:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    array = ((tensor * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=5, help="Augmented versions per photo")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "augmentation_preview.png")
    args = parser.parse_args(argv)

    files = sorted(p for p in (PROCESSED_DIR / "train").rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit("No training photos found. Run scripts/split_dataset.py first.")
    random.seed(0)
    torch.manual_seed(0)
    picks = random.sample(files, min(args.rows, len(files)))

    augment = build_transforms(train=True)
    show = build_transforms(train=False)
    size, gap = IMAGE_SIZE, 4
    grid = Image.new("RGB", ((args.cols + 1) * (size + gap), len(picks) * (size + gap)), "white")
    for r, path in enumerate(picks):
        image = Image.open(path).convert("RGB")
        tiles = [to_pil(show(image))] + [to_pil(augment(image)) for _ in range(args.cols)]
        for c, tile in enumerate(tiles):
            grid.paste(tile, (c * (size + gap), r * (size + gap)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.out)
    print(f"Saved {args.out}  (first column = original)")


if __name__ == "__main__":
    main()
