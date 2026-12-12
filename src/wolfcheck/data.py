"""Image transforms and data loaders.

Expected layout (made by scripts/split_dataset.py):

    data/processed/
        train/<class_name>/*.jpg
        val/<class_name>/*.jpg
        test/<class_name>/*.jpg
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import v2

from .config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

# Fill colour for zoom-out padding: the ImageNet average colour, so the padding
# is "neutral" to the model rather than a black border it could learn from.
_MEAN_RGB = tuple(round(m * 255) for m in IMAGENET_MEAN)


def build_transforms(train: bool):
    """Augment training images; only resize and normalise for evaluation.

    Training augmentations, and the error each one targets:
    - RandomZoomOut + RandomResizedCrop: animal appears small/far away, so close,
      posed dog photos look like distant wildlife shots (wolves were mostly
      photographed far away, dogs close up: a photo-style shortcut).
    - GaussianBlur (sometimes): simulates motion blur from running animals.
    - RandomErasing: blanks out a patch, simulating an animal half hidden behind
      a tree, fence or person.
    - ColorJitter WITHOUT hue: lighting varies, but coat colour stays real,
      because coat colour is genuine information.
    """
    if train:
        return v2.Compose([
            v2.ToImage(),
            v2.RandomZoomOut(fill=_MEAN_RGB, side_range=(1.0, 2.5), p=0.3),
            v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            v2.RandomErasing(p=0.4, scale=(0.02, 0.2), value=0),
        ])
    return transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_dataset(split_dir: Path, train: bool) -> datasets.ImageFolder:
    if not split_dir.exists():
        raise FileNotFoundError(
            f"{split_dir} not found. Put images in data/raw/<class>/ and run "
            "`python scripts/split_dataset.py` first."
        )
    return datasets.ImageFolder(split_dir, transform=build_transforms(train))


def build_dataloaders(data_dir: Path, batch_size: int = 32, num_workers: int = 0):
    """Return (train_loader, val_loader, class_names).

    num_workers defaults to 0 because it is the most reliable setting on Windows.
    """
    train_ds = build_dataset(data_dir / "train", train=True)
    val_ds = build_dataset(data_dir / "val", train=False)

    if train_ds.classes != val_ds.classes:
        raise ValueError(f"Class mismatch: train={train_ds.classes} val={val_ds.classes}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader, train_ds.classes
