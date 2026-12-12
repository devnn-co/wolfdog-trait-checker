"""Run the trained model on one photo.

Usage (from the project root):
    python -m wolfcheck.predict path/to/photo.jpg
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from .config import DEFAULT_CHECKPOINT, DISCLAIMER
from .data import build_transforms
from .model import load_checkpoint

READABLE_NAMES = {
    "wolf": "Wolf",
    "northern_breed": "Northern / wolf-like dog breed",
    "other_dog": "Other dog",
}

# Below this top-class probability we say the model is unsure.
UNSURE_THRESHOLD = 0.6


class Predictor:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cpu"):
        self.device = device
        self.model, self.classes = load_checkpoint(checkpoint, device)
        self.transform = build_transforms(train=False)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict[str, float]:
        """Return {class_name: probability}, sorted highest first."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).tolist()
        return dict(sorted(zip(self.classes, probs), key=lambda kv: kv[1], reverse=True))


def summarise(probs: dict[str, float]) -> str:
    """Plain-language summary that never claims to know ancestry."""
    top_class, top_prob = next(iter(probs.items()))
    if top_prob < UNSURE_THRESHOLD:
        return ("The model is unsure. This photo doesn't clearly resemble any "
                "one group it was trained on.")
    name = READABLE_NAMES.get(top_class, top_class)
    return (f"In this photo, the animal's appearance is most similar to: {name} "
            f"({top_prob:.0%} model confidence).")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Describe how wolf-like a dog photo looks")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)

    predictor = Predictor(args.checkpoint)
    probs = predictor.predict(Image.open(args.image))

    print(summarise(probs))
    for name, p in probs.items():
        print(f"  {READABLE_NAMES.get(name, name):<32} {p:6.1%}")
    print(f"\nNote: {DISCLAIMER}")


if __name__ == "__main__":
    main()
