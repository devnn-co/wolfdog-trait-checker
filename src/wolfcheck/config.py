"""Shared settings for the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_CHECKPOINT = MODELS_DIR / "wolfcheck_best.pt"

# Folder names under data/raw/. The model learns whatever folders exist,
# but these are the three planned for the first version.
PLANNED_CLASSES = ["northern_breed", "other_dog", "wolf"]

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42

# Shown with every prediction. Appearance cannot prove ancestry.
DISCLAIMER = (
    "This score only describes how wolf-like the dog in this photo LOOKS. "
    "It cannot tell you a dog's ancestry or wolf content: many wolfdogs look "
    "like ordinary dogs, and many dogs (huskies, malamutes, Tamaskans, "
    "shepherd mixes) look like wolves. Only a DNA test or an experienced "
    "evaluator can do that. Never use this tool to decide a dog's legal "
    "status, adoption or euthanasia."
)
