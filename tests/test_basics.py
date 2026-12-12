"""Quick checks that don't need a dataset or downloaded weights.

Run from the project root:  python -m pytest
"""

import torch

from wolfcheck.model import build_model
from wolfcheck.predict import summarise


def test_model_output_shape():
    model = build_model(num_classes=3, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 3)


def test_summary_is_unsure_when_low_confidence():
    text = summarise({"wolf": 0.4, "northern_breed": 0.35, "other_dog": 0.25})
    assert "unsure" in text


def test_summary_never_claims_ancestry():
    text = summarise({"wolf": 0.95, "northern_breed": 0.04, "other_dog": 0.01}).lower()
    assert "appearance" in text
    for banned in ("is a wolfdog", "wolf content", "is part wolf"):
        assert banned not in text
