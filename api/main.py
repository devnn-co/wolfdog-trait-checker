"""WolfCheck API: a small web server that wraps the trained model.

Run from the project root, with .venv active:
    uvicorn api.main:app --reload --port 8000

Then open http://localhost:8000/docs to try it in the browser.

Endpoints
    GET  /api/health   Is a model loaded, and which one?
    POST /api/predict  Upload a photo (form field "file"), get probabilities back.
"""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from wolfcheck.config import DEFAULT_CHECKPOINT, DISCLAIMER
from wolfcheck.predict import READABLE_NAMES, UNSURE_THRESHOLD, Predictor, summarise

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
CHECKPOINT = Path(os.environ.get("WOLFCHECK_CHECKPOINT", DEFAULT_CHECKPOINT))
# Which websites may call this API. The Next.js dev server runs on port 3000.
ALLOWED_ORIGINS = os.environ.get(
    "WOLFCHECK_WEB_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",")

state: dict = {"predictor": None, "metrics": {}, "device": "cpu", "error": None}


def load_model() -> None:
    """Load the model once at start-up, so each request is fast."""
    if not CHECKPOINT.exists():
        state["error"] = f"No trained model at {CHECKPOINT}. Run `python -m wolfcheck.train` first."
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    state["predictor"] = Predictor(CHECKPOINT, device=device)
    state["metrics"] = torch.load(CHECKPOINT, map_location="cpu", weights_only=True).get("metrics", {})
    state["device"] = device


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="WolfCheck API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    predictor = state["predictor"]
    return {
        "status": "ok" if predictor else "no_model",
        "model_loaded": predictor is not None,
        "error": state["error"],
        "device": state["device"],
        "classes": predictor.classes if predictor else [],
        "model": {
            "epoch": state["metrics"].get("epoch"),
            "val_accuracy": state["metrics"].get("val_acc"),
        },
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    predictor: Predictor | None = state["predictor"]
    if predictor is None:
        raise HTTPException(status_code=503, detail=state["error"] or "The model isn't loaded.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="That photo is over 10 MB. Try a smaller version.")
    if not data:
        raise HTTPException(status_code=400, detail="The file was empty.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="That file isn't a photo the model can read. Try a JPG, PNG, WebP or AVIF.",
        )

    probs = predictor.predict(image)  # sorted, highest first
    top, confidence = next(iter(probs.items()))
    return {
        "top": top,
        "label": READABLE_NAMES.get(top, top),
        "confidence": confidence,
        "unsure": confidence < UNSURE_THRESHOLD,
        "unsure_threshold": UNSURE_THRESHOLD,
        "probabilities": [
            {"class": c, "label": READABLE_NAMES.get(c, c), "probability": p}
            for c, p in probs.items()
        ],
        "summary": summarise(probs),
        "disclaimer": DISCLAIMER,
    }
