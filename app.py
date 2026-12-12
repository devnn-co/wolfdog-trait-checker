"""Simple web demo. Run from the project root:

    python app.py

then open the local URL it prints.
"""

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from wolfcheck.config import DEFAULT_CHECKPOINT, DISCLAIMER  # noqa: E402
from wolfcheck.predict import READABLE_NAMES, Predictor, summarise  # noqa: E402

if not DEFAULT_CHECKPOINT.exists():
    sys.exit(f"No trained model at {DEFAULT_CHECKPOINT}. Run `python -m wolfcheck.train` first.")

predictor = Predictor()


def analyse(image):
    if image is None:
        return {}, "Upload a photo to begin."
    probs = predictor.predict(image)
    labelled = {READABLE_NAMES.get(k, k): v for k, v in probs.items()}
    return labelled, summarise(probs)


with gr.Blocks(title="Wolf-like Appearance Checker") as demo:
    gr.Markdown("# Wolf-like Appearance Checker")
    gr.Markdown(f"**Please read:** {DISCLAIMER}")
    with gr.Row():
        image_in = gr.Image(type="pil", label="Dog photo")
        with gr.Column():
            label_out = gr.Label(label="Appearance similarity", num_top_classes=3)
            summary_out = gr.Markdown()
    image_in.change(analyse, inputs=image_in, outputs=[label_out, summary_out])

if __name__ == "__main__":
    demo.launch()
