# Wolf-like Appearance Checker

A computer-vision project that looks at a photo of a dog and describes how
closely its **appearance** resembles a wolf, a northern/wolf-like breed, or
another dog, with a confidence score.

![Web app result: a Tamaskan standing in snow, classified as a northern breed (77%)](docs/screenshot.png)

*Photo: [Two Socks the Tamaskan Dog](https://commons.wikimedia.org/wiki/File:Two_Socks_the_Tamaskan_Dog.jpg) by Blufawn, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), via Wikimedia Commons, resized and shown inside the app. This screenshot is shared under the same licence. A wolf-like breed in snow, a setting the model has historically found hard.*

## Why

Shelters often label dogs as "wolfdogs" based on looks alone. A husky mix can be
wrongly flagged, and a real wolfdog can be missed. Because wolfdog status can
affect whether a dog is legal to keep or can be adopted, these mistakes have real
consequences.

This tool is **decision support, not a verdict**. It explains what the dog looks
like and how confident the model is, and it always points to DNA testing or
expert evaluation for anything that matters.

## Ethics and limitations (read this first)

- Appearance does not equal ancestry. The model never outputs "wolf content".
- It is trained on photos of wolves and dogs, not DNA-verified wolfdogs.
- Results depend on photo quality, angle, lighting and background.
- It must not be used to decide a dog's legal status, adoption or euthanasia.

## Results

**Final model: 97.1% accuracy on a held-out test set of 276 photos** that were
never used for training or for any design decision (97.5% on validation).

| | Predicted northern breed | Predicted other dog | Predicted wolf |
|---|---|---|---|
| **Northern breed** (78) | 75 | 2 | 1 |
| **Other dog** (125) | 1 | 122 | 2 |
| **Wolf** (73) | 1 | 1 | 71 |

Model: EfficientNet-B0 pretrained on ImageNet, fine-tuned on an RTX 5070 Ti
laptop GPU. Data: 1,842 photos (wolf 486, northern breed 523, other dog 833),
split 70/15/15.

### How the model improved, and what each step taught me

The headline number matters less than the process. Each step below was driven by
testing the model on deliberately tricky photos, finding a failure, and working
out *why* it happened.

| Version | Change | Val accuracy | Key finding |
|---|---|---|---|
| v0 | Wolves from iNaturalist (wild), dogs from Stanford Dogs (pets). Frozen backbone. | 100% | **Too good to be true.** A black German Shepherd in a forest scored 46% wolf. The model had learned *where the photo came from* (wildlife shot vs pet photo), not wolf vs dog. |
| v1 | Added captive wolves (zoos, sanctuaries) and dogs photographed outdoors, so photo source no longer gives the answer away. | 94.8% | Lower score, better model: the same shepherd became 66% "other dog". |
| v2 | Error analysis showed wolves are photographed far away and in motion while dogs are posed close up. Added zoom-out, blur and random-erasing augmentation. | 94.8% | **No measurable change.** An honest negative result: the mistakes moved around but didn't decrease. |
| v3 | A Scottish Deerhound was called a wolf with 98.5% confidence. Only ~3 photos of each wolf look-alike breed were in the data, so I added ~40 each (**hard negative mining**). | 95.3% | Deerhound dropped to 85.6% wolf, but stayed wrong *even though that exact photo was now in the training set*. The frozen feature extractor couldn't separate grey sighthounds from wolves. |
| v4 | Fine-tuned the whole network on the GPU instead of only the last layer. | **97.5%** | Accuracy jumped from 92.8% to 97.1% in the first epoch after unfreezing. Mistakes fell from 13 to 7, with **zero wolf/northern-breed confusions** on validation. |

### Hard test cases

Photos chosen to trick the model, none of them in the training data
(`python scripts/test_hard_set.py`):

| Photo | Why it's tricky | Result |
|---|---|---|
| Malamute howling in snow | Wolf-like dog, wolf-like setting | Northern breed 97% ✓ |
| Tamaskan | Bred to look like a wolf; breed not deliberately included in training | Northern breed 99% ✓ |
| Wolf in an urban setting | Wolf without a wild background | Wolf 99.9% ✓ |
| Black German Shepherd in a forest | Dog in a wolf-like setting | Other dog 70% ✓ (v0: 46% wolf) |
| Scottish Deerhound running | Grey sighthound in motion | Other dog 99.6% ✓ |
| **Two Scottish Deerhounds in snow** | Grey sighthounds, snow, more than one animal | **Wolf 97.7% ✗** |

## Known weaknesses

- **Snow and groups.** Two deerhounds in snow were called wolves with 97.7%
  confidence. Likely causes: snow is still a wolf cue, and many wolf photos show
  packs while dog photos almost always show one dog. Being confidently wrong is
  the most dangerous failure for a tool like this.
- **Coat colour.** Red/brown huskies and malamutes are under-represented, and
  were more often called "other dog" in error analysis.
- **Seasonal coats.** Wolves in thin summer coats or very thick winter coats
  were sometimes called "other dog".
- **Label noise.** Captive "wolves" may include sanctuary wolfdogs, and outdoor
  iNaturalist dogs were sorted into northern/other by an ImageNet model, which
  is itself imperfect.
- **No wolfdogs.** There is deliberately no wolfdog class: there is no reliable,
  DNA-verified wolfdog photo dataset, and labelling from looks would teach the
  model the exact mistake this project is meant to prevent.

## Project layout

```
src/wolfcheck/
    config.py      paths, classes, disclaimer text
    data.py        transforms (incl. augmentation) + data loaders
    model.py       EfficientNet-B0 transfer-learning model, checkpoints
    train.py       training loop: early stopping, confusion matrix, CPU/GPU
    predict.py     run on a single photo
scripts/
    download_stanford_dogs.py   Stanford Dogs -> northern_breed / other_dog (+ hard negatives)
    download_inaturalist.py     iNaturalist wolves (wild + captive) and outdoor dogs, with credits
    flag_bad_photos.py          ImageNet-based filter for tracks, scat, empty landscapes
    split_dataset.py            raw images -> train/val/test
    preview_augmentation.py     grid of augmented training photos
    error_analysis.py           copy every misclassified photo into reports/
    test_hard_set.py            run the model on test_photos/ and log results
api/main.py        FastAPI server: /api/health and /api/predict
web/               Next.js + TypeScript + Tailwind front end
app.py             Gradio web demo (quick local alternative)
tests/             quick tests (no data needed)
data/README.md     how to collect the dataset, sources and licences
```

## Setup (Windows, VS Code terminal)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m pytest
```

For an NVIDIA GPU, replace the CPU build of PyTorch with a CUDA one (see
pytorch.org/get-started). Training without a GPU works, but use the default
frozen-backbone settings: full fine-tuning on a laptop CPU can freeze the machine.

## Workflow

1. Collect data (see `data/README.md` for every command).
2. `python scripts/split_dataset.py`
3. Train:
   - GPU: `python -m wolfcheck.train --epochs 25 --unfreeze-at 4 --batch-size 32 --patience 5`
   - CPU: `python -m wolfcheck.train --epochs 10`
4. `python scripts/error_analysis.py` and `python scripts/test_hard_set.py`
5. `python -m wolfcheck.predict path\to\photo.jpg`, or `python app.py` for the web demo.

## Web app

A Next.js + TypeScript front end (`web/`) talks to a FastAPI server (`api/`)
that wraps the trained model. Upload a photo and the page shows the verdict,
the probability for each group, a "too close to call" state when the model is
under 60% sure, and the limits of what the model can say.

Run it in two terminals from the project root:

```bash
# Terminal 1: the model API (Python, .venv active)
uvicorn api.main:app --reload --port 8000

# Terminal 2: the web app (Node.js 20+)
cd web
npm install      # first time only
npm run dev
```

Then open http://localhost:3000. The API's interactive docs are at
http://localhost:8000/docs.

## Roadmap

- [x] Collect a balanced dataset with credited, reusable licences
- [x] Baseline results + confusion matrix
- [x] Test for background bias (dogs in forests and snow, wolves in captivity)
- [x] Error analysis and hard negative mining
- [x] GPU fine-tuning
- [ ] More dogs in snow and photos of several dogs together (fix the known weakness)
- [ ] Grad-CAM heatmaps to show *which parts of the photo* drove each prediction
- [ ] Probability calibration (so "80% confident" really means ~80%)
- [ ] Feedback from a wolfdog rescue or evaluator on how they'd want it presented

## Data and credits

Wolf and outdoor-dog photos come from iNaturalist observers under CC0, CC BY and
CC BY-NC licences; every photo's credit and licence is listed in the `SOURCES*.csv`
files in `data/raw/`. Dog breed photos come from the Stanford Dogs Dataset
(Khosla et al., 2011), built on ImageNet, for non-commercial research use.

## License

The code in this repository is released under the [MIT License](LICENSE).
The photos are not included and are not covered by it: each keeps its original
licence (listed in the `SOURCES*.csv` files), and the Stanford Dogs images are
for non-commercial research use only. Because the model is trained on that data,
trained weights should be treated as non-commercial too.
