"""Download Creative Commons canid photos from iNaturalist into data/raw/.

Usage (from the project root, with .venv active):
    python scripts/download_inaturalist.py --max 400 --auto-filter              # wild wolves
    python scripts/download_inaturalist.py --preset captive-wolf --max 150 --auto-filter
    python scripts/download_inaturalist.py --preset outdoor-dog --max 300

Presets
  wild-wolf     Research-grade Canis lupus (community-confirmed AND wild).
                Saved as data/raw/wolf/inat-<id>.jpg
  captive-wolf  Wolves marked "captive" (zoos, parks, sanctuaries). Teaches the
                model that a wolf on concrete is still a wolf.
                Saved as data/raw/wolf/inatcap-<id>.jpg
                CAUTION: some sanctuaries house wolfdogs labelled as wolves.
                Skim these and delete any that don't look like pure wolves.
  outdoor-dog   Domestic dogs people photographed out and about (trails, parks,
                streets). Teaches the model that trees and snow don't mean "wolf".
                iNaturalist has no breed info, so the ImageNet model sorts each
                dog: husky/malamute-like -> northern_breed, anything else ->
                other_dog. Dogs that look more like wolves to ImageNet are set
                aside rather than labelled. Always uses --auto-filter.
                Saved as data/raw/<class>/inatdog-<id>.jpg

For every preset
- Only photos under reusable licences (CC0, CC BY, CC BY-NC), one per observation.
- Credits go in a SOURCES csv (see PRESETS below). Keep those files.
- Anything downloaded before is never fetched again, even if you deleted it.
- Ctrl+C stops it; re-running continues. --max counts photos you KEEP.
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can reuse flag_bad_photos
from wolfcheck.config import RAW_DIR  # noqa: E402

API = "https://api.inaturalist.org/v1"
USER_AGENT = "wolfdog-trait-checker/0.1 (University of Edinburgh student project)"
ALLOWED_LICENSES = ("cc0", "cc-by", "cc-by-nc")
API_PAUSE_SECONDS = 1.0
IMAGE_PAUSE_SECONDS = 0.3

PRESETS = {
    "wild-wolf": {
        "taxa": ["Canis lupus"],
        "params": {"quality_grade": "research"},
        "exclude": ("familiaris", "dingo"),
        "prefix": "inat",
        "classes": ["wolf"],
        "sources": Path("wolf") / "SOURCES.csv",
        "review": "wolf",
    },
    "captive-wolf": {
        "taxa": ["Canis lupus"],
        "params": {"captive": "true"},
        "exclude": ("familiaris", "dingo"),
        "prefix": "inatcap",
        "classes": ["wolf"],
        "sources": Path("wolf") / "SOURCES-captive.csv",
        "review": "wolf",
    },
    "outdoor-dog": {
        "taxa": ["Canis familiaris", "Canis lupus familiaris"],
        "params": {},
        "exclude": (),
        "prefix": "inatdog",
        "classes": ["northern_breed", "other_dog"],
        "sources": Path("SOURCES-inat-dogs.csv"),
        "review": "outdoor-dog",
    },
}


def http_get(url: str, attempts: int = 4) -> bytes:
    """GET with a few retries, since connections sometimes drop."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read()
        except HTTPError as err:
            if err.code < 500 and err.code != 429:
                raise  # a real "no" from the server (e.g. 404): don't retry
            if attempt == attempts:
                raise
        except (URLError, OSError):
            if attempt == attempts:
                raise
        time.sleep(5 * attempt)


def api_get(endpoint: str, params: dict) -> dict:
    return json.loads(http_get(f"{API}/{endpoint}?{urlencode(params)}"))


def resolve_taxon_id(names: list[str]) -> tuple[int, str]:
    """Find the first of these scientific names that exists on iNaturalist."""
    for name in names:
        data = api_get("taxa", {"q": name, "per_page": 30})
        for taxon in data["results"]:
            if taxon["name"].lower() == name.lower():
                return taxon["id"], taxon["name"]
        time.sleep(API_PAUSE_SECONDS)
    sys.exit(f"Couldn't find any of {names} on iNaturalist.")


def iter_observations(taxon_id: int, extra_params: dict):
    """Yield observations with photos, oldest id first."""
    last_id = 0
    while True:
        data = api_get("observations", {
            "taxon_id": taxon_id,
            "photos": "true",
            "photo_license": ",".join(ALLOWED_LICENSES),
            "per_page": 200,
            "order_by": "id",
            "order": "asc",
            "id_above": last_id,
            **extra_params,
        })
        results = data.get("results", [])
        if not results:
            return
        yield from results
        last_id = results[-1]["id"]
        time.sleep(API_PAUSE_SECONDS)


def pick_photo(observation: dict, exclude: tuple[str, ...]) -> dict | None:
    """Return the first reusable photo of the observation, else None."""
    taxon_name = (observation.get("taxon") or {}).get("name", "").lower()
    if any(word in taxon_name for word in exclude):
        return None
    for photo in observation.get("photos", []):
        if (photo.get("license_code") or "").lower() in ALLOWED_LICENSES and photo.get("url"):
            return photo
    return None


def medium_size_url(photo_url: str) -> str:
    # API returns the tiny 75px "square" version; "medium" is ~500px.
    return photo_url.replace("/square.", "/medium.")


def load_scorer():
    """Return a function path -> ImageNet probabilities (or None), reusing flag_bad_photos."""
    from flag_bad_photos import imagenet_probs
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    print("Loading the ImageNet model for filtering...")
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights).eval()
    preprocess = weights.transforms()

    def probs_for(path: Path):
        try:
            return imagenet_probs(model, preprocess, path)
        except OSError:
            return None
    return probs_for


def decide(preset: dict, probs, threshold: float) -> tuple[str | None, float]:
    """Return (class folder to keep it in, or None to set aside; canid score)."""
    from flag_bad_photos import CANID_CLASSES, DOG_CLASSES, NORTHERN_CLASSES, WOLF_CLASSES

    if probs is None:
        return None, 0.0
    score = probs[CANID_CLASSES].sum().item()
    if score < threshold:
        return None, score
    if len(preset["classes"]) == 1:
        return preset["classes"][0], score

    # outdoor-dog: sort by breed, and never label a wolf-looking animal "dog"
    dog = probs[DOG_CLASSES].sum().item()
    wolf = probs[WOLF_CLASSES].sum().item()
    if wolf >= dog:
        return None, score
    northern = probs[NORTHERN_CLASSES].sum().item()
    return ("northern_breed" if northern > dog / 2 else "other_dog"), score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=PRESETS, default="wild-wolf")
    parser.add_argument("--max", type=int, default=400,
                        help="How many photos to collect for this preset (kept photos only)")
    parser.add_argument("--auto-filter", action="store_true",
                        help="Check each photo with the ImageNet model as it arrives; "
                             "doubtful ones go to data/raw/_review/ and don't count")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    args = parser.parse_args(argv)

    preset = PRESETS[args.preset]
    use_filter = args.auto_filter or len(preset["classes"]) > 1
    prefix = preset["prefix"] + "-"
    class_dirs = {c: args.raw / c for c in preset["classes"]}
    for d in class_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    review_dir = args.raw / "_review" / preset["review"]
    sources_path = args.raw / preset["sources"]

    # What we already have, and everything ever downloaded (incl. deleted ones)
    kept = {p.name for d in class_dirs.values() for p in d.glob(f"{prefix}*.jpg")}
    seen = set(kept)
    new_file = not sources_path.exists()
    if not new_file:
        with sources_path.open(newline="", encoding="utf-8") as f:
            seen |= {row["filename"] for row in csv.DictReader(f)}
    saved = len(kept)
    print(f"[{args.preset}] already have {saved} photos "
          f"({len(seen) - saved} previously rejected will be skipped)")
    if saved >= args.max:
        return

    probs_for = load_scorer() if use_filter else None
    if use_filter:
        review_dir.mkdir(parents=True, exist_ok=True)

    taxon_id, taxon_name = resolve_taxon_id(preset["taxa"])
    print(f"{taxon_name} is taxon {taxon_id} on iNaturalist. Downloading...")

    counts = {c: 0 for c in preset["classes"]}
    rejected = 0
    with sources_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["filename", "observation_url", "attribution", "license"])

        try:
            for obs in iter_observations(taxon_id, preset["params"]):
                if saved >= args.max:
                    break
                filename = f"{prefix}{obs['id']}.jpg"
                if filename in seen:
                    continue
                photo = pick_photo(obs, preset["exclude"])
                if photo is None:
                    continue
                try:
                    image_bytes = http_get(medium_size_url(photo["url"]))
                except (HTTPError, URLError, TimeoutError, OSError) as err:
                    print(f"  skipped observation {obs['id']}: {err}")
                    continue

                # Save to the first class folder, then move if needed
                target = class_dirs[preset["classes"][0]] / filename
                target.write_bytes(image_bytes)
                writer.writerow([filename, f"https://www.inaturalist.org/observations/{obs['id']}",
                                 photo.get("attribution", ""), photo.get("license_code", "")])
                f.flush()
                seen.add(filename)

                if use_filter:
                    cls, score = decide(preset, probs_for(target), args.threshold)
                    if cls is None:
                        shutil.move(str(target), review_dir / f"{score:.2f}__{filename}")
                        rejected += 1
                        time.sleep(IMAGE_PAUSE_SECONDS)
                        continue
                    if class_dirs[cls] != target.parent:
                        shutil.move(str(target), class_dirs[cls] / filename)
                else:
                    cls = preset["classes"][0]

                counts[cls] += 1
                saved += 1
                if saved % 25 == 0:
                    print(f"  {saved}/{args.max}")
                time.sleep(IMAGE_PAUSE_SECONDS)
        except KeyboardInterrupt:
            print("\nStopped early. Re-run to continue where you left off.")

    added = ", ".join(f"{c}: +{n}" for c, n in counts.items())
    print(f"Done. Total for this preset: {saved}. Added this run -> {added}")
    if use_filter and rejected:
        print(f"{rejected} doubtful photos were set aside in {review_dir}. Glance through, "
              "then delete them.")
    if args.preset == "captive-wolf":
        print("Reminder: skim the new inatcap-* photos in data/raw/wolf and delete any "
              "that look like wolfdogs or husky mixes.")


if __name__ == "__main__":
    main()
