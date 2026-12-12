"""Download the Stanford Dogs dataset and sort it into data/raw/.

Usage (from the project root, with .venv active):
    python scripts/download_stanford_dogs.py

What it does
- Downloads images.tar (~750 MB, once) into data/downloads/.
- Copies ALL Siberian Husky, Alaskan Malamute and Eskimo Dog photos into
  data/raw/northern_breed/.
- Copies a random sample from every OTHER breed into data/raw/other_dog/
  (default 3 per breed, about 350 photos), so that class covers many kinds of dog.

Licence note: Stanford Dogs is built from ImageNet, which is for
non-commercial research and education. That's fine for this project, but
don't ship these images in a commercial product.
"""

import argparse
import http.client
import random
import shutil
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wolfcheck.config import DATA_DIR, RAW_DIR, SEED  # noqa: E402

URL = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
DOWNLOAD_DIR = DATA_DIR / "downloads"
NORTHERN_BREEDS = {"Siberian_husky", "malamute", "Eskimo_dog"}

# "Hard negatives": dogs the model tends to mistake for wolves. Found by error
# analysis: a Scottish Deerhound and an Irish Wolfhound were called "wolf" with
# 98% and 72% confidence, because only ~3 of each were in the training data.
HARD_NEGATIVE_BREEDS = {
    "Irish_wolfhound", "Scottish_deerhound",   # grey, wiry, long-legged sighthounds
    "German_shepherd", "malinois",             # wolf-like build and colouring
    "Norwegian_elkhound",                      # grey spitz with a wolf-like coat
}


def _download_attempt(url: str, tmp: Path) -> bool:
    """Download (or resume) into tmp. Returns True once the file is complete."""
    already = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "wolfdog-trait-checker/0.1"}
    if already:
        headers["Range"] = f"bytes={already}-"

    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if already and response.status == 206:
            mode, done = "ab", already
            total = already + int(response.headers.get("Content-Length", 0))
            print(f"Resuming from {already / 1e6:.0f} MB")
        else:  # server ignored the Range request, so start over
            mode, done = "wb", 0
            total = int(response.headers.get("Content-Length", 0))

        with tmp.open(mode) as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total:5.1%} of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    return not total or done >= total


def download(url: str, dest: Path, max_attempts: int = 10) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {url}\n(about 750 MB, this can take a while)")

    for attempt in range(1, max_attempts + 1):
        try:
            if _download_attempt(url, tmp):
                tmp.replace(dest)
                return
        except (OSError, http.client.HTTPException) as err:
            # ConnectionResetError, timeouts and dropped connections all land here
            print(f"\n  Connection dropped ({err}).")
        wait = min(5 * attempt, 30)
        print(f"  Retrying in {wait}s (attempt {attempt + 1} of {max_attempts})...")
        time.sleep(wait)
    sys.exit("Download kept failing. Run the script again later; it will resume.")


def breed_of(member_name: str) -> tuple[str, str] | None:
    """'Images/n02110185-Siberian_husky/n02110185_123.jpg' -> ('n02110185', 'Siberian_husky')."""
    parts = member_name.replace("\\", "/").split("/")
    if len(parts) != 3 or not parts[2].lower().endswith(".jpg"):
        return None
    wnid, _, breed = parts[1].partition("-")
    return (wnid, breed) if breed else None


def output_name(member_name: str) -> str:
    # No underscores in the name, so split_dataset --group-by-prefix treats each image separately.
    stem = Path(member_name).stem.replace("_", "-")
    return f"stanford-{stem}.jpg"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--other-per-breed", type=int, default=3)
    parser.add_argument("--hard-negatives", action="store_true",
                        help="Top up other_dog with extra photos of wolf look-alike "
                             "breeds (see HARD_NEGATIVE_BREEDS). Safe to run on an "
                             "existing dataset: other breeds are left untouched.")
    parser.add_argument("--hard-per-breed", type=int, default=40)
    parser.add_argument("--tar", type=Path, default=DOWNLOAD_DIR / "images.tar",
                        help="Use an images.tar you already downloaded")
    args = parser.parse_args(argv)

    download(URL, args.tar)

    northern_dir = RAW_DIR / "northern_breed"
    other_dir = RAW_DIR / "other_dog"
    northern_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)

    print("Reading the archive...")
    with tarfile.open(args.tar) as tar:
        by_breed = defaultdict(list)
        for member in tar.getmembers():
            if member.isfile() and (info := breed_of(member.name)):
                by_breed[info[1]].append(member)

        missing = NORTHERN_BREEDS - by_breed.keys()
        if missing:
            sys.exit(f"Couldn't find these breeds in the archive: {missing}")

        if args.hard_negatives:
            missing = HARD_NEGATIVE_BREEDS - by_breed.keys()
            if missing:
                sys.exit(f"Couldn't find these breeds in the archive: {missing}")

        rng = random.Random(SEED)
        counts = {"northern_breed": 0, "other_dog": 0}
        added = defaultdict(int)
        for breed in sorted(by_breed):
            members = sorted(by_breed[breed], key=lambda m: m.name)
            if breed in NORTHERN_BREEDS:
                chosen, dest, key = members, northern_dir, "northern_breed"
            else:
                # Same draw as the original run, so existing photos are reused
                chosen = rng.sample(members, min(args.other_per_breed, len(members)))
                dest, key = other_dir, "other_dog"
                if args.hard_negatives and breed in HARD_NEGATIVE_BREEDS:
                    # Top up to --hard-per-breed with photos not already chosen,
                    # using a per-breed random generator so nothing else shifts.
                    rest = [m for m in members if m not in chosen]
                    extra = max(0, args.hard_per_breed - len(chosen))
                    breed_rng = random.Random(f"{SEED}-{breed}")
                    chosen = chosen + breed_rng.sample(rest, min(extra, len(rest)))
            for member in chosen:
                target = dest / output_name(member.name)
                if not target.exists():
                    with tar.extractfile(member) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    added[breed] += 1
                counts[key] += 1

    print(f"northern_breed: {counts['northern_breed']} Stanford photos -> {northern_dir}")
    print(f"other_dog:      {counts['other_dog']} Stanford photos -> {other_dir}")
    if added:
        print("New photos added this run:")
        for breed, n in sorted(added.items(), key=lambda kv: -kv[1]):
            print(f"  {breed:<22} +{n}")
    else:
        print("Nothing new to add.")
    print("You can delete data/downloads/images.tar afterwards to save space.")


if __name__ == "__main__":
    main()
