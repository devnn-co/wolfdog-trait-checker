# Data

Put images here, one folder per class:

```
data/raw/
    wolf/             photos of wolves (Canis lupus)
    northern_breed/   huskies, malamutes, Tamaskans, Northern Inuit, Czechoslovakian
                      Wolfdogs, Saarloos, Utonagan, etc.
    other_dog/        everything else (labs, shepherds, collies, terriers...)
```

## Quick start: download a first dataset

```
python scripts/download_stanford_dogs.py      # northern_breed + other_dog
python scripts/download_inaturalist.py --max 400 --auto-filter   # wolf
python scripts/download_inaturalist.py --preset captive-wolf --max 150 --auto-filter
python scripts/download_inaturalist.py --preset outdoor-dog --max 300
python scripts/split_dataset.py
```

Then look through the folders and delete bad photos (blurry, tracks, scat,
animal too far away, more than one species in frame) BEFORE splitting.

## Where to get images

- **Stanford Dogs Dataset** (120 breeds, includes Siberian Husky, Alaskan Malamute
  and Eskimo Dog) for `northern_breed` and `other_dog`.
- **iNaturalist** observations of *Canis lupus*, filtered to research grade and
  CC licences, for `wolf`.
- Photos you take yourself or that owners give you permission to use (great for
  Tamaskans, which are rare in public datasets).

Keep a note of the source and licence of every batch you add (e.g. a
`SOURCES.md` here). Reviewers notice.

## Things to watch

- **Balance**: aim for roughly similar numbers per class, or the model will just
  guess the biggest one.
- **Source leakage (found in testing!)**: with wolves only from iNaturalist (wild)
  and dogs only from Stanford Dogs (pets), the model learned "forest = wolf": a
  black German Shepherd in a forest scored 46% wolf. The captive-wolf and
  outdoor-dog presets fix this by mixing photo sources across classes.
- **Background leakage**: wolf photos are often snow/forest; dog photos are often
  gardens/sofas. The model may learn backgrounds instead of animals. Test this
  by checking predictions on dogs photographed in snow.
- **No wolfdog class yet, on purpose**: we don't have reliably DNA-verified
  wolfdog photos. Labelling dogs "wolfdog" from looks alone would teach the
  model exactly the mistake this project is meant to avoid.
