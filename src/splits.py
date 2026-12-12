"""Train / validation / test split that keeps each place in one pile and is saved to a file.

Why:
- Sentinel-2 tiles are named by the geohash of their location, and the same
  place often appears twice (e.g. on fire on one date, "neither" on another).
  A random split can put one in training and the other in test, so the test
  partly measures "does the model remember this place?". Here every image of
  one place (same geohash prefix) goes to the same pile.
- The split is saved to a JSON file and reused, so adding images never
  reshuffles the existing piles and runs stay comparable. New images of a
  known place join that place's pile; new places are split 70/15/15 among
  themselves, so new data also gets its own validation and test share.

Images whose name is not a geohash (smoke_*, haze_*, image_*, ...) have no
known location, so each one is its own group.
"""
import json
import logging
import os
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone

import dataset_spec

logger = logging.getLogger(__name__)

PILES = ("train", "val", "test")
DEFAULT_SPLIT_FILE = "splits.json"
SPLIT_SEED = 42

# Geohash prefix length that defines a "place": 4 characters is a cell of about
# 39 x 20 km, wider than one 10 km download tile, so overlapping and
# neighbouring tiles of the same fire usually share it.
LOCATION_PREFIX = 4


def file_key(path):
    """Key of an image in the split file: '<class folder>/<filename>', e.g. 'yes/smoke_1.tif'.

    The same for local paths (.../data/labeled/yes/x.tif) and GCS paths (labeled/yes/x.tif).
    """
    parts = path.replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-2:])


def group_key(path):
    """Group of an image: its place for geohash-named tiles, otherwise the file itself.

    Tiles named '<geohash>' and '<geohash>_<date>' (dataset_spec.tile_name) of
    the same place share a group, so captures of one place on different dates
    (e.g. during and before a fire) always land in the same pile. So do
    labelled smoke tiles named 'smoke_<geohash>_<date>'.
    """
    geohash = dataset_spec.place_geohash(path)
    if geohash:
        return f"place:{geohash[:LOCATION_PREFIX]}"
    return f"file:{file_key(path)}"


def assign_groups(group_labels, fractions, seed=SPLIT_SEED):
    """Put whole groups into piles so each class is split close to `fractions`.

    Args:
        group_labels (dict): group -> list of class labels of its images.
        fractions (dict): pile -> share of each class it should get (sums to 1).
        seed (int): Order in which equal-sized groups are placed.

    Returns:
        dict: group -> pile.
    """
    totals = Counter(label for labels in group_labels.values() for label in labels)
    order = sorted(group_labels)
    random.Random(seed).shuffle(order)
    # Big groups first: placing them late would overshoot a pile
    order.sort(key=lambda g: len(group_labels[g]), reverse=True)

    counts = {pile: Counter() for pile in PILES}
    assignment = {}
    for group in order:
        labels = Counter(group_labels[group])

        def shortfall(pile):
            # How far this pile is below its share of each class in the group.
            # Each class counts by the share of that class the group holds, so a
            # rare class (fire) decides where a mixed group goes, not the
            # common class (neither) that later groups will even out anyway.
            return sum(n / totals[c] * (fractions[pile] - counts[pile][c] / totals[c])
                       for c, n in labels.items())

        pile = max(PILES, key=shortfall)
        assignment[group] = pile
        counts[pile].update(labels)
    return assignment


def load_or_create(sources, labels, split_file, fractions, resplit=False):
    """Return the pile ('train', 'val' or 'test') of every image, aligned with `sources`.

    Reads `split_file` if it exists (unless `resplit`), adds any images not in
    it, and saves it again when something was added.

    Args:
        sources (list[str]): Image paths.
        labels (list[str]): Class name of each image.
        split_file (str): JSON file holding the split.
        fractions (dict): pile -> target share, used for images not yet in the file.
        resplit (bool): Ignore the existing file and split everything again
            (the old file is kept as <split_file>.bak).
    """
    keys = [file_key(s) for s in sources]
    if len(set(keys)) != len(keys):
        duplicates = sorted(k for k, n in Counter(keys).items() if n > 1)
        raise ValueError(f"Two images share the same split key: {duplicates[:5]}")
    groups = [group_key(s) for s in sources]

    if os.path.exists(split_file) and not resplit:
        with open(split_file, "r") as f:
            data = json.load(f)
        logger.info(f"Using frozen split from {split_file}")
    else:
        if os.path.exists(split_file):
            shutil.copyfile(split_file, split_file + ".bak")
            logger.info(f"Rebuilding the split; previous one kept as {split_file}.bak")
        data = {
            "description": "Which image is in which pile. Generated by src/splits.py; "
                           "commit it so every run uses the same split.",
            "grouping": f"geohash prefix of {LOCATION_PREFIX} characters; other files alone",
            "fractions": fractions,
            "seed": SPLIT_SEED,
            "history": [],
            "files": {},
        }
    files = data["files"]

    group_piles = defaultdict(set)
    for key, group in zip(keys, groups):
        if key in files:
            group_piles[group].add(files[key])
    split_places = sorted(g for g, piles in group_piles.items() if len(piles) > 1)
    if split_places:
        logger.warning(f"{len(split_places)} place(s) have images in more than one pile "
                       f"in {split_file} (e.g. {split_places[:3]}); new images of them go to "
                       "one of those piles")

    new = [i for i, key in enumerate(keys) if key not in files]
    pending = defaultdict(list)
    joined = 0
    for i in new:
        known = group_piles.get(groups[i])
        if known:
            files[keys[i]] = sorted(known)[0]
            joined += 1
        else:
            pending[groups[i]].append(labels[i])
    for group, pile in assign_groups(pending, fractions).items():
        group_piles[group].add(pile)
    for i in new:
        if keys[i] not in files:
            files[keys[i]] = sorted(group_piles[groups[i]])[0]

    if new:
        data["files"] = dict(sorted(files.items()))
        data["history"].append({
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "added": len(new),
            "joined_known_place": joined,
            "new_groups": len(pending),
        })
        with open(split_file, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Added {len(new)} image(s) to {split_file} "
                    f"({joined} joined a known place, {len(pending)} new group(s))")

    missing = len(set(data["files"]) - set(keys))
    if missing:
        logger.info(f"{missing} image(s) in {split_file} were not found in the data and are ignored")

    piles = [data["files"][key] for key in keys]
    for pile in PILES:
        per_class = Counter(label for label, p in zip(labels, piles) if p == pile)
        logger.info(f"{pile}: {sum(per_class.values())} images {dict(sorted(per_class.items()))}")
        absent = sorted(set(labels) - set(per_class))
        if absent:
            logger.warning(f"The {pile} pile has no image of class(es) {absent}")
    return piles
