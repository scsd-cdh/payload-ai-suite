"""Label downloaded Sentinel-2 tiles by eye and add them to a labeled folder.

1. make_previews(): downloaded tiles are 16-bit with NIR stored first, so an
   image viewer shows them almost black (and treats Blue as transparency).
   Every tile gets a true-colour 8-bit JPEG preview with the same name, in a
   preview folder that also holds empty fire/, smoke/ and neither/ subfolders.
   Tiles with almost no data (no satellite pass in the capture window) get no
   preview.
2. A person drags each preview into fire/, smoke/ or neither/, and leaves
   the ones they are unsure about, or that are cloudy or broken, where they are.
3. add_labeled_tiles(): copies the ORIGINAL tile of every sorted preview into
   the labeled folder: fire -> yes/<name>, smoke -> yes/smoke_<name>,
   neither -> no/<name> (the layout labeled_data.DATA_SOURCES reads).
   Tiles that are not in the reference format (dataset_spec) are refused, so
   all classes keep one file format and the model cannot learn the format
   instead of what is in the picture. Each added tile is logged in labels.csv.
"""
import csv
import logging
import os
import shutil
from datetime import datetime, timezone

import cv2
import numpy as np

import dataset_spec
import preprocess
from classes import CLASSES, FIRE, NEITHER, SMOKE

logger = logging.getLogger(__name__)

# Where each class goes in a labeled folder: (subfolder, file name prefix)
DESTINATION = {
    FIRE: ("yes", ""),
    SMOKE: ("yes", "smoke_"),
    NEITHER: ("no", ""),
}
# Tiles with more than this share of no-data pixels are mostly empty
MOSTLY_EMPTY = 0.5
# Share of pixels at each end left out of the preview's brightness stretch
STRETCH_PERCENTILES = (1, 99)
LABELS_LOG = "labels.csv"


def no_data_share(img):
    """Share of pixels where every band is the no-data value."""
    pixels = img if img.ndim == 3 else img[:, :, None]
    return float(np.mean(np.all(pixels == dataset_spec.NO_DATA, axis=2)))


def preview(img):
    """8-bit true-colour (Blue, Green, Red) image of a tile read by read_image().

    One brightness stretch for all three bands, so colours stay as they are.
    No-data pixels stay black.
    """
    bgr = img if img.ndim == 2 else img[:, :, :3]
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    bgr = bgr.astype(np.float32)
    valid = np.any(bgr != dataset_spec.NO_DATA, axis=2)
    if not valid.any():
        return np.zeros(bgr.shape, dtype=np.uint8)
    low, high = np.percentile(bgr[valid], STRETCH_PERCENTILES)
    stretched = (bgr - low) / max(high - low, 1e-6) * 255
    stretched[~valid] = 0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def _image_files(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                  if preprocess.is_image_file(n))


def make_previews(tiles_dirs, preview_dir):
    """Write a JPEG preview of every tile in tiles_dirs into preview_dir.

    Also creates preview_dir/fire, smoke and neither for sorting. Existing
    previews (also ones already sorted into a class folder) are not rewritten.

    Returns:
        dict: 'written', 'existing', 'empty' and 'unreadable' tile paths.
    """
    for name in CLASSES:
        os.makedirs(os.path.join(preview_dir, name), exist_ok=True)
    done = {os.path.splitext(n)[0] for folder in [preview_dir] + [
        os.path.join(preview_dir, c) for c in CLASSES] for n in os.listdir(folder)}

    report = {"written": [], "existing": [], "empty": [], "unreadable": []}
    for tiles_dir in tiles_dirs:
        for path in _image_files(tiles_dir):
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in done:
                report["existing"].append(path)
                continue
            img = preprocess.read_image(path)
            if img is None:
                report["unreadable"].append(path)
                continue
            if no_data_share(img) > MOSTLY_EMPTY:
                report["empty"].append(path)
                continue
            cv2.imwrite(os.path.join(preview_dir, f"{stem}.jpg"), preview(img),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            done.add(stem)
            report["written"].append(path)
    return report


def _originals_by_name(tiles_dirs):
    """File name without extension -> every original tile with that name."""
    index = {}
    for folder in tiles_dirs:
        for path in _image_files(folder):
            index.setdefault(os.path.splitext(os.path.basename(path))[0], []).append(path)
    return index


def _already_labeled(stem, labeled_dir):
    """Class an already labeled copy of this tile has, else None."""
    for label, (subdir, prefix) in DESTINATION.items():
        folder = os.path.join(labeled_dir, subdir)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if os.path.splitext(name)[0] == prefix + stem:
                return label
    return None


def check_tile(path):
    """Why a tile cannot go into a comparable labeled folder (empty list if it can)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    info = dataset_spec.describe(path, img)
    if info is None:
        return ["unreadable"]
    problems = list(dataset_spec.differences(info).values())
    if no_data_share(img) > MOSTLY_EMPTY:
        problems.append(f"more than {MOSTLY_EMPTY:.0%} of the tile has no data")
    if not dataset_spec.parse_tile_name(path):
        problems.append("name is not '<geohash>_<YYYYMMDD>', so its place is unknown "
                        "and the split could put it next to its own neighbours")
    return problems


def add_labeled_tiles(preview_dir, tiles_dirs, labeled_dir, labeler=""):
    """Copy the original of every preview sorted into preview_dir/<class>/ into labeled_dir.

    Args:
        preview_dir: Folder made by make_previews(), with previews sorted into
            fire/, smoke/ and neither/.
        tiles_dirs: Folders holding the downloaded original tiles.
        labeled_dir: Labeled folder to add to (yes/ and no/ are created).
        labeler: Who labelled, written to labels.csv.

    Returns:
        dict: 'added' as (tile, destination, class) and 'refused' as (preview, reason).
    """
    report = {"added": [], "refused": []}
    log_rows = []
    originals_by_name = _originals_by_name(tiles_dirs)
    for label in CLASSES:
        folder = os.path.join(preview_dir, label)
        if not os.path.isdir(folder):
            continue
        for preview_path in _image_files(folder):
            stem = os.path.splitext(os.path.basename(preview_path))[0]
            originals = originals_by_name.get(stem, [])
            if len(originals) != 1:
                reason = ("original tile not found" if not originals else
                          f"{len(originals)} originals with this name: " + ", ".join(originals))
                report["refused"].append((preview_path, reason))
                continue
            original = originals[0]

            existing = _already_labeled(stem, labeled_dir)
            if existing:
                reason = "already in the labeled folder" + (
                    "" if existing == label else f" as {existing}")
                report["refused"].append((preview_path, reason))
                continue
            problems = check_tile(original)
            if problems:
                report["refused"].append((preview_path, "; ".join(problems)))
                continue

            subdir, prefix = DESTINATION[label]
            os.makedirs(os.path.join(labeled_dir, subdir), exist_ok=True)
            destination = os.path.join(labeled_dir, subdir, prefix + os.path.basename(original))
            shutil.copy2(original, destination)
            report["added"].append((original, destination, label))
            log_rows.append({
                "file": f"{subdir}/{os.path.basename(destination)}",
                "class": label,
                "original": original,
                "labeler": labeler,
                "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })

    if log_rows:
        log_path = os.path.join(labeled_dir, LABELS_LOG)
        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            if new_file:
                writer.writeheader()
            writer.writerows(log_rows)
    return report


def format_previews_report(report, preview_dir):
    lines = [f"{len(report['written'])} preview(s) written to {preview_dir}"]
    if report["existing"]:
        lines.append(f"{len(report['existing'])} tile(s) already had a preview")
    if report["empty"]:
        lines.append(f"{len(report['empty'])} tile(s) skipped: more than {MOSTLY_EMPTY:.0%} "
                     "no data (no satellite pass in the capture window)")
    if report["unreadable"]:
        lines.append(f"{len(report['unreadable'])} unreadable tile(s), e.g. {report['unreadable'][0]}")
    lines.append("Next: drag each preview into fire/, smoke/ or neither/ in that folder. "
                 "Leave unsure, cloudy or broken ones where they are.")
    return "\n".join(lines)


def format_add_report(report, labeled_dir):
    counts = {c: sum(label == c for _, _, label in report["added"]) for c in CLASSES}
    lines = [f"Added to {labeled_dir}: " + ", ".join(f"{c} {n}" for c, n in counts.items())]
    if report["refused"]:
        lines.append(f"Refused {len(report['refused'])}:")
        lines += [f"  {os.path.basename(p)}: {reason}" for p, reason in report["refused"]]
    return "\n".join(lines)
