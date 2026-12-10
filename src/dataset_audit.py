"""Dataset audit: is the data comparable across classes, and is there enough of it?

Run before training (--audit-dataset). It reports:
- how each class and image group is stored (size, bands, bit depth, file format)
  and how it differs from the reference format in dataset_spec;
- each class's image count against a target;
- a shortcut test: a small decision tree that only sees how each file was made
  (size, bands, bit depth, format), never its pixels, tries to predict the
  class. If it does much better than always answering 'neither', the classes
  come from differently made files and the model can learn the file type
  instead of fire or smoke.
"""
import json
import logging
import os
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

import dataset_spec
import preprocess
import splits
from classes import CLASSES
from labeled_data import list_labeled_images

logger = logging.getLogger(__name__)

DEFAULT_CLASS_TARGET = 150
# Format-only macro-F1 this far above the 'always neither' baseline counts as a shortcut
SHORTCUT_MARGIN = 0.2
# Images with more than this share of pixels at the maximum value are mostly
# white: blown-out clouds, snow, or broken downloads worth a look
MOSTLY_CLIPPED = 0.5
FORMAT_FEATURES = ["height", "width", "bands", "bits", "is_png", "is_tiff", "is_jpeg",
                   "extension_mismatch"]


def image_record(path, label):
    """Format facts of one labeled image, or None if it cannot be read."""
    info = dataset_spec.describe(path)
    if info is None:
        return None
    extension = {"tif": "tiff", "jpg": "jpeg"}.get(info["extension"], info["extension"])
    return {
        "path": path,
        "label": label,
        "group": preprocess.image_group(path),
        **info,
        "bits": int(np.dtype(info["dtype"]).itemsize * 8),
        "differences": dataset_spec.differences(info),
        "extension_mismatch": int(extension != info["format"]),
    }


def _format_signature(record):
    return f"{record['format']} {record['height']}x{record['width']} {record['bands']}-band {record['dtype']}"


def shortcut_test(records, seed=42):
    """How well the file format alone predicts the class (grouped 5-fold cross-validation).

    Returns:
        dict: macro-F1 of the format-only tree and of always answering the most
        common class, per-class recall of the tree, and the verdict.
    """
    labels = np.array([r["label"] for r in records])
    features = np.array([[r["height"], r["width"], r["bands"], r["bits"],
                          int(r["format"] == "png"), int(r["format"] == "tiff"),
                          int(r["format"] == "jpeg"), r["extension_mismatch"]]
                         for r in records], dtype=float)
    groups = [splits.group_key(r["path"]) for r in records]

    smallest = min(Counter(labels).values())
    n_splits = min(5, smallest, len(set(groups)))
    if n_splits < 2:
        return {"skipped": "not enough images of every class for cross-validation"}

    tree = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=seed)
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    predicted = cross_val_predict(tree, features, labels, groups=groups, cv=folds)

    present = [c for c in CLASSES if c in set(labels)]
    majority = Counter(labels).most_common(1)[0][0]
    macro_f1 = f1_score(labels, predicted, labels=present, average="macro", zero_division=0)
    baseline_f1 = f1_score(labels, [majority] * len(labels), labels=present,
                           average="macro", zero_division=0)
    recall = recall_score(labels, predicted, labels=present, average=None, zero_division=0)
    shortcut = macro_f1 >= baseline_f1 + SHORTCUT_MARGIN
    return {
        "features": FORMAT_FEATURES,
        "folds": n_splits,
        "format_only_macro_f1": round(float(macro_f1), 3),
        "always_majority_macro_f1": round(float(baseline_f1), 3),
        "format_only_recall": {c: round(float(r), 3) for c, r in zip(present, recall)},
        "shortcut": bool(shortcut),
    }


def shortcut_check(images):
    """Shortcut test on (path, class) pairs, e.g. the images a training run loaded."""
    records = [r for r in (image_record(path, label) for path, label in images) if r is not None]
    if not records:
        return {"skipped": "no readable images"}
    return shortcut_test(records)


def audit(labeled_dir, class_target=DEFAULT_CLASS_TARGET):
    """Audit a labeled folder (yes/ and no/). Returns the report as a dict."""
    records, unreadable = [], []
    for path, label in list_labeled_images(labeled_dir):
        record = image_record(path, label)
        if record is None:
            unreadable.append(path)
        else:
            records.append(record)
    if not records:
        raise ValueError(f"No readable labeled images in {labeled_dir}")

    by_group = defaultdict(list)
    for r in records:
        by_group[f"{r['label']}/{r['group']}"].append(r)
    groups = {}
    for key in sorted(by_group):
        items = by_group[key]
        differences = Counter(field for r in items for field in r["differences"])
        groups[key] = {
            "count": len(items),
            "formats": dict(Counter(_format_signature(r) for r in items).most_common()),
            "match_reference": sum(not r["differences"] for r in items),
            "differences": dict(differences.most_common()),
            "mostly_clipped": sum(r["clipped_share"] > MOSTLY_CLIPPED for r in items),
        }

    counts = Counter(r["label"] for r in records)
    targets = {c: {"count": counts.get(c, 0), "target": class_target,
                   "missing": max(0, class_target - counts.get(c, 0))} for c in CLASSES}

    return {
        "labeled_dir": labeled_dir,
        "created": datetime.now().isoformat(timespec="seconds"),
        "reference_format": {
            "sensor": dataset_spec.SENSOR, "stored_bands": list(dataset_spec.STORED_BANDS),
            "size": dataset_spec.TILE_PIXELS, "dtype": dataset_spec.DTYPE,
            "format": dataset_spec.FILE_FORMAT,
        },
        "images": len(records),
        "unreadable": unreadable,
        "match_reference": sum(not r["differences"] for r in records),
        "class_targets": targets,
        "groups": groups,
        "shortcut_test": shortcut_test(records),
    }


def format_report(report):
    """Readable summary of an audit report."""
    lines = [f"Dataset audit of {report['labeled_dir']}: {report['images']} images, "
             f"{report['match_reference']} match the reference format "
             f"({report['reference_format']['format']} {report['reference_format']['size']}px "
             f"{len(report['reference_format']['stored_bands'])}-band {report['reference_format']['dtype']})"]
    if report["unreadable"]:
        lines.append(f"  {len(report['unreadable'])} unreadable file(s), e.g. {report['unreadable'][0]}")

    lines += ["", "Per class / group:"]
    for key, g in report["groups"].items():
        top = list(g["formats"].items())
        formats = ", ".join(f"{n}x {sig}" for sig, n in top[:2])
        if len(top) > 2:
            formats += f", +{len(top) - 2} other sizes"
        lines.append(f"  {key:<20} {g['count']:>4}  {formats}")
        if g["differences"]:
            lines.append(f"  {'':<26}differs from reference in: " + ", ".join(
                f"{field} ({n})" for field, n in g["differences"].items()))
        if g["mostly_clipped"]:
            lines.append(f"  {'':<26}{g['mostly_clipped']} image(s) more than "
                         f"{MOSTLY_CLIPPED:.0%} clipped (mostly white): worth checking")

    lines += ["", "Class targets:"]
    for c, t in report["class_targets"].items():
        status = "ok" if not t["missing"] else f"{t['missing']} short"
        lines.append(f"  {c:<8} {t['count']:>4} / {t['target']}  {status}")

    test = report["shortcut_test"]
    lines += ["", "Shortcut test (file format only, no pixels):"]
    if "skipped" in test:
        lines.append(f"  skipped: {test['skipped']}")
    else:
        lines.append(f"  macro-F1 {test['format_only_macro_f1']:.2f} vs {test['always_majority_macro_f1']:.2f} "
                     f"for always answering the most common class ({test['folds']}-fold, grouped by place)")
        lines.append("  recall from format alone: " + ", ".join(
            f"{c} {r:.0%}" for c, r in test["format_only_recall"].items()))
        if test["shortcut"]:
            lines.append("  SHORTCUT: the file format alone predicts the class. The model can "
                         "learn the file type instead of fire or smoke.")
        else:
            lines.append("  ok: the file format alone does not predict the class.")
    return "\n".join(lines)


def run_audit(labeled_dir, class_target=DEFAULT_CLASS_TARGET, output_dir=None):
    """Audit, print the summary and save the full report as JSON. Returns the report path."""
    report = audit(labeled_dir, class_target)
    print(format_report(report))
    output_dir = output_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            "experiments", "audits")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report: {path}")
    return path
