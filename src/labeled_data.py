"""Which class each labeled image belongs to.

Plain Python (no TensorFlow), so training, the dataset audit and external
evaluation all label images the same way.
"""
import os

import preprocess

# Where each class comes from: (subfolder of the labeled dir, include glob, exclude globs, class).
# yes/ holds both fire images and smoke_* images; no/ holds no-fire images,
# including haze_* (hazy but no smoke), which are all 'neither'.
DATA_SOURCES = [
    ("yes", None, ["smoke_*", "haze_*"], "fire"),
    ("yes", "smoke_*", None, "smoke"),
    ("no", None, None, "neither"),
]

DEFAULT_LABELED_DIR = "data/labeled"


def list_labeled_images(labeled_dir):
    """Return (path, class) for every image in a local labeled folder (yes/ and no/).

    Missing subfolders are skipped, so a folder with only no/ works too.
    """
    images = []
    for subdir, pattern, exclude, label in DATA_SOURCES:
        folder = os.path.join(labeled_dir, subdir)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if preprocess.is_image_file(path) and preprocess.matches_filters(path, pattern, exclude):
                images.append((path, label))
    return images
