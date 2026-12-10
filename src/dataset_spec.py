"""Reference image format of the comparable dataset.

Every image of every class (fire, smoke, neither) should come from the same
sensor, with the same bands, tile size, bit depth and file format, so the
model can only tell classes apart by what is in the picture, not by how the
file was made. The download in fetch.py builds its request from these values,
and dataset_audit.py checks images against them.

PAYLOAD TBD: the values are Sentinel-2 today. Bands, ground resolution and bit
depth must be checked against the payload camera (Spectral Devices RGB-NIR)
with the team lead; change them here only.

Plain Python and OpenCV only, so it can be imported anywhere.
"""
import os
import re

import cv2
import numpy as np

SENSOR = "sentinel-2-l2a"

# Band order stored in every file. preprocess.read_image() turns it into
# Blue, Green, Red, NIR, so change both together.
STORED_BANDS = ("B08", "B04", "B03", "B02")  # NIR, Red, Green, Blue

# 10 km x 10 km tile (5 km each side of the event point) in 512 x 512 pixels,
# about 19.5 m per pixel. --degrade-gsd simulates the coarser payload camera.
TILE_HALF_WIDTH_M = 5000
TILE_PIXELS = 512

# Raw Sentinel-2 L2A values (surface reflectance x 10000) in 16 bits: no gain
# and no clipping, so bright smoke, cloud and fire keep their detail.
SAMPLE_TYPE = "UINT16"
DTYPE = "uint16"
NO_DATA = 0

# 16-bit PNG: Sentinel Hub delivers it, OpenCV reads it without extra libraries.
FILE_FORMAT = "png"
MIME_TYPE = "image/png"

# Days covered by one capture window (Sentinel-2 revisits every ~5 days).
TIME_WINDOW_DAYS = 2

# File names: "<12-character geohash>_<YYYYMMDD of the capture window start>.png".
# The date keeps several captures of one place apart (e.g. during and before a fire).
GEOHASH_LENGTH = 12
_GEOHASH_NAME = re.compile(r"^([0-9bcdefghjkmnpqrstuvwxyz]{12})(?:_(\d{8}))?$")

_MAGIC = {
    b"\x89PNG": "png",
    b"II*\x00": "tiff",
    b"MM\x00*": "tiff",
    b"\xff\xd8\xff": "jpeg",
}


def tile_name(geohash, capture_from):
    """File name (without extension) of a tile: '<geohash>_<YYYYMMDD>'."""
    return f"{geohash}_{capture_from[:10].replace('-', '')}"


def parse_tile_name(path):
    """Return the geohash of a tile name ('<geohash>' or '<geohash>_<date>'), else None."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    match = _GEOHASH_NAME.match(name)
    return match.group(1) if match else None


def place_geohash(path):
    """Geohash of a tile, also when its name carries a class prefix.

    Labelled smoke tiles are named 'smoke_<geohash>_<date>.png' (see labeling.py),
    and they belong to the same place as '<geohash>_<date>.png'.
    """
    geohash = parse_tile_name(path)
    if geohash:
        return geohash
    _, sep, rest = os.path.basename(path).partition("_")
    return parse_tile_name(rest) if sep else None


def file_format(path):
    """Real format of a file from its first bytes ('png', 'tiff', 'jpeg' or 'unknown')."""
    with open(path, "rb") as f:
        head = f.read(4)
    for magic, name in _MAGIC.items():
        if head.startswith(magic):
            return name
    return "unknown"


def describe(path, img=None):
    """Format facts of one image file, as compared with the reference format.

    Args:
        path: Image file.
        img: The decoded image, if already read (saves reading it twice).

    Returns:
        dict: extension, real format, height, width, bands, dtype and the share
        of pixels at the dtype's maximum value (clipped), or None if unreadable.
    """
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    bands = 1 if img.ndim == 2 else img.shape[2]
    clipped = float(np.mean(img == np.iinfo(img.dtype).max)) if img.dtype.kind in "ui" else 0.0
    return {
        "extension": os.path.splitext(path)[1].lower().lstrip("."),
        "format": file_format(path),
        "height": int(img.shape[0]),
        "width": int(img.shape[1]),
        "bands": int(bands),
        "dtype": str(img.dtype),
        "clipped_share": round(clipped, 4),
    }


def differences(info):
    """How an image (a describe() result) differs from the reference format.

    Returns:
        dict: field -> explanation, empty when the image matches. Fields: format,
        height, width, bands, dtype, extension, clipped.
    """
    found = {}
    expected = {
        "format": FILE_FORMAT,
        "height": TILE_PIXELS,
        "width": TILE_PIXELS,
        "bands": len(STORED_BANDS),
        "dtype": DTYPE,
    }
    for key, value in expected.items():
        if info[key] != value:
            found[key] = f"{key} {info[key]} (expected {value})"
    extension = {"tif": "tiff", "jpg": "jpeg"}.get(info["extension"], info["extension"])
    if extension != info["format"]:
        found["extension"] = f"extension .{info['extension']} but the file is {info['format']}"
    if info["clipped_share"] > 0.01:
        found["clipped"] = f"{info['clipped_share']:.0%} of pixels clipped at the maximum value"
    return found
