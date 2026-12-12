"""Labelling downloaded tiles: previews, adding sorted tiles, place grouping, shortcut guard."""
import csv
import os
import shutil

import cv2
import numpy as np

import dataset_audit
import dataset_spec
import labeled_data
import labeling
import preprocess
import splits

FIRE_TILE = "gxbrfxbzypup_20240805"
BEFORE_TILE = "gxbrfxbzypup_20240606"
SMOKE_TILE = "9q8yyk8ytpxr_20240805"


def reference_tile(path, value=2000, empty=False):
    stored = np.zeros((dataset_spec.TILE_PIXELS, dataset_spec.TILE_PIXELS, 4), dtype=np.uint16)
    if not empty:
        stored[...] = (value + 1000, value, value - 500, value - 1000)
        stored[:10] = (9000, 8000, 7000, 6000)  # some contrast for the stretch
    preprocess.write_stored_bands(str(path), stored)


def sort_preview(preview_dir, stem, label):
    shutil.move(os.path.join(preview_dir, f"{stem}.jpg"), os.path.join(preview_dir, label, f"{stem}.jpg"))


def test_previews_are_viewable_8bit_and_skip_empty_tiles(tmp_path):
    tiles, previews = tmp_path / "tiles", tmp_path / "to_label"
    tiles.mkdir()
    reference_tile(tiles / f"{FIRE_TILE}.png")
    reference_tile(tiles / "u4pruydqqvj8_20240805.png", empty=True)

    report = labeling.make_previews([str(tiles)], str(previews))

    assert len(report["written"]) == 1 and len(report["empty"]) == 1
    img = cv2.imread(str(previews / f"{FIRE_TILE}.jpg"), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint8 and img.shape == (512, 512, 3)
    assert img.max() > 200  # stretched, not almost black
    assert all((previews / c).is_dir() for c in ("fire", "smoke", "neither"))


def test_previews_are_not_rewritten_after_sorting(tmp_path):
    tiles, previews = tmp_path / "tiles", tmp_path / "to_label"
    tiles.mkdir()
    reference_tile(tiles / f"{FIRE_TILE}.png")
    labeling.make_previews([str(tiles)], str(previews))
    sort_preview(previews, FIRE_TILE, "fire")

    report = labeling.make_previews([str(tiles)], str(previews))

    assert report["written"] == [] and len(report["existing"]) == 1
    assert not (previews / f"{FIRE_TILE}.jpg").exists()


def test_sorted_tiles_are_added_with_the_right_class(tmp_path):
    tiles, previews, labeled = tmp_path / "tiles", tmp_path / "to_label", tmp_path / "labeled_s2"
    tiles.mkdir()
    for stem in (FIRE_TILE, BEFORE_TILE, SMOKE_TILE):
        reference_tile(tiles / f"{stem}.png")
    labeling.make_previews([str(tiles)], str(previews))
    sort_preview(previews, FIRE_TILE, "fire")
    sort_preview(previews, SMOKE_TILE, "smoke")
    sort_preview(previews, BEFORE_TILE, "neither")

    report = labeling.add_labeled_tiles(str(previews), [str(tiles)], str(labeled), labeler="tester")

    assert report["refused"] == []
    found = {os.path.basename(p): label for p, label in labeled_data.list_labeled_images(str(labeled))}
    assert found == {f"{FIRE_TILE}.png": "fire", f"smoke_{SMOKE_TILE}.png": "smoke",
                     f"{BEFORE_TILE}.png": "neither"}
    with open(labeled / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    assert {r["class"] for r in rows} == {"fire", "smoke", "neither"}
    assert all(r["labeler"] == "tester" for r in rows)


def test_tiles_in_another_format_are_refused(tmp_path):
    tiles, previews, labeled = tmp_path / "tiles", tmp_path / "to_label", tmp_path / "labeled_s2"
    tiles.mkdir()
    # 8-bit, 3-band JPEG: a different format from the reference
    cv2.imwrite(str(tiles / f"{FIRE_TILE}.jpg"), np.full((300, 400, 3), 120, dtype=np.uint8))
    labeling.make_previews([str(tiles)], str(previews))
    sort_preview(previews, FIRE_TILE, "fire")

    report = labeling.add_labeled_tiles(str(previews), [str(tiles)], str(labeled))

    assert report["added"] == []
    assert "dtype" in report["refused"][0][1] and "bands" in report["refused"][0][1]


def test_tile_already_labeled_as_another_class_is_refused(tmp_path):
    tiles, previews, labeled = tmp_path / "tiles", tmp_path / "to_label", tmp_path / "labeled_s2"
    tiles.mkdir()
    reference_tile(tiles / f"{FIRE_TILE}.png")
    labeling.make_previews([str(tiles)], str(previews))
    sort_preview(previews, FIRE_TILE, "fire")
    labeling.add_labeled_tiles(str(previews), [str(tiles)], str(labeled))
    shutil.move(str(previews / "fire" / f"{FIRE_TILE}.jpg"), str(previews / "smoke" / f"{FIRE_TILE}.jpg"))

    report = labeling.add_labeled_tiles(str(previews), [str(tiles)], str(labeled))

    assert report["added"] == []
    assert report["refused"][0][1] == "already in the labeled folder as fire"


def test_smoke_tile_shares_a_place_with_the_same_geohash():
    assert dataset_spec.place_geohash(f"yes/smoke_{FIRE_TILE}.png") == FIRE_TILE[:12]
    assert splits.group_key(f"yes/smoke_{FIRE_TILE}.png") == splits.group_key(f"no/{BEFORE_TILE}.png")
    assert splits.group_key("yes/smoke_12.tif") == "file:yes/smoke_12.tif"
    assert preprocess.image_group(f"smoke_{FIRE_TILE}.png") == "smoke"


def test_shortcut_check_flags_classes_stored_differently(tmp_path):
    images = []
    for i in range(10):
        fire = tmp_path / f"fire_{i}.png"
        reference_tile(fire)
        neither = tmp_path / f"neither_{i}.jpg"
        cv2.imwrite(str(neither), np.full((256, 256, 3), 100 + i, dtype=np.uint8))
        images += [(str(fire), "fire"), (str(neither), "neither")]

    assert dataset_audit.shortcut_check(images)["shortcut"] is True


def test_shortcut_check_passes_when_classes_are_stored_the_same(tmp_path):
    images = []
    for i in range(10):
        for label in ("fire", "neither"):
            path = tmp_path / f"{label}_{i}.png"
            reference_tile(path, value=1500 + 50 * i)
            images.append((str(path), label))

    assert dataset_audit.shortcut_check(images)["shortcut"] is False
