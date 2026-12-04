"""Split by place and frozen split file (src/splits.py)."""
import json
from collections import Counter

import pytest

import splits

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_dataset():
    """Paths and labels shaped like data/labeled: tiles named by geohash, plus unnamed sets."""
    sources, labels = [], []
    # 20 places; each has a fire tile and a "neither" tile of the same place
    for i in range(20):
        place = "gx" + "bcdefghjkmnpqrstuvw"[i % 19] + "0123456789"[i // 19]
        geohash = place + "zzzzzzzz"
        sources += [f"/data/labeled/yes/{geohash}.tiff", f"/data/labeled/no/{geohash}.tiff"]
        labels += ["fire", "neither"]
    for i in range(60):
        sources.append(f"/data/labeled/yes/smoke_{i}.tif")
        labels.append("smoke")
        sources.append(f"/data/labeled/no/haze_{i}.tif")
        labels.append("neither")
    return sources, labels


def piles_by_group(sources, piles):
    found = {}
    for source, pile in zip(sources, piles):
        found.setdefault(splits.group_key(source), set()).add(pile)
    return found


def test_file_key_is_the_same_locally_and_on_gcs():
    assert splits.file_key("/abs/data/labeled/yes/smoke_1.tif") == "yes/smoke_1.tif"
    assert splits.file_key("labeled/yes/smoke_1.tif") == "yes/smoke_1.tif"


def test_geohash_tiles_are_grouped_by_place():
    # Same 4-character prefix -> same place, whatever the folder or extension
    assert splits.group_key("yes/gxbrfxbzypup.tiff") == splits.group_key("no/gxbrupcrzpfp.png")
    assert splits.group_key("yes/gxbrfxbzypup.tiff") != splits.group_key("yes/grzrzxzrbrux.tiff")
    # Files without a location are their own group
    assert splits.group_key("yes/smoke_1.tif") != splits.group_key("yes/smoke_2.tif")
    assert splits.group_key("no/image_12.jpg") == "file:no/image_12.jpg"


def test_a_place_is_never_in_two_piles(tmp_path):
    sources, labels = make_dataset()

    piles = splits.load_or_create(sources, labels, str(tmp_path / "s.json"), FRACTIONS)

    assert all(len(p) == 1 for p in piles_by_group(sources, piles).values())


def test_each_class_is_split_close_to_70_15_15(tmp_path):
    sources, labels = make_dataset()

    piles = splits.load_or_create(sources, labels, str(tmp_path / "s.json"), FRACTIONS)

    for label in ("fire", "smoke", "neither"):
        counts = Counter(p for p, l in zip(piles, labels) if l == label)
        total = sum(counts.values())
        for pile, share in FRACTIONS.items():
            assert counts[pile] / total == pytest.approx(share, abs=0.06), (label, counts)


def test_split_file_is_reused_unchanged(tmp_path):
    sources, labels = make_dataset()
    split_file = tmp_path / "s.json"
    first = splits.load_or_create(sources, labels, str(split_file), FRACTIONS)
    saved = split_file.read_text()

    # Reversed order, as if files were listed differently: same pile per image
    second = splits.load_or_create(sources[::-1], labels[::-1], str(split_file), FRACTIONS)

    assert second == first[::-1]
    assert split_file.read_text() == saved


def test_new_images_never_move_existing_ones(tmp_path):
    sources, labels = make_dataset()
    split_file = tmp_path / "s.json"
    before = dict(zip(sources, splits.load_or_create(sources, labels, str(split_file), FRACTIONS)))

    known_place = sources[0].replace("zzzzzzzz", "yyyyyyyy")  # same place, new tile
    new_sources = [f"/data/labeled/yes/smoke_new{i}.tif" for i in range(40)]
    all_sources = sources + [known_place] + new_sources
    all_labels = labels + ["fire"] + ["smoke"] * 40
    after = dict(zip(all_sources, splits.load_or_create(all_sources, all_labels, str(split_file), FRACTIONS)))

    assert all(after[s] == pile for s, pile in before.items())
    assert after[known_place] == before[sources[0]]
    # New images get their own validation and test share
    assert {after[s] for s in new_sources} == {"train", "val", "test"}
    history = json.loads(split_file.read_text())["history"]
    assert [h["added"] for h in history] == [len(sources), 41]


def test_resplit_rebuilds_and_keeps_a_backup(tmp_path):
    sources, labels = make_dataset()
    split_file = tmp_path / "s.json"
    splits.load_or_create(sources, labels, str(split_file), FRACTIONS)
    data = json.loads(split_file.read_text())
    data["files"] = {key: "train" for key in data["files"]}
    split_file.write_text(json.dumps(data))

    piles = splits.load_or_create(sources, labels, str(split_file), FRACTIONS, resplit=True)

    assert set(piles) == {"train", "val", "test"}
    assert (tmp_path / "s.json.bak").exists()


def test_same_split_every_time_it_is_built(tmp_path):
    sources, labels = make_dataset()

    a = splits.load_or_create(sources, labels, str(tmp_path / "a.json"), FRACTIONS)
    b = splits.load_or_create(sources, labels, str(tmp_path / "b.json"), FRACTIONS)

    assert a == b
