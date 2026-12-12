"""Comparable dataset: reference format, download, labelling, audit and external evaluation."""
import csv
import os

import cv2
import numpy as np
import onnx
import pygeohash as pgh
import pytest
from onnx import TensorProto, helper
from PIL import Image

import dataset_audit
import dataset_spec
import fetch
import inference
import labeled_data
import preprocess
import splits

NIR, RED, GREEN, BLUE = 4000, 3000, 2000, 1000


# --- reference format -------------------------------------------------------

def reference_tile(path, size=dataset_spec.TILE_PIXELS):
    stored = np.zeros((size, size, 4), dtype=np.uint16)
    stored[...] = (NIR, RED, GREEN, BLUE)
    preprocess.write_stored_bands(str(path), stored)


def test_tile_names_carry_geohash_and_date():
    name = dataset_spec.tile_name("gxbrfxbzypup", "2024-08-05T17:59:00Z")

    assert name == "gxbrfxbzypup_20240805"
    assert dataset_spec.parse_tile_name(f"/x/{name}.png") == "gxbrfxbzypup"
    assert dataset_spec.parse_tile_name("yes/gxbrfxbzypup.tiff") == "gxbrfxbzypup"
    assert dataset_spec.parse_tile_name("yes/smoke_12.tif") is None


def test_reference_tile_matches_reference_format(tmp_path):
    path = tmp_path / "gxbrfxbzypup_20240805.png"
    reference_tile(path)

    info = dataset_spec.describe(str(path))

    assert info["dtype"] == "uint16" and info["bands"] == 4
    assert dataset_spec.differences(info) == {}


def test_old_style_tile_is_reported_as_different(tmp_path):
    # Like the current data: 8-bit PNG content saved under a .tiff name
    path = tmp_path / "gxbrfxbzypup.tiff"
    Image.fromarray(np.full((512, 512, 4), 255, dtype=np.uint8)).save(path, format="PNG")

    found = dataset_spec.differences(dataset_spec.describe(str(path)))

    assert set(found) == {"dtype", "extension", "clipped"}


def test_16_bit_tiles_keep_their_values_and_band_order(tmp_path):
    path = tmp_path / "tile.png"
    reference_tile(path, size=8)

    image = preprocess.read_image(str(path))

    assert image.dtype == np.uint16
    np.testing.assert_array_equal(image[0, 0], [BLUE, GREEN, RED, NIR])


def test_fusion_does_not_wrap_16_bit_values():
    img = np.zeros((4, 4, 4), dtype=np.uint16)
    img[...] = (BLUE, GREEN, RED, NIR)

    fused = preprocess.rgb_nir_fusion(img, technique="enhanced_red", alpha=0.5)

    assert fused.dtype == np.uint16
    np.testing.assert_array_equal(fused[0, 0], [BLUE, GREEN, (RED + NIR) // 2])


def test_hsv_fusion_does_not_wrap_8_bit_values():
    img = np.full((4, 4, 4), 200, dtype=np.uint8)  # bright grey, NIR 200

    fused = preprocess.rgb_nir_fusion(img, technique="hsv")

    # (200 + 200) / 2 = 200; an 8-bit sum would wrap to (144) / 2 = 72
    assert fused.max() == 200


# --- download -------------------------------------------------------------

def make_location(lon=-120.5, lat=38.2):
    return fetch.Location([lon, lat], time={"from": "2024-08-05T17:59:00Z",
                                            "to": "2024-08-07T17:59:00Z"})


def test_geohash_uses_latitude_and_longitude_in_the_right_order():
    latitude, longitude = pgh.decode(make_location(lon=-120.5, lat=38.2).geohash)

    assert latitude == pytest.approx(38.2, abs=0.01)
    assert longitude == pytest.approx(-120.5, abs=0.01)


def test_far_apart_fires_at_the_same_latitude_get_different_names():
    # Used to collide: any longitude beyond +/-90 was clamped to "latitude 90"
    assert make_location(lon=116.0, lat=-32.1).geohash != make_location(lon=151.0, lat=-32.1).geohash


def test_request_asks_for_the_reference_format():
    request = fetch.build_process_request(make_location())
    script = request["evalscript"]

    assert '["B08", "B04", "B03", "B02"]' in script
    assert 'units: "DN"' in script and 'sampleType: "UINT16"' in script
    assert "2.5" not in script  # no gain, so nothing is clipped
    assert "return [sample.B08, sample.B04, sample.B03, sample.B02];" in script
    assert request["output"]["width"] == request["output"]["height"] == 512
    assert request["output"]["responses"] == [
        {"identifier": "default", "format": {"type": "image/png"}}]


def test_time_offset_moves_the_capture_window():
    request = fetch.build_process_request(make_location(), time_offset_days=-60)

    window = request["input"]["data"][0]["dataFilter"]["timeRange"]
    assert window == {"from": "2024-06-06T17:59:00Z", "to": "2024-06-08T17:59:00Z"}


class FakeResponse:
    def __init__(self, content_type):
        self.headers = {"Content-Type": content_type}
        self.content = b"\x89PNG fake"


@pytest.mark.parametrize("content_type, extension", [
    ("image/png", "png"), ("image/tiff; charset=x", "tiff")])
def test_write_image_names_the_file_and_records_it(tmp_path, monkeypatch, content_type, extension):
    monkeypatch.setattr(fetch, "get_firms_dir", lambda: str(tmp_path / "firms"))
    location = make_location()
    request = fetch.build_process_request(location, time_offset_days=-60)
    manifest = tmp_path / "manifest.csv"

    written = fetch.write_image(FakeResponse(content_type), request, fetch.Source.FIRMS,
                                location=location, time_offset_days=-60,
                                manifest_path=str(manifest))

    assert os.path.basename(written) == f"{location.geohash}_20240606.{extension}"
    with open(manifest) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["file"] == os.path.basename(written)
    assert row["role"] == "before_event" and row["time_offset_days"] == "-60"
    assert (row["lon"], row["lat"]) == ("-120.5", "38.2")
    assert row["bands"] == "B08|B04|B03|B02" and row["sample_type"] == "UINT16"


def test_sen2fire_converter_writes_the_reference_format(tmp_path):
    scene = tmp_path / "in" / "scene1"
    scene.mkdir(parents=True)
    # 12 bands of reflectance (0-1); band k holds k / 100
    image = np.stack([np.full((512, 512), k / 100, np.float32) for k in range(12)])
    label = np.zeros((512, 512))
    label[0, 0] = 1
    np.savez(scene / "patch.npz", image=image, label=label)

    fetch.convert_sen2fire_labeled(root_dir=str(tmp_path / "in"), output_dir=str(tmp_path / "out"),
                                   use_nir=True)

    out = preprocess.read_image(str(tmp_path / "out" / "yes" / "scene1_patch.png"))
    assert out.dtype == np.uint16
    # Blue = band index 1, Green = 2, Red = 3, NIR = 7, as reflectance x 10000
    np.testing.assert_array_equal(out[0, 0], [100, 200, 300, 700])


# --- grouping and labels ----------------------------------------------------

def test_captures_of_one_place_on_different_dates_share_a_split_group():
    assert splits.group_key("yes/gxbrfxbzypup_20240805.png") == \
        splits.group_key("no/gxbrfxbzypup_20240606.png") == \
        splits.group_key("no/gxbrfxbzypup.tiff")


def test_dated_tiles_are_reported_in_the_other_group():
    assert preprocess.image_group("gxbrfxbzypup_20240805.png") == "other"
    assert preprocess.image_group("smoke_12.tif") == "smoke"


def test_labels_come_from_folder_and_name(tmp_path):
    for name in ("yes/smoke_1.png", "yes/gxbrfxbzypup.png", "yes/haze_1.png", "no/haze_2.png",
                 "no/notes.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")

    found = {os.path.relpath(p, tmp_path): label
             for p, label in labeled_data.list_labeled_images(str(tmp_path))}

    assert found == {"yes/smoke_1.png": "smoke", "yes/gxbrfxbzypup.png": "fire",
                     "no/haze_2.png": "neither"}


# --- audit -------------------------------------------------------------------

def write_dataset(root, comparable):
    """12 images per class. Not comparable: each class has its own size and file type."""
    rng = np.random.default_rng(0)
    layout = {"fire": ("yes", "fire"), "smoke": ("yes", "smoke"), "neither": ("no", "clear")}
    for label, (folder, prefix) in layout.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        for i in range(12):
            if comparable or label == "neither":
                size, ext = 32, "png"
            else:
                size, ext = (48, "png") if label == "fire" else (24, "jpg")
            pixels = rng.integers(0, 200, (size, size, 3), dtype=np.uint8)
            cv2.imwrite(str(root / folder / f"{prefix}_{i}.{ext}"), pixels)


def test_audit_finds_the_file_format_shortcut(tmp_path):
    write_dataset(tmp_path, comparable=False)

    report = dataset_audit.audit(str(tmp_path), class_target=20)

    test = report["shortcut_test"]
    assert test["shortcut"] is True
    assert test["format_only_recall"]["fire"] == test["format_only_recall"]["smoke"] == 1.0
    assert report["class_targets"]["fire"] == {"count": 12, "target": 20, "missing": 8}
    assert "SHORTCUT" in dataset_audit.format_report(report)


def test_audit_passes_a_comparable_dataset(tmp_path):
    write_dataset(tmp_path, comparable=True)

    report = dataset_audit.audit(str(tmp_path))

    assert report["shortcut_test"]["shortcut"] is False


# --- external evaluation ----------------------------------------------------

def tiny_onnx_model(path):
    """A stand-in model: the class probabilities are the softmax of the mean of each channel."""
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["x"], ["m"], axes=[1, 2], keepdims=0),
         helper.make_node("Softmax", ["m"], ["y"], axis=1)],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 224, 224, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_evaluate_folder_scores_a_labeled_folder(tmp_path):
    write_dataset(tmp_path / "external", comparable=True)
    model = tmp_path / "model.onnx"
    tiny_onnx_model(model)
    output = tmp_path / "report.json"

    report = inference.evaluate_folder(str(tmp_path / "external"), str(model), output_path=str(output))

    assert report["images"] == 36 and report["skipped"] == 0
    assert np.array(report["confusion_matrix"]).sum() == 36
    assert set(report["per_class"]) == {"fire", "smoke", "neither"}
    assert sum(g["count"] for g in report["per_group"].values()) == 36
    assert output.exists()


def test_predict_classifies_every_image_in_a_folder(tmp_path):
    write_dataset(tmp_path / "data", comparable=True)
    model = tmp_path / "model.onnx"
    tiny_onnx_model(model)

    results = inference.predict(str(tmp_path / "data" / "yes"), str(model))

    assert len(results) == 24
    assert all(r["prediction"] in ("fire", "smoke", "neither") for r in results)
