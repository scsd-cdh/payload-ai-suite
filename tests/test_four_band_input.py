"""4-band mode (--use-nir) only accepts images with a real NIR band (preprocess.prepare_for_model)."""
import numpy as np
import pytest

import preprocess


def image(bands):
    rng = np.random.default_rng(0)
    return rng.integers(1, 255, size=(32, 32, bands), dtype=np.uint8)


def test_four_band_image_keeps_nir_as_fourth_channel():
    img = image(4)
    img[:, :, 3] = np.tile(np.arange(1, 33, dtype=np.uint8), (32, 1))  # NIR: left-to-right ramp

    out = preprocess.prepare_for_model(img, use_nir=True)

    assert out.shape == (224, 224, 4)
    # The 4th channel is the real NIR band (still a left-to-right ramp), not a brightness copy
    assert np.all(np.diff(out[112, :, 3]) >= 0)
    assert out[112, -1, 3] > out[112, 0, 3]


@pytest.mark.parametrize("bands", [1, 3])
def test_image_without_nir_is_rejected_in_four_band_mode(bands):
    img = image(bands)[:, :, 0] if bands == 1 else image(bands)

    with pytest.raises(ValueError, match="needs real Blue, Green, Red and NIR"):
        preprocess.prepare_for_model(img, use_nir=True, source="smoke_1.tif")


def test_rgb_image_still_works_in_three_band_mode():
    out = preprocess.prepare_for_model(image(3), use_nir=False)

    assert out.shape == (224, 224, 3)


def test_four_band_image_is_fused_to_three_channels_without_use_nir():
    out = preprocess.prepare_for_model(image(4), use_nir=False)

    assert out.shape == (224, 224, 3)
