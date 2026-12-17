from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import decode, recover_background, cases


def test_decode_preserves_unclipped_uint16_counts():
    np.testing.assert_array_equal(
        decode(np.array([[0, 16], [1600, 65520]], dtype=np.float32)),
        np.array([[0, 1], [100, 4095]], dtype=np.uint16),
    )


def test_decode_rejects_unverified_storage_units():
    with pytest.raises(ValueError):
        decode(np.array([[0, 17]], dtype=np.float32))


def test_background_uses_only_unclipped_pixels():
    raw = np.array([[1200, 1248], [2000, 2200]], dtype=np.float32)
    corrected = np.maximum(raw - 1300.25, 0)
    assert recover_background(raw, corrected) == 1300.25 / 16
    corrected[1, 0] = 3
    with pytest.raises(ValueError):
        recover_background(raw, corrected)


def test_fixed_dataset_has_six_real_and_four_synthetic_cases():
    assert set(cases) == {
        "ex391_z6_c0", "ex391_z6_c1", "ex43_z0_c0", "ex43_z0_c1",
        "ex9796_z0_c0", "ex9796_z0_c1", "dev_puncta_lowsnr",
        "dev_puncta_medsnr", "dev_rims_lowsnr", "dev_rims_medsnr",
    }
