from pathlib import Path
import sys

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.report import area_mean, write_stack


def test_area_mean_reduces_each_nonoverlapping_2x2_block():
    native = np.arange(24, dtype=np.float32).reshape(4, 6)
    np.testing.assert_array_equal(
        area_mean(native, (2, 3)),
        np.array([[3.5, 5.5, 7.5], [15.5, 17.5, 19.5]], dtype=np.float32),
    )


def test_area_mean_validates_geometry_and_finiteness():
    with pytest.raises(ValueError, match="geometry"):
        area_mean(np.zeros((4, 5)), (2, 3))
    with pytest.raises(ValueError, match="finite"):
        area_mean(np.full((4, 4), np.nan), (2, 2))


def test_stack_preserves_channels_and_pixel_size(tmp_path):
    stack = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    path = tmp_path / "multi.tif"
    write_stack(path, stack, 0.06379)
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].axes == "CYX"
        assert tif.imagej_metadata["unit"] == "um"
        xres = tif.pages[0].tags["XResolution"].value
        assert xres[1] / xres[0] == pytest.approx(0.06379)
        np.testing.assert_array_equal(tif.asarray(), stack)
