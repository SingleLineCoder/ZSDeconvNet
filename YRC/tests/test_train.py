import sys
from pathlib import Path

import numpy as np
import pytest

YRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YRC / "scripts"))
from train import UPSTREAM, _weight_digest, check_image, instrument, load_profile, train_args


def test_training_command_matches_release_defaults(tmp_path):
    profile = load_profile("prototype")
    args = train_args(tmp_path, profile, "gpu")
    assert args[args.index("--iterations") + 1] == "1000"
    assert args[args.index("--batch_size") + 1] == "4"
    assert args[args.index("--dx") + 1] == "0.06379"
    assert args[args.index("--dxypsf") + 1] == "0.12758"
    assert args[args.index("--folder") + 1] == "pairs"
    assert args[args.index("--test_interval") + 1] == "1000"


@pytest.mark.parametrize(("device", "batch_size"), [("cpu", "1"), ("gpu", "4")])
def test_smoke_uses_device_batch_size(tmp_path, device, batch_size):
    profile = load_profile("smoke", device)
    args = train_args(tmp_path, profile, device)
    assert args[args.index("--iterations") + 1] == "10"
    assert args[args.index("--batch_size") + 1] == batch_size


def test_cpu_instrumentation_preserves_inference_and_captures_float():
    original = (UPSTREAM / "Infer_2D.py").read_text(encoding="utf-8")
    source = instrument(original, "infer")
    compile(source, "<infer>", "exec")
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = \'0\'' not in source
    assert source.index('dec_float.tif') < source.index("output_dec = np.uint16")
    assert "p.load_weights(load_weights_path)" in source


def test_training_instrumentation_compiles():
    original = (UPSTREAM / "Train_ZSDeconvNet_2D.py").read_text(encoding="utf-8")
    source = instrument(original, "train")
    compile(source, "<train>", "exec")
    assert "psf_effective.npy" in source
    assert "loss_generator = g.train_on_batch" in source


@pytest.mark.parametrize("array", [np.zeros((4, 4)), np.full((4, 4), np.nan), np.arange(6)])
def test_invalid_prediction_fails(array):
    with pytest.raises(ValueError):
        check_image(array, (4, 4), "test")


def test_weight_digest_tracks_values_not_file_attributes(tmp_path):
    h5py = pytest.importorskip("h5py")
    checkpoint = tmp_path / "weights.h5"
    with h5py.File(checkpoint, "w") as handle:
        handle.create_dataset("dense/kernel", data=[1.0, 2.0])
    first = _weight_digest(checkpoint)
    with h5py.File(checkpoint, "r+") as handle:
        handle.attrs["created"] = "later"
    assert first == _weight_digest(checkpoint)
    with h5py.File(checkpoint, "r+") as handle:
        handle["dense/kernel"][0] = 1.5
    assert first != _weight_digest(checkpoint)
