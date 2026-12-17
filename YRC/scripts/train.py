"""Launch the released 2D training and inference scripts on a prepared case."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import tifffile


YRC = Path(__file__).resolve().parents[1]
UPSTREAM = YRC.parent / "Python_MATLAB_Codes" / "train_inference_python"
PROFILES = ("smoke", "prototype", "paper")
SEED = 0
PIXEL_UM = 0.12758
WEIGHTS_DIR = "pairs_twostage_Unet_Hess0.02"


def load_profile(name, device="cpu"):
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name}")
    profile = json.loads((YRC / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    if name == "smoke" and device == "gpu":
        profile["batch_size"] = load_profile("prototype")["batch_size"]
    return profile


def train_args(out, profile, device):
    data = out.as_posix()
    return [
        "--data_dir", data + "/", "--folder", "pairs",
        "--test_images_path", data + "/raw.tif",
        "--save_weights_dir", data + "/weights",
        "--otf_or_psf_path", data + "/psf.tif",
        "--psf_src_mode", "1", "--dxypsf", str(PIXEL_UM),
        "--dx", str(PIXEL_UM / 2), "--dy", str(PIXEL_UM / 2),
        "--gpu_id", "0" if device == "gpu" else "-1",
        "--mixed_precision_training", "1" if device == "gpu" else "0",
        *[part for key, value in profile.items() for part in ("--" + key, str(value))],
    ]


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Upstream script changed near {old!r}")
    return source.replace(old, new, 1)


def instrument(source, stage):
    """Add diagnostics to a transient copy of the pinned script."""
    source = _replace_once(
        source,
        "import tensorflow as tf\n",
        "import tensorflow as tf\n"
        "import random\n"
        "random.seed(int(os.environ['ZS_SEED']))\n"
        "np.random.seed(int(os.environ['ZS_SEED']))\n"
        "tf.random.set_seed(int(os.environ['ZS_SEED']))\n"
        "if bool(tf.config.list_physical_devices('GPU')) != (os.environ['ZS_DEVICE'] == 'gpu'):\n"
        "    raise RuntimeError('TensorFlow GPU visibility does not match the requested device')\n",
    )
    if stage == "infer":
        # Preserve the visibility and precision settings passed before TensorFlow import.
        source = _replace_once(source, 'os.environ["CUDA_VISIBLE_DEVICES"] = \'0\'\n', "")
        source = _replace_once(
            source, 'os.environ["TF_ENABLE_AUTO_MIXED_PRECISION"] = \'1\'\n', ""
        )
        source = _replace_once(
            source,
            "    output_dec = np.uint16(1e4",
            "    tiff.imwrite(save_path + 'dec_float.tif', output_dec, dtype='float32')\n"
            "    tiff.imwrite(save_path + 'den_float.tif', output_den, dtype='float32')\n"
            "    output_dec = np.uint16(1e4",
        )
    elif stage == "train":
        source = _replace_once(
            source, "psf_g = psf_g/np.sum(psf_g)\n    \n# save",
            "psf_g = psf_g/np.sum(psf_g)\n"
            "np.save(save_weights_path+'psf_effective.npy', np.squeeze(psf_g))\n"
            "\n# save",
        )
        source = _replace_once(
            source,
            "    loss_generator = g.train_on_batch(x=input_g, y=[gt_g,gt_g])",
            "    loss_generator = g.train_on_batch(x=input_g, y=[gt_g,gt_g])\n"
            "    if not np.all(np.isfinite(loss_generator)):\n"
            "        raise RuntimeError(f'Nonfinite upstream loss at step {it + 1}: {loss_generator}')",
        )
    source += (
        "\nif os.environ['ZS_DEVICE'] == 'gpu':\n"
        "    try:\n"
        "        peak = tf.config.experimental.get_memory_info('GPU:0')['peak']\n"
        "    except (AttributeError, ValueError, RuntimeError) as exc:\n"
        "        print('GPU memory peak unavailable:', exc)\n"
        "    else:\n"
        "        print('gpu_peak_bytes:', peak)\n"
    )
    return source


def check_image(array, shape, name):
    if array.shape != shape or not np.isfinite(array).all() or np.ptp(array) <= 0:
        raise ValueError(f"{name} needs a finite nonconstant image of shape {shape}")


@contextmanager
def gpu_lock(device):
    if device != "gpu":
        yield
        return
    lock = YRC / "results" / ".gpu-active"
    try:
        lock.mkdir(parents=True)
    except FileExistsError as exc:
        raise RuntimeError(f"Another YRC GPU job holds {lock}") from exc
    try:
        yield
    finally:
        lock.rmdir()


def _run_stage(name, filename, args, out, env):
    with tempfile.TemporaryDirectory(prefix=f"zs_{name}_") as temporary:
        script = Path(temporary) / filename
        source = (UPSTREAM / filename).read_text(encoding="utf-8")
        script.write_text(instrument(source, name), encoding="utf-8")
        command = [sys.executable, "-B", "-u", str(script), *args]
        (out / f"{name}_args.json").write_text(json.dumps(args, indent=2), encoding="utf-8")
        log = out / f"{name}.log"
        timer = time.monotonic()
        with log.open("wb") as handle:
            result = subprocess.run(command, cwd=UPSTREAM, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])
            raise RuntimeError(f"ZS-DeconvNet {name} exited {result.returncode}. See {log}\n{tail}")
        return time.monotonic() - timer


def _verify_losses(log, steps):
    text = log.read_text(encoding="utf-8", errors="replace")
    rows = re.findall(r"^(\d+) it: .*?denoise_loss = (\S+), deconv_loss = (\S+)", text, re.M)
    if [int(row[0]) for row in rows] != list(range(1, steps + 1)):
        raise RuntimeError(f"Missing loss records in {log}")
    if not all(math.isfinite(float(x)) for row in rows for x in row[1:]):
        raise RuntimeError(f"Nonfinite losses in {log}")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _weight_digest(path):
    """Hash Keras weight values, independently of HDF5 file metadata."""
    import h5py

    digest = hashlib.sha256()
    count = 0

    def add_weight(name, item):
        nonlocal count
        if isinstance(item, h5py.Dataset):
            values = item[()]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite model weights at {name} in {path}")
            digest.update(name.encode("utf-8"))
            digest.update(values.tobytes())
            count += 1

    with h5py.File(path, "r") as handle:
        handle.visititems(add_weight)
    if not count:
        raise ValueError(f"No weights in {path}")
    return digest.hexdigest()


def _gpu_peak(log):
    match = re.search(r"^gpu_peak_bytes: (\d+)", log.read_text(encoding="utf-8", errors="replace"), re.M)
    return int(match[1]) if match else None


def run_training(out, profile_name, device):
    out = out.resolve()
    profile = load_profile(profile_name, device)
    steps = profile["iterations"]
    required = ("metadata.json", "raw.tif", "psf.tif", "pairs/input", "pairs/gt")
    if any(not (out / name).exists() for name in required):
        raise ValueError(f"Prepare the case before training: {out}")
    inputs = {p.name for p in (out / "pairs" / "input").iterdir() if p.is_file()}
    targets = {p.name for p in (out / "pairs" / "gt").iterdir() if p.is_file()}
    if inputs != targets or len(inputs) < max(3, profile["batch_size"]):
        raise ValueError(f"Incomplete training pairs in {out}")
    prep = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    if prep["case"] != out.name or prep["smoke"] is not (profile_name == "smoke"):
        raise ValueError(f"Prepared case or profile mismatch in {out}")
    if prep["pair_count"] != len(inputs) or prep["pixel_size_um"] != PIXEL_UM:
        raise ValueError(f"Prepared pair count or pixel size mismatch in {out}")
    for filename, key in (("raw.tif", "decoded_sha256"), ("psf.tif", "psf_sha256")):
        if prep[key] != _digest(out / filename):
            raise ValueError(f"Prepared image differs from its recorded checksum: {filename}")
    raw = tifffile.imread(out / "raw.tif")
    if list(raw.shape) != prep["shape"]:
        raise ValueError(f"Prepared image shape mismatch in {out}")
    if raw.ndim != 2 or any(n % 16 for n in raw.shape):
        raise ValueError(f"Expected a 2D image with sides divisible by 16: {raw.shape}")
    check_image(raw, raw.shape, "input")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0" if device == "gpu" else "-1"
    env["TF_ENABLE_AUTO_MIXED_PRECISION"] = "1" if device == "gpu" else "0"
    env["PYTHONHASHSEED"] = env["ZS_SEED"] = str(SEED)
    env["ZS_DEVICE"] = device
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(UPSTREAM) + (os.pathsep + inherited if inherited else "")
    weights = out / "weights"
    with gpu_lock(device):
        try:
            weights.mkdir()
        except FileExistsError as exc:
            raise FileExistsError(f"Run artifacts already exist at {weights}. Move them before retrying.") from exc
        train_time = _run_stage(
            "train", "Train_ZSDeconvNet_2D.py", train_args(out, profile, device), out, env
        )
        _verify_losses(out / "train.log", steps)
        weights_path = weights / WEIGHTS_DIR
        checkpoint = weights_path / f"weights_{steps}.h5"
        first_checkpoint = weights_path / "weights_1.h5"
        checkpoint_sha = _digest(checkpoint)
        if _weight_digest(checkpoint) == _weight_digest(first_checkpoint):
            raise RuntimeError("Weights did not change after the first update")
        psf = np.load(weights_path / "psf_effective.npy")
        if psf.ndim != 2 or not np.isfinite(psf).all() or not np.isclose(psf.sum(), 1.0, atol=1e-6):
            raise ValueError("The effective training PSF is invalid")
        center = tuple(size // 2 for size in psf.shape)
        if (any(size < 3 or size % 2 == 0 for size in psf.shape)
                or np.any(psf < 0)
                or not np.isclose(psf[center], psf.max(), rtol=1e-5)):
            raise ValueError("The effective training PSF must be nonnegative and centered")
        infer_time = _run_stage(
            "infer", "Infer_2D.py",
            ["--input_dir", (out / "raw.tif").as_posix(), "--load_weights_path", checkpoint.as_posix()],
            out, env,
        )
        for filename, scale in (("dec_float.tif", 2), ("den_float.tif", 1)):
            prediction = tifffile.imread(weights_path / "Inference" / filename)
            check_image(prediction, tuple(n * scale for n in raw.shape), filename)
            tifffile.imwrite(out / filename, prediction)
        metadata = {
            "profile": profile_name,
            "device": device,
            "seed": SEED,
            "checkpoint": checkpoint.relative_to(out).as_posix(),
            "checkpoint_sha256": checkpoint_sha,
            "training_seconds": train_time,
            "inference_seconds": infer_time,
            "native_pixel_um": PIXEL_UM / 2,
            "training_gpu_peak_bytes": _gpu_peak(out / "train.log"),
            "inference_gpu_peak_bytes": _gpu_peak(out / "infer.log"),
        }
        (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
