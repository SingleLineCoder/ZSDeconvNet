"""Stage a single YRC plane and run the official MATLAB 2D pair generator."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import tifffile

REPO = Path(__file__).resolve().parents[2]
MATLAB_DIR = REPO / "Python_MATLAB_Codes" / "data_augment_recorrupt_matlab"
GENERATOR_DIR = MATLAB_DIR / "GenData4ZS-DeconvNet"
PIXEL_SIZE_UM = 0.12758
SEED = 0

cases = {
    "ex391_z6_c0": 528, "ex391_z6_c1": 457,
    "ex43_z0_c0": 545, "ex43_z0_c1": 480,
    "ex9796_z0_c0": 545, "ex9796_z0_c1": 480,
    "dev_puncta_lowsnr": None, "dev_puncta_medsnr": None,
    "dev_rims_lowsnr": None, "dev_rims_medsnr": None,
}


def decode(image):
    if (image.ndim != 2 or not np.isfinite(image).all()
            or np.any(image < 0) or np.any(image > 65520) or np.any(image % 16)):
        raise ValueError("Expected one grayscale XY image with 12-bit values stored x16")
    return (image / 16).astype(np.uint16)


def recover_background(raw, corrected):
    if (corrected.shape != raw.shape or not np.isfinite(corrected).all()
            or np.any(corrected < 0) or not np.any(corrected > 0)):
        raise ValueError("Invalid offset-subtracted image")
    positive = corrected > 0
    stored_offset = float(np.median(raw[positive] - corrected[positive]))
    if stored_offset < 0 or not np.allclose(corrected, np.maximum(raw - stored_offset, 0),
                                           rtol=0, atol=0.002):
        raise ValueError("Offset-subtracted image does not match clipping after constant subtraction")
    return stored_offset / 16


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_case(shared, case, dataset=None):
    """Validate inputs without generating any patches."""
    shared = Path(shared).resolve()
    if case not in cases:
        raise ValueError(f"Unknown case {case!r}")
    emission = cases[case]
    original = None
    if emission is None:
        src = shared / "synthetic_dev" / case
        raw_path = src / "y_raw.tif"
        corrected_path = src / "y_offset_sub.tif"
        psf_path = src / "psf_15x15.tif"
    else:
        experiment, plane, channel = case.split("_")
        src = shared / "real_yrc_multichannel" / f"{experiment}_{plane}"
        raw_path = src / f"{case}_raw.tif"
        corrected_path = src / f"{case}_offset_sub.tif"
        psf_path = (shared / "psfs" / "theoretical_2d" /
                    f"psf_BW_NA135_RI1516_em{emission}_px127p58_15x15_2d_15x15.tif")
        dataset = Path(dataset) if dataset else shared.parent.parent / "dataset (2)" / "dataset"
        stem = f"YRCPIR_{experiment[2:]}_p0_{plane}_{channel}_t0.ome.tiff"
        matches = list((dataset / f"YRCPIR_{experiment}").rglob(stem))
        if len(matches) != 1:
            raise ValueError(f"Expected one original YRC TIFF for {case}, found {matches}")
        original = matches[0]
    raw = tifffile.imread(raw_path)
    decoded = decode(raw)
    expected_shape = (256, 256) if emission is None else (512, 512)
    if decoded.shape != expected_shape:
        raise ValueError(f"{case}: expected {expected_shape}, got {decoded.shape}")
    if original is not None and not np.array_equal(tifffile.imread(original).squeeze(), raw):
        raise ValueError(f"{case}: raw TIFF differs from the original YRC TIFF")
    psf = tifffile.imread(psf_path)
    if (psf.shape != (15, 15) or not np.isfinite(psf).all() or np.any(psf < 0)
            or not np.isclose(np.sum(psf), 1.0, atol=1e-6)
            or psf.argmax() != 7 * 15 + 7):
        raise ValueError(f"Invalid centered unit-sum PSF for {case}")
    metadata = {
        "case": case, "raw_path": str(raw_path), "raw_sha256": sha256(raw_path),
        "original_path": str(original) if original else None,
        "original_sha256": sha256(original) if original else None,
        "psf_path": str(psf_path), "psf_sha256": sha256(psf_path),
        "emission_nm": emission, "pixel_size_um": PIXEL_SIZE_UM,
        "bg": recover_background(raw.astype(np.float64), tifffile.imread(corrected_path)),
        "storage_divisor": 16, "seed": SEED, "shape": list(decoded.shape),
        "decoded_percentiles": np.percentile(decoded, [0, 1, 50, 99, 100]).tolist(),
    }
    return decoded, psf_path, metadata


def matlab_quote(path):
    return "'" + str(path).replace("'", "''").replace("\\", "/") + "'"


def audit_pairs(pairs, expected_count):
    inputs = {path.name for path in (pairs / "input").glob("*.tif")}
    targets = {path.name for path in (pairs / "gt").glob("*.tif")}
    if inputs != targets or len(inputs) != expected_count:
        raise ValueError(f"Expected {expected_count} matched MATLAB pairs, got {len(inputs)} inputs and {len(targets)} targets")
    for name in sorted(inputs):
        pair = [tifffile.imread(pairs / side / name) for side in ("input", "gt")]
        if any(image.shape != (128, 128) or image.dtype != np.uint16 or not np.ptp(image)
               for image in pair) or np.array_equal(*pair):
            raise ValueError(f"Invalid or uncorrupted patch pair {name}")


def prepare(shared, out, case, smoke=False):
    """Generate one isolated case, publishing its folder only after validation."""
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Case output already exists: {out}")
    decoded, psf_path, metadata = read_case(shared, case)
    matlab = shutil.which("matlab")
    if matlab is None:
        raise FileNotFoundError("MATLAB executable was not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prep-", dir=out.parent) as temp:
        stage = Path(temp) / "case"
        source = stage / "source"
        matlab_work = Path(temp) / "matlab"
        source.mkdir(parents=True)
        matlab_work.mkdir()
        raw_path = source / "raw.tif"
        tifffile.imwrite(raw_path, decoded, photometric="minisblack")
        shutil.copyfile(psf_path, stage / "psf.tif")
        generator_path = GENERATOR_DIR
        if smoke:
            original = (GENERATOR_DIR / "DataAugmFor2D.m").read_bytes()
            patched, count = re.subn(rb"TotalSegNum = 20000;", b"TotalSegNum = 8;", original)
            if count != 1:
                raise RuntimeError("Could not locate the pinned MATLAB patch count")
            (matlab_work / "DataAugmFor2D.m").write_bytes(patched)
            generator_path = matlab_work
        audit_csv = stage / "noise.csv"
        override = ",1,[0.5,1.5],[10,15],[0.5,1.5],1" if smoke else ""
        script = f"""
cd({matlab_quote(matlab_work)});
addpath({matlab_quote(generator_path)});
addpath(genpath({matlab_quote(MATLAB_DIR / "XxUtils")}));
a = single(XxReadTiffSmallerThan4GB({matlab_quote(raw_path)}));
bg = {metadata['bg']:.17g};
mask = XxNorm(a-bg,0.1,99.9);
mask = XxNorm(imgaussfilt(mask,5));
mask(mask>0.005) = 0;
samples = a(logical(mask) & a~=0);
v = var(samples);
assert(numel(samples)>=2 && isfinite(v) && v>0, 'Invalid background variance');
writematrix([numel(samples) v 0.8*v 1.2*v],{matlab_quote(audit_csv)});
rng({SEED},'twister');
DataAugmFor2D({matlab_quote(source)}, bg{override});
"""
        # Batch scripts invoked by run() change the MATLAB working directory.
        # The explicit cd above directs upstream's relative output to this case.
        script_path = Path(temp) / "prepare_case.m"
        script_path.write_text(script, encoding="utf-8")
        log_path = stage / "matlab.log"
        with log_path.open("w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    [matlab, "-batch", f"run({matlab_quote(script_path)})"],
                    cwd=matlab_work, stdout=log, stderr=subprocess.STDOUT, timeout=3600,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"MATLAB timed out in case {case}") from exc
        if completed.returncode:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-15:])
            raise RuntimeError(f"MATLAB failed for {case}:\n{tail}")
        generated, = (Path(temp) / "your_augmented_datasets").glob("beta1_*")
        expected_count = 8 if smoke else 20000
        audit_pairs(generated, expected_count)
        generated.rename(stage / "pairs")
        raw_path.rename(stage / "raw.tif")
        source.rmdir()
        mask_count, variance, lower, upper = np.loadtxt(audit_csv, delimiter=",")
        metadata.update(smoke=smoke, pair_count=expected_count, mask_count=int(mask_count),
                        beta2_variance=float(variance), beta2_range=[float(lower), float(upper)],
                        decoded_sha256=sha256(stage / "raw.tif"))
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    return metadata
