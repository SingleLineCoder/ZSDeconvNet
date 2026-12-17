"""Compare raw and ZS 2D predictions on the observation grid."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

YRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YRC))
from preprocessing import PIXEL_SIZE_UM, cases, decode

PROFILE_LABELS = {
    "smoke": "CPU SMOKE | 10 steps per model | Verification only",
    "smoke-gpu": "GPU SMOKE | 10 steps per model | Verification only",
    "prototype": "PROTOTYPE | 1,000 steps per model | Preliminary results",
    "paper": "PAPER DEFAULTS | 50,000 steps per model",
}


def require_plane(image):
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite XY image")


def area_mean(native, shape):
    require_plane(native)
    rows, cols = shape
    if native.shape != (2 * rows, 2 * cols):
        raise ValueError(f"Expected 2x native geometry for {shape}, got {native.shape}")
    return native.reshape(rows, 2, cols, 2).mean(axis=(1, 3), dtype=np.float32)


def write_stack(path, images, pixel_size):
    images = np.asarray(images, dtype=np.float32)
    axes = "CYX" if images.ndim == 3 else "YX"
    tifffile.imwrite(path, images, imagej=True, photometric="minisblack",
                     resolution=(1 / pixel_size, 1 / pixel_size),
                     metadata={"unit": "um", "axes": axes})


def minmax(image):
    image = np.asarray(image, dtype=np.float32)
    width = np.ptp(image)
    return (image - image.min()) / width if width else np.zeros_like(image)


def scores(measured, reference, calculate_ssim, torch):
    measured, reference = minmax(measured), minmax(reference)
    mse = float(np.mean((measured.astype(np.float64) - reference) ** 2))
    psnr = -10 * math.log10(mse) if mse else float("inf")
    ssim = calculate_ssim(torch.from_numpy(measured)[None, None],
                          torch.from_numpy(reference)[None, None])
    return psnr, ssim


def display_scale(image):
    lo, hi = np.percentile(image, [0.5, 99.5])
    if lo == hi:
        return minmax(image)
    return np.clip((image - lo) / (hi - lo), 0, 1)


def plot_losses(log, output, case, profile):
    pattern = r"^(\d+) it: .*?denoise_loss = (\S+), deconv_loss = (\S+)"
    records = re.findall(pattern, log.read_text(encoding="utf-8", errors="replace"), re.M)
    if not records:
        return
    steps, denoising, deconvolution = np.asarray(records, dtype=float).T
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(steps, denoising, label="Denoising")
    ax.plot(steps, deconvolution, label="Deconvolution")
    ax.set(xlabel="Optimization step", ylabel="Training loss", title=f"{case} | {profile}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / f"{case}_loss.png", dpi=160)
    plt.close(fig)


def build_report(shared, run_root, profile):
    shared, run_root = Path(shared).resolve(), Path(run_root).resolve()
    # Run with the original project Python for the existing scientific metrics.
    sys.path.insert(0, str(shared.parent.parent))
    import torch
    from deblursdi.utils.eval_suite import subpixel_fwhm_metrics
    from deblursdi.utils.metrics import calculate_ssim

    output = run_root / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    fields = [
        "case", "profile", "status", "deblursdi", "raw_norm_psnr_db", "raw_norm_ssim",
        "zs_denoised_norm_psnr_db", "zs_denoised_norm_ssim", "zs_deconvolved_norm_psnr_db",
        "zs_deconvolved_norm_ssim", "fwhm_puncta_raw_px", "fwhm_puncta_dec_px",
        "fwhm_n_peaks_raw", "fwhm_n_peaks_dec",
    ]
    rows, real = [], {}
    for case, emission in cases.items():
        folder = run_root / case
        den_path = folder / "den_float.tif"
        dec_path = folder / "dec_float.tif"
        row = {"case": case, "profile": profile, "status": "Pending ZS inference",
               "deblursdi": "Pending baseline"}
        rows.append(row)
        if emission is not None:
            case_group, channel = case.rsplit("_", 1)
            raw = tifffile.imread(shared / "real_yrc_multichannel" / case_group / f"{case}_raw.tif")
            real.setdefault(case_group, {})[channel] = (raw, None, None, None)
        if (folder / "train.log").is_file():
            plot_losses(folder / "train.log", output, case, profile)
        training_path = folder / "training.json"
        if not all(path.is_file() for path in (den_path, dec_path, training_path)):
            continue
        training = json.loads(training_path.read_text(encoding="utf-8"))
        expected_profile = "smoke" if profile == "smoke-gpu" else profile
        if training.get("profile") != expected_profile:
            raise ValueError(f"{case}: prediction profile does not match {profile}")
        if emission is None:
            raw = tifffile.imread(shared / "synthetic_dev" / case / "y_raw.tif")
        staged_raw = tifffile.imread(folder / "raw.tif")
        require_plane(staged_raw)
        if not np.array_equal(staged_raw, decode(raw)):
            raise ValueError(f"{case}: staged raw image differs from decoded shared input")
        den, dec = tifffile.imread(den_path), tifffile.imread(dec_path)
        require_plane(den)
        if den.shape != staged_raw.shape:
            raise ValueError(f"{case}: denoised image does not match raw geometry")
        matched = area_mean(dec, staged_raw.shape)
        if not all(np.ptp(image) for image in (den, dec, matched)):
            raise ValueError(f"{case}: ZS output is constant")
        write_stack(folder / "dec_matched.tif", matched, PIXEL_SIZE_UM)
        row["status"] = "ZS inference complete"
        if emission is not None:
            real[case_group][channel] = (raw, den, matched, dec)
            metrics = subpixel_fwhm_metrics(minmax(raw), minmax(matched), PIXEL_SIZE_UM * 1000)
            row.update({key: value for key, value in metrics.items() if key in fields})
        else:
            gt = tifffile.imread(shared / "synthetic_dev" / case / "x_gt_raw.tif")
            require_plane(gt)
            if gt.shape != staged_raw.shape:
                raise ValueError(f"{case}: synthetic ground truth has incompatible geometry")
            for label, image in (("raw", staged_raw), ("zs_denoised", den), ("zs_deconvolved", matched)):
                row[f"{label}_norm_psnr_db"], row[f"{label}_norm_ssim"] = scores(
                    image, gt, calculate_ssim, torch
                )

    for case_group, channels in real.items():
        fig, axes = plt.subplots(2, 4, figsize=(11, 6))
        for i, (channel, (raw, den, matched, dec)) in enumerate(sorted(channels.items())):
            axes[i, 0].set_ylabel(channel)
            for j, (image, label) in enumerate(zip(
                (raw, den, matched, None),
                ("Raw", "ZS denoised", "ZS deconvolved, matched", "DeBlurSDI"),
            )):
                ax = axes[i, j]
                ax.set_title(label)
                ax.set_xticks([])
                ax.set_yticks([])
                if image is None:
                    ax.text(0.5, 0.5, "Pending", ha="center", va="center", transform=ax.transAxes)
                else:
                    ax.imshow(display_scale(image), cmap="gray", vmin=0, vmax=1,
                              interpolation="nearest")
        fig.suptitle(f"{PROFILE_LABELS[profile]}\n{case_group} | Full field at {PIXEL_SIZE_UM} um/pixel")
        fig.tight_layout()
        fig.savefig(output / f"{case_group}.png", dpi=160)
        plt.close(fig)
        if all(images[3] is not None for images in channels.values()):
            channel_images = list(zip(*(images for _, images in sorted(channels.items()))))
            write_stack(output / f"{case_group}_denoised.tif", channel_images[1], PIXEL_SIZE_UM)
            write_stack(output / f"{case_group}_deconvolved_matched.tif", channel_images[2], PIXEL_SIZE_UM)
            native = channel_images[3]
            write_stack(output / f"{case_group}_deconvolved_native.tif", native, PIXEL_SIZE_UM / 2)
            green, magenta = (display_scale(image) for image in native)
            plt.imsave(output / f"{case_group}_deconvolved_overlay.png",
                       np.stack((magenta, green, magenta), axis=-1))

    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fields)
        table.writeheader()
        table.writerows(rows)

    def cell(value):
        if isinstance(value, float):
            return f"{value:.4g}" if not math.isnan(value) else ""
        return str(value)

    header = "| " + " | ".join(fields) + " |"
    separator = "| " + " | ".join("---" for _ in fields) + " |"
    data = ["| " + " | ".join(cell(row.get(key, "")) for key in fields) + " |" for row in rows]
    intro = (
        f"# ZS-DeconvNet comparison\n\n**{PROFILE_LABELS[profile]}**\n\n"
        "Deconvolved predictions were averaged over nonoverlapping 2 x 2 blocks for matched-grid evaluation. "
        "Native reconstructions are retained separately. Whole-field panels stretch each image at its "
        "0.5th and 99.5th percentiles. Green denotes c0 and magenta denotes c1 in the overlay. "
        "Synthetic PSNR and SSIM compare spatial structure after independent min-max normalization of "
        "prediction and ground truth. These scores do not assess radiometric recovery. Real-image puncta "
        "widths use affine-normalized images and the original DeBlurSDI evaluator. Widths are descriptive "
        "because real ground truth is unavailable. Blank entries indicate unavailable measurements.\n\n"
    )
    (output / "results.md").write_text(intro + "\n".join([header, separator, *data]) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILE_LABELS, required=True)
    args = parser.parse_args()
    print(build_report(args.shared, YRC / "results" / args.profile, args.profile))


if __name__ == "__main__":
    main()
