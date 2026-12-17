"""Generate upstream training pairs serially for all supported cases."""

import argparse
import json
import math
import sys
from pathlib import Path

YRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YRC))
from preprocessing import audit_pairs, cases, prepare, read_case, sha256


def verify_prepared(shared, out, case, smoke):
    _, _, source = read_case(shared, case)
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    for key in ("case", "raw_sha256", "original_sha256", "psf_sha256", "bg", "shape",
                "pixel_size_um", "seed", "storage_divisor"):
        if metadata[key] != source[key]:
            raise ValueError(f"Source metadata changed for {key}")
    expected = 8 if smoke else 20000
    if metadata["smoke"] is not smoke or metadata["pair_count"] != expected:
        raise ValueError("Preparation profile or patch count differs")
    if metadata["mask_count"] < 2 or not math.isfinite(metadata["beta2_variance"]) or metadata["beta2_variance"] <= 0:
        raise ValueError("Background variance record is invalid")
    for filename, key in (("raw.tif", "decoded_sha256"), ("psf.tif", "psf_sha256")):
        if sha256(out / filename) != metadata[key]:
            raise ValueError(f"Checksum mismatch for {filename}")
    audit_pairs(out / "pairs", expected)


def run_batch(shared, root, smoke):
    for index, case in enumerate(cases, 1):
        out = root / case
        progress = f"[{index}/{len(cases)}] {case}"
        if out.exists() or out.is_symlink():
            print(f"{progress}: verifying existing preparation", flush=True)
            try:
                verify_prepared(shared, out, case, smoke)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid existing case at {out}: {exc}") from exc
            print(f"{progress}: verified", flush=True)
        else:
            print(f"{progress}: preparing", flush=True)
            prepare(shared, out, case, smoke)
            print(f"{progress}: complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "prototype"), required=True)
    args = parser.parse_args()
    run_batch(args.shared.resolve(), YRC / "results" / args.profile, args.profile == "smoke")


if __name__ == "__main__":
    main()
