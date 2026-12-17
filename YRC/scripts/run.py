"""Prepare, train and run inference for one ZS-DeconvNet YRC observation."""

import argparse
import re
import sys
from pathlib import Path

from train import PROFILES, YRC, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--stage", choices=("prepare", "train", "all"), default="all")
    parser.add_argument("--run-id", help="Optional suffix for a separate smoke run, such as gpu")
    args = parser.parse_args()
    if args.run_id and (args.profile != "smoke" or not re.fullmatch(r"[a-z0-9_]+", args.run_id)):
        parser.error("--run-id requires the smoke profile and a lowercase alphanumeric suffix")
    if not re.fullmatch(r"[a-z0-9_]+", args.case):
        parser.error("case must be a manifest key containing lowercase letters, digits or underscores")
    run_folder = f"{args.profile}-{args.run_id}" if args.run_id else args.profile
    out = YRC / "results" / run_folder / args.case
    if args.stage in ("prepare", "all"):
        sys.path.insert(0, str(YRC))
        from preprocessing import prepare

        print(f"Preparing {args.case} in {out}", flush=True)
        prepare(args.shared.resolve(), out, args.case, args.profile == "smoke")
    if args.stage in ("train", "all"):
        print(f"Training {args.case} with profile {args.profile} on {args.device}", flush=True)
        run_training(out, args.profile, args.device)
        print(f"Verified training and inference outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
