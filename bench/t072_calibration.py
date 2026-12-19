"""Calibration reproductible CPU, clé dev publique."""
import argparse
import json
from pathlib import Path

import torch

from p2pinfer.calibration import CUT, SEED, calibrate, verify_dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cut", type=int, default=CUT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = calibrate(args.seed, args.cut)
    verified = verify_dev(report, args.seed, args.cut)
    report.update(torch=torch.__version__, delta_ppl=verified.delta_ppl, passed=verified.passed)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
    if not verified.passed:
        raise SystemExit("Profil refusé")


if __name__ == "__main__":
    main()
