#!/usr/bin/env python3
"""Run Stage 1 1-epoch smoke benchmark and evaluation on the 5,069 verified cohort."""
import pathlib
from . import phase3_full5080_smoke as smoke

verified = smoke.ROOT / "train_verified_manifest.csv"
smoke.TRAIN = verified
smoke.OUTPUT = smoke.SMOKE / "train_verified"

def main():
    smoke.SMOKE.mkdir(parents=True, exist_ok=True)
    smoke.benchmark()
    smoke.evaluate_smoke()

if __name__ == "__main__":
    main()
