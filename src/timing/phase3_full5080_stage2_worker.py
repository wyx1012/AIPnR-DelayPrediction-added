#!/usr/bin/env python3
"""Run one Stage 2 training or evaluation job from a JSON spec file (avoids monitor argparse '--' collisions)."""
import json
import resource
import sys
import time

from . import evaluate, phase3_full5080_preprocessing as compact, train
from .phase3_full5080_data import ROOT, archive

SPOOL = ROOT / "runs/preprocessing_work"


def main():
    spec = json.loads(open(sys.argv[1], encoding="utf-8").read())
    kind = spec["kind"]
    if kind == "train":
        prep_out = SPOOL.parent / spec["prep_out"]
        train_args = spec["args"]
        original_fit = train.fit_preprocessing

        def fit(samples, transform, quantile):
            started = time.monotonic()
            start_hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            volume = {}
            value = compact.fit_preprocessing(samples, transform, quantile, SPOOL, volume)
            archive.write_json(prep_out, {
                **volume,
                "started_monotonic": started,
                "finished_monotonic": time.monotonic(),
                "hwm_before_bytes": start_hwm,
                "hwm_at_finish_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "layouts": len(value[2]),
                "target_transform": vars(value[0]),
                "thresholds": value[1],
            })
            print(f"Preprocessing for {len(value[2])} layouts finished in {time.monotonic() - started:.2f}s", flush=True)
            return value

        sys.argv = [sys.argv[0], *train_args]
        train.fit_preprocessing = fit
        try:
            train.main()
        finally:
            train.fit_preprocessing = original_fit
    elif kind == "eval":
        sys.argv = [sys.argv[0], *spec["args"]]
        evaluate.main()
    else:
        raise ValueError(f"Unknown kind: {kind}")


if __name__ == "__main__":
    main()
