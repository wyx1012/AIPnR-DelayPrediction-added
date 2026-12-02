"""Use the registered checkpoint and evaluate every held-out filler variant."""
import argparse
from pathlib import Path
import sys

from . import evaluate
from .phase3a_data import write_json
from .phase3b_data import ROOT
from .runtime import read_manifest, sha256


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sensitivity-manifest", type=Path, required=True)
    local, downstream = parser.parse_known_args()
    full = read_manifest(local.sensitivity_manifest)
    ids = {r["sample_id"]: r for r in full}
    primary = read_manifest(ROOT / "test_manifest.csv")
    if (len(full) != 58 or len({r["base_layout_id"] for r in full}) != 35
            or any(ids.get(r["sample_id"]) != r for r in primary)
            or any(r["split"] != "test" for r in full)):
        raise ValueError("Sensitivity manifest must extend the fixed 35-layout test manifest to 58")

    def load_for_sensitivity(paths):
        original = read_manifest(paths)
        original_test = [r for r in original if r["split"] == "test"]
        if original_test != primary:
            raise ValueError("Expected the original 35 held-out test layouts in the checkpoint manifests")
        return [r for r in original if r["split"] != "test"] + full

    def write_result(path, payload):
        payload["scope"] = "all_58_stage_complete_nvdla_small_layouts"
        payload["sensitivity_manifest"] = str(local.sensitivity_manifest)
        payload["sensitivity_manifest_sha256"] = sha256(local.sensitivity_manifest)
        payload["command"] = payload["command"].replace("src.timing.evaluate", __spec__.name)
        payload["command"] += f" --sensitivity-manifest {local.sensitivity_manifest}"
        write_json(path, payload)

    evaluate.read_manifest = load_for_sensitivity
    evaluate.write_json = write_result
    sys.argv = [sys.argv[0], *downstream]
    evaluate.main()


if __name__ == "__main__":
    main()
