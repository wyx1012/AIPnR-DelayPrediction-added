"""Verify spatial sampling and equivalence to the official DDIM conditioner call."""

import argparse
import csv
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .routing_context import (ArcSpatialSampler, CONDITIONER_SCALES, ConditionerExtractor, GridFrame,
                              SCALES, congestion_input)
from .runtime import setup, sha256, write_json


def spike_checks(device, frame):
    size = 256
    raw = torch.zeros((1, 1, size, size), device=device)
    # Boundary spike and its max-pool projections share a common physical pin.
    # Border padding places that pin on the first/last cell at every scale.
    point = torch.tensor([[(0.5 / size), (size - 0.5) / size]], device=device)
    h, w = ((0, size - 1) if frame.axes == "xy" else (size - 1, 0))
    raw[0, 0, h, w] = 1
    out = {}
    for scale, side in zip(SCALES, (256, 64, 32, 16, 256)):
        image = F.max_pool2d(raw, size // side)
        sampler = ArcSpatialSampler({scale: image}, frame)
        probes = {"correct": point, "transposed": point.flip(-1),
                  "flip_x": point * point.new_tensor([-1, 1]) + point.new_tensor([1, 0]),
                  "flip_y": point * point.new_tensor([1, -1]) + point.new_tensor([0, 1]),
                  "flip_xy": 1 - point}
        # An XY transpose and an XY double flip coincide for this boundary probe;
        # the interior probe below distinguishes both independently.
        scores = {key: sampler.sample(value, value)[0, 0].item() for key, value in probes.items()}
        assert scores["correct"] == 1 and all(x == 0 for key, x in scores.items() if key != "correct"), scores
        image = torch.zeros_like(image)
        x, y = side // 4, 5 * side // 8
        h, w = (x, y) if frame.axes == "xy" else (y, x)
        image[0, 0, h, w] = 1
        interior = torch.tensor([[(x + 0.5) / side, (y + 0.5) / side]], device=device)
        sampler = ArcSpatialSampler({scale: image}, frame)
        pooled = sampler.sample(interior, interior)
        swapped = sampler.sample(interior.flip(-1), interior.flip(-1))
        flipped = sampler.sample(1 - interior, 1 - interior)
        flipped_x = interior * interior.new_tensor([-1, 1]) + interior.new_tensor([1, 0])
        flipped_y = interior * interior.new_tensor([1, -1]) + interior.new_tensor([0, 1])
        reversed_x = sampler.sample(flipped_x, flipped_x)
        reversed_y = sampler.sample(flipped_y, flipped_y)
        assert torch.equal(pooled, torch.ones_like(pooled)), pooled
        for wrong in (swapped, flipped, reversed_x, reversed_y):
            assert torch.count_nonzero(wrong) == 0, wrong
        out[scale] = {"boundary_raw_xy": [0, 255], "boundary_scores": scores,
                      "interior_scale_xy": [x, y], "interior_peak": pooled[0, 0].item(),
                      "interior_transpose": swapped[0, 0].item(),
                      "interior_flip_x": reversed_x[0, 0].item(),
                      "interior_flip_y": reversed_y[0, 0].item(),
                      "interior_flip_xy": flipped[0, 0].item()}
    return out


def equivalence(repo, node, checkpoint, raster, outdir, device):
    sampler_dir = repo / ("src/n14/ldm_control" if node == "n14" else "src/ldm_control")
    sys.path.insert(0, str(sampler_dir))
    sampler = runpy.run_path(str(sampler_dir / "latent_sampler.py"), run_name="official_timing_equivalence")
    vae_dir = repo / ("src/n14/cong_vae" if node == "n14" else "src/cong_vae")
    net, official, vae, metadata, mean, std, *_ = sampler["load_checkpoint"](str(checkpoint), str(vae_dir), device)

    # LatentDataset requires a paired label path; the placeholder is only read by its loader.
    dummy = outdir / f"{node}_equivalence_placeholder.npy"
    np.save(dummy, np.zeros((256, 256), dtype=np.float32))
    pairing = outdir / f"{node}_equivalence_pair.csv"
    with pairing.open("w", newline="") as f:
        csv.writer(f).writerow((raster, dummy))
    dataset = sampler["LatentDataset"](str(pairing), "", "", drop_channels=metadata.get("drop_feat_ch", []),
                                      split="val", verify=False)
    feat = dataset[0][0].unsqueeze(0).float().to(device)
    extractor = ConditionerExtractor(checkpoint, node, device)
    theirs = {}

    class Captured(Exception):
        pass

    def capture(module, inputs, outputs):
        assert torch.equal(inputs[0], feat)
        theirs.update(zip(CONDITIONER_SCALES, outputs))
        raise Captured

    hook = official.register_forward_hook(capture)
    try:
        clip = {"z_clip": float(metadata.get("z_clip", 3.0))} if node == "n14" else {}
        sampler["ddim_sample"](net, official, vae, feat, torch.ones(1, device=device), metadata["pred_type"],
                               1, 0.0, 0.0, metadata["latent_ch"], metadata["H_latent"], metadata["W_latent"],
                               None, mean, std, seed=42, **clip)
    except Captured:
        pass
    finally:
        hook.remove()
    ours = extractor.extract(congestion_input(raster, extractor.drop_channels))
    theirs["raw"] = feat
    results = {}
    for scale in ("raw", *CONDITIONER_SCALES):
        expected, observed = theirs[scale], ours[scale]
        assert observed.shape == expected.shape and observed.dtype == expected.dtype == torch.float32
        difference = (expected - observed).abs().max().item()
        assert difference < 1e-5, (scale, difference)
        results[scale] = {"shape": list(observed.shape), "dtype": str(observed.dtype),
                          "max_abs_diff": difference}
    return {"node": node, "sampler": str(sampler_dir.relative_to(repo) / "latent_sampler.py"),
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "weight_source": extractor.weight_source, "raster": str(raster), "raster_sha256": sha256(raster),
            "conditioner_eval": not extractor.model.training,
            "conditioner_parameters_frozen": all(not p.requires_grad for p in extractor.model.parameters()),
            "tensors": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="One audited layout")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = setup(42, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(newline="") as handle:
        row, = list(csv.DictReader(handle))
    frame = GridFrame(**json.loads(row["context_grid"]))
    # Place each spike according to the audited array order. The two verified
    # pilot frames have no axis flips. Actual GCell-to-unit conversion is used
    # by the layout batch, while the proof uses exact synthetic raster centers.
    assert not frame.flip_x and not frame.flip_y
    node = row["node"].lower()
    result = {"device": str(device), "database_sample": row["sample_id"],
              "frame": vars(frame), "spike": spike_checks(device, frame)}
    if args.checkpoint:
        result["official_equivalence"] = equivalence(Path.cwd(), node, args.checkpoint.resolve(),
                                                     Path(row["routing_feature_path"]).resolve(),
                                                     args.output_dir.resolve(), device)
    write_json(args.output_dir / f"{node}_context_verification.json", result)


if __name__ == "__main__":
    main()

