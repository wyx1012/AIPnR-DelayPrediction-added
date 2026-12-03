"""Train geometry or pin-GNN baselines on complete timing layouts."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from .build_manifest import COMPONENTS, write_csv
from .dataset import TargetTransform
from .evaluate import add_export_argument
from .layout_cache import add_layout_cache_argument, load_cached_layout
from .model import make_model
from .stages import add_stage_arguments, manifest_fingerprint
from .routing_context import add_context_arguments, make_context
from .runtime import (MODELS, TRANSFORMS, ZERO_POLICIES, Profile, arc_selection,
                      read_manifest, select_rows, setup, sha256, write_json)


def load_samples(rows, args, smoke, split):
    for row in rows:
        layout = load_cached_layout(row, args.zero_policy, args.missing_positions,
                                    args.graph_stage, args.label_stage, args.layout_cache_dir)
        indices, audit = arc_selection(layout, split, smoke, args.seed)
        yield row, layout, indices, audit


def run_layout(model, batch, transform, loss_name, chunk_size, optimizer=None, sampler=None, profile=None):
    """Backpropagate decoder chunks into the shared encoders once per layout."""
    count = int(batch.mask.sum())
    if count == 0:
        return 0.0, 0
    loss_fn = F.huber_loss if loss_name == "huber" else F.l1_loss
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    measure = profile.measure if profile is not None else lambda _: nullcontext()
    with torch.set_grad_enabled(optimizer is not None):
        with measure("graph_forward"):
            states = model.encode(batch.nodes, batch.edge_index, batch.arcs)
        encoder_grad = optimizer is not None and states.requires_grad
        decoder_states = states.detach().requires_grad_() if encoder_grad else states
        live_maps = {key: value for key, value in sampler.maps.items() if value.requires_grad} if (
            optimizer is not None and sampler is not None) else {}
        if live_maps:
            leaf_maps = {key: value.detach().requires_grad_() for key, value in live_maps.items()}
            sampler = replace(sampler, maps={**sampler.maps, **leaf_maps})
        total = states.new_zeros(())
        for start in range(0, len(batch.arcs), chunk_size):
            section = slice(start, start + chunk_size)
            mask = batch.mask[section]
            if not mask.any():
                continue
            edges = batch.edge_index[:, section]
            context = None
            if sampler is not None:
                with measure("arc_context_sample"):
                    context = sampler.sample(batch.context_xy[edges[0]], batch.context_xy[edges[1]],
                                             requires_grad=bool(live_maps))
            with measure("graph_forward"):
                pred = model.decode(decoder_states, edges, batch.arcs[section], context)
            truth = transform.forward(batch.labels[section][mask])
            loss = loss_fn(pred[mask], truth, reduction="sum")
            total += loss.detach()
            if optimizer:
                (loss / count).backward()
        value = float(total)
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite loss")
        if optimizer:
            if encoder_grad:
                states.backward(decoder_states.grad)
            if live_maps:
                map_grads = [leaf_maps[key].grad for key in live_maps]
                if any(grad is None for grad in map_grads):
                    raise RuntimeError("Missing gradient for a live conditioner map")
                torch.autograd.backward(list(live_maps.values()), map_grads)
            parameters = [param for group in optimizer.param_groups for param in group["params"]
                          if param.grad is not None]
            if not parameters or not torch.stack([torch.isfinite(p.grad).all() for p in parameters]).all():
                raise FloatingPointError("Missing or nonfinite gradients")
            if live_maps:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
    return value, count


def phase(model, samples, transform, args, profile, optimizer=None, context=None, smoke_sampler=None):
    training = optimizer is not None
    model.train(training)
    if context is not None:
        context.train(training)
    loss_sum, count, steps = 0.0, 0, 0
    for row, layout, indices, _ in samples:
        sampler = smoke_sampler
        if context is not None and sampler is None:
            with torch.set_grad_enabled(training):
                sampler = context.prepare(row, layout)
        with profile.measure("layout_to_device"):
            batch = layout.batch(indices, args.torch_device, with_context=sampler is not None)
        value, valid = run_layout(model, batch, transform, args.loss, args.batch_edges,
                                  optimizer, sampler, profile)
        loss_sum += value
        count += valid
        steps += bool(valid and optimizer is not None)
    if not count:
        raise ValueError("No valid supervised labels in this split")
    return loss_sum / count, steps


def fit_preprocessing(samples, transform_kind, quantile):
    positive, distances, fanouts = [], [], []
    inputs = []
    split_audit = None
    for row, layout, indices, split_audit in samples:
        mask = layout.label_mask[indices].numpy()
        if transform_kind == "log1p":
            labels = layout.labels_ns[indices].numpy()[mask]
            if (labels < 0).any():
                raise ValueError(f"{layout.sample_id}: negative delay under log1p")
            positive.append(labels[labels > 0])
        selected = layout.arc_features[indices[mask.any(1)]].numpy()
        distances.append(selected[:, 4].copy())
        fanouts.append(selected[:, 6].copy())
        paths = layout.metadata.get("stage_input_paths")
        if paths is None:
            paths = {part: row[f"timing_{part}_path"] for part in COMPONENTS}
        inputs.append({"sample_id": layout.sample_id, "layout": layout.metadata,
                       "input_sha256": getattr(layout, "input_sha256", None) or
                       {part: sha256(path) for part, path in paths.items()}})
    scale = 1.0
    if transform_kind == "log1p":
        positive = np.concatenate(positive)
        if not len(positive):
            raise ValueError("Cannot fit log1p scale without a positive valid training label")
        scale = float(np.median(positive))
    thresholds = {"quantile": quantile}
    for name, arrays in (("long_wire_um", distances), ("high_fanout", fanouts)):
        values = np.concatenate(arrays)
        if not len(values):
            raise ValueError("Cannot fit hard-subset thresholds without a valid training arc")
        thresholds[name] = float(np.quantile(values, quantile))
    return TargetTransform(transform_kind, scale), thresholds, inputs, split_audit


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True,
                        help="Repeat for multiple disjoint layout manifests")
    parser.add_argument("--train-split", choices=("train", "val"), default="train")
    parser.add_argument("--no-validation", action="store_true",
                        help="Use a fixed final epoch without selecting on another split")
    parser.add_argument("--shuffle-layouts", action="store_true",
                        help="Shuffle the training layout order deterministically each epoch")
    parser.add_argument("--cache-layouts", action="store_true",
                        help="Keep the selected layouts in CPU memory (small pilots)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--target_transform", choices=TRANSFORMS, default="raw")
    parser.add_argument("--zero_policy", choices=ZERO_POLICIES, default="keep")
    parser.add_argument("--missing-positions", choices=("error", "mask"), default="error")
    parser.add_argument("--loss", choices=("huber", "l1"), default="huber")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_edges", type=int, default=4096, help="Decoder chunk size")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hard-quantile", type=float, default=0.9)
    parser.add_argument("--smoke-sample", help="Single original training layout, for arc smoke testing only")
    parser.add_argument("--smoke-train-groups", type=int, default=6000)
    parser.add_argument("--smoke-val-groups", type=int, default=2000)
    parser.add_argument("--context_proj_dim", type=int, default=0)
    parser.add_argument("--conditioner_lr", type=float, default=1e-4)
    add_context_arguments(parser)
    add_stage_arguments(parser)
    add_layout_cache_argument(parser)
    add_export_argument(parser)
    parser.add_argument("--export_best_val", action="store_true",
                        help="Run one validation evaluation using the selected checkpoint and export format")
    args = parser.parse_args()
    if (min(args.epochs, args.batch_edges, args.layers, args.width) <= 0
            or not (0 < args.lr < math.inf and 0 < args.hard_quantile < 1)):
        parser.error("Epochs, chunk size, width, layers and learning rate must be positive; quantile must be in (0, 1)")
    if args.context_proj_dim < 0 or not 0 < args.conditioner_lr < math.inf:
        parser.error("--context_proj_dim must be nonnegative and --conditioner_lr must be positive")
    if bool(args.graph_stage) != bool(args.label_stage):
        parser.error("Select both --graph_stage and --label_stage")
    if args.export_best_val and args.no_validation:
        parser.error("--export_best_val requires validation")
    if args.shuffle_context:
        parser.error("--shuffle_context is an evaluation ablation")
    if args.train_split == "val" and not args.no_validation:
        parser.error("Mock training on val requires --no-validation")
    if args.smoke_sample and (args.no_validation or args.train_split != "train" or args.graph_stage):
        parser.error("Use legacy stage and train/val selection with --smoke-sample")
    hyperparameters = {key: str(val) if isinstance(val, Path) else val
                       for key, val in vars(args).items()}
    hyperparameters["manifest"] = [str(path) for path in args.manifest]
    fingerprint = manifest_fingerprint(args.manifest, sha256)
    args.torch_device = setup(args.seed, args.device, warn_only=args.finetune_conditioner)
    profile = Profile(args.torch_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.manifest)
    tr = select_rows(rows, args.train_split, args.smoke_sample)
    va = [] if args.no_validation else select_rows(rows, "val", args.smoke_sample)
    smoke = ({"sample": args.smoke_sample, "train_groups": args.smoke_train_groups,
              "val_groups": args.smoke_val_groups} if args.smoke_sample else None)
    if smoke:
        tr_samples = list(load_samples(tr, args, smoke, "train"))
        row, layout, _, _ = tr_samples[0]
        val_indices, val_partition = arc_selection(layout, "val", smoke, args.seed)
        va_samples = [(row, layout, val_indices, val_partition)]
    elif args.cache_layouts:
        tr_samples = list(load_samples(tr, args, None, args.train_split))
        va_samples = list(load_samples(va, args, None, "val"))
    else:
        tr_samples = va_samples = None
    transform, thresholds, inputs, split_audit = fit_preprocessing(
        tr_samples if tr_samples is not None else load_samples(tr, args, None, args.train_split),
        args.target_transform, args.hard_quantile,
    )
    coverage = [dict(sample_id=item["sample_id"], **item["layout"]["stage_coverage"])
                for item in inputs if "stage_coverage" in item["layout"]]
    if coverage:
        write_csv(args.output_dir / "training_stage_coverage.csv", coverage[0].keys(), coverage)
    model_args = {"name": args.model, "width": args.width, "layers": args.layers,
                  "context_proj_dim": args.context_proj_dim, "context_scale_dims": None}
    context = make_context(args, args.model, tr + va, args.torch_device, profile)
    smoke_sampler = None
    if context is not None:
        model_args["context_dim"] = context.dim
        model_args["context_scale_dims"] = context.scale_dims
        if smoke and not context.finetune:
            smoke_sampler = context.prepare(row, layout)
    model = make_model(**model_args).to(args.torch_device)
    conditioner = context.extractor.model if context and context.finetune else None
    groups = [{"params": model.parameters()}]
    if conditioner is not None:
        groups.append({"params": conditioner.parameters(), "lr": args.conditioner_lr})
    optimizer = torch.optim.Adam(groups, lr=args.lr)
    fusion_config = {"context_proj_dim": args.context_proj_dim,
                     "context_scale_dims": model_args["context_scale_dims"],
                     "finetune_conditioner": args.finetune_conditioner,
                     "conditioner_lr": args.conditioner_lr,
                     "deterministic_warn_only": args.finetune_conditioner}
    print(f"training={len(tr)} validation={len(va)} width={args.width} "
          f"batch_edges={args.batch_edges} parameters={sum(p.numel() for p in model.parameters())}", flush=True)
    history = []
    best = math.inf
    steps = 0
    loop_started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(tr)) if args.shuffle_layouts else range(len(tr))
        train_samples = ([tr_samples[i] for i in order] if tr_samples is not None else
                         load_samples((tr[i] for i in order), args, None, args.train_split))
        train_started = time.perf_counter()
        train_loss, train_steps = phase(
            model, train_samples,
            transform, args, profile, optimizer, context, smoke_sampler)
        train_seconds = time.perf_counter() - train_started
        steps += train_steps
        val_loss = val_seconds = None
        if not args.no_validation:
            val_started = time.perf_counter()
            val_loss, _ = phase(
                model, va_samples if va_samples is not None else load_samples(va, args, None, "val"),
                transform, args, profile, context=context, smoke_sampler=smoke_sampler)
            val_seconds = time.perf_counter() - val_started
        history.append(dict(epoch=epoch, optimizer_steps=steps,
                            train_loss=train_loss, val_loss=val_loss,
                            train_seconds=train_seconds, val_seconds=val_seconds))
        save = epoch == args.epochs if args.no_validation else val_loss < best
        if save:
            best, best_epoch = val_loss, epoch
            torch.save({
                "model_args": model_args, "state_dict": model.state_dict(),
                "target_transform": vars(transform), "zero_policy": args.zero_policy,
                "missing_positions": args.missing_positions, "seed": args.seed,
                "smoke": smoke, "partition": split_audit, "thresholds": thresholds,
                "epoch": epoch, "manifest_sha256": fingerprint,
                "graph_stage": args.graph_stage, "label_stage": args.label_stage,
                "context": context.config if context else None,
                "smoke_raster_sha256": context.inputs[args.smoke_sample] if context and smoke else None,
                "smoke_input_sha256": inputs[0]["input_sha256"] if smoke else None,
                "feature_stages": sorted({row["feature_stage"] for row in tr}),
                **fusion_config,
                **({"conditioner_state_dict": conditioner.state_dict()} if conditioner is not None else {}),
            }, args.output_dir / "checkpoint.pt")
        if args.layout_cache_dir is not None or epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            validation = f" val={val_loss:.8g}" if val_loss is not None else ""
            print(f"epoch={epoch} steps={steps} train={train_loss:.8g}{validation}", flush=True)
    device_stats = profile.summary()
    loop_seconds = time.perf_counter() - loop_started
    write_csv(args.output_dir / "loss_history.csv", history[0].keys(), history)
    saved_conditioner = {}
    if conditioner is not None:
        selected = torch.load(args.output_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        saved_conditioner["conditioner_state_dict"] = {
            name: tensor.tolist() for name, tensor in selected["conditioner_state_dict"].items()
        }
    write_json(args.output_dir / "run_metadata.json", {
        **fusion_config, **saved_conditioner,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "command": shlex.join([sys.executable, "-m", "src.timing.train", *sys.argv[1:]]),
        "hyperparameters": hyperparameters, "target_transform": vars(transform),
        "loss_space": "ns" if transform.kind == "raw" else "log1p(delay_ns / scale_ns)",
        "loss_huber_delta": 1.0 if args.loss == "huber" else None,
        "train_inputs": inputs, "partition": split_audit, "thresholds": thresholds,
        "manifest_sha256": fingerprint, "checkpoint_sha256": sha256(args.output_dir / "checkpoint.pt"),
        "optimizer_steps": steps, "best_epoch": best_epoch, "best_val_loss": best,
        "train_layouts": len(tr), "val_layouts": len(va),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "context": context.report() if context else None,
        "training_only_seconds": sum(row["train_seconds"] for row in history),
        "validation_seconds": sum(row["val_seconds"] or 0 for row in history),
        "loop_wall_seconds": loop_seconds, "train_wall_seconds": time.perf_counter() - started,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
        **device_stats,
    })

    if args.export_best_val:
        command = [sys.executable, "-m", "src.timing.evaluate", "--split", "val",
                   "--checkpoint", str(args.output_dir / "checkpoint.pt"),
                   "--output-dir", str(args.output_dir / "best_val"), "--device", args.device,
                   "--batch_edges", str(args.batch_edges), "--export_format", args.export_format,
                   "--context_cache_dir", str(args.context_cache_dir)]
        for manifest in args.manifest:
            command.extend(("--manifest", str(manifest)))
        if args.layout_cache_dir:
            command.extend(("--layout_cache_dir", str(args.layout_cache_dir)))
        if args.gen_cache_dir:
            command.extend(("--gen_cache_dir", str(args.gen_cache_dir)))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
