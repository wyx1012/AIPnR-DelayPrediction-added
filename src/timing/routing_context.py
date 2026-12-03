"""CLDRoute congestion maps and coordinate-aware arc sampling."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from ..ldm_control.models import MultiScaleConditioner
from .runtime import Profile, phase3b_read_only, sha256
from .layout_cache import file_identity

SCALES = ("raw", "c64", "c32", "c16", "gen")
CONDITIONER_SCALES = SCALES[1:4]
CONGESTION_DROP = {"n14": (), "n28": (6,)}
CONTEXT_MODELS = ("raw_raster", "conditioner")
POOL_FEATURES = 6  # driver, sink, two statistics for each of the two L paths
DEFAULT_CACHE = Path("reproduction/timing/phase2/cache")


def congestion_input(path, drop_channels):
    """Use LatentDataset's float32 conversion, HWC->CHW rule and ordered keep list."""
    feature = np.load(path, allow_pickle=False).astype(np.float32)
    if feature.ndim != 3:
        raise ValueError(f"{path}: expected a 3D feature array, got {feature.shape}")
    if feature.shape[-1] < feature.shape[0]:
        feature = feature.transpose(2, 0, 1)
    if feature.shape != (11, 256, 256) or not np.isfinite(feature).all():
        raise ValueError(f"{path}: expected finite congestion features of shape (11, 256, 256)")
    keep = [i for i in range(feature.shape[0]) if i not in drop_channels]
    return torch.from_numpy(np.ascontiguousarray(feature[keep])).unsqueeze(0)


def conditioner_state(checkpoint):
    """Match the official sampler's strict base load, followed by cond.* EMA."""
    ema = checkpoint.get("ema", {})
    shadow = ema.get("shadow", ema)
    return {key[5:]: value for key, value in shadow.items() if key.startswith("cond.")}


class ConditionerExtractor:
    """Load official fp32 weights and optionally retain only the live c64 branch."""

    def __init__(self, path, node, device, *, live=False, state_dict=None):
        self.drop_channels = CONGESTION_DROP[node]
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (ckpt["task"] != "Congestion" or ckpt["proj_type"] != "multiscale_controlnet"
                or str(ckpt.get("tech", node)).lower() != node
                or tuple(ckpt.get("drop_feat_ch", [])) != self.drop_channels
                or int(ckpt["C_feat"]) != 11 - len(self.drop_channels)):
            raise ValueError(f"{path}: incompatible {node.upper()} congestion ControlNet metadata")
        model = MultiScaleConditioner(int(ckpt["C_feat"]), int(ckpt["base_channels"]))
        model.load_state_dict(ckpt["conditioner"], strict=True)
        averaged = conditioner_state(ckpt)
        if averaged:
            model.load_state_dict(averaged, strict=True)
        self.weight_source = "ema.cond" if averaged else "conditioner"
        self.live = live
        if live:
            if not averaged:
                raise ValueError("Fine-tuning requires the official EMA conditioner weights")
            del model.encoder.stage2, model.encoder.stage3, model.zero32, model.zero16
        if state_dict is not None:
            model.load_state_dict(state_dict, strict=True)
        self.model = model.to(device).eval().requires_grad_(live)
        self.base = int(ckpt["base_channels"])
        self.device = device

    def extract(self, raw):
        """Accept already preprocessed NCHW and compute the active residuals."""
        raw = raw.to(self.device, dtype=torch.float32)
        with (torch.set_grad_enabled(self.live and torch.is_grad_enabled()),
              torch.autocast(device_type=torch.device(self.device).type, enabled=False)):
            if self.live:
                encoder = self.model.encoder
                x = encoder.chan_attn(F.silu(encoder.in_norm(encoder.in_conv(raw))))
                return {"raw": raw, "c64": self.model.zero64(encoder.stage1(x))}
            return {"raw": raw, **dict(zip(CONDITIONER_SCALES, self.model(raw)))}


@dataclass(frozen=True)
class GridFrame:
    """Layout coordinate provenance and transform to torch grid_sample order."""

    source: str         # gcell centers in index units or physical centers in microns
    axes: str           # xy = [C,X,Y], yx = [C,Y,X]
    shape_xy: tuple = ()
    bbox_um: tuple = ()
    flip_x: bool = False
    flip_y: bool = False
    evidence: str = ""

    def __post_init__(self):
        if self.axes not in ("xy", "yx") or not isinstance(self.flip_x, bool) or not isinstance(self.flip_y, bool):
            raise ValueError(f"Invalid raster orientation {self}")
        if self.source == "gcell":
            shape = np.asarray(self.shape_xy)
            if (shape.shape == (2,) and np.isfinite(shape).all()
                    and (shape > 0).all() and (shape == np.floor(shape)).all()):
                return
        elif self.source == "physical":
            bounds = np.asarray(self.bbox_um)
            if bounds.shape == (4,) and np.isfinite(bounds).all() and (bounds[2:] > bounds[:2]).all():
                return
        raise ValueError(f"Invalid spatial frame {self}")

    def unit_xy(self, xy):
        if self.source == "gcell":
            return (xy + 0.5) / np.asarray(self.shape_xy)
        bounds = np.asarray(self.bbox_um)
        return (xy - bounds[:2]) / (bounds[2:] - bounds[:2])

    def orient(self, xy):
        x, y = xy.unbind(-1)
        if self.flip_x:
            x = 1 - x
        if self.flip_y:
            y = 1 - y
        return 2 * torch.stack((y, x) if self.axes == "xy" else (x, y), dim=-1) - 1


@dataclass(frozen=True)
class ArcSpatialSampler:
    maps: dict
    frame: GridFrame
    points: int = 7

    def sample(self, driver, sink, requires_grad=False):
        """Pool one edge chunk. Order per scale: driver, sink, L1 mean/max, L2 mean/max."""
        with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
            return self._pool(driver, sink)

    def _pool(self, driver, sink):
        if self.points < 2:
            raise ValueError("Need at least two points per L-path segment")
        t = torch.linspace(0, 1, self.points, device=driver.device, dtype=driver.dtype)[None, :, None]
        d, s = driver[:, None, :], sink[:, None, :]
        paths = []
        for x, y in ((sink[:, 0], driver[:, 1]), (driver[:, 0], sink[:, 1])):
            corner = torch.stack((x, y), dim=-1)[:, None, :]
            paths.append(torch.cat((torch.lerp(d, corner, t), torch.lerp(corner, s, t[:, 1:])), dim=1))
        grid = self.frame.orient(torch.cat((d, s, *paths), dim=1))[None]
        path_len = 2 * self.points - 1
        pooled = []
        for feature in self.maps.values():
            values = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border",
                                   align_corners=False)[0].permute(1, 0, 2)
            path1, path2 = values[..., 2:].split(path_len, dim=-1)
            pooled.extend((values[..., 0], values[..., 1], path1.mean(-1), path1.amax(-1),
                           path2.mean(-1), path2.amax(-1)))
        return torch.cat(pooled, dim=-1)


def parse_scales(value):
    scales = tuple(part.strip() for part in value.split(","))
    if len(set(scales)) != len(scales) or any(scale not in SCALES for scale in scales):
        raise ValueError(f"Invalid context scales {value!r}; choose from {','.join(SCALES)}")
    return scales


def add_context_arguments(parser):
    parser.add_argument("--context_scales", help="Comma-separated scales, default raw or c64")
    parser.add_argument("--context_checkpoint", type=Path, help="Congestion ControlNet .pt or its directory")
    parser.add_argument("--context_cache_dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--gen_cache_dir", type=Path, help="Directory containing the generated congestion maps")
    parser.add_argument("--finetune_conditioner", action="store_true",
                        help="Use the live N14 EMA c64 conditioner and train its parameters")
    parser.add_argument("--cache_context_in_memory", action="store_true",
                        help="Reuse already loaded maps and verified input identities within a run")
    parser.add_argument("--context_points", type=int, help="Points per L-path segment, default 7")
    parser.add_argument("--shuffle_context", action="store_true", default=None,
                        help="Apply a deterministic spatial roll to every scale of a layout")


def make_context(args, model_name, rows, device, profile, saved=None, conditioner_state_dict=None):
    finetune = getattr(args, "finetune_conditioner", False) or bool(
        conditioner_state_dict is not None or (saved and saved.get("finetune_conditioner")))
    if model_name not in CONTEXT_MODELS:
        if any((args.context_scales, args.context_checkpoint, args.context_points, args.shuffle_context,
                getattr(args, "gen_cache_dir", None), finetune)):
            raise ValueError("Context flags require raw_raster or conditioner")
        return None
    nodes = {row["node"].lower() for row in rows}
    if len(nodes) != 1:
        raise ValueError("A context run requires one technology node")
    node = nodes.pop()
    scales = (parse_scales(args.context_scales) if args.context_scales is not None
              else tuple(saved["scales"]) if saved else ("raw",) if model_name == "raw_raster" else ("c64",))
    if model_name == "raw_raster" and scales != ("raw",):
        raise ValueError("raw_raster uses the raw scale")
    selected_conditioner_scales = set(scales).intersection(CONDITIONER_SCALES)
    if model_name == "conditioner" and not selected_conditioner_scales:
        raise ValueError("conditioner requires at least one conditioner scale")
    if finetune and (node != "n14" or selected_conditioner_scales != {"c64"}):
        raise ValueError("Fine-tuning requires N14 and c64 without c32 or c16")
    gen_directory = getattr(args, "gen_cache_dir", None)
    if "gen" in scales:
        from .export_maps import DEFAULT_GEN_CACHE
        if gen_directory is None:
            gen_directory = Path(saved["gen_cache_dir"]) if saved else DEFAULT_GEN_CACHE
        if node != "n14":
            raise ValueError("Generated congestion maps are available for N14")
    elif gen_directory is not None:
        raise ValueError("--gen_cache_dir requires the gen scale")
    points = args.context_points if args.context_points is not None else saved["points"] if saved else 7
    shuffle = args.shuffle_context if args.shuffle_context is not None else saved["shuffle"] if saved else False
    if points < 2:
        raise ValueError("--context_points must be at least 2")
    path = args.context_checkpoint
    if model_name == "conditioner":
        if path is None:
            path = (Path(saved["checkpoint"]) if saved else
                    Path(f"ckpts/checkpoints/{node}/ldm_Cong_control_best_gen.pt"))
        if path.is_dir():
            path /= "ldm_Cong_control_best_gen.pt"
    elif path is not None:
        raise ValueError("raw_raster uses preprocessing without a checkpoint")
    context = LayoutContext(node, scales, path, args.context_cache_dir, points, shuffle,
                            device, profile, getattr(args, "cache_context_in_memory", False),
                            gen_directory=gen_directory, finetune=finetune,
                            conditioner_state_dict=conditioner_state_dict)
    if saved and any(context.config[key] != saved[key] for key in
                     ("node", "scales", "checkpoint_sha256", "preprocess_tag", "points", "base",
                      "scale_dims", "gen_provenance") if key in saved):
        raise ValueError("Evaluation context configuration differs from the training checkpoint")
    return context


class LayoutContext:
    """Manage validated per-layout disk caches and construct chunk samplers."""

    def __init__(self, node, scales, checkpoint, cache_dir, points, shuffle, device, profile: Profile,
                 keep_in_memory=False, *, gen_directory=None, finetune=False, conditioner_state_dict=None):
        self.device = device
        self.profile = profile
        self.cache_dir = cache_dir
        self.drop_channels = CONGESTION_DROP[node]
        self.extractor = None
        self.inputs = {}
        self.keep_in_memory = keep_in_memory and not finetune
        self.finetune = finetune
        self.gen_directory = gen_directory
        self.ready = {}
        self.cache_files = {}
        base = 128
        fingerprint = None
        if checkpoint is not None:
            with profile.measure("conditioner_checkpoint_metadata"):
                fingerprint = sha256(checkpoint)
                metadata = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
                if (metadata["task"] != "Congestion" or metadata["proj_type"] != "multiscale_controlnet"
                        or str(metadata.get("tech", node)).lower() != node
                        or int(metadata["C_feat"]) != 11 - len(self.drop_channels)
                        or tuple(metadata.get("drop_feat_ch", [])) != self.drop_channels):
                    raise ValueError(f"{checkpoint}: incompatible {node.upper()} congestion ControlNet")
                base = int(metadata["base_channels"])
                weight_source = "ema.cond" if conditioner_state(metadata) else "conditioner"
        else:
            weight_source = None
        self.config = {
            "node": node, "scales": list(scales), "points": points, "shuffle": shuffle,
            "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
            "checkpoint_sha256": fingerprint, "weight_source": weight_source,
            "preprocess_tag": f"{node}-cong-latentdataset-fp32-keep-order-v1",
            "base": base,
        }
        self.channels = dict(zip(SCALES, (11 - len(self.drop_channels), base, 2 * base, 4 * base, 2)))
        self.scale_dims = [(scale, POOL_FEATURES * self.channels[scale]) for scale in scales]
        self.dim = sum(dim for _, dim in self.scale_dims)
        self.config.update(scale_dims=[list(item) for item in self.scale_dims], finetune_conditioner=finetune)
        if gen_directory is not None:
            from .export_maps import SAMPLER_TAG
            summary = json.loads((gen_directory / "gen_cong_summary.json").read_text(encoding="utf-8"))
            if summary["sampler_tag"] != SAMPLER_TAG or summary["equivalence"]["max_abs_diff"] > 1e-6:
                raise ValueError(f"{gen_directory}: unexpected or unverified sampler")
            self.config.update(gen_cache_dir=str(gen_directory.resolve()),
                               gen_provenance={key: summary[key] for key in
                                               ("sampler_tag", "ldm_ckpt_sha256", "vae_sha256")})
        if finetune:
            with profile.measure("conditioner_model_load"):
                self.extractor = ConditionerExtractor(checkpoint, node, device, live=True,
                                                      state_dict=conditioner_state_dict)
            if conditioner_state_dict is not None:
                self.config["weight_source"] = "conditioner_state_dict"

    def train(self, mode):
        if self.finetune:
            self.extractor.model.train(mode)

    def _generated_map(self, sample, input_sha):
        from .export_maps import cache_metadata, cache_path, read_entry
        provenance = self.config["gen_provenance"]
        meta = cache_metadata(sample, input_sha, provenance["ldm_ckpt_sha256"], provenance["vae_sha256"])
        path = cache_path(self.gen_directory, meta)
        with self.profile.measure("gen_cache_load"):
            maps = read_entry(path, meta)["maps"]
            self.cache_files[str(path)] = path.stat().st_size
            return maps.to(self.device)

    def _conditioned_maps(self, row, path, input_sha):
        fingerprint = self.config["checkpoint_sha256"]
        key = (row["sample_id"], fingerprint[:16], self.config["preprocess_tag"])
        filename = hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".pt"
        cache = self.cache_dir / filename
        meta = {"key": list(key), "checkpoint_sha256": fingerprint, "input_sha256": input_sha,
                "weight_source": self.config["weight_source"]}
        if cache.is_file():
            with self.profile.measure("conditioner_cache_load"):
                entry = torch.load(cache, map_location="cpu", weights_only=True)
                if entry["metadata"] == meta:
                    maps = entry["maps"]
                    for scale in CONDITIONER_SCALES:
                        size = int(scale[1:])
                        if (maps[scale].shape != (1, self.channels[scale], size, size)
                                or maps[scale].dtype != torch.float32):
                            raise ValueError(f"{cache}: invalid {scale} cache tensor")
                    self.cache_files[str(cache)] = cache.stat().st_size
                    return {scale: maps[scale].to(self.device) for scale in self.config["scales"]
                            if scale in CONDITIONER_SCALES}
        if phase3b_read_only(self.cache_dir):
            raise ValueError(f"{cache}: missing or invalid read-only Phase 3B conditioner cache entry")
        if self.extractor is None:
            with self.profile.measure("conditioner_model_load"):
                self.extractor = ConditionerExtractor(self.config["checkpoint"], self.config["node"], self.device)
        with self.profile.measure("raster_preprocess"):
            raw = congestion_input(path, self.drop_channels).to(self.device)
        with self.profile.measure("conditioner_extract"):
            conditioned = self.extractor.extract(raw)
        with self.profile.measure("conditioner_cache_write"):
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            maps = {scale: conditioned[scale].cpu() for scale in CONDITIONER_SCALES}
            with NamedTemporaryFile(dir=self.cache_dir, suffix=".pt", delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    torch.save({"metadata": meta, "maps": maps}, handle)
                    handle.flush()
                    temporary.replace(cache)
                finally:
                    temporary.unlink(missing_ok=True)
            self.cache_files[str(cache)] = cache.stat().st_size
        return conditioned

    def prepare(self, row, layout):
        if not row.get("routing_feature_path") or layout.context_frame is None:
            raise ValueError(f"{layout.sample_id}: spatial context needs a raster and verified context_grid")
        path = Path(row["routing_feature_path"])
        identity = file_identity(path) if self.keep_in_memory else None
        cached = self.ready.get(layout.sample_id)
        if cached is not None:
            if cached[0] != identity:
                raise ValueError(f"{layout.sample_id}: routing raster changed during the run")
            return cached[1]
        with self.profile.measure("raster_sha256"):
            input_sha = sha256(path)
        expected_sha = row.get("routing_feature_release_sha256")
        if expected_sha and input_sha != expected_sha:
            raise ValueError(f"{layout.sample_id}: routing raster SHA-256 differs from manifest")
        previous = self.inputs.setdefault(layout.sample_id, input_sha)
        if previous != input_sha:
            raise ValueError(f"{layout.sample_id}: routing raster changed during the run")
        if self.finetune:
            with self.profile.measure("raster_preprocess"):
                raw = congestion_input(path, self.drop_channels)
            with self.profile.measure("conditioner_live"):
                maps = self.extractor.extract(raw)
        else:
            maps = self._conditioned_maps(row, path, input_sha) if self.config["checkpoint"] else {}
            if "raw" in self.config["scales"] and "raw" not in maps:
                with self.profile.measure("raster_preprocess"):
                    maps["raw"] = congestion_input(path, self.drop_channels).to(self.device)
        if "gen" in self.config["scales"]:
            maps["gen"] = self._generated_map(layout.sample_id, input_sha)
        chosen = {scale: maps[scale] for scale in self.config["scales"]}
        if self.config["shuffle"]:
            # A shared, nonzero periodic shift preserves spatial texture and cross-scale layout.
            with self.profile.measure("context_shuffle"):
                dx, dy = hashlib.sha256(layout.sample_id.encode()).digest()[:2]
                chosen = {scale: torch.roll(feature, ((1 + dx % 3) * (feature.shape[-2] // 4),
                                                     (1 + dy % 3) * (feature.shape[-1] // 4)), (-2, -1))
                          for scale, feature in chosen.items()}
        sampler = ArcSpatialSampler(chosen, layout.context_frame, self.config["points"])
        if self.keep_in_memory:
            self.ready[layout.sample_id] = (identity, sampler)
        return sampler

    def report(self):
        return {"configuration": self.config, "input_sha256": self.inputs,
                "cache_files_bytes": self.cache_files, "cache_bytes": sum(self.cache_files.values())}
