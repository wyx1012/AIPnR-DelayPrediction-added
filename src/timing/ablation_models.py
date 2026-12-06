"""Phase 3 boundary ablation models: fanout clamping, zero-gate, placement spatial encoder, and residual transforms."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import ARC_FEATURES, NODE_FEATURES
from .model import GeometryMLP, GraphTimingNet, scale_arcs


def clamp_graph_fanout(
    nodes: torch.Tensor,
    arcs: torch.Tensor,
    max_fanout: float | None,
    geom_bounds: dict | None = None,
):
    """Clamp driver out-degree, arc fanout, and optional spatial span features to train-fitted bounds."""
    if max_fanout is None and geom_bounds is None:
        return nodes, arcs
    nodes_c = nodes.clone()
    arcs_c = arcs.clone()
    if max_fanout is not None:
        cap = float(max_fanout)
        log_cap = float(np.log1p(cap))
        nodes_c[:, 5] = nodes_c[:, 5].clamp(max=cap)
        arcs_c[:, 6] = arcs_c[:, 6].clamp(max=cap)
        arcs_c[:, 7] = arcs_c[:, 7].clamp(max=log_cap)
    if geom_bounds is not None:
        max_dx = float(geom_bounds["max_abs_dx"])
        max_dy = float(geom_bounds["max_abs_dy"])
        arcs_c[:, 0] = arcs_c[:, 0].clamp(-max_dx, max_dx)
        arcs_c[:, 1] = arcs_c[:, 1].clamp(-max_dy, max_dy)
        arcs_c[:, 2] = arcs_c[:, 2].clamp(0.0, max_dx)
        arcs_c[:, 3] = arcs_c[:, 3].clamp(0.0, max_dy)
        arcs_c[:, 4] = arcs_c[:, 4].clamp(0.0, float(geom_bounds["max_manhattan_um"]))
        arcs_c[:, 5] = arcs_c[:, 5].clamp(0.0, float(geom_bounds["max_euclidean_um"]))
        arcs_c[:, 8] = arcs_c[:, 8].clamp(0.0, float(geom_bounds["max_hpwl_um"]))
    return nodes_c, arcs_c


class ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Identity() if (stride == 1 and in_ch == out_ch)
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class PlacementSpatialEncoder(nn.Module):
    """Dedicated multi-scale spatial encoder consuming ONLY placement-stage raster channels (c64 output)."""

    def __init__(self, in_ch: int, out_ch: int = 128):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.stage0 = ResBlock2d(64, 96, stride=2)    # 256 -> 128
        self.stage1 = ResBlock2d(96, out_ch, stride=2)  # 128 -> 64
        self.out_norm = nn.GroupNorm(min(8, out_ch), out_ch)

    def forward(self, raw_place: torch.Tensor) -> torch.Tensor:
        h = self.stem(raw_place)
        h = self.stage0(h)
        h = self.stage1(h)
        return F.silu(self.out_norm(h))


class ZeroGateHead(nn.Module):
    """Predict P(arc has any positive delay) from the shared arc & context representation."""

    def __init__(self, node_dim: int, width: int, context_dim: int):
        super().__init__()
        self.context_dim = context_dim
        inputs = 2 * node_dim + len(ARC_FEATURES) + context_dim
        self.layers = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, states: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, context: torch.Tensor | None):
        src, dst = edge_index
        feats = [states[src], states[dst], scale_arcs(arcs)]
        if self.context_dim:
            feats.append(context)
        return self.layers(torch.cat(feats, dim=-1))


class AblationTimingModel(nn.Module):
    """Wraps GeometryMLP / GraphTimingNet with optional fanout clamping, two-stage zero gate, and PlaceCNN."""

    def __init__(
        self,
        backbone_name: str,
        width: int = 64,
        layers: int = 2,
        context_dim: int = 0,
        context_proj_dim: int = 0,
        context_scale_dims: list | None = None,
        max_fanout: float | None = None,
        geom_bounds: dict | None = None,
        zero_gate: bool = False,
        place_cnn_in_ch: int = 0,
        place_cnn_out_ch: int = 128,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.zero_gate = zero_gate
        self.spatial_encoder = PlacementSpatialEncoder(place_cnn_in_ch, place_cnn_out_ch) if place_cnn_in_ch > 0 else None

        if backbone_name == "geometry_mlp":
            self.backbone = GeometryMLP(width=width, context_dim=0)
            node_dim = len(NODE_FEATURES)
        elif backbone_name == "graph_only":
            self.backbone = GraphTimingNet(width=width, layers=layers, context_dim=0)
            node_dim = width
        elif backbone_name in ("raw_raster", "conditioner"):
            self.backbone = GraphTimingNet(
                width=width,
                layers=layers,
                context_dim=context_dim,
                context_proj_dim=context_proj_dim,
                context_scale_dims=context_scale_dims,
            )
            node_dim = width
        else:
            raise ValueError(f"Unsupported backbone_name={backbone_name!r}")

        head_ctx_dim = context_proj_dim or context_dim
        self.gate_head = ZeroGateHead(node_dim, width, head_ctx_dim) if zero_gate else None

    def encode(self, nodes: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor):
        nodes_c, arcs_c = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        return self.backbone.encode(nodes_c, edge_index, arcs_c)

    def decode(self, states: torch.Tensor, edge_index: torch.Tensor, arcs: torch.Tensor, context: torch.Tensor | None = None):
        _, arcs_c = clamp_graph_fanout(states.new_zeros((1, len(NODE_FEATURES))), arcs, self.max_fanout, self.geom_bounds)
        proj_ctx = context
        if getattr(self.backbone, "context_projector", None) is not None:
            proj_ctx = self.backbone.context_projector(context)
        delay_out = self.backbone.head(states, edge_index, arcs_c, proj_ctx)
        if not self.zero_gate:
            return delay_out, None
        gate_logit = self.gate_head(states, edge_index, arcs_c, proj_ctx)
        return delay_out, gate_logit


@dataclass(frozen=True)
class ResidualTransform:
    """Signed heavy-tailed transform z = asinh((y_route - y_base) / scale_ns)."""

    scale_ns: float

    def __post_init__(self):
        if not np.isfinite(self.scale_ns) or self.scale_ns <= 0:
            raise ValueError(f"Invalid residual scale {self.scale_ns}")

    def forward(self, target_ns: torch.Tensor, base_ns: torch.Tensor) -> torch.Tensor:
        return torch.asinh((target_ns - base_ns) / self.scale_ns)

    def inverse(self, z: torch.Tensor, base_ns: torch.Tensor) -> torch.Tensor:
        return torch.clamp(base_ns + self.scale_ns * torch.sinh(z.clamp(-12.0, 12.0)), min=0.0)
