"""Geometry-only and bidirectional pin-graph delay regressors."""

import torch
from torch import nn

from .dataset import ARC_FEATURES, CHANNELS, NODE_FEATURES


def scale_nodes(nodes):
    return torch.cat((nodes[:, :4], nodes[:, 4:6].log1p(), nodes[:, 6:]), dim=1)


def scale_arcs(arcs):
    # Fixed monotone feature scaling. Public arc tensors retain their physical units.
    return torch.cat((torch.asinh(arcs[:, :6] / 10), arcs[:, 6:7].log1p(),
                      arcs[:, 7:8], (arcs[:, 8:9] / 10).log1p()), dim=1)


class DelayHead(nn.Module):
    def __init__(self, node_dim, width, context_dim):
        super().__init__()
        self.context_dim = context_dim
        inputs = 2 * node_dim + len(ARC_FEATURES) + context_dim
        self.layers = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, len(CHANNELS)))
        nn.init.normal_(self.layers[-1].weight, std=0.003)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, states, edge_index, arcs, context):
        src, dst = edge_index
        features = [states[src], states[dst], scale_arcs(arcs)]
        if self.context_dim:
            if context is None or context.shape != (len(arcs), self.context_dim):
                raise ValueError(f"Expected context of shape [{len(arcs)}, {self.context_dim}]")
            features.append(context)
        elif context is not None:
            raise ValueError("Context was supplied to a model with context_dim=0")
        return self.layers(torch.cat(features, dim=-1))


class GeometryMLP(nn.Module):
    """Group A uses scalar endpoint features and arc geometry."""

    def __init__(self, width=32, context_dim=0):
        super().__init__()
        self.head = DelayHead(len(NODE_FEATURES), width, context_dim)

    def encode(self, nodes, edge_index, arcs):
        return scale_nodes(nodes)

    def decode(self, states, edge_index, arcs, context=None):
        return self.head(states, edge_index, arcs, context)

    def forward(self, nodes, edge_index, arcs, context=None):
        return self.decode(self.encode(nodes, edge_index, arcs), edge_index, arcs, context)


class BidirectionalLayer(nn.Module):
    """Aggregate distinct, edge-conditioned mean messages for both directions."""

    def __init__(self, width):
        super().__init__()
        inputs = 2 * width + len(ARC_FEATURES)
        self.forward_message = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))
        self.reverse_message = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, states, src, dst, arcs, in_degree, out_degree):
        src_state, dst_state = states[src], states[dst]
        forward = self.forward_message(torch.cat((src_state, dst_state, arcs), dim=1))
        reverse = self.reverse_message(torch.cat((dst_state, src_state, arcs), dim=1))
        incoming = torch.zeros_like(states).index_add(0, dst, forward) / in_degree
        outgoing = torch.zeros_like(states).index_add(0, src, reverse) / out_degree
        return self.norm(states + self.update(torch.cat((states, incoming, outgoing), dim=1)))


class ContextProjector(nn.Module):
    """Project each ordered spatial scale to an equally sized branch."""

    def __init__(self, scale_dims, proj_dim):
        super().__init__()
        self.dims = tuple(dim for _, dim in scale_dims)
        if (not self.dims or min(self.dims) <= 0
                or len({name for name, _ in scale_dims}) != len(self.dims)):
            raise ValueError("Context projection requires unique scales and positive input dimensions")
        branch_dim = max(16, proj_dim // 2)
        self.branches = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, branch_dim), nn.SiLU())
            for dim in self.dims
        )
        self.project = nn.Sequential(nn.Linear(len(self.dims) * branch_dim, proj_dim),
                                     nn.SiLU(), nn.LayerNorm(proj_dim))

    def forward(self, context):
        parts = context.split(self.dims, dim=-1)
        return self.project(torch.cat([branch(part) for branch, part in zip(self.branches, parts)], dim=-1))


class GraphTimingNet(nn.Module):
    """Groups B–D share residual pin states and an optional spatial context input."""

    def __init__(self, width=32, layers=2, context_dim=0, context_proj_dim: int = 0,
                 context_scale_dims: list | None = None):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(len(NODE_FEATURES), width), nn.SiLU())
        self.layers = nn.ModuleList(BidirectionalLayer(width) for _ in range(layers))
        if context_proj_dim < 0:
            raise ValueError("Context projection dimension must be nonnegative")
        self.context_projector = None
        if context_proj_dim:
            if not context_scale_dims or sum(dim for _, dim in context_scale_dims) != context_dim:
                raise ValueError("Context projection scale dimensions must sum to context_dim")
            self.context_projector = ContextProjector(context_scale_dims, context_proj_dim)
        self.head = DelayHead(width, width, context_proj_dim or context_dim)

    def encode(self, nodes, edge_index, arcs):
        src, dst = edge_index
        state = self.project(scale_nodes(nodes))
        edge_features = scale_arcs(arcs)
        ones = state.new_ones(len(src), 1)
        in_degree = state.new_zeros(len(nodes), 1).index_add(0, dst, ones).clamp_min_(1)
        out_degree = state.new_zeros(len(nodes), 1).index_add(0, src, ones).clamp_min_(1)
        for layer in self.layers:
            state = layer(state, src, dst, edge_features, in_degree, out_degree)
        return state

    def decode(self, states, edge_index, arcs, context=None):
        if self.context_projector is not None:
            if context is None or context.shape != (len(arcs), sum(self.context_projector.dims)):
                raise ValueError("Expected one complete context vector per arc")
            context = self.context_projector(context)
        return self.head(states, edge_index, arcs, context)

    def forward(self, nodes, edge_index, arcs, context=None):
        return self.decode(self.encode(nodes, edge_index, arcs), edge_index, arcs, context)


def make_model(name, width, layers, context_dim=0, context_proj_dim: int = 0,
               context_scale_dims: list | None = None):
    if name == "geometry_mlp" and context_dim == context_proj_dim == 0:
        return GeometryMLP(width=width)
    if name == "graph_only" and context_dim == context_proj_dim == 0:
        return GraphTimingNet(width=width, layers=layers)
    if name in ("raw_raster", "conditioner") and context_dim > 0:
        return GraphTimingNet(width=width, layers=layers, context_dim=context_dim,
                              context_proj_dim=context_proj_dim, context_scale_dims=context_scale_dims)
    raise ValueError(f"Unsupported model/context combination {name!r}/{context_dim}")
