"""Milestone 1: Heterogeneous Net+Cell DAG topology builder, terminal physics, and DAG message-passing backbone."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .ablation_models import clamp_graph_fanout
from .dataset import ARC_FEATURES, NODE_FEATURES
from .model import scale_arcs

TOPO_SCHEMA = "hetero_dag_topo_v2"
MAX_WAVES = 20
WAVE_BINS = (
    (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
    (6, 7), (8, 9), (10, 12), (13, 15), (16, 18), (19, 100),
)

TERM_VOCAB = {
    "UNK": 0,
    "PORT": 1,
    "A": 2,
    "B": 3,
    "C": 4,
    "I": 5,
    "S": 6,
    "Z": 7,
    "ZN": 8,
    "CO": 9,
    "D": 10,
    "Q": 11,
    "CK": 12,
    "RST": 13,
    "O": 14,
    "M": 15,
}
NUM_TERM_TYPES = len(TERM_VOCAB)
CELL_ATTR_DIM = 5
NODE_PHYS_DIM = 6

SEQ_TERMS = frozenset({
    "D", "CK", "CP", "SDN", "RDN", "SI", "SE", "Q", "QN",
    "CE", "CDN", "SETN", "RSTN", "RN", "SN",
})
LAUNCH_TERMS = frozenset({"Q", "QN"})
CAPTURE_TERMS = frozenset({"D"})
OUT_TERMS_HINT = frozenset({"Z", "ZN", "CO", "CON", "Y", "O"})


@dataclass
class HeteroTopology:
    cell_edge_index: torch.Tensor   # [2, E_cell] int64
    cell_edge_attr: torch.Tensor    # [E_cell, CELL_ATTR_DIM] float32
    term_id: torch.Tensor           # [N] int64
    node_phys: torch.Tensor         # [N, NODE_PHYS_DIM] float32
    node_wave: torch.Tensor         # [N] int64

    def to(self, device: torch.device) -> "HeteroTopology":
        return HeteroTopology(
            cell_edge_index=self.cell_edge_index.to(device),
            cell_edge_attr=self.cell_edge_attr.to(device),
            term_id=self.term_id.to(device),
            node_phys=self.node_phys.to(device),
            node_wave=self.node_wave.to(device),
        )


def _classify_term(term: str, has_sep: bool) -> int:
    if not has_sep:
        return TERM_VOCAB["PORT"]
    t = term.upper()
    if t == "ZN":
        return TERM_VOCAB["ZN"]
    if t == "Z":
        return TERM_VOCAB["Z"]
    if t in ("CO", "CON"):
        return TERM_VOCAB["CO"]
    if t == "D":
        return TERM_VOCAB["D"]
    if t in ("Q", "QN"):
        return TERM_VOCAB["Q"]
    if t in ("CK", "CP"):
        return TERM_VOCAB["CK"]
    if t in ("RDN", "SDN", "CDN", "RSTN", "RN", "SN", "CE"):
        return TERM_VOCAB["RST"]
    if t.startswith("A"):
        return TERM_VOCAB["A"]
    if t.startswith("B"):
        return TERM_VOCAB["B"]
    if t.startswith("C"):
        return TERM_VOCAB["C"]
    if t.startswith("I"):
        return TERM_VOCAB["I"]
    if t.startswith("S") or t in ("SE", "SI"):
        return TERM_VOCAB["S"]
    if t.startswith("O") or t == "Y":
        return TERM_VOCAB["O"]
    if t.startswith("M"):
        return TERM_VOCAB["M"]
    return TERM_VOCAB["UNK"]


def _compute_wave_levels(
    n_nodes: int,
    net_src: np.ndarray,
    net_dst: np.ndarray,
    cell_src: np.ndarray,
    cell_dst: np.ndarray,
    is_launch: np.ndarray,
    is_capture: np.ndarray,
) -> np.ndarray:
    """Fast vectorized Kahn topological wave assignment in C-speed SciPy sparse."""
    if len(net_src) == 0 and len(cell_src) == 0:
        return np.zeros(n_nodes, dtype=np.int16)
    all_src = np.concatenate((net_src, cell_src)).astype(np.int32, copy=False)
    all_dst = np.concatenate((net_dst, cell_dst)).astype(np.int32, copy=False)
    ones = np.ones(len(all_src), dtype=np.int32)
    # adj_fwd[dst, src] = edge multiplicity so (adj_fwd @ active_src) counts incoming active predecessors per dst.
    adj_fwd = sparse.csr_matrix((ones, (all_dst, all_src)), shape=(n_nodes, n_nodes))
    in_deg = np.bincount(all_dst, minlength=n_nodes).astype(np.int32)

    roots = is_launch | (in_deg == 0)
    wave = np.full(n_nodes, -1, dtype=np.int16)
    wave[roots] = 0
    in_deg[roots] = 0
    # Capture D sinks never launch outgoing combinational waves.
    active = roots & (~is_capture)

    # First keep a combined active frontier of all resolved non-capture nodes so unblocked nodes
    # stay counted even if partial inputs wait for a deeper branch.
    for w in range(1, MAX_WAVES + 1):
        if not active.any():
            break
        hits = adj_fwd.dot(active.astype(np.int32))
        ready_mask = (wave < 0) & (hits > 0)
        if not ready_mask.any():
            break
        in_deg[ready_mask] -= hits[ready_mask]
        newly_zero = ready_mask & (in_deg <= 0)
        if not newly_zero.any():
            # Unblock reached gates (minor cycle or external tie) to keep monotonic wave progression.
            newly_zero = ready_mask
        wave[newly_zero] = w
        active = newly_zero & (~is_capture)

    remaining = wave < 0
    if remaining.any():
        wave[remaining] = MAX_WAVES
    return wave


def build_hetero_topology(
    names: np.ndarray,
    node_ids: np.ndarray | None,
    graph_nodes: torch.Tensor,
    edge_index: torch.Tensor,
    arcs: torch.Tensor,
) -> HeteroTopology:
    """Build heterogeneous Net+Cell graph edges, terminal IDs, pin physics, and DAG waves."""
    n_nodes = int(graph_nodes.shape[0])
    if node_ids is not None:
        sel_names = names[np.asarray(node_ids, dtype=np.int64)]
    else:
        sel_names = names[:n_nodes]

    ei_np = edge_index.cpu().numpy()
    net_src = ei_np[0].astype(np.int64, copy=False)
    net_dst = ei_np[1].astype(np.int64, copy=False)
    in_deg = np.bincount(net_dst, minlength=n_nodes)
    out_deg = np.bincount(net_src, minlength=n_nodes)

    term_cache: dict[tuple[str, bool], int] = {}
    term_id = np.zeros(n_nodes, dtype=np.int64)
    is_buf_opt = np.zeros(n_nodes, dtype=np.float32)
    is_cts = np.zeros(n_nodes, dtype=np.float32)
    is_seq_pin = np.zeros(n_nodes, dtype=np.float32)
    is_launch = np.zeros(n_nodes, dtype=bool)
    is_capture = np.zeros(n_nodes, dtype=bool)
    inst_pins: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seq_insts: set[str] = set()

    for idx, raw_name in enumerate(sel_names):
        s = str(raw_name)
        if "\\" in s:
            s = s.replace("\\", "")
        inst, sep, term = s.rpartition("/")
        has_sep = bool(sep)
        key = (term, has_sep)
        tid = term_cache.get(key)
        if tid is None:
            tid = _classify_term(term, has_sep)
            term_cache[key] = tid
        term_id[idx] = tid
        if not has_sep:
            if out_deg[idx] > 0:
                is_launch[idx] = True
            continue
        if inst.startswith("FE_OFC") or inst.startswith("FE_OCPC"):
            is_buf_opt[idx] = 1.0
        elif inst.startswith("CTS_"):
            is_cts[idx] = 1.0
        if term in SEQ_TERMS:
            seq_insts.add(inst)
        if term in LAUNCH_TERMS and out_deg[idx] > 0:
            is_launch[idx] = True
        elif term in CAPTURE_TERMS and in_deg[idx] > 0:
            is_capture[idx] = True
        inst_pins[inst].append((idx, term))

    inst_n_in = np.zeros(n_nodes, dtype=np.float32)
    inst_n_out = np.zeros(n_nodes, dtype=np.float32)
    c_src_list: list[int] = []
    c_dst_list: list[int] = []

    for inst, plist in inst_pins.items():
        if inst in seq_insts:
            for idx, _ in plist:
                is_seq_pin[idx] = 1.0
            continue
        outs = [idx for idx, t in plist if out_deg[idx] > 0 and in_deg[idx] == 0]
        if not outs:
            outs = [idx for idx, t in plist if t in OUT_TERMS_HINT and out_deg[idx] > 0]
        out_set = set(outs)
        ins = [idx for idx, t in plist if idx not in out_set and in_deg[idx] > 0 and t not in SEQ_TERMS]
        nin, nout = float(len(ins)), float(len(outs))
        for idx, _ in plist:
            inst_n_in[idx] = nin
            inst_n_out[idx] = nout
        if 1 <= len(ins) <= 8 and 1 <= len(outs) <= 4:
            for u in ins:
                for v in outs:
                    c_src_list.append(u)
                    c_dst_list.append(v)

    if c_src_list:
        cell_src = np.asarray(c_src_list, dtype=np.int64)
        cell_dst = np.asarray(c_dst_list, dtype=np.int64)
        xy = graph_nodes[:, :2].cpu().numpy()
        dxy = xy[cell_dst] - xy[cell_src]
        dist = np.linalg.norm(dxy, axis=1)
        inv_hint = (term_id[cell_dst] == TERM_VOCAB["ZN"]).astype(np.float32)
        c_attr = np.column_stack((
            dxy[:, 0], dxy[:, 1], dist, is_buf_opt[cell_src], inv_hint,
        )).astype(np.float32)
        cell_ei = np.stack((cell_src, cell_dst), axis=0)
    else:
        cell_src = np.zeros(0, dtype=np.int64)
        cell_dst = np.zeros(0, dtype=np.int64)
        cell_ei = np.zeros((2, 0), dtype=np.int64)
        c_attr = np.zeros((0, CELL_ATTR_DIM), dtype=np.float32)

    # Downstream 1-hop load proxy (combinational pin input -> driven output net span + fanout)
    arcs_np = arcs.cpu().numpy()
    manh = np.clip(arcs_np[:, 4], 0.0, 1e4).astype(np.float32)
    net_span = np.zeros(n_nodes, dtype=np.float32)
    np.add.at(net_span, net_src, manh)
    fo_node = np.clip(graph_nodes[:, 5].cpu().numpy(), 0.0, 512.0).astype(np.float32)
    pin_drive_load = net_span + 2.0 * fo_node
    ds_load = np.zeros(n_nodes, dtype=np.float32)
    if len(cell_src):
        np.add.at(ds_load, cell_src, pin_drive_load[cell_dst])
    ds_load = np.log1p(np.clip(ds_load + np.where(out_deg > 0, pin_drive_load, 0.0), 0.0, 1e6)).astype(np.float32)

    node_phys = np.column_stack((
        is_buf_opt, is_cts, is_seq_pin,
        np.log1p(inst_n_in), np.log1p(inst_n_out), ds_load,
    )).astype(np.float32)

    wave = _compute_wave_levels(n_nodes, net_src, net_dst, cell_src, cell_dst, is_launch, is_capture)

    return HeteroTopology(
        cell_edge_index=torch.from_numpy(cell_ei),
        cell_edge_attr=torch.from_numpy(c_attr),
        term_id=torch.from_numpy(term_id),
        node_phys=torch.from_numpy(node_phys),
        node_wave=torch.from_numpy(wave.astype(np.int64)),
    )


def load_or_build_topology(
    row: dict,
    lay,
    cache_dir: Path | None,
    stage: str = "route",
) -> HeteroTopology:
    """Load or build cached heterogeneous cell topology aligned 1:1 with lay.graph.nodes."""
    nodes_key = f"timing_{stage}_nodes_path" if f"timing_{stage}_nodes_path" in row else "timing_nodes_path"
    nodes_path = Path(row[nodes_key])
    n_nodes = int(lay.graph.nodes.shape[0])
    n_edges = int(lay.graph.edge_index.shape[1])

    cpath = None
    sig = None
    if cache_dir is not None:
        st = nodes_path.stat()
        sig = {
            "schema": TOPO_SCHEMA,
            "sample_id": row["sample_id"],
            "stage": stage,
            "nodes_mtime": st.st_mtime_ns,
            "nodes_size": st.st_size,
            "n_nodes": n_nodes,
            "n_edges": n_edges,
        }
        key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
        cpath = cache_dir / f"{key}.pt"
        if cpath.is_file():
            entry = torch.load(cpath, map_location="cpu", weights_only=True, mmap=True)
            if entry.get("sig") == sig:
                return HeteroTopology(
                    cell_edge_index=entry["cell_edge_index"],
                    cell_edge_attr=entry["cell_edge_attr"],
                    term_id=entry["term_id"],
                    node_phys=entry["node_phys"],
                    node_wave=entry["node_wave"],
                )

    names = np.load(nodes_path, allow_pickle=False)["nodes"]
    node_ids = getattr(lay, "node_ids", None)
    if node_ids is None:
        # Recover sorted unique node indices directly from raw net_edges endpoints
        edges_key = f"timing_{stage}_net_edges_path" if f"timing_{stage}_net_edges_path" in row else "timing_net_edges_path"
        raw_e = np.load(row[edges_key], allow_pickle=False)["net_edges"][:, :2].astype(np.int64)
        uniq = np.unique(raw_e)
        if len(uniq) == n_nodes:
            node_ids = uniq
        else:
            raise ValueError(f"{row['sample_id']}: node_ids mismatch ({len(uniq)} vs {n_nodes})")
    else:
        node_ids = node_ids.cpu().numpy()

    topo = build_hetero_topology(names, node_ids, lay.graph.nodes, lay.graph.edge_index, lay.graph.arcs)

    if cache_dir is not None and cpath is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "sig": sig,
            "cell_edge_index": topo.cell_edge_index,
            "cell_edge_attr": topo.cell_edge_attr,
            "term_id": topo.term_id,
            "node_phys": topo.node_phys,
            "node_wave": topo.node_wave,
        }
        with NamedTemporaryFile(dir=cache_dir, suffix=".pt", delete=False) as fh:
            tmp = Path(fh.name)
        try:
            torch.save(entry, tmp)
            tmp.replace(cpath)
        finally:
            tmp.unlink(missing_ok=True)
    return topo


def scatter_mean_max_attn(
    src: torch.Tensor,
    dst: torch.Tensor,
    msg: torch.Tensor,
    attn_logits: torch.Tensor,
    num_nodes: int,
    *,
    with_attn: bool = True,
) -> torch.Tensor:
    """Aggregate edge messages [E, D] into destination nodes [N, 3*D] (or 2*D without attn)."""
    dim = msg.shape[-1]
    if len(src) == 0:
        mult = 3 if with_attn else 2
        return msg.new_zeros((num_nodes, mult * dim))

    sum_buf = msg.new_zeros((num_nodes, dim))
    sum_buf.index_add_(0, dst, msg)
    cnt = msg.new_zeros((num_nodes, 1))
    cnt.index_add_(0, dst, msg.new_ones((len(dst), 1)))
    mean_agg = sum_buf / cnt.clamp_min(1.0)

    max_buf = msg.new_zeros((num_nodes, dim))
    max_buf.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, dim), msg, reduce="amax", include_self=False)

    if not with_attn:
        return torch.cat((mean_agg, max_agg := max_buf), dim=-1)

    m_dst = msg.new_full((num_nodes,), -30.0)
    m_dst.scatter_reduce_(0, dst, attn_logits, reduce="amax", include_self=True)
    exp_w = torch.exp((attn_logits - m_dst[dst]).clamp(-20.0, 20.0))
    denom = msg.new_zeros((num_nodes,))
    denom.index_add_(0, dst, exp_w)
    alpha = exp_w / denom[dst].clamp_min(1e-6)
    attn_buf = msg.new_zeros((num_nodes, dim))
    attn_buf.index_add_(0, dst, msg * alpha.unsqueeze(-1))
    return torch.cat((mean_agg, max_buf, attn_buf), dim=-1)


def _node_scale(nodes: torch.Tensor) -> torch.Tensor:
    out = nodes.clone()
    out[:, 4:6] = torch.log1p(nodes[:, 4:6].clamp_min(0.0))
    return out


def _edge_mlp_chunked(
    mlp: nn.Module,
    h_u_src: torch.Tensor,
    h_u_dst: torch.Tensor,
    e_attr: torch.Tensor,
    u_idx: torch.Tensor,
    v_idx: torch.Tensor,
    chunk_size: int = 750_000,
) -> torch.Tensor:
    """Compute edge messages cleanly, chunking large graphs during inference to cap VRAM."""
    n_edges = len(u_idx)
    if torch.is_grad_enabled() or n_edges <= chunk_size:
        return mlp(torch.cat((h_u_src[u_idx], h_u_dst[v_idx], e_attr), dim=-1))
    parts = []
    for s in range(0, n_edges, chunk_size):
        sec = slice(s, s + chunk_size)
        parts.append(mlp(torch.cat((h_u_src[u_idx[sec]], h_u_dst[v_idx[sec]], e_attr[sec]), dim=-1)))
    return torch.cat(parts, dim=0)


class HeteroBidirBlock(nn.Module):
    """Bidirectional Net + Cell layer with [mean, max, attn] on Net and [mean, max] on Cell."""

    def __init__(self, width: int, net_edge_dim: int, cell_edge_dim: int):
        super().__init__()
        self.net_fwd_msg = nn.Sequential(
            nn.Linear(2 * width + net_edge_dim, width),
            nn.SiLU(),
        )
        self.net_rev_msg = nn.Sequential(
            nn.Linear(2 * width + net_edge_dim, width),
            nn.SiLU(),
        )
        self.net_fwd_score = nn.Linear(width, 1)
        self.net_rev_score = nn.Linear(width, 1)

        self.cell_fwd_msg = nn.Sequential(
            nn.Linear(2 * width + cell_edge_dim, width),
            nn.SiLU(),
        )
        self.cell_rev_msg = nn.Sequential(
            nn.Linear(2 * width + cell_edge_dim, width),
            nn.SiLU(),
        )

        total_in = width + (3 + 3 + 2 + 2) * width
        self.proj = nn.Linear(total_in, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(
        self,
        h: torch.Tensor,
        net_src: torch.Tensor,
        net_dst: torch.Tensor,
        net_attr: torch.Tensor,
        cell_src: torch.Tensor,
        cell_dst: torch.Tensor,
        cell_attr: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        nf_m = _edge_mlp_chunked(self.net_fwd_msg, h, h, net_attr, net_src, net_dst)
        nf_agg = scatter_mean_max_attn(net_src, net_dst, nf_m, self.net_fwd_score(nf_m).squeeze(-1), n_nodes, with_attn=True)
        del nf_m

        nr_m = _edge_mlp_chunked(self.net_rev_msg, h, h, net_attr, net_dst, net_src)
        nr_agg = scatter_mean_max_attn(net_dst, net_src, nr_m, self.net_rev_score(nr_m).squeeze(-1), n_nodes, with_attn=True)
        del nr_m

        if len(cell_src):
            cf_m = _edge_mlp_chunked(self.cell_fwd_msg, h, h, cell_attr, cell_src, cell_dst)
            cf_agg = scatter_mean_max_attn(cell_src, cell_dst, cf_m, cf_m.new_zeros(len(cell_src)), n_nodes, with_attn=False)
            del cf_m
            cr_m = _edge_mlp_chunked(self.cell_rev_msg, h, h, cell_attr, cell_dst, cell_src)
            cr_agg = scatter_mean_max_attn(cell_dst, cell_src, cr_m, cr_m.new_zeros(len(cell_dst)), n_nodes, with_attn=False)
            del cr_m
        else:
            cf_agg = h.new_zeros((n_nodes, 2 * h.shape[1]))
            cr_agg = cf_agg

        h = self.norm1(h + self.proj(torch.cat((h, nf_agg, nr_agg, cf_agg, cr_agg), dim=-1)))
        del nf_agg, nr_agg, cf_agg, cr_agg
        return self.norm2(h + self.ffn(h))


class WaveSweepPass(nn.Module):
    """Topological wave sweep (forward arrival or reverse criticality) across binned DAG levels."""

    def __init__(self, width: int, net_edge_dim: int, cell_edge_dim: int, reverse: bool = False):
        super().__init__()
        self.reverse = reverse
        self.net_msg = nn.Sequential(nn.Linear(2 * width + net_edge_dim, width), nn.SiLU())
        self.net_score = nn.Linear(width, 1)
        self.cell_msg = nn.Sequential(nn.Linear(2 * width + cell_edge_dim, width), nn.SiLU())
        self.upd = nn.Sequential(
            nn.Linear(width + 3 * width + 2 * width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.gate = nn.Linear(width + 3 * width + 2 * width, width)
        self.norm = nn.LayerNorm(width)

    def _run_bin(self, h: torch.Tensor, target_idx: torch.Tensor, lo: int, hi: int,
                 nd_wave: torch.Tensor, cd_wave: torch.Tensor | None,
                 ns: torch.Tensor, nd: torch.Tensor, net_attr: torch.Tensor,
                 cs: torch.Tensor, cd: torch.Tensor, cell_attr: torch.Tensor) -> torch.Tensor:
        dim = h.shape[1]
        local_map = h.new_full((h.shape[0],), -1, dtype=torch.long)
        local_map[target_idx] = torch.arange(len(target_idx), device=h.device)

        em_n = (nd_wave >= lo) & (nd_wave <= hi)
        if em_n.any():
            es, ed, ea = ns[em_n], local_map[nd[em_n]], net_attr[em_n]
            m_n = self.net_msg(torch.cat((h[es], h[target_idx[ed]], ea), dim=-1))
            agg_n = scatter_mean_max_attn(es, ed, m_n, self.net_score(m_n).squeeze(-1), len(target_idx), with_attn=True)
        else:
            agg_n = h.new_zeros((len(target_idx), 3 * dim))

        if len(cs):
            em_c = (cd_wave >= lo) & (cd_wave <= hi)
            if em_c.any():
                ces, ced, cea = cs[em_c], local_map[cd[em_c]], cell_attr[em_c]
                m_c = self.cell_msg(torch.cat((h[ces], h[target_idx[ced]], cea), dim=-1))
                agg_c = scatter_mean_max_attn(ces, ced, m_c, m_c.new_zeros(len(ces)), len(target_idx), with_attn=False)
            else:
                agg_c = h.new_zeros((len(target_idx), 2 * dim))
        else:
            agg_c = h.new_zeros((len(target_idx), 2 * dim))

        h_sub = h[target_idx]
        cat = torch.cat((h_sub, agg_n, agg_c), dim=-1)
        g = torch.sigmoid(self.gate(cat))
        return self.norm((1.0 - g) * h_sub + g * self.upd(cat))

    def forward(
        self,
        h: torch.Tensor,
        node_wave: torch.Tensor,
        net_src: torch.Tensor,
        net_dst: torch.Tensor,
        net_attr: torch.Tensor,
        cell_src: torch.Tensor,
        cell_dst: torch.Tensor,
        cell_attr: torch.Tensor,
    ) -> torch.Tensor:
        if self.reverse:
            ns, nd = net_dst, net_src
            cs, cd = cell_dst, cell_src
            bins = tuple(reversed(WAVE_BINS))
        else:
            ns, nd = net_src, net_dst
            cs, cd = cell_src, cell_dst
            bins = WAVE_BINS

        nd_wave = node_wave[nd]
        cd_wave = node_wave[cd] if len(cd) else None

        large_ckpt = torch.is_grad_enabled() and h.shape[0] > 1_200_000
        for lo, hi in bins:
            n_nodes_bin = (node_wave >= lo) & (node_wave <= hi)
            if not n_nodes_bin.any():
                continue
            target_idx = n_nodes_bin.nonzero(as_tuple=False).squeeze(-1)
            if large_ckpt:
                h_upd = grad_checkpoint(
                    self._run_bin, h, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr,
                    use_reentrant=False,
                )
            else:
                h_upd = self._run_bin(h, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr)
            if torch.is_grad_enabled():
                h = h.index_copy(0, target_idx, h_upd)
            else:
                h.index_copy_(0, target_idx, h_upd)
        return h


class HeteroDAGBackbone(nn.Module):
    """Heterogeneous Net+Cell GNN + Terminal Semantics + Topological Forward/Reverse Wave Sweeps."""

    def __init__(
        self,
        width: int = 64,
        layers: int = 2,
        term_emb_dim: int = 16,
        max_fanout: float | None = 324.0,
        geom_bounds: dict | None = None,
        use_wave_sweep: bool = True,
    ):
        super().__init__()
        self.width = width
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.use_wave_sweep = use_wave_sweep

        self.term_emb = nn.Embedding(NUM_TERM_TYPES, term_emb_dim)
        in_dim = len(NODE_FEATURES) + NODE_PHYS_DIM + term_emb_dim
        self.node_in = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        net_dim = len(ARC_FEATURES)
        self.blocks = nn.ModuleList([HeteroBidirBlock(width, net_dim, CELL_ATTR_DIM) for _ in range(layers)])
        if use_wave_sweep:
            self.fwd_sweep = WaveSweepPass(width, net_dim, CELL_ATTR_DIM, reverse=False)
            self.rev_sweep = WaveSweepPass(width, net_dim, CELL_ATTR_DIM, reverse=True)
        else:
            self.fwd_sweep = None
            self.rev_sweep = None

    def encode(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        arcs: torch.Tensor,
        topo: HeteroTopology,
    ) -> torch.Tensor:
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        phys = topo.node_phys
        if self.max_fanout is not None:
            phys = phys.clone()
            phys[:, 5] = phys[:, 5].clamp(max=8.5)
        x = torch.cat((_node_scale(nc), phys, self.term_emb(topo.term_id)), dim=-1)
        h = self.node_in(x)

        net_src, net_dst = edge_index
        net_attr = scale_arcs(ac)
        cell_src, cell_dst = topo.cell_edge_index
        cell_attr = topo.cell_edge_attr

        use_ckpt = self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if use_ckpt:
                h = grad_checkpoint(
                    block, h, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
            else:
                h = block(h, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)

        if self.use_wave_sweep:
            if use_ckpt:
                h = grad_checkpoint(
                    self.fwd_sweep, h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
                h = grad_checkpoint(
                    self.rev_sweep, h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
            else:
                h = self.fwd_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
                h = self.rev_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
        return h


def _scatter_stats(
    dst: torch.Tensor,
    msg: torch.Tensor,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute segmented [mean, max, log1p_sum] over destination pins without NaNs."""
    dim = msg.shape[-1]
    sum_buf = msg.new_zeros((num_nodes, dim))
    sum_buf.index_add_(0, dst, msg)
    cnt = msg.new_zeros((num_nodes, 1))
    cnt.index_add_(0, dst, msg.new_ones((len(dst), 1)))
    mean_agg = sum_buf / cnt.clamp_min(1.0)
    max_buf = msg.new_zeros((num_nodes, dim))
    max_buf.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, dim), msg, reduce="amax", include_self=False)
    logsum_agg = torch.sign(sum_buf) * torch.log1p(sum_buf.abs())
    return mean_agg, max_buf, logsum_agg


def scatter_mean_max_logsum(
    src: torch.Tensor,
    dst: torch.Tensor,
    msg: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Aggregate edge messages [E, D] into [N, 3*D] = [mean, max, log1p_sum]."""
    if len(src) == 0:
        return msg.new_zeros((num_nodes, 3 * msg.shape[-1]))
    mean_agg, max_buf, logsum_agg = _scatter_stats(dst, msg, num_nodes)
    return torch.cat((mean_agg, max_buf, logsum_agg), dim=-1)


def scatter_mean_max_logsum_attn(
    src: torch.Tensor,
    dst: torch.Tensor,
    msg: torch.Tensor,
    attn_logits: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Aggregate edge messages [E, D] into [N, 4*D] = [mean, max, log1p_sum, softmax_attn]."""
    dim = msg.shape[-1]
    if len(src) == 0:
        return msg.new_zeros((num_nodes, 4 * dim))
    mean_agg, max_buf, logsum_agg = _scatter_stats(dst, msg, num_nodes)
    m_dst = msg.new_full((num_nodes,), -30.0)
    m_dst.scatter_reduce_(0, dst, attn_logits, reduce="amax", include_self=True)
    exp_w = torch.exp((attn_logits - m_dst[dst]).clamp(-20.0, 20.0))
    denom = msg.new_zeros((num_nodes,))
    denom.index_add_(0, dst, exp_w)
    alpha = exp_w / denom[dst].clamp_min(1e-6)
    attn_buf = msg.new_zeros((num_nodes, dim))
    attn_buf.index_add_(0, dst, msg * alpha.unsqueeze(-1))
    return torch.cat((mean_agg, max_buf, logsum_agg, attn_buf), dim=-1)


def _should_ckpt(h: torch.Tensor) -> bool:
    """Only checkpoint activations when needed (large graph or <=32 GiB GPU)."""
    if not (h.requires_grad or torch.is_grad_enabled()):
        return False
    if h.shape[0] > 250_000:
        return True
    if h.device.type == "cuda":
        return torch.cuda.get_device_properties(h.device).total_memory < 34 * (1024 ** 3)
    return False


class HeteroBidirV2Block(nn.Module):
    """Unified-V2 Hetero layer: [mean, max, log1p_sum, attn] Net + [mean, max, log1p_sum] Cell + Virtual Global Node."""

    def __init__(self, width: int, net_edge_dim: int, cell_edge_dim: int, use_vnode_gate: bool = False):
        super().__init__()
        self.net_fwd_msg = nn.Sequential(nn.Linear(2 * width + net_edge_dim, width), nn.SiLU())
        self.net_rev_msg = nn.Sequential(nn.Linear(2 * width + net_edge_dim, width), nn.SiLU())
        self.net_fwd_score = nn.Linear(width, 1)
        self.net_rev_score = nn.Linear(width, 1)

        self.cell_fwd_msg = nn.Sequential(nn.Linear(2 * width + cell_edge_dim, width), nn.SiLU())
        self.cell_rev_msg = nn.Sequential(nn.Linear(2 * width + cell_edge_dim, width), nn.SiLU())

        # Sliced projection: h (D) + nf (4D) + nr (4D) + cf (3D) + cr (3D) = 15D -> D
        self.proj = nn.Linear(15 * width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )
        self.norm2 = nn.LayerNorm(width)

        # Bidirectional Virtual Global Node (mean pool -> scale-invariant across SoC sizes)
        self.vnode_to_node = nn.Linear(width, width)
        self.vnode_gate = nn.Linear(width, width) if use_vnode_gate else None
        if self.vnode_gate is not None:
            nn.init.constant_(self.vnode_gate.bias, -1.0)
        self.vnode_upd = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.vnode_norm = nn.LayerNorm(width)

    def _net_dir_proj(
        self,
        mlp: nn.Module,
        score: nn.Module,
        s_idx: torch.Tensor,
        d_idx: torch.Tensor,
        e_attr: torch.Tensor,
        h: torch.Tensor,
        w_slice: torch.Tensor,
    ) -> torch.Tensor:
        if len(s_idx) == 0:
            return h.new_zeros((h.shape[0], w_slice.shape[0]))
        m = _edge_mlp_chunked(mlp, h, h, e_attr, s_idx, d_idx)
        agg = scatter_mean_max_logsum_attn(s_idx, d_idx, m, score(m).squeeze(-1), h.shape[0])
        del m
        return F.linear(agg, w_slice)

    def _cell_dir_proj(
        self,
        mlp: nn.Module,
        s_idx: torch.Tensor,
        d_idx: torch.Tensor,
        e_attr: torch.Tensor,
        h: torch.Tensor,
        w_slice: torch.Tensor,
    ) -> torch.Tensor:
        if len(s_idx) == 0:
            return h.new_zeros((h.shape[0], w_slice.shape[0]))
        m = _edge_mlp_chunked(mlp, h, h, e_attr, s_idx, d_idx)
        agg = scatter_mean_max_logsum(s_idx, d_idx, m, h.shape[0])
        del m
        return F.linear(agg, w_slice)

    def forward(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        net_src: torch.Tensor,
        net_dst: torch.Tensor,
        net_attr: torch.Tensor,
        cell_src: torch.Tensor,
        cell_dst: torch.Tensor,
        cell_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d = h.shape[1]
        g_bc = self.vnode_to_node(g).unsqueeze(0)
        if self.vnode_gate is not None:
            g_bc = torch.sigmoid(self.vnode_gate(h)) * g_bc
        h_in = h + g_bc
        W = self.proj.weight
        acc = F.linear(h_in, W[:, :d], self.proj.bias)

        sub_ckpt = self.training and torch.is_grad_enabled() and h.shape[0] > 400_000
        for mlp, score, s_idx, d_idx, e_attr, w_sl in (
            (self.net_fwd_msg, self.net_fwd_score, net_src, net_dst, net_attr, W[:, d : 5 * d]),
            (self.net_rev_msg, self.net_rev_score, net_dst, net_src, net_attr, W[:, 5 * d : 9 * d]),
        ):
            if sub_ckpt:
                acc = acc + grad_checkpoint(
                    self._net_dir_proj, mlp, score, s_idx, d_idx, e_attr, h_in, w_sl, use_reentrant=False,
                )
            else:
                acc = acc + self._net_dir_proj(mlp, score, s_idx, d_idx, e_attr, h_in, w_sl)

        for mlp, s_idx, d_idx, e_attr, w_sl in (
            (self.cell_fwd_msg, cell_src, cell_dst, cell_attr, W[:, 9 * d : 12 * d]),
            (self.cell_rev_msg, cell_dst, cell_src, cell_attr, W[:, 12 * d : 15 * d]),
        ):
            if sub_ckpt:
                acc = acc + grad_checkpoint(
                    self._cell_dir_proj, mlp, s_idx, d_idx, e_attr, h_in, w_sl, use_reentrant=False,
                )
            else:
                acc = acc + self._cell_dir_proj(mlp, s_idx, d_idx, e_attr, h_in, w_sl)

        h = self.norm1(h + acc)
        del h_in, acc
        h = self.norm2(h + self.ffn(h))
        g = self.vnode_norm(g + self.vnode_upd(torch.cat((g, h.mean(dim=0)), dim=-1)))
        return h, g


class WaveSweepV2Pass(nn.Module):
    """Unified-V2 topological wave sweep using [mean, max, log1p_sum, attn] Net and [mean, max, log1p_sum] Cell."""

    def __init__(self, width: int, net_edge_dim: int, cell_edge_dim: int, reverse: bool = False):
        super().__init__()
        self.reverse = reverse
        self.net_msg = nn.Sequential(nn.Linear(2 * width + net_edge_dim, width), nn.SiLU())
        self.net_score = nn.Linear(width, 1)
        self.cell_msg = nn.Sequential(nn.Linear(2 * width + cell_edge_dim, width), nn.SiLU())
        # h_sub (D) + net (4D) + cell (3D) = 8D -> D
        self.upd = nn.Sequential(
            nn.Linear(8 * width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.gate = nn.Linear(8 * width, width)
        self.norm = nn.LayerNorm(width)

    def _run_bin(
        self,
        h: torch.Tensor,
        target_idx: torch.Tensor,
        lo: int,
        hi: int,
        nd_wave: torch.Tensor,
        cd_wave: torch.Tensor | None,
        ns: torch.Tensor,
        nd: torch.Tensor,
        net_attr: torch.Tensor,
        cs: torch.Tensor,
        cd: torch.Tensor,
        cell_attr: torch.Tensor,
    ) -> torch.Tensor:
        dim = h.shape[1]
        local_map = h.new_full((h.shape[0],), -1, dtype=torch.long)
        local_map[target_idx] = torch.arange(len(target_idx), device=h.device)

        em_n = (nd_wave >= lo) & (nd_wave <= hi)
        if em_n.any():
            es, ed, ea = ns[em_n], local_map[nd[em_n]], net_attr[em_n]
            m_n = self.net_msg(torch.cat((h[es], h[target_idx[ed]], ea), dim=-1))
            agg_n = scatter_mean_max_logsum_attn(es, ed, m_n, self.net_score(m_n).squeeze(-1), len(target_idx))
        else:
            agg_n = h.new_zeros((len(target_idx), 4 * dim))

        if len(cs):
            em_c = (cd_wave >= lo) & (cd_wave <= hi)
            if em_c.any():
                ces, ced, cea = cs[em_c], local_map[cd[em_c]], cell_attr[em_c]
                m_c = self.cell_msg(torch.cat((h[ces], h[target_idx[ced]], cea), dim=-1))
                agg_c = scatter_mean_max_logsum(ces, ced, m_c, len(target_idx))
            else:
                agg_c = h.new_zeros((len(target_idx), 3 * dim))
        else:
            agg_c = h.new_zeros((len(target_idx), 3 * dim))

        h_sub = h[target_idx]
        cat = torch.cat((h_sub, agg_n, agg_c), dim=-1)
        g = torch.sigmoid(self.gate(cat))
        return self.norm((1.0 - g) * h_sub + g * self.upd(cat))

    def forward(
        self,
        h: torch.Tensor,
        node_wave: torch.Tensor,
        net_src: torch.Tensor,
        net_dst: torch.Tensor,
        net_attr: torch.Tensor,
        cell_src: torch.Tensor,
        cell_dst: torch.Tensor,
        cell_attr: torch.Tensor,
    ) -> torch.Tensor:
        if self.reverse:
            ns, nd, cs, cd, bins = net_dst, net_src, cell_dst, cell_src, tuple(reversed(WAVE_BINS))
        else:
            ns, nd, cs, cd, bins = net_src, net_dst, cell_src, cell_dst, WAVE_BINS

        nd_wave = node_wave[nd]
        cd_wave = node_wave[cd] if len(cd) else None
        large_ckpt = self.training and torch.is_grad_enabled() and h.shape[0] > 800_000
        for lo, hi in bins:
            n_nodes_bin = (node_wave >= lo) & (node_wave <= hi)
            if not n_nodes_bin.any():
                continue
            target_idx = n_nodes_bin.nonzero(as_tuple=False).squeeze(-1)
            if large_ckpt:
                h_upd = grad_checkpoint(
                    self._run_bin, h, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr,
                    use_reentrant=False,
                )
            else:
                h_upd = self._run_bin(h, target_idx, lo, hi, nd_wave, cd_wave, ns, nd, net_attr, cs, cd, cell_attr)
            if torch.is_grad_enabled():
                h = h.index_copy(0, target_idx, h_upd)
            else:
                h.index_copy_(0, target_idx, h_upd)
        return h


class HybridHeteroDAGBackbone(nn.Module):
    """Unified-V2 Hybrid Backbone: [mean, max, log1p_sum, attn] + Virtual Global Node + WaveV2 + Skip Readout."""

    def __init__(
        self,
        width: int = 64,
        layers: int = 2,
        term_emb_dim: int = 16,
        max_fanout: float | None = 324.0,
        geom_bounds: dict | None = None,
        use_wave_sweep: bool = True,
        use_vnode_gate: bool = False,
    ):
        super().__init__()
        self.width = width
        self.max_fanout = float(max_fanout) if max_fanout is not None else None
        self.geom_bounds = geom_bounds
        self.use_wave_sweep = use_wave_sweep

        self.term_emb = nn.Embedding(NUM_TERM_TYPES, term_emb_dim)
        # +1 for PreRoutGNN-style normalized topological wave depth encoding
        in_dim = len(NODE_FEATURES) + NODE_PHYS_DIM + 1 + term_emb_dim
        self.node_in = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.global_init = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        net_dim = len(ARC_FEATURES)
        self.blocks = nn.ModuleList([
            HeteroBidirV2Block(width, net_dim, CELL_ATTR_DIM, use_vnode_gate=use_vnode_gate)
            for _ in range(layers)
        ])
        if use_wave_sweep:
            self.fwd_sweep = WaveSweepV2Pass(width, net_dim, CELL_ATTR_DIM, reverse=False)
            self.rev_sweep = WaveSweepV2Pass(width, net_dim, CELL_ATTR_DIM, reverse=True)
        else:
            self.fwd_sweep = None
            self.rev_sweep = None
        self.out_proj = nn.Linear(2 * width, width)
        self.out_norm = nn.LayerNorm(width)

    def encode(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        arcs: torch.Tensor,
        topo: HeteroTopology,
    ) -> torch.Tensor:
        nc, ac = clamp_graph_fanout(nodes, arcs, self.max_fanout, self.geom_bounds)
        phys = topo.node_phys
        if self.max_fanout is not None:
            phys = phys.clone()
            phys[:, 5] = phys[:, 5].clamp(max=8.5)
        wave_norm = (topo.node_wave.float() / float(MAX_WAVES)).unsqueeze(-1)
        x = torch.cat((_node_scale(nc), phys, wave_norm, self.term_emb(topo.term_id)), dim=-1)
        h0 = self.node_in(x)
        g = self.global_init(h0.mean(dim=0))
        h = h0

        net_src, net_dst = edge_index
        net_attr = scale_arcs(ac)
        cell_src, cell_dst = topo.cell_edge_index
        cell_attr = topo.cell_edge_attr

        use_ckpt = self.training and torch.is_grad_enabled() and _should_ckpt(h)
        for block in self.blocks:
            if use_ckpt:
                h, g = grad_checkpoint(
                    block, h, g, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
            else:
                h, g = block(h, g, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)

        if self.use_wave_sweep:
            if use_ckpt:
                h = grad_checkpoint(
                    self.fwd_sweep, h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
                h = grad_checkpoint(
                    self.rev_sweep, h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr,
                    use_reentrant=False,
                )
            else:
                h = self.fwd_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)
                h = self.rev_sweep(h, topo.node_wave, net_src, net_dst, net_attr, cell_src, cell_dst, cell_attr)

        d = h.shape[1]
        W = self.out_proj.weight
        h_out = F.linear(h0, W[:, :d], self.out_proj.bias) + F.linear(h, W[:, d:])
        return F.silu(self.out_norm(h_out))
