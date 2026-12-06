"""Phase 4 (§8.1): Topological DAG STA (Endpoint Slack, WNS/TNS) & Timing-Driven Intervention Proxy."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from .build_manifest import write_csv
from .runtime import read_manifest, write_json

SEQ_TERMS = {"D", "CK", "CP", "SDN", "RDN", "SI", "SE", "Q", "QN"}
LAUNCH_TERMS = {"Q", "QN"}
CAPTURE_TERMS = {"D"}


def build_dag_topology(nodes_path: str, edges_path: str):
    """Build combinational FF/Q -> FF/D pin DAG directly from CircuitNet nodes.npz and net_edges.npz."""
    names = np.load(nodes_path)["nodes"]
    ne = np.load(edges_path)["net_edges"]
    endpoints = ne[:, :2].astype(np.int64)
    src, dst = endpoints[:, 0], endpoints[:, 1]
    out_deg = np.bincount(src, minlength=len(names))
    in_deg = np.bincount(dst, minlength=len(names))

    inst_in = defaultdict(list)
    inst_out = defaultdict(list)
    inst_has_seq = set()
    sources = []
    sinks = []

    for idx, n in enumerate(names):
        inst, sep, term = str(n).replace("\\", "").rpartition("/")
        if not sep:
            if out_deg[idx] > 0:
                sources.append(idx)
            elif in_deg[idx] > 0:
                sinks.append(idx)
            continue
        if term in SEQ_TERMS:
            inst_has_seq.add(inst)
        if term in LAUNCH_TERMS and out_deg[idx] > 0:
            sources.append(idx)
        elif term in CAPTURE_TERMS and in_deg[idx] > 0:
            sinks.append(idx)
        elif term not in SEQ_TERMS:
            if out_deg[idx] > 0:
                inst_out[inst].append(idx)
            if in_deg[idx] > 0:
                inst_in[inst].append(idx)

    # Map pin -> net_edge outgoing list
    net_adj = defaultdict(list)
    for e_idx, (u, v) in enumerate(zip(src, dst)):
        net_adj[int(u)].append((int(v), int(e_idx)))

    # Map combinational input pin -> cell output pins (with fanout proxy)
    cell_adj = defaultdict(list)
    for inst, ins in inst_in.items():
        if inst in inst_has_seq:
            continue
        outs = inst_out.get(inst, ())
        if not outs or len(ins) > 12:
            continue
        for u in ins:
            for v in outs:
                cell_adj[u].append((v, float(out_deg[v])))

    # Topological wave order (up to 24 combinational stages, DAG-safe cycle cutoff)
    waves = []
    visited = set(sources)
    frontier = list(sources)
    for _ in range(24):
        if not frontier:
            break
        net_edges_wave = []
        cell_edges_wave = []
        nxt_after_net = set()
        for u in frontier:
            for v, e_idx in net_adj.get(u, ()):
                net_edges_wave.append((u, v, e_idx))
                if v not in visited:
                    visited.add(v)
                    nxt_after_net.add(v)
        nxt_after_cell = set()
        for u in nxt_after_net:
            for v, fo in cell_adj.get(u, ()):
                cell_edges_wave.append((u, v, fo))
                if v not in visited:
                    visited.add(v)
                    nxt_after_cell.add(v)
        if not net_edges_wave and not cell_edges_wave:
            break
        waves.append((net_edges_wave, cell_edges_wave))
        frontier = list(nxt_after_cell)

    return len(names), np.asarray(sources, dtype=np.int64), np.asarray(sinks, dtype=np.int64), waves


def propagate_arrival(num_nodes: int, sources: np.ndarray, sinks: np.ndarray, waves: list,
                      arc_delays_ns: np.ndarray, cell_proxy: bool = False):
    """Longest-path topological relaxation returning endpoint arrival vector (ns) & bottleneck edges."""
    arr = np.full(num_nodes, -1.0, dtype=np.float64)
    arr[sources] = 0.0
    prev_edge = np.full(num_nodes, -1, dtype=np.int64)
    prev_pin = np.full(num_nodes, -1, dtype=np.int64)

    for net_wave, cell_wave in waves:
        for u, v, e_idx in net_wave:
            cand = arr[u] + float(arc_delays_ns[e_idx])
            if cand > arr[v]:
                arr[v] = cand
                prev_edge[v] = e_idx
                prev_pin[v] = u
        for u, v, fo in cell_wave:
            # Explicit 14nm FO4 proxy when enabled: 0.015 ns base + 0.006 * log1p(fanout)
            cd = (0.015 + 0.006 * math.log1p(fo)) if cell_proxy else 0.0
            cand = arr[u] + cd
            if cand > arr[v]:
                arr[v] = cand
                prev_edge[v] = -2  # internal cell edge
                prev_pin[v] = u

    sink_arr = arr[sinks]
    reached = sink_arr >= 0.0
    return sinks[reached], sink_arr[reached], prev_pin, prev_edge


def trace_critical_arcs(reached_sinks: np.ndarray, slack: np.ndarray, prev_pin: np.ndarray, prev_edge: np.ndarray,
                        top_frac: float = 0.05) -> set[int]:
    """Collect net_edge indices lying on the worst top_frac endpoint paths."""
    k = max(1, int(math.ceil(top_frac * len(slack))))
    worst_idx = np.argpartition(slack, k - 1)[:k]
    crit_arcs = set()
    for s_pin in reached_sinks[worst_idx]:
        cur = int(s_pin)
        steps = 0
        while cur >= 0 and prev_pin[cur] >= 0 and steps < 64:
            e = int(prev_edge[cur])
            if e >= 0:
                crit_arcs.add(e)
            cur = int(prev_pin[cur])
            steps += 1
    return crit_arcs


def evaluate_closure_on_exports(eval_manifest: Path, export_dirs: dict[str, Path],
                                out_dir: Path, cell_proxy: bool = False):
    """Compare exported model predictions vs Oracle d_route on topological endpoints, WNS/TNS & priority simulation."""
    rows = [r for r in read_manifest(eval_manifest) if r["split"] in ("val", "test")]
    # Verify prediction_index per model
    indexes = {}
    for mname, edir in export_dirs.items():
        with (edir / "prediction_index.csv").open(newline="", encoding="utf-8") as fh:
            indexes[mname] = {r["sample_id"]: edir / r["file"] for r in csv.DictReader(fh)}

    results = {mname: [] for mname in export_dirs}
    for r in rows[:10]:  # Evaluate up to 10 representative layouts per family for fast exact graph propagation
        sid = r["sample_id"]
        if any(sid not in indexes[m] for m in export_dirs):
            continue
        num_nodes, sources, sinks, waves = build_dag_topology(r["timing_route_nodes_path"], r["timing_route_net_edges_path"])
        # Load oracle from first model export
        first_m = next(iter(export_dirs))
        z0 = np.load(indexes[first_m][sid])
        # Use worst valid late/rise-fall channel delay per arc (idx alignment check)
        mask = z0["label_mask"]
        y_true_ns = np.where(mask, z0["y_true"], 0.0).max(1).astype(np.float64)

        _, true_arr, true_prev_p, true_prev_e = propagate_arrival(num_nodes, sources, sinks, waves, y_true_ns, cell_proxy=cell_proxy)
        if len(true_arr) < 50:
            continue
        # Calibrate explicit proxy T_clk at 95th percentile of Oracle endpoint arrival (~5% critical setup slack endpoints)
        t_clk_ns = float(np.percentile(true_arr, 95))
        true_slack = t_clk_ns - true_arr
        oracle_wns_ps = float(min(0.0, true_slack.min())) * 1000.0
        oracle_tns_ps = float(np.minimum(0.0, true_slack).sum()) * 1000.0
        oracle_viol = true_slack < 0.0
        reached_sinks_o, _, _, _ = propagate_arrival(num_nodes, sources, sinks, waves, y_true_ns, cell_proxy=cell_proxy)
        oracle_crit_arcs = trace_critical_arcs(reached_sinks_o, true_slack, true_prev_p, true_prev_e, top_frac=0.05)

        for mname in export_dirs:
            zm = np.load(indexes[mname][sid])
            m_mask = zm["label_mask"]
            y_pred_ns = np.clip(np.where(m_mask, zm["y_pred"], 0.0).max(1).astype(np.float64), 0.0, None)
            rs_p, pred_arr, p_prev_p, p_prev_e = propagate_arrival(num_nodes, sources, sinks, waves, y_pred_ns, cell_proxy=cell_proxy)
            if len(pred_arr) != len(true_arr):
                continue
            pred_slack = t_clk_ns - pred_arr
            pred_wns_ps = float(min(0.0, pred_slack.min())) * 1000.0
            pred_tns_ps = float(np.minimum(0.0, pred_slack).sum()) * 1000.0
            pred_viol = pred_slack < 0.0

            tp = int((pred_viol & oracle_viol).sum())
            fp = int((pred_viol & ~oracle_viol).sum())
            fn = int((~pred_viol & oracle_viol).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            pred_crit_arcs = trace_critical_arcs(rs_p, pred_slack, p_prev_p, p_prev_e, top_frac=0.05)
            crit_jacc = len(pred_crit_arcs & oracle_crit_arcs) / max(1, len(pred_crit_arcs | oracle_crit_arcs))

            # Closed-loop timing-driven weight intervention proxy:
            # Grant 25% interconnect delay optimization relief (e.g. NDR / higher layer / buffer priority)
            # to the top-5% critical net edges flagged by this model, then evaluate true post-route WNS/TNS.
            sim_delays = y_true_ns.copy()
            if pred_crit_arcs:
                idx_flag = np.fromiter(pred_crit_arcs, dtype=np.int64)
                sim_delays[idx_flag] *= 0.75
            _, sim_arr, _, _ = propagate_arrival(num_nodes, sources, sinks, waves, sim_delays, cell_proxy=cell_proxy)
            sim_slack = t_clk_ns - sim_arr
            sim_wns_ps = float(min(0.0, sim_slack.min())) * 1000.0
            sim_tns_ps = float(np.minimum(0.0, sim_slack).sum()) * 1000.0

            err_ps = (pred_arr - true_arr) * 1000.0
            r2 = 1.0 - float((err_ps ** 2).sum()) / max(1e-9, float(((true_arr * 1000.0 - true_arr.mean() * 1000.0) ** 2).sum()))
            rho = float(spearmanr(pred_arr, true_arr).statistic) if np.ptp(true_arr) > 0 else None

            results[mname].append({
                "sample_id": sid, "endpoints": len(true_arr),
                "arr_mae_ps": float(np.abs(err_ps).mean()), "arr_r2": r2, "arr_spearman": rho,
                "wns_abs_err_ps": abs(pred_wns_ps - oracle_wns_ps),
                "tns_rel_err": abs(pred_tns_ps - oracle_tns_ps) / max(1.0, abs(oracle_tns_ps)),
                "viol_precision": prec, "viol_recall": rec, "viol_f1": f1,
                "crit_arc_jaccard": crit_jacc,
                "oracle_wns_ps": oracle_wns_ps, "post_opt_wns_ps": sim_wns_ps,
                "wns_gain_pct": (sim_wns_ps - oracle_wns_ps) / max(1e-6, abs(oracle_wns_ps)) * 100.0,
                "tns_gain_pct": (sim_tns_ps - oracle_tns_ps) / max(1e-6, abs(oracle_tns_ps)) * 100.0,
            })

    summary = []
    for mname, items in results.items():
        if not items:
            continue
        row = {"model": mname, "layouts": len(items), "cell_proxy": cell_proxy}
        for k in ("arr_mae_ps", "arr_r2", "arr_spearman", "wns_abs_err_ps", "tns_rel_err",
                  "viol_precision", "viol_recall", "viol_f1", "crit_arc_jaccard", "wns_gain_pct", "tns_gain_pct"):
            vals = [x[k] for x in items if x[k] is not None]
            row[k] = float(np.mean(vals)) if vals else None
        summary.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "cell_proxy" if cell_proxy else "wire_only"
    write_csv(out_dir / f"closure_summary_{suffix}.csv", summary[0].keys(), summary)
    write_json(out_dir / f"closure_detail_{suffix}.json", {"summary": summary, "per_layout": results})
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family-manifest", type=Path, required=True)
    p.add_argument("--export-spec", action="append", required=True, help="NAME=PATH_TO_EVAL_DIR")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    export_dirs = {}
    for sp in args.export_spec:
        k, v = sp.split("=", 1)
        export_dirs[k] = Path(v)

    for cell_proxy in (False, True):
        s = evaluate_closure_on_exports(args.family_manifest, export_dirs, args.output_dir, cell_proxy=cell_proxy)
        print(f"=== CLOSURE cell_proxy={cell_proxy} ===")
        for r in s:
            print(r)


if __name__ == "__main__":
    main()
