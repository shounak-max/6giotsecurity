"""
Verified Benchmark Report & Audit Generator for 6G Federated IDS.

Reads raw JSON outputs produced by scripts/run_6g_comprehensive_benchmark.py and
scripts/optimize_pareto_defense.py as the sole source of truth, inspects
nftoniotv2/ on disk to record explicit dataset provenance (schema-only vs
traffic-bearing), emits structured CSV and Markdown reports in results/, and
cross-checks every emitted numeric cell against the source JSON within a strict
tolerance before finalizing.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_6g_comprehensive_benchmark import inspect_nftoniotv2_dir

BENCHMARK_METRIC_FIELDS: Tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "rare_class_mean_recall",
    "tail_class_macro_f1",
    "backdoor_asr",
    "atypical_acceptance_rate",
    "ece",
    "mce",
    "brier_score",
    "nll",
    "detection_precision",
    "detection_recall",
    "detection_f1",
    "detection_fpr",
    "detection_fnr",
    "detection_auroc",
    "detection_auprc",
    "privacy_cosine_similarity",
    "latency_median_ms",
    "energy_mj",
    "goodput_mbps",
    "outage_probability",
)

SLICE_METRIC_FIELDS: Tuple[str, ...] = (
    "total_latency_ms",
    "tx_latency_ms",
    "throughput_mbps",
    "goodput_mbps",
    "outage_probability",
    "effective_snr_db",
    "energy_efficiency_bits_per_j",
    "tx_energy_efficiency_bits_per_j",
    "round_energy_efficiency_bits_per_j",
    "energy_mj",
)

PARETO_CORE_NUMERIC_FIELDS: Tuple[str, ...] = (
    "macro_f1",
    "rare_class_mean_recall",
    "detection_f1",
    "atypical_acceptance_rate",
    "backdoor_asr",
    "ece",
    "privacy_cosine_similarity",
    "energy_mj",
    "latency_median_ms",
)

_CLEAN_EXTENDED_COLS: Tuple[Tuple[str, str], ...] = (
    ("accuracy_mean", "Accuracy"),
    ("balanced_accuracy_mean", "Balanced Acc"),
    ("tail_class_macro_f1_mean", "Tail F1"),
    ("backdoor_asr_mean", "Backdoor ASR"),
    ("mce_mean", "MCE"),
    ("brier_score_mean", "Brier"),
    ("nll_mean", "NLL"),
    ("detection_fpr_mean", "Det FPR"),
    ("privacy_cosine_similarity_mean", "Privacy Cos"),
    ("goodput_mbps_mean", "Goodput (Mbps)"),
    ("outage_probability_mean", "Outage Prob"),
)

_ATTACK_EXTENDED_COLS: Tuple[Tuple[str, str], ...] = (
    ("accuracy_mean", "Accuracy"),
    ("balanced_accuracy_mean", "Balanced Acc"),
    ("tail_class_macro_f1_mean", "Tail F1"),
    ("detection_precision_mean", "Det Prec"),
    ("detection_recall_mean", "Det Rec"),
    ("detection_fpr_mean", "Det FPR"),
    ("detection_fnr_mean", "Det FNR"),
    ("detection_auroc_mean", "Det AUROC"),
    ("detection_auprc_mean", "Det AUPRC"),
    ("mce_mean", "MCE"),
    ("brier_score_mean", "Brier"),
    ("nll_mean", "NLL"),
    ("privacy_cosine_similarity_mean", "Privacy Cos"),
    ("latency_median_ms_mean", "Latency (ms)"),
    ("energy_mj_mean", "Energy (mJ)"),
    ("goodput_mbps_mean", "Goodput (Mbps)"),
    ("outage_probability_mean", "Outage Prob"),
)

_COMP_EXTENDED_COLS: Tuple[Tuple[str, str], ...] = (
    ("accuracy_mean", "Accuracy Mean"),
    ("balanced_accuracy_mean", "Bal Acc Mean"),
    ("tail_class_macro_f1_mean", "Tail F1 Mean"),
    ("atypical_acceptance_rate_mean", "Atypical Acc Mean"),
    ("ece_mean", "ECE Mean"),
    ("mce_mean", "MCE Mean"),
    ("brier_score_mean", "Brier Mean"),
    ("nll_mean", "NLL Mean"),
    ("detection_precision_mean", "Det Prec Mean"),
    ("detection_recall_mean", "Det Rec Mean"),
    ("detection_fpr_mean", "Det FPR Mean"),
    ("detection_fnr_mean", "Det FNR Mean"),
    ("detection_auroc_mean", "Det AUROC Mean"),
    ("detection_auprc_mean", "Det AUPRC Mean"),
    ("privacy_cosine_similarity_mean", "Privacy Cos Mean"),
    ("latency_median_ms_mean", "Latency (ms) Mean"),
    ("goodput_mbps_mean", "Goodput (Mbps) Mean"),
    ("outage_probability_mean", "Outage Prob Mean"),
)

_SLICE_EXTENDED_COLS: Tuple[Tuple[str, str], ...] = (
    ("tx_latency_ms_mean", "TX Latency (ms)"),
    ("effective_snr_db_mean", "Effective SNR (dB)"),
    ("energy_efficiency_bits_per_j_mean", "Energy Efficiency (bits/J)"),
    ("tx_energy_efficiency_bits_per_j_mean", "TX Energy Efficiency (bits/J)"),
    ("round_energy_efficiency_bits_per_j_mean", "Round Energy Efficiency (bits/J)"),
)

_PARETO_EXTENDED_BASE_COLS: Tuple[Tuple[str, str], ...] = (
    ("atypical_acceptance_rate", "Atypical Acc"),
    ("privacy_cosine_similarity", "Privacy Cos"),
    ("latency_median_ms", "Latency (ms)"),
)

_SIG_EFFECT_COLS: Tuple[Tuple[str, str, str], ...] = (
    ("wilcoxon_p", "Wilcoxon p", ".4e"),
    ("t_p", "t p", ".4e"),
    ("t_p_holm", "t p (Holm)", ".4e"),
    ("cohens_d", "Cohen d", "+.4f"),
    ("cliffs_delta", "Cliff delta", "+.4f"),
)


def _file_sha256(path: str) -> str:
    """Computes SHA-256 hex digest for an existing file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _opt_float(val: Any) -> float:
    """Converts value to finite float, returning NaN when missing or non-finite."""
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _safe_float(val: Any, default: float = float("nan")) -> float:
    """Converts value to finite float, falling back to default if NaN/Inf/None."""
    out = _opt_float(val)
    return out if math.isfinite(out) else float(default)


def _mean_finite(values: Sequence[float]) -> float:
    """Computes arithmetic mean over finite entries only; returns NaN if none exist."""
    finite_vals = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
    if not finite_vals:
        return float("nan")
    return float(sum(finite_vals) / len(finite_vals))


def _sanitize_text(text: Any) -> str:
    """Replaces em-dashes and en-dashes with ASCII hyphens."""
    return str(text).replace("\u2014", " - ").replace("\u2013", "-")


def _fmt_md(val: float, fmt: str = ".4f") -> str:
    """Formats a finite float for Markdown tables, or 'N/A' when non-finite."""
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        return "N/A"
    return format(float(val), fmt)


def _parse_md_float(cell: str) -> float:
    """Parses a Markdown table numeric cell, mapping 'N/A' or 'nan' to float('nan')."""
    token = cell.strip()
    if token.upper() in {"N/A", "NA", "NAN", ""}:
        return float("nan")
    return float(token)


def _discover_extra_stat_fields(nested_map: Any, known_fields: Sequence[str]) -> List[str]:
    """Discovers any extra *_mean metric base names present in nested stat dicts."""
    known = set(known_fields)
    discovered: set[str] = set()

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if any(isinstance(k, str) and k.endswith("_mean") for k in node.keys()):
            for k, v in node.items():
                if isinstance(k, str) and k.endswith("_mean") and k != "n_seeds_mean":
                    base = k[:-5]
                    if base and base not in known and (isinstance(v, (int, float)) or v is None):
                        discovered.add(base)
            return
        for sub in node.values():
            _walk(sub)

    _walk(nested_map)
    return sorted(discovered)


def _extract_ci_bounds(stat_dict: Dict[str, Any]) -> Tuple[float, float]:
    """Extracts lower and upper confidence bounds across supported JSON field names."""
    if "bootstrap_ci" in stat_dict and isinstance(stat_dict["bootstrap_ci"], (list, tuple)):
        ci = stat_dict["bootstrap_ci"]
        if len(ci) == 2:
            return _opt_float(ci[0]), _opt_float(ci[1])
    low = stat_dict.get(
        "ci_low",
        stat_dict.get("bootstrap_ci_lower", stat_dict.get("ci_lower")),
    )
    high = stat_dict.get(
        "ci_high",
        stat_dict.get("bootstrap_ci_upper", stat_dict.get("ci_upper")),
    )
    return _opt_float(low), _opt_float(high)


def _extract_benchmark_rows(bench_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extracts tidy benchmark rows from summary_by_compression or summary_by_attack."""
    cfg = bench_data.get("config", {})
    dataset_name = str(cfg.get("dataset", "unknown"))
    primary_slice = str(cfg.get("slice_type", "URLLC"))
    default_comp = str(cfg.get("primary_compression", "none"))

    by_comp = bench_data.get("summary_by_compression")
    if isinstance(by_comp, dict) and by_comp:
        comp_items = list(by_comp.items())
        extra_fields = _discover_extra_stat_fields(by_comp, BENCHMARK_METRIC_FIELDS)
    else:
        by_atk = bench_data.get("summary_by_attack", {})
        comp_items = [(default_comp, by_atk)]
        extra_fields = _discover_extra_stat_fields(by_atk, BENCHMARK_METRIC_FIELDS)

    all_fields = list(BENCHMARK_METRIC_FIELDS) + extra_fields
    rows: List[Dict[str, Any]] = []
    for comp_mode, attack_map in comp_items:
        if not isinstance(attack_map, dict):
            continue
        for atk_name, def_map in attack_map.items():
            if not isinstance(def_map, dict):
                continue
            regime = "clean_baseline" if atk_name == "none" else "attack_regime"
            for def_name, stats in def_map.items():
                if not isinstance(stats, dict):
                    continue
                n_seeds_val = _opt_float(stats.get("n_seeds"))
                row: Dict[str, Any] = {
                    "dataset": dataset_name,
                    "regime": regime,
                    "compression": str(comp_mode),
                    "slice_type": primary_slice,
                    "attack": str(atk_name),
                    "defense": str(def_name),
                    "n_seeds": int(round(n_seeds_val)) if math.isfinite(n_seeds_val) else 0,
                }
                for field in all_fields:
                    mean_k = f"{field}_mean"
                    std_k = f"{field}_std"
                    if mean_k in stats:
                        row[mean_k] = _opt_float(stats.get(mean_k))
                        row[std_k] = _opt_float(stats.get(std_k))
                    elif field == "energy_mj" and "total_energy_mj_mean" in stats:
                        row[mean_k] = _opt_float(stats.get("total_energy_mj_mean"))
                        row[std_k] = _opt_float(stats.get("total_energy_mj_std"))
                    else:
                        row[mean_k] = float("nan")
                        row[std_k] = float("nan")
                rows.append(row)
    return rows


def _extract_slice_rows(bench_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extracts 6G slice telemetry rows from summary_by_slice_profile or per_seed_records."""
    rows: List[Dict[str, Any]] = []
    by_slice_comp = bench_data.get("summary_by_slice_profile")

    if isinstance(by_slice_comp, dict) and by_slice_comp:
        extra_fields = _discover_extra_stat_fields(by_slice_comp, SLICE_METRIC_FIELDS)
        all_fields = list(SLICE_METRIC_FIELDS) + extra_fields
        for comp_mode, slice_map in by_slice_comp.items():
            if not isinstance(slice_map, dict):
                continue
            for slice_prof, atk_map in slice_map.items():
                if not isinstance(atk_map, dict):
                    continue
                for atk_name, def_map in atk_map.items():
                    if not isinstance(def_map, dict):
                        continue
                    for def_name, stats in def_map.items():
                        if not isinstance(stats, dict):
                            continue
                        n_seeds_val = _opt_float(stats.get("n_seeds"))
                        row: Dict[str, Any] = {
                            "compression": str(comp_mode),
                            "slice_profile": str(slice_prof),
                            "attack": str(atk_name),
                            "defense": str(def_name),
                            "n_seeds": int(round(n_seeds_val)) if math.isfinite(n_seeds_val) else 0,
                        }
                        for field in all_fields:
                            mean_k = f"{field}_mean"
                            std_k = f"{field}_std"
                            if mean_k in stats:
                                row[mean_k] = _opt_float(stats.get(mean_k))
                                row[std_k] = _opt_float(stats.get(std_k))
                            elif field == "energy_mj" and "total_energy_mj_mean" in stats:
                                row[mean_k] = _opt_float(stats.get("total_energy_mj_mean"))
                                row[std_k] = _opt_float(stats.get("total_energy_mj_std"))
                            else:
                                row[mean_k] = float("nan")
                                row[std_k] = float("nan")
                        rows.append(row)
        return rows

    # Fallback: extract directly from per_seed_records_by_compression or per_seed_records
    cfg = bench_data.get("config", {})
    default_comp = str(cfg.get("primary_compression", "none"))
    default_slice = str(cfg.get("slice_type", "URLLC"))
    per_seed_by_comp = bench_data.get("per_seed_records_by_compression")
    if isinstance(per_seed_by_comp, dict) and per_seed_by_comp:
        comp_seed_items = list(per_seed_by_comp.items())
    else:
        comp_seed_items = [(default_comp, bench_data.get("per_seed_records", {}))]

    for comp_mode, per_seed in comp_seed_items:
        if not isinstance(per_seed, dict):
            continue
        for atk_name, def_map in per_seed.items():
            if not isinstance(def_map, dict):
                continue
            for def_name, trials in def_map.items():
                if not isinstance(trials, list) or not trials:
                    continue
                row = {
                    "compression": str(comp_mode),
                    "slice_profile": default_slice,
                    "attack": str(atk_name),
                    "defense": str(def_name),
                    "n_seeds": len(trials),
                }
                for field in SLICE_METRIC_FIELDS:
                    vals: List[float] = []
                    for t in trials:
                        if not isinstance(t, dict):
                            continue
                        sm = t.get("slice_metrics", {})
                        if not isinstance(sm, dict):
                            sm = {}
                        if field == "energy_mj":
                            v = t.get("energy_mj", sm.get("energy_mj", sm.get("total_energy_mj")))
                        elif field == "goodput_mbps":
                            v = sm.get("goodput_mbps", sm.get("throughput_mbps"))
                        else:
                            v = sm.get(field)
                        fv = _opt_float(v)
                        if math.isfinite(fv):
                            vals.append(fv)
                    if vals:
                        mean_v = sum(vals) / len(vals)
                        var_v = sum((x - mean_v) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
                        row[f"{field}_mean"] = mean_v
                        row[f"{field}_std"] = math.sqrt(var_v)
                    else:
                        row[f"{field}_mean"] = float("nan")
                        row[f"{field}_std"] = float("nan")
                rows.append(row)
    return rows


def _extract_holm_value(stat: Dict[str, Any], key: str) -> float:
    """Extracts Holm-adjusted p-value without silently substituting unadjusted p-values."""
    direct = _opt_float(stat.get(key))
    if math.isfinite(direct):
        return direct
    holm_obj = stat.get("holm_adjusted_p")
    if isinstance(holm_obj, dict):
        base_key = key[:-5] if key.endswith("_holm") else key
        return _opt_float(holm_obj.get(base_key, holm_obj.get(key)))
    if key == "wilcoxon_p_holm":
        return _opt_float(holm_obj)
    return float("nan")


def _build_significance_row(
    stat: Dict[str, Any],
    identifiers: Dict[str, str],
) -> Dict[str, Any]:
    """Builds one normalized significance row from a pairwise comparison stat dict."""
    ci_low, ci_high = _extract_ci_bounds(stat)
    wilc_p = _opt_float(stat.get("wilcoxon_p", stat.get("p_value_wilcoxon")))
    holm_p = _extract_holm_value(stat, "wilcoxon_p_holm")
    t_p = _opt_float(stat.get("t_p"))
    t_p_holm = _extract_holm_value(stat, "t_p_holm")
    tost_p = _opt_float(stat.get("tost_p", stat.get("p_tost")))
    cohens_d = _opt_float(stat.get("cohens_d"))
    cliffs_delta = _opt_float(stat.get("cliffs_delta"))
    n_obs = _opt_float(stat.get("n"))
    return {
        **identifiers,
        "n": int(round(n_obs)) if math.isfinite(n_obs) else 0,
        "mean_diff": _opt_float(stat.get("mean_diff")),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "wilcoxon_p": wilc_p,
        "wilcoxon_p_holm": holm_p,
        "t_p": t_p,
        "t_p_holm": t_p_holm,
        "tost_p": tost_p,
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
    }


def _extract_significance_rows(
    bench_data: Dict[str, Any],
    extra_sig_data: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Extracts pairwise statistical significance rows across compression modes."""
    cfg = bench_data.get("config", {})
    default_comp = str(cfg.get("primary_compression", "none"))
    by_comp = bench_data.get("statistical_comparisons_by_compression")
    if isinstance(by_comp, dict) and by_comp:
        comp_items = list(by_comp.items())
    else:
        raw_comp = bench_data.get("statistical_comparisons")
        if isinstance(raw_comp, dict) and raw_comp:
            comp_items = [(default_comp, raw_comp)]
        elif isinstance(extra_sig_data, dict) and extra_sig_data:
            if isinstance(extra_sig_data.get("statistical_comparisons_by_compression"), dict):
                comp_items = list(extra_sig_data["statistical_comparisons_by_compression"].items())
            elif isinstance(extra_sig_data.get("statistical_comparisons"), dict):
                comp_items = [(default_comp, extra_sig_data["statistical_comparisons"])]
            else:
                comp_items = [(default_comp, extra_sig_data)]
        else:
            comp_items = []

    rows: List[Dict[str, Any]] = []
    for comp_mode, atk_map in comp_items:
        if not isinstance(atk_map, dict):
            continue
        for atk_name, base_map in atk_map.items():
            if not isinstance(base_map, dict):
                continue
            for base_name, metric_map in base_map.items():
                if not isinstance(metric_map, dict):
                    continue
                for metric_name, stat in metric_map.items():
                    if not isinstance(stat, dict):
                        continue
                    rows.append(
                        _build_significance_row(
                            stat,
                            {
                                "compression": str(comp_mode),
                                "attack": str(atk_name),
                                "baseline": str(base_name),
                                "metric": str(metric_name),
                            },
                        )
                    )
    return rows


def _extract_pareto_rows(pareto_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts Pareto candidate rows and all emitted scalar numeric metrics."""
    if not isinstance(pareto_data, dict):
        return []
    candidates = [r for r in pareto_data.get("all_candidates", []) if isinstance(r, dict)]
    if not candidates:
        return []

    front_ids = {
        r.get("candidate_id")
        for r in pareto_data.get("pareto_front", [])
        if isinstance(r, dict) and "candidate_id" in r
    }
    knee = pareto_data.get("selected_knee_point") or {}
    knee_id = knee.get("candidate_id") if isinstance(knee, dict) else None

    reserved = {
        "candidate_id",
        "defense_name",
        "model_type",
        "compression",
        "in_pareto_front",
        "is_knee_point",
        "seed",
        "seeds",
        "n_seeds",
        *PARETO_CORE_NUMERIC_FIELDS,
    }
    extra_numeric_fields = sorted(
        {
            k
            for rec in candidates
            for k, v in rec.items()
            if isinstance(k, str)
            and k not in reserved
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
        }
    )
    all_numeric_fields = list(PARETO_CORE_NUMERIC_FIELDS) + extra_numeric_fields

    rows: List[Dict[str, Any]] = []
    for rec in candidates:
        cid = str(rec.get("candidate_id", ""))
        row: Dict[str, Any] = {
            "candidate_id": cid,
            "defense_name": str(rec.get("defense_name", "")),
            "model_type": str(rec.get("model_type", "")),
            "compression": str(rec.get("compression", "none")),
            "in_pareto_front": "YES" if cid in front_ids else "NO",
            "is_knee_point": "YES" if cid == knee_id else "NO",
        }
        for field in all_numeric_fields:
            row[field] = _opt_float(rec.get(field))
        rows.append(row)
    return rows


def _extract_pareto_compression_comparison(pareto_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts compression_comparison numeric entries from Pareto JSON if present."""
    if not isinstance(pareto_data, dict):
        return []
    comp_cmp = pareto_data.get("compression_comparison")
    if not isinstance(comp_cmp, dict) or not comp_cmp:
        return []

    rows: List[Dict[str, Any]] = []

    def _collect(prefix: Tuple[str, ...], obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                _collect(prefix + (str(k),), v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            comp_label = prefix[0] if prefix else "all"
            metric_label = ".".join(prefix[1:]) if len(prefix) > 1 else (prefix[0] if prefix else "value")
            rows.append({
                "compression": comp_label,
                "metric": metric_label,
                "value": _opt_float(obj),
            })

    _collect((), comp_cmp)
    return rows


def _extract_pareto_knee_significance(pareto_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts knee_vs_baselines_significance stat entries from Pareto JSON if present."""
    if not isinstance(pareto_data, dict):
        return []
    knee_sig = pareto_data.get("knee_vs_baselines_significance")
    if not isinstance(knee_sig, dict) or not knee_sig:
        return []

    stat_markers = {"mean_diff", "wilcoxon_p", "p_value_wilcoxon", "t_p", "tost_p"}
    rows: List[Dict[str, Any]] = []

    def _walk(path: Tuple[str, ...], node: Any) -> None:
        if not isinstance(node, dict):
            return
        if any(m in node for m in stat_markers):
            if len(path) >= 3:
                scope = "/".join(path[:-2])
                baseline = path[-2]
                metric = path[-1]
            elif len(path) == 2:
                scope = "all"
                baseline, metric = path[0], path[1]
            elif len(path) == 1:
                scope = "all"
                baseline, metric = path[0], "summary"
            else:
                scope, baseline, metric = "all", "baseline", "summary"
            rows.append(
                _build_significance_row(
                    node,
                    {
                        "scope": scope,
                        "baseline": baseline,
                        "metric": metric,
                    },
                )
            )
            return
        for k, v in node.items():
            _walk(path + (str(k),), v)

    _walk((), knee_sig)
    return rows


def _write_csv(path: str, rows: List[Dict[str, Any]], float_fmt: str = "{:.6f}") -> None:
    """Writes structured rows to CSV with deterministic floating-point formatting."""
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out_row: Dict[str, Any] = {}
            for k in fieldnames:
                v = row[k]
                if isinstance(v, float):
                    out_row[k] = float_fmt.format(v) if math.isfinite(v) else "nan"
                else:
                    out_row[k] = v
            writer.writerow(out_row)


def _summarize_compression_modes(benchmark_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates finite mean metrics across attacks per (compression, defense) strictly from benchmark_rows."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in benchmark_rows:
        key = (row["compression"], row["defense"])
        grouped.setdefault(key, []).append(row)

    mean_cols: List[str] = []
    if benchmark_rows:
        mean_cols = [k for k in benchmark_rows[0].keys() if k.endswith("_mean")]
    else:
        mean_cols = [f"{f}_mean" for f in BENCHMARK_METRIC_FIELDS]

    summary_rows: List[Dict[str, Any]] = []
    for (comp_mode, def_name), items in sorted(grouped.items()):
        out: Dict[str, Any] = {
            "compression": comp_mode,
            "defense": def_name,
            "n_regimes": len(items),
        }
        for col in mean_cols:
            out[col] = _mean_finite([x.get(col, float("nan")) for x in items])
        summary_rows.append(out)
    return summary_rows


def _summarize_slice_profiles(slice_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates finite 6G slice telemetry per (compression, slice_profile) from slice_rows."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in slice_rows:
        key = (row["compression"], row["slice_profile"])
        grouped.setdefault(key, []).append(row)

    mean_cols: List[str] = []
    if slice_rows:
        mean_cols = [k for k in slice_rows[0].keys() if k.endswith("_mean")]
    else:
        mean_cols = [f"{f}_mean" for f in SLICE_METRIC_FIELDS]

    summary_rows: List[Dict[str, Any]] = []
    for (comp_mode, slice_prof), items in sorted(grouped.items()):
        out: Dict[str, Any] = {
            "compression": comp_mode,
            "slice_profile": slice_prof,
            "n_cells": len(items),
        }
        for col in mean_cols:
            out[col] = _mean_finite([x.get(col, float("nan")) for x in items])
        summary_rows.append(out)
    return summary_rows


def _append_dynamic_md_table(
    lines: List[str],
    title: str,
    marker: str,
    id_headers: Sequence[Tuple[str, str]],
    metric_cols: Sequence[Tuple[str, str, str]],
    rows: Sequence[Dict[str, Any]],
) -> None:
    """Appends a Markdown table section with explicit HTML marker for verification."""
    if not rows or not metric_cols:
        return
    headers = [h for _, h in id_headers] + [h for _, h, _ in metric_cols]
    aligns = [":---"] * len(id_headers) + [":---:"] * len(metric_cols)
    lines.extend([
        "",
        title,
        "",
        marker,
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ])
    for r in rows:
        id_cells = [_sanitize_text(r.get(k, "")) for k, _ in id_headers]
        val_cells = [_fmt_md(r.get(k, float("nan")), fmt) for k, _, fmt in metric_cols]
        lines.append("| " + " | ".join(id_cells + val_cells) + " |")


def _build_markdown_report(
    bench_data: Dict[str, Any],
    pareto_data: Optional[Dict[str, Any]],
    dataset_status: Dict[str, Any],
    benchmark_rows: List[Dict[str, Any]],
    comp_summary_rows: List[Dict[str, Any]],
    slice_summary_rows: List[Dict[str, Any]],
    sig_rows: List[Dict[str, Any]],
    pareto_rows: List[Dict[str, Any]],
    pareto_comp_rows: Optional[List[Dict[str, Any]]] = None,
    pareto_sig_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Formats verified tables into a Markdown report without long dashes or fabricated values."""
    cfg = bench_data.get("config", {})
    clean_rows = [r for r in benchmark_rows if r["regime"] == "clean_baseline"]
    attack_rows = [r for r in benchmark_rows if r["regime"] == "attack_regime"]

    lines: List[str] = [
        "# Verified 6G Federated IDS Benchmark Report",
        "",
        "## 1. Dataset Provenance and nftoniotv2/ Inspection",
        "",
        f"- Evaluation Dataset Configured: `{_sanitize_text(cfg.get('dataset', 'unknown'))}`",
        f"- `nftoniotv2/` Inspection Status: `{_sanitize_text(dataset_status.get('status', 'unknown'))}`",
        f"- Traffic Rows Found in `nftoniotv2/`: `{dataset_status.get('traffic_rows_found', 0)}`",
        f"- Parquet Traffic Present: `{dataset_status.get('has_parquet_traffic', False)}`",
        f"- Inspection Note: {_sanitize_text(dataset_status.get('message', ''))}",
        "",
        "## 2. Experimental Configuration",
        "",
        f"- Samples: `{cfg.get('n_samples', 'N/A')}` | Features: `{cfg.get('n_features', 'N/A')}`",
        f"- Clients: `{cfg.get('num_clients', 'N/A')}` (Malicious: `{cfg.get('num_malicious', 'N/A')}`, Dirichlet alpha: `{cfg.get('alpha', 'N/A')}`)",
        f"- Rounds: `{cfg.get('num_rounds', 'N/A')}` | Local Epochs: `{cfg.get('local_epochs', 1)}` | Model: `{_sanitize_text(cfg.get('model_type', 'unknown'))}`",
        f"- Seeds ({len(cfg.get('seeds', []))}): `{cfg.get('seeds', [])}`",
        f"- Compression Modes: `{cfg.get('compressions', [cfg.get('primary_compression', 'none')])}`",
        f"- 6G Slice Profiles: `{cfg.get('slice_profiles', [cfg.get('slice_type', 'URLLC')])}`",
        f"- Attacks Evaluated ({len(cfg.get('attacks', []))}): `{cfg.get('attacks', [])}`",
        "",
        "## 3. Clean Baselines (attack = none)",
        "",
        "<!-- TABLE:CLEAN_BASELINES -->",
        "| Compression | Defense | Macro-F1 | Rare Recall | Atypical Acc | ECE | Energy (mJ) | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in clean_rows:
        lines.append(
            f"| {_sanitize_text(r['compression'])} | {_sanitize_text(r['defense'])} | "
            f"{_fmt_md(r['macro_f1_mean'])} +/- {_fmt_md(r['macro_f1_std'])} | "
            f"{_fmt_md(r['rare_class_mean_recall_mean'])} +/- {_fmt_md(r['rare_class_mean_recall_std'])} | "
            f"{_fmt_md(r['atypical_acceptance_rate_mean'])} | "
            f"{_fmt_md(r['ece_mean'])} | "
            f"{_fmt_md(r['energy_mj_mean'])} | "
            f"{_fmt_md(r['latency_median_ms_mean'])} |"
        )

    _append_dynamic_md_table(
        lines,
        title="### 3b. Clean Baselines Extended Metrics",
        marker="<!-- TABLE:CLEAN_EXTENDED_METRICS -->",
        id_headers=(("compression", "Compression"), ("defense", "Defense")),
        metric_cols=[(k, h, ".6f" if k == "outage_probability_mean" else ".4f") for k, h in _CLEAN_EXTENDED_COLS],
        rows=clean_rows,
    )

    lines.extend([
        "",
        "## 4. Attack Regimes",
        "",
        "<!-- TABLE:ATTACK_REGIMES -->",
        "| Compression | Attack | Defense | Macro-F1 | Rare Recall | Backdoor ASR | Det F1 | Atypical Acc | ECE |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in attack_rows:
        lines.append(
            f"| {_sanitize_text(r['compression'])} | {_sanitize_text(r['attack'])} | {_sanitize_text(r['defense'])} | "
            f"{_fmt_md(r['macro_f1_mean'])} +/- {_fmt_md(r['macro_f1_std'])} | "
            f"{_fmt_md(r['rare_class_mean_recall_mean'])} | "
            f"{_fmt_md(r['backdoor_asr_mean'])} +/- {_fmt_md(r['backdoor_asr_std'])} | "
            f"{_fmt_md(r['detection_f1_mean'])} | "
            f"{_fmt_md(r['atypical_acceptance_rate_mean'])} | "
            f"{_fmt_md(r['ece_mean'])} |"
        )

    _append_dynamic_md_table(
        lines,
        title="### 4b. Attack Regimes Detection, Calibration, Privacy, and Edge Metrics",
        marker="<!-- TABLE:ATTACK_EXTENDED_METRICS -->",
        id_headers=(("compression", "Compression"), ("attack", "Attack"), ("defense", "Defense")),
        metric_cols=[(k, h, ".6f" if k == "outage_probability_mean" else ".4f") for k, h in _ATTACK_EXTENDED_COLS],
        rows=attack_rows,
    )

    known_bench_mean_cols = {f"{f}_mean" for f in BENCHMARK_METRIC_FIELDS}
    extra_bench_cols = [
        (k, k[:-5], ".6f" if "outage" in k else ".4f")
        for k in (benchmark_rows[0].keys() if benchmark_rows else ())
        if k.endswith("_mean") and k not in known_bench_mean_cols
    ]
    if extra_bench_cols:
        _append_dynamic_md_table(
            lines,
            title="### 4c. Additional Emitted Benchmark Metrics",
            marker="<!-- TABLE:BENCHMARK_EXTRA_METRICS -->",
            id_headers=(("compression", "Compression"), ("attack", "Attack"), ("defense", "Defense")),
            metric_cols=extra_bench_cols,
            rows=benchmark_rows,
        )

    lines.extend([
        "",
        "## 5. Compression Mode Summary (none vs topk)",
        "",
        "<!-- TABLE:COMPRESSION_SUMMARY -->",
        "| Compression | Defense | Regimes | Macro-F1 Mean | Rare Recall Mean | Backdoor ASR Mean | Det F1 Mean | Energy (mJ) Mean |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in comp_summary_rows:
        lines.append(
            f"| {_sanitize_text(r['compression'])} | {_sanitize_text(r['defense'])} | {r['n_regimes']} | "
            f"{_fmt_md(r['macro_f1_mean'])} | {_fmt_md(r['rare_class_mean_recall_mean'])} | "
            f"{_fmt_md(r['backdoor_asr_mean'])} | {_fmt_md(r['detection_f1_mean'])} | {_fmt_md(r['energy_mj_mean'])} |"
        )

    _append_dynamic_md_table(
        lines,
        title="### 5b. Compression Mode Extended Summary",
        marker="<!-- TABLE:COMPRESSION_EXTENDED -->",
        id_headers=(("compression", "Compression"), ("defense", "Defense"), ("n_regimes", "Regimes")),
        metric_cols=[(k, h, ".6f" if k == "outage_probability_mean" else ".4f") for k, h in _COMP_EXTENDED_COLS],
        rows=comp_summary_rows,
    )

    lines.extend([
        "",
        "## 6. 6G Slice Telemetry Summary",
        "",
        "<!-- TABLE:SLICE_TELEMETRY -->",
        "| Compression | Slice Profile | Cells | Total Latency (ms) | Throughput (Mbps) | Goodput (Mbps) | Outage Prob | Energy (mJ) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in slice_summary_rows:
        lines.append(
            f"| {_sanitize_text(r['compression'])} | {_sanitize_text(r['slice_profile'])} | {r['n_cells']} | "
            f"{_fmt_md(r['total_latency_ms_mean'])} | {_fmt_md(r['throughput_mbps_mean'])} | "
            f"{_fmt_md(r['goodput_mbps_mean'])} | {_fmt_md(r['outage_probability_mean'], '.6f')} | {_fmt_md(r['energy_mj_mean'])} |"
        )

    known_slice_mean_cols = {f"{f}_mean" for f in SLICE_METRIC_FIELDS}
    extra_slice_cols = [
        (k, k[:-5], ".6f" if "outage" in k else ".4f")
        for k in (slice_summary_rows[0].keys() if slice_summary_rows else ())
        if k.endswith("_mean") and k not in known_slice_mean_cols
    ]
    _append_dynamic_md_table(
        lines,
        title="### 6b. 6G Slice Extended Telemetry",
        marker="<!-- TABLE:SLICE_EXTENDED -->",
        id_headers=(("compression", "Compression"), ("slice_profile", "Slice Profile"), ("n_cells", "Cells")),
        metric_cols=[(k, h, ".4f") for k, h in _SLICE_EXTENDED_COLS] + extra_slice_cols,
        rows=slice_summary_rows,
    )

    if pareto_rows or pareto_comp_rows or pareto_sig_rows:
        knee = (pareto_data or {}).get("selected_knee_point") or {}
        lines.extend([
            "",
            "## 7. Multi-Objective Pareto Frontier Summary",
            "",
            f"- Selected Knee Point: `{_sanitize_text(knee.get('candidate_id', 'unknown'))}`",
        ])
        if pareto_rows:
            lines.extend([
                "",
                "<!-- TABLE:PARETO_FRONTIER -->",
                "| Candidate | Compression | Pareto | Knee | Macro-F1 | Rare Recall | Backdoor ASR | Det F1 | ECE | Energy (mJ) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in pareto_rows:
                lines.append(
                    f"| {_sanitize_text(r['candidate_id'])} | {_sanitize_text(r['compression'])} | {r['in_pareto_front']} | {r['is_knee_point']} | "
                    f"{_fmt_md(r['macro_f1'])} | {_fmt_md(r['rare_class_mean_recall'])} | "
                    f"{_fmt_md(r['backdoor_asr'])} | {_fmt_md(r['detection_f1'])} | "
                    f"{_fmt_md(r['ece'])} | {_fmt_md(r['energy_mj'])} |"
                )

            pareto_extra_keys = [
                (k, k, ".6f" if "outage" in k else ".4f")
                for k in pareto_rows[0].keys()
                if k not in {
                    "candidate_id",
                    "defense_name",
                    "model_type",
                    "compression",
                    "in_pareto_front",
                    "is_knee_point",
                    *PARETO_CORE_NUMERIC_FIELDS,
                }
            ]
            _append_dynamic_md_table(
                lines,
                title="### 7b. Pareto Candidate Extended Metrics",
                marker="<!-- TABLE:PARETO_EXTENDED -->",
                id_headers=(
                    ("candidate_id", "Candidate"),
                    ("defense_name", "Defense"),
                    ("model_type", "Model"),
                    ("compression", "Compression"),
                ),
                metric_cols=[(k, h, ".4f") for k, h in _PARETO_EXTENDED_BASE_COLS] + pareto_extra_keys,
                rows=pareto_rows,
            )

        if pareto_comp_rows:
            _append_dynamic_md_table(
                lines,
                title="### 7c. Pareto Compression Comparison",
                marker="<!-- TABLE:PARETO_COMPRESSION_COMPARISON -->",
                id_headers=(("compression", "Compression"), ("metric", "Metric")),
                metric_cols=(("value", "Value", ".4f"),),
                rows=pareto_comp_rows,
            )

        if pareto_sig_rows:
            lines.extend([
                "",
                "### 7d. Knee vs Baselines Statistical Significance",
                "",
                "<!-- TABLE:PARETO_KNEE_SIGNIFICANCE -->",
                "| Scope | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p | Cohen d |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in pareto_sig_rows:
                lines.append(
                    f"| {_sanitize_text(r['scope'])} | {_sanitize_text(r['baseline'])} | {_sanitize_text(r['metric'])} | "
                    f"{_fmt_md(r['mean_diff'], '+.4f')} | [{_fmt_md(r['ci_low'], '+.4f')}, {_fmt_md(r['ci_high'], '+.4f')}] | "
                    f"{_fmt_md(r['wilcoxon_p_holm'], '.4e')} | {_fmt_md(r['tost_p'], '.4e')} | {_fmt_md(r['cohens_d'], '+.4f')} |"
                )

    lines.extend([
        "",
        "## 8. Statistical Significance (Wilcoxon, Holm-Bonferroni, TOST, Bootstrap CI)",
        "",
        "<!-- TABLE:STATISTICAL_SIGNIFICANCE -->",
        "| Compression | Attack | Baseline | Metric | Mean Diff | 95% Bootstrap CI | Wilcoxon p (Holm) | TOST p |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for r in sig_rows:
        lines.append(
            f"| {_sanitize_text(r['compression'])} | {_sanitize_text(r['attack'])} | {_sanitize_text(r['baseline'])} | {_sanitize_text(r['metric'])} | "
            f"{_fmt_md(r['mean_diff'], '+.4f')} | [{_fmt_md(r['ci_low'], '+.4f')}, {_fmt_md(r['ci_high'], '+.4f')}] | "
            f"{_fmt_md(r['wilcoxon_p_holm'], '.4e')} | {_fmt_md(r['tost_p'], '.4e')} |"
        )

    _append_dynamic_md_table(
        lines,
        title="### 8b. Additional Significance Tests and Effect Sizes",
        marker="<!-- TABLE:STATISTICAL_EFFECT_SIZES -->",
        id_headers=(
            ("compression", "Compression"),
            ("attack", "Attack"),
            ("baseline", "Baseline"),
            ("metric", "Metric"),
        ),
        metric_cols=_SIG_EFFECT_COLS,
        rows=sig_rows,
    )

    return _sanitize_text("\n".join(lines) + "\n")


def _assert_close(
    observed: float,
    expected: float,
    abs_tol: float,
    rel_tol: float,
    label: str,
) -> Tuple[float, float]:
    """Asserts observed matches expected within abs_tol or rel_tol, with strict NaN parity."""
    if math.isnan(expected):
        if math.isnan(observed):
            return 0.0, 0.0
        raise ValueError(f"Verification mismatch at {label}: observed={observed}, expected=NaN")
    if math.isnan(observed):
        raise ValueError(f"Verification mismatch at {label}: observed=NaN, expected={expected}")
    if not (math.isfinite(observed) and math.isfinite(expected)):
        if observed == expected:
            return 0.0, 0.0
        raise ValueError(f"Verification mismatch at {label}: observed={observed}, expected={expected}")

    abs_err = abs(observed - expected)
    rel_err = abs_err / max(abs(expected), 1e-12)
    if abs_err > abs_tol and rel_err > rel_tol:
        raise ValueError(
            f"Verification mismatch at {label}: observed={observed}, expected={expected}, "
            f"abs_err={abs_err:.6e}, rel_err={rel_err:.6e}"
        )
    return abs_err, rel_err


def _verify_csv_file(
    csv_path: str,
    expected_rows: List[Dict[str, Any]],
    key_cols: Sequence[str],
    numeric_cols: Sequence[str],
    abs_tol: float,
    rel_tol: float,
) -> Tuple[int, float, float]:
    """Reads emitted CSV back from disk and checks every numeric cell against expected_rows."""
    if not expected_rows:
        return 0, 0.0, 0.0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        actual_rows = list(csv.DictReader(f))
    if len(actual_rows) != len(expected_rows):
        raise ValueError(
            f"CSV row count mismatch in {csv_path}: got {len(actual_rows)}, expected {len(expected_rows)}"
        )

    expected_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for r in expected_rows:
        key = tuple(str(r[k]) for k in key_cols)
        if key in expected_map:
            raise ValueError(f"Duplicate CSV key {key} in expected rows for {csv_path}")
        expected_map[key] = r

    cells_checked = 0
    max_abs = 0.0
    max_rel = 0.0
    for a_row in actual_rows:
        key = tuple(str(a_row[k]) for k in key_cols)
        if key not in expected_map:
            raise ValueError(f"Unexpected CSV key {key} in {csv_path}")
        e_row = expected_map[key]
        for col in numeric_cols:
            obs = float(a_row[col])
            exp = float(e_row[col])
            a_err, r_err = _assert_close(obs, exp, abs_tol, rel_tol, f"{os.path.basename(csv_path)}[{key}].{col}")
            cells_checked += 1
            max_abs = max(max_abs, a_err)
            max_rel = max(max_rel, r_err)
    return cells_checked, max_abs, max_rel


def _parse_md_table_rows(md_text: str, marker: str) -> List[List[str]]:
    """Extracts data cells from a Markdown table immediately following marker."""
    idx = md_text.find(marker)
    if idx == -1:
        return []
    lines = md_text[idx:].splitlines()[1:]
    table_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if table_lines:
                break
            continue
        if stripped.startswith("|"):
            table_lines.append(stripped)
        elif table_lines:
            break
    if len(table_lines) < 2:
        return []
    data_rows: List[List[str]] = []
    for row_line in table_lines[2:]:
        parts = [c.strip() for c in row_line.strip("|").split("|")]
        data_rows.append(parts)
    return data_rows


def _parse_md_table_headers(md_text: str, marker: str) -> List[str]:
    """Extracts column headers from a Markdown table immediately following marker."""
    idx = md_text.find(marker)
    if idx == -1:
        return []
    for line in md_text[idx:].splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|"):
            return [c.strip() for c in stripped.strip("|").split("|")]
        break
    return []


def _verify_markdown_tables(
    md_text: str,
    benchmark_rows: List[Dict[str, Any]],
    comp_summary_rows: List[Dict[str, Any]],
    slice_summary_rows: List[Dict[str, Any]],
    sig_rows: List[Dict[str, Any]],
    pareto_rows: List[Dict[str, Any]],
    md_abs_tol: float,
    md_rel_tol: float,
    pareto_comp_rows: Optional[List[Dict[str, Any]]] = None,
    pareto_sig_rows: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[int, float, float]:
    """Cross-checks every numeric cell in the emitted Markdown tables against raw JSON data."""
    if "\u2014" in md_text or "\u2013" in md_text:
        raise ValueError("Markdown report contains prohibited em-dash or en-dash character")

    cells_checked = 0
    max_abs = 0.0
    max_rel = 0.0

    def _check(obs_str: str, exp_val: float, label: str, abs_t: float = md_abs_tol, rel_t: float = md_rel_tol) -> None:
        nonlocal cells_checked, max_abs, max_rel
        a_err, r_err = _assert_close(_parse_md_float(obs_str), float(exp_val), abs_t, rel_t, label)
        cells_checked += 1
        max_abs = max(max_abs, a_err)
        max_rel = max(max_rel, r_err)

    def _verify_dynamic_table(
        marker: str,
        src_rows: Sequence[Dict[str, Any]],
        n_id_cols: int,
        header_to_key: Dict[str, str],
        table_tag: str,
    ) -> None:
        if marker not in md_text or not src_rows:
            return
        headers = _parse_md_table_headers(md_text, marker)
        md_rows = _parse_md_table_rows(md_text, marker)
        if len(md_rows) != len(src_rows):
            raise ValueError(f"{table_tag} row count mismatch: {len(md_rows)} vs {len(src_rows)}")
        for md_row, src in zip(md_rows, src_rows):
            for col_idx in range(n_id_cols, len(headers)):
                hdr = headers[col_idx]
                src_key = header_to_key.get(hdr, hdr)
                if src_key not in src:
                    continue
                is_prob_or_p = ("outage" in src_key) or src_key.endswith("_p") or ("_p_" in src_key)
                abs_t = 1e-8 if (src_key.endswith("_p") or "_p_" in src_key) else (1e-6 if "outage" in src_key else md_abs_tol)
                rel_t = 1e-3 if is_prob_or_p else md_rel_tol
                _check(md_row[col_idx], src[src_key], f"{table_tag}.{src_key}", abs_t=abs_t, rel_t=rel_t)

    clean_rows = [r for r in benchmark_rows if r["regime"] == "clean_baseline"]
    clean_md = _parse_md_table_rows(md_text, "<!-- TABLE:CLEAN_BASELINES -->")
    if len(clean_md) != len(clean_rows):
        raise ValueError(f"CLEAN_BASELINES row count mismatch: {len(clean_md)} vs {len(clean_rows)}")
    for md_row, src in zip(clean_md, clean_rows):
        f1_m, f1_s = [s.strip() for s in md_row[2].split("+/-")]
        rr_m, rr_s = [s.strip() for s in md_row[3].split("+/-")]
        _check(f1_m, src["macro_f1_mean"], f"clean[{src['defense']}].macro_f1_mean")
        _check(f1_s, src["macro_f1_std"], f"clean[{src['defense']}].macro_f1_std")
        _check(rr_m, src["rare_class_mean_recall_mean"], f"clean[{src['defense']}].rare_recall_mean")
        _check(rr_s, src["rare_class_mean_recall_std"], f"clean[{src['defense']}].rare_recall_std")
        _check(md_row[4], src["atypical_acceptance_rate_mean"], f"clean[{src['defense']}].atypical_acc")
        _check(md_row[5], src["ece_mean"], f"clean[{src['defense']}].ece")
        _check(md_row[6], src["energy_mj_mean"], f"clean[{src['defense']}].energy_mj")
        _check(md_row[7], src["latency_median_ms_mean"], f"clean[{src['defense']}].latency_ms")

    _verify_dynamic_table(
        "<!-- TABLE:CLEAN_EXTENDED_METRICS -->",
        clean_rows,
        n_id_cols=2,
        header_to_key={h: k for k, h in _CLEAN_EXTENDED_COLS},
        table_tag="CLEAN_EXTENDED_METRICS",
    )

    atk_rows = [r for r in benchmark_rows if r["regime"] == "attack_regime"]
    atk_md = _parse_md_table_rows(md_text, "<!-- TABLE:ATTACK_REGIMES -->")
    if len(atk_md) != len(atk_rows):
        raise ValueError(f"ATTACK_REGIMES row count mismatch: {len(atk_md)} vs {len(atk_rows)}")
    for md_row, src in zip(atk_md, atk_rows):
        f1_m, f1_s = [s.strip() for s in md_row[3].split("+/-")]
        asr_m, asr_s = [s.strip() for s in md_row[5].split("+/-")]
        tag = f"attack[{src['compression']}|{src['attack']}|{src['defense']}]"
        _check(f1_m, src["macro_f1_mean"], f"{tag}.macro_f1_mean")
        _check(f1_s, src["macro_f1_std"], f"{tag}.macro_f1_std")
        _check(md_row[4], src["rare_class_mean_recall_mean"], f"{tag}.rare_recall")
        _check(asr_m, src["backdoor_asr_mean"], f"{tag}.asr_mean")
        _check(asr_s, src["backdoor_asr_std"], f"{tag}.asr_std")
        _check(md_row[6], src["detection_f1_mean"], f"{tag}.det_f1")
        _check(md_row[7], src["atypical_acceptance_rate_mean"], f"{tag}.atypical_acc")
        _check(md_row[8], src["ece_mean"], f"{tag}.ece")

    _verify_dynamic_table(
        "<!-- TABLE:ATTACK_EXTENDED_METRICS -->",
        atk_rows,
        n_id_cols=3,
        header_to_key={h: k for k, h in _ATTACK_EXTENDED_COLS},
        table_tag="ATTACK_EXTENDED_METRICS",
    )

    if "<!-- TABLE:BENCHMARK_EXTRA_METRICS -->" in md_text and benchmark_rows:
        extra_hdrs = _parse_md_table_headers(md_text, "<!-- TABLE:BENCHMARK_EXTRA_METRICS -->")
        _verify_dynamic_table(
            "<!-- TABLE:BENCHMARK_EXTRA_METRICS -->",
            benchmark_rows,
            n_id_cols=3,
            header_to_key={h: f"{h}_mean" for h in extra_hdrs[3:]},
            table_tag="BENCHMARK_EXTRA_METRICS",
        )

    comp_md = _parse_md_table_rows(md_text, "<!-- TABLE:COMPRESSION_SUMMARY -->")
    if len(comp_md) != len(comp_summary_rows):
        raise ValueError(f"COMPRESSION_SUMMARY row count mismatch: {len(comp_md)} vs {len(comp_summary_rows)}")
    for md_row, src in zip(comp_md, comp_summary_rows):
        tag = f"comp[{src['compression']}|{src['defense']}]"
        _check(md_row[3], src["macro_f1_mean"], f"{tag}.macro_f1_mean")
        _check(md_row[4], src["rare_class_mean_recall_mean"], f"{tag}.rare_recall_mean")
        _check(md_row[5], src["backdoor_asr_mean"], f"{tag}.asr_mean")
        _check(md_row[6], src["detection_f1_mean"], f"{tag}.det_f1_mean")
        _check(md_row[7], src["energy_mj_mean"], f"{tag}.energy_mj_mean")

    _verify_dynamic_table(
        "<!-- TABLE:COMPRESSION_EXTENDED -->",
        comp_summary_rows,
        n_id_cols=3,
        header_to_key={h: k for k, h in _COMP_EXTENDED_COLS},
        table_tag="COMPRESSION_EXTENDED",
    )

    slice_md = _parse_md_table_rows(md_text, "<!-- TABLE:SLICE_TELEMETRY -->")
    if len(slice_md) != len(slice_summary_rows):
        raise ValueError(f"SLICE_TELEMETRY row count mismatch: {len(slice_md)} vs {len(slice_summary_rows)}")
    for md_row, src in zip(slice_md, slice_summary_rows):
        tag = f"slice[{src['compression']}|{src['slice_profile']}]"
        _check(md_row[3], src["total_latency_ms_mean"], f"{tag}.total_latency_ms")
        _check(md_row[4], src["throughput_mbps_mean"], f"{tag}.throughput_mbps")
        _check(md_row[5], src["goodput_mbps_mean"], f"{tag}.goodput_mbps")
        _check(md_row[6], src["outage_probability_mean"], f"{tag}.outage_probability", abs_t=1e-6, rel_t=md_rel_tol)
        _check(md_row[7], src["energy_mj_mean"], f"{tag}.energy_mj")

    if "<!-- TABLE:SLICE_EXTENDED -->" in md_text and slice_summary_rows:
        slice_ext_hdrs = _parse_md_table_headers(md_text, "<!-- TABLE:SLICE_EXTENDED -->")
        slice_hdr_map = {h: k for k, h in _SLICE_EXTENDED_COLS}
        for h in slice_ext_hdrs[3:]:
            if h not in slice_hdr_map:
                slice_hdr_map[h] = f"{h}_mean"
        _verify_dynamic_table(
            "<!-- TABLE:SLICE_EXTENDED -->",
            slice_summary_rows,
            n_id_cols=3,
            header_to_key=slice_hdr_map,
            table_tag="SLICE_EXTENDED",
        )

    if pareto_rows:
        par_md = _parse_md_table_rows(md_text, "<!-- TABLE:PARETO_FRONTIER -->")
        if len(par_md) != len(pareto_rows):
            raise ValueError(f"PARETO_FRONTIER row count mismatch: {len(par_md)} vs {len(pareto_rows)}")
        for md_row, src in zip(par_md, pareto_rows):
            tag = f"pareto[{src['candidate_id']}]"
            _check(md_row[4], src["macro_f1"], f"{tag}.macro_f1")
            _check(md_row[5], src["rare_class_mean_recall"], f"{tag}.rare_recall")
            _check(md_row[6], src["backdoor_asr"], f"{tag}.backdoor_asr")
            _check(md_row[7], src["detection_f1"], f"{tag}.detection_f1")
            _check(md_row[8], src["ece"], f"{tag}.ece")
            _check(md_row[9], src["energy_mj"], f"{tag}.energy_mj")

        _verify_dynamic_table(
            "<!-- TABLE:PARETO_EXTENDED -->",
            pareto_rows,
            n_id_cols=4,
            header_to_key={h: k for k, h in _PARETO_EXTENDED_BASE_COLS},
            table_tag="PARETO_EXTENDED",
        )

    if pareto_comp_rows:
        _verify_dynamic_table(
            "<!-- TABLE:PARETO_COMPRESSION_COMPARISON -->",
            pareto_comp_rows,
            n_id_cols=2,
            header_to_key={"Value": "value"},
            table_tag="PARETO_COMPRESSION_COMPARISON",
        )

    if pareto_sig_rows and "<!-- TABLE:PARETO_KNEE_SIGNIFICANCE -->" in md_text:
        ksig_md = _parse_md_table_rows(md_text, "<!-- TABLE:PARETO_KNEE_SIGNIFICANCE -->")
        if len(ksig_md) != len(pareto_sig_rows):
            raise ValueError(f"PARETO_KNEE_SIGNIFICANCE row count mismatch: {len(ksig_md)} vs {len(pareto_sig_rows)}")
        for md_row, src in zip(ksig_md, pareto_sig_rows):
            tag = f"knee_sig[{src['scope']}|{src['baseline']}|{src['metric']}]"
            _check(md_row[3], src["mean_diff"], f"{tag}.mean_diff")
            ci_match = re.match(r"^\[([^,]+),\s*([^\]]+)\]$", md_row[4])
            if not ci_match:
                raise ValueError(f"Malformed CI cell '{md_row[4]}' at {tag}")
            _check(ci_match.group(1), src["ci_low"], f"{tag}.ci_low")
            _check(ci_match.group(2), src["ci_high"], f"{tag}.ci_high")
            _check(md_row[5], src["wilcoxon_p_holm"], f"{tag}.wilcoxon_p_holm", abs_t=1e-8, rel_t=1e-3)
            _check(md_row[6], src["tost_p"], f"{tag}.tost_p", abs_t=1e-8, rel_t=1e-3)
            _check(md_row[7], src["cohens_d"], f"{tag}.cohens_d")

    sig_md = _parse_md_table_rows(md_text, "<!-- TABLE:STATISTICAL_SIGNIFICANCE -->")
    if len(sig_md) != len(sig_rows):
        raise ValueError(f"STATISTICAL_SIGNIFICANCE row count mismatch: {len(sig_md)} vs {len(sig_rows)}")
    for md_row, src in zip(sig_md, sig_rows):
        tag = f"sig[{src['compression']}|{src['attack']}|{src['baseline']}|{src['metric']}]"
        _check(md_row[4], src["mean_diff"], f"{tag}.mean_diff")
        ci_match = re.match(r"^\[([^,]+),\s*([^\]]+)\]$", md_row[5])
        if not ci_match:
            raise ValueError(f"Malformed CI cell '{md_row[5]}' at {tag}")
        _check(ci_match.group(1), src["ci_low"], f"{tag}.ci_low")
        _check(ci_match.group(2), src["ci_high"], f"{tag}.ci_high")
        _check(md_row[6], src["wilcoxon_p_holm"], f"{tag}.wilcoxon_p_holm", abs_t=1e-8, rel_t=1e-3)
        _check(md_row[7], src["tost_p"], f"{tag}.tost_p", abs_t=1e-8, rel_t=1e-3)

    _verify_dynamic_table(
        "<!-- TABLE:STATISTICAL_EFFECT_SIZES -->",
        sig_rows,
        n_id_cols=4,
        header_to_key={h: k for k, h, _ in _SIG_EFFECT_COLS},
        table_tag="STATISTICAL_EFFECT_SIZES",
    )

    return cells_checked, max_abs, max_rel


def generate_accurate_report(
    results_dir: str = "results",
    nftoniotv2_dir: str = "nftoniotv2",
    benchmark_json_path: Optional[str] = None,
    pareto_json_path: Optional[str] = None,
    csv_tolerance: float = 1e-6,
    md_tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """Generates verified CSV and Markdown reports directly from raw JSON results."""
    bench_path = benchmark_json_path or os.path.join(results_dir, "6g_comprehensive_benchmark.json")
    if not os.path.isfile(bench_path):
        raise FileNotFoundError(f"Raw benchmark JSON not found: {bench_path}")

    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    resolved_pareto_path = pareto_json_path
    if resolved_pareto_path is None:
        for candidate_name in ("pareto_optimization_6g.json", "pareto_optimization_results.json"):
            cand = os.path.join(results_dir, candidate_name)
            if os.path.isfile(cand):
                resolved_pareto_path = cand
                break

    pareto_data: Optional[Dict[str, Any]] = None
    if resolved_pareto_path and os.path.isfile(resolved_pareto_path):
        with open(resolved_pareto_path, "r", encoding="utf-8") as f:
            pareto_data = json.load(f)

    sig_json_path: Optional[str] = None
    extra_sig_data: Optional[Dict[str, Any]] = None
    if not bench_data.get("statistical_comparisons_by_compression") and not bench_data.get("statistical_comparisons"):
        cand_sig = os.path.join(results_dir, "6g_statistical_significance_table.json")
        if os.path.isfile(cand_sig):
            sig_json_path = cand_sig
            with open(cand_sig, "r", encoding="utf-8") as f:
                extra_sig_data = json.load(f)

    dataset_status = inspect_nftoniotv2_dir(nftoniotv2_dir)
    benchmark_rows = _extract_benchmark_rows(bench_data)
    slice_rows = _extract_slice_rows(bench_data)
    sig_rows = _extract_significance_rows(bench_data, extra_sig_data=extra_sig_data)
    pareto_rows = _extract_pareto_rows(pareto_data)
    pareto_comp_rows = _extract_pareto_compression_comparison(pareto_data)
    pareto_sig_rows = _extract_pareto_knee_significance(pareto_data)
    comp_summary_rows = _summarize_compression_modes(benchmark_rows)
    slice_summary_rows = _summarize_slice_profiles(slice_rows)

    os.makedirs(results_dir, exist_ok=True)
    bench_csv_path = os.path.join(results_dir, "accurate_benchmark_metrics.csv")
    slice_csv_path = os.path.join(results_dir, "accurate_6g_slice_telemetry.csv")
    sig_csv_path = os.path.join(results_dir, "accurate_statistical_significance.csv")
    pareto_csv_path = os.path.join(results_dir, "accurate_pareto_candidates.csv")
    md_path = os.path.join(results_dir, "accurate_benchmark_report.md")
    audit_path = os.path.join(results_dir, "accurate_report_verification.json")

    _write_csv(bench_csv_path, benchmark_rows)
    _write_csv(slice_csv_path, slice_rows)
    _write_csv(sig_csv_path, sig_rows, float_fmt="{:.8e}")
    if pareto_rows:
        _write_csv(pareto_csv_path, pareto_rows)

    md_text = _build_markdown_report(
        bench_data=bench_data,
        pareto_data=pareto_data,
        dataset_status=dataset_status,
        benchmark_rows=benchmark_rows,
        comp_summary_rows=comp_summary_rows,
        slice_summary_rows=slice_summary_rows,
        sig_rows=sig_rows,
        pareto_rows=pareto_rows,
        pareto_comp_rows=pareto_comp_rows,
        pareto_sig_rows=pareto_sig_rows,
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    if benchmark_rows:
        bench_numeric_cols = [
            k for k in benchmark_rows[0].keys() if k.endswith("_mean") or k.endswith("_std")
        ]
    else:
        bench_numeric_cols = [
            f"{field}_{stat}"
            for field in BENCHMARK_METRIC_FIELDS
            for stat in ("mean", "std")
        ]
    c_bench, abs_bench, rel_bench = _verify_csv_file(
        bench_csv_path,
        benchmark_rows,
        key_cols=("compression", "attack", "defense"),
        numeric_cols=bench_numeric_cols,
        abs_tol=csv_tolerance,
        rel_tol=1e-5,
    )

    if slice_rows:
        slice_numeric_cols = [
            k for k in slice_rows[0].keys() if k.endswith("_mean") or k.endswith("_std")
        ]
    else:
        slice_numeric_cols = [
            f"{field}_{stat}"
            for field in SLICE_METRIC_FIELDS
            for stat in ("mean", "std")
        ]
    c_slice, abs_slice, rel_slice = _verify_csv_file(
        slice_csv_path,
        slice_rows,
        key_cols=("compression", "slice_profile", "attack", "defense"),
        numeric_cols=slice_numeric_cols,
        abs_tol=csv_tolerance,
        rel_tol=1e-5,
    )
    c_sig, abs_sig, rel_sig = _verify_csv_file(
        sig_csv_path,
        sig_rows,
        key_cols=("compression", "attack", "baseline", "metric"),
        numeric_cols=(
            "mean_diff",
            "ci_low",
            "ci_high",
            "wilcoxon_p",
            "wilcoxon_p_holm",
            "t_p",
            "t_p_holm",
            "tost_p",
            "cohens_d",
            "cliffs_delta",
        ),
        abs_tol=1e-8,
        rel_tol=1e-5,
    )
    c_par, abs_par, rel_par = (0, 0.0, 0.0)
    if pareto_rows:
        pareto_non_num = {"candidate_id", "defense_name", "model_type", "compression", "in_pareto_front", "is_knee_point"}
        pareto_numeric_cols = [k for k in pareto_rows[0].keys() if k not in pareto_non_num]
        c_par, abs_par, rel_par = _verify_csv_file(
            pareto_csv_path,
            pareto_rows,
            key_cols=("candidate_id",),
            numeric_cols=pareto_numeric_cols,
            abs_tol=csv_tolerance,
            rel_tol=1e-5,
        )

    c_md, abs_md, rel_md = _verify_markdown_tables(
        md_text=md_text,
        benchmark_rows=benchmark_rows,
        comp_summary_rows=comp_summary_rows,
        slice_summary_rows=slice_summary_rows,
        sig_rows=sig_rows,
        pareto_rows=pareto_rows,
        md_abs_tol=md_tolerance,
        md_rel_tol=1e-3,
        pareto_comp_rows=pareto_comp_rows,
        pareto_sig_rows=pareto_sig_rows,
    )

    verification = {
        "verification_passed": True,
        "dataset_status": dataset_status,
        "source_files": {
            "benchmark_json": bench_path,
            "benchmark_sha256": _file_sha256(bench_path),
            "pareto_json": resolved_pareto_path,
            "pareto_sha256": _file_sha256(resolved_pareto_path) if resolved_pareto_path else None,
            "significance_json": sig_json_path,
            "significance_sha256": _file_sha256(sig_json_path) if sig_json_path else None,
        },
        "tolerances": {
            "csv_abs_tol": csv_tolerance,
            "md_abs_tol": md_tolerance,
        },
        "counts": {
            "benchmark_rows": len(benchmark_rows),
            "slice_rows": len(slice_rows),
            "significance_rows": len(sig_rows),
            "pareto_rows": len(pareto_rows),
            "pareto_compression_rows": len(pareto_comp_rows),
            "pareto_significance_rows": len(pareto_sig_rows),
            "csv_cells_checked": c_bench + c_slice + c_sig + c_par,
            "md_cells_checked": c_md,
            "total_cells_checked": c_bench + c_slice + c_sig + c_par + c_md,
        },
        "max_abs_error": max(abs_bench, abs_slice, abs_sig, abs_par, abs_md),
        "max_rel_error": max(rel_bench, rel_slice, rel_sig, rel_par, rel_md),
        "outputs": {
            "markdown_report": md_path,
            "benchmark_csv": bench_csv_path,
            "slice_telemetry_csv": slice_csv_path,
            "significance_csv": sig_csv_path,
            "pareto_csv": pareto_csv_path if pareto_rows else None,
        },
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(verification, f, indent=2, allow_nan=False)

    return verification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and cross-check verified 6G FL-IDS benchmark reports")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--nftoniotv2-dir", type=str, default="nftoniotv2")
    parser.add_argument("--benchmark-json", type=str, default=None)
    parser.add_argument("--pareto-json", type=str, default=None)
    parser.add_argument("--csv-tolerance", type=float, default=1e-6)
    parser.add_argument("--md-tolerance", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = generate_accurate_report(
        results_dir=args.results_dir,
        nftoniotv2_dir=args.nftoniotv2_dir,
        benchmark_json_path=args.benchmark_json,
        pareto_json_path=args.pareto_json,
        csv_tolerance=args.csv_tolerance,
        md_tolerance=args.md_tolerance,
    )
    print(
        f"Verified report generated: {audit['counts']['total_cells_checked']} cells checked, "
        f"max_abs_error={audit['max_abs_error']:.2e}, "
        f"nftoniotv2_status={audit['dataset_status']['status']}."
    )


if __name__ == "__main__":
    main()
