"""
Dev-Split Screening, Frozen Holdout, and Strict Stage-Ablation Orchestrator for FaCS-FL.

Enforces single-threaded BLAS/OMP/PyTorch execution per worker so
aggregation_cpu_time_per_round_sec is measured without OpenBLAS thread contention,
separates dev-split validation (seeds 4101-4103) from the frozen holdout and
stage-by-stage ablation suites (seeds 6101-6105), and emits verified reports via
scripts/generate_accurate_report.py with explicit nftoniotv2/ provenance.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.generate_accurate_report import generate_accurate_report
from scripts.run_6g_comprehensive_benchmark import (
    ABLATION_DEFENSES,
    ALL_ATTACKS,
    ALL_COMPRESSION_MODES,
    ALL_SLICE_PROFILES,
    run_benchmark_suite,
)

DEV_SEEDS: Tuple[int, ...] = (4101, 4102, 4103)
HOLDOUT_SEEDS: Tuple[int, ...] = (6101, 6102, 6103, 6104, 6105)

DEV_DEFENSES: Tuple[str, ...] = (
    "facs_fl",
    "cr_sac",
    "fltrust",
    "multikrum",
    "coordinate_median",
)

HOLDOUT_DEFENSES: Tuple[str, ...] = (
    "facs_fl",
    "cr_sac",
    "cr_sac_no_momentum",
    "fedavg",
    "trimmed_mean",
    "coordinate_median",
    "multikrum",
    "foolsgold",
    "fltrust",
    "repguard",
)

ABLATION_MODE_DEFENSES: Tuple[str, ...] = ("facs_fl", *ABLATION_DEFENSES)

BACKDOOR_DEV_ATTACKS: Tuple[str, ...] = (
    "backdoor_2sigma",
    "backdoor_4sigma",
    "adaptive_backdoor",
    "subspace_aware_backdoor",
    "dba_backdoor",
    "6g_slice_flooding_backdoor",
    "rf_ris_jamming_stealth",
    "ddos",
    "mqtt",
)

PROTOCOL_DEFAULTS: Dict[str, Any] = {
    "dataset_name": "6g_iot_netflow",
    "model_type": "residual_mlp",
    "n_samples": 3000,
    "n_features": 48,
    "num_clients": 10,
    "num_malicious": 2,
    "alpha": 0.3,
    "num_rounds": 6,
    "local_epochs": 2,
    "slice_type": "URLLC",
    "compressions": tuple(ALL_COMPRESSION_MODES),
    "slice_profiles": tuple(ALL_SLICE_PROFILES),
}

DEV_GATES: Dict[str, float] = {
    "atypical_honest_acceptance_rate_min": 0.95,
    "rare_class_mean_recall_min": 0.0,
    "aggregation_cpu_time_per_round_sec_max": 0.015,
}


def pin_single_thread_runtime() -> None:
    """Pins BLAS/OMP env vars and PyTorch threads to 1 for accurate CPU timing."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[env_var] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def build_mode_configs(
    output_root: str = "results",
    workers: int = 4,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Returns canonical run_benchmark_suite kwargs for dev, holdout, and ablations."""
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    common = {
        **PROTOCOL_DEFAULTS,
        "attacks": tuple(ALL_ATTACKS),
        "workers": int(workers),
        "verbose": bool(verbose),
        "proposed_defense": "facs_fl",
    }
    return {
        "dev": {
            **common,
            "seeds": DEV_SEEDS,
            "defenses": DEV_DEFENSES,
            "output_dir": os.path.join(output_root, "facs_fl_dev"),
        },
        "holdout": {
            **common,
            "seeds": HOLDOUT_SEEDS,
            "defenses": HOLDOUT_DEFENSES,
            "output_dir": os.path.join(output_root, "facs_fl_holdout"),
        },
        "ablations": {
            **common,
            "seeds": HOLDOUT_SEEDS,
            "defenses": ABLATION_MODE_DEFENSES,
            "output_dir": os.path.join(output_root, "facs_fl_ablations"),
        },
    }


def _extract_pooled_metric(
    summary_by_compression: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    defense_name: str,
    metric_key: str,
    attacks: Optional[Sequence[str]] = None,
) -> Optional[float]:
    """Computes the unweighted mean of a summary metric across compressions and attacks."""
    values: List[float] = []
    attack_filter = set(attacks) if attacks is not None else None
    for atk_map in summary_by_compression.values():
        if not isinstance(atk_map, dict):
            continue
        for atk_name, def_map in atk_map.items():
            if attack_filter is not None and atk_name not in attack_filter:
                continue
            stats = def_map.get(defense_name) if isinstance(def_map, dict) else None
            if not isinstance(stats, dict):
                continue
            raw_val = stats.get(metric_key)
            if raw_val is not None and np.isfinite(float(raw_val)):
                values.append(float(raw_val))
    if not values:
        return None
    return float(np.mean(values))


def evaluate_dev_gates(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates dev-split benchmark output against FaCS-FL dev acceptance gates."""
    by_comp = payload.get("summary_by_compression")
    if not isinstance(by_comp, dict) or not by_comp:
        primary_comp = str(payload.get("config", {}).get("primary_compression", "none"))
        by_comp = {primary_comp: payload.get("summary_by_attack", {})}

    facs_atypical = _extract_pooled_metric(
        by_comp, "facs_fl", "atypical_honest_acceptance_rate_mean"
    )
    facs_rare = _extract_pooled_metric(by_comp, "facs_fl", "rare_class_mean_recall_mean")
    facs_macro = _extract_pooled_metric(by_comp, "facs_fl", "macro_f1_mean")
    fltrust_macro = _extract_pooled_metric(by_comp, "fltrust", "macro_f1_mean")
    multikrum_macro = _extract_pooled_metric(by_comp, "multikrum", "macro_f1_mean")

    facs_asr = _extract_pooled_metric(
        by_comp, "facs_fl", "backdoor_asr_mean", attacks=BACKDOOR_DEV_ATTACKS
    )
    fltrust_asr = _extract_pooled_metric(
        by_comp, "fltrust", "backdoor_asr_mean", attacks=BACKDOOR_DEV_ATTACKS
    )
    multikrum_asr = _extract_pooled_metric(
        by_comp, "multikrum", "backdoor_asr_mean", attacks=BACKDOOR_DEV_ATTACKS
    )
    facs_cpu = _extract_pooled_metric(
        by_comp, "facs_fl", "aggregation_cpu_time_per_round_sec_mean"
    )

    macro_target = max(
        v for v in (fltrust_macro, multikrum_macro) if v is not None
    ) if any(v is not None for v in (fltrust_macro, multikrum_macro)) else None

    asr_candidates = [v for v in (multikrum_asr, fltrust_asr) if v is not None]
    asr_target = min(asr_candidates) if asr_candidates else None

    checks = [
        {
            "gate": "atypical_honest_acceptance_rate >= 0.95",
            "actual": facs_atypical,
            "threshold": DEV_GATES["atypical_honest_acceptance_rate_min"],
            "passed": facs_atypical is not None
            and facs_atypical >= DEV_GATES["atypical_honest_acceptance_rate_min"],
        },
        {
            "gate": "rare_class_mean_recall > 0",
            "actual": facs_rare,
            "threshold": DEV_GATES["rare_class_mean_recall_min"],
            "passed": facs_rare is not None
            and facs_rare > DEV_GATES["rare_class_mean_recall_min"],
        },
        {
            "gate": "macro_f1 >= max(fltrust, multikrum)",
            "actual": facs_macro,
            "threshold": macro_target,
            "passed": facs_macro is not None
            and macro_target is not None
            and facs_macro >= macro_target,
        },
        {
            "gate": "backdoor_asr < min(multikrum, fltrust)",
            "actual": facs_asr,
            "threshold": asr_target,
            "passed": facs_asr is not None
            and asr_target is not None
            and facs_asr < asr_target,
        },
        {
            "gate": "aggregation_cpu_time_per_round_sec < 0.015",
            "actual": facs_cpu,
            "threshold": DEV_GATES["aggregation_cpu_time_per_round_sec_max"],
            "passed": facs_cpu is not None
            and facs_cpu < DEV_GATES["aggregation_cpu_time_per_round_sec_max"],
        },
    ]
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "metrics": {
            "facs_fl": {
                "atypical_honest_acceptance_rate_mean": facs_atypical,
                "rare_class_mean_recall_mean": facs_rare,
                "macro_f1_mean": facs_macro,
                "backdoor_asr_mean": facs_asr,
                "aggregation_cpu_time_per_round_sec_mean": facs_cpu,
            },
            "baselines": {
                "fltrust_macro_f1_mean": fltrust_macro,
                "multikrum_macro_f1_mean": multikrum_macro,
                "fltrust_backdoor_asr_mean": fltrust_asr,
                "multikrum_backdoor_asr_mean": multikrum_asr,
            },
        },
    }


def format_dev_gate_summary(gate_summary: Dict[str, Any]) -> str:
    """Formats a human-readable pass/fail dev gate summary."""
    overall = "PASS" if gate_summary.get("passed") else "FAIL"
    lines = [f"=== FaCS-FL Dev Gate Summary ({overall}) ==="]
    for chk in gate_summary.get("checks", []):
        status = "PASS" if chk.get("passed") else "FAIL"
        actual = chk.get("actual")
        thresh = chk.get("threshold")
        actual_str = f"{actual:.6f}" if actual is not None else "N/A"
        thresh_str = f"{thresh:.6f}" if thresh is not None else "N/A"
        lines.append(
            f"[{status}] {chk['gate']} | actual={actual_str} | target={thresh_str}"
        )
    return "\n".join(lines)


class DevGateFailedError(RuntimeError):
    """Raised when FaCS-FL dev-split gates fail prior to holdout/ablation runs."""


def run_mode(
    mode: str,
    output_root: str = "results",
    workers: int = 4,
    nftoniotv2_dir: str = "nftoniotv2",
    verbose: bool = True,
    allow_dev_fail: bool = False,
) -> Dict[str, Any]:
    """Executes one or all orchestration modes (dev, holdout, ablations, all)."""
    pin_single_thread_runtime()
    configs = build_mode_configs(output_root=output_root, workers=workers, verbose=verbose)
    modes_to_run = ["dev", "holdout", "ablations"] if mode == "all" else [mode]

    outcomes: Dict[str, Any] = {}
    for active_mode in modes_to_run:
        if active_mode not in configs:
            raise ValueError(f"Unsupported mode: {active_mode!r}")
        cfg = configs[active_mode]
        out_dir = cfg["output_dir"]
        payload = run_benchmark_suite(**cfg)
        audit = generate_accurate_report(
            results_dir=out_dir,
            nftoniotv2_dir=nftoniotv2_dir,
        )
        mode_result: Dict[str, Any] = {
            "output_dir": out_dir,
            "benchmark_json": os.path.join(out_dir, "6g_comprehensive_benchmark.json"),
            "report_audit": audit,
            "dataset_status": audit.get("dataset_status", payload.get("dataset_status")),
        }
        if active_mode == "dev":
            gate_summary = evaluate_dev_gates(payload)
            gate_path = os.path.join(out_dir, "dev_gate_summary.json")
            with open(gate_path, "w", encoding="utf-8") as f:
                json.dump(gate_summary, f, indent=2)
            mode_result["dev_gate_summary"] = gate_summary
            mode_result["dev_gate_path"] = gate_path
            print(format_dev_gate_summary(gate_summary), flush=True)
            outcomes[active_mode] = mode_result
            if (
                mode == "all"
                and not gate_summary.get("passed", False)
                and not allow_dev_fail
            ):
                raise DevGateFailedError(
                    "FaCS-FL dev gate failed; aborting before holdout and ablations. "
                    f"See {gate_path} or pass --allow-dev-fail to override."
                )
            continue
        outcomes[active_mode] = mode_result
    return outcomes


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FaCS-FL dev screening, frozen holdout, and strict stage ablations."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["dev", "holdout", "ablations", "all"],
        help="Execution mode: dev, holdout, ablations, or all.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel worker count (each worker pins OMP/MKL/OPENBLAS/torch threads=1).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="results",
        help="Root output directory (writes facs_fl_dev/, facs_fl_holdout/, facs_fl_ablations/).",
    )
    parser.add_argument(
        "--nftoniotv2-dir",
        type=str,
        default="nftoniotv2",
        help="Path to nftoniotv2/ directory for schema_only provenance inspection.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce per-trial progress output.",
    )
    parser.add_argument(
        "--allow-dev-fail",
        action="store_true",
        help="Continue to holdout/ablations and return exit code 0 even if dev gates fail.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        outcomes = run_mode(
            mode=args.mode,
            output_root=args.output_root,
            workers=args.workers,
            nftoniotv2_dir=args.nftoniotv2_dir,
            verbose=not args.quiet,
            allow_dev_fail=args.allow_dev_fail,
        )
    except DevGateFailedError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    if args.mode == "dev":
        gate_summary = outcomes.get("dev", {}).get("dev_gate_summary", {})
        if not gate_summary.get("passed", False) and not args.allow_dev_fail:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
