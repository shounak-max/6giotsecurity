"""
Multi-Objective Pareto Optimization Runner for 6G Federated IDS Defenses.

Evaluates candidate defense configurations (CR-SAC and baseline hyperparameters,
compression ratios, and model architectures)
across clean, backdoor, and 6G attack regimes, computes the non-dominated
Pareto frontier via MultiObjectiveParetoOptimizer, selects the knee point,
and runs statistical significance checks against reference baselines.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import inspect
import json
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fl_ids.defense import MultiObjectiveParetoOptimizer
from fl_ids.utils.metrics import compute_statistical_significance
from scripts.run_6g_comprehensive_benchmark import (
    ALL_DEFENSES,
    ALL_ATTACKS,
    ALL_COMPRESSION_MODES,
    ALL_SLICE_PROFILES,
    DEFAULT_ATTACKS,
    inspect_nftoniotv2_dir,
    run_single_trial,
    summarize_trial_group,
)

DEFAULT_OBJECTIVES: Dict[str, str] = {
    "macro_f1": "max",
    "mqtt_class_macro_recall": "max",
    "rare_class_mean_recall": "max",
    "detection_f1": "max",
    "detection_fpr": "min",
    "atypical_acceptance_rate": "max",
    "backdoor_asr": "min",
    "ece": "min",
    "privacy_cosine_similarity": "min",
    "energy_mj": "min",
    "aggregation_cpu_time_sec": "min",
    "latency_median_ms": "min",
}


def build_default_candidate_grid(quick: bool = False) -> List[Dict[str, Any]]:
    """Builds a deterministic candidate grid for CR-SAC and baseline configurations."""
    if quick:
        return [
            {
                "candidate_id": "cr_sac_res_none",
                "defense_name": "cr_sac",
                "model_type": "residual_mlp",
                "compression": "none",
                "defense_overrides": {"client_clip_norm": 10.0, "anomaly_z_threshold": 3.0},
            },
            {
                "candidate_id": "cr_sac_res_topk",
                "defense_name": "cr_sac",
                "model_type": "residual_mlp",
                "compression": "topk",
                "defense_overrides": {"client_clip_norm": 10.0, "anomaly_z_threshold": 3.0},
            },
            {
                "candidate_id": "cr_sac_no_mom_mlp",
                "defense_name": "cr_sac_no_momentum",
                "model_type": "mlp",
                "compression": "none",
                "defense_overrides": {"client_clip_norm": 10.0, "anomaly_z_threshold": 3.0},
            },
            {
                "candidate_id": "fltrust_res_none",
                "defense_name": "fltrust",
                "model_type": "residual_mlp",
                "compression": "none",
                "defense_overrides": {},
            },
        ]

    candidates: List[Dict[str, Any]] = []
    for clip_norm in (5.0, 10.0):
        for z_thresh in (2.5, 3.0):
            for compression in ("none", "topk"):
                candidates.append({
                    "candidate_id": f"cr_sac_clip{clip_norm:g}_z{z_thresh:g}_{compression}",
                    "defense_name": "cr_sac",
                    "model_type": "residual_mlp",
                    "compression": compression,
                    "defense_overrides": {
                        "client_clip_norm": clip_norm,
                        "anomaly_z_threshold": z_thresh,
                    },
                })
    for compression in ("none", "topk"):
        candidates.append({
            "candidate_id": f"cr_sac_no_momentum_res_{compression}",
            "defense_name": "cr_sac_no_momentum",
            "model_type": "residual_mlp",
            "compression": compression,
            "defense_overrides": {"client_clip_norm": 10.0, "anomaly_z_threshold": 3.0},
        })
        candidates.append({
            "candidate_id": f"fltrust_res_{compression}",
            "defense_name": "fltrust",
            "model_type": "residual_mlp",
            "compression": compression,
            "defense_overrides": {},
        })
    return candidates


_WORKER_THREAD_ENV_VARS: Tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@contextmanager
def _single_thread_worker_env() -> Iterator[None]:
    """Temporarily pins BLAS/OpenMP env vars to 1 so spawned workers inherit them."""
    prev = {key: os.environ.get(key) for key in _WORKER_THREAD_ENV_VARS}
    for key in _WORKER_THREAD_ENV_VARS:
        os.environ[key] = "1"
    try:
        yield
    finally:
        for key, old_val in prev.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def _init_pareto_worker() -> None:
    """Initializes a ProcessPoolExecutor worker with single-thread math libraries."""
    for key in _WORKER_THREAD_ENV_VARS:
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def _run_pareto_trial_worker(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """ProcessPoolExecutor worker executing one deterministic trial with 1 thread."""
    import torch

    torch.set_num_threads(1)
    return run_single_trial(**kwargs)


def _execute_trial_batch(
    task_kwargs: List[Dict[str, Any]],
    executor: Optional[ProcessPoolExecutor],
    workers: int,
    progress_label: Optional[str] = None,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Executes a batch of trial dicts in deterministic order using a shared or local pool."""
    if not task_kwargs:
        return []

    def _run_with_pool(pool: ProcessPoolExecutor) -> List[Dict[str, Any]]:
        ordered: List[Optional[Dict[str, Any]]] = [None] * len(task_kwargs)
        future_to_idx = {
            pool.submit(_run_pareto_trial_worker, kw): idx
            for idx, kw in enumerate(task_kwargs)
        }
        total = len(task_kwargs)
        step = max(1, total // 3)
        completed = 0
        t_batch = time.time()
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            ordered[idx] = fut.result()
            completed += 1
            if verbose and progress_label and total >= 15 and completed < total and completed % step == 0:
                print(
                    f"  [{progress_label}] {completed}/{total} trials ({time.time() - t_batch:.1f}s)",
                    flush=True,
                )
        return [item for item in ordered if item is not None]

    if executor is not None:
        return _run_with_pool(executor)
    if int(workers) > 1 and len(task_kwargs) > 1:
        with _single_thread_worker_env(), ProcessPoolExecutor(
            max_workers=min(int(workers), len(task_kwargs)),
            initializer=_init_pareto_worker,
        ) as local_pool:
            return _run_with_pool(local_pool)
    return [run_single_trial(**kw) for kw in task_kwargs]


def evaluate_candidate_config(
    candidate: Dict[str, Any],
    seeds: Sequence[int],
    attacks: Sequence[str],
    dataset_name: str = "6g_iot_netflow",
    n_samples: int = 3000,
    n_features: int = 48,
    num_clients: int = 10,
    num_malicious: int = 2,
    num_rounds: int = 6,
    local_epochs: int = 2,
    slice_type: str = "URLLC",
    slice_profiles: Sequence[str] = ALL_SLICE_PROFILES,
    workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
    progress_label: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluates a single candidate defense configuration across seeds, attacks, and 6G slices."""
    profile_list = list(dict.fromkeys([slice_type] + list(slice_profiles)))
    task_kwargs = [
        {
            "defense_name": candidate["defense_name"],
            "attack_name": atk,
            "seed": seed,
            "dataset_name": dataset_name,
            "n_samples": n_samples,
            "n_features": n_features,
            "num_clients": num_clients,
            "num_malicious": num_malicious,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "model_type": candidate.get("model_type", "residual_mlp"),
            "slice_type": slice_type,
            "compression": candidate.get("compression", "none"),
            "defense_overrides": candidate.get("defense_overrides"),
            "slice_profiles": profile_list,
        }
        for atk in attacks
        for seed in seeds
    ]
    all_trials = _execute_trial_batch(
        task_kwargs=task_kwargs,
        executor=executor,
        workers=workers,
        progress_label=progress_label or candidate["candidate_id"],
        verbose=verbose,
    )

    summary = summarize_trial_group(all_trials)
    slice_telemetry: Dict[str, Dict[str, float]] = {}
    for sp in profile_list:
        sp_vals: Dict[str, float] = {}
        for field in (
            "total_latency_ms",
            "tx_latency_ms",
            "throughput_mbps",
            "goodput_mbps",
            "outage_probability",
            "effective_snr_db",
            "energy_mj",
        ):
            nums = [
                float(t["slice_profiles_telemetry"][sp][field])
                for t in all_trials
                if isinstance(t.get("slice_profiles_telemetry", {}).get(sp), dict)
                and field in t["slice_profiles_telemetry"][sp]
                and np.isfinite(float(t["slice_profiles_telemetry"][sp][field]))
            ]
            if nums:
                sp_vals[f"{field}_mean"] = float(np.mean(nums))
        slice_telemetry[sp] = sp_vals

    record: Dict[str, Any] = {
        "candidate_id": candidate["candidate_id"],
        "defense_name": candidate["defense_name"],
        "model_type": candidate.get("model_type", "residual_mlp"),
        "compression": candidate.get("compression", "none"),
        "defense_overrides": candidate.get("defense_overrides", {}),
        "macro_f1": summary["macro_f1_mean"],
        "mqtt_class_macro_recall": float(
            np.mean(
                [
                    summary["mqtt_flood_recall_mean"],
                    summary["mqtt_malformed_recall_mean"],
                ]
            )
        ),
        "rare_class_mean_recall": summary["rare_class_mean_recall_mean"],
        "detection_f1": summary["detection_f1_mean"],
        "detection_fpr": summary["detection_fpr_mean"],
        "atypical_acceptance_rate": summary["atypical_acceptance_rate_mean"],
        "backdoor_asr": summary["backdoor_asr_mean"],
        "ece": summary["ece_mean"],
        "mce": summary.get("mce_mean", 0.0),
        "nll": summary.get("nll_mean", 0.0),
        "privacy_cosine_similarity": abs(summary["privacy_cosine_similarity_mean"]),
        "energy_mj": summary["energy_mj_mean"],
        "aggregation_cpu_time_sec": summary["aggregation_cpu_time_sec_mean"],
        "latency_median_ms": summary["latency_median_ms_mean"],
        "goodput_mbps": summary.get("goodput_mbps_mean", 0.0),
        "outage_probability": summary.get("outage_probability_mean", 0.0),
        "summary_stats": summary,
        "slice_profile_telemetry": slice_telemetry,
    }
    return record, all_trials


def _instantiate_optimizer(objectives: Dict[str, str]) -> MultiObjectiveParetoOptimizer:
    """Instantiates MultiObjectiveParetoOptimizer using safe signature filtering."""
    sig = inspect.signature(MultiObjectiveParetoOptimizer)
    kwargs: Dict[str, Any] = {}
    if "objectives" in sig.parameters:
        kwargs["objectives"] = objectives
    return MultiObjectiveParetoOptimizer(**kwargs)


def run_pareto_optimization(
    seeds: Sequence[int],
    attacks: Sequence[str],
    dataset_name: str = "6g_iot_netflow",
    n_samples: int = 3000,
    n_features: int = 48,
    num_clients: int = 10,
    num_malicious: int = 2,
    num_rounds: int = 6,
    local_epochs: int = 2,
    slice_type: str = "URLLC",
    slice_profiles: Sequence[str] = ALL_SLICE_PROFILES,
    compressions: Optional[Sequence[str]] = None,
    output_dir: str = "results",
    quick: bool = False,
    verbose: bool = True,
    workers: int = 1,
) -> Dict[str, Any]:
    """Runs Pareto candidate evaluation, frontier extraction, knee selection, and baseline proof."""
    t0 = time.time()
    candidates = build_default_candidate_grid(quick=quick)
    if compressions:
        allowed_comp = set(compressions)
        filtered = [c for c in candidates if c.get("compression", "none") in allowed_comp]
        if filtered:
            candidates = filtered

    profile_list = list(dict.fromkeys([slice_type] + list(slice_profiles)))
    optimizer = _instantiate_optimizer(DEFAULT_OBJECTIVES)

    records: List[Dict[str, Any]] = []
    trials_by_candidate: Dict[str, List[Dict[str, Any]]] = {}
    baseline_defs = tuple(ALL_DEFENSES)
    tasks_per_group = len(attacks) * len(seeds)
    use_pool = int(workers) > 1 and tasks_per_group > 1
    pool_workers = min(int(workers), tasks_per_group) if use_pool else 1

    if verbose:
        print(
            f"Starting Pareto optimization: {len(candidates)} candidates + {len(baseline_defs)} baselines "
            f"x {tasks_per_group} trials each (workers={pool_workers}, samples={n_samples}, "
            f"rounds={num_rounds}, local_epochs={local_epochs})",
            flush=True,
        )

    def _run_evaluations(
        shared_pool: Optional[ProcessPoolExecutor],
    ) -> Tuple[List[Dict[str, Any]], Any, str, Dict[str, Any]]:
        for cand_idx, cand in enumerate(candidates, start=1):
            rec, cand_trials = evaluate_candidate_config(
                candidate=cand,
                seeds=seeds,
                attacks=attacks,
                dataset_name=dataset_name,
                n_samples=n_samples,
                n_features=n_features,
                num_clients=num_clients,
                num_malicious=num_malicious,
                num_rounds=num_rounds,
                local_epochs=local_epochs,
                slice_type=slice_type,
                slice_profiles=profile_list,
                workers=workers,
                executor=shared_pool,
                progress_label=f"Candidate {cand_idx}/{len(candidates)} {cand['candidate_id']}",
                verbose=verbose,
            )
            records.append(rec)
            trials_by_candidate[cand["candidate_id"]] = cand_trials
            if verbose:
                print(
                    f"[{cand_idx}/{len(candidates)}] [Candidate {cand['candidate_id']}] "
                    f"F1={rec['macro_f1']:.4f} RareRec={rec['rare_class_mean_recall']:.4f} "
                    f"ASR={rec['backdoor_asr']:.4f} ECE={rec['ece']:.4f} "
                    f"Energy(est)={rec['energy_mj']:.4f}mJ "
                    f"AggregationCPU={rec['aggregation_cpu_time_sec']:.6f}s",
                    flush=True,
                )

        # Optionally cross-check optimizer.evaluate_candidates if compatible with callable+candidates signature
        eval_sig = inspect.signature(optimizer.evaluate_candidates)
        if len(eval_sig.parameters) == 1 and "records" in eval_sig.parameters:
            records[:] = optimizer.evaluate_candidates(records=records)

        pareto_front = optimizer.compute_pareto_front(records, DEFAULT_OBJECTIVES)
        knee_point = optimizer.select_knee_point(pareto_front if pareto_front else records)
        knee_id = knee_point["candidate_id"] if isinstance(knee_point, dict) and "candidate_id" in knee_point else records[0]["candidate_id"]

        # Compare knee point against reference baselines across the same seeds and attacks
        baseline_comparisons: Dict[str, Any] = {}
        knee_candidate = next(
            record for record in records if record["candidate_id"] == knee_id
        )
        knee_trials = trials_by_candidate[knee_id]
        for base_idx, baseline_def in enumerate(baseline_defs, start=1):
            base_kwargs = [
                {
                    "defense_name": baseline_def,
                    "attack_name": atk,
                    "seed": seed,
                    "dataset_name": dataset_name,
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "num_clients": num_clients,
                    "num_malicious": num_malicious,
                    "num_rounds": num_rounds,
                    "local_epochs": local_epochs,
                    "model_type": knee_candidate.get("model_type", "mlp"),
                    "slice_type": slice_type,
                    "compression": knee_candidate.get("compression", "none"),
                    "slice_profiles": profile_list,
                }
                for atk in attacks
                for seed in seeds
            ]
            base_trials = _execute_trial_batch(
                task_kwargs=base_kwargs,
                executor=shared_pool,
                workers=workers,
                progress_label=f"Baseline {base_idx}/{len(baseline_defs)} {baseline_def}",
                verbose=verbose,
            )
            comp_stats: Dict[str, Any] = {}
            for m_key in (
                "macro_f1",
                "mqtt_class_macro_recall",
                "rare_class_mean_recall",
                "backdoor_asr",
                "detection_f1",
                "detection_fpr",
                "atypical_acceptance_rate",
                "aggregation_cpu_time_sec",
            ):
                if m_key == "mqtt_class_macro_recall":
                    a = [
                        float(
                            np.mean(
                                [
                                    r.get("mqtt_flood_recall", 0.0),
                                    r.get("mqtt_malformed_recall", 0.0),
                                ]
                            )
                        )
                        for r in knee_trials
                    ]
                    b = [
                        float(
                            np.mean(
                                [
                                    r.get("mqtt_flood_recall", 0.0),
                                    r.get("mqtt_malformed_recall", 0.0),
                                ]
                            )
                        )
                        for r in base_trials
                    ]
                else:
                    a = [float(r[m_key]) for r in knee_trials]
                    b = [float(r[m_key]) for r in base_trials]
                comp_stats[m_key] = compute_statistical_significance(
                    scores_a=a,
                    scores_b=b,
                    tost_margin=0.02,
                    n_bootstrap=1000,
                    seed=42,
                )
            baseline_comparisons[baseline_def] = comp_stats
            if verbose:
                base_summary = summarize_trial_group(base_trials)
                print(
                    f"[{base_idx}/{len(baseline_defs)}] [Baseline {baseline_def}] "
                    f"F1={base_summary['macro_f1_mean']:.4f} RareRec={base_summary['rare_class_mean_recall_mean']:.4f} "
                    f"ASR={base_summary['backdoor_asr_mean']:.4f}",
                    flush=True,
                )
        return pareto_front, knee_point, knee_id, baseline_comparisons

    if use_pool:
        with _single_thread_worker_env(), ProcessPoolExecutor(
            max_workers=pool_workers,
            initializer=_init_pareto_worker,
        ) as shared_pool:
            pareto_front, knee_point, knee_id, baseline_comparisons = _run_evaluations(shared_pool)
    else:
        pareto_front, knee_point, knee_id, baseline_comparisons = _run_evaluations(None)

    compression_comparison: Dict[str, Dict[str, float]] = {}
    for comp_mode in sorted({r.get("compression", "none") for r in records}):
        comp_recs = [r for r in records if r.get("compression", "none") == comp_mode]
        if comp_recs:
            compression_comparison[comp_mode] = {
                "n_candidates": float(len(comp_recs)),
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in comp_recs])),
                "backdoor_asr_mean": float(np.mean([r["backdoor_asr"] for r in comp_recs])),
                "detection_f1_mean": float(np.mean([r["detection_f1"] for r in comp_recs])),
                "energy_mj_mean": float(np.mean([r["energy_mj"] for r in comp_recs])),
                "aggregation_cpu_time_sec_mean": float(
                    np.mean([r["aggregation_cpu_time_sec"] for r in comp_recs])
                ),
                "latency_median_ms_mean": float(np.mean([r["latency_median_ms"] for r in comp_recs])),
            }

    cr_sac_records = [
        record
        for record in records
        if record.get("defense_name") == "cr_sac"
    ]
    cr_sac_front = optimizer.compute_pareto_front(
        cr_sac_records, DEFAULT_OBJECTIVES
    )
    cr_sac_knee = optimizer.select_knee_point(
        cr_sac_front, DEFAULT_OBJECTIVES
    )

    dataset_status = inspect_nftoniotv2_dir("nftoniotv2")
    elapsed_sec = time.time() - t0
    payload = {
        "config": {
            "seeds": list(seeds),
            "attacks": list(attacks),
            "dataset": dataset_name,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "num_clients": int(num_clients),
            "num_malicious": int(num_malicious),
            "num_rounds": int(num_rounds),
            "local_epochs": int(local_epochs),
            "slice_type": slice_type,
            "slice_profiles": profile_list,
            "compressions": sorted({r.get("compression", "none") for r in records}),
            "objectives": DEFAULT_OBJECTIVES,
            "energy_measurement_note": (
                "energy_mj is an existing model-based estimate and excludes server aggregation power; "
                "aggregation_cpu_time_sec is measured process CPU time, not physical energy."
            ),
            "elapsed_sec": elapsed_sec,
        },
        "dataset_status": dataset_status,
        "all_candidates": records,
        "pareto_front": pareto_front,
        "selected_knee_point": knee_point,
        "cr_sac_pareto_front": cr_sac_front,
        "selected_cr_sac_candidate": cr_sac_knee,
        "compression_comparison": compression_comparison,
        "knee_vs_baselines_significance": baseline_comparisons,
    }

    os.makedirs(output_dir, exist_ok=True)
    for filename in ("pareto_optimization_results.json", "pareto_optimization_6g.json"):
        json_path = os.path.join(output_dir, filename)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    md_lines = [
        "# 6G Defense Multi-Objective Pareto Frontier Summary",
        "",
        f"Selected Knee Point: `{knee_id}`",
        (
            "Selected CR-SAC candidate: "
            f"`{cr_sac_knee['candidate_id']}`"
            if isinstance(cr_sac_knee, dict) and "candidate_id" in cr_sac_knee
            else "Selected CR-SAC candidate: none"
        ),
        f"Dataset Status: {dataset_status['message']}",
        f"Run Config: samples={n_samples}, rounds={num_rounds}, local_epochs={local_epochs}, attacks={len(attacks)}",
        "",
        "Energy is model-estimated and excludes server aggregation power. Aggregation CPU time is measured separately; it is not physical energy.",
        "",
        "| Candidate | Compression | Pareto | Macro-F1 | MQTT Recall | Rare Recall | Backdoor ASR | Det F1 | Det FPR | ECE | Energy (est. mJ) | Aggregation CPU (s) | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    front_ids = {r.get("candidate_id") for r in pareto_front if isinstance(r, dict)}
    for rec in records:
        cid = rec["candidate_id"]
        comp = rec.get("compression", "none")
        in_front = "YES" if cid in front_ids else "NO"
        md_lines.append(
            f"| {cid} | {comp} | {in_front} | {rec['macro_f1']:.4f} | "
            f"{rec['mqtt_class_macro_recall']:.4f} | {rec['rare_class_mean_recall']:.4f} | "
            f"{rec['backdoor_asr']:.4f} | {rec['detection_f1']:.4f} | {rec['detection_fpr']:.4f} | {rec['ece']:.4f} | "
            f"{rec['energy_mj']:.4f} | {rec['aggregation_cpu_time_sec']:.6f} | "
            f"{rec['latency_median_ms']:.4f} |"
        )
    md_path = os.path.join(output_dir, "pareto_frontier_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    if verbose:
        cr_sac_id = (
            cr_sac_knee.get("candidate_id")
            if isinstance(cr_sac_knee, dict)
            else "none"
        )
        print(
            f"Pareto optimization finished in {elapsed_sec:.2f}s. "
            f"Knee point: {knee_id}; CR-SAC candidate: {cr_sac_id}. "
            f"Saved to {output_dir}.",
            flush=True,
        )

    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize 6G FL-IDS Defense Pareto Frontier")
    parser.add_argument("--seeds", nargs="+", type=int, default=[3001, 3002, 3003, 3004, 3005])
    parser.add_argument(
        "--attacks",
        nargs="+",
        default=DEFAULT_ATTACKS,
        choices=ALL_ATTACKS,
    )
    parser.add_argument("--dataset", type=str, default="6g_iot_netflow")
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--features", type=int, default=48)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--malicious-clients", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--slice-type", type=str, default="URLLC", choices=ALL_SLICE_PROFILES)
    parser.add_argument("--slice-profiles", nargs="+", default=ALL_SLICE_PROFILES, choices=ALL_SLICE_PROFILES)
    parser.add_argument("--compressions", nargs="+", default=ALL_COMPRESSION_MODES, choices=ALL_COMPRESSION_MODES)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = args.seeds[:2] if args.quick else args.seeds
    attacks = args.attacks[:2] if args.quick else args.attacks
    rounds = 2 if args.quick else args.rounds
    local_epochs = 1 if args.quick else args.local_epochs
    samples = min(args.samples, 1200) if args.quick else args.samples

    run_pareto_optimization(
        seeds=seeds,
        attacks=attacks,
        dataset_name=args.dataset,
        n_samples=samples,
        n_features=args.features,
        num_clients=args.clients,
        num_malicious=args.malicious_clients,
        num_rounds=rounds,
        local_epochs=local_epochs,
        slice_type=args.slice_type,
        slice_profiles=args.slice_profiles,
        compressions=args.compressions,
        output_dir=args.output_dir,
        quick=args.quick,
        verbose=True,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
