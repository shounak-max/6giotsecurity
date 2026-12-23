"""Recompute reviewer evidence statistics from saved JSON; no training runs."""

import argparse
import hashlib
import glob
import json
import os
import platform
import subprocess
import sys
from typing import Dict, List, Sequence

import numpy as np
import scipy
from scipy import stats


def mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    bootstrap: int = 10000,
) -> Dict:
    a = np.asarray(values, dtype=np.float64)
    n = len(a)
    if n == 0 or not np.all(np.isfinite(a)):
        raise ValueError("values must contain at least one finite observation")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    mean = float(np.mean(a))
    if n < 2:
        return {
            "mean": mean,
            "ci_low": mean,
            "ci_high": mean,
            "bootstrap_ci_low": mean,
            "bootstrap_ci_high": mean,
            "sd": 0.0,
            "confidence": confidence,
            "t_interval_method": "Student t",
            "bootstrap_interval_method": "percentile bootstrap over seed-level values",
            "bootstrap_resamples": bootstrap,
        }
    se = float(np.std(a, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf((1.0 + confidence) / 2.0, n - 1))
    rng = np.random.default_rng(20261223)
    resamples = rng.choice(a, size=(bootstrap, n), replace=True).mean(axis=1)
    boot_low, boot_high = np.quantile(
        resamples, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0]
    )
    return {
        "mean": mean,
        "ci_low": float(mean - tcrit * se),
        "ci_high": float(mean + tcrit * se),
        "bootstrap_ci_low": float(boot_low),
        "bootstrap_ci_high": float(boot_high),
        "sd": float(np.std(a, ddof=1)),
        "confidence": confidence,
        "t_interval_method": "Student t",
        "bootstrap_interval_method": "percentile bootstrap over seed-level values",
        "bootstrap_resamples": bootstrap,
    }


def paired_stats(x: Sequence[float], y: Sequence[float], bootstrap: int = 10000) -> Dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("paired values must have equal length and at least two seeds")
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("paired values must be finite")
    diff = x - y
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    se = 0.0 if not np.isfinite(se) else se
    tcrit = float(stats.t.ppf(0.975, n - 1))
    rng = np.random.default_rng(20261221)
    resamples = rng.choice(diff, size=(bootstrap, n), replace=True).mean(axis=1)
    boot_low, boot_high = np.quantile(resamples, [0.025, 0.975])
    sign_rng = np.random.default_rng(20261222)
    signs = sign_rng.choice(np.asarray([-1.0, 1.0]), size=(bootstrap, n))
    sign_samples = np.mean(diff * signs, axis=1)
    extreme_count = int(np.count_nonzero(np.abs(sign_samples) >= abs(mean)))
    randomization_p = float((extreme_count + 1) / (bootstrap + 1))
    return {
        "mean_difference": mean,
        "constant_paired_difference": bool(np.all(diff == diff[0])),
        "paired_t_ci_low": float(mean - tcrit * se),
        "paired_t_ci_high": float(mean + tcrit * se),
        "paired_bootstrap_ci_low": float(boot_low),
        "paired_bootstrap_ci_high": float(boot_high),
        "paired_bootstrap_interval_method": (
            "percentile bootstrap over paired seed-level differences"
        ),
        "paired_sign_flip_randomization_p": randomization_p,
        "randomization_resamples": bootstrap,
        "n": n,
    }


def paired_t_pvalue(x: Sequence[float], y: Sequence[float]) -> float:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("paired values must have equal length and at least two seeds")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("paired values must be finite")
    differences = x_values - y_values
    if np.all(differences == differences[0]):
        return 1.0 if differences[0] == 0.0 else 0.0
    pvalue = float(stats.ttest_rel(x_values, y_values).pvalue)
    return pvalue if np.isfinite(pvalue) else 1.0


def holm(pvalues: Sequence[float]) -> List[float]:
    pvalues = list(map(float, pvalues))
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    m = len(pvalues)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def tost(x: Sequence[float], y: Sequence[float], margin: float = 0.05) -> Dict:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("paired values must have equal length and at least two seeds")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("paired values must be finite")
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be finite and positive")
    diff = x_values - y_values
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    df = n - 1
    if np.all(diff == diff[0]):
        p_tost = 0.0 if abs(mean) < margin else 1.0
    else:
        t_upper = (mean - margin) / se
        t_lower = (mean + margin) / se
        p_upper = float(stats.t.sf(t_upper, df))
        p_lower = float(stats.t.cdf(t_lower, df))
        p_tost = max(p_upper, p_lower)
        if not np.isfinite(p_tost):
            p_tost = 1.0
    ci_90 = mean_ci(diff.tolist(), confidence=0.90)
    ci_95 = mean_ci(diff.tolist(), confidence=0.95)
    return {
        "margin": margin,
        "rule": "margin=0.05 recall, stated a priori",
        "mean_difference": mean,
        "paired_t_90_ci_low": ci_90["ci_low"],
        "paired_t_90_ci_high": ci_90["ci_high"],
        "paired_t_95_ci_low": ci_95["ci_low"],
        "paired_t_95_ci_high": ci_95["ci_high"],
        "tost_p": p_tost,
        "equivalent": bool(p_tost < 0.05),
    }


def _summarize_seed_rows(rows: Sequence[Dict]) -> Dict:
    metric_fields = (
        "concentrated_class_recall",
        "three_class_mean_recall",
        "macro_f1",
        "holder_acceptance",
        "accuracy",
        "asr",
    )
    summary = {}
    for field in metric_fields:
        values = [
            float(row[field])
            for row in rows
            if field in row and row[field] is not None
        ]
        if values:
            summary[field] = mean_ci(values)
    return summary


def _summarize_energy(rows: Sequence[Dict]) -> Dict:
    energy_rows = [
        row["energy_estimation"]
        for row in rows
        if isinstance(row.get("energy_estimation"), dict)
    ]
    if not energy_rows:
        return {}
    return {
        "estimated_total_system_energy_mj": mean_ci([
            float(row["estimated_total_system_energy_mj"])
            for row in energy_rows
        ]),
        "estimated_round_energy_efficiency_bits_per_j": mean_ci([
            float(row["estimated_round_energy_efficiency_bits_per_j"])
            for row in energy_rows
        ]),
    }


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _analysis_provenance(input_path: str) -> Dict:
    script_path = os.path.abspath(__file__)
    repository_root = os.path.dirname(os.path.dirname(script_path))
    git_result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    status_result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "git_commit": git_result.stdout.strip(),
        "git_worktree_dirty": bool(status_result.stdout.strip()),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "input_file": os.path.abspath(input_path),
        "input_sha256": _sha256_file(input_path),
        "analysis_script": script_path,
        "analysis_script_sha256": _sha256_file(script_path),
    }


def latest_review_json() -> str:
    matches = sorted(glob.glob(os.path.join("results", "review_experiments_*.json")))
    if not matches:
        raise FileNotFoundError("No results/review_experiments_*.json found")
    return matches[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    input_path = args.input or latest_review_json()
    date = os.path.basename(input_path).replace(
        "review_experiments_", ""
    ).replace(".json", "")
    output_path = args.output or os.path.join(
        "paper", f"analysis_out_{date}.json"
    )
    with open(input_path, "r", encoding="utf-8") as handle:
        review = json.load(handle)

    out: Dict = {
        "source_file": input_path,
        "source_provenance": review.get("provenance", {}),
        "analysis_provenance": _analysis_provenance(input_path),
        "seeds": review.get("seeds", []),
        "seed_count": len(review.get("seeds", [])),
        "families": {},
        "sweep_f_k": {},
        "controls": {},
        "single_factor_layout": {},
        "longer_training": {},
        "poisoning": {},
    }

    family_names = []
    family_pvalues = []
    family_stats = {}
    comparator_names = []
    comparator_pvalues = []
    comparator_stats = {}
    for f, kmap in review["sweep_f_k"].items():
        out["sweep_f_k"][f] = {}
        for k, cell in kmap.items():
            fed = [
                float(row["concentrated_class_recall"])
                for row in cell["fedavg"]["per_seed"]
            ]
            krum = [
                float(row["concentrated_class_recall"])
                for row in cell["multikrum"]["per_seed"]
            ]
            paired = paired_stats(krum, fed)
            diff = np.asarray(krum) - np.asarray(fed)
            name = f"f={f},k={k}"
            raw_p = paired_t_pvalue(krum, fed)
            family_names.append(name)
            family_pvalues.append(raw_p)
            family_stats[name] = paired
            out["sweep_f_k"][f][k] = {
                "fedavg_concentrated_recall": mean_ci(fed),
                "multikrum_concentrated_recall": mean_ci(krum),
                "fedavg_three_class_mean_recall": mean_ci([
                    float(row["three_class_mean_recall"])
                    for row in cell["fedavg"]["per_seed"]
                ]),
                "multikrum_three_class_mean_recall": mean_ci([
                    float(row["three_class_mean_recall"])
                    for row in cell["multikrum"]["per_seed"]
                ]),
                "fedavg_macro_f1": mean_ci([
                    float(row["macro_f1"])
                    for row in cell["fedavg"]["per_seed"]
                ]),
                "multikrum_macro_f1": mean_ci([
                    float(row["macro_f1"])
                    for row in cell["multikrum"]["per_seed"]
                ]),
                "fedavg_accuracy": mean_ci([
                    float(row["accuracy"])
                    for row in cell["fedavg"]["per_seed"]
                ]),
                "multikrum_accuracy": mean_ci([
                    float(row["accuracy"])
                    for row in cell["multikrum"]["per_seed"]
                ]),
                "paired": paired,
                "paired_t_p": raw_p,
                "fedavg_energy": _summarize_energy(cell["fedavg"]["per_seed"]),
                "multikrum_energy": _summarize_energy(cell["multikrum"]["per_seed"]),
            }
            holder = [
                float(row["holder_acceptance"])
                for row in cell["multikrum"]["per_seed"]
            ]
            out["sweep_f_k"][f][k]["holder_acceptance"] = mean_ci(holder)
            out["sweep_f_k"][f][k]["holder_acceptance_per_seed"] = holder
            kk = int(k)
            ff = int(f)
            out["sweep_f_k"][f][k]["worst_case_minimum_acceptance"] = (
                max(0.0, (kk - ff) / kk)
            )
            out["sweep_f_k"][f][k]["chance_acceptance_line"] = (
                (NUM := 10 - ff) / 10
            )
            additional = {}
            for arm, payload in cell.get("additional_defenses", {}).items():
                values = [
                    float(row["concentrated_class_recall"])
                    for row in payload["per_seed"]
                ]
                paired_comparison = paired_stats(values, fed)
                raw_comparator_p = paired_t_pvalue(values, fed)
                comparison_name = f"{arm},f={f},k={k}"
                comparator_names.append(comparison_name)
                comparator_pvalues.append(raw_comparator_p)
                comparator_stats[comparison_name] = paired_comparison
                comparator_stats[comparison_name]["raw_p"] = raw_comparator_p
                additional[arm] = {
                    "concentrated_recall": mean_ci(values),
                    "paired_vs_fedavg": paired_comparison,
                    "paired_t_p": raw_comparator_p,
                    "energy": _summarize_energy(payload["per_seed"]),
                }
            out["sweep_f_k"][f][k]["additional_defenses"] = additional

    adjusted = holm(family_pvalues)
    for name, p, adj in zip(family_names, family_pvalues, adjusted):
        family_stats[name]["holm_p"] = adj
        family_stats[name]["raw_p"] = p
    out["families"] = {
        "name": "All Multi-Krum versus FedAvg concentrated-recall comparisons in the f/k sweep",
        "comparisons": family_names,
        "holm_adjusted": family_stats,
    }
    comparator_adjusted = holm(comparator_pvalues)
    for name, adjusted_p in zip(comparator_names, comparator_adjusted):
        comparator_stats[name]["holm_p"] = adjusted_p
    out["comparator_defense_family"] = {
        "name": (
            "All optional comparator-defense versus FedAvg concentrated-recall "
            "comparisons in the f/k sweep"
        ),
        "comparisons": comparator_names,
        "holm_adjusted": comparator_stats,
    }

    for key, arms in review["controls"].items():
        out["controls"][key] = {}
        for arm_name, payload in arms.items():
            if arm_name == "fedavg_placebo_drop_exact_f_typical":
                fed_full = arms["fedavg_full"]["per_seed"]
                placebo = payload["per_seed"]
                x = [float(r["concentrated_class_recall"]) for r in placebo]
                y = [float(r["concentrated_class_recall"]) for r in fed_full]
                out["controls"][key][arm_name] = {
                    "per_seed": x,
                    "summary": mean_ci(x),
                    "paired_vs_fedavg_full": paired_stats(x, y),
                    "tost_vs_fedavg_full": tost(x, y, 0.05),
                }
            elif arm_name == "forced_inclusion_all_holders":
                natural = arms["multikrum_natural"]["per_seed"]
                forced = payload["per_seed"]
                x = [float(r["concentrated_class_recall"]) for r in forced]
                y = [float(r["concentrated_class_recall"]) for r in natural]
                out["controls"][key][arm_name] = {
                    "per_seed": x,
                    "summary": mean_ci(x),
                    "paired_vs_natural": paired_stats(x, y),
                    "tost_vs_natural": tost(x, y, 0.05),
                }
            else:
                per_seed = payload["per_seed"]
                out["controls"][key][arm_name] = {
                    "summary": _summarize_seed_rows(per_seed),
                    "per_seed_concentrated_recall": [
                        float(r["concentrated_class_recall"])
                        for r in per_seed
                    ],
                }

        paired_contrasts = {}
        comparison_pairs = (
            ("multikrum_natural_minus_fedavg_full", "multikrum_natural", "fedavg_full"),
            (
                "multikrum_natural_minus_random_typical_placebo",
                "multikrum_natural",
                "fedavg_placebo_drop_exact_f_typical",
            ),
            (
                "multikrum_natural_minus_holder_dropped_fedavg",
                "multikrum_natural",
                "fedavg_holder_dropped_min_k_f",
            ),
        )
        for contrast_name, left_arm, right_arm in comparison_pairs:
            if left_arm in arms and right_arm in arms:
                paired_contrasts[contrast_name] = paired_stats(
                    [
                        float(row["concentrated_class_recall"])
                        for row in arms[left_arm]["per_seed"]
                    ],
                    [
                        float(row["concentrated_class_recall"])
                        for row in arms[right_arm]["per_seed"]
                    ],
                )
        out["controls"][key]["paired_contrasts"] = paired_contrasts

    for variant, payload in review["single_factor_layout"].items():
        per_seed = payload["per_seed"]
        out["single_factor_layout"][variant] = {
            "summary": _summarize_seed_rows(per_seed),
            "per_seed": [
                {
                    "seed": int(row["seed"]),
                    "concentrated_class_recall": float(row["concentrated_class_recall"]),
                    "three_class_mean_recall": float(row["three_class_mean_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                    "holder_acceptance": float(row["holder_acceptance"]),
                }
                for row in per_seed
            ],
        }
    if "confirmatory_iid_one_concentrated_class" in review["single_factor_layout"]:
        baseline = review["single_factor_layout"]["confirmatory_iid_one_concentrated_class"]["per_seed"]
        for variant in ("dirichlet_0_3_background", "all_three_rare_classes_concentrated"):
            if variant not in review["single_factor_layout"]:
                continue
            variant_rows = review["single_factor_layout"][variant]["per_seed"]
            out["single_factor_layout"][variant]["paired_vs_confirmatory"] = paired_stats(
                [float(r["concentrated_class_recall"]) for r in variant_rows],
                [float(r["concentrated_class_recall"]) for r in baseline],
            )

    for k, arms in review["longer_training"].items():
        out["longer_training"][k] = {}
        for arm, payload in arms.items():
            out["longer_training"][k][arm] = _summarize_seed_rows(
                payload["per_seed"]
            )
        if "fedavg" in arms and "multikrum" in arms:
            fed = arms["fedavg"]["per_seed"]
            krum = arms["multikrum"]["per_seed"]
            out["longer_training"][k]["paired"] = paired_stats(
                [float(r["concentrated_class_recall"]) for r in krum],
                [float(r["concentrated_class_recall"]) for r in fed],
            )

    for arm, payload in review["poisoning"].items():
        out["poisoning"][arm] = {
            "summary": _summarize_seed_rows(payload["per_seed"]),
            "per_seed": [
                {
                    "seed": int(row["seed"]),
                    "asr": None if row["asr"] is None else float(row["asr"]),
                    "concentrated_class_recall": float(row["concentrated_class_recall"]),
                    "three_class_mean_recall": float(row["three_class_mean_recall"]),
                    "macro_f1": float(row["macro_f1"]),
                    "holder_acceptance": float(row["holder_acceptance"]),
                }
                for row in payload["per_seed"]
            ],
        }
    if "fedavg" in review["poisoning"] and "multikrum" in review["poisoning"]:
        base = review["poisoning"]["fedavg"]["per_seed"]
        mk = review["poisoning"]["multikrum"]["per_seed"]
        for field in ("asr", "concentrated_class_recall", "three_class_mean_recall", "macro_f1", "holder_acceptance"):
            out["poisoning"][f"paired_multikrum_minus_fedavg_{field}"] = paired_stats(
                [float(r[field]) for r in mk],
                [float(r[field]) for r in base],
            )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, allow_nan=False)

    print(f"source_file={input_path}")
    print(f"output_file={output_path}")
    print("== f/k sweep ==")
    for f, kmap in out["sweep_f_k"].items():
        for k, cell in kmap.items():
            print(
                f"f={f} k={k} "
                f"FedAvg={cell['fedavg_concentrated_recall']['mean']:.6f} "
                f"MK={cell['multikrum_concentrated_recall']['mean']:.6f} "
                f"diff={cell['paired']['mean_difference']:+.6f} "
                f"tCI=[{cell['paired']['paired_t_ci_low']:+.6f},{cell['paired']['paired_t_ci_high']:+.6f}] "
                f"bootCI=[{cell['paired']['paired_bootstrap_ci_low']:+.6f},{cell['paired']['paired_bootstrap_ci_high']:+.6f}] "
                f"holder_acceptance={cell['holder_acceptance']['mean']:.6f}"
            )
    print("== controls ==")
    for key, arms in out["controls"].items():
        print(key)
        for arm_name, payload in arms.items():
            if "tost_vs" in str(payload):
                tost_payload = payload[next(k for k in payload if k.startswith("tost_vs"))]
                print(
                    f"  {arm_name} mean={payload['summary']['mean']:.6f} "
                    f"TOSTp={tost_payload['tost_p']:.6g} equivalent={tost_payload['equivalent']}"
                )
            elif "mean" in payload.get("summary", {}):
                print(f"  {arm_name} mean={payload['summary']['mean']:.6f}")


if __name__ == "__main__":
    main()
