"""Recompute reviewer evidence statistics from saved JSON; no training runs."""

import argparse
import glob
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import stats


def mean_ci(values: Sequence[float]) -> Dict:
    a = np.asarray(values, dtype=np.float64)
    n = len(a)
    mean = float(np.mean(a))
    if n < 2:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "sd": 0.0}
    se = float(np.std(a, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    return {
        "mean": mean,
        "ci_low": float(mean - tcrit * se),
        "ci_high": float(mean + tcrit * se),
        "sd": float(np.std(a, ddof=1)),
    }


def paired_stats(x: Sequence[float], y: Sequence[float], bootstrap: int = 10000) -> Dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("paired values must have equal length and at least two seeds")
    diff = x - y
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    se = 0.0 if not np.isfinite(se) else se
    tcrit = float(stats.t.ppf(0.975, n - 1))
    rng = np.random.default_rng(20261221)
    resamples = np.asarray([
        np.mean(rng.choice(diff, size=n, replace=True))
        for _ in range(bootstrap)
    ])
    boot_low, boot_high = np.quantile(resamples, [0.025, 0.975])
    sign_rng = np.random.default_rng(20261222)
    sign_samples = np.asarray([
        np.mean(diff * sign_rng.choice(np.asarray([-1.0, 1.0]), size=n))
        for _ in range(bootstrap)
    ])
    randomization_p = float(
        np.mean(np.abs(sign_samples) >= abs(mean))
    )
    return {
        "mean_difference": mean,
        "zero_variance_ceiling": bool(np.all(diff == diff[0])),
        "paired_t_ci_low": float(mean - tcrit * se),
        "paired_t_ci_high": float(mean + tcrit * se),
        "paired_bootstrap_ci_low": float(boot_low),
        "paired_bootstrap_ci_high": float(boot_high),
        "paired_sign_flip_randomization_p": randomization_p,
        "n": n,
    }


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
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(n))
    df = n - 1
    t_upper = (mean - margin) / se if se > 0 else (0.0 if abs(mean) <= margin else np.inf)
    t_lower = (mean + margin) / se if se > 0 else (0.0 if abs(mean) <= margin else -np.inf)
    p_upper = float(stats.t.sf(t_upper, df))
    p_lower = float(stats.t.cdf(t_lower, df))
    p_tost = max(p_upper, p_lower)
    if not np.isfinite(p_tost):
        p_tost = 1.0
    ci = mean_ci(diff.tolist())
    return {
        "margin": margin,
        "rule": "margin=0.05 recall, stated a priori",
        "mean_difference": mean,
        "paired_t_ci_low": ci["ci_low"],
        "paired_t_ci_high": ci["ci_high"],
        "tost_p": p_tost,
        "equivalent": bool(p_tost < 0.05),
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
            t_result = stats.ttest_rel(krum, fed)
            name = f"f={f},k={k}"
            raw_p = float(t_result.pvalue)
            if not np.isfinite(raw_p):
                raw_p = 1.0
            family_names.append(name)
            family_pvalues.append(raw_p)
            family_stats[name] = paired
            out["sweep_f_k"][f][k] = {
                "fedavg_concentrated_recall": mean_ci(fed),
                "multikrum_concentrated_recall": mean_ci(krum),
                "paired": paired,
                "paired_t_p": raw_p,
            }
            holder = [
                float(row["holder_acceptance"])
                for row in cell["multikrum"]["per_seed"]
            ]
            out["sweep_f_k"][f][k]["holder_acceptance"] = mean_ci(holder)
            out["sweep_f_k"][f][k]["holder_acceptance_per_seed"] = holder
            kk = int(k)
            ff = int(f)
            out["sweep_f_k"][f][k]["worst_case_acceptance_line"] = (
                max(0.0, (kk - ff) / kk)
            )
            out["sweep_f_k"][f][k]["chance_acceptance_line"] = (
                (NUM := 10 - ff) / 10
            )

    adjusted = holm(family_pvalues)
    for name, p, adj in zip(family_names, family_pvalues, adjusted):
        family_stats[name]["holm_p"] = adj
        family_stats[name]["raw_p"] = p
    out["families"] = {
        "name": "All Multi-Krum versus FedAvg concentrated-recall comparisons in the f/k sweep",
        "comparisons": family_names,
        "holm_adjusted": family_stats,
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
                    "summary": payload["summary"],
                    "per_seed_concentrated_recall": [
                        float(r["concentrated_class_recall"])
                        for r in per_seed
                    ],
                }

    for variant, payload in review["single_factor_layout"].items():
        per_seed = payload["per_seed"]
        out["single_factor_layout"][variant] = {
            "summary": payload["summary"],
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
            out["longer_training"][k][arm] = payload["summary"]
        if "fedavg" in arms and "multikrum" in arms:
            fed = arms["fedavg"]["per_seed"]
            krum = arms["multikrum"]["per_seed"]
            out["longer_training"][k]["paired"] = paired_stats(
                [float(r["concentrated_class_recall"]) for r in krum],
                [float(r["concentrated_class_recall"]) for r in fed],
            )

    for arm, payload in review["poisoning"].items():
        out["poisoning"][arm] = {
            "summary": payload["summary"],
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
