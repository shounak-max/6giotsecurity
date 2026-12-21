"""
End-to-end tests for upgraded 6G benchmark/Pareto CLI contracts, nftoniotv2/
provenance inspection, and verified CSV/Markdown report generation.
"""

import json
import os

import pytest

from scripts.generate_accurate_report import (
    _verify_csv_file,
    _verify_markdown_tables,
    generate_accurate_report,
)
from scripts.optimize_pareto_defense import (
    parse_args as parse_pareto_args,
    run_pareto_optimization,
)
from scripts.run_6g_comprehensive_benchmark import (
    ALL_ATTACKS,
    ALL_COMPRESSION_MODES,
    ALL_SLICE_PROFILES,
    DEFAULT_ATTACKS,
    ALL_DEFENSES,
    build_attack,
    build_availability_impact,
    build_defense,
    inspect_nftoniotv2_dir,
    parse_args as parse_bench_args,
    format_significance_markdown,
    run_benchmark_suite,
    run_single_trial,
    select_best_defenses,
    summarize_slice_telemetry,
    summarize_trial_group,
)
from fl_ids.attacks import DDoSPoisoningAttack, MQTTPoisoningAttack
from fl_ids.defense.facs_fl import FaCSFL


def test_benchmark_and_pareto_cli_defaults_meet_contract(monkeypatch):
    """Verifies upgraded defaults: >=3000 samples, >=6 rounds, >=2 epochs, >=14 attacks, compression & 4 slices."""
    monkeypatch.setattr("sys.argv", ["run_6g_comprehensive_benchmark.py"])
    bench_args = parse_bench_args()
    assert bench_args.samples >= 3000
    assert bench_args.rounds >= 6
    assert bench_args.local_epochs >= 2
    assert len(DEFAULT_ATTACKS) >= 14
    assert len([a for a in bench_args.attacks if a != "none"]) >= 14
    assert set(bench_args.compressions) == {"none", "topk"}
    assert set(bench_args.slice_profiles) == {"URLLC", "mMTC", "eMBB", "RIS"}

    monkeypatch.setattr("sys.argv", ["optimize_pareto_defense.py"])
    pareto_args = parse_pareto_args()
    assert pareto_args.samples >= 3000
    assert pareto_args.rounds >= 6
    assert pareto_args.local_epochs >= 2
    assert len([a for a in pareto_args.attacks if a != "none"]) >= 14
    assert set(pareto_args.compressions) == {"none", "topk"}
    assert set(pareto_args.slice_profiles) == {"URLLC", "mMTC", "eMBB", "RIS"}
    assert ALL_COMPRESSION_MODES == ["none", "topk"]
    assert ALL_SLICE_PROFILES == ["URLLC", "mMTC", "eMBB", "RIS"]


def test_comprehensive_benchmark_can_build_registered_facs_defense():
    assert "facs_fl" in ALL_DEFENSES
    assert isinstance(build_defense("facs_fl"), FaCSFL)


def test_inspect_nftoniotv2_schema_only_and_traffic_detection(tmp_path):
    """Checks real nftoniotv2/ reports schema_only and synthetic traffic dir reports traffic_available."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    real_dir = os.path.join(repo_root, "nftoniotv2")
    real_status = inspect_nftoniotv2_dir(real_dir)
    assert real_status["exists"] is True
    assert real_status["status"] == "schema_only"
    assert real_status["traffic_rows_found"] == 0
    assert real_status["has_parquet_traffic"] is False
    assert any(
        sf["file"] == "NetFlow v2 Features.csv" and sf["line_count"] == 44 and sf["feature_count"] == 43
        for sf in real_status["schema_files"]
    )

    sim_dir = tmp_path / "nftoniotv2_traffic"
    sim_dir.mkdir()
    (sim_dir / "traffic_sample.csv").write_text("f1,f2,Label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
    traffic_status = inspect_nftoniotv2_dir(str(sim_dir))
    assert traffic_status["status"] == "traffic_available"
    assert traffic_status["traffic_rows_found"] == 2


def test_availability_impact_pairs_only_matching_seeds():
    records = {
        "none": {
            "fedavg": [
                {"seed": 1, "macro_f1": 0.8, "estimated_total_system_energy_mj": 10.0},
                {"seed": 2, "macro_f1": 0.7, "estimated_total_system_energy_mj": 12.0},
            ]
        },
        "dos_availability": {
            "fedavg": [
                {"seed": 2, "macro_f1": 0.5, "estimated_total_system_energy_mj": 8.0},
                {"seed": 3, "macro_f1": 0.6, "estimated_total_system_energy_mj": 9.0},
            ]
        },
    }

    impact = build_availability_impact(records)
    assert impact["fedavg"]["paired_seeds"] == [2]
    assert impact["fedavg"]["metrics"]["macro_f1"]["mean_diff"] == pytest.approx(-0.2)
    assert impact["fedavg"]["metrics"]["estimated_total_system_energy_mj"]["mean_diff"] == pytest.approx(-4.0)


def test_best_defense_selection_reports_energy_ties():
    selection = select_best_defenses({
        "dos_availability": {
            "fedavg": {"macro_f1_mean": 0.2, "round_energy_efficiency_bits_per_j_mean": 10.0},
            "fltrust": {"macro_f1_mean": 0.3, "round_energy_efficiency_bits_per_j_mean": 10.0},
        }
    })
    assert selection["per_attack"]["dos_availability"]["best_macro_f1"] == ["fltrust"]
    assert selection["per_attack"]["dos_availability"]["best_estimated_round_energy_efficiency"] == [
        "fedavg", "fltrust"
    ]
    assert selection["pooled"]["best_mean_macro_f1"] == ["fltrust"]
    assert selection["pooled"]["best_mean_estimated_round_energy_efficiency"] == ["fedavg", "fltrust"]


def test_significance_report_uses_real_dataset_class_names():
    report = format_significance_markdown(
        summary_by_cell={},
        comparisons={},
        proposed_defense="fedavg",
        experiment_config={
            "dataset": "NF-ToN-IoT-V2",
            "dataset_class_names": {"7": "ransomware", "8": "scanning"},
            "attacks": ["none"],
            "defenses": ["fedavg"],
            "seeds": [42],
            "n_samples": 2500,
            "num_rounds": 5,
            "local_epochs": 1,
            "model_type": "mlp",
        },
    )

    assert "2500 sampled records" in report
    assert "2500 synthetic samples" not in report
    assert "Class 7 (ransomware) Recall" in report
    assert "Class 8 (scanning) Recall" in report
    assert "MQTT Flood Recall" not in report
    assert "MQTT protocol traffic was not separately evaluated" in report


def test_end_to_end_benchmark_pareto_and_verified_report(tmp_path):
    """Runs benchmark + Pareto + accurate report pipeline and checks exact JSON-to-CSV/MD fidelity."""
    out_dir = str(tmp_path / "results")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nfton_dir = os.path.join(repo_root, "nftoniotv2")

    bench_payload = run_benchmark_suite(
        defenses=["fedavg", "cr_sac"],
        attacks=["none", "backdoor_4sigma", "dos_availability"],
        seeds=[3001, 3002],
        n_samples=600,
        n_features=48,
        num_clients=6,
        num_malicious=1,
        num_rounds=1,
        local_epochs=2,
        compressions=["none", "topk"],
        slice_profiles=["URLLC", "mMTC", "eMBB", "RIS"],
        output_dir=out_dir,
        verbose=False,
    )
    assert set(bench_payload["summary_by_compression"].keys()) == {"none", "topk"}
    assert set(bench_payload["summary_by_slice_profile"]["none"].keys()) == {"URLLC", "mMTC", "eMBB", "RIS"}
    assert bench_payload["dataset_status"]["status"] == "schema_only"
    assert set(bench_payload["availability_impact_by_defense"]) == {"fedavg", "cr_sac"}
    report_text = open(
        os.path.join(out_dir, "6g_statistical_significance_table.md"), encoding="utf-8"
    ).read()
    assert "Paired availability impact by defense" in report_text
    assert "MQTT_Flood and MQTT_Malformed are synthetic labels/features" in report_text
    assert "Energy and radio figures are model-based estimates" in report_text

    run_pareto_optimization(
        seeds=[3001, 3002],
        attacks=["none"],
        n_samples=600,
        n_features=48,
        num_clients=6,
        num_malicious=1,
        num_rounds=1,
        local_epochs=2,
        slice_profiles=["URLLC", "mMTC", "eMBB", "RIS"],
        output_dir=out_dir,
        quick=True,
        verbose=False,
    )

    audit = generate_accurate_report(results_dir=out_dir, nftoniotv2_dir=nfton_dir)
    assert audit["verification_passed"] is True
    assert audit["dataset_status"]["status"] == "schema_only"
    assert audit["counts"]["total_cells_checked"] > 0
    assert audit["max_abs_error"] <= 1e-4

    md_path = audit["outputs"]["markdown_report"]
    with open(md_path, "r", encoding="utf-8") as f:
        md_content = f.read()
    assert "schema_only" in md_content
    assert "\u2014" not in md_content
    assert "\u2013" not in md_content
    for prof in ("URLLC", "mMTC", "eMBB", "RIS"):
        assert prof in md_content

    for key in ("benchmark_csv", "slice_telemetry_csv", "significance_csv", "pareto_csv"):
        assert os.path.isfile(audit["outputs"][key])


def test_tolerance_verification_rejects_tampered_cells(tmp_path):
    """Ensures cross-check verification raises ValueError if any emitted cell drifts beyond tolerance."""
    out_dir = tmp_path / "tamper_results"
    out_dir.mkdir()
    fake_bench = {
        "config": {
            "dataset": "6g_iot_netflow",
            "n_samples": 3000,
            "n_features": 48,
            "num_clients": 10,
            "num_malicious": 2,
            "alpha": 0.3,
            "num_rounds": 6,
            "local_epochs": 2,
            "model_type": "residual_mlp",
            "slice_type": "URLLC",
            "slice_profiles": ["URLLC"],
            "compressions": ["none"],
            "primary_compression": "none",
            "seeds": [3001, 3002],
            "attacks": ["none"],
        },
        "summary_by_attack": {
            "none": {
                "fedavg": {
                    "n_seeds": 2,
                    "accuracy_mean": 0.80,
                    "accuracy_std": 0.01,
                    "balanced_accuracy_mean": 0.70,
                    "balanced_accuracy_std": 0.02,
                    "macro_f1_mean": 0.75,
                    "macro_f1_std": 0.01,
                    "rare_class_mean_recall_mean": 0.50,
                    "rare_class_mean_recall_std": 0.02,
                    "backdoor_asr_mean": 0.0,
                    "backdoor_asr_std": 0.0,
                    "atypical_acceptance_rate_mean": 1.0,
                    "atypical_acceptance_rate_std": 0.0,
                    "ece_mean": 0.05,
                    "ece_std": 0.01,
                    "brier_score_mean": 0.15,
                    "brier_score_std": 0.01,
                    "detection_precision_mean": 0.0,
                    "detection_precision_std": 0.0,
                    "detection_recall_mean": 0.0,
                    "detection_recall_std": 0.0,
                    "detection_f1_mean": 0.0,
                    "detection_f1_std": 0.0,
                    "detection_fpr_mean": 0.0,
                    "detection_fpr_std": 0.0,
                    "detection_fnr_mean": 0.0,
                    "detection_fnr_std": 0.0,
                    "detection_auroc_mean": 0.5,
                    "detection_auroc_std": 0.0,
                    "privacy_cosine_similarity_mean": 0.10,
                    "privacy_cosine_similarity_std": 0.01,
                    "latency_median_ms_mean": 1.2,
                    "latency_median_ms_std": 0.1,
                    "energy_mj_mean": 0.5,
                    "energy_mj_std": 0.0,
                    "goodput_mbps_mean": 100.0,
                    "goodput_mbps_std": 0.0,
                    "outage_probability_mean": 0.001,
                    "outage_probability_std": 0.0,
                }
            }
        },
        "summary_by_slice_profile": {
            "none": {
                "URLLC": {
                    "none": {
                        "fedavg": {
                            "n_seeds": 2,
                            "total_latency_ms_mean": 1.5,
                            "total_latency_ms_std": 0.0,
                            "tx_latency_ms_mean": 0.2,
                            "tx_latency_ms_std": 0.0,
                            "throughput_mbps_mean": 120.0,
                            "throughput_mbps_std": 0.0,
                            "goodput_mbps_mean": 115.0,
                            "goodput_mbps_std": 0.0,
                            "outage_probability_mean": 0.001,
                            "outage_probability_std": 0.0,
                            "effective_snr_db_mean": 25.0,
                            "effective_snr_db_std": 0.0,
                            "energy_mj_mean": 0.5,
                            "energy_mj_std": 0.0,
                        }
                    }
                }
            }
        },
        "statistical_comparisons": {},
    }
    bench_json = out_dir / "6g_comprehensive_benchmark.json"
    bench_json.write_text(json.dumps(fake_bench), encoding="utf-8")

    audit = generate_accurate_report(results_dir=str(out_dir), nftoniotv2_dir=str(tmp_path / "missing_nfton"))
    assert audit["verification_passed"] is True

    # Tamper with emitted CSV and verify failure
    csv_path = out_dir / "accurate_benchmark_metrics.csv"
    tampered_csv = csv_path.read_text(encoding="utf-8").replace("0.750000", "0.990000")
    csv_path.write_text(tampered_csv, encoding="utf-8")
    with pytest.raises(ValueError, match="Verification mismatch"):
        _verify_csv_file(
            str(csv_path),
            [{"compression": "none", "attack": "none", "defense": "fedavg", "macro_f1_mean": 0.75}],
            key_cols=("compression", "attack", "defense"),
            numeric_cols=("macro_f1_mean",),
            abs_tol=1e-6,
            rel_tol=1e-5,
        )

    # Tamper with Markdown table and verify failure
    md_path = out_dir / "accurate_benchmark_report.md"
    tampered_md = md_path.read_text(encoding="utf-8").replace("0.7500 +/-", "0.9999 +/-")
    with pytest.raises(ValueError, match="Verification mismatch"):
        _verify_markdown_tables(
            md_text=tampered_md,
            benchmark_rows=[
                {
                    "regime": "clean_baseline",
                    "compression": "none",
                    "attack": "none",
                    "defense": "fedavg",
                    "macro_f1_mean": 0.75,
                    "macro_f1_std": 0.01,
                    "rare_class_mean_recall_mean": 0.50,
                    "rare_class_mean_recall_std": 0.02,
                    "atypical_acceptance_rate_mean": 1.0,
                    "ece_mean": 0.05,
                    "energy_mj_mean": 0.5,
                    "latency_median_ms_mean": 1.2,
                }
            ],
            comp_summary_rows=[
                {
                    "compression": "none",
                    "defense": "fedavg",
                    "n_regimes": 1,
                    "macro_f1_mean": 0.75,
                    "rare_class_mean_recall_mean": 0.50,
                    "backdoor_asr_mean": 0.0,
                    "detection_f1_mean": 0.0,
                    "energy_mj_mean": 0.5,
                }
            ],
            slice_summary_rows=[
                {
                    "compression": "none",
                    "slice_profile": "URLLC",
                    "n_cells": 1,
                    "total_latency_ms_mean": 1.5,
                    "throughput_mbps_mean": 120.0,
                    "goodput_mbps_mean": 115.0,
                    "outage_probability_mean": 0.001,
                    "energy_mj_mean": 0.5,
                }
            ],
            sig_rows=[],
            pareto_rows=[],
            md_abs_tol=1e-4,
            md_rel_tol=1e-3,
        )


def test_nan_preservation_and_full_pareto_significance_surfacing(tmp_path):
    """Verifies NaN/missing metrics stay NaN/N/A (never invented as 0.0) and all Pareto/sig tables verify."""
    out_dir = tmp_path / "nan_audit"
    out_dir.mkdir()
    bench_payload = {
        "config": {
            "dataset": "6g_iot_netflow",
            "n_samples": 3000,
            "n_features": 48,
            "num_clients": 10,
            "num_malicious": 2,
            "alpha": 0.3,
            "num_rounds": 6,
            "local_epochs": 2,
            "model_type": "residual_mlp",
            "slice_type": "URLLC",
            "slice_profiles": ["URLLC"],
            "compressions": ["none"],
            "primary_compression": "none",
            "seeds": [3001, 3002],
            "attacks": ["none", "ipm"],
        },
        "summary_by_compression": {
            "none": {
                "none": {
                    "fedavg": {
                        "n_seeds": 2,
                        "accuracy_mean": 0.88,
                        "accuracy_std": 0.01,
                        "balanced_accuracy_mean": 0.80,
                        "balanced_accuracy_std": 0.02,
                        "macro_f1_mean": 0.78,
                        "macro_f1_std": 0.01,
                        "rare_class_mean_recall_mean": 0.60,
                        "rare_class_mean_recall_std": 0.02,
                        "tail_class_macro_f1_mean": 0.62,
                        "tail_class_macro_f1_std": 0.02,
                        "ece_mean": 0.04,
                        "ece_std": 0.005,
                        "mce_mean": 0.09,
                        "mce_std": 0.01,
                        "brier_score_mean": 0.12,
                        "brier_score_std": 0.01,
                        "nll_mean": 0.35,
                        "nll_std": 0.02,
                        "detection_auroc_mean": float("nan"),
                        "detection_auroc_std": float("nan"),
                        "detection_auprc_mean": None,
                        "detection_auprc_std": None,
                        "privacy_cosine_similarity_mean": 0.08,
                        "privacy_cosine_similarity_std": 0.01,
                        "latency_median_ms_mean": 1.1,
                        "latency_median_ms_std": 0.05,
                        "energy_mj_mean": 0.42,
                        "energy_mj_std": 0.02,
                        "goodput_mbps_mean": 110.0,
                        "goodput_mbps_std": 1.0,
                        "outage_probability_mean": 0.0005,
                        "outage_probability_std": 0.0001,
                    }
                },
                "ipm": {
                    "fedavg": {
                        "n_seeds": 2,
                        "accuracy_mean": 0.72,
                        "accuracy_std": 0.02,
                        "balanced_accuracy_mean": 0.65,
                        "balanced_accuracy_std": 0.02,
                        "macro_f1_mean": 0.64,
                        "macro_f1_std": 0.02,
                        "rare_class_mean_recall_mean": 0.45,
                        "rare_class_mean_recall_std": 0.03,
                        "tail_class_macro_f1_mean": 0.44,
                        "tail_class_macro_f1_std": 0.03,
                        "backdoor_asr_mean": 0.12,
                        "backdoor_asr_std": 0.01,
                        "atypical_acceptance_rate_mean": 0.90,
                        "atypical_acceptance_rate_std": 0.05,
                        "ece_mean": 0.08,
                        "ece_std": 0.01,
                        "mce_mean": 0.16,
                        "mce_std": 0.02,
                        "brier_score_mean": 0.21,
                        "brier_score_std": 0.02,
                        "nll_mean": 0.55,
                        "nll_std": 0.03,
                        "detection_precision_mean": 0.75,
                        "detection_precision_std": 0.05,
                        "detection_recall_mean": 0.80,
                        "detection_recall_std": 0.04,
                        "detection_f1_mean": 0.77,
                        "detection_f1_std": 0.04,
                        "detection_fpr_mean": 0.10,
                        "detection_fpr_std": 0.02,
                        "detection_fnr_mean": 0.20,
                        "detection_fnr_std": 0.04,
                        "detection_auroc_mean": 0.91,
                        "detection_auroc_std": 0.02,
                        "detection_auprc_mean": 0.88,
                        "detection_auprc_std": 0.03,
                        "privacy_cosine_similarity_mean": 0.05,
                        "privacy_cosine_similarity_std": 0.01,
                        "latency_median_ms_mean": 1.2,
                        "latency_median_ms_std": 0.05,
                        "energy_mj_mean": 0.44,
                        "energy_mj_std": 0.02,
                        "goodput_mbps_mean": 108.0,
                        "goodput_mbps_std": 1.0,
                        "outage_probability_mean": 0.0006,
                        "outage_probability_std": 0.0001,
                    }
                },
            }
        },
        "summary_by_slice_profile": {
            "none": {
                "URLLC": {
                    "none": {
                        "fedavg": {
                            "n_seeds": 2,
                            "total_latency_ms_mean": 1.4,
                            "total_latency_ms_std": 0.0,
                            "tx_latency_ms_mean": 0.3,
                            "tx_latency_ms_std": 0.0,
                            "throughput_mbps_mean": 125.0,
                            "throughput_mbps_std": 0.0,
                            "goodput_mbps_mean": 118.0,
                            "goodput_mbps_std": 0.0,
                            "outage_probability_mean": 0.0005,
                            "outage_probability_std": 0.0,
                            "effective_snr_db_mean": 24.5,
                            "effective_snr_db_std": 0.0,
                            "energy_mj_mean": 0.42,
                            "energy_mj_std": 0.0,
                        }
                    }
                }
            }
        },
        "statistical_comparisons_by_compression": {
            "none": {
                "ipm": {
                    "fedavg": {
                        "macro_f1": {
                            "n": 5,
                            "mean_diff": 0.14,
                            "ci_low": 0.08,
                            "ci_high": 0.20,
                            "wilcoxon_p": 0.03125,
                            "holm_adjusted_p": {"wilcoxon_p": 0.0625, "t_p": 0.02},
                            "t_p": 0.01,
                            "tost_p": 0.99,
                            "cohens_d": 1.8,
                            "cliffs_delta": 1.0,
                        }
                    }
                }
            }
        },
    }
    pareto_payload = {
        "all_candidates": [
            {
                "candidate_id": "cand_1",
                "defense_name": "cr_sac",
                "model_type": "residual_mlp",
                "compression": "none",
                "macro_f1": 0.85,
                "rare_class_mean_recall": 0.72,
                "detection_f1": 0.91,
                "atypical_acceptance_rate": 0.95,
                "backdoor_asr": 0.02,
                "ece": 0.03,
                "privacy_cosine_similarity": 0.04,
                "energy_mj": 0.41,
                "latency_median_ms": 1.15,
            }
        ],
        "pareto_front": [{"candidate_id": "cand_1"}],
        "selected_knee_point": {"candidate_id": "cand_1"},
        "compression_comparison": {
            "none": {"macro_f1_mean": 0.85, "energy_mj_mean": 0.41},
        },
        "knee_vs_baselines_significance": {
            "none": {
                "fedavg": {
                    "macro_f1": {
                        "mean_diff": 0.21,
                        "ci_low": 0.15,
                        "ci_high": 0.27,
                        "wilcoxon_p": 0.01,
                        "wilcoxon_p_holm": 0.02,
                        "tost_p": 0.99,
                        "cohens_d": 2.1,
                    }
                }
            }
        },
    }
    (out_dir / "6g_comprehensive_benchmark.json").write_text(json.dumps(bench_payload), encoding="utf-8")
    (out_dir / "pareto_optimization_6g.json").write_text(json.dumps(pareto_payload), encoding="utf-8")

    audit = generate_accurate_report(results_dir=str(out_dir), nftoniotv2_dir=str(tmp_path / "missing"))
    assert audit["verification_passed"] is True
    assert audit["counts"]["pareto_compression_rows"] == 2
    assert audit["counts"]["pareto_significance_rows"] == 1

    md_text = (out_dir / "accurate_benchmark_report.md").read_text(encoding="utf-8")
    for marker in (
        "<!-- TABLE:CLEAN_EXTENDED_METRICS -->",
        "<!-- TABLE:ATTACK_EXTENDED_METRICS -->",
        "<!-- TABLE:COMPRESSION_EXTENDED -->",
        "<!-- TABLE:SLICE_EXTENDED -->",
        "<!-- TABLE:PARETO_EXTENDED -->",
        "<!-- TABLE:PARETO_COMPRESSION_COMPARISON -->",
        "<!-- TABLE:PARETO_KNEE_SIGNIFICANCE -->",
        "<!-- TABLE:STATISTICAL_EFFECT_SIZES -->",
    ):
        assert marker in md_text

    # Missing/NaN metrics must appear as nan in CSV and N/A in MD, never silently 0.0
    csv_text = (out_dir / "accurate_benchmark_metrics.csv").read_text(encoding="utf-8")
    assert "nan" in csv_text
    assert "| N/A |" in md_text or "N/A" in md_text

    # Replacing nan with 0.0 in CSV must fail strict NaN parity check
    tampered_nan_csv = csv_text.replace(",nan,", ",0.000000,")
    bench_csv = out_dir / "accurate_benchmark_metrics.csv"
    bench_csv.write_text(tampered_nan_csv, encoding="utf-8")
    with pytest.raises(ValueError, match="Verification mismatch"):
        _verify_csv_file(
            str(bench_csv),
            [
                {
                    "compression": "none",
                    "attack": "none",
                    "defense": "fedavg",
                    "detection_auroc_mean": float("nan"),
                },
                {
                    "compression": "none",
                    "attack": "ipm",
                    "defense": "fedavg",
                    "detection_auroc_mean": 0.91,
                },
            ],
            key_cols=("compression", "attack", "defense"),
            numeric_cols=("detection_auroc_mean",),
            abs_tol=1e-6,
            rel_tol=1e-5,
        )


def test_all_21_attacks_registered_and_ddos_mqtt_wired():
    """Verifies ALL_ATTACKS contains 21 attacks including standalone ddos and mqtt."""
    import numpy as np

    assert len(ALL_ATTACKS) == 21
    assert len(set(ALL_ATTACKS)) == 21
    assert "ddos" in ALL_ATTACKS
    assert "mqtt" in ALL_ATTACKS

    ddos_atk, ddos_trig = build_attack("ddos", n_features=48, backdoor_target_class=0)
    assert isinstance(ddos_atk, DDoSPoisoningAttack)
    assert ddos_trig is ddos_atk

    mqtt_atk, mqtt_trig = build_attack("mqtt", n_features=48, backdoor_target_class=0)
    assert isinstance(mqtt_atk, MQTTPoisoningAttack)
    assert mqtt_trig is mqtt_atk

    X_sample = np.zeros((4, 48), dtype=np.float32)
    assert np.any(ddos_trig.apply_trigger(X_sample) != 0.0)
    assert np.any(mqtt_trig.apply_trigger(X_sample) != 0.0)


def test_summarize_slice_telemetry_preserves_energy_efficiency_bits_per_j():
    """Verifies summarize_slice_telemetry uses energy_efficiency_bits_per_j (no bits_per_joule mismatch)."""
    records_by_cell = {
        "none": {
            "facs_fl": [
                {
                    "slice_profiles_telemetry": {
                        "URLLC": {
                            "total_latency_ms": 0.30,
                            "tx_latency_ms": 0.05,
                            "throughput_mbps": 1200.0,
                            "goodput_mbps": 900.0,
                            "outage_probability": 0.001,
                            "effective_snr_db": 25.0,
                            "spectral_efficiency_bps_hz": 7.5,
                            "energy_efficiency_bits_per_j": 4.5e9,
                            "tx_energy_efficiency_bits_per_j": 5.0e9,
                            "round_energy_efficiency_bits_per_j": 1.2e8,
                            "energy_mj": 0.4,
                        }
                    }
                },
                {
                    "slice_profiles_telemetry": {
                        "URLLC": {
                            "total_latency_ms": 0.32,
                            "tx_latency_ms": 0.06,
                            "throughput_mbps": 1100.0,
                            "goodput_mbps": 850.0,
                            "outage_probability": 0.002,
                            "effective_snr_db": 24.5,
                            "spectral_efficiency_bps_hz": 7.2,
                            "energy_efficiency_bits_per_j": 4.3e9,
                            "tx_energy_efficiency_bits_per_j": 4.8e9,
                            "round_energy_efficiency_bits_per_j": 1.1e8,
                            "energy_mj": 0.45,
                        }
                    }
                },
            ]
        }
    }

    summary = summarize_slice_telemetry(records_by_cell, ["URLLC"])
    urllc_stats = summary["URLLC"]["none"]["facs_fl"]
    assert "energy_efficiency_bits_per_joule_mean" not in urllc_stats
    assert urllc_stats["energy_efficiency_bits_per_j_mean"] == pytest.approx(4.4e9)
    assert urllc_stats["tx_energy_efficiency_bits_per_j_mean"] == pytest.approx(4.9e9)
    assert urllc_stats["round_energy_efficiency_bits_per_j_mean"] == pytest.approx(1.15e8)


def test_aggregation_cpu_and_wall_time_per_round_computed_accurately():
    """Verifies run_single_trial and summarize_trial_group compute per-round aggregation timings."""
    trial = run_single_trial(
        defense_name="facs_fl",
        attack_name="none",
        seed=3001,
        n_samples=400,
        n_features=48,
        num_clients=4,
        num_malicious=1,
        num_rounds=2,
        local_epochs=1,
        model_type="residual_mlp",
        slice_profiles=("URLLC",),
    )
    assert trial["aggregation_cpu_time_per_round_sec"] == pytest.approx(
        trial["aggregation_cpu_time_sec"] / 2.0
    )
    assert trial["aggregation_wall_time_per_round_sec"] == pytest.approx(
        trial["aggregation_wall_time_sec"] / 2.0
    )

    summary = summarize_trial_group([trial])
    assert summary["aggregation_cpu_time_per_round_sec_mean"] == pytest.approx(
        trial["aggregation_cpu_time_per_round_sec"]
    )
    assert summary["aggregation_wall_time_per_round_sec_mean"] == pytest.approx(
        trial["aggregation_wall_time_per_round_sec"]
    )
