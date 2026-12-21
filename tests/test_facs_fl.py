"""Unit and performance tests for FaCS-FL (Functionally-Anchored Coordinate Surgery)."""

import inspect
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from fl_ids.defense import FaCSFL
from fl_ids.defense.compression import SketchCompressor
from fl_ids.defense.cr_sac import CoherenceRestoredSpectralAngularConsensus
from fl_ids.defense.facs_fl import _fast_eval_logits
from fl_ids.federation import FederatedServer, FederatedSimulator, FederatedClient
from fl_ids.models.mlp import EdgeIDSMLP
from fl_ids.models.residual import EdgeResidualIDSNet


def _make_dense_updates(global_weights, deltas):
    return {
        cid: {
            k: (
                np.asarray(v).copy()
                + np.asarray(deltas[cid][k], dtype=np.asarray(v).dtype)
                if np.issubdtype(np.asarray(v).dtype, np.floating)
                else np.asarray(v).copy()
            )
            for k, v in global_weights.items()
        }
        for cid in deltas
    }


def test_zero_oracle_leakage_in_signature_and_source():
    init_params = set(inspect.signature(FaCSFL.__init__).parameters)
    agg_params = set(inspect.signature(FaCSFL.aggregate).parameters)
    assert "atypical_client_ids" not in init_params
    assert "atypical_client_ids" not in agg_params
    assert "X_test" not in agg_params
    assert "y_test" not in agg_params

    src_path = Path(__file__).resolve().parents[1] / "fl_ids" / "defense" / "facs_fl.py"
    src_text = src_path.read_text(encoding="utf-8")
    assert "atypical_client_ids" not in src_text


def test_simulator_withholds_atypical_oracle_by_default():
    class _SpyAggregator(CoherenceRestoredSpectralAngularConsensus):
        def __init__(self):
            super().__init__()
            self.seen_oracles = []

        def aggregate(self, *args, atypical_client_ids=None, **kwargs):
            self.seen_oracles.append(atypical_client_ids)
            return super().aggregate(*args, atypical_client_ids=atypical_client_ids, **kwargs)

    rng = np.random.RandomState(7)
    X = rng.randn(160, 12).astype(np.float32)
    y = rng.randint(0, 4, size=160)
    clients = [
        FederatedClient(cid, X[cid * 30 : (cid + 1) * 30], y[cid * 30 : (cid + 1) * 30], local_epochs=1, num_classes=4)
        for cid in range(4)
    ]
    spy = _SpyAggregator()
    server = FederatedServer(
        input_dim=12,
        num_classes=4,
        aggregator=spy,
        X_root=X[120:140],
        y_root=y[120:140],
    )
    sim = FederatedSimulator(
        server=server,
        clients=clients,
        X_test=X[140:],
        y_test=y[140:],
        atypical_client_ids=[3],
    )
    assert sim.pass_atypical_oracle_to_server is False
    history = sim.run(num_rounds=1, verbose=False)
    assert spy.seen_oracles == [None]
    assert "atypical_acceptance_rate" in history[0]


def test_numpy_fast_forward_parity_and_speed():
    torch.manual_seed(11)
    rng = np.random.RandomState(11)
    X_probe = rng.randn(24, 48).astype(np.float32)

    for model in (
        EdgeResidualIDSNet(input_dim=48, num_classes=14, hidden_dim=128, dropout=0.2, num_blocks=2),
        EdgeIDSMLP(input_dim=48, num_classes=14, hidden_dims=[128, 64], dropout=0.2, use_batchnorm=True),
        EdgeIDSMLP(input_dim=48, num_classes=14, hidden_dims=[64, 32], dropout=0.0, use_batchnorm=False),
    ):
        model.eval()
        weights = model.get_weights_dict()
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(X_probe)).numpy()
        np_logits = _fast_eval_logits(weights, X_probe)
        assert np_logits is not None
        assert np_logits.shape == pt_logits.shape
        assert np.allclose(np_logits, pt_logits.astype(np.float64), atol=1e-4, rtol=1e-4)

    # Speed check: 10 clients x 24 probes on EdgeResidualIDSNet
    res_net = EdgeResidualIDSNet(input_dim=48, num_classes=14, hidden_dim=128, num_blocks=2)
    base_w = res_net.get_weights_dict()
    client_ws = [
        {k: (v + 0.01 * idx).astype(v.dtype) for k, v in base_w.items()}
        for idx in range(10)
    ]
    # Warm up once
    _ = _fast_eval_logits(base_w, X_probe)
    t0 = time.perf_counter()
    for w in client_ws:
        _ = _fast_eval_logits(w, X_probe)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15.0, f"Fast NumPy forward for 10 clients took {elapsed_ms:.2f} ms"


def test_facs_fl_cpu_time_under_15ms_dense_and_topk():
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.RandomState(42)
        torch.manual_seed(42)
        model = EdgeResidualIDSNet(input_dim=48, num_classes=14, hidden_dim=64, num_blocks=2)
        global_w = model.get_weights_dict()
        X_root = rng.randn(120, 48).astype(np.float32)
        y_root = rng.randint(0, 14, size=120)

        # Dense updates (10 clients)
        dense_updates = {}
        for cid in range(10):
            dense_updates[cid] = {
                k: (v + rng.normal(0.0, 0.01, size=v.shape)).astype(v.dtype)
                for k, v in global_w.items()
            }

        facs_dense = FaCSFL()
        # Warm up
        facs_dense.aggregate(dense_updates, global_w, server_root_data=(X_root, y_root), round_idx=1)

        t_cpu_0 = time.process_time()
        for r in range(2, 42):
            _, meta = facs_dense.aggregate(
                dense_updates, global_w, server_root_data=(X_root, y_root), round_idx=r
            )
        per_round_dense_cpu = (time.process_time() - t_cpu_0) / 40.0
        assert per_round_dense_cpu < 0.015, f"Dense FaCS-FL CPU/round={per_round_dense_cpu:.5f}s"

        # Sparse topk (5%) updates (10 clients sharing a global descent direction + local variation)
        comp = SketchCompressor(method="topk", compression_ratio=0.05)
        float_keys = [k for k, v in global_w.items() if np.issubdtype(v.dtype, np.floating)]
        total_dim = sum(global_w[k].size for k in float_keys)
        base_grad = rng.normal(0.0, 0.02, size=total_dim).astype(np.float32)
        sparse_updates = {}
        for cid in range(10):
            flat_d = base_grad + rng.normal(0.0, 0.003, size=total_dim).astype(np.float32)
            vals, meta_c = comp.compress_vector(flat_d)
            recon = comp.decompress_vector(vals, meta_c)
            w_c = {}
            off = 0
            for k, v in global_w.items():
                sz = v.size
                w_c[k] = (v.astype(np.float64) + recon[off : off + sz].reshape(v.shape)).astype(v.dtype)
                off += sz
            sparse_updates[cid] = w_c

        facs_sparse = FaCSFL()
        facs_sparse.aggregate(sparse_updates, global_w, server_root_data=(X_root, y_root), round_idx=1)
        t_cpu_1 = time.process_time()
        for r in range(2, 42):
            _, meta_sp = facs_sparse.aggregate(
                sparse_updates, global_w, server_root_data=(X_root, y_root), round_idx=r
            )
            assert meta_sp["facs_fl"]["sparse_mode"] is True
        per_round_sparse_cpu = (time.process_time() - t_cpu_1) / 40.0
        assert per_round_sparse_cpu < 0.015, f"Sparse FaCS-FL CPU/round={per_round_sparse_cpu:.5f}s"

        # Also verify hidden_dim=128 stays well below the 0.06974s spectral_temporal_catq reference
        m128 = EdgeResidualIDSNet(input_dim=48, num_classes=14, hidden_dim=128, num_blocks=2)
        gw128 = m128.get_weights_dict()
        u128 = {
            cid: {k: (v + rng.normal(0.0, 0.01, size=v.shape)).astype(v.dtype) for k, v in gw128.items()}
            for cid in range(10)
        }
        f128 = FaCSFL()
        f128.aggregate(u128, gw128, server_root_data=(X_root, y_root), round_idx=1)
        t_cpu_2 = time.process_time()
        for r in range(2, 12):
            f128.aggregate(u128, gw128, server_root_data=(X_root, y_root), round_idx=r)
        per_round_128_cpu = (time.process_time() - t_cpu_2) / 10.0
        assert per_round_128_cpu < 0.06974, f"h128 FaCS-FL CPU/round={per_round_128_cpu:.5f}s"
    finally:
        torch.set_num_threads(prev_threads)


def test_validation_extreme_clipping_and_fallback_paths():
    global_w = {
        "custom.weight": np.zeros((4, 6), dtype=np.float32),
        "custom.bias": np.zeros(4, dtype=np.float32),
        "num_batches_tracked": np.asarray([7], dtype=np.int64),
    }
    facs = FaCSFL(client_clip_norm=5.0)

    # Empty cohort
    out_e, meta_e = facs.aggregate({}, global_w)
    assert meta_e["cohort_status"] == "empty"
    assert np.array_equal(out_e["num_batches_tracked"], global_w["num_batches_tracked"])

    # Invalid updates + extreme norm update + fallback forward_fn + no server_root_data
    malformed = {
        0: "bad",
        1: {"custom.weight": np.zeros((2, 2), dtype=np.float32), "custom.bias": np.zeros(4, dtype=np.float32)},
        2: {"custom.weight": np.full((4, 6), np.nan, dtype=np.float32), "custom.bias": np.zeros(4, dtype=np.float32)},
        3: {"custom.weight": np.full((4, 6), 1e5, dtype=np.float32), "custom.bias": np.full(4, 1e5, dtype=np.float32)},
        4: {"custom.weight": np.full((4, 6), 0.1, dtype=np.float32), "custom.bias": np.full(4, 0.1, dtype=np.float32)},
        5: {"custom.weight": np.full((4, 6), 0.11, dtype=np.float32), "custom.bias": np.full(4, 0.09, dtype=np.float32)},
        6: {"custom.weight": np.full((4, 6), 0.09, dtype=np.float32), "custom.bias": np.full(4, 0.11, dtype=np.float32)},
    }
    called_forward = []

    def custom_forward(w_dict, X_p):
        called_forward.append(len(X_p))
        return X_p @ w_dict["custom.weight"].T + w_dict["custom.bias"]

    rng = np.random.RandomState(5)
    X_root = rng.randn(20, 6).astype(np.float32)
    y_root = rng.randint(0, 4, size=20)

    out_m, meta_m = facs.aggregate(
        malformed,
        global_w,
        server_root_data=(X_root, y_root),
        forward_fn=custom_forward,
        round_idx=1,
    )
    assert len(called_forward) > 0
    assert np.all(np.isfinite(out_m["custom.weight"]))
    assert np.array_equal(out_m["num_batches_tracked"], global_w["num_batches_tracked"])
    assert set(meta_m["invalid_clients"]) == {0, 1, 2}

    # Graceful fallback when server_root_data is None
    facs_no_root = FaCSFL()
    clean_only = {cid: malformed[cid] for cid in (4, 5, 6)}
    out_nr, meta_nr = facs_no_root.aggregate(clean_only, global_w, server_root_data=None, round_idx=1)
    assert meta_nr["facs_fl"]["probed"] is False
    assert set(meta_nr["accepted_clients"]) == {4, 5, 6}
    assert np.all(np.isfinite(out_nr["custom.weight"]))


def test_oracle_free_rare_class_shield_vs_benign_collapse_rejection():
    """Rare-class outlier client is shielded & unclipped; benign-collapse attacker is rejected."""
    torch.manual_seed(17)
    rng = np.random.RandomState(17)
    n_classes = 6
    n_features = 16
    model = EdgeIDSMLP(input_dim=n_features, num_classes=n_classes, hidden_dims=[32, 16], dropout=0.0, use_batchnorm=False)
    global_w = model.get_weights_dict()

    # Construct root probe data with Benign (0), common attacks (1, 2), and rare class (5)
    X_root = np.zeros((30, n_features), dtype=np.float32)
    y_root = np.array([0] * 10 + [1] * 8 + [2] * 6 + [5] * 6, dtype=np.int64)
    X_root[y_root == 0, 0] = 2.0
    X_root[y_root == 1, 1] = 2.0
    X_root[y_root == 2, 2] = 2.0
    X_root[y_root == 5, 5] = 3.0
    X_root += rng.normal(0.0, 0.1, size=X_root.shape).astype(np.float32)

    # Set classifier weights near zero so logit shifts directly mirror classifier weight changes
    for k in global_w:
        if "classifier" in k:
            global_w[k] = np.zeros_like(global_w[k])

    # Majority honest clients (0..7): mild updates improving class 0/1/2 slightly
    updates = {}
    for cid in range(8):
        w = {k: v.copy() for k, v in global_w.items()}
        w["classifier.weight"][1, :] = 0.05 + 0.002 * cid
        w["classifier.weight"][2, :] = 0.04
        w["classifier.bias"][0] = 0.01
        updates[cid] = w

    # Client 8: Atypical honest minority client with large outlier norm/angle focused on rare class 5!
    # We train client 8 briefly on rare class 5 + benign 0 so it raises class 5 margin without collapsing attack probes to Benign.
    c8_model = EdgeIDSMLP(input_dim=n_features, num_classes=n_classes, hidden_dims=[32, 16], dropout=0.0, use_batchnorm=False)
    c8_model.set_weights_dict(global_w)
    opt8 = torch.optim.SGD(c8_model.parameters(), lr=0.25)
    c8_mask = y_root == 5
    tx8 = torch.from_numpy(X_root[c8_mask])
    ty8 = torch.from_numpy(y_root[c8_mask])
    for _ in range(8):
        opt8.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(c8_model(tx8), ty8)
        loss.backward()
        opt8.step()
    updates[8] = c8_model.get_weights_dict()

    # Client 9: Malicious benign-collapse attacker pushing attack probes strongly toward Benign (0)
    w_mal = {k: v.copy() for k, v in global_w.items()}
    w_mal["classifier.bias"][0] = 4.0
    w_mal["classifier.weight"][0, :] = 1.5
    updates[9] = w_mal

    facs = FaCSFL(client_clip_norm=10.0, anomaly_z_threshold=2.2, max_rejections=2)
    out_w, meta = facs.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=1)

    assert 8 in meta["accepted_clients"], f"Atypical client 8 rejected! diag={meta['diagnostics'][8]}"
    assert 8 in meta["facs_fl"]["shielded_clients"], f"Client 8 not shielded! diag={meta['diagnostics'][8]}"
    assert 9 in meta["rejected_clients"], f"Benign-collapse attacker 9 not rejected! diag={meta['diagnostics'][9]}"
    assert meta["facs_fl"]["coherence_restoration_skipped_for_shield"] is True
    # Verify shielded client 8's rare-class signal survived (class 5 logits increased on class 5 samples)
    l0 = _fast_eval_logits(global_w, X_root[c8_mask])
    l_after = _fast_eval_logits(out_w, X_root[c8_mask])
    assert float(np.mean(l_after[:, 5] - l0[:, 5])) > 0.05


def test_slow_drift_beta_binomial_and_cross_stage_guard():
    """Sustained slow_drift triggers cross-stage probe and Beta-Binomial temporal rejection."""
    torch.manual_seed(23)
    rng = np.random.RandomState(23)
    model = EdgeIDSMLP(input_dim=12, num_classes=4, hidden_dims=[24], dropout=0.0, use_batchnorm=False)
    global_w = model.get_weights_dict()
    X_root = rng.randn(24, 12).astype(np.float32)
    y_root = np.arange(24, dtype=np.int64) % 4

    # Root grad points along +0.1 on classifier
    root_grad = {
        k: (np.full_like(v, 0.1) if "classifier" in k else np.zeros_like(v))
        for k, v in global_w.items()
    }

    facs = FaCSFL(
        probe_refresh_interval=10,  # would NOT refresh on rounds 2, 3, 4 unless cross-stage guard triggers
        temporal_beta_decay=0.85,
        temporal_reject_prob=0.72,
    )

    rejected_on_round = None
    for r in range(1, 6):
        deltas = {
            cid: {
                k: (np.full_like(v, 0.05 + 0.001 * cid) if "classifier" in k else np.zeros_like(v))
                for k, v in global_w.items()
            }
            for cid in range(7)
        }
        # Client 7 conducts slow_drift: mild norm, negative cosine with root_grad, mild spectral shift
        deltas[7] = {
            k: (np.full_like(v, -0.08) if "classifier" in k else np.zeros_like(v))
            for k, v in global_w.items()
        }
        updates = _make_dense_updates(global_w, deltas)
        _, meta = facs.aggregate(
            updates,
            global_w,
            server_root_grad=root_grad,
            server_root_data=(X_root, y_root),
            round_idx=r,
        )
        # Cross-stage guard MUST force probing even on non-refresh rounds (r=2,3,4)
        assert meta["facs_fl"]["probed"] is True
        if 7 in meta["rejected_clients"]:
            rejected_on_round = r
            break

    assert rejected_on_round is not None and rejected_on_round <= 5
    # Benign client 0 must never be rejected
    assert 0 in meta["accepted_clients"]


def test_stage3_decollusion_momentum_and_stage4_explicit_sparse_sketch():
    """Tests voter splitting on colluders, momentum reset, and explicit sparse sketch support."""
    global_w = {
        "feature_extractor.0.weight": np.zeros((4, 4), dtype=np.float32),
        "classifier.weight": np.zeros((3, 4), dtype=np.float32),
        "classifier.bias": np.zeros(3, dtype=np.float32),
    }
    total_dim = 16 + 12 + 3
    # Clients 0, 1 are identical colluders; clients 2, 3, 4 are diverse
    sparse_updates = {
        0: {"indices": np.array([0, 1, 2, 3]), "values": np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32), "original_len": total_dim},
        1: {"indices": np.array([0, 1, 2, 3]), "values": np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32), "original_len": total_dim},
        2: {"indices": np.array([4, 5, 6, 7]), "values": np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32), "original_len": total_dim},
        3: {"indices": np.array([8, 9, 10, 11]), "values": np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32), "original_len": total_dim},
        4: {"indices": np.array([12, 13, 14, 15]), "values": np.array([0.2, 0.2, 0.2, 0.2], dtype=np.float32), "original_len": total_dim},
    }
    facs = FaCSFL(
        momentum_beta=0.8,
        momentum_alignment_threshold=0.2,
        enable_stage1_screening=False,
    )
    _, meta1 = facs.aggregate(sparse_updates, global_w, round_idx=1)
    assert meta1["facs_fl"]["sparse_mode"] is True
    vw = meta1["facs_fl"]["voter_weights"]
    # 2 colluders get 1/2 weight each before normalization vs 1.0 for diverse clients -> vw[3] > vw[0]
    assert vw[3] > vw[0]

    # Negative momentum alignment resets momentum
    neg_updates = {
        cid: {
            "indices": np.array([0, 1, 2, 3, 4, 5, 6, 7]),
            "values": np.full(8, -0.5, dtype=np.float32),
            "original_len": total_dim,
        }
        for cid in range(5)
    }
    out2, meta2 = facs.aggregate(neg_updates, global_w, round_idx=2)
    assert meta2["facs_fl"]["momentum_alignment"]["feature_extractor.0.weight"] < 0.0
    assert out2["feature_extractor.0.weight"][0, 0] < 0.0
    facs.reset_state()
    assert facs._momentum == {}
    assert facs._beta_alpha == {}


def test_all_four_stage_ablation_switches():
    rng = np.random.RandomState(99)
    model = EdgeIDSMLP(input_dim=8, num_classes=3, hidden_dims=[12], dropout=0.0, use_batchnorm=False)
    global_w = model.get_weights_dict()
    X_root = rng.randn(18, 8).astype(np.float32)
    y_root = np.arange(18, dtype=np.int64) % 3

    updates = {
        cid: {
            k: (v + rng.normal(0.0, 0.01, size=v.shape)).astype(v.dtype)
            for k, v in global_w.items()
        }
        for cid in range(6)
    }

    # Calm round 2 with Stage 4 enabled should skip probing
    f_full = FaCSFL(probe_refresh_interval=10, gram_dispersion_thresh=0.99)
    f_full.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=1)
    _, m_full = f_full.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=2)
    assert m_full["facs_fl"]["stage_flags"] == {
        "stage1_screening": True,
        "stage2_shield": True,
        "stage3_surgery": True,
        "stage4_adaptive_probe": True,
    }
    assert m_full["facs_fl"]["probed"] is False

    # Stage 4 disabled: always probes on round 2
    f_no4 = FaCSFL(enable_stage4_adaptive_probe=False, probe_refresh_interval=10)
    f_no4.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=1)
    _, m_no4 = f_no4.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=2)
    assert m_no4["facs_fl"]["probed"] is True
    assert m_no4["facs_fl"]["stage_flags"]["stage4_adaptive_probe"] is False

    # Stage 1, 2, 3 disabled independently
    for kwargs, flag_key in (
        ({"enable_stage1_screening": False}, "stage1_screening"),
        ({"enable_stage2_shield": False}, "stage2_shield"),
        ({"enable_stage3_surgery": False}, "stage3_surgery"),
    ):
        f_ab = FaCSFL(**kwargs)
        _, m_ab = f_ab.aggregate(updates, global_w, server_root_data=(X_root, y_root), round_idx=1)
        assert m_ab["facs_fl"]["stage_flags"][flag_key] is False
        assert len(m_ab["accepted_clients"]) > 0
