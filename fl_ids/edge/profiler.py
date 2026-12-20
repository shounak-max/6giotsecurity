"""
Edge Cost and Hardware Profiler for 6G Gateway Deployments.

Measures and models:
- Inference latency (median, mean, std, and p95 ms)
- Model parameter count, FLOPs, and MACs
- Memory footprint comparison (FP32 vs INT8 quantized weights)
- Simulated uplink transmission latency across legacy and 6G slices
  (URLLC, mMTC, eMBB, RIS-assisted SNR-aware Shannon channels)
- Energy per inference and per federated round (mJ)
"""

from typing import Any, Dict, List, Optional
import time
import numpy as np
from scipy import special as scipy_special
import torch
import torch.nn as nn


# Physical-layer 6G slice profiles:
# bandwidth_hz, control_latency_ms, coding_efficiency (eta), tx_power_mw, latency_budget_ms,
# snr_threshold_db (minimum SNR for reliable decoding), fading_m (Nakagami-m shape parameter)
_SLICE_CONFIGS: Dict[str, Dict[str, float]] = {
    "URLLC": {
        "bandwidth_hz": 100.0e6,
        "control_latency_ms": 0.25,
        "coding_efficiency": 0.85,
        "tx_power_mw": 200.0,
        "latency_budget_ms": 1.0,
        "snr_threshold_db": 5.0,
        "fading_m": 2.0,
    },
    "MMTC": {
        "bandwidth_hz": 1.4e6,
        "control_latency_ms": 2.0,
        "coding_efficiency": 0.70,
        "tx_power_mw": 100.0,
        "latency_budget_ms": 50.0,
        "snr_threshold_db": 0.0,
        "fading_m": 1.0,
    },
    "EMBB": {
        "bandwidth_hz": 400.0e6,
        "control_latency_ms": 0.5,
        "coding_efficiency": 0.90,
        "tx_power_mw": 250.0,
        "latency_budget_ms": 10.0,
        "snr_threshold_db": 10.0,
        "fading_m": 1.5,
    },
    "RIS": {
        "bandwidth_hz": 200.0e6,
        "control_latency_ms": 0.35,
        "coding_efficiency": 0.88,
        "tx_power_mw": 150.0,
        "latency_budget_ms": 2.0,
        "snr_threshold_db": 3.0,
        "fading_m": 3.0,
    },
}

# Embedded edge processor energy per FLOP (~5 pJ/FLOP = 5e-9 mJ/FLOP)
_COMPUTE_ENERGY_MJ_PER_FLOP = 5.0e-9
_RIS_ELEMENT_POWER_MW = 0.5


def _normalize_slice_type(slice_type: str) -> str:
    key = str(slice_type).strip().upper()
    if key not in _SLICE_CONFIGS:
        valid = ", ".join(sorted(_SLICE_CONFIGS.keys()))
        raise ValueError(f"Unsupported 6G slice_type '{slice_type}'. Expected one of: {valid}")
    return key


def estimate_6g_slice_metrics(
    payload_bytes: int,
    slice_type: str = "URLLC",
    snr_db: float = 20.0,
    ris_elements: int = 64,
    batch_size: int = 1,
) -> Dict[str, float]:
    """
    Computes SNR-aware 6G slice transmission metrics with optional RIS beamforming gain.

    Model:
        snr_linear = 10^(clip(snr_db, -40, 80) / 10)
        ris_gain = (1 + 0.02 * max(0, ris_elements))^2
        effective_snr = snr_linear * ris_gain
        spectral_efficiency = eta * log2(1 + effective_snr)
        throughput_bps = B * spectral_efficiency
        tx_latency_ms = (payload_bytes * 8 * batch_size / throughput_bps) * 1000
        total_latency_ms = tx_latency_ms + control_latency_ms
    """
    key = _normalize_slice_type(slice_type)
    cfg = _SLICE_CONFIGS[key]

    safe_payload = max(0, int(payload_bytes))
    safe_batch = max(1, int(batch_size))
    safe_ris = max(0, int(ris_elements))
    raw_snr = float(np.nan_to_num(float(snr_db), nan=0.0, posinf=80.0, neginf=-40.0))
    safe_snr_db = float(np.clip(raw_snr, -40.0, 80.0))

    snr_linear = float(10.0 ** (safe_snr_db / 10.0))
    ris_gain_linear = float((1.0 + 0.02 * safe_ris) ** 2)
    effective_snr_linear = snr_linear * ris_gain_linear
    effective_snr_db = float(10.0 * np.log10(max(effective_snr_linear, 1e-12)))
    ris_gain_db = float(10.0 * np.log10(max(ris_gain_linear, 1e-12)))

    spectral_efficiency = float(
        cfg["coding_efficiency"] * (np.log1p(effective_snr_linear) / np.log(2.0))
    )
    throughput_bps = max(cfg["bandwidth_hz"] * spectral_efficiency, 1e-6)
    throughput_mbps = float(throughput_bps / 1.0e6)

    total_bits = float(safe_payload) * 8.0 * float(safe_batch)
    tx_latency_ms = float((total_bits / throughput_bps) * 1000.0) if total_bits > 0.0 else 0.0
    control_latency_ms = float(cfg["control_latency_ms"])
    total_latency_ms = tx_latency_ms + control_latency_ms
    budget_ms = float(cfg["latency_budget_ms"])
    budget_met = 1.0 if total_latency_ms <= budget_ms else 0.0
    latency_margin_ms = float(budget_ms - total_latency_ms)

    # Nakagami-m channel outage probability P(SNR < snr_threshold)
    snr_thresh_linear = float(10.0 ** (cfg["snr_threshold_db"] / 10.0))
    fading_m = float(cfg["fading_m"])
    outage_arg = fading_m * (snr_thresh_linear / max(effective_snr_linear, 1e-12))
    outage_probability = float(np.clip(scipy_special.gammainc(fading_m, outage_arg), 0.0, 1.0))
    reliability = float(1.0 - outage_probability)

    # Goodput accounts for control-plane latency overhead and non-outage delivery
    if total_bits > 0.0 and total_latency_ms > 0.0:
        raw_goodput_mbps = (total_bits / (total_latency_ms / 1000.0)) / 1.0e6
        goodput_mbps = float(raw_goodput_mbps * reliability)
    else:
        goodput_mbps = 0.0

    effective_spectral_efficiency = float(spectral_efficiency * reliability)
    ris_power_mw = _RIS_ELEMENT_POWER_MW * safe_ris if key == "RIS" else 0.0
    tx_power_w = (cfg["tx_power_mw"] + ris_power_mw) / 1000.0
    energy_efficiency_bits_per_j = float((goodput_mbps * 1.0e6) / max(tx_power_w, 1e-12))

    return {
        "tx_latency_ms": tx_latency_ms,
        "control_overhead_ms": control_latency_ms,
        "total_latency_ms": total_latency_ms,
        "latency_budget_ms": budget_ms,
        "latency_margin_ms": latency_margin_ms,
        "throughput_mbps": throughput_mbps,
        "goodput_mbps": goodput_mbps,
        "outage_probability": outage_probability,
        "reliability": reliability,
        "bandwidth_hz": float(cfg["bandwidth_hz"]),
        "spectral_efficiency_bps_hz": spectral_efficiency,
        "effective_spectral_efficiency_bps_hz": effective_spectral_efficiency,
        "energy_efficiency_bits_per_j": energy_efficiency_bits_per_j,
        "effective_snr_db": effective_snr_db,
        "ris_gain_db": ris_gain_db,
        "latency_budget_met": budget_met,
    }


def estimate_energy_mj(
    flops: float,
    payload_bytes: int,
    slice_type: str = "URLLC",
    snr_db: float = 20.0,
    ris_elements: int = 64,
    local_epochs: int = 1,
    samples_per_client: int = 1,
) -> Dict[str, float]:
    """
    Estimates compute and uplink communication energy in millijoules (mJ).

    Compute energy assumes ~5 pJ/FLOP on an embedded edge processor.
    Communication energy uses P_tx_mW * tx_time_s = mJ.
    """
    key = _normalize_slice_type(slice_type)
    cfg = _SLICE_CONFIGS[key]

    raw_flops = float(np.nan_to_num(float(flops), nan=0.0, posinf=0.0, neginf=0.0))
    safe_flops = max(0.0, raw_flops)
    safe_payload = max(0, int(payload_bytes))
    safe_epochs = max(1, int(local_epochs))
    safe_samples = max(1, int(samples_per_client))
    safe_ris = max(0, int(ris_elements))

    inference_energy_mj = safe_flops * _COMPUTE_ENERGY_MJ_PER_FLOP
    # Forward + backward + optimizer update approximates ~3x forward FLOPs per training sample
    round_compute_energy_mj = inference_energy_mj * safe_samples * safe_epochs * 3.0

    slice_metrics = estimate_6g_slice_metrics(
        payload_bytes=safe_payload,
        slice_type=key,
        snr_db=snr_db,
        ris_elements=safe_ris,
        batch_size=1,
    )
    tx_time_s = slice_metrics["tx_latency_ms"] / 1000.0
    ris_power_mw = _RIS_ELEMENT_POWER_MW * safe_ris if key == "RIS" else 0.0
    tx_power_mw = cfg["tx_power_mw"] + ris_power_mw
    tx_energy_mj = float(tx_power_mw * tx_time_s)

    total_inference_and_tx_mj = float(inference_energy_mj + tx_energy_mj)
    round_energy_mj = float(round_compute_energy_mj + tx_energy_mj)
    total_bits = float(safe_payload) * 8.0
    energy_per_bit_uj = float((tx_energy_mj * 1000.0) / max(1.0, total_bits)) if safe_payload > 0 else 0.0
    tx_ee_bits_per_j = (
        float(total_bits / (tx_energy_mj * 1.0e-3))
        if (safe_payload > 0 and tx_energy_mj > 1e-15)
        else 0.0
    )
    round_ee_bits_per_j = (
        float(total_bits / (round_energy_mj * 1.0e-3))
        if (safe_payload > 0 and round_energy_mj > 1e-15)
        else 0.0
    )

    return {
        "inference_energy_mj": float(inference_energy_mj),
        "round_compute_energy_mj": float(round_compute_energy_mj),
        "tx_energy_mj": tx_energy_mj,
        "total_energy_mj": total_inference_and_tx_mj,
        "round_energy_mj": round_energy_mj,
        "energy_per_bit_uj": energy_per_bit_uj,
        "tx_energy_efficiency_bits_per_j": tx_ee_bits_per_j,
        "round_energy_efficiency_bits_per_j": round_ee_bits_per_j,
        "energy_efficiency_bits_per_j": slice_metrics["energy_efficiency_bits_per_j"],
        "goodput_mbps": slice_metrics["goodput_mbps"],
        "outage_probability": slice_metrics["outage_probability"],
        "spectral_efficiency_bps_hz": slice_metrics["spectral_efficiency_bps_hz"],
        "effective_spectral_efficiency_bps_hz": slice_metrics["effective_spectral_efficiency_bps_hz"],
        "ris_power_mw": float(ris_power_mw),
    }


class EdgeProfiler:
    """Profiles latency, FLOPs/MACs, memory, communication, and energy for edge IDS."""

    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

    def count_parameters(self) -> Dict[str, int]:
        """Counts total and trainable parameters."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}

    def measure_inference_latency(
        self,
        input_dim: int = 40,
        batch_size: int = 1,
        warmup_runs: int = 50,
        test_runs: int = 200,
    ) -> Dict[str, float]:
        """
        Measures single-inference and batch inference latency on edge hardware.
        Returns median and p95 latency in milliseconds.
        """
        self.model.eval()
        safe_batch = max(1, int(batch_size))
        dummy_input = torch.randn(safe_batch, input_dim, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            for _ in range(max(0, int(warmup_runs))):
                _ = self.model(dummy_input)

        latencies: List[float] = []
        n_runs = max(1, int(test_runs))
        with torch.no_grad():
            for _ in range(n_runs):
                start = time.perf_counter()
                _ = self.model(dummy_input)
                end = time.perf_counter()
                latencies.append((end - start) * 1000.0)

        lat_arr = np.asarray(latencies, dtype=np.float64)
        return {
            "batch_size": safe_batch,
            "latency_median_ms": float(np.median(lat_arr)),
            "latency_p95_ms": float(np.percentile(lat_arr, 95)),
            "latency_mean_ms": float(np.mean(lat_arr)),
            "latency_std_ms": float(np.std(lat_arr)),
        }

    def count_flops_and_macs(
        self,
        input_dim: Optional[int] = None,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """
        Counts exact forward-pass MACs and FLOPs via temporary PyTorch forward hooks.
        """
        resolved_dim = int(input_dim) if input_dim is not None else int(getattr(self.model, "input_dim", 40))
        safe_batch = max(1, int(batch_size))
        counts = {"macs": 0, "flops": 0}
        hooks = []

        def _linear_hook(mod: nn.Linear, inputs: tuple, output: torch.Tensor) -> None:
            out_elems = int(output.numel())
            batch_rows = out_elems // max(1, int(mod.out_features))
            macs = batch_rows * int(mod.in_features) * int(mod.out_features)
            bias_flops = out_elems if mod.bias is not None else 0
            counts["macs"] += macs
            counts["flops"] += (2 * macs) + bias_flops

        def _conv_hook(mod: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            out_elems = int(output.numel())
            kernel_vol = int(np.prod(mod.kernel_size))
            in_per_group = int(mod.in_channels) // max(1, int(mod.groups))
            macs = out_elems * in_per_group * kernel_vol
            bias_flops = out_elems if mod.bias is not None else 0
            counts["macs"] += macs
            counts["flops"] += (2 * macs) + bias_flops

        def _norm_hook(mod: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            elems = int(output.numel())
            counts["macs"] += 2 * elems
            counts["flops"] += 5 * elems

        def _simple_act_hook(mod: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            counts["flops"] += int(output.numel())

        def _smooth_act_hook(mod: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            counts["flops"] += 4 * int(output.numel())

        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(_linear_hook))
            elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
                hooks.append(module.register_forward_hook(_conv_hook))
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                hooks.append(module.register_forward_hook(_norm_hook))
            elif isinstance(module, (nn.ReLU, nn.LeakyReLU)):
                hooks.append(module.register_forward_hook(_simple_act_hook))
            elif isinstance(module, (nn.GELU, nn.SiLU)):
                hooks.append(module.register_forward_hook(_smooth_act_hook))

        was_training = self.model.training
        try:
            self.model.eval()
            dummy = torch.zeros(safe_batch, resolved_dim, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                _ = self.model(dummy)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                self.model.train()

        total_macs = int(counts["macs"])
        total_flops = int(counts["flops"])
        return {
            "macs": total_macs,
            "flops": total_flops,
            "batch_size": safe_batch,
            "macs_per_sample": float(total_macs / safe_batch),
            "flops_per_sample": float(total_flops / safe_batch),
        }

    def estimate_memory_footprint(
        self,
        input_dim: Optional[int] = None,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """
        Estimates FP32 vs INT8 model weight/buffer memory footprint and peak activation bytes.
        """
        total_params = sum(int(p.numel()) for p in self.model.parameters())
        total_buffers = sum(int(b.numel()) for b in self.model.buffers())

        fp32_weight_bytes = total_params * 4
        int8_weight_bytes = total_params * 1
        buffer_bytes_fp32 = total_buffers * 4
        buffer_bytes_int8 = total_buffers * 4

        fp32_total_bytes = fp32_weight_bytes + buffer_bytes_fp32
        int8_total_bytes = int8_weight_bytes + buffer_bytes_int8

        resolved_dim = int(input_dim) if input_dim is not None else int(getattr(self.model, "input_dim", 40))
        safe_batch = max(1, int(batch_size))
        activation_elems = safe_batch * resolved_dim
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                activation_elems += safe_batch * int(module.out_features)
        fp32_activation_bytes = activation_elems * 4
        int8_activation_bytes = activation_elems * 1

        quantization_ratio = float(fp32_total_bytes / max(1, int8_total_bytes))
        return {
            "fp32_bytes": float(fp32_total_bytes),
            "int8_bytes": float(int8_total_bytes),
            "fp32_kb": float(fp32_total_bytes / 1024.0),
            "int8_kb": float(int8_total_bytes / 1024.0),
            "fp32_mb": float(fp32_total_bytes / (1024.0 * 1024.0)),
            "int8_mb": float(int8_total_bytes / (1024.0 * 1024.0)),
            "fp32_activation_bytes": float(fp32_activation_bytes),
            "int8_activation_bytes": float(int8_activation_bytes),
            "quantization_compression_x": quantization_ratio,
        }

    @staticmethod
    def estimate_uplink_transmission_time(
        payload_bytes: int,
        link_speed_kbps: float = 1000.0,
    ) -> float:
        """
        Estimates transmission time in seconds over a constrained uplink channel.
        """
        safe_payload = max(0, int(payload_bytes))
        safe_speed = max(float(link_speed_kbps), 1e-6)
        bits = safe_payload * 8.0
        kb = bits / 1000.0
        return float(kb / safe_speed)

    @staticmethod
    def compute_bandwidth_savings(
        full_precision_bytes: int,
        compressed_bytes: int,
    ) -> Dict[str, float]:
        """Calculates compression factor and bandwidth reduction ratio."""
        safe_full = max(1, int(full_precision_bytes))
        safe_comp = max(0, int(compressed_bytes))
        factor = float(safe_full / max(1, safe_comp))
        reduction_pct = float((1.0 - (safe_comp / safe_full)) * 100.0)
        return {
            "full_precision_kb": safe_full / 1024.0,
            "compressed_kb": safe_comp / 1024.0,
            "compression_factor_x": factor,
            "bandwidth_reduction_pct": reduction_pct,
        }

    @staticmethod
    def estimate_6g_slice_metrics(
        payload_bytes: int,
        slice_type: str = "URLLC",
        snr_db: float = 20.0,
        ris_elements: int = 64,
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """Static wrapper for 6G SNR-aware slice latency and throughput estimation."""
        return estimate_6g_slice_metrics(
            payload_bytes=payload_bytes,
            slice_type=slice_type,
            snr_db=snr_db,
            ris_elements=ris_elements,
            batch_size=batch_size,
        )

    @staticmethod
    def estimate_energy_mj(
        flops: float,
        payload_bytes: int,
        slice_type: str = "URLLC",
        snr_db: float = 20.0,
        ris_elements: int = 64,
        local_epochs: int = 1,
        samples_per_client: int = 1,
    ) -> Dict[str, float]:
        """Static wrapper for compute and communication energy estimation in mJ."""
        return estimate_energy_mj(
            flops=flops,
            payload_bytes=payload_bytes,
            slice_type=slice_type,
            snr_db=snr_db,
            ris_elements=ris_elements,
            local_epochs=local_epochs,
            samples_per_client=samples_per_client,
        )

    def profile_round(
        self,
        input_dim: Optional[int] = None,
        batch_size: int = 1,
        payload_bytes: Optional[int] = None,
        slice_type: str = "URLLC",
        snr_db: float = 20.0,
        ris_elements: int = 64,
        local_epochs: int = 1,
        samples_per_client: int = 1,
        compressed_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Produces a full hardware, memory, 6G slice latency, and energy profile
        for one federated round.
        """
        params = self.count_parameters()
        flops_info = self.count_flops_and_macs(input_dim=input_dim, batch_size=batch_size)
        mem_info = self.estimate_memory_footprint(input_dim=input_dim, batch_size=batch_size)

        full_bytes = int(mem_info["fp32_bytes"])
        tx_bytes = int(payload_bytes) if payload_bytes is not None else full_bytes
        if compressed_bytes is not None:
            tx_bytes = int(compressed_bytes)

        slice_info = self.estimate_6g_slice_metrics(
            payload_bytes=tx_bytes,
            slice_type=slice_type,
            snr_db=snr_db,
            ris_elements=ris_elements,
            batch_size=1,
        )
        energy_info = self.estimate_energy_mj(
            flops=flops_info["flops_per_sample"],
            payload_bytes=tx_bytes,
            slice_type=slice_type,
            snr_db=snr_db,
            ris_elements=ris_elements,
            local_epochs=local_epochs,
            samples_per_client=samples_per_client,
        )
        bw_info = self.compute_bandwidth_savings(full_bytes, tx_bytes)

        return {
            "slice_type": _normalize_slice_type(slice_type),
            **params,
            **flops_info,
            **mem_info,
            **slice_info,
            **energy_info,
            **bw_info,
        }
