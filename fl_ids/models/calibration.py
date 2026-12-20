"""
Post-Hoc Probability Calibration via Temperature Scaling for Edge IDS Models.
"""

from typing import Dict, Union
import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn

from fl_ids.utils.metrics import compute_calibration_metrics


class TemperatureScaler(nn.Module):
    """
    Post-hoc logit temperature scaling (Guo et al., 2017):
        calibrated_logits = logits / T,  T > 0.

    Optimizes log(T) with bounded scalar Brent minimization on validation NLL,
    exploiting strict convexity in inverse temperature 1/T for deterministic CPU fit.
    """

    def __init__(
        self,
        initial_temperature: float = 1.0,
        min_temperature: float = 1.0e-2,
        max_temperature: float = 100.0,
    ):
        super().__init__()
        if min_temperature <= 0.0 or max_temperature <= min_temperature:
            raise ValueError(
                f"Invalid temperature bounds: [{min_temperature}, {max_temperature}]"
            )
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)

        clipped_init = float(np.clip(initial_temperature, self.min_temperature, self.max_temperature))
        self.log_temperature = nn.Parameter(
            torch.tensor(np.log(clipped_init), dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        """Returns current positive scalar temperature T."""
        val = float(torch.exp(self.log_temperature).detach().cpu().item())
        return float(np.clip(val, self.min_temperature, self.max_temperature))

    def _clamped_temperature_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t_tensor = torch.exp(self.log_temperature.to(device=device, dtype=dtype))
        return torch.clamp(t_tensor, min=self.min_temperature, max=self.max_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Divides logits by learned positive temperature."""
        temp = self._clamped_temperature_tensor(logits.device, logits.dtype)
        return logits / temp

    @staticmethod
    def _to_2d_logits_np(logits: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        if isinstance(logits, torch.Tensor):
            arr = logits.detach().cpu().numpy().astype(np.float64)
        else:
            arr = np.asarray(logits, dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=-50.0)
        if arr.ndim == 1:
            return np.stack([np.zeros_like(arr), arr], axis=1)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected 1D or 2D (N, C>=2) logits, got shape {arr.shape}")
        return arr

    @staticmethod
    def _stable_softmax_and_nll(logits_2d: np.ndarray, labels: np.ndarray, log_t: float) -> tuple[np.ndarray, float]:
        inv_t = float(np.exp(-log_t))
        scaled = logits_2d * inv_t
        max_s = np.max(scaled, axis=1, keepdims=True)
        shifted = scaled - max_s
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        probs = exp_s / np.maximum(sum_exp, 1e-12)
        log_sum_exp = max_s[:, 0] + np.log(np.maximum(sum_exp[:, 0], 1e-12))
        nll = float(np.mean(log_sum_exp - scaled[np.arange(len(labels)), labels]))
        return probs, nll

    def predict_proba(self, logits: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Computes calibrated class probabilities as a numpy float64 array."""
        logits_2d = self._to_2d_logits_np(logits)
        scaled = logits_2d / self.temperature
        max_s = np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled - max_s)
        return exp_s / np.maximum(np.sum(exp_s, axis=1, keepdims=True), 1e-12)

    def fit(
        self,
        logits: Union[torch.Tensor, np.ndarray],
        labels: Union[torch.Tensor, np.ndarray],
    ) -> Dict[str, float]:
        """
        Fits optimal scalar temperature on validation logits and integer labels.
        Returns calibration summary before and after scaling.
        """
        if isinstance(labels, torch.Tensor):
            y_arr = labels.detach().cpu().numpy().astype(np.int64).ravel()
        else:
            y_arr = np.asarray(labels, dtype=np.int64).ravel()

        if len(y_arr) == 0:
            t_cur = self.temperature
            return {
                "temperature": t_cur,
                "nll_before": 0.0,
                "nll_after": 0.0,
                "ece_before": 0.0,
                "ece_after": 0.0,
            }

        logits_2d = self._to_2d_logits_np(logits)
        if logits_2d.shape[0] != len(y_arr):
            raise ValueError(
                f"Logits and labels sample count mismatch: {logits_2d.shape[0]} vs {len(y_arr)}"
            )
        num_classes = logits_2d.shape[1]
        if np.any((y_arr < 0) | (y_arr >= num_classes)):
            raise ValueError(f"Labels must lie in [0, {num_classes - 1}]")

        init_log_t = float(np.log(self.temperature))
        probs_before, nll_before = self._stable_softmax_and_nll(logits_2d, y_arr, init_log_t)
        ece_before = compute_calibration_metrics(y_arr, probs_before)["ece"]

        low_bound = float(np.log(self.min_temperature))
        high_bound = float(np.log(self.max_temperature))

        def _objective(log_t: float) -> float:
            _, loss = self._stable_softmax_and_nll(logits_2d, y_arr, log_t)
            return loss

        res = minimize_scalar(
            _objective,
            bounds=(low_bound, high_bound),
            method="bounded",
            options={"xatol": 1e-6, "maxiter": 200},
        )
        best_log_t = float(np.clip(res.x, low_bound, high_bound))
        _, nll_cand = self._stable_softmax_and_nll(logits_2d, y_arr, best_log_t)
        if nll_cand > nll_before:
            best_log_t = init_log_t

        with torch.no_grad():
            self.log_temperature.fill_(best_log_t)

        probs_after, nll_after = self._stable_softmax_and_nll(logits_2d, y_arr, best_log_t)
        ece_after = compute_calibration_metrics(y_arr, probs_after)["ece"]

        return {
            "temperature": self.temperature,
            "nll_before": float(nll_before),
            "nll_after": float(nll_after),
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
        }
