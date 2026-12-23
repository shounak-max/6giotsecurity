"""
Federated Server representation.
Manages global model state, server-side root gradient evaluation,
robust aggregation, and global test set evaluation (Macro-F1, ASR).
"""

from typing import Any, Dict, List, Optional, Tuple
import importlib
import inspect
import time
import numpy as np
import torch
import torch.nn as nn

from fl_ids.defense.base import BaseAggregator
from fl_ids.federation.registry import create_model
from fl_ids.utils.metrics import compute_ids_metrics, compute_backdoor_asr


def _resolve_metrics_fn(name: str):
    """Lazily resolves optional evaluation metric functions from fl_ids.utils.metrics."""
    mod = importlib.import_module("fl_ids.utils.metrics")
    return getattr(mod, name, None)


class FederatedServer:
    """Central aggregating server for federated intrusion detection."""

    def __init__(
        self,
        input_dim: int = 40,
        num_classes: int = 10,
        aggregator: Optional[BaseAggregator] = None,
        X_root: Optional[np.ndarray] = None,
        y_root: Optional[np.ndarray] = None,
        device: str = "cpu",
        model_type: str = "mlp",
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.aggregator = aggregator
        self.X_root = X_root
        self.y_root = y_root
        self.device = torch.device(device)
        self.model_type = model_type
        self.model_kwargs = dict(model_kwargs or {})

        self.global_model = create_model(
            model_type=model_type,
            input_dim=input_dim,
            num_classes=num_classes,
            **self.model_kwargs,
        ).to(self.device)
        self.global_weights = self.global_model.get_weights_dict()
        self.last_meta: Dict[str, Any] = {}
        self._eval_model: Optional[nn.Module] = None

    def _eval_weights_forward(
        self,
        weights_dict: Dict[str, np.ndarray],
        X_probe: np.ndarray,
    ) -> np.ndarray:
        """Mutation-free forward pass on a cached eval model for functional probing."""
        if len(X_probe) == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)
        if self._eval_model is None:
            self._eval_model = create_model(
                model_type=self.model_type,
                input_dim=self.input_dim,
                num_classes=self.num_classes,
                **self.model_kwargs,
            ).to(self.device)
        self._eval_model.set_weights_dict(weights_dict)
        self._eval_model.eval()
        with torch.no_grad():
            tensor_x = torch.as_tensor(X_probe, dtype=torch.float32, device=self.device)
            logits = self._eval_model(tensor_x)
            return logits.detach().cpu().numpy()

    def compute_root_gradients(self) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[int, np.ndarray]]]:
        """
        Computes clean reference gradient and class-conditional sub-gradients on the disjoint server root set.
        """
        if self.X_root is None or self.y_root is None or len(self.X_root) == 0:
            return None, None

        self.global_model.eval()
        tensor_x = torch.tensor(self.X_root, dtype=torch.float32).to(self.device)
        tensor_y = torch.tensor(self.y_root, dtype=torch.long).to(self.device)

        # 1. Overall root gradient
        self.global_model.zero_grad()
        logits = self.global_model(tensor_x)
        loss = nn.CrossEntropyLoss()(logits, tensor_y)
        loss.backward()

        root_grad = {}
        for name, param in self.global_model.named_parameters():
            if param.grad is not None:
                # Delta direction is negative gradient step: Delta = -lr * grad
                root_grad[name] = -param.grad.detach().cpu().numpy().copy()
            else:
                root_grad[name] = np.zeros_like(param.detach().cpu().numpy())

        # 2. Class-conditional sub-gradients
        class_conditional_grads = {}
        classes = np.unique(self.y_root)
        for c in classes:
            c_mask = (tensor_y == c)
            if torch.sum(c_mask) == 0:
                continue
            self.global_model.zero_grad()
            c_logits = self.global_model(tensor_x[c_mask])
            c_loss = nn.CrossEntropyLoss()(c_logits, tensor_y[c_mask])
            c_loss.backward()

            c_grads_flat = []
            for name, param in self.global_model.named_parameters():
                if param.grad is not None:
                    c_grads_flat.append(-param.grad.detach().cpu().numpy().flatten())
            if c_grads_flat:
                class_conditional_grads[int(c)] = np.concatenate(c_grads_flat)

        return root_grad, class_conditional_grads

    def aggregate_round(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        client_sample_counts: Optional[Dict[int, int]] = None,
        round_idx: Optional[int] = None,
        rare_class_ids: Optional[List[int]] = None,
        atypical_client_ids: Optional[List[int]] = None,
        scheduled_client_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Runs the configured robust aggregator on client updates."""
        # Most legacy aggregators accept root arguments even when they ignore
        # them. An explicit opt-out prevents needless root-gradient work and,
        # crucially, avoids implying that an aggregator used a signal for which
        # it has no defined semantics.
        uses_root_signals = bool(
            getattr(self.aggregator, "uses_root_signals", True)
        )
        if uses_root_signals:
            root_grad, class_grads = self.compute_root_gradients()
        else:
            root_grad, class_grads = None, None

        if self.aggregator is not None and round_idx is not None and hasattr(self.aggregator, "update_round"):
            self.aggregator.update_round(int(round_idx))

        # Check if aggregator supports class-conditional gradients or round_idx
        kwargs: Dict[str, Any] = {
            "client_updates": client_updates,
            "global_weights": self.global_weights,
            "client_sample_counts": client_sample_counts,
        }
        if hasattr(self.aggregator, "aggregate"):
            sig = inspect.signature(self.aggregator.aggregate)
            if uses_root_signals and "server_root_grad" in sig.parameters:
                kwargs["server_root_grad"] = root_grad
            if uses_root_signals and "server_root_data" in sig.parameters:
                kwargs["server_root_data"] = (
                    (self.X_root, self.y_root) if self.X_root is not None else None
                )
            if "class_conditional_grads" in sig.parameters:
                kwargs["class_conditional_grads"] = class_grads
            if "rare_class_ids" in sig.parameters:
                kwargs["rare_class_ids"] = rare_class_ids
            if "atypical_client_ids" in sig.parameters and atypical_client_ids is not None:
                kwargs["atypical_client_ids"] = atypical_client_ids
            if "round_idx" in sig.parameters and round_idx is not None:
                kwargs["round_idx"] = int(round_idx)
            if "forward_fn" in sig.parameters:
                kwargs["forward_fn"] = self._eval_weights_forward
            if "server_model" in sig.parameters:
                kwargs["server_model"] = self.global_model
            if "model_type" in sig.parameters:
                kwargs["model_type"] = self.model_type
            if "model_kwargs" in sig.parameters:
                kwargs["model_kwargs"] = self.model_kwargs
            if "num_classes" in sig.parameters:
                kwargs["num_classes"] = self.num_classes

            aggregation_cpu_start_ns = time.process_time_ns()
            aggregation_wall_start_ns = time.perf_counter_ns()
            new_weights, meta = self.aggregator.aggregate(**kwargs)
            aggregation_cpu_time_ns = max(
                0, time.process_time_ns() - aggregation_cpu_start_ns
            )
            aggregation_wall_time_ns = max(
                0, time.perf_counter_ns() - aggregation_wall_start_ns
            )
        else:
            new_weights = self.global_weights
            meta = {}
            aggregation_cpu_time_ns = 0
            aggregation_wall_time_ns = 0

        if round_idx is not None and isinstance(meta, dict):
            meta.setdefault("round_idx", int(round_idx))
        if isinstance(meta, dict):
            scheduled = (
                sorted(set(int(cid) for cid in scheduled_client_ids))
                if scheduled_client_ids is not None
                else sorted(set(int(cid) for cid in client_updates))
            )
            available = sorted(set(int(cid) for cid in client_updates))
            unavailable = sorted(set(scheduled) - set(available))
            meta["availability"] = {
                "scheduled_client_ids": scheduled,
                "available_client_ids": available,
                "unavailable_client_ids": unavailable,
                "scheduled_count": len(scheduled),
                "available_count": len(available),
                "unavailable_count": len(unavailable),
                "availability_ratio": (
                    float(len(available) / len(scheduled)) if scheduled else 0.0
                ),
            }
            meta["aggregation_process_cpu_time_ns"] = int(aggregation_cpu_time_ns)
            meta["aggregation_wall_time_ns"] = int(aggregation_wall_time_ns)
            # Keep the existing seconds fields for downstream consumers, while
            # explicitly preserving process CPU and elapsed wall-clock semantics.
            meta["aggregation_cpu_time_sec"] = float(
                aggregation_cpu_time_ns / 1_000_000_000.0
            )
            meta["aggregation_wall_time_sec"] = float(
                aggregation_wall_time_ns / 1_000_000_000.0
            )
            cr_sac_meta = meta.get("cr_sac")
            if isinstance(cr_sac_meta, dict):
                cr_sac_meta.update({
                    "accepted_client_ids": list(meta.get("accepted_clients", [])),
                    "rejected_client_ids": list(meta.get("rejected_clients", [])),
                    "flagged_client_ids": list(meta.get("flagged_clients", [])),
                    "availability": dict(meta["availability"]),
                    "aggregation_process_cpu_time_ns": int(aggregation_cpu_time_ns),
                    "aggregation_wall_time_ns": int(aggregation_wall_time_ns),
                })
            facs_meta = meta.get("facs_fl")
            if isinstance(facs_meta, dict):
                facs_meta.update({
                    "accepted_client_ids": list(meta.get("accepted_clients", [])),
                    "rejected_client_ids": list(meta.get("rejected_clients", [])),
                    "flagged_client_ids": list(meta.get("flagged_clients", [])),
                    "availability": dict(meta["availability"]),
                    "aggregation_process_cpu_time_ns": int(aggregation_cpu_time_ns),
                    "aggregation_wall_time_ns": int(aggregation_wall_time_ns),
                })

        self.global_weights = new_weights
        self.global_model.set_weights_dict(new_weights)
        self.last_meta = meta if isinstance(meta, dict) else {}
        return meta

    def estimate_model_flops(self) -> int:
        """Estimates single-sample forward FLOPs for the active global model."""
        linear_flops = sum(
            2 * int(m.in_features) * int(m.out_features)
            for m in self.global_model.modules()
            if isinstance(m, nn.Linear)
        )
        if linear_flops > 0:
            return linear_flops
        return 2 * sum(int(p.numel()) for p in self.global_model.parameters())

    def get_model_payload_bytes(self) -> int:
        """Returns floating-point payload size in bytes for one model snapshot."""
        return sum(
            int(v.nbytes)
            for v in self.global_weights.values()
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating)
        )

    def compute_sample_gradient(
        self,
        X_sample: np.ndarray,
        y_sample: np.ndarray,
    ) -> np.ndarray:
        """Computes flattened negative gradient on a sample batch for privacy leakage probing."""
        if len(X_sample) == 0:
            return np.zeros(0, dtype=np.float32)
        self.global_model.eval()
        tensor_x = torch.as_tensor(X_sample, dtype=torch.float32, device=self.device)
        tensor_y = torch.as_tensor(y_sample, dtype=torch.long, device=self.device)
        self.global_model.zero_grad()
        logits = self.global_model(tensor_x)
        loss = nn.CrossEntropyLoss()(logits, tensor_y)
        loss.backward()
        grads = []
        for k, param in self.global_model.named_parameters():
            if param.grad is not None:
                grads.append(-param.grad.detach().cpu().numpy().flatten())
            else:
                grads.append(np.zeros(param.numel(), dtype=np.float32))
        self.global_model.zero_grad()
        return np.concatenate(grads) if grads else np.zeros(0, dtype=np.float32)

    def compute_sample_losses(
        self,
        X_samples: np.ndarray,
        y_samples: np.ndarray,
    ) -> np.ndarray:
        """Computes per-sample cross-entropy losses without updating model weights."""
        if len(X_samples) == 0:
            return np.zeros(0, dtype=np.float32)
        self.global_model.eval()
        with torch.no_grad():
            tensor_x = torch.as_tensor(X_samples, dtype=torch.float32, device=self.device)
            tensor_y = torch.as_tensor(y_samples, dtype=torch.long, device=self.device)
            logits = self.global_model(tensor_x)
            losses = nn.CrossEntropyLoss(reduction="none")(logits, tensor_y).cpu().numpy()
        return losses

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        rare_class_ids: Optional[List[int]] = None,
        X_triggered: Optional[np.ndarray] = None,
        target_class: int = 0,
        include_extended_metrics: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates global model on clean test data and triggered backdoor test data."""
        self.global_model.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X_test).float().to(self.device)
            logits = self.global_model(tensor_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            del tensor_x, logits

        metrics: Dict[str, Any] = compute_ids_metrics(
            y_true=y_test,
            y_pred=preds,
            rare_class_ids=rare_class_ids,
        )

        if X_triggered is not None:
            with torch.no_grad():
                trig_x = torch.from_numpy(X_triggered).float().to(self.device)
                trig_logits = self.global_model(trig_x)
                trig_preds = torch.argmax(trig_logits, dim=-1).cpu().numpy()
                del trig_x, trig_logits
            metrics["backdoor_asr"] = compute_backdoor_asr(
                trig_preds, target_class=target_class, y_true=y_test
            )
        else:
            trig_preds = None

        if include_extended_metrics:
            cal_fn = _resolve_metrics_fn("compute_calibration_metrics")
            if callable(cal_fn):
                cal_metrics = cal_fn(y_test, probs)
                if isinstance(cal_metrics, dict):
                    metrics["calibration"] = cal_metrics
                    for k, v in cal_metrics.items():
                        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                            metrics.setdefault(k, float(v))

            ext_fn = _resolve_metrics_fn("compute_extended_classification_metrics")
            if callable(ext_fn):
                ext_metrics = ext_fn(
                    y_test,
                    preds,
                    y_prob=probs,
                    rare_class_ids=rare_class_ids,
                    benign_class_id=0,
                )
                if isinstance(ext_metrics, dict):
                    metrics["extended_metrics"] = ext_metrics
                    for k, v in ext_metrics.items():
                        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                            metrics.setdefault(k, float(v))

            research_fn = _resolve_metrics_fn("compute_all_research_metrics")
            if callable(research_fn):
                sig = inspect.signature(research_fn)
                candidate_args: Dict[str, Any] = {
                    "y_true": y_test,
                    "y_pred": preds,
                    "y_prob": probs,
                    "probs": probs,
                    "rare_class_ids": rare_class_ids,
                    "benign_class_id": 0,
                    "y_triggered_pred": trig_preds,
                    "target_class": target_class,
                }
                missing_required = [
                    p_name
                    for p_name, p in sig.parameters.items()
                    if p.default is inspect.Parameter.empty
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    and p_name not in candidate_args
                ]
                if not missing_required:
                    filtered_args = {
                        k: v for k, v in candidate_args.items() if k in sig.parameters
                    }
                    research_metrics = research_fn(**filtered_args)
                    if isinstance(research_metrics, dict):
                        metrics["research_metrics"] = research_metrics
                        for k, v in research_metrics.items():
                            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                                metrics.setdefault(k, float(v))

        return metrics
