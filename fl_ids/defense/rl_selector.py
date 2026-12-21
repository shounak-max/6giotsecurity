"""Deep-Q policy for choosing among stateless federated aggregators."""

from collections import deque
import copy
import inspect
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from fl_ids.defense.base import BaseAggregator


STATE_FEATURE_COUNT = 10


class _QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_count: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_count),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


class DQNPolicy:
    """Small Double-DQN policy with an in-memory replay buffer."""

    def __init__(
        self,
        action_names: Sequence[str],
        seed: int,
        state_dim: Optional[int] = None,
        hidden_dim: int = 64,
        gamma: float = 0.95,
        learning_rate: float = 1e-3,
        replay_capacity: int = 2048,
        batch_size: int = 32,
        target_update_interval: int = 25,
    ) -> None:
        if not action_names or len(set(action_names)) != len(action_names):
            raise ValueError("action_names must be non-empty and unique")
        if (
            (state_dim is not None and state_dim <= 0)
            or hidden_dim <= 0
            or replay_capacity <= 0
            or batch_size <= 0
        ):
            raise ValueError("DQN dimensions and replay settings must be positive")
        if not 0.0 <= gamma <= 1.0 or learning_rate <= 0.0:
            raise ValueError("gamma must be in [0, 1] and learning_rate must be positive")
        if target_update_interval <= 0:
            raise ValueError("target_update_interval must be positive")

        self.action_names = tuple(str(name) for name in action_names)
        self.state_dim = int(state_dim or (STATE_FEATURE_COUNT + len(self.action_names)))
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_interval = int(target_update_interval)
        self.rng = np.random.RandomState(seed)
        self.replay: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=int(replay_capacity)
        )
        self.optimization_steps = 0
        self.training_cpu_seconds = 0.0
        self.last_loss: Optional[float] = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.online = _QNetwork(self.state_dim, len(self.action_names), hidden_dim)
        self.target = copy.deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)

    def act(self, state: np.ndarray, epsilon: float = 0.0) -> Tuple[int, int, int]:
        observation = np.asarray(state, dtype=np.float32)
        if observation.shape != (self.state_dim,) or not np.all(np.isfinite(observation)):
            raise ValueError(f"state must be a finite vector of shape ({self.state_dim},)")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")

        cpu_start = time.process_time_ns()
        wall_start = time.perf_counter_ns()
        if self.rng.random_sample() < epsilon:
            action = int(self.rng.randint(len(self.action_names)))
        else:
            self.online.eval()
            with torch.no_grad():
                tensor = torch.as_tensor(observation[None, :], dtype=torch.float32)
                action = int(self.online(tensor).argmax(dim=1).item())
        return (
            action,
            max(0, time.process_time_ns() - cpu_start),
            max(0, time.perf_counter_ns() - wall_start),
        )

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        current = np.asarray(state, dtype=np.float32)
        following = np.asarray(next_state, dtype=np.float32)
        if current.shape != (self.state_dim,) or following.shape != (self.state_dim,):
            raise ValueError("transition state dimensions do not match the policy")
        if not np.all(np.isfinite(current)) or not np.all(np.isfinite(following)):
            raise ValueError("transition states must be finite")
        if action < 0 or action >= len(self.action_names):
            raise ValueError("action index is outside the configured action set")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self.replay.append((current.copy(), int(action), float(reward), following.copy(), bool(done)))

    def optimize(self) -> Optional[float]:
        if len(self.replay) < self.batch_size:
            return None

        indices = self.rng.choice(len(self.replay), size=self.batch_size, replace=False)
        batch = [self.replay[int(i)] for i in indices]
        states = torch.as_tensor(np.stack([x[0] for x in batch]), dtype=torch.float32)
        actions = torch.as_tensor([x[1] for x in batch], dtype=torch.long).unsqueeze(1)
        rewards = torch.as_tensor([x[2] for x in batch], dtype=torch.float32).unsqueeze(1)
        next_states = torch.as_tensor(np.stack([x[3] for x in batch]), dtype=torch.float32)
        dones = torch.as_tensor([x[4] for x in batch], dtype=torch.float32).unsqueeze(1)

        cpu_start = time.process_time()
        self.online.train()
        current_q = self.online(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions)
            target_q = rewards + self.gamma * (1.0 - dones) * next_q

        loss = nn.functional.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.optimization_steps += 1
        if self.optimization_steps % self.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        self.last_loss = float(loss.detach().item())
        self.training_cpu_seconds += max(0.0, time.process_time() - cpu_start)
        return self.last_loss


class RLAdaptiveAggregator(BaseAggregator):
    """Select a stateless BaseAggregator from update geometry each FL round."""

    def __init__(
        self,
        policy: DQNPolicy,
        candidates: Dict[str, BaseAggregator],
        expected_client_count: int,
        max_rounds: int,
        epsilon: float = 0.0,
    ) -> None:
        super().__init__(name="DQN Adaptive Aggregator Selector")
        if tuple(candidates) != policy.action_names:
            raise ValueError("candidate order must exactly match the policy action order")
        if expected_client_count <= 0 or max_rounds <= 0:
            raise ValueError("expected_client_count and max_rounds must be positive")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not all(isinstance(item, BaseAggregator) for item in candidates.values()):
            raise TypeError("all candidates must implement BaseAggregator")

        self.policy = policy
        self.candidates = dict(candidates)
        self.expected_client_count = int(expected_client_count)
        self.max_rounds = int(max_rounds)
        self.epsilon = float(epsilon)
        self.round_idx = 0
        self.previous_action: Optional[int] = None
        self.step_records: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        self.round_idx = 0
        self.previous_action = None
        self.step_records.clear()

    def update_round(self, round_idx: int) -> None:
        self.round_idx = int(round_idx)

    @staticmethod
    def _flatten_float_values(values: Dict[str, np.ndarray]) -> np.ndarray:
        parts = [
            np.asarray(value, dtype=np.float64).reshape(-1)
            for value in values.values()
            if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating)
        ]
        if not parts:
            return np.empty(0, dtype=np.float64)
        flattened = np.concatenate(parts)
        if not np.all(np.isfinite(flattened)):
            raise ValueError("aggregator observation contains non-finite model values")
        return flattened

    @staticmethod
    def _cosine(left: np.ndarray, right: np.ndarray) -> float:
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom <= 1e-15:
            return 0.0
        return float(np.clip(np.dot(left, right) / denom, -1.0, 1.0))

    def _state(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        server_root_grad: Optional[Dict[str, np.ndarray]],
    ) -> np.ndarray:
        global_flat = self._flatten_float_values(global_weights)
        global_norm = float(np.linalg.norm(global_flat))
        deltas = []
        for update in client_updates.values():
            parts = []
            for key, global_value in global_weights.items():
                if key not in update or not np.issubdtype(np.asarray(global_value).dtype, np.floating):
                    continue
                parts.append(
                    (np.asarray(update[key], dtype=np.float64) - np.asarray(global_value, dtype=np.float64)).reshape(-1)
                )
            flat = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
            if not np.all(np.isfinite(flat)):
                raise ValueError("client update contains non-finite values")
            deltas.append(flat)

        norms = np.asarray([np.linalg.norm(delta) for delta in deltas], dtype=np.float64)
        norm_median = float(np.median(norms)) if len(norms) else 0.0
        norm_mad = float(np.median(np.abs(norms - norm_median))) if len(norms) else 0.0
        norm_ratio = norm_median / max(global_norm, 1e-12)
        norm_spread = float(np.max(norms) / max(norm_median, 1e-12)) if len(norms) else 0.0

        pairwise = [
            self._cosine(deltas[i], deltas[j])
            for i in range(len(deltas))
            for j in range(i + 1, len(deltas))
        ]
        root_parts = []
        if server_root_grad is not None:
            root_parts = [
                np.asarray(server_root_grad[key], dtype=np.float64).reshape(-1)
                for key, value in global_weights.items()
                if key in server_root_grad
                and np.issubdtype(np.asarray(value).dtype, np.floating)
            ]
        root_flat = np.concatenate(root_parts) if root_parts else np.empty(0, dtype=np.float64)
        if not np.all(np.isfinite(root_flat)):
            raise ValueError("root gradient contains non-finite values")
        root_scores = [
            self._cosine(delta, root_flat)
            for delta in deltas
            if root_flat.size and delta.size == root_flat.size
        ]

        features = [
            float(np.clip(np.log10(max(norm_ratio, 1e-12)) / 6.0, -1.0, 1.0)),
            float(np.clip(norm_mad / max(norm_median, 1e-12), 0.0, 1.0)),
            float(np.clip(norm_spread / 10.0, 0.0, 1.0)),
            float(np.mean(pairwise)) if pairwise else 0.0,
            float(np.min(pairwise)) if pairwise else 0.0,
            float(np.clip(np.std(pairwise), 0.0, 1.0)) if pairwise else 0.0,
            float(np.mean(root_scores)) if root_scores else 0.0,
            float(np.min(root_scores)) if root_scores else 0.0,
            float(np.clip(len(client_updates) / self.expected_client_count, 0.0, 1.0)),
            float(np.clip(self.round_idx / self.max_rounds, 0.0, 1.0)),
        ]
        previous = np.zeros(len(self.policy.action_names), dtype=np.float32)
        if self.previous_action is not None:
            previous[self.previous_action] = 1.0
        state = np.concatenate([np.asarray(features, dtype=np.float32), previous])
        if state.shape != (self.policy.state_dim,) or not np.all(np.isfinite(state)):
            raise ValueError("constructed RL state has an invalid shape or value")
        return state

    def aggregate(
        self,
        client_updates: Dict[int, Dict[str, np.ndarray]],
        global_weights: Dict[str, np.ndarray],
        client_sample_counts: Optional[Dict[int, int]] = None,
        server_root_grad: Optional[Dict[str, np.ndarray]] = None,
        server_root_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        class_conditional_grads: Optional[Dict[int, np.ndarray]] = None,
        rare_class_ids: Optional[List[int]] = None,
        atypical_client_ids: Optional[List[int]] = None,
        round_idx: Optional[int] = None,
        forward_fn: Optional[Any] = None,
        server_model: Optional[nn.Module] = None,
        model_type: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        num_classes: Optional[int] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if round_idx is not None:
            self.update_round(int(round_idx))
        state = self._state(client_updates, global_weights, server_root_grad)
        action, policy_cpu_ns, policy_wall_ns = self.policy.act(state, self.epsilon)
        action_name = self.policy.action_names[action]
        delegate = self.candidates[action_name]
        if hasattr(delegate, "update_round"):
            delegate.update_round(self.round_idx)

        candidate_kwargs: Dict[str, Any] = {
            "client_updates": client_updates,
            "global_weights": global_weights,
            "client_sample_counts": client_sample_counts,
            "server_root_grad": server_root_grad,
            "server_root_data": server_root_data,
            "class_conditional_grads": class_conditional_grads,
            "rare_class_ids": rare_class_ids,
            "atypical_client_ids": atypical_client_ids,
            "round_idx": self.round_idx,
            "forward_fn": forward_fn,
            "server_model": server_model,
            "model_type": model_type,
            "model_kwargs": model_kwargs,
            "num_classes": num_classes,
        }
        signature = inspect.signature(delegate.aggregate)
        delegate_kwargs = {
            key: value
            for key, value in candidate_kwargs.items()
            if key in signature.parameters
        }

        cpu_start = time.process_time_ns()
        wall_start = time.perf_counter_ns()
        new_weights, metadata = delegate.aggregate(**delegate_kwargs)
        delegate_cpu_ns = max(0, time.process_time_ns() - cpu_start)
        delegate_wall_ns = max(0, time.perf_counter_ns() - wall_start)
        metadata = dict(metadata or {})
        metadata["rl_policy"] = {
            "selected_aggregator": action_name,
            "action_index": int(action),
            "policy_inference_cpu_time_ns": int(policy_cpu_ns),
            "policy_inference_wall_time_ns": int(policy_wall_ns),
            "delegate_cpu_time_ns": int(delegate_cpu_ns),
            "delegate_wall_time_ns": int(delegate_wall_ns),
        }
        self.step_records.append(
            {
                "state": state.tolist(),
                "action_index": int(action),
                "selected_aggregator": action_name,
                "policy_inference_cpu_time_ns": int(policy_cpu_ns),
                "policy_inference_wall_time_ns": int(policy_wall_ns),
                "delegate_cpu_time_ns": int(delegate_cpu_ns),
                "delegate_wall_time_ns": int(delegate_wall_ns),
            }
        )
        self.previous_action = int(action)
        return new_weights, metadata
