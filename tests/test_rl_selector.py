import numpy as np

from fl_ids.defense.base import BaseAggregator
from fl_ids.defense.rl_selector import DQNPolicy, RLAdaptiveAggregator


class _MeanAggregator(BaseAggregator):
    def __init__(self) -> None:
        super().__init__(name="mean")

    def aggregate(
        self,
        client_updates,
        global_weights,
        client_sample_counts=None,
        server_root_grad=None,
        server_root_data=None,
    ):
        values = list(client_updates.values())
        weights = {
            key: np.mean([update[key] for update in values], axis=0)
            for key in global_weights
        }
        return weights, {"accepted_clients": list(client_updates)}


def test_dqn_policy_replays_and_optimizes_transitions():
    policy = DQNPolicy(
        ["mean", "mean_copy"],
        seed=7,
        batch_size=2,
        replay_capacity=8,
    )
    state = np.zeros(policy.state_dim, dtype=np.float32)
    next_state = np.ones(policy.state_dim, dtype=np.float32)
    policy.remember(state, 0, 0.1, next_state, False)
    policy.remember(next_state, 1, -0.1, state, True)

    assert policy.optimize() is not None
    action, _, _ = policy.act(state)
    assert action in (0, 1)


def test_rl_aggregator_tracks_action_and_previous_action_state():
    actions = ("mean", "mean_copy")
    policy = DQNPolicy(actions, seed=11)
    candidates = {name: _MeanAggregator() for name in actions}
    aggregator = RLAdaptiveAggregator(
        policy=policy,
        candidates=candidates,
        expected_client_count=2,
        max_rounds=2,
        epsilon=1.0,
    )
    global_weights = {"weight": np.array([1.0, -1.0], dtype=np.float32)}
    updates = {
        0: {"weight": np.array([1.1, -0.9], dtype=np.float32)},
        1: {"weight": np.array([0.9, -1.1], dtype=np.float32)},
    }

    _, meta = aggregator.aggregate(updates, global_weights, round_idx=1)
    first_action = meta["rl_policy"]["action_index"]
    _, second_meta = aggregator.aggregate(updates, global_weights, round_idx=2)

    assert second_meta["rl_policy"]["selected_aggregator"] in actions
    assert len(aggregator.step_records) == 2
    assert len(aggregator.step_records[0]["state"]) == policy.state_dim
    assert aggregator.step_records[1]["state"][-2:] == [
        1.0 if first_action == index else 0.0 for index in range(2)
    ]
