"""Tabular Q-learning controller and reward model from notebook 05."""

from __future__ import annotations

import numpy as np

ACTION_NAMES = (
    "keep_current", "update_coefficients", "adjust_slope_intercept",
    "update_local_region", "change_fitting_strategy", "pattern_specific_model", "delay_learning",
)
ACTION_EFFECT = np.array([0.00, 0.30, 0.15, 0.50, 0.35, 0.55, 0.00])
ACTION_COST = np.array([0.00, 0.50, 0.30, 0.50, 0.70, 0.80, 0.10])
N_STATES = 162


def compute_reward(action: int, state: int, lambda_cost: float = 0.1, mu_unnecessary: float = 0.5,
                   err_scale_lookup: tuple[float, ...] = (0.2, 0.6, 1.0)) -> float:
    """Notebook 05 reward: estimated loss reduction less action and unnecessary costs."""
    drift = (int(state) // 9) % 2
    error_level = int(state) % 3
    reduction = ACTION_EFFECT[action] * drift * err_scale_lookup[error_level]
    cost = ACTION_COST[action]
    unnecessary = int(cost > 0 and reduction < 0.05)
    return float(reduction - lambda_cost * cost - mu_unnecessary * unnecessary)


class QLearningController:
    """Tabular Q learner using the 162-state encoding and seven DAR actions."""

    def __init__(self, n_states: int = N_STATES, n_actions: int = len(ACTION_NAMES),
                 alpha: float = 0.1, gamma: float = 0.9, seed: int = 42):
        self.q_table = np.zeros((n_states, n_actions), dtype=float)
        self.alpha = alpha
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: int, epsilon: float = 0.0) -> int:
        if not 0 <= state < self.q_table.shape[0]:
            raise ValueError(f"state must be in [0, {self.q_table.shape[0]})")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.q_table.shape[1]))
        return int(np.argmax(self.q_table[state]))

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        target = reward + self.gamma * float(np.max(self.q_table[next_state]))
        self.q_table[state, action] += self.alpha * (target - self.q_table[state, action])

    def fit(self, state_sequences, episodes: int = 10, epsilon_start: float = 1.0,
            epsilon_end: float = 0.05, reward_fn=compute_reward) -> list[float]:
        """Train over per-series state sequences using linear epsilon decay."""
        history = []
        for episode in range(episodes):
            epsilon = epsilon_start - (epsilon_start - epsilon_end) * episode / max(1, episodes - 1)
            rewards = []
            for states in state_sequences:
                seq = np.asarray(states, dtype=int)
                for t, state in enumerate(seq):
                    action = self.select_action(int(state), epsilon)
                    reward = reward_fn(action, int(state))
                    next_state = int(seq[t + 1]) if t + 1 < len(seq) else int(state)
                    self.update(int(state), action, reward, next_state)
                    rewards.append(reward)
            history.append(float(np.mean(rewards)) if rewards else 0.0)
        return history
