"""Transparent learning components used as benchmark baselines.

The classical learner is a tabular, parameter-sharing-free MAPPO
implementation: decentralized categorical actors are updated with the clipped
PPO objective and a centralized tabular value baseline.  It is intentionally
small so that all experiments can be rerun on a CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Hashable
import numpy as np

from .config import ExperimentConfig


def probability_bin(value: float) -> int:
    return int(value >= 0.66) + int(value >= 0.82)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exp = np.exp(shifted)
    return exp / float(exp.sum())


@dataclass
class ActorStep:
    local_states: tuple[Hashable, Hashable]
    global_state: Hashable
    actions: tuple[int, int]
    old_probabilities: tuple[float, float]
    reward: float


@dataclass
class TabularMAPPO:
    config: ExperimentConfig
    actor_logits: tuple[dict[Hashable, np.ndarray], dict[Hashable, np.ndarray]] = field(
        default_factory=lambda: ({}, {})
    )
    critic: dict[Hashable, float] = field(default_factory=dict)

    def _logits(self, agent: int, state: Hashable) -> np.ndarray:
        table = self.actor_logits[agent]
        if state not in table:
            table[state] = np.zeros(2, dtype=float)
        return table[state]

    def act(
        self,
        states: tuple[Hashable, Hashable],
        rng: np.random.Generator,
        training: bool,
    ) -> tuple[tuple[int, int], tuple[float, float]]:
        actions: list[int] = []
        probabilities: list[float] = []
        for agent, state in enumerate(states):
            probs = softmax(self._logits(agent, state))
            if training:
                action = int(rng.choice(2, p=probs))
            else:
                best = np.flatnonzero(np.isclose(probs, probs.max(), atol=1e-12))
                action = int(best[int(rng.integers(0, len(best)))])
            actions.append(action)
            probabilities.append(float(probs[action]))
        return (actions[0], actions[1]), (probabilities[0], probabilities[1])

    def update(self, trajectory: list[ActorStep]) -> None:
        if not trajectory:
            return
        returns = np.empty(len(trajectory), dtype=float)
        running = 0.0
        for index in range(len(trajectory) - 1, -1, -1):
            running = trajectory[index].reward + self.config.discount * running
            returns[index] = running

        advantages = np.empty_like(returns)
        for index, step in enumerate(trajectory):
            value = float(self.critic.get(step.global_state, 0.0))
            advantages[index] = returns[index] - value
            self.critic[step.global_state] = value + self.config.critic_learning_rate * (
                returns[index] - value
            )
        scale = float(np.std(advantages))
        if scale > 1e-8:
            advantages = (advantages - float(np.mean(advantages))) / (scale + 1e-8)

        for _ in range(self.config.ppo_epochs):
            for step, advantage in zip(trajectory, advantages):
                for agent in (0, 1):
                    logits = self._logits(agent, step.local_states[agent])
                    probs = softmax(logits)
                    action = step.actions[agent]
                    old_probability = max(step.old_probabilities[agent], 1e-8)
                    ratio = float(probs[action] / old_probability)
                    active = (
                        advantage >= 0.0 and ratio <= 1.0 + self.config.ppo_clip
                    ) or (
                        advantage < 0.0 and ratio >= 1.0 - self.config.ppo_clip
                    )
                    if not active:
                        continue
                    score = -probs
                    score[action] += 1.0
                    logits += (
                        self.config.actor_learning_rate
                        * float(advantage)
                        * ratio
                        * score
                    )
                    np.clip(logits, -8.0, 8.0, out=logits)


@dataclass
class QuantumCorrelationPolicy:
    """Four-angle product or entangled measurement policy.

    This baseline learns measurement angles by stochastic gradient ascent on
    the exact expected XOR-game reward.  It is not claimed as a new QMARL
    algorithm; it is an inspectable implementation of an established quantum
    correlation policy class.
    """

    entangled: bool
    learning_rate: float
    alpha: np.ndarray = field(
        default_factory=lambda: np.array([0.08, 1.42], dtype=float)
    )
    beta: np.ndarray = field(
        default_factory=lambda: np.array([0.70, -0.66], dtype=float)
    )

    def correlation(self, x: int, y: int, visibility: float) -> float:
        if self.entangled:
            return float(visibility * math.cos(self.alpha[x] - self.beta[y]))
        return float(math.cos(self.alpha[x]) * math.cos(self.beta[y]))

    def expected_win(self, x: int, y: int, target: int, visibility: float) -> float:
        sign = 1.0 if target == 0 else -1.0
        return 0.5 * (1.0 + sign * self.correlation(x, y, visibility))

    def sample(
        self,
        x: int,
        y: int,
        visibility: float,
        uniform: float,
    ) -> tuple[int, int]:
        correlation = max(-1.0, min(1.0, self.correlation(x, y, visibility)))
        p_same_each = (1.0 + correlation) / 4.0
        p_diff_each = (1.0 - correlation) / 4.0
        probabilities = (p_same_each, p_diff_each, p_diff_each, p_same_each)
        outcomes = ((0, 0), (0, 1), (1, 0), (1, 1))
        cumulative = 0.0
        u = min(max(float(uniform), 0.0), math.nextafter(1.0, 0.0))
        for outcome, probability in zip(outcomes, probabilities):
            cumulative += probability
            if u < cumulative:
                return outcome
        return outcomes[-1]

    def update(self, x: int, y: int, target: int, visibility: float) -> None:
        sign = 1.0 if target == 0 else -1.0
        if self.entangled:
            delta = self.alpha[x] - self.beta[y]
            grad_alpha = -0.5 * sign * visibility * math.sin(delta)
            grad_beta = 0.5 * sign * visibility * math.sin(delta)
        else:
            grad_alpha = -0.5 * sign * math.sin(self.alpha[x]) * math.cos(self.beta[y])
            grad_beta = -0.5 * sign * math.cos(self.alpha[x]) * math.sin(self.beta[y])
        self.alpha[x] += self.learning_rate * grad_alpha
        self.beta[y] += self.learning_rate * grad_beta
        self.alpha[:] = np.mod(self.alpha + math.pi, 2.0 * math.pi) - math.pi
        self.beta[:] = np.mod(self.beta + math.pi, 2.0 * math.pi) - math.pi


@dataclass
class ContextualGate:
    n_actions: int
    learning_rate: float
    q: dict[Hashable, np.ndarray] = field(default_factory=dict)

    def values(self, state: Hashable) -> np.ndarray:
        if state not in self.q:
            self.q[state] = np.zeros(self.n_actions, dtype=float)
        return self.q[state]

    def choose(
        self,
        state: Hashable,
        epsilon: float,
        rng: np.random.Generator,
    ) -> int:
        values = self.values(state)
        if rng.random() < epsilon:
            return int(rng.integers(0, self.n_actions))
        best = np.flatnonzero(np.isclose(values, values.max(), atol=1e-12))
        return int(best[int(rng.integers(0, len(best)))])

    def update(self, state: Hashable, action: int, reward: float) -> None:
        values = self.values(state)
        values[action] += self.learning_rate * (float(reward) - values[action])


@dataclass
class TrustTracker:
    config: ExperimentConfig
    alpha: np.ndarray = field(init=False)
    beta: np.ndarray = field(init=False)
    pending: list[tuple[int, int, int, bool]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.alpha = np.full((2, 2), self.config.beta_prior_success, dtype=float)
        self.beta = np.full((2, 2), self.config.beta_prior_failure, dtype=float)

    @property
    def mean(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> np.ndarray:
        total = self.alpha + self.beta
        return self.alpha * self.beta / (total * total * (total + 1.0))

    def process(self, step: int) -> None:
        retained: list[tuple[int, int, int, bool]] = []
        for due, site, worker, correct in self.pending:
            if due <= step:
                if correct:
                    self.alpha[site, worker] += 1.0
                else:
                    self.beta[site, worker] += 1.0
            else:
                retained.append((due, site, worker, correct))
        self.pending = retained

    def schedule(self, step: int, site: int, worker: int, correct: bool) -> None:
        self.pending.append(
            (step + self.config.verification_delay, site, worker, bool(correct))
        )


def epsilon_at(config: ExperimentConfig, episode: int) -> float:
    if config.train_episodes <= 1:
        return config.epsilon_end
    fraction = min(1.0, max(0.0, episode / (config.train_episodes - 1)))
    return config.epsilon_start + fraction * (
        config.epsilon_end - config.epsilon_start
    )


def method_roles(method: str) -> tuple[int, int, int]:
    mapping = {
        "trust_classical": (0, 0, 0),
        "trust_jmarl": (0, 0, 0),
        "qcot_a": (1, 0, 0),
        "qcot_i": (0, 1, 0),
        "qcot_t": (0, 0, 1),
        "qcot_ai": (1, 1, 0),
        "qcot_at": (1, 0, 1),
        "qcot_it": (0, 1, 1),
        "qcot_ait": (1, 1, 1),
    }
    return mapping.get(method, (0, 0, 0))
