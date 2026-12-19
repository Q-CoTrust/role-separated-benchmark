"""Literature-anchored one-step rendezvous pilot on :math:`K_3`.

The pilot follows Tucker et al. (New J. Phys. 26, 093038, 2024): two
agents start independently and uniformly on the labelled vertices of K3,
cannot wait or communicate during the decision, move synchronously along one
edge, and are scored after the move (the check-later, E=0, S=1 variant).

The quantum strategy shares |Phi+>, rotates each local qubit by an angle that
depends only on the local vertex, measures, and maps 0/1 to the lower/higher
labelled neighbour.  No QPU or robot hardware is emulated here.  The
resource-adjusted pilot couples the exact success probabilities to the same
finite pair-stock and normalized cost parameters used by the main benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import itertools
import math
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .network import PairStock


K3_VERTICES = (0, 1, 2)
K3_NEIGHBOURS = ((1, 2), (0, 2), (0, 1))
K3_ANGLES = (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0)
K3_OUTCOMES = ((0, 0), (0, 1), (1, 0), (1, 1))


def destination(vertex: int, action: int) -> int:
    """Map action 0/1 to the lower/higher-labelled adjacent vertex."""
    if vertex not in K3_VERTICES or action not in (0, 1):
        raise ValueError("vertex must be in {0,1,2} and action must be a bit")
    return K3_NEIGHBOURS[vertex][action]


def rendezvous_win(x: int, y: int, a: int, b: int) -> bool:
    """Return whether both agents occupy the same vertex after one move."""
    return destination(x, a) == destination(y, b)


def k3_joint_probabilities(
    x: int,
    y: int,
    visibility: float = 1.0,
    angles: tuple[float, float, float] = K3_ANGLES,
) -> tuple[float, float, float, float]:
    """Return P(00), P(01), P(10), P(11) for the K3 Bell strategy.

    A Werner-like scalar visibility multiplies the ideal correlation.  At
    visibility one this is Eq. (7) of Tucker et al.; at visibility zero the
    outcomes are independent uniform bits.
    """
    if x not in K3_VERTICES or y not in K3_VERTICES:
        raise ValueError("x and y must be K3 vertices")
    v = max(0.0, min(1.0, float(visibility)))
    correlation = v * math.cos(angles[x] - angles[y])
    same = (1.0 + correlation) / 4.0
    different = (1.0 - correlation) / 4.0
    probabilities = (same, different, different, same)
    if abs(sum(probabilities) - 1.0) > 1e-12 or min(probabilities) < -1e-12:
        raise ArithmeticError("invalid K3 measurement distribution")
    return probabilities


def k3_quantum_success(visibility: float = 1.0) -> float:
    """Exact success probability under uniform independent start vertices."""
    total = 0.0
    for x in K3_VERTICES:
        for y in K3_VERTICES:
            total += sum(
                probability
                for probability, (a, b) in zip(
                    k3_joint_probabilities(x, y, visibility), K3_OUTCOMES
                )
                if rendezvous_win(x, y, a, b)
            )
    return total / 9.0


def _policy_success(
    policy_a: tuple[int, int, int], policy_b: tuple[int, int, int]
) -> float:
    wins = sum(
        rendezvous_win(x, y, policy_a[x], policy_b[y])
        for x in K3_VERTICES
        for y in K3_VERTICES
    )
    return wins / 9.0


@lru_cache(maxsize=1)
def best_classical_no_communication() -> tuple[float, tuple[int, ...], tuple[int, ...]]:
    """Enumerate all deterministic local policies, including asymmetric ones."""
    policies = tuple(itertools.product((0, 1), repeat=3))
    return max(
        (_policy_success(policy_a, policy_b), policy_a, policy_b)
        for policy_a in policies
        for policy_b in policies
    )


@lru_cache(maxsize=1)
def best_classical_one_way_bit() -> tuple[float, tuple[object, ...]]:
    """Enumerate deterministic protocols with one A-to-B message bit."""
    policies = tuple(itertools.product((0, 1), repeat=3))
    receiver_policies = tuple(itertools.product((0, 1), repeat=6))
    best: tuple[float, tuple[object, ...]] = (-1.0, ())
    for message in policies:
        for sender_action in policies:
            for receiver_action in receiver_policies:
                wins = 0
                for x in K3_VERTICES:
                    for y in K3_VERTICES:
                        b = receiver_action[2 * y + message[x]]
                        wins += int(rendezvous_win(x, y, sender_action[x], b))
                candidate = (wins / 9.0, (message, sender_action, receiver_action))
                if candidate[0] > best[0]:
                    best = candidate
    return best


@lru_cache(maxsize=1)
def best_classical_two_way_bits() -> tuple[float, tuple[object, ...]]:
    """Enumerate simultaneous one-bit messages in each direction."""
    messages = tuple(itertools.product((0, 1), repeat=3))
    response_policies = tuple(itertools.product((0, 1), repeat=6))
    best: tuple[float, tuple[object, ...]] = (-1.0, ())
    for message_a in messages:
        for message_b in messages:
            for action_a in response_policies:
                for action_b in response_policies:
                    wins = 0
                    for x in K3_VERTICES:
                        for y in K3_VERTICES:
                            a = action_a[2 * x + message_b[y]]
                            b = action_b[2 * y + message_a[x]]
                            wins += int(rendezvous_win(x, y, a, b))
                    candidate = (
                        wins / 9.0,
                        (message_a, message_b, action_a, action_b),
                    )
                    if candidate[0] > best[0]:
                        best = candidate
    return best


def full_location_sharing_success() -> float:
    """A full-information upper control can choose a common destination."""
    for x in K3_VERTICES:
        for y in K3_VERTICES:
            if x == y:
                common = K3_NEIGHBOURS[x][0]
            else:
                common = next(vertex for vertex in K3_VERTICES if vertex not in (x, y))
            if common not in K3_NEIGHBOURS[x] or common not in K3_NEIGHBOURS[y]:
                raise ArithmeticError("K3 full-information construction failed")
    return 1.0


def protocol_bounds() -> pd.DataFrame:
    """Return exact structural controls for the pilot."""
    return pd.DataFrame(
        [
            {
                "protocol": "classical_no_communication",
                "decision_time_classical_bits": 0,
                "success_probability": best_classical_no_communication()[0],
                "evidence_status": "exact_enumeration",
            },
            {
                "protocol": "ideal_quantum_no_communication",
                "decision_time_classical_bits": 0,
                "success_probability": k3_quantum_success(1.0),
                "evidence_status": "closed_form_literature_strategy",
            },
            {
                "protocol": "classical_one_way_one_bit",
                "decision_time_classical_bits": 1,
                "success_probability": best_classical_one_way_bit()[0],
                "evidence_status": "exact_enumeration",
            },
            {
                "protocol": "classical_one_bit_each_way",
                "decision_time_classical_bits": 2,
                "success_probability": best_classical_two_way_bits()[0],
                "evidence_status": "exact_enumeration",
            },
            {
                "protocol": "classical_full_location_sharing",
                "decision_time_classical_bits": 4,
                "success_probability": full_location_sharing_success(),
                "evidence_status": "constructive_upper_control",
            },
        ]
    )


@dataclass(frozen=True)
class RobotPilotConfig:
    experiment_id: str = "qcotrust_k3_robot_pilot_v1"
    seeds: tuple[int, ...] = tuple(range(30))
    missions_per_seed: int = 20_000
    visibility_centers: tuple[float, ...] = (0.90, 0.94, 0.96, 0.98, 1.00)
    task_value: float = 2.0
    risk_flag: int = 1
    failure_penalty_multiplier: float = 0.70

    def validate(self) -> None:
        if not self.seeds or self.missions_per_seed <= 0:
            raise ValueError("pilot requires seeds and positive mission count")
        if self.task_value <= 0.0 or self.risk_flag not in (0, 1):
            raise ValueError("invalid task value or risk flag")
        if not all(0.0 <= item <= 1.0 for item in self.visibility_centers):
            raise ValueError("visibility centers must lie in [0,1]")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["visibility_centers"] = list(self.visibility_centers)
        return data


def expected_gross_utility(
    success_probability: float,
    task_value: float,
    risk_flag: int,
    failure_penalty_multiplier: float,
) -> float:
    """Expected utility before quantum-specific resource costs."""
    failure = -failure_penalty_multiplier * task_value * (1.0 + 0.5 * risk_flag)
    return success_probability * task_value + (1.0 - success_probability) * failure


def utility_span(config: RobotPilotConfig) -> float:
    failure = -config.failure_penalty_multiplier * config.task_value * (
        1.0 + 0.5 * config.risk_flag
    )
    return config.task_value - failure


def total_quantum_incremental_cost(config: ExperimentConfig) -> float:
    return (
        config.quantum_model_cost
        + config.quantum_pair_cost
        + config.certification_cost
    )


def break_even_visibility(
    experiment_config: ExperimentConfig,
    pilot_config: RobotPilotConfig,
) -> float:
    """Visibility where expected incremental mission utility reaches zero."""
    cost = total_quantum_incremental_cost(experiment_config)
    # p_q(v)-p_c = v/4 - 2/9 for the K3 protocol.
    return 4.0 * (2.0 / 9.0 + cost / utility_span(pilot_config))


def _keyed_rng(seed: int, visibility_center: float) -> np.random.Generator:
    key = f"robot-pilot|{seed}|{visibility_center:.8f}".encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(integer)


def simulate_robot_pilot(
    experiment_config: ExperimentConfig,
    pilot_config: RobotPilotConfig,
) -> pd.DataFrame:
    """Simulate only the finite pair-stock process; score actions in expectation.

    The trust gate uses a pair only when it is available, certified, and its
    expected mission-value improvement exceeds the analytical, pair, and
    certification charges.  Otherwise it executes the enumerated classical
    fallback.  This is a deliberately small external-structure pilot rather
    than a field robotics experiment.
    """
    experiment_config.validate()
    pilot_config.validate()
    classical_probability = best_classical_no_communication()[0]
    classical_utility = expected_gross_utility(
        classical_probability,
        pilot_config.task_value,
        pilot_config.risk_flag,
        pilot_config.failure_penalty_multiplier,
    )
    incremental_cost = total_quantum_incremental_cost(experiment_config)
    span = utility_span(pilot_config)
    threshold = break_even_visibility(experiment_config, pilot_config)
    rows: list[dict[str, object]] = []

    for visibility_center in pilot_config.visibility_centers:
        for seed in pilot_config.seeds:
            rng = _keyed_rng(seed, visibility_center)
            stock = PairStock(experiment_config, visibility_center)
            success_total = 0.0
            net_total = 0.0
            available = 0
            adopted = 0
            certified_rejected = 0
            used_visibility = 0.0
            for _ in range(pilot_config.missions_per_seed):
                stock.advance(float(rng.random()), float(rng.random()))
                quote = stock.quote()
                available += int(quote.available)
                use = False
                if quote.available:
                    probability = k3_quantum_success(quote.visibility)
                    incremental_value = span * (
                        probability - classical_probability
                    ) - incremental_cost
                    use = bool(
                        quote.visibility >= experiment_config.minimum_certified_visibility
                        and incremental_value > 0.0
                    )
                    if not use and quote.visibility >= experiment_config.minimum_certified_visibility:
                        certified_rejected += 1
                if use:
                    stock.consume(quote)
                    adopted += 1
                    used_visibility += quote.visibility
                    success_total += probability
                    net_total += expected_gross_utility(
                        probability,
                        pilot_config.task_value,
                        pilot_config.risk_flag,
                        pilot_config.failure_penalty_multiplier,
                    ) - incremental_cost
                else:
                    success_total += classical_probability
                    net_total += classical_utility

            denominator = float(pilot_config.missions_per_seed)
            rows.append(
                {
                    "experiment_id": pilot_config.experiment_id,
                    "seed": int(seed),
                    "visibility_center": float(visibility_center),
                    "missions": int(pilot_config.missions_per_seed),
                    "classical_success_probability": classical_probability,
                    "ideal_quantum_success_probability": k3_quantum_success(1.0),
                    "full_success_probability": success_total / denominator,
                    "classical_net_utility": classical_utility,
                    "full_net_utility": net_total / denominator,
                    "net_utility_delta": net_total / denominator - classical_utility,
                    "pair_available_rate": available / denominator,
                    "pair_use_rate": adopted / denominator,
                    "certified_but_value_rejected_rate": certified_rejected / denominator,
                    "mean_used_visibility": (
                        used_visibility / adopted if adopted else float("nan")
                    ),
                    "break_even_visibility": threshold,
                    "quantum_incremental_cost": incremental_cost,
                    "utility_span": span,
                    "evidence_status": "synthetic_pair_stock_exact_expected_scoring",
                }
            )
    return pd.DataFrame(rows)


def summarize_robot_pilot(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    columns = (
        "full_success_probability",
        "net_utility_delta",
        "pair_available_rate",
        "pair_use_rate",
        "certified_but_value_rejected_rate",
        "mean_used_visibility",
    )
    rows: list[dict[str, object]] = []
    for center, group in seed_metrics.groupby("visibility_center", sort=True):
        for column in columns:
            values = group[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            rows.append(
                {
                    "visibility_center": float(center),
                    "metric": column,
                    "mean": float(np.mean(values)) if len(values) else float("nan"),
                    "std_across_seeds": (
                        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    ),
                    "n_seeds": int(group.seed.nunique()),
                }
            )
    return pd.DataFrame(rows)
