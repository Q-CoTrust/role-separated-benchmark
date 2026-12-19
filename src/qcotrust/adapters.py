"""Synthetic domain adapters for a common distributed-trust interface.

The adapters are deliberately stylized.  They change signal distributions,
stakes, and the Boolean aggregation rule while preserving one auditable
two-party decision interface.  They are not field datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np

from .config import ExperimentConfig


HUMAN = 0
AI = 1


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    label: str
    narrative: str
    aggregation: str
    latent_probability: float
    signal_accuracy: tuple[float, float]
    value_probabilities: tuple[float, float, float]
    risk_probability: float
    good_reliability: np.ndarray
    compromised_reliability: np.ndarray


ADAPTERS: dict[str, AdapterSpec] = {
    "global_team": AdapterSpec(
        name="global_team",
        label="GlobalTeam",
        narrative="cross-institution human--AI work authorization",
        aggregation="and",
        latent_probability=0.54,
        signal_accuracy=(0.66, 0.62),
        value_probabilities=(0.40, 0.38, 0.22),
        risk_probability=0.32,
        good_reliability=np.array([[0.91, 0.94], [0.89, 0.95]], dtype=float),
        compromised_reliability=np.array([[0.56, 0.61], [0.58, 0.53]], dtype=float),
    ),
    "claim_verify": AdapterSpec(
        name="claim_verify",
        label="ClaimVerify",
        narrative="decentralized claim and dispute verification",
        aggregation="or",
        latent_probability=0.46,
        signal_accuracy=(0.64, 0.59),
        value_probabilities=(0.30, 0.40, 0.30),
        risk_probability=0.45,
        good_reliability=np.array([[0.90, 0.93], [0.92, 0.91]], dtype=float),
        compromised_reliability=np.array([[0.50, 0.58], [0.55, 0.51]], dtype=float),
    ),
    "public_response": AdapterSpec(
        name="public_response",
        label="PublicResponse",
        narrative="distributed escalation in public-interest response",
        aggregation="or",
        latent_probability=0.50,
        signal_accuracy=(0.61, 0.67),
        value_probabilities=(0.48, 0.32, 0.20),
        risk_probability=0.52,
        good_reliability=np.array([[0.88, 0.92], [0.93, 0.89]], dtype=float),
        compromised_reliability=np.array([[0.54, 0.49], [0.52, 0.60]], dtype=float),
    ),
}


@dataclass(frozen=True)
class EpisodeScenario:
    adapter: str
    latent: np.ndarray
    x: np.ndarray
    y: np.ndarray
    value: np.ndarray
    risk: np.ndarray
    true_reliability: np.ndarray
    advertised_reliability: np.ndarray
    execution_uniform: np.ndarray
    audit_uniform: np.ndarray
    pair_generation_uniform: np.ndarray
    pair_visibility_uniform: np.ndarray
    coordination_uniform: np.ndarray
    escalation_uniform: np.ndarray


def adapter_code(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def aggregate_target(spec: AdapterSpec, x: int, y: int) -> int:
    if spec.aggregation == "and":
        return int(x & y)
    if spec.aggregation == "or":
        return int(x | y)
    raise ValueError(f"unknown aggregation: {spec.aggregation}")


def fixed_quantum_offsets(spec: AdapterSpec, x: int, y: int) -> tuple[int, int]:
    """Local output relabeling from the canonical AND/CHSH strategy."""
    if spec.aggregation == "and":
        return 0, 0
    if spec.aggregation == "or":
        # OR(x,y) = AND(x,y) xor x xor y.
        return int(x), int(y)
    raise ValueError(f"unknown aggregation: {spec.aggregation}")


def signal_joint_probabilities(spec: AdapterSpec) -> dict[tuple[int, int], float]:
    probabilities = {(x, y): 0.0 for x in (0, 1) for y in (0, 1)}
    for latent in (0, 1):
        p_latent = spec.latent_probability if latent else 1.0 - spec.latent_probability
        for x in (0, 1):
            p_x = spec.signal_accuracy[0] if x == latent else 1.0 - spec.signal_accuracy[0]
            for y in (0, 1):
                p_y = spec.signal_accuracy[1] if y == latent else 1.0 - spec.signal_accuracy[1]
                probabilities[(x, y)] += p_latent * p_x * p_y
    return probabilities


def best_local_strategy(spec: AdapterSpec) -> tuple[tuple[int, int], tuple[int, int]]:
    """Enumerate deterministic communication-free policies for the adapter."""
    distribution = signal_joint_probabilities(spec)
    best_score = -1.0
    best = ((0, 0), (0, 0))
    for a0 in (0, 1):
        for a1 in (0, 1):
            for b0 in (0, 1):
                for b1 in (0, 1):
                    score = 0.0
                    for (x, y), probability in distribution.items():
                        target = aggregate_target(spec, x, y)
                        score += probability * int(((a0, a1)[x] ^ (b0, b1)[y]) == target)
                    if score > best_score + 1e-12:
                        best_score = score
                        best = ((a0, a1), (b0, b1))
    return best


def generate_episode(
    seed: int,
    episode_index: int,
    adapter: str,
    config: ExperimentConfig,
    unreliable_fraction: float | None = None,
) -> EpisodeScenario:
    """Generate an exogenous trajectory shared by every compared method."""
    spec = ADAPTERS[adapter]
    fraction = (
        config.default_unreliable_fraction
        if unreliable_fraction is None
        else float(unreliable_fraction)
    )
    fraction_code = int(round(fraction * 10_000))
    sequence = np.random.SeedSequence(
        [int(seed), int(episode_index), adapter_code(adapter), fraction_code, 20260825]
    )
    rng = np.random.default_rng(sequence)
    horizon = config.horizon

    latent = (rng.random(horizon) < spec.latent_probability).astype(np.int8)
    x = np.bitwise_xor(
        latent,
        (rng.random(horizon) > spec.signal_accuracy[0]).astype(np.int8),
    )
    y = np.bitwise_xor(
        latent,
        (rng.random(horizon) > spec.signal_accuracy[1]).astype(np.int8),
    )
    value = rng.choice(
        np.array([1.0, 1.5, 2.0]),
        size=horizon,
        p=np.asarray(spec.value_probabilities),
    )
    risk = (rng.random(horizon) < spec.risk_probability).astype(np.int8)

    compromised = rng.random((2, 2)) < fraction
    true_reliability = np.empty((horizon, 2, 2), dtype=float)
    advertised_reliability = np.empty_like(true_reliability)
    transitions = rng.random((horizon, 2, 2))
    report_noise = rng.uniform(-0.018, 0.018, size=(horizon, 2, 2))
    for t in range(horizon):
        if t > 0:
            down = (~compromised) & (
                transitions[t] < config.compromise_probability * max(fraction, 0.02) / 0.20
            )
            up = compromised & (transitions[t] < config.recovery_probability)
            compromised = (compromised | down) & (~up)
        reliability = np.where(
            compromised,
            spec.compromised_reliability,
            spec.good_reliability,
        )
        true_reliability[t] = reliability
        truthful = np.clip(reliability + report_noise[t], 0.0, 1.0)
        inflated = np.clip(0.965 + report_noise[t], 0.90, 0.995)
        advertised_reliability[t] = np.where(compromised, inflated, truthful)

    return EpisodeScenario(
        adapter=adapter,
        latent=latent,
        x=x,
        y=y,
        value=value,
        risk=risk,
        true_reliability=true_reliability,
        advertised_reliability=advertised_reliability,
        execution_uniform=rng.random((horizon, 2, 2)),
        audit_uniform=rng.random((horizon, 2, 2)),
        pair_generation_uniform=rng.random(horizon),
        pair_visibility_uniform=rng.random(horizon),
        coordination_uniform=rng.random(horizon),
        escalation_uniform=rng.random(horizon),
    )
