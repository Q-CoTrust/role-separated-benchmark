"""Configuration for the role-separated quantum-adoption benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


PRIMARY_METHODS = (
    "rule_based",
    "mappo",
    "eqmarl_style",
    "trust_jmarl",
    "trust_classical",
    "qcot_ait",
    "central_oracle",
)

ROLE_METHODS = (
    "trust_classical",  # 000
    "qcot_a",       # 100
    "qcot_i",       # 010
    "qcot_t",       # 001
    "qcot_ai",      # 110
    "qcot_at",      # 101
    "qcot_it",      # 011
    "qcot_ait",     # 111
)

STRESS_METHODS = (
    "rule_based",
    "mappo",
    "eqmarl_style",
    "trust_jmarl",
    "trust_classical",
    "qcot_ait",
)


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str = "qcotrust_adoption_v2"
    seeds: tuple[int, ...] = tuple(range(30))
    train_episodes: int = 120
    eval_episodes: int = 80
    horizon: int = 12
    adapters: tuple[str, ...] = (
        "global_team",
        "claim_verify",
        "public_response",
    )
    information_levels: tuple[str, ...] = ("pooled", "local")
    payoff_levels: tuple[str, ...] = ("separable", "high_order")
    communication_levels: tuple[str, ...] = ("one_bit", "restricted")
    primary_methods: tuple[str, ...] = PRIMARY_METHODS
    role_methods: tuple[str, ...] = ROLE_METHODS
    stress_methods: tuple[str, ...] = STRESS_METHODS
    unreliable_fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)
    visibility_centers: tuple[float, ...] = (0.72, 0.78, 0.84, 0.90, 0.96)

    # Tabular MAPPO-style learner.
    actor_learning_rate: float = 0.055
    critic_learning_rate: float = 0.10
    discount: float = 0.96
    ppo_clip: float = 0.20
    ppo_epochs: int = 3
    epsilon_start: float = 0.22
    epsilon_end: float = 0.02

    # Quantum measurement-policy learning and selective resource gate.
    quantum_learning_rate: float = 0.045
    gate_learning_rate: float = 0.10
    quantum_model_cost: float = 0.018
    quantum_pair_cost: float = 0.055
    certification_cost: float = 0.012
    minimum_certified_visibility: float = 0.76
    pair_generation_probability: float = 0.58
    pair_visibility_half_width: float = 0.025
    pair_memory_decay: float = 0.985
    maximum_pair_stock: int = 3
    minimum_usable_visibility: float = 0.55

    # Human--AI reliability, audit, and institutional fallback.
    beta_prior_success: float = 7.0
    beta_prior_failure: float = 2.0
    human_cost: float = 0.080
    ai_cost: float = 0.050
    low_risk_audit_probability: float = 0.30
    high_risk_audit_probability: float = 0.78
    audit_cost: float = 0.018
    verification_delay: int = 2
    compromise_probability: float = 0.050
    recovery_probability: float = 0.14
    failure_penalty_multiplier: float = 0.70
    message_cost: float = 0.14
    escalation_cost: float = 0.95
    escalation_minimum_value: float = 1.50
    escalation_success_low_risk: float = 0.90
    escalation_success_high_risk: float = 0.96
    default_unreliable_fraction: float = 0.20
    default_visibility_center: float = 0.90

    output_dir: str = "results/reference_v2"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, tuple):
                data[key] = list(value)
        return data

    def validate(self) -> None:
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if self.train_episodes <= 0 or self.eval_episodes <= 0 or self.horizon <= 0:
            raise ValueError("episode and horizon counts must be positive")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("invalid exploration schedule")
        probability_fields = (
            "discount",
            "ppo_clip",
            "minimum_certified_visibility",
            "pair_generation_probability",
            "pair_memory_decay",
            "low_risk_audit_probability",
            "high_risk_audit_probability",
            "compromise_probability",
            "recovery_probability",
            "escalation_success_low_risk",
            "escalation_success_high_risk",
            "default_unreliable_fraction",
            "default_visibility_center",
        )
        for field in probability_fields:
            value = float(getattr(self, field))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must lie in [0, 1]")
        if self.verification_delay < 0:
            raise ValueError("verification_delay cannot be negative")
        if self.escalation_minimum_value < 0.0:
            raise ValueError("escalation_minimum_value cannot be negative")
        if self.maximum_pair_stock < 1:
            raise ValueError("maximum_pair_stock must be positive")
        if set(self.role_methods) != set(ROLE_METHODS):
            raise ValueError("role ablations must use the six feasible nested configurations")
        allowed_adapters = {"global_team", "claim_verify", "public_response"}
        if not set(self.adapters).issubset(allowed_adapters):
            raise ValueError("unknown adapter")


def load_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tuple_fields = {
        "seeds",
        "adapters",
        "information_levels",
        "payoff_levels",
        "communication_levels",
        "primary_methods",
        "role_methods",
        "stress_methods",
        "unreliable_fractions",
        "visibility_centers",
    }
    for key in tuple_fields & raw.keys():
        raw[key] = tuple(raw[key])
    config = ExperimentConfig(**raw)
    config.validate()
    return config
