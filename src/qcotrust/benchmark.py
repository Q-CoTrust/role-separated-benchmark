"""Core dynamic distributed-trust benchmark and method execution."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Hashable
import numpy as np

from .adapters import (
    ADAPTERS,
    AI,
    HUMAN,
    EpisodeScenario,
    aggregate_target,
    best_local_strategy,
    fixed_quantum_offsets,
    generate_episode,
)
from .config import ExperimentConfig
from .network import PairStock
from .policies import (
    ActorStep,
    ContextualGate,
    QuantumCorrelationPolicy,
    TabularMAPPO,
    TrustTracker,
    epsilon_at,
    method_roles,
    probability_bin,
)
from .quantum import sample_joint_bits


@dataclass
class MethodBundle:
    actor: TabularMAPPO
    quantum: QuantumCorrelationPolicy | None
    gate: ContextualGate | None


def method_code(method: str) -> int:
    return int.from_bytes(hashlib.sha256(method.encode("utf-8")).digest()[:4], "little")


def build_bundle(method: str, config: ExperimentConfig) -> MethodBundle:
    roles = method_roles(method)
    if method == "eqmarl_style":
        quantum = QuantumCorrelationPolicy(True, config.quantum_learning_rate)
    elif roles[0]:
        # Role A is an entangled correlation model evaluated analytically or
        # in simulation. Role I separately determines whether deployment must
        # consume a provisioned physical pair.
        quantum = QuantumCorrelationPolicy(True, config.quantum_learning_rate)
    else:
        quantum = None
    gate = ContextualGate(3, config.gate_learning_rate) if roles[2] else None
    return MethodBundle(TabularMAPPO(config), quantum, gate)


def _actor_states(
    x: int,
    y: int,
    value: float,
    risk: int,
    information: str,
    communication: str,
    payoff: str,
    trust_mean: np.ndarray,
) -> tuple[tuple[Hashable, Hashable], Hashable]:
    value_bin = int(value >= 1.5) + int(value >= 2.0)
    trust_a = probability_bin(float(np.max(trust_mean[0])))
    trust_b = probability_bin(float(np.max(trust_mean[1])))
    other_for_a = y if information == "pooled" else -1
    other_for_b = x if information == "pooled" or communication == "one_bit" else -1
    state_a = (x, other_for_a, value_bin, risk, payoff, trust_a)
    state_b = (y, other_for_b, value_bin, risk, payoff, trust_b)
    global_state = (
        x,
        y,
        value_bin,
        risk,
        payoff,
        information,
        communication,
        trust_a,
        trust_b,
    )
    return (state_a, state_b), global_state


def _coordination_success(
    payoff: str,
    target: int,
    x: int,
    y: int,
    a: int,
    b: int,
) -> bool:
    if payoff == "high_order":
        return (int(a) ^ int(b)) == int(target)
    if payoff == "separable":
        return int(a) == int(x) and int(b) == int(y)
    raise ValueError(f"unknown payoff: {payoff}")


def _rule_actions(
    scenario: EpisodeScenario,
    t: int,
    information: str,
    communication: str,
    payoff: str,
) -> tuple[int, int]:
    spec = ADAPTERS[scenario.adapter]
    x, y = int(scenario.x[t]), int(scenario.y[t])
    if payoff == "separable":
        return x, y
    target = aggregate_target(spec, x, y)
    if information == "pooled" or communication == "one_bit":
        return 0, target
    policy_a, policy_b = best_local_strategy(spec)
    return int(policy_a[x]), int(policy_b[y])


def _choose_worker(
    reliability: np.ndarray,
    value: float,
    config: ExperimentConfig,
) -> int:
    costs = (config.human_cost, config.ai_cost)
    scores = [value * float(reliability[worker]) - costs[worker] for worker in (HUMAN, AI)]
    return int(np.argmax(scores))


def _worker_execute(
    intended: int,
    reliability: float,
    uniform: float,
) -> tuple[int, bool]:
    correct = bool(uniform < reliability)
    return (int(intended) if correct else 1 - int(intended)), correct


def _gate_state(
    information: str,
    payoff: str,
    communication: str,
    value: float,
    risk: int,
    visibility: float,
    stock: int,
    trust_variance: np.ndarray,
) -> Hashable:
    return (
        int(information == "local"),
        int(payoff == "high_order"),
        int(communication == "restricted"),
        int(value >= 1.5),
        int(risk),
        probability_bin(visibility),
        min(2, int(stock)),
        int(float(np.mean(trust_variance)) >= 0.018),
    )


def run_episode(
    scenario: EpisodeScenario,
    method: str,
    information: str,
    payoff: str,
    communication: str,
    bundle: MethodBundle,
    config: ExperimentConfig,
    policy_rng: np.random.Generator,
    training: bool,
    episode_index: int,
    visibility_center: float,
) -> dict[str, float]:
    """Run one trajectory; all returned metrics are per task."""
    if information not in {"pooled", "local"}:
        raise ValueError("invalid information condition")
    if payoff not in {"separable", "high_order"}:
        raise ValueError("invalid payoff condition")
    if communication not in {"one_bit", "restricted"}:
        raise ValueError("invalid communication condition")

    spec = ADAPTERS[scenario.adapter]
    roles = method_roles(method)
    uses_trust = method in {
        "trust_classical",
        "trust_jmarl",
        "qcot_a",
        "qcot_i",
        "qcot_t",
        "qcot_ai",
        "qcot_at",
        "qcot_it",
        "qcot_ait",
    }
    tracker = TrustTracker(config)
    stock = PairStock(config, visibility_center)
    epsilon = epsilon_at(config, episode_index) if training else 0.0
    trajectory: list[ActorStep] = []

    totals = {
        "net_utility": 0.0,
        "gross_utility": 0.0,
        "verified_value": 0.0,
        "success": 0.0,
        "coordination_success": 0.0,
        "resource_cost": 0.0,
        "message": 0.0,
        "quantum_model": 0.0,
        "entanglement": 0.0,
        "certification": 0.0,
        "escalation": 0.0,
        "fallback": 0.0,
        "certification_rejection": 0.0,
        "audit": 0.0,
        "trust_error": 0.0,
        "trust_count": 0.0,
        "used_visibility": 0.0,
    }

    for t in range(config.horizon):
        tracker.process(t)
        stock.advance(
            float(scenario.pair_generation_uniform[t]),
            float(scenario.pair_visibility_uniform[t]),
        )
        quote = stock.quote()
        x, y = int(scenario.x[t]), int(scenario.y[t])
        value = float(scenario.value[t])
        risk = int(scenario.risk[t])
        target = aggregate_target(spec, x, y)

        if uses_trust:
            selection_reliability = tracker.mean
        elif method == "central_oracle":
            selection_reliability = scenario.true_reliability[t]
        else:
            selection_reliability = scenario.advertised_reliability[t]

        actor_states, global_state = _actor_states(
            x,
            y,
            value,
            risk,
            information,
            communication,
            payoff,
            selection_reliability,
        )
        if method in {"rule_based", "central_oracle", "trust_classical"} or method.startswith("qcot_"):
            classical_actions = _rule_actions(
                scenario, t, information, communication, payoff
            )
            old_probabilities = (1.0, 1.0)
        else:
            classical_actions, old_probabilities = bundle.actor.act(
                actor_states, policy_rng, training
            )

        mode = "classical"
        gate_state: Hashable | None = None
        gate_action: int | None = None
        intended_a, intended_b = classical_actions
        coordination_cost = 0.0

        if method == "central_oracle":
            intended_a, intended_b = (
                (x, y) if payoff == "separable" else (0, target)
            )
            mode = "oracle"
        elif method == "eqmarl_style" and payoff == "high_order":
            assert bundle.quantum is not None
            intended_a, intended_b = bundle.quantum.sample(
                x, y, 1.0, float(scenario.coordination_uniform[t])
            )
            mode = "ideal_entanglement"
            totals["quantum_model"] += 1.0
            totals["entanglement"] += 1.0
        elif method == "qcot_a" and payoff == "high_order":
            assert bundle.quantum is not None
            intended_a, intended_b = bundle.quantum.sample(
                x, y, 1.0, float(scenario.coordination_uniform[t])
            )
            mode = "quantum_model"
            totals["quantum_model"] += 1.0
            coordination_cost += config.quantum_model_cost
        elif method in {"qcot_i", "qcot_ai"}:
            if quote.available:
                stock.consume(quote)
                if method == "qcot_ai":
                    assert bundle.quantum is not None
                    intended_a, intended_b = bundle.quantum.sample(
                        x,
                        y,
                        quote.visibility,
                        float(scenario.coordination_uniform[t]),
                    )
                    totals["quantum_model"] += 1.0
                    coordination_cost += config.quantum_model_cost
                else:
                    intended_a, intended_b = sample_joint_bits(
                        x,
                        y,
                        quote.visibility,
                        float(scenario.coordination_uniform[t]),
                    )
                    offset_a, offset_b = fixed_quantum_offsets(spec, x, y)
                    intended_a ^= offset_a
                    intended_b ^= offset_b
                mode = "entanglement"
                totals["entanglement"] += 1.0
                totals["used_visibility"] += quote.visibility
                coordination_cost += config.quantum_pair_cost
            else:
                totals["fallback"] += 1.0
        elif roles[2]:
            assert bundle.gate is not None
            gate_state = _gate_state(
                information,
                payoff,
                communication,
                value,
                risk,
                quote.visibility if quote.available else 0.0,
                stock.size,
                tracker.variance,
            )
            gate_action = bundle.gate.choose(gate_state, epsilon, policy_rng)
            if gate_action == 2:
                escalation_eligible = bool(
                    risk and value >= config.escalation_minimum_value
                )
                if escalation_eligible:
                    intended_a, intended_b = (
                        (x, y) if payoff == "separable" else (0, target)
                    )
                    mode = "escalation"
                    totals["escalation"] += 1.0
                    coordination_cost += config.escalation_cost
                else:
                    # Institutional review is capacity constrained; an
                    # ineligible request falls back to the strong classical
                    # path rather than receiving free perfect information.
                    totals["fallback"] += 1.0
            elif gate_action == 1:
                totals["certification"] += 1.0
                coordination_cost += config.certification_cost
                # I requires an available, sufficiently visible pair. Without
                # I, T may attest an analytical model (A), but cannot create a
                # physical resource by itself.
                certified = bool(
                    (
                        roles[1]
                        and quote.available
                        and quote.visibility >= config.minimum_certified_visibility
                    )
                    or (roles[0] and not roles[1])
                )
                if certified:
                    if roles[1]:
                        stock.consume(quote)
                    if roles[0]:
                        assert bundle.quantum is not None
                        intended_a, intended_b = bundle.quantum.sample(
                            x,
                            y,
                            quote.visibility if roles[1] else 1.0,
                            float(scenario.coordination_uniform[t]),
                        )
                        totals["quantum_model"] += 1.0
                        coordination_cost += config.quantum_model_cost
                    else:
                        intended_a, intended_b = sample_joint_bits(
                            x,
                            y,
                            quote.visibility,
                            float(scenario.coordination_uniform[t]),
                        )
                        offset_a, offset_b = fixed_quantum_offsets(spec, x, y)
                        intended_a ^= offset_a
                        intended_b ^= offset_b
                    mode = "entanglement" if roles[1] else "quantum_model"
                    if roles[1]:
                        totals["entanglement"] += 1.0
                        totals["used_visibility"] += quote.visibility
                        coordination_cost += config.quantum_pair_cost
                else:
                    totals["fallback"] += 1.0
                    totals["certification_rejection"] += float(quote.available)

        message_used = bool(
            mode == "classical"
            and communication == "one_bit"
            and information != "pooled"
        )
        if message_used:
            coordination_cost += config.message_cost
            totals["message"] += 1.0

        intended_success = _coordination_success(
            payoff, target, x, y, intended_a, intended_b
        )
        totals["coordination_success"] += float(intended_success)

        audit_cost = 0.0
        if mode == "oracle":
            success = True
            worker_cost = config.human_cost + config.ai_cost
        elif mode == "escalation":
            escalation_success = (
                config.escalation_success_high_risk
                if risk
                else config.escalation_success_low_risk
            )
            success = bool(scenario.escalation_uniform[t] < escalation_success)
            worker_cost = 0.0
        else:
            selected_workers = [
                _choose_worker(selection_reliability[site], value, config)
                for site in (0, 1)
            ]
            output_a, correct_a = _worker_execute(
                intended_a,
                float(scenario.true_reliability[t, 0, selected_workers[0]]),
                float(scenario.execution_uniform[t, 0, selected_workers[0]]),
            )
            output_b, correct_b = _worker_execute(
                intended_b,
                float(scenario.true_reliability[t, 1, selected_workers[1]]),
                float(scenario.execution_uniform[t, 1, selected_workers[1]]),
            )
            success = _coordination_success(
                payoff, target, x, y, output_a, output_b
            )
            worker_cost = sum(
                config.human_cost if worker == HUMAN else config.ai_cost
                for worker in selected_workers
            )
            if uses_trust:
                totals["trust_error"] += float(
                    np.abs(tracker.mean - scenario.true_reliability[t]).mean()
                )
                totals["trust_count"] += 1.0
                audit_probability = (
                    config.high_risk_audit_probability
                    if risk
                    else config.low_risk_audit_probability
                )
                for site, worker, correct in (
                    (0, selected_workers[0], correct_a),
                    (1, selected_workers[1], correct_b),
                ):
                    if scenario.audit_uniform[t, site, worker] < audit_probability:
                        tracker.schedule(t, site, worker, bool(correct))
                        totals["audit"] += 1.0
                        audit_cost += config.audit_cost

        failure_penalty = (
            config.failure_penalty_multiplier * value * (1.0 + 0.5 * risk)
        )
        gross = value if success else -failure_penalty
        resource_cost = worker_cost + coordination_cost + audit_cost
        reward = gross - resource_cost
        totals["gross_utility"] += gross
        totals["net_utility"] += reward
        totals["verified_value"] += value if success else 0.0
        totals["success"] += float(success)
        totals["resource_cost"] += resource_cost

        if training:
            if mode == "classical" and method in {"mappo", "trust_jmarl"}:
                trajectory.append(
                    ActorStep(
                        local_states=actor_states,
                        global_state=global_state,
                        actions=classical_actions,
                        old_probabilities=old_probabilities,
                        reward=reward,
                    )
                )
            if (
                bundle.quantum is not None
                and payoff == "high_order"
                and mode in {
                    "ideal_entanglement",
                    "quantum_model",
                    "entanglement",
                }
            ):
                visibility = (
                    1.0
                    if mode in {"ideal_entanglement", "quantum_model"}
                    else max(0.0, quote.visibility)
                )
                bundle.quantum.update(x, y, target, visibility)
            if bundle.gate is not None and gate_state is not None and gate_action is not None:
                bundle.gate.update(gate_state, gate_action, reward)

    if training:
        bundle.actor.update(trajectory)

    denominator = float(config.horizon)
    entanglement_uses = totals["entanglement"]
    return {
        "net_utility": totals["net_utility"] / denominator,
        "gross_utility": totals["gross_utility"] / denominator,
        "verified_value": totals["verified_value"] / denominator,
        "success_rate": totals["success"] / denominator,
        "coordination_rate": totals["coordination_success"] / denominator,
        "resource_cost": totals["resource_cost"] / denominator,
        "message_rate": totals["message"] / denominator,
        "quantum_model_rate": totals["quantum_model"] / denominator,
        "entanglement_rate": entanglement_uses / denominator,
        "certification_rate": totals["certification"] / denominator,
        "escalation_rate": totals["escalation"] / denominator,
        "fallback_rate": totals["fallback"] / denominator,
        "certification_rejection_rate": totals["certification_rejection"] / denominator,
        "audit_rate": totals["audit"] / (2.0 * denominator),
        "trust_mae": (
            totals["trust_error"] / totals["trust_count"]
            if totals["trust_count"]
            else math.nan
        ),
        "mean_used_visibility": (
            totals["used_visibility"] / entanglement_uses
            if entanglement_uses
            else math.nan
        ),
    }


def train_and_evaluate(
    seed: int,
    adapter: str,
    information: str,
    payoff: str,
    communication: str,
    method: str,
    config: ExperimentConfig,
    unreliable_fraction: float,
    visibility_center: float,
    record_learning: bool = False,
) -> tuple[dict[str, float], list[dict[str, float | int | str]]]:
    bundle = build_bundle(method, config)
    condition_text = "|".join(
        [adapter, information, payoff, communication, f"{unreliable_fraction:.4f}", f"{visibility_center:.4f}"]
    )
    condition_code = int.from_bytes(
        hashlib.sha256(condition_text.encode("utf-8")).digest()[:4], "little"
    )
    policy_rng = np.random.default_rng(
        np.random.SeedSequence([seed, method_code(method), condition_code, 91827])
    )
    learning_rows: list[dict[str, float | int | str]] = []
    roles = method_roles(method)
    requires_training = method in {"mappo", "eqmarl_style", "trust_jmarl"} or bool(
        roles[0] or roles[2]
    )
    if requires_training:
        for episode in range(config.train_episodes):
            scenario = generate_episode(
                seed,
                episode,
                adapter,
                config,
                unreliable_fraction,
            )
            metrics = run_episode(
                scenario,
                method,
                information,
                payoff,
                communication,
                bundle,
                config,
                policy_rng,
                training=True,
                episode_index=episode,
                visibility_center=visibility_center,
            )
            if record_learning:
                learning_rows.append(
                    {
                        "seed": seed,
                        "episode": episode,
                        "method": method,
                        "net_utility": metrics["net_utility"],
                        "success_rate": metrics["success_rate"],
                    }
                )

    evaluation: list[dict[str, float]] = []
    for episode in range(config.eval_episodes):
        scenario = generate_episode(
            seed,
            100_000 + episode,
            adapter,
            config,
            unreliable_fraction,
        )
        evaluation.append(
            run_episode(
                scenario,
                method,
                information,
                payoff,
                communication,
                bundle,
                config,
                policy_rng,
                training=False,
                episode_index=config.train_episodes,
                visibility_center=visibility_center,
            )
        )
    aggregate = {
        key: (
            float(np.nanmean([row[key] for row in evaluation]))
            if not all(np.isnan(row[key]) for row in evaluation)
            else math.nan
        )
        for key in evaluation[0]
    }
    return aggregate, learning_rows
