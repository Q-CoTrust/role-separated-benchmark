"""Paired-seed orchestration for primary, role, and stress-test suites."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from typing import Iterable

import numpy as np
import pandas as pd

from .benchmark import train_and_evaluate
from .config import ExperimentConfig
from .policies import method_roles
from .stats import paired_contrasts, role_contrasts, summarize


def _run_cell(
    rows: list[dict[str, object]],
    learning_rows: list[dict[str, object]],
    *,
    suite: str,
    seed: int,
    adapter: str,
    information: str,
    payoff: str,
    communication: str,
    method: str,
    config: ExperimentConfig,
    unreliable_fraction: float,
    visibility_center: float,
    stress_name: str = "none",
    stress_value: float = 0.0,
    record_learning: bool = False,
) -> None:
    metrics, curve = train_and_evaluate(
        seed,
        adapter,
        information,
        payoff,
        communication,
        method,
        config,
        unreliable_fraction,
        visibility_center,
        record_learning=record_learning,
    )
    role_a, role_i, role_t = method_roles(method)
    rows.append(
        {
            "experiment_id": config.experiment_id,
            "suite": suite,
            "seed": int(seed),
            "adapter": adapter,
            "information": information,
            "payoff": payoff,
            "communication": communication,
            "method": method,
            "role_a": role_a,
            "role_i": role_i,
            "role_t": role_t,
            "unreliable_fraction": float(unreliable_fraction),
            "visibility_center": float(visibility_center),
            "stress_name": stress_name,
            "stress_value": float(stress_value),
            **metrics,
        }
    )
    for item in curve:
        learning_rows.append(
            {
                "experiment_id": config.experiment_id,
                "suite": suite,
                "adapter": adapter,
                "information": information,
                "payoff": payoff,
                "communication": communication,
                **item,
            }
        )


def run_experiment(
    config: ExperimentConfig,
    seeds: Iterable[int] | None = None,
    suites: Iterable[str] = ("primary", "roles", "trust_stress", "fidelity_stress"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config.validate()
    selected_seeds = tuple(config.seeds if seeds is None else seeds)
    selected_suites = tuple(suites)
    rows: list[dict[str, object]] = []
    learning_rows: list[dict[str, object]] = []
    start = time.perf_counter()

    if "primary" in selected_suites:
        for adapter in config.adapters:
            for information in config.information_levels:
                for payoff in config.payoff_levels:
                    for communication in config.communication_levels:
                        hard_learning_cell = (
                            adapter == "global_team"
                            and information == "local"
                            and payoff == "high_order"
                            and communication == "restricted"
                        )
                        for seed in selected_seeds:
                            for method in config.primary_methods:
                                _run_cell(
                                    rows,
                                    learning_rows,
                                    suite="primary",
                                    seed=seed,
                                    adapter=adapter,
                                    information=information,
                                    payoff=payoff,
                                    communication=communication,
                                    method=method,
                                    config=config,
                                    unreliable_fraction=config.default_unreliable_fraction,
                                    visibility_center=config.default_visibility_center,
                                    record_learning=hard_learning_cell
                                    and method not in {"rule_based", "central_oracle"},
                                )

    if "roles" in selected_suites:
        for adapter in config.adapters:
            for seed in selected_seeds:
                for method in config.role_methods:
                    _run_cell(
                        rows,
                        learning_rows,
                        suite="roles",
                        seed=seed,
                        adapter=adapter,
                        information="local",
                        payoff="high_order",
                        communication="restricted",
                        method=method,
                        config=config,
                        unreliable_fraction=config.default_unreliable_fraction,
                        visibility_center=config.default_visibility_center,
                    )

    if "trust_stress" in selected_suites:
        for fraction in config.unreliable_fractions:
            for seed in selected_seeds:
                for method in config.stress_methods:
                    _run_cell(
                        rows,
                        learning_rows,
                        suite="trust_stress",
                        seed=seed,
                        adapter="claim_verify",
                        information="local",
                        payoff="high_order",
                        communication="restricted",
                        method=method,
                        config=config,
                        unreliable_fraction=float(fraction),
                        visibility_center=config.default_visibility_center,
                        stress_name="unreliable_fraction",
                        stress_value=float(fraction),
                    )

    if "fidelity_stress" in selected_suites:
        for visibility in config.visibility_centers:
            for seed in selected_seeds:
                for method in config.stress_methods:
                    _run_cell(
                        rows,
                        learning_rows,
                        suite="fidelity_stress",
                        seed=seed,
                        adapter="global_team",
                        information="local",
                        payoff="high_order",
                        communication="restricted",
                        method=method,
                        config=config,
                        unreliable_fraction=config.default_unreliable_fraction,
                        visibility_center=float(visibility),
                        stress_name="visibility_center",
                        stress_value=float(visibility),
                    )

    frame = pd.DataFrame(rows)
    frame.attrs["wall_seconds"] = time.perf_counter() - start
    learning = pd.DataFrame(learning_rows)
    return frame, learning


def write_results(
    seed_metrics: pd.DataFrame,
    learning_curves: pd.DataFrame,
    config: ExperimentConfig,
    output_dir: str | Path | None = None,
) -> dict[str, str]:
    target = Path(config.output_dir if output_dir is None else output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "seed_metrics": target / "seed_metrics.csv",
        "learning_curves": target / "learning_curves.csv",
        "summary": target / "summary.csv",
        "paired_contrasts": target / "paired_contrasts.csv",
        "role_contrasts": target / "role_contrasts.csv",
        "config": target / "config_resolved.json",
        "manifest": target / "run_manifest.json",
        "result_index": target / "result_index.json",
    }
    seed_metrics.to_csv(paths["seed_metrics"], index=False, float_format="%.10f")
    learning_curves.to_csv(paths["learning_curves"], index=False, float_format="%.10f")
    summarize(seed_metrics).to_csv(paths["summary"], index=False, float_format="%.10f")
    paired_contrasts(seed_metrics).to_csv(
        paths["paired_contrasts"], index=False, float_format="%.10f"
    )
    role_contrasts(seed_metrics).to_csv(
        paths["role_contrasts"], index=False, float_format="%.10f"
    )
    paths["config"].write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "experiment_id": config.experiment_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "wall_seconds": float(seed_metrics.attrs.get("wall_seconds", np.nan)),
        "n_seed_rows": int(len(seed_metrics)),
        "n_learning_rows": int(len(learning_curves)),
        "n_seeds": int(seed_metrics.seed.nunique()),
        "suites": sorted(seed_metrics.suite.unique().tolist()),
        "excluded_seeds": [],
        "evidence_scope": (
            "synthetic paired-seed simulations with exact probability models; "
            "no human participants, field data, QPU, or physical quantum network"
        ),
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result_index = {
        "R1": {
            "claim": "structural quantum-adoption boundary",
            "source": "seed_metrics.csv suite=primary",
            "analysis": "summary.csv and paired_contrasts.csv",
            "status": "SYNTHETIC",
        },
        "R2": {
            "claim": "complete three-role factorial cube and conditional ablations",
            "source": "seed_metrics.csv suite=roles",
            "analysis": "role_contrasts.csv",
            "status": "SYNTHETIC",
        },
        "R3": {
            "claim": "robustness to unreliable agents",
            "source": "seed_metrics.csv suite=trust_stress",
            "analysis": "summary.csv",
            "status": "SYNTHETIC",
        },
        "R4": {
            "claim": "sensitivity to entanglement visibility",
            "source": "seed_metrics.csv suite=fidelity_stress",
            "analysis": "summary.csv",
            "status": "SYNTHETIC",
        },
        "R5": {
            "claim": "learning dynamics in one prespecified hard cell",
            "source": "learning_curves.csv",
            "analysis": "figure generation only",
            "status": "SYNTHETIC",
        },
    }
    paths["result_index"].write_text(
        json.dumps(result_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {key: str(value) for key, value in paths.items()}
