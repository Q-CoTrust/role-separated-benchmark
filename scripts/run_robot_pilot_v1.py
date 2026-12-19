#!/usr/bin/env python3
"""Run and freeze the K3 distributed-robot rendezvous pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from qcotrust.config import load_config
from qcotrust.rendezvous import (
    RobotPilotConfig,
    break_even_visibility,
    protocol_bounds,
    simulate_robot_pilot,
    summarize_robot_pilot,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pilot_config(path: Path) -> tuple[RobotPilotConfig, str, dict[str, object]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    main_config = str(raw.pop("main_benchmark_config"))
    protocol = dict(raw.pop("protocol"))
    evidence_scope = str(raw.pop("evidence_scope"))
    raw["seeds"] = tuple(raw["seeds"])
    raw["visibility_centers"] = tuple(raw["visibility_centers"])
    config = RobotPilotConfig(**raw)
    config.validate()
    return config, main_config, {
        "protocol": protocol,
        "evidence_scope": evidence_scope,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/robot_pilot_v1.json")
    parser.add_argument("--output", default="results/robot_pilot_v1")
    args = parser.parse_args()

    pilot_config_path = Path(args.config)
    pilot_config, main_config_path, metadata = load_pilot_config(pilot_config_path)
    experiment_config = load_config(main_config_path)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    bounds = protocol_bounds()
    seed_metrics = simulate_robot_pilot(experiment_config, pilot_config)
    summary = summarize_robot_pilot(seed_metrics)
    wall_seconds = time.perf_counter() - start

    files = {
        "protocol_bounds.csv": bounds,
        "seed_metrics.csv": seed_metrics,
        "summary.csv": summary,
    }
    written: list[Path] = []
    for filename, frame in files.items():
        path = output / filename
        frame.to_csv(path, index=False, float_format="%.10f")
        written.append(path)

    resolved = {
        **pilot_config.to_dict(),
        "main_benchmark_config": main_config_path,
        "main_benchmark_resource_parameters": {
            "quantum_model_cost": experiment_config.quantum_model_cost,
            "quantum_pair_cost": experiment_config.quantum_pair_cost,
            "certification_cost": experiment_config.certification_cost,
            "minimum_certified_visibility": experiment_config.minimum_certified_visibility,
            "pair_generation_probability": experiment_config.pair_generation_probability,
            "pair_visibility_half_width": experiment_config.pair_visibility_half_width,
            "pair_memory_decay": experiment_config.pair_memory_decay,
            "maximum_pair_stock": experiment_config.maximum_pair_stock,
            "minimum_usable_visibility": experiment_config.minimum_usable_visibility,
        },
        "break_even_visibility": break_even_visibility(
            experiment_config, pilot_config
        ),
        **metadata,
    }
    resolved_path = output / "config_resolved.json"
    resolved_path.write_text(
        json.dumps(resolved, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written.append(resolved_path)

    manifest = {
        "experiment_id": pilot_config.experiment_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "wall_seconds": wall_seconds,
        "n_seed_rows": int(len(seed_metrics)),
        "n_seeds": int(seed_metrics.seed.nunique()),
        "missions_per_seed": int(pilot_config.missions_per_seed),
        "visibility_centers": list(pilot_config.visibility_centers),
        "scoring": "exact expected success conditional on simulated pair stock",
        "literature_anchor": {
            "citation": "Tucker et al., New Journal of Physics 26, 093038 (2024)",
            "doi": "10.1088/1367-2630/ad78f8",
            "protocol_equations": "Eqs. (4), (7), (10), and (11)",
        },
        **metadata,
    }
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written.append(manifest_path)

    checksum_path = output / "checksums.sha256"
    checksum_path.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in sorted(written)),
        encoding="utf-8",
    )
    print(
        f"wrote {len(seed_metrics)} seed rows and {len(bounds)} exact bounds "
        f"to {output} in {wall_seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
