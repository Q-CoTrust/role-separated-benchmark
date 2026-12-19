"""Command-line interface for experiments, figures, and release verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .experiment import run_experiment, write_results
from .figures_v7 import generate_all
from .quantum import best_classical_local_win_probability, quantum_win_probability
from .rendezvous import (
    best_classical_no_communication,
    best_classical_one_way_bit,
    best_classical_two_way_bits,
    k3_quantum_success,
)


def parse_seeds(text: str | None, defaults: tuple[int, ...]) -> tuple[int, ...]:
    if text is None:
        return defaults
    if ":" in text:
        start, stop = text.split(":", 1)
        return tuple(range(int(start), int(stop)))
    return tuple(int(item.strip()) for item in text.split(",") if item.strip())


def parse_suites(text: str | None) -> tuple[str, ...]:
    if text is None:
        return ("primary", "roles", "trust_stress", "fidelity_stress")
    return tuple(item.strip() for item in text.split(",") if item.strip())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums(root: Path, paths: list[Path]) -> Path:
    checksum_path = root / "checksums.sha256"
    lines = [f"{sha256(path)}  {path.relative_to(root)}" for path in sorted(paths)]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def verify_reference(root: Path, result_dir: str = "results/reference_v2") -> None:
    target = root / result_dir
    expected = target / "checksums.sha256"
    if not expected.exists():
        raise FileNotFoundError(f"missing checksum file: {expected}")
    for line in expected.read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split("  ", 1)
        path = (target / relative).resolve()
        if sha256(path) != checksum:
            raise RuntimeError(f"checksum mismatch: {path}")
    frame = pd.read_csv(target / "seed_metrics.csv")
    required_suites = {"primary", "roles", "trust_stress", "fidelity_stress"}
    if set(frame.suite.unique()) != required_suites:
        raise RuntimeError("reference evidence is missing a required suite")
    if set(frame[frame.suite == "roles"].method.unique()) != {
        "trust_classical",
        "qcot_a",
        "qcot_i",
        "qcot_t",
        "qcot_ai",
        "qcot_at",
        "qcot_it",
        "qcot_ait",
    }:
        raise RuntimeError("role-ablation schema mismatch")
    if abs(best_classical_local_win_probability() - 0.75) > 1e-12:
        raise RuntimeError("CHSH classical sanity check failed")
    if abs(quantum_win_probability() - 0.8535533905932737) > 1e-12:
        raise RuntimeError("Bell sanity check failed")


def verify_robot_pilot(root: Path, result_dir: str = "results/robot_pilot_v1") -> None:
    target = root / result_dir
    expected = target / "checksums.sha256"
    if not expected.exists():
        raise FileNotFoundError(f"missing robot-pilot checksum file: {expected}")
    for line in expected.read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split("  ", 1)
        path = (target / relative).resolve()
        if sha256(path) != checksum:
            raise RuntimeError(f"robot-pilot checksum mismatch: {path}")
    bounds = pd.read_csv(target / "protocol_bounds.csv").set_index("protocol")
    checks = {
        "classical_no_communication": best_classical_no_communication()[0],
        "ideal_quantum_no_communication": k3_quantum_success(1.0),
        "classical_one_way_one_bit": best_classical_one_way_bit()[0],
        "classical_one_bit_each_way": best_classical_two_way_bits()[0],
    }
    for protocol, expected_value in checks.items():
        observed = float(bounds.loc[protocol, "success_probability"])
        if abs(observed - expected_value) > 1e-10:
            raise RuntimeError(f"robot-pilot bound mismatch: {protocol}")
    frame = pd.read_csv(target / "seed_metrics.csv")
    if frame.seed.nunique() != 30 or len(frame) != 150:
        raise RuntimeError("robot-pilot seed schema mismatch")
    if (frame.net_utility_delta < -1e-10).any():
        raise RuntimeError("value-aware fallback should not reduce pilot utility")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qcotrust")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run paired-seed experiment suites")
    run_parser.add_argument("--config", default="configs/paper_v2.json")
    run_parser.add_argument("--seeds")
    run_parser.add_argument("--suites")
    run_parser.add_argument("--output")

    figure_parser = sub.add_parser("figures", help="regenerate publication figures")
    figure_parser.add_argument("--results", default="results/reference_v2")
    figure_parser.add_argument("--output", default="figures_v7")

    all_parser = sub.add_parser("all", help="run experiments and regenerate figures")
    all_parser.add_argument("--config", default="configs/paper_v2.json")
    all_parser.add_argument("--seeds")
    all_parser.add_argument("--suites")
    all_parser.add_argument("--output")
    all_parser.add_argument("--figures", default="figures_v7")

    verify_parser = sub.add_parser("verify", help="verify governed reference artifacts")
    verify_parser.add_argument("--root", default=".")
    verify_parser.add_argument("--results", default="results/reference_v2")
    verify_parser.add_argument("--robot-results", default="results/robot_pilot_v1")

    args = parser.parse_args(argv)
    if args.command == "verify":
        root = Path(args.root).resolve()
        verify_reference(root, args.results)
        verify_robot_pilot(root, args.robot_results)
        print("reference and robot-pilot verification: PASS")
        return 0
    if args.command == "figures":
        generate_all(args.results, args.output)
        print(f"figures written to {args.output}")
        return 0

    config = load_config(args.config)
    seeds = parse_seeds(args.seeds, config.seeds)
    suites = parse_suites(args.suites)
    frame, learning = run_experiment(config, seeds=seeds, suites=suites)
    output = args.output or config.output_dir
    paths = write_results(frame, learning, config, output)
    output_root = Path(output)
    checksum_targets = [Path(path) for path in paths.values()]
    write_checksums(output_root, checksum_targets)
    if args.command == "all":
        generate_all(output, args.figures)
    print(
        json.dumps(
            {
                "rows": len(frame),
                "learning_rows": len(learning),
                "seeds": list(seeds),
                "suites": list(suites),
                "outputs": paths,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
