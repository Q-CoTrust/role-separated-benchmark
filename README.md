# Q-CoTrust · Role-Separated Benchmark

<picture>
  <source media="(max-width: 720px)" srcset="docs/mobile.svg">
  <img src="docs/cover.svg" width="100%" alt="Camera-ready replication. Against a basic team the estimated gain is 0.07649. With equal oversight it is −0.00315 and the pointwise interval includes zero.">
</picture>

[**Read the paper**](https://openreview.net/forum?id=meGaGboi1G) · [**Trace the results**](docs/EVIDENCE.md) · [**Result map**](docs/replication-map.csv) · [**Inspect the data**](results/) · [**Check the source hashes**](FROZEN.sha256)

**Luyao Zhang** · Duke Kunshan University · NeurIPS 2026 SaTQuML Workshop

This repository reproduces the experiments in *Responsible Quantum Adoption in Distributed Human-AI Systems: A Role-Separated Benchmark*. It preserves the experimental design and stored outcomes of the camera-ready version. The simulated teams act under limited information. A technical control determines when they can request review.

**Scope**  
The 30 paired seeds cover the original benchmark, eight role combinations, two stress tests, the three-room robot pilot and 22 distinct sensitivity settings. The [development repository](https://github.com/Q-CoTrust/quantum-coordination) contains the later theory, pricing counterexample and expanded simulations. All values are model outcomes. No hardware, field or human-participant evidence is included.

## Check the main comparison

From a checkout of this repository, use Python 3.12. These commands check the stored results without training the models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_evidence.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

The three digits represent the analytical policy, simulated infrastructure and oversight. The full configuration turns on all three. The comparison depends on who can ask for review.

| Comparator | Net utility difference per task | Pointwise 95% interval |
| --- | ---: | ---: |
| Full vs. basic team, 111 − 000 | +0.07649 | [+0.06960, +0.08308] |
| Full vs. equal oversight, 111 − 001 | −0.00315 | [−0.00853, +0.00261] |

The first comparison changes several resources together. The second retains the same review rights in both teams. Its interval includes zero. Both calculations average the three tasks within each seed before estimating uncertainty. The chart above is a new visualization of these two archived comparisons. [Matched contrasts](results/camera_ready_sensitivity/matched_role_contrasts.csv)

## Reproduce the experiments

From a clean checkout with the pinned dependencies installed, run `make check` to check the frozen inputs, original tests and table exports. For a full CPU replay, run `make reproduce` instead. It includes the checks and all commands below. The original runs take several minutes. You can also run each step separately without Make.

| Task | Command | Expected output |
| --- | --- | --- |
| Rebuild the paper’s numerical tables and plots | `python scripts/rebuild.py` | Checks nine table and macro files in a temporary copy. Writes to `reproduced/exports/`. |
| Replay all original benchmark seeds | `PYTHONPATH=src python scripts/replay_seeds.py --workers 4` | Checks 7,560 outcome rows and 14,400 learning-curve rows. |
| Repeat the original sensitivity experiments | `PYTHONPATH=src python scripts/run_camera_ready_sensitivity.py --workers 4 --output reproduced/sensitivity` | Writes the two original sweeps into a fresh directory. |
| Repeat the robot pilot | `PYTHONPATH=src python scripts/run_robot_pilot_v1.py --output reproduced/robot` | Writes five protocol bounds and 150 seed-level outcomes. |
| Compare the last two reruns with the archive | `python scripts/compare_reruns.py` | Checks both output sets against the original CSVs. |

Use the explicit output directories above. The unchanged research scripts have historical defaults that can write into the reference tree. Move any prior `reproduced/` directory before a clean rerun. On Windows, use `.\.venv\Scripts\Activate.ps1` and set `$env:PYTHONPATH = "src"` in PowerShell, then omit the prefix `PYTHONPATH=src` on each Python command.

## What belongs here

This is a replication archive. Changes should correct a documented replication issue or clarify instructions. Preserve the original files and version any corrections. Keep extensions in a separate repository.

[Experiment map and provenance](docs/EVIDENCE.md) · [AI assistance](docs/AI_USE.md) · [Software license](LICENSE) · [Original data notice](LICENSE-DATA.md)
