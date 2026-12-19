# Evidence in the camera-ready benchmark

**Paper** · Luyao Zhang, [Responsible Quantum Adoption in Distributed Human-AI Systems: A Role-Separated Benchmark](https://openreview.net/forum?id=meGaGboi1G). NeurIPS 2026 Workshop on Secure and Trustworthy Quantum Machine Learning.

This archive is scoped to the original experiments. It contains no manuscript source, no presentation slides, no working paper, and no later theory or validation grid. A later software release has its own citation. No DOI is assigned here.

## Paper to result map

| Paper location | Test | Source and expected result |
| --- | --- | --- |
| Section 5 and Tables 1, 5 | Three task families under information, payoff and communication restrictions | [Primary runs and other suites](../results/reference_v2/seed_metrics.csv) · [Paired contrasts](../results/reference_v2/paired_contrasts.csv) · [Learning curves](../results/reference_v2/learning_curves.csv) |
| Tables 2–3 | Eight on/off combinations of analytical policy, physical resource model and control interface | [Role-by-role results](../results/reference_v2/role_contrasts.csv) · [Matched comparisons](../results/camera_ready_sensitivity/matched_role_contrasts.csv) · The full-minus-equal-oversight interval includes zero. |
| Figure 4 | Unreliable workers and variable pair quality | [Seed means](../results/reference_v2/summary.csv) · Filter on `trust_stress` or `fidelity_stress`. |
| Table 4 | Weighted game bounds for the three input distributions | [Analytical checks](../results/camera_ready_sensitivity/weighted_game_bounds.csv) |
| Figure 5 and Appendix F | One-step, three-room rendezvous | [Protocol bounds](../results/robot_pilot_v1/protocol_bounds.csv) · [Pilot outcomes](../results/robot_pilot_v1/seed_metrics.csv) · [Cost boundaries](../results/camera_ready_sensitivity/robot_value_cost_boundaries.csv) |
| Tables 7–8 and Figure 7 | Two sensitivity sweeps with one shared setting | [Manifest](../results/camera_ready_sensitivity/manifest.json) · [Outcomes](../results/camera_ready_sensitivity/seed_metrics.csv) · [Intervals](../results/camera_ready_sensitivity/summary.csv) |

Figures [2](../figures/fig_learning_and_hard_cell_v7.pdf), [3](../figures/fig_boundary_and_roles_v7.pdf), [4](../figures/fig_stress_tests_v7.pdf), [5](../figures/fig_robot_rendezvous_pilot_v75.pdf) and [7](../figures/fig_camera_ready_sensitivity.pdf) are the archived quantitative figures. Each original PDF matches the corresponding file in the camera-ready LaTeX bundle byte for byte. The package also preserves the corresponding SVGs. Conceptual figures and private editorial records are outside the replication scope.

The [machine-readable map](replication-map.csv) uses T for table and F for figure. A vertical bar separates multiple paths in one field. Files under `reproduced/` appear after a rebuild. The revision is the SHA-256 digest of `FROZEN.sha256`. All inputs come from the simulation or the model, so there is no external data query. The [chart specification](cover.json) identifies the two rows used for the README.

## Design and uncertainty

- The [main configuration](../configs/paper_v2.json) specifies seeds 0–29, 120 training episodes, 80 evaluation episodes and 12 steps per episode. All three task families contribute to the paired mean within each seed.
- In the matched sensitivity analysis, six pair prices cross three review fees at 96% review accuracy. A second sweep varies five reviewer accuracies at fixed prices of 0.055 and 0.95. The default case occurs in both sweeps. The 23 sweep entries cover **22 distinct settings**. The original script reuses 270 default evaluations and trains 2,970 additional ones. Pair-independent policies repeat across applicable prices. The exported table has 6,210 rows. Each pointwise 95% interval uses 5,000 paired-seed bootstrap draws with a fixed random seed.
- In the [robot pilot](../configs/robot_pilot_v1.json), each agent can observe only its own starting room. The no-message classical optimum is 5/9 and the ideal Bell strategy achieves 7/12. The two communication controls have different information rights. The finite-stock simulation runs 20,000 missions per seed at each of five visibility centers. It scores actions by exact probabilities and simulates the pair supply.
- The archived model allows eligible referrals with stipulated accuracy and cost. It does not impose a shared reviewer quota or measure human behavior. The idealized policy and a simulated supply of pairs are distinct experimental conditions.

## What was checked

The frozen input is the author’s camera-ready code and results bundle, SHA-256 `78024f17fa206c5332bca96a642c499c4c850a461d5d091d87e2e5f49e7567c9`. The [manifest](../FROZEN.sha256) covers the original source, configurations, tests, experimental scripts, pinned dependencies, results and five PDF/SVG pairs. These files are byte-identical to the corresponding entries in that bundle. The assembly excludes historical packaging and manuscript-editing tools. A separate cross-check found 65 of the 66 original files unchanged in the [public project tree](https://github.com/Q-CoTrust/quantum-coordination/tree/af2754829760ae6e7abfb4de927dd45e4af71d8e). The [original command-line interface](https://github.com/Q-CoTrust/quantum-coordination/blob/1dfd395fbb15e27c20d402580b05a86a89099120/src/qcotrust/cli.py) matches the earlier revision, before the pricing command was added.

The assembly check ran on Python 3.12.16 with the package versions in [requirements.txt](../requirements.txt).

| Verification | Outcome |
| --- | --- |
| Original unit and deterministic tests | 23 passed |
| Frozen reference and pilot integrity | Both checksum sets passed |
| Independent replay of the original engine, by seed | All 7,560 outcome rows and 14,400 learning rows agreed to an absolute tolerance of 10⁻⁹ |
| Matched role calculations | All 16 means and their original pointwise interval endpoints agreed to an absolute tolerance of 10⁻⁹ |
| Both sensitivity sweeps | Fresh seed and summary CSVs matched the archived bytes |
| Robot pilot | All 150 seed outcomes, the summary and five protocol bounds matched the archived CSVs |
| Tables and macros generated from stored CSVs | All nine files matched the [source-bundle hashes](TABLES.sha256) |
| Quantitative plots | Four PDF renders agreed at 150 dpi. Figure 2 was typeset with Inkscape. The regenerated Matplotlib layout differs. Its underlying seed outcomes and learning curves were verified separately. |

The rebuilt files are exported to a new directory. For newly generated tables and CSV comparisons, the verification scripts normalize Windows CRLF line endings to LF before comparison. All 66 original inputs are checked byte for byte. Timestamps, execution times, plot metadata and fonts can differ across systems. The archive supports computational reproduction of the results in the available camera-ready materials. Exact identity with a file uploaded to a submission portal remains unverified.

## Preservation

Use [the root commands](../README.md) to verify or regenerate outputs. The helpers `check_evidence.py`, `replay_seeds.py`, `compare_reruns.py`, `rebuild.py` and `draw_cover.py` were added for packaging and validation. The last script redraws the README graphic from the two matched contrasts. Source, tests and result rows remain unchanged. The [AI log](AI_USE.md) distinguishes this packaging work.

The archived [code license](../LICENSE) and [data notice](../LICENSE-DATA.md) remain unchanged. The original notice uses the earlier name `results/reference/` for the [reference tables](../results/reference_v2/). The [quantitative figures](../figures/) are stored under `figures/`. The [sensitivity outputs](../results/camera_ready_sensitivity/) and [robot pilot](../results/robot_pilot_v1/) are separate directories. The original notice does not name them, and this archive makes no additional licensing claim for them.
