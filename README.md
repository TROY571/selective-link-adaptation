# Selective link adaptation with a minimal risk-sufficient trust state

Code and final results of the confirmatory study of the MSc thesis
*Selective Link Adaptation Using Minimal Risk Sufficient Trust States* (Siyu Xia, Technical University of Denmark, 2026).

At every transmission opportunity, a gate decides whether to execute the modulation and coding scheme (MCS) proposed by an
AI model or the MCS of outer-loop link adaptation (OLLA). The gate reads a small recurrent state, the trust state, and
estimates the probability that the proposal violates the block-error-rate (BLER) target. The study asks whether such a
gate keeps the proposer's gain while lowering its violations, how small the trust state can be, how the gate behaves under
distribution shift and what it costs. It runs in closed loop on ray-traced episodes of an urban scene (Sionna RT, Munich),
with seven scenario families and two AI proposers.

The study was pre-registered in the project's internal repository on 15 and 16 October 2026, before any episode of its
data was traced (thesis, Section 6.6). This repository holds the code and the final results, without the development
history.

## Layout

| Path | Content |
|---|---|
| `configs/v5/study.yaml` | the study's manifest: every path that the stages read and write |
| `configs/data/` | data generation (`m2_munich_v5.yaml` and the configurations it builds on) |
| `configs/proposer/`, `configs/gate/` | the two proposers and the gate types |
| `src/` | simulation and closed-loop replay, labels, proposers, gates, evaluation, statistics, plotting |
| `scripts/` | the scripts of every stage (see below), the table scripts and the figure scripts |
| `runs/v5/` | the final results (see below) |
| `data/processed/` | the label-defining tables: link-to-system parameters, EESM table and exact TBLER tables |
| `tests/` | unit tests and regression checks |

The final results in `runs/v5/`:

| Folder | Content |
|---|---|
| `report/` | the thesis's tables (`tables/`) and figures (`figures/`), and the results they read: intervals of the gain and of the H1 quantities, threshold sweeps, run summaries |
| `analysis/` | the registered analysis of each level and the check of record D3 |
| `eval/` | the per-seed evaluation summaries that the tables read, the bootstrap inputs of record D3 (`L<level>/records/`), the checksums of all evaluation files and the validation of the classical policies |
| `m3/` | the proposers: checkpoint list (record D2), selection and results on the test sets |
| `gates/` | the gate checkpoint list (record D2) |
| `m7/` | the cost measurements and the check of record D4 |
| `m1/` | the classical baselines |
| `posthoc/`, `sensitivity/` | the post hoc analyses |
| `independent/` | the independent recomputation of the reported bounds |
| `tests/identity/` | the re-evaluation of seed 0 from the stored checkpoints |
| `data/` | the episode list (record D1) with its split check, the acceptance evidence, the replay check per family and the route-planning logs |

D1 to D4 are the four records for independent checking that the thesis describes in Appendix B. The thesis's tables and
figures are made from these results, and so are most of the numbers it prints; others come from the
configurations and the code of this repository or are derived from such numbers; the rest come from the experimental
plan and its amendments, the project's internal records and two of the cited papers, which are not included. Four
version numbers come from `requirements-lock-gpu.txt`.

## Names in the thesis and in the records

| Thesis | Records (`gate` column, folders) |
|---|---|
| trust state, $d$ = 2 to 128 | `trust_d<d>` |
| 256-d reference | `trust_d256` |
| no-memory gate | `current_only` |
| safety MLP | `safety_mlp` |
| confidence gate | `confidence` |
| MCS-excess, NACK-rate and OLLA-offset rules | `heuristic_excess`, `heuristic_nack`, `heuristic_offset` |
| always-AI, always-safe (OLLA), oracle gate | `always_ai`, `always_safe`, `oracle_gate` |
| SALAD, SALAD-CQI, LTS, LTS-p | `salad`, `salad_cqi`, `lts`, `lts_v` |
| input ablations: no ACK/NACK history, no OLLA offset, no offset and no safe proposal, no scenario metadata | `no_harq_d<d>`, `no_olla_d<d>`, `no_safe_state_d<d>`, `no_meta_d<d>` |
| level-2 (main) and level-1 proposer | `L2`, `L1` |
| in distribution, mild, hard, delay, CQI, mobility and load shift | `id`, `mild`, `hard`, `f_delay`, `f_cqi`, `f_mobility`, `f_load` |

## Environment

The GPU stages ran on a server with Python 3.12.12, Sionna 2.2.0, Sionna RT 2.2.0, Mitsuba 3.9.1, Dr.Jit 1.5.0 and
PyTorch 2.11 (CUDA 12.8); `requirements-lock-gpu.txt` lists the server's packages. The tables, the figures and the two analyses
in `runs/v5/posthoc/` were computed on a PC with Python 3.12.9, NumPy 2.4.3, pandas 3.0.1 and Matplotlib 3.10.8.

```
pip install -r requirements-lock-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The labels use a mutual-information table that is not included; create it once (it is computed, not measured):

```
python -c "from src.labels.l2s import mi_table; mi_table('data/processed/bicm_mi_gray_qam.npz')"
```

## Stages

Every path comes from `configs/v5/study.yaml`; `python scripts/v5_paths.py --check` checks it. `scripts/v5_jobs.py`
distributes the training and evaluation jobs over the GPUs.

1. Data (GPUs and Sionna RT): `make_v5_config.py` writes `configs/data/m2_munich_v5.yaml`, and `v5_seed_check.py` checks
   that no new episode shares its seed with an existing trace or with another new episode. `preflight_m2.py` runs a short
   pilot at full settings. `plan_routes.py`, `generate_traces.py` (through `run_m2_chunked.sh`), `validate_traces.py`,
   `check_complete.py`, `check_start.py`, `topup_list.py`, `select_final.py` and `episode_quality.py` produce and check
   the data set, and `v5_episode_manifest.py` writes record D1.
2. Proposers: `train_proposer.py` for both levels, `v5_m3_select.py` for the selection and `v5_proposer_table.py` for
   the proposers on the test sets.
3. Gates: `v5_select_lr.py`, `v5_train_gates.py` (with `train_gate.py`) and `v5_gate_records.py`.
4. Evaluation: `v5_policy_validation.py` and `v5_eval.py`.
5. Analysis: `v5_analysis.py` and `v5_d3_check.py`; the intervals of the gain and of the H1 quantities: `v5_gain.py`
   and `v5_h1ci.py`; the threshold sweep: `v5_sweep.py`; one summary row per run: `v5_run_summary.py`.
6. Cost: `profile_gate.py`, `profile_e2e.py`, `profile_floor.py`, `v5_m7_meta.py` and `v5_d4_check.py`.

The classical baselines come from `m1_baselines.py` and `v5_m1_report.py`, the independent checks from
`v5_independent_check.py`, `v5_identity_check.py`, `v5_replay_per_family.py` and `v5_acceptance_evidence.py`, and the
post hoc analyses from `v5_analysis.py --paired-seeds` (checked by `v5_paired_check.py`), `v5_paired_compare.py`,
`v5_mc_margins.py`, `v5_trusted_risk.py`, `v5_posthoc_ungated_paired.py` and `v5_posthoc_olla_outage.py`.

The label tables in `data/processed/` were built with `build_bler_tables.py` and `build_exact_tables.py` (checked by
`phy_recheck.py`), `calibrate_eesm.py` and `eesm_analyze.py` (from the diagnostics of `eesm_diag.py`).
`inspect_routes.py` wrote the scene data from which the map figure's inputs come, and the data configurations cite
`analyze_layout.py` and `serving_area.py` for the site layout and the serving areas. The remaining scripts come from
the development study: the stage scripts import `eval_gates.py`, `eval_shift.py` and `h1_confirm.py` (with
`summarize_gates.py`) and run `v4_policy_check.py`; the tests import `plot_h1_sweep.py`, `refine_eta.py`,
`run_summary.py` and `shift_tables.py` (with `table_twolevel.py`); comments in the code refer to `operating_ub.py`,
`rollout_policy.py` and `run_m2.sh`.

Tables and figures are made from the final results, without the data set:

```
python scripts/v5_tables.py
python scripts/v5_heuristic_rows.py
python scripts/plot_v5.py --level L2
python scripts/plot_v5.py --level L1
python scripts/fig_comments_v5.py
python scripts/fig_loop.py
python scripts/fig_trust_state.py
```

The figure scripts run optional layout audits when `NATURE_FIGURE_SCRIPTS` names a folder with the audit scripts.

## Not included

- the episode data set: 13,200 HDF5 files, 29.2 GiB (record D1 lists every file with its checksum);
- most evaluation files: of the 1,132 files whose checksums are in `runs/v5/eval/SHA256_EVAL.csv`, only the per-seed
  summaries that the tables read are included;
- the 30 proposer and 2,772 gate checkpoints with their training curves (record D2 lists every checkpoint with its
  checksum);
- the 912 raw timing files of record D4 (`runs/v5/m7/d4_check.txt` reports their check);
- the PDF copies of the figures: each figure is kept as PNG and SVG, and the figure scripts write the PDF as well;
- the run logs, the job chains of the server and the stage tests in `runs/v5/tests/` (except the identity check);
- the experimental plan and its amendments, the project's research logs and other internal records, and the thesis's
  number ledger with its checker.

## Notes

- Records keep the absolute paths of the GPU server on which they were written. For this copy, the server's host name
  was replaced by its alias `lab245` in two records and the user name in its home paths by `<user>`; in three records,
  paths on the author's PC start with `<local>`.
- Two kinds of machine logs are kept because they are read: the route-planning logs `runs/v5/data/routes/plan_s*.log`,
  against which the scene figure checks its sites, and `runs/v5/data/finalize/validate_final.log`, the source of one
  number in the thesis.
- Comments, messages and some provenance fields cite the project's internal documents: sections of the experimental plan
  ("plan 10.5"), items of its amendments ("A2.9"), sections of the research logs ("V5 log 68", "M5 log 10"), numbered
  working rules ("E46") and commits of the internal history. E1, E2 and E3 on their own are the three endpoints of
  hypothesis H1 (thesis, Section 6.2).
- For this copy, comments, docstrings and messages were shortened, the study manifest no longer lists three internal
  documents, and the optional figure audits look for their scripts only in the folder that `NATURE_FIGURE_SCRIPTS`
  names. Apart from these edits the code is the final state of the internal history; most records name the commit
  they came from. The checksum that `runs/v5/posthoc/olla_outage/olla_outage.json` records for
  `configs/data/m2_munich_v5.yaml` is that of the file before four of its comments were shortened; its parsed content
  and its configuration hash (`3abc0fc1faf7`, record D1) are unchanged.

## Third-party content

The building raster in `runs/v5/report/scene_map_inputs.json` and the scene figures `runs/v5/report/figures/fig_v5_scene.*`
are derived from the Munich scene of Sionna RT, which contains OpenStreetMap data: © OpenStreetMap contributors,
available under the Open Database License (ODbL) 1.0. Table 1 of `data/processed/eesm_beta_table_v2.json` holds Sionna's
default EESM parameters (Apache License 2.0). The MIT License covers the code and the study's own records.

## Citation

Siyu Xia. *Selective Link Adaptation Using Minimal Risk Sufficient Trust States*. MSc thesis, Technical University of
Denmark, 2026.

## License

MIT; see `LICENSE`.
