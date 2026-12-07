# FedQuarter paper: run records and analysis (merge into the SET_2026 repository)

Unzip `SET_2026_fedquarter_evidence.zip` at the parent of `SET_2026/`; files land in their normal
places. The saved final models of the fifteen new 4.3M-parameter scale runs (17 MB each) are in the separate
`SET_2026_scale_addendum_models.zip`, unzipped the same way; the twelve earlier scale models are in the
`SET_2026_scale_models.zip` delivered with the previous version. Restart checkpoints, locks, and console
logs are not included.

## What FedQuarter is in the code

FedQuarter is the unmodified runner `major_revision/experiments/fl_review_v8.py`
(sha256 `c941a9be…`, checked against every manifest) run as FedAvg with
`--wire_precision float16`, `--local_steps 64`, and half the rounds. `analysis_v4/run_addendum.py`
applies these as argument overrides after the revision's own argument builder
(`run_revision.arguments`); nothing in the runner changes. In the runner, the server encodes the global
model in FP16, keeps the decoded broadcast as its state (`state["global"] = downloaded + beta * aggregate`,
beta = 1 for FedAvg), and the FP16 encoder raises on overflow or non-finite values.

## The 8-bit study: runner v9

`major_revision/experiments/fl_review_v9.py` is built from the frozen v8 runner by
`analysis_v4/build_runner_v9.py`, which applies a fixed list of edits that each must match exactly once
and adds only an int8 codec: blocks of 512 values with one float32 scale (max|x|/127), stochastic
rounding on the uplink (seeded per run, round, and client, separate from the training streams), and,
for `--wire_precision int8`, an error-compensated delta downlink against a reference every client tracks
(full participation only). `--uplink_int8` quantizes only the uplink. `analysis_v4/test_v9.py` checks the
codec, reruns five recorded configurations under v8 and v9 (identical packets, accuracies, and final
models), and checks that an interrupted int8 run resumes to the identical result; its report is
`major_revision/verification/runner_v9_check.json`. Only the 8-bit runs use v9; every manifest records the
runner's sha256, and the replay script reloads each model with the runner that produced it.

## Runs added after the authors' ledger

| Stage | Runs | Notes |
|---|---|---|
| `major_revision/main` (frozen protocol) | 19 CIFAR-100 jobs that had never finished | Launched by `run_revision.py --stage main`; `index.json` records 88 of 88 jobs. |
| `major_revision/addendum_tune_{mnist,fmnist,cifar10,cifar100}` | 6 per dataset | FedQuarter and Matched-EF with an FP16 downlink; holdout-only selection (seed 1001, 20 periods of 32 steps); result in `addendum_selection.json`. |
| `major_revision/addendum_main_{mnist,fmnist,cifar10,cifar100}` | 10 per dataset | Same two configurations, seeds 52–56. |
| `major_revision/scale_tune`, `scale_main` (frozen protocol) | 3 + 9 | CIFAR-100, 3072–1024–1024–100 MLP (4.3M parameters), 100 clients, 10% participation; FP16 alone, Fixed-10-EF, GA-TopK-GW; rate 0.1, the best of {0.01, 0.03, 0.1} for Fixed-10-EF on client holdouts (`scale_selection.json`), shared by all methods. |
| `major_revision/addendum_scale` | 9 | FedQuarter, FedAvg, and half rounds alone in the same scale setting, rate 0.1, seeds 92–94 (`analysis_v4/jobs_scale_addendum.json`). |
| `major_revision/addendum_repro` | 1 | Rerun of a recorded Fashion-MNIST FP16 run on the second machine: identical packet lengths, per-round accuracy within 0.08 points. |
| `major_revision/addendum_fedavg_seeds` | 8 | FedAvg seeds 55–56 on all four datasets (runner v8, same arguments as the earlier FedAvg runs), so every paired comparison with FedAvg uses five seeds. |
| `major_revision/addendum8_tune_{mnist,fmnist,cifar10,cifar100}` | 6 per dataset | 8-bit study (runner v9): FedQuarter-8 (FP16 downlink, stochastic 8-bit uplink, half the rounds) and the stateful 8-bit two-way scheme (error-compensated 8-bit delta downlink, full schedule); same holdout tuning; result in `addendum8_selection.json`. |
| `major_revision/addendum8_main_{mnist,fmnist,cifar10,cifar100}` | 10 per dataset | Same two configurations, seeds 52–56. (The CIFAR-100 stage was interrupted twice, by the session's two-hour job limit and by a workspace restart, and resumed from its checkpoints; `test_v9.py` checks that resumption is bit-identical.) |
| `major_revision/addendum8_scale` | 3 | FedQuarter-8 in the 100-client scale setting, rate 0.1, seeds 92–94 (`analysis_v4/stacking8.py scale`). |
| `major_revision/addendum_ratecheck`, `addendum8_ratecheck` | 38 + 8 | Rate check one step above each grid (`analysis_v4/ratecheck.py`): the ten configurations behind the conclusions (FedQuarter, FedQuarter-8, the stateful 8-bit scheme, the three ablations, FedAvg, Matched-EF, Fixed-10-EF, Scheduled-EF) at 0.3 on MNIST and Fashion-MNIST and at 1.0 on CIFAR-10/100, same holdout protocol (seed 1001, 20 periods); plus six calibration reruns at the selected rates (FedAvg on all four datasets, Fixed-10-EF and Scheduled-EF on MNIST). All CIFAR runs at 1.0 diverged; on the grayscale tasks 0.3 beat 0.1 for all ten. |
| `major_revision/addendum_ratecheck_b`, `addendum8_ratecheck_b` | 16 + 4 | Grayscale rate 1.0 for the same ten configurations (`analysis_v4/ratecheck_b.py`); all diverged, so 0.3 is the best rate of the extended grid for every one. `analysis_v4/ratecheck_report.py` summarizes both steps in `major_revision/ratecheck.json`. |
| `major_revision/addendum_rate03`, `addendum8_rate03` | 70 + 20 | The grayscale comparisons rerun at 0.3 (`analysis_v4/rate03.py`): nine configurations (the ten above without Scheduled-EF, which trails Matched-EF and Fixed-10-EF there), seeds 52–56, jobs identical to the main-run jobs except for the rate (reported in the text of Section VI-E; the rate-0.3 table was dropped to keep six pages). |
| `major_revision/addendum_scale_ratecheck` | 1 | The scale protocol's tuning job (Fixed-10-EF, which sets the shared rate) at 0.3, one step above {0.01, 0.03, 0.1} (`analysis_v4/ratecheck_scale.py`). Two attempts that ran beside the scale runs were killed by the out-of-memory killer (`index_attempt{1,2}_oom_killed.json`); it was then rerun alone, resuming from its checkpoint. |
| `major_revision/addendumq_tune`, `addendumq_main_{mnist,fmnist,cifar10,cifar100}` | 12 + 20 | Quarter rounds alone, the control for the 25% budget: FedAvg with 32-bit exchanges, 128 local steps, and floor(T/4) rounds (12 on MNIST and Fashion-MNIST, 25 on CIFAR-10/100), frozen v8 runner (`analysis_v4/stacking_q.py q`); same holdout tuning (seed 1001, 20 periods; `addendumq_selection.json`); seeds 52–56. (The CIFAR-10 stage was interrupted once, by the session's two-hour job limit, during seed 56, and resumed from its round-20 checkpoint; the runner's resumption is the one `test_v9.py` checks for bit-identical results.) |
| `major_revision/addendump_tune`, `addendump_main_{mnist,fmnist,cifar10,cifar100}` | 12 + 12 | FedPAQ: runner v9's stochastic 8-bit uplink, 32-bit downlink, 64 local steps, T/2 rounds (`stacking_q.py p`); same holdout tuning (`addendump_selection.json`); seeds 52–54, as for most baselines. |
| `major_revision/addendumq_ratecheck`, `addendumq_rate03` | 6 + 10 | Quarter rounds alone one and two steps above its grid (0.3 and 1.0 on MNIST and Fashion-MNIST, 1.0 on CIFAR-10/100; summarized with the others by `ratecheck_report.py`) and its grayscale reruns at 0.3, seeds 52–56. |
| `major_revision/addendumq_scale` | 3 | Quarter rounds alone in the 100-client scale check (25 rounds of 128 steps), rate 0.1, seeds 92–94. |

To rerun a dataset's FedQuarter stages: `DATA_DIR=<datasets> python analysis_v4/stacking.py tune <dataset>`,
then `... main <dataset>`; the analysis below picks the stages up automatically.

## Reproduce every number in the paper

```
cd SET_2026
python -I analysis_v4/collect_runs.py . analysis_v4/runs.json
python -I analysis_v4/results.py . analysis_v4/runs.json analysis_v4/results.json
python -I analysis_v4/make_fig_v4.py analysis_v4/runs.json paper_v4/fig_traffic
cp IEEEtran.cls paper_v4/
python -I analysis_v4/paper_v4.py analysis_v4/results.json analysis_v4/runs.json
```

Fig. 1 (the architecture figure) is a TikZ drawing inside `paper_v4/main_template.tex`; it is schematic, and the
traffic ratios in its panel (b) are those of equation (2). Fig. 2 is drawn by `make_fig_v4.py` from the run records.

Table II (traffic to target) uses the accuracy targets of `major_revision/protocol.json`, which were fixed
before any of these runs. Each row uses the highest target that every FedAvg seed reaches; a configuration's
entry is the mean over its seeds of the cumulative two-way bytes (setup included) at its first evaluation at
or above that target, and a configuration with a failed seed or a seed that never reaches the target gets no
entry. The Best column is the least such traffic among the baselines of Table I (FedAvg aside).

`paper_v4.py` fills `paper_v4/main_template.tex`: every number in the prose, tables, and captions is
computed from the run records there, and assertions stop the build if the data no longer support a
sentence (for example, if FedQuarter were not the most accurate configuration at the 25% budget).
`analysis_v4/facts.json` lists the computed values. `collect_runs.py` recomputes all byte totals from
the per-round packet ledgers and checks them against each run's recorded total.

Extended version (8 pages): `python -I analysis_v4/paper_v4.py analysis_v4/results.json analysis_v4/runs.json --extended`
writes `paper_v4/extended/main.tex` from the same template plus `paper_v4/appendix_template.tex`. It cites the
published baselines in Table I and Section V and adds Appendix A (proof of Proposition 1), Appendix B (a convergence
theorem for FedQuarter and FedQuarter-8, with proof), and Appendix C (the algorithms and settings of every
configuration without a citation). Before writing Appendix C, the script checks each stated setting (proximal
coefficient, retentions, gap temperature, wire formats, 8-bit block size, and the DGC, PRIOR, and FedDST parameters)
against the manifests of the Table I runs. `analysis_v4/check_appendix_math.py` checks the appendix numerically:
the Jacobian and stability threshold of Proposition 1 by finite differences and iteration, the binary16 rounding
bound against numpy float16, unbiasedness and variance of the runner's 8-bit code, and the drift lemma and the
theorem's bound on quadratic clients with Gaussian gradient noise (all pass).

Budget rule: the last evaluated test accuracy whose cumulative two-way traffic (setup included) is at
most 25% or 50% of FedAvg's full-schedule traffic, without interpolation. Because 24-byte packet headers
and the 8-bit block scales do not shrink with precision, the last rounds of FedQuarter, FP16 alone, and
the stateful 8-bit scheme end just past those budgets (by at most 0.20% of FedAvg's traffic), so their budget
scores come from their next-to-last evaluations; the paper states this.

## Verification

`analysis_v4/verify_new_models.py DATA_DIR STAGE…` audits every packet length against the byte
model and reloads each saved final model to recount test (or tuning-holdout) predictions; results
are in `major_revision/verification/models_addendum.json` (394 models: every finished run added after
the authors' ledger, including the scale runs, the 8-bit runs, the FedAvg seeds, the rate-check and
rate-0.3 runs, the quarter-rounds and FedPAQ runs, and the cross-machine rerun, plus five CIFAR-10 benchmark models that the authors' ledger
had not replayed; runs that ended in a numerical failure have no final model). Every replayed count
matched exactly.
`analysis_v4/check_v4_independent.py` recomputes every cell of the paper's three tables (accuracy at the
budgets, traffic to target, and the scale check) directly from the raw run folders and the protocol file, without
the other analysis scripts, and compares them with `main.tex` (all 277 cells match, bold entries included for the
traffic table). It also recomputes the rate-check numbers quoted in the setup (holdout gains at 0.3, divergence of
every run at 1.0, and the cross-machine calibration) from the raw tuning folders and stage indexes, and the
traffic-to-target and rate-0.3 statements of the results (factors, ranks, paired counts, and intervals) and the
statements about the two 25%-budget controls (quarter rounds alone and FedPAQ) from the raw runs. It runs on both versions of the paper; the extended version's tables are identical.
Together with the authors' ledger (`verification/models.json`) and the earlier cohort's ledger
(`strengthened_build/model_verification.json`), the paper reports the replay counts for the runs on
the datasets it covers.

## Environment of the new runs

CPU only, PyTorch 2.15.0 (PyPI build), torchvision 0.29.2, Python 3.13, one thread per worker, two
workers. Earlier runs: PyTorch 2.15.0+cpu, Python 3.12. Every manifest records its environment.
Datasets: Fashion-MNIST from the official zalandoresearch GitHub repository; MNIST (the four official
`.gz` files) and the CIFAR-10 and CIFAR-100 python archives supplied by the authors. Every file's MD5
matched the official value, and the dataset hashes (`dataset_sha256`) in the new manifests equal those
of the authors' earlier runs on the same datasets.
