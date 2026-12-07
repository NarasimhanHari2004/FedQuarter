# FedQuarter: Quartering Two-Way Communication in Federated Learning with Half-Precision Exchanges and Half as Many Rounds

**Authors:** Narasimhan H and Rhymend Uthariaraj V, School of Computer Science and Engineering (SCOPE), VIT Vellore, India

**Paper:** [`paper/FedQuarter_IEEE.pdf`](paper/FedQuarter_IEEE.pdf) (6 pages). The extended version,
[`paper/FedQuarter_IEEE_extended.pdf`](paper/FedQuarter_IEEE_extended.pdf) (8 pages), adds the full proof of
Proposition 1, a convergence theorem for FedQuarter and FedQuarter-8, and the algorithm of every configuration
without a citation.

## Abstract

In federated learning (FL), the model travels to the clients and back in every round, yet most compression methods shrink only the upload. We propose FedQuarter, a simple method that halves both the bytes per value and the number of exchanges. Both directions carry half-precision values, the server keeps the rounded model it broadcasts, and rounds are half as many but twice as long. FedQuarter therefore sends a quarter of FedAvg's two-way traffic with the same local computation and no per-client state. We test it on MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 with holdout-tuned learning rates, counting every application byte. At 25% of FedAvg's traffic, FedQuarter is more accurate than all 18 baselines and ablations, including FedPAQ, error-feedback Top-K, DGC, and FedAvg with four times fewer, four times longer rounds. It leads the closest ablation by 0.11–0.25 points and the best baseline by 0.37–1.58 points, and its final accuracy is within 0.17 points of FedAvg's. To reach preset accuracy targets, it needs 3.4–3.9 times less traffic than FedAvg. FedQuarter-8, which uploads 8-bit updates, matches it with 3/16 of the traffic; a stateful 8-bit scheme is 0.11–0.36 points more accurate but needs every client to track the server's model. The grayscale rankings hold, up to near-ties, at a better-tuned rate. With 100 clients and 10% participation, FedQuarter again beats every baseline at that budget but ends 1.38 points below FedAvg's final accuracy. Finally, we show why adaptive uplink sparsification cannot match FedQuarter.

## The method in brief

![FedQuarter: one round, and the exchanges and bytes per value of each schedule](docs/figures/fig1_architecture.png)

*Fig. 1 of the paper. (a) One FedQuarter round. (b) Exchanges and bytes per value of FedAvg, the two ablations,
FedQuarter and FedQuarter-8, with their traffic relative to FedAvg.*

FedAvg sends the model down and an update up, in 32-bit floats, in every round. FedQuarter changes two things:

1. Both directions carry IEEE half-precision (FP16) values, and the server keeps the rounded model it broadcasts
   as its state, so the server and the sites always hold the same model.
2. Each round runs twice as many local steps (2E) over half as many rounds (T/2).

Local computation is unchanged, no client keeps any state, and the two-way traffic falls to a quarter of FedAvg's.
FedQuarter-8 keeps the FP16 broadcast but uploads 8-bit updates (blocks of 512 values with one scale, stochastic
rounding) and sends 3/16 of FedAvg's traffic.

In the code, FedQuarter is the runner `major_revision/experiments/fl_review_v8.py` run as FedAvg with
`--wire_precision float16`, `--local_steps 64` and half the rounds. `fl_review_v9.py` is the same runner plus the
8-bit codec (`analysis_v4/build_runner_v9.py` builds it from v8); it runs FedQuarter-8, FedPAQ and the stateful 8-bit
scheme. Every packet is serialized and decoded, so traffic is the length of real encoded packets.

## Results at a glance

![Test accuracy against cumulative two-way traffic](docs/figures/fig2_traffic.png)

*Fig. 2 of the paper. Test accuracy against cumulative two-way traffic (mean over seeds, setup included) on
Fashion-MNIST, CIFAR-10 and CIFAR-100, and in (d) the scale check on CIFAR-100 with 100 clients and 10%
participation. Dashed lines mark 25% and 50% of FedAvg's traffic; each curve ends with its schedule.*

## Repository layout

| Path | Contents |
|---|---|
| `major_revision/experiments/` | Federated-learning runner (`fl_review_v8.py`, and `fl_review_v9.py` with the 8-bit codec), the stage launcher `run_revision.py`, and the software checks `verify_software.py` |
| `major_revision/*.json` | Experiment protocol, accuracy targets, matched retention, and the learning rates selected on client holdouts |
| `major_revision/*.py` | Model replay (`verify_models.py`) and the revision's follow-up stage (`forensic_followup.py`) |
| `analysis_v4/` | FedQuarter stages (tuning, main runs, 8-bit study, controls, rate checks), analysis, Fig. 2, the paper generator, and independent checks |
| `experiments/` | Earlier study: runner `fl_strengthened_v6.py`, its launchers and tests, and the dataset downloader |
| `strengthened_study/` | Earlier study: protocols and the learning rates selected on client holdouts |
| `strengthened_build/` | Earlier study: model replay and its classification, the ledgers of its two numerical failures and three one-example replay differences, and the per-run metrics read by the revision's launcher (`generated/`) |
| `paper_v4/` | LaTeX templates, bibliography, and IEEEtran class from which the paper is generated |
| `paper/` | Compiled papers |
| `quickstart/` | A two-run demo and a summary script |
| `docs/` | `EVIDENCE.md` (every run stage added for FedQuarter, and how its results were verified) and the paper's figures |

## Requirements

- Linux or macOS (the launchers use POSIX file locks) and Python 3.12 or 3.13
- A CPU; no GPU is needed
- PyTorch 2.15.0, torchvision 0.29.2, NumPy and Matplotlib (`requirements.txt`)
- To build the paper: TeX Live with `latexmk`, and `pdfinfo` from poppler-utils

## Setup

```bash
cd FedQuarter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiments/download_datasets.py
```

The last command downloads MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100 from public mirrors into `datasets/` and
checks every file's MD5. For smaller CPU-only PyTorch wheels, add
`--extra-index-url https://download.pytorch.org/whl/cpu` to the `pip install` line.

## Quick start: FedQuarter against FedAvg on MNIST

```bash
python analysis_v4/run_addendum.py quickstart_mnist quickstart/fedquarter_vs_fedavg_mnist.json datasets 2
python quickstart/summary.py
```

This trains FedQuarter (25 rounds of 64 local steps, FP16 both ways) and FedAvg (50 rounds of 32 local steps,
32-bit) in the paper's MNIST setting: 10 clients with a Dirichlet(0.5) label split, a 784-256-256-10 MLP, and rate
0.1 with cosine decay, seed 52. It takes about a minute on two CPU cores and prints:

```
Method        Rounds   Test accuracy   Two-way traffic  vs FedAvg
FedQuarter        25          95.93%         256.9 MiB      25.0%
FedAvg            50          96.03%        1027.4 MiB     100.0%
```

The FedQuarter run reproduces the paper's seed-52 run (95.93%). The paper's FedAvg seed-52 run came from the
earlier study's runner and reached 96.02%. Each run is saved in `major_revision/quickstart_mnist/runs/` with its manifest, its
per-round packet ledger and accuracies (`rounds.json`), and its final model. Rerunning the command reuses finished
runs.

## Reproducing the paper

### A. From the run records (minutes)

The run records (packet ledgers, per-round accuracies, manifests and saved models) are too large for this
repository and are released separately:

1. the earlier study's and the revision's records: the folders `strengthened_study/` and `major_revision/`, and
   the file `strengthened_build/model_verification.json`, of the SET_2026 record set;
2. `SET_2026_fedquarter_evidence.zip`, with every run added for FedQuarter (optional:
   `SET_2026_scale_addendum_models.zip`, the saved models of the scale runs).

Copy both into the repository root (files with the same name are identical), then build the paper:

```bash
cp -R /path/to/SET_2026/strengthened_study /path/to/SET_2026/major_revision /path/to/SET_2026/strengthened_build .
unzip -q SET_2026_fedquarter_evidence.zip -d /tmp/fq && cp -R /tmp/fq/SET_2026/. .

python -I analysis_v4/collect_runs.py . analysis_v4/runs.json
python -I analysis_v4/results.py . analysis_v4/runs.json analysis_v4/results.json
python -I analysis_v4/make_fig_v4.py analysis_v4/runs.json paper_v4/fig_traffic
python -I analysis_v4/paper_v4.py analysis_v4/results.json analysis_v4/runs.json
python -I analysis_v4/paper_v4.py analysis_v4/results.json analysis_v4/runs.json --extended
python -I analysis_v4/check_v4_independent.py . paper_v4/main.tex
```

`paper_v4.py` writes the 6-page paper to `paper_v4/main.pdf` and, with `--extended`, the 8-page version to
`paper_v4/extended/main.pdf`. Every number in the text, tables and captions is computed from the run records, and
the build stops if the data no longer support a sentence. `check_v4_independent.py` recomputes all 277 table cells
and the key statements directly from the raw run folders and compares them with the paper.

### B. From scratch (about 100 CPU-hours)

These are the commands that produced the run records, in order, from the repository root. `--workers n` (and the
environment variable `WORKERS=n` for the scripts in `analysis_v4/`) sets how many runs go in parallel; each run uses
one CPU thread. The 100-client scale stages are memory-heavy, so run them with at most two workers on an 8 GB
machine. The launchers freeze their job lists and skip finished runs, and the revision and FedQuarter stages resume
interrupted runs from checkpoints, so rerunning a command after an interruption is safe.

1. Earlier study (baselines; runner `fl_strengthened_v6.py`):

```bash
python experiments/run_strengthened_study.py --stage tune --data_dir datasets --workers 6
python experiments/run_strengthened_study.py --stage main --data_dir datasets --workers 6
python experiments/run_strengthened_stress.py --data_dir datasets --workers 6        # grayscale study, then the component study
python experiments/run_strengthened_architecture.py --data_dir datasets --workers 6
```

2. Revision (runner `fl_review_v8.py`):

```bash
python major_revision/experiments/verify_software.py
for s in tune main mechanism availability; do
  python major_revision/experiments/run_revision.py --stage $s --data_dir datasets --workers 6
done
python major_revision/experiments/run_revision.py --stage diagnostics --data_dir datasets --workers 1
for s in scale_tune scale_main; do
  python major_revision/experiments/run_revision.py --stage $s --data_dir datasets --workers 2
done
python major_revision/forensic_followup.py datasets
```

3. FedQuarter and the configurations added with it:

```bash
export WORKERS=6
for d in mnist fmnist cifar10 cifar100; do
  python analysis_v4/stacking.py tune $d && python analysis_v4/stacking.py main $d
done
python analysis_v4/run_addendum.py addendum_fedavg_seeds analysis_v4/jobs_fedavg_seeds.json datasets $WORKERS
python analysis_v4/run_addendum.py addendum_scale analysis_v4/jobs_scale_addendum.json datasets 2
python analysis_v4/run_addendum.py addendum_repro analysis_v4/jobs_repro.json datasets 1
python analysis_v4/build_runner_v9.py && python -I analysis_v4/test_v9.py datasets
for d in mnist fmnist cifar10 cifar100; do
  python analysis_v4/stacking8.py tune $d && python analysis_v4/stacking8.py main $d
done
python analysis_v4/stacking_q.py q tune mnist fmnist cifar10 cifar100       # quarter rounds alone
python analysis_v4/stacking_q.py p tune mnist fmnist cifar10 cifar100       # FedPAQ
for d in mnist fmnist cifar10 cifar100; do
  python analysis_v4/stacking_q.py q main $d && python analysis_v4/stacking_q.py p main $d
done
WORKERS=2 python analysis_v4/stacking8.py scale
WORKERS=2 python analysis_v4/stacking_q.py q scale
python analysis_v4/ratecheck.py v8 && python analysis_v4/ratecheck.py v9
python analysis_v4/ratecheck_b.py v8b && python analysis_v4/ratecheck_b.py v9b
python analysis_v4/stacking_q.py q ratecheck && python analysis_v4/ratecheck_report.py
python analysis_v4/rate03.py v8 && python analysis_v4/rate03.py v9 && python analysis_v4/stacking_q.py q rate03
WORKERS=1 python analysis_v4/ratecheck_scale.py
```

4. Verification, then the analysis commands of A:

```bash
python strengthened_build/verify_followup_models.py --data_dir datasets --workers 6
python strengthened_build/classify_verified_models.py
python major_revision/verify_models.py --data_dir datasets
python major_revision/verify_models.py --data_dir datasets --stages forensic_followup
python analysis_v4/verify_new_models.py datasets $(cd major_revision && ls -d addendum*/ | tr -d /)
python analysis_v4/check_appendix_math.py
```

The earlier study's code checks its runs against two ledgers in `strengthened_build/`: `benchmark_failures.json`
(the two runs of the CIFAR-10 MLP side study that stopped with a non-finite loss) and `replay_exceptions.json` (three
counts that replay one example apart). The first ledger also pins the console logs of the two failed runs, which are
not part of the released records, so the architecture launcher of step 1 and `verify_followup_models.py` stop with a
missing-file error unless those two logs are present. The earlier study's replay result is recorded in
`strengthened_build/model_verification.json`.

A rerun with other hardware or library versions can differ slightly from the published records; the paper is
always regenerated from whichever records are present.

## Verification

- `analysis_v4/check_v4_independent.py` recomputes every table cell and the key statements of the paper from the
  raw run folders, without the other analysis scripts.
- `analysis_v4/verify_new_models.py` checks every packet length against the byte model and reloads each saved
  final model to recount its test predictions; `major_revision/verify_models.py` does the same for the revision.
- `analysis_v4/test_v9.py` checks the 8-bit codec and that runner v9 reproduces v8's runs exactly.
- `analysis_v4/check_appendix_math.py` checks the appendix's proposition, rounding bound and convergence theorem
  numerically.
- `docs/EVIDENCE.md` lists every run stage added for FedQuarter and the outcome of each check.

## Citation

```bibtex
@misc{fedquarter2026,
  title  = {{FedQuarter}: Quartering Two-Way Communication in Federated Learning with Half-Precision Exchanges and Half as Many Rounds},
  author = {{Narasimhan H} and {Rhymend Uthariaraj V}},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

The code is released under the MIT License (see `LICENSE`). `paper_v4/IEEEtran.cls` (maintained by Michael Shell) is
distributed unmodified under the LaTeX Project Public License 1.3. The datasets are not included and remain under
their own terms.

## Acknowledgments

The authors thank Vellore Institute of Technology for supporting this work. As stated in the paper, OpenAI ChatGPT
and Codex were used to develop and revise the experiment, analysis and plotting code, run the earlier experiments and
assist earlier drafts. Anthropic Claude was used to audit the code against the paper, add the 8-bit codec to the
runner, run the later experiments, recompute every reported number from the raw run records, draw the figures, and
draft and revise the text. The authors reviewed all AI-assisted content and take full responsibility for it.
