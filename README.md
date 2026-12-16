# How Many Demonstrations Does ACT Need? A Pre-Registered Demonstration-Efficiency Curve on PushT

Final project for the OMSCS Physical AI seminar. The full write-up is in
[`report/main.pdf`](report/main.pdf) (NeurIPS format, LaTeX source in [`report/`](report/)).

## What this project is about

Behavior cloning needs human demonstrations, and each one has to be recorded by teleoperation. This project asks
**how the closed-loop performance of an imitation-learning policy changes as the number of demonstrations grows**,
and reports that curve with variance across random seeds rather than a single number.

- **Policy:** ACT (Action Chunking with Transformers), LeRobot 0.7.0 implementation, default settings except
  `n_action_steps = 10`.
- **Task:** PushT in simulation (`gym-pusht`), dataset `lerobot/pusht` (206 human demonstrations).
- **Independent variable:** number of training demonstrations, N ∈ {10, 25, 50, 100, 196}.
- **Seeds:** 3 training seeds per N (15 runs in total).
- **Metrics:** success rate (episode reaches ≥ 95% coverage) and mean max coverage reward, measured by closed-loop
  rollouts on 200 fixed test start states per model.

### Main result (test set, last checkpoint at 40k steps, mean ± SD over 3 seeds)

| N | Success (%) | Max reward |
|---:|---:|---:|
| 10 | 0.5 ± 0.5 | 0.213 ± 0.024 |
| 25 | 1.3 ± 1.4 | 0.269 ± 0.042 |
| 50 | 3.7 ± 1.6 | 0.440 ± 0.035 |
| 100 | 7.2 ± 3.2 | 0.436 ± 0.026 |
| 196 | 11.8 ± 1.5 | 0.559 ± 0.012 |

Success rises across the whole range but stays low in absolute terms. The rise from N=10 is robust (H1), but the
size of each individual step is uncertain with three seeds. See the report for the hypothesis outcomes, the
seed-aware comparisons, and the limitations.

## Experimental design

The design was fixed in a pre-registration ([`docs/preregistration.md`](docs/preregistration.md)) before the first
run. All settings live in one file, [`configs/experiment.yaml`](configs/experiment.yaml).

- **Held-out demonstrations.** 10 demonstrations are drawn once (`numpy.random.default_rng(0)`) and never used for
  training. They are only used to measure the offline action error (`val_l1`) of each checkpoint.
- **Training subsets.** For seed *s*, the other 196 demonstrations are shuffled with `default_rng(s)` and the first N
  are used. Subsets are therefore nested within a seed (the N=25 set contains the N=10 set) and differ across seeds.
  At N=196 all three seeds use the same demonstrations, so seed variance there comes from training only.
  Defined in [`scripts/subsets.py`](scripts/subsets.py).
- **Fixed training budget.** 40,000 steps, batch size 8, for every N; checkpoints every 5,000 steps;
  deterministic cuDNN.
- **Evaluation.** Checkpoints at 10k, 20k and 40k steps are evaluated closed-loop on two sets of start states:
  a **test set** (env seeds 1000–1199, 200 episodes; all reported numbers) and a **selection set**
  (seeds 2000–2049, 50 episodes; used only to pick a "best checkpoint" reference). The primary result is the last
  checkpoint on the test set. Evaluation runs on the CPU with a fixed 6 threads, which makes it bit-reproducible.
- **Chance baselines.** A random-action policy and a "stay in place" policy evaluated on the same test start states.
- **Hypotheses (pre-registered).**
  - **H1:** success increases with N (N=50 > N=10 and N=100 > N=10). *Supported.*
  - **H2:** seed-to-seed spread is larger at small N. *Not supported.*
  - **H3:** N=10 overfits before 40k while N=100 does not. *Not supported.*
  - **H4:** reward is above chance for N ≥ 50. *Supported.*
- **Statistics.** Hierarchical bootstrap (resample seeds, then episodes) for per-N intervals; paired bootstrap over
  start states for differences between N; 10,000 resamples, bootstrap seed 0
  ([`scripts/analyze.py`](scripts/analyze.py)).
- **Post-hoc supplement (not pre-registered).** The N=196 runs were still improving at 40k, so they were resumed to
  80k steps ([`docs/supplement_80k.md`](docs/supplement_80k.md)). Every deviation from the pre-registration is
  logged at the end of `docs/preregistration.md`.

## Environment

Tested on Windows 11 with an NVIDIA RTX 4070 SUPER (12 GB), Intel Core i5-14400F and 32 GB RAM.

| Component | Version |
|---|---|
| Python | 3.12.16 (conda-forge) |
| PyTorch / torchvision | 2.14.0 / 0.29.0, CUDA 13.0 build |
| LeRobot | 0.7.0 (`pusht`, `training`, `evaluation` extras) |
| gym-pusht / gymnasium | 0.1.8 / 1.4.0 |
| NumPy | 2.2.6 |
| FFmpeg | 7.x (conda-forge; needed to decode the dataset videos) |
| SciPy / Matplotlib | 1.18.1 / 3.11.2 (analysis and figures only) |

Exact versions of every package are pinned in [`requirements-lock.txt`](requirements-lock.txt) and
[`environment.yml`](environment.yml). Setup from scratch:

```bash
conda create -y -n lerobot --override-channels -c conda-forge --strict-channel-priority python=3.12 "ffmpeg=7"
conda activate lerobot
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-lock.txt
```

Install Python and FFmpeg together from conda-forge only. Mixing channels gave an FFmpeg that crashed on Windows
(see [`docs/environment_setup.md`](docs/environment_setup.md)). The dataset is downloaded from the Hugging Face Hub
on first use.

## How to reproduce

All commands run from the repository root with the environment activated.

### 1. Re-create every number, table and figure from the logged results (minutes, no GPU)

The per-episode evaluation results of all runs are committed under `outputs/`, so the analysis can be rerun
without training anything:

```bash
python scripts/aggregate.py            # rebuild results.csv, episodes.csv, ... from outputs/runs/*
python scripts/analyze.py              # summary.csv, summary.tex, report_numbers.json (H1-H4 decisions)
python scripts/analyze_supplement.py   # 80k supplement: outputs/supplement_80k/supplement_numbers.json
python scripts/plot_results.py         # all figures -> outputs/figures/ (PDF + PNG)
```

These scripts are deterministic. Rerunning them reproduces the committed CSV, JSON and PNG files byte for byte
(PDFs differ only in their embedded creation date). The one exception is the qualitative figure
(`outputs/figures/qualitative.*`): it is drawn from evaluation videos, which are not committed, so on a fresh clone
`plot_results.py` skips it with a note. The committed copy is kept.

### 2. Re-run the experiments from scratch (about 9.5 hours on the hardware above)

Model checkpoints and videos are not committed because they are too large, so the experiments themselves must be
rerun:

```bash
python scripts/collect_env.py                          # record versions and hardware -> outputs/env_info.json
python scripts/check_subset.py                         # build and verify the held-out set and training subsets
python scripts/chance_baseline.py                      # random / stay-in-place baselines on the test start states
python scripts/run_experiments.py --smoke              # optional: 2 tiny runs (~minutes) to check the pipeline
python scripts/run_experiments.py --include-extension  # all 15 runs (N = 10, 25, 50, 100, 196 x 3 seeds), ~8 h
python scripts/run_supplement.py                       # post-hoc: resume N=196 from 40k to 80k steps, ~1.5 h
```

Then run the four analysis commands from step 1. `run_experiments.py` trains run k+1 on the GPU while it evaluates
run k on the CPU. It can be interrupted and restarted: finished runs are skipped. Use `--only n10_s1` for a single
run and `--serial` to disable the overlap; overlapped and serial runs give identical results. Each run records the
git commit and whether the working tree was clean in `outputs/runs/<run>/manifest.json`.

Training uses deterministic cuDNN, so the same seed and hardware give the same weights. On different GPU hardware
the numbers may differ slightly. Evaluation is on the CPU with a fixed thread count and is bit-reproducible.

### 3. Build the report

```bash
bash report/sync_assets.sh     # copy figures and summary.tex from outputs/ into report/
cd report && latexmk -pdf main.tex
```

`main.tex` uses `neurips_2024.sty` if it is present (download it from the NeurIPS 2024 style files) and otherwise
falls back to a similar layout.

## Repository layout

```
configs/experiment.yaml    every experiment setting (single source of truth)
scripts/
  run_experiments.py       main runner: train -> offline val -> closed-loop eval -> aggregate
  run_supplement.py        80k supplement for N=196 (resumes the main runs)
  subsets.py               held-out set and per-seed training subsets
  check_subset.py          verifies the subsets
  chance_baseline.py       chance-level baselines
  offline_val.py           offline action error (val_l1) of each checkpoint
  parse_logs.py            training log -> train_curve.csv
  aggregate.py             run directories -> summary tables
  analyze.py               pre-registered statistical analysis
  analyze_supplement.py    analysis of the 80k supplement
  plot_results.py          all figures
  collect_env.py           environment and hardware record
  lerobot_train_win.py     lerobot-train launcher (Windows: no symlink privilege needed)
  lerobot_eval_det.py      lerobot-eval launcher with deterministic cuDNN
  common.py                shared helpers
outputs/
  runs/<n>_<seed>/         per run: manifest.json, configs, logs, train/val curves, eval results
  supplement_80k/          the 80k supplement, same layout
  results.csv, episodes.csv, checkpoint_results.csv, summary.csv, report_numbers.json, figures/, ...
docs/                      planning documents (in Chinese): pre-registration, implementation, output data,
                           testing and verification, environment setup, supplement
report/                    LaTeX source, bibliography, figures and the compiled PDF
```

## AI assistance

Claude Code (Anthropic, Claude Opus 5.5) wrote the experiment, analysis and plotting scripts, turned the author's
experimental design into the planning documents, ran the experiments and drafted the report, which the author
rewrote and revised. ChatGPT (OpenAI, GPT-6.2 Sol) was used for planning discussions and for reviewing the design
and the report. Details are in the reproducibility statement (Appendix A of the report).
