# Evaluation framework

Each task takes one published statistical-genetics method and asks for a new implementation.
There are two ways to succeed, scored separately:

* **Track A (same answer, cheaper):** the outputs match the published tool's within the
  task's tolerance, in less time and memory.
* **Track B (same goal, better method):** the outputs may differ; they are scored against
  simulated truth with a metric fixed in advance, next to the published tool's score.

For every task this directory records what the published tool produces and costs, and what
the Falconer suite ("ours") produces and costs, measured back to back in one job on one
machine.  Those two rows are the calibration points for any new submission.

## Layout

```
eval/
  README.md
  bin/      timeit.py (time + peak memory of one command), bench.sh (SLURM job: run + score
            one task), summarize.py (table of recorded results)
  lib/      evalcore.py: table comparison, performance ratios, score.json writer
  env/      cluster.sh + one file per method family: where the published tools and their
            interpreters are on this cluster (the only site-specific files)
  setup/    scripts that stage data into data/ (provenance of every input)
  data/     inputs: public reference data and simulated data          [cluster only]
  tools/    source of the published tools, as benchmarked               [cluster only]
  suite/    frozen copy of the Falconer repository ("ours"); COMMIT has its git hash [cluster only]
  tasks/<NN_name>/
    task.md        the task: goal in plain language, published method, inputs, required
                   outputs, scoring, prior art
    reference.sh   reference.sh SET OUTDIR            runs the published tool
    ours.sh        ours.sh SET OUTDIR THREADS         runs Falconer
    score.py       score.py --set SET --submission DIR [--out score.json]
    truth/         simulation truth used by score.py (never shown to the evaluated model)
    expected/<set>/reference/   outputs, perf.tsv, run.log, score.json   [cluster only]
    expected/<set>/ours.t1/     the same for ours with 1 thread
    expected/<set>/ours.t8/     ... and 8 threads
  results/summary.md   one row per task, set and run
```

`SET` is `dev` (inputs the evaluated model may use while developing), `test` (held out:
other chromosomes / loci / genes, other random seeds and, where it matters, other genetic
architectures) or `multi` (many traits against the same reference data: the published tool
is run once per trait, or pair of traits, as it is designed to be; a submission may process
all traits in one call).  `multi` measures how the cost grows with the number of traits.  A task may define
further sets (task 08 has `survival_dev`, `survival_test` and `survival_cohort` for time-to-event traits); the
framework treats any set name the same way.

## Conventions every task follows

* `reference.sh`, `ours.sh` and a submission's `run.sh` take the same arguments and write
  the same file names into `OUTDIR`.  A submission is a directory with
  `run.sh SET OUTDIR THREADS`.
* Every command whose cost counts is wrapped as `$TI <label> $OUT/perf.tsv -- <command>`.
  Preparing inputs that both tools are simply given is done outside the timed commands.
* `score.py` writes one JSON object: `equivalence` (Track A: `pass` and per-file
  differences against `expected/<set>/reference`), `accuracy` (Track B: metrics against
  truth, with the two or three numbers that matter under `headline`), and `performance`
  (wall time, CPU time, peak memory, and ratios to the published tool).  Scoring the
  reference run itself gives the published tool's accuracy.
* **Data formats.**  Inputs are staged in the format the published tool reads.  Where the
  suite has a faster or more compact format of its own (packed TWAS weight panel, binary
  caches of reference LD Scores, genotypes as a factor of the LD matrix, ...), the same data
  are also staged in that format under `data/<family>/native/`; the one-time conversion is
  timed into `data/<family>/native/prep.tsv`, outside each run's `perf.tsv`, and each
  `task.md` has a "Data formats" section with the sizes and the conversion cost.  Ours is
  benchmarked on the native format.
* The published tool is run with one thread; ours with one and with eight.
* Tasks are sized so that the published tool finishes a set in well under 30 minutes.
* Nothing in `score.py` needs judgement: tolerances and metrics are stated in `task.md`.

## Running

```bash
# record the published tool and ours for one task (both sets), then score
sbatch -p debug --exclusive --mem 64G -t 30:00 -J ev_01 -o $EVAL/logs/%x.%j.out $EVAL/bin/bench.sh 01_ldscore
# score a new submission's output directory
python3 tasks/01_ldscore/score.py --set dev --submission /path/to/outdir
# re-score every recorded run and rewrite results/summary.md
sbatch -p debug -n 1 -c 4 --mem 16G -t 30:00 -o $EVAL/logs/rescore.%j.out $EVAL/bin/rescore.sh
```

## Tasks

| task | published method | Track A (same output) | Track B metric (against truth) |
|---|---|---|---|
| `01_ldscore` | `ldsc.py --l2` | LD Scores within one unit of the last printed digit | not applicable |
| `02_ldsc_regression` | `ldsc.py --h2 / --rg` (v1.0.1) | estimates and standard errors as printed | bias, RMSE and standard-error calibration of heritability and genetic correlation |
| `03_mesc` | MESC | `--h2med` from fixed expression scores; the individual-level expression-score step is informational (MESC does not reproduce itself) | bias and RMSE of mediated heritability, each tool using its own expression scores |
| `04_sldp` | SLDP (Python 3 port) | z-scores and empirical p-values with the heritability and seed fixed | false-positive rate for null annotation-trait pairs, power for true ones |
| `05_twas_weights` | FUSION `compute_weights` | heritability gate and estimate, top1 / enet / blup weights (lasso informational: PLINK's penalty is random) | out-of-sample r2 with the true genetic expression |
| `06_twas_assoc` | FUSION `assoc_test`, `post_process` | TWAS and conditional statistics as printed | power for causal genes, false-positive rate far from them |
| `07_focus` | FOCUS (pyfocus 0.803) | gene posterior probabilities and credible sets | calibration of the posterior probabilities on gene-level simulations |
| `08_greml` | MPH 0.55.1 (REML; no current GCTA is installed on the cluster) | variance components within half a standard error, standard errors, log-likelihood | bias, RMSE and standard-error calibration of heritability |
| `09_susie` | susieR 2.0.0 | PIPs, credible sets (identical up to variants in perfect LD) | PIP calibration, credible-set coverage and power |
| `10_coloc` | coloc 6.0.3 (`coloc.abf`, `coloc.susie`) | posterior probabilities of H0-H4 | shared vs distinct causal variant calls |
| `11_prscs` | PRS-CS (`PRScs.py`) | posterior effect sizes: same chain, or statistically the same sampler | prediction r2 in held-out individuals |
| `12_impute` | RAISS 4.0.1 | imputed Z and predicted r2 | accuracy and calibration on hidden variants of real and simulated GWAS |
| `13_smr` | SMR 1.3.1 (`smr --smr`) | `.smr` tables: SMR and HEIDI statistics per probe | power for genes whose expression and trait share a causal variant, HEIDI rejection of linkage, false positives among null genes |
| `14_magma` | MAGMA v1.10 | `.genes.out`, `.genes.raw`, `.gsa.out` | false-positive rate of null genes and random gene sets, power for causal genes and enriched sets |
| `15_pops` | PoPS (`pops.py`, FinucaneLab) | gene scores, feature coefficients, marginal feature statistics | prediction of a simulated feature-driven gene signal with chromosomes left out; recovery of the causal features |

The recorded numbers are in `results/summary.md`.

## Known limits of the current tasks

* **Ours does not pass Track A everywhere, by design.**  `05_twas_weights`: the suite no
  longer emulates FUSION's helper programs digit for digit; it is level on Track B.
  `03_mesc` step 1 and `04_sldp` with our default heritability estimator differ from the
  published tools in the same way; the recorded runs fix those inputs (see each `task.md`).
* **Tasks where reference and ours give the same Track B numbers** (01, 02, 04, 06, 07, 09,
  10, 11) only discriminate a genuinely different method; that is what Track B is for.
* **Small truth sets.**  Several Track B metrics rest on tens of traits or a handful of true
  signals (04 power, 08 coverage, 09 high-PIP calibration); treat small differences as noise.
* **Simulation caveats** are stated in each `task.md` (for example the TWAS association
  simulator leaks signal to distant genes, so its false-positive rate is only meaningful
  relative to FUSION's).
* **Kernels.**  The suite compiles its C kernels on first use into `suite/`; they are built
  before any timed run so that compilation is never inside a recorded time.

## What is not here yet

The published tools run from site installs (`env/*.sh`): Python 2.7 for ldsc and MESC, R
with FUSION's dependencies, PLINK, GEMMA, pyfocus, MPH, susieR and coloc, PRS-CS.  To run the evaluation
elsewhere they have to be packaged (a container per method family); `tools/` has their
sources and each `env/*.sh` lists what is needed.
