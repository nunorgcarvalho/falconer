# Raw results

`timings.tsv` — one line per program run, appended by `bench/cluster/timeit.py`
(wall, user and system seconds, peak resident memory in MB, exit code, host, CPUs
allocated). Labels are `<tool>.<cohort>.<GRM set>.<trait(s)>.<run label>.t<threads>`:

* tool: `mph` or `fast` (fastgreml); `mph.make_grm.*` are the GRM constructions.
* cohort: `s5k`, `s20k`, `s40k`, `s100k` (simulated; number of individuals), `qtlmas`
  (MPH's example data).
* GRM set: `all` (1 GRM), `ld` (6, LD/MAF bins), `g` (10, random SNP sets), `g5` (first 5
  of those), `chr` (22), `h` (4).
* run label: `chol.pairN` / `pcg.pairN` / `pairN` are the paired same-node runs of
  `bench/cluster/pair.sh`; `many`, `each_chol`, `each_pcg`, `each_exact` are the ten-trait
  runs of `bench/cluster/many.sh`; `*.clean` the n = 100k runs.
* host `node-002` is the node that was reserved exclusively; all other hosts
  were shared with other jobs. The file is a log of every run made during development,
  including early ones with a slower code version and runs on heavily loaded nodes
  (load averages of 30–65), so the same label can appear several times with different
  times. The README tables use the exclusive-node rows and, for the "shared nodes"
  columns, the two-repeat runs made between 13:00 and 13:15 on 2026-11-21.
* a non-zero exit code marks a failed run (two fastgreml runs were killed when the
  kernel library was recompiled underneath them).

`accuracy_vs_exact_s20k_ld.txt` — output of `bench/accuracy_table.py`.

`nongaussian_vs_truth.txt` — output of `bench/glmm_table.py`: the ten binary and ten
survival traits of the 5k and 20k cohorts, simulated values against REML on the marginal
working response (`reml`, one GRM; `reml6`, six GRMs, total) and PQL (`pql`, `pql6`).
`nongaussian_pql_linear_vs_truth.txt` — the earlier table for the same traits: PQL
(logit, probit, Cox), the linear model with liability transformation, and REML on the
quantitative versions.

`pql_mechanism.txt` — output of `bench/pql_mechanism.py` (laptop, dense numpy): the PQL
REML score split into its diagonal and pair parts.

`bias_vs_nm/` — `bench/bias_vs_nm.py` at n = 10,000: `reml.*` (20 traits per model and
value of M, REML on the marginal working response), `reml2.*` (40 further Cox traits at
the two largest M, another seed), `res.*` (the same simulated traits as `reml.*`: PQL on
the first 5 per model; its `pcgc` rows are from a moment estimator that is no longer part
of the package), `summary.tsv` (written by `bench/glmm_summary.py`; the README table).
`local_n2500_m16000.tsv`, `local_n5000_m32000.tsv`: the same experiment at smaller n on a
laptop (standard-error calibration of the Cox model at n/M = 0.16).

`case_control/` — `bench/case_control.py`: `prev0.02.*` prevalence 2%, n = 8,000,
M = 16,000, ten samples per h² (methods `reml` = `--binary probit --prevalence`, `reml0`
= ascertainment ignored, `lee` = linear REML + liability transformation, `start` = the
pair-moment starting value of `reml`, `pql` = three samples from an earlier run on the
same simulated samples); `local_prev0.05_n4000_m*.tsv`: prevalence 5%, n = 4,000, three
values of M (laptop).
`coxmm_vs_nm/` — `bench/coxmm_vs_nm.py`: COXMM, PQL and REML at n = 3,000.

The binary / survival runs were made on 2026-11-21 on `node-002`, several
analyses side by side, so their timings are indicative only.
