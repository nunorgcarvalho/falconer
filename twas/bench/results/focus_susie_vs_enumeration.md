# `fasttwas focus`: enumeration (FOCUS) vs `--finemap susie`

Cluster, 2026-11-22 (`bench/slurm/suite_focus.sh`, `bench/sim_focus_modes.py`).

## Gene-level simulation on real correlation structure

`sim_focus_modes.py --reps 200 --ncp 30 [--prior-mult 5] -- PRAD.sumstats.gz 1000G.EUR. CMC.EUR.db --locations 37:EUR --prior-prob gencode37`:
the predicted-expression correlation matrix of every region fine-mapped in the PRAD / CMC
run is captured (104 regions captured (99 with >= 2 gene models; genes per region: median 7, max 24)); in each replicate every
gene is causal with the run's prior probability (x1 or x5), causal effects are N(0, 30) on
the z scale and z ~ N(R lambda, R).  "fraction causal by PIP bin" is calibration: the
fraction of genes in the bin that are causal, with the bin's mean PIP in parentheses.

19800 simulated regions, 153000 gene models, 4165 causal; effect variance 30 on the z scale; prior x 1

| method | sum of PIPs / causal genes | causal with PIP > 0.5 | causal with PIP > 0.9 | non-causal with PIP > 0.5 | non-causal with PIP > 0.9 | fraction causal among PIP > 0.9 | fraction causal by PIP bin: <0.01, 0.01-0.1, 0.1-0.5, 0.5-0.9, >0.9 (mean PIP in bin) | seconds |
|---|---|---|---|---|---|---|---|---|
| enumeration (FOCUS, max 3 genes) | 1.14 | 2233 | 1875 | 167 | 16 | 0.992 | 0.006 (0.005), 0.015 (0.024), 0.184 (0.197), 0.703 (0.699), 0.992 (0.992) | 1.7 |
| susie, prior per gene, variance estimated | 0.92 | 2083 | 1765 | 52 | 6 | 0.997 | 0.007 (0.001), 0.015 (0.027), 0.273 (0.204), 0.874 (0.703), 0.997 (0.993) | 18.2 |
| susie, prior per effect, variance estimated | 2.62 | 2416 | 1974 | 505 | 21 | 0.989 | 0.008 (0.000), 0.008 (0.067), 0.024 (0.188), 0.477 (0.646), 0.989 (0.992) | 18.4 |
| susie, prior per gene, variance = total chi-square | 1.00 | 1982 | 1759 | 38 | 6 | 0.997 | 0.004 (0.005), 0.018 (0.023), 0.348 (0.182), 0.875 (0.733), 0.997 (0.993) | 14.5 |
| susie, prior per gene, variance = 50 | 0.78 | 1989 | 1759 | 37 | 7 | 0.996 | 0.005 (0.004), 0.036 (0.024), 0.425 (0.187), 0.885 (0.722), 0.996 (0.993) | 14.3 |

19800 simulated regions, 153000 gene models, 17057 causal; effect variance 30 on the z scale; prior x 5

| method | sum of PIPs / causal genes | causal with PIP > 0.5 | causal with PIP > 0.9 | non-causal with PIP > 0.5 | non-causal with PIP > 0.9 | fraction causal among PIP > 0.9 | fraction causal by PIP bin: <0.01, 0.01-0.1, 0.1-0.5, 0.5-0.9, >0.9 (mean PIP in bin) | seconds |
|---|---|---|---|---|---|---|---|---|
| enumeration (FOCUS, max 3 genes) | 1.12 | 10015 | 8117 | 963 | 61 | 0.993 | 0.057 (0.006), 0.030 (0.040), 0.132 (0.190), 0.678 (0.688), 0.993 (0.992) | 1.7 |
| susie, prior per gene, variance estimated | 0.90 | 8861 | 7535 | 253 | 27 | 0.996 | 0.034 (0.000), 0.030 (0.054), 0.187 (0.190), 0.854 (0.703), 0.996 (0.993) | 19.9 |
| susie, prior per effect, variance estimated | 1.78 | 11554 | 8539 | 12058 | 106 | 0.988 | 0.034 (0.000), 0.049 (0.040), 0.060 (0.345), 0.201 (0.610), 0.988 (0.993) | 19.4 |
| susie, prior per gene, variance = total chi-square | 0.92 | 8480 | 7456 | 187 | 27 | 0.996 | 0.011 (0.007), 0.038 (0.037), 0.234 (0.180), 0.865 (0.724), 0.996 (0.994) | 15.1 |
| susie, prior per gene, variance = 50 | 0.77 | 8482 | 7469 | 173 | 26 | 0.997 | 0.011 (0.007), 0.045 (0.029), 0.393 (0.190), 0.873 (0.724), 0.997 (0.994) | 14.9 |

The default of `--finemap susie` is "prior per gene, variance estimated".  "prior per
effect" (every one of the L effects gets the full per-gene prior) is not offered: it is
badly miscalibrated.  Seconds are for all simulated regions (one thread).

## Real data (PRAD GWAS, CMC brain panel, 22 chromosomes)

770 gene models in 104 regions (median 6 per region, max 24): PIP correlation between the
two modes 0.941, mean |difference| 0.028; PIP > 0.5 in both 51, enumeration only 18,
SuSiE only 0; genes in the 90% credible set: enumeration 161, SuSiE 223.
Wall time for the whole run: 16.6 s (enumeration), 12.9-15.2 s (SuSiE).

## Regression of the unified suite

`fasttwas assoc` (23 files), `post` (97 files) and `focus` single- and multi-ancestry
(2 files) are byte-identical to the outputs of the pre-unification code (which were
validated against FUSION and pyfocus).
