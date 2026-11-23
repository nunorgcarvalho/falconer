# Python front end (fsgcore.susie) vs the R package and susieR

Cluster (Intel Xeon Gold 6230, exclusive node), 2026-11-22, `bench/cluster/suite_python.sh`:
the R package rebuilt on the shared C core, then `bench/export_loci.R` (susieR 2.0.0 and
the R package timed on the 18 benchmark loci, 8 traits each, real 1000 Genomes LD, n = 489)
and `bench/bench_python.py` on the same loci in the same job.  rss = `susie_rss(z, R, n)`,
batch = all 8 traits of a locus in one call (per trait), factor = `susie_rss(z, X = X, n)`,
indiv = `susie(X, y)`.  The R columns were measured with one thread in both tables; only
the Python columns change with the thread count.  "max PIP diff" is against susieR.

threads = 1; seconds per fit (mean)

| p | fits | susieR | falconer_rss | py_rss | falconer_batch | py_batch | falconer_factor | py_factor | falconer_indiv | py_indiv | same #iter | same #CS | max PIP diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 48 | 0.368 | 0.024 | 0.019 | 0.020 | 0.017 | 0.027 | 0.019 | 0.026 | 0.020 | 48 / 48 | 48 / 48 | 3.5e-09 |
| 2000 | 48 | 0.972 | 0.067 | 0.060 | 0.052 | 0.046 | 0.045 | 0.032 | 0.059 | 0.047 | 48 / 48 | 48 / 48 | 2.5e-09 |
| 5000 | 48 | 4.830 | 0.313 | 0.311 | 0.256 | 0.249 | 0.111 | 0.084 | 0.147 | 0.124 | 48 / 48 | 48 / 48 | 1.5e-09 |

threads = 8; seconds per fit (mean)

| p | fits | susieR | falconer_rss | py_rss | falconer_batch | py_batch | falconer_factor | py_factor | falconer_indiv | py_indiv | same #iter | same #CS | max PIP diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 48 | 0.368 | 0.024 | 0.020 | 0.020 | 0.013 | 0.027 | 0.018 | 0.026 | 0.018 | 48 / 48 | 48 / 48 | 3.5e-09 |
| 2000 | 48 | 0.972 | 0.067 | 0.067 | 0.052 | 0.018 | 0.045 | 0.032 | 0.059 | 0.044 | 48 / 48 | 48 / 48 | 2.5e-09 |
| 5000 | 48 | 4.830 | 0.313 | 0.126 | 0.256 | 0.061 | 0.111 | 0.084 | 0.147 | 0.125 | 48 / 48 | 48 / 48 | 1.5e-09 |

## Agreement (tests/check_finemap_vs_R.sh on the cluster)

```
== Python vs R
references: falconer, susieR , coloc 
fsgcore.susie vs falconer: 102 fits, 146 credible sets: max difference (pip, V, sigma2) = 2.9e-08, purity 3.1e-15, sets identical   ok
fsgcore.susie vs susieR:  90 fits, 128 credible sets: max difference (pip, V, sigma2) = 1.5e-07, purity 3.2e-15, sets identical   ok
fsgcore.coloc vs coloc::coloc.susie:                   31 set pairs: max |PP difference| = 3.7e-18   ok
fsgcore.coloc vs falconer coloc_susie_multi:             31 set pairs: max |PP difference| = 1.7e-18   ok
fsgcore.coloc vs falconer coloc.susie + prior weights:    4 set pairs: max |PP difference| = 1.2e-16   ok
ALL CHECKS PASSED
```
