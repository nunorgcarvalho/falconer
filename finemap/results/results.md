## SuSiE fine-mapping: falconer vs susieR 2.0.0

Seconds per fit (mean over fits); `batched` = all traits of a locus in one call, per trait.

| mode | threads | p | fits | susieR | falconer | speed-up | falconer batched | speed-up | identical CS | equivalent CS | same #iter | max PIP diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rss | 1 | 1000 | 48 | 0.55 | 0.038 | 14.6x | 0.026 | 21.3x | 47 / 48 | 48 / 48 | 48 / 48 | 1.5e-09 |
| rss | 1 | 2000 | 48 | 1.37 | 0.098 | 14.0x | 0.068 | 20.3x | 46 / 48 | 48 / 48 | 48 / 48 | 4.0e-09 |
| rss | 1 | 5000 | 48 | 7.67 | 0.440 | 17.4x | 0.321 | 23.9x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| rss | 8 | 1000 | 48 | 0.37 | 0.027 | 13.9x | 0.017 | 21.6x | 47 / 48 | 48 / 48 | 48 / 48 | 1.5e-09 |
| rss | 8 | 2000 | 48 | 1.12 | 0.092 | 12.2x | 0.028 | 40.4x | 45 / 48 | 48 / 48 | 48 / 48 | 4.0e-09 |
| rss | 8 | 5000 | 48 | 6.74 | 0.206 | 32.8x | 0.093 | 72.5x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| rss, big | 1 | 10000 | 4 | 34.27 | 2.030 | 16.9x | 1.754 | 19.5x | 3 / 4 | 4 / 4 | 4 / 4 | 4.9e-09 |
| rss, big | 1 | 20000 | 4 | 66.47 | 3.126 | 21.3x | 1.532 | 43.4x | 4 / 4 | 4 / 4 | 4 / 4 | 4.1e-10 |
| rss, big | 8 | 10000 | 4 | 26.60 | 0.677 | 39.3x | 0.526 | 50.6x | 3 / 4 | 4 / 4 | 4 / 4 | 5.2e-09 |
| rss, big | 8 | 20000 | 4 | 38.03 | 0.677 | 56.2x | 0.414 | 91.9x | 4 / 4 | 4 / 4 | 4 / 4 | 4.1e-10 |
| rss, mismatched LD | 1 | 1000 | 48 | 0.61 | 0.042 | 14.7x | 0.034 | 17.9x | 46 / 48 | 48 / 48 | 48 / 48 | 1.3e-08 |
| rss, mismatched LD | 1 | 2000 | 48 | 2.06 | 0.208 | 9.9x | 0.157 | 13.1x | 39 / 48 | 48 / 48 | 48 / 48 | 1.7e-08 |
| rss, mismatched LD | 1 | 5000 | 48 | 15.27 | 1.635 | 9.3x | 1.255 | 12.2x | 43 / 48 | 48 / 48 | 48 / 48 | 9.4e-09 |
| rss, LD as genotype factor | 1 | 1000 | 48 | 0.69 | 0.034 | 20.3x | 0.028 | 24.8x | 48 / 48 | 48 / 48 | 48 / 48 | 2.5e-09 |
| rss, LD as genotype factor | 1 | 2000 | 48 | 1.23 | 0.070 | 17.6x | 0.059 | 20.9x | 45 / 48 | 48 / 48 | 48 / 48 | 3.5e-09 |
| rss, LD as genotype factor | 1 | 5000 | 48 | 3.66 | 0.183 | 20.0x | 0.148 | 24.8x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| individual-level | 1 | 1000 | 48 | 0.48 | 0.029 | 16.7x | 0.024 | 19.8x | 48 / 48 | 48 / 48 | 48 / 48 | 1.9e-08 |
| individual-level | 1 | 2000 | 48 | 1.02 | 0.064 | 15.8x | 0.055 | 18.4x | 45 / 48 | 48 / 48 | 48 / 48 | 6.6e-09 |
| individual-level | 1 | 5000 | 48 | 3.54 | 0.183 | 19.4x | 0.160 | 22.2x | 46 / 48 | 48 / 48 | 48 / 48 | 7.4e-09 |
| individual-level | 8 | 1000 | 48 | 0.53 | 0.029 | 17.8x | 0.023 | 22.6x | 48 / 48 | 48 / 48 | 48 / 48 | 1.9e-08 |
| individual-level | 8 | 2000 | 48 | 1.06 | 0.068 | 15.6x | 0.047 | 22.4x | 44 / 48 | 48 / 48 | 48 / 48 | 2.2e-09 |
| individual-level | 8 | 5000 | 48 | 2.91 | 0.179 | 16.2x | 0.105 | 27.7x | 46 / 48 | 48 / 48 | 48 / 48 | 5.6e-09 |
| rss, 100 traits per locus | 1 | 2000 | 16 | 2.00 | 0.161 | 12.4x | 0.079 | 25.4x | 14 / 16 | 16 / 16 | 16 / 16 | 1.0e-09 |
| rss, 100 traits per locus | 1 | 5000 | 16 | 10.78 | 0.618 | 17.4x | 0.382 | 28.2x | 16 / 16 | 16 / 16 | 16 / 16 | 1.7e-09 |
| rss, 100 traits per locus | 8 | 2000 | 16 | 1.63 | 0.150 | 10.9x | 0.024 | 66.6x | 14 / 16 | 16 / 16 | 16 / 16 | 1.2e-09 |
| rss, 100 traits per locus | 8 | 5000 | 16 | 8.28 | 0.260 | 31.8x | 0.074 | 111.6x | 16 / 16 | 16 / 16 | 16 / 16 | 1.7e-09 |

Matrix products per fit (p x p or n x p passes), `rss` mode: falconer mean 23.3 (median 8); susieR performs (3L+1) = 31 per iteration with L = 10, i.e. mean 133 over the same fits.

## SuSiE colocalization of all trait pairs at a locus: falconer vs coloc 6.0.3

8 traits per locus (28 trait pairs, up to 10 credible sets per trait). Seconds per locus.

| threads | p | loci | coloc: runsusie | coloc: coloc.susie | falconer drop-in (runsusie + coloc.susie) | speed-up | falconer batched (runsusie_multi + coloc_susie_multi) | speed-up | max abs PP diff | rows identical | rows equivalent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1000 | 6 | 5.26 | 0.28 | 0.49 | 11.3x | 0.222 | 24.9x | 4.3e-10 | 1 / 6 | 6 / 6 |
| 1 | 2000 | 6 | 12.86 | 0.53 | 1.28 | 10.5x | 0.579 | 23.1x | 2.5e-09 | 2 / 6 | 6 / 6 |
| 1 | 5000 | 6 | 62.14 | 0.60 | 4.99 | 12.6x | 2.606 | 24.1x | 2.1e-09 | 2 / 6 | 6 / 6 |
| 8 | 1000 | 6 | 3.54 | 0.21 | 0.38 | 9.9x | 0.147 | 25.5x | 4.3e-10 | 1 / 6 | 6 / 6 |
| 8 | 2000 | 6 | 7.79 | 0.43 | 1.03 | 8.0x | 0.225 | 36.5x | 1.9e-09 | 1 / 6 | 6 / 6 |
| 8 | 5000 | 6 | 33.37 | 0.48 | 2.01 | 16.8x | 0.522 | 64.8x | 1.3e-09 | 3 / 6 | 6 / 6 |
