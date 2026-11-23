# falconer magma against MAGMA v1.10: recorded results

Evaluation task `eval/tasks/14_magma` (data, simulation, scoring rules: its `task.md`).
Both programs run back to back in one job by `eval/bin/bench.sh`; MAGMA has no threads and is
run once per trait.  Tables printed by `magma/bench/summarize.py` from the `score.json` files.

**Which recording.**  Three jobs on the cluster's benchmark node, which each job had to itself
(Intel Xeon Gold 6230, 23 Nov 2026); outputs and scores are in
`eval/tasks/14_magma/expected/<set>/<run>/` on the cluster.

### Run time and memory

| set | run | wall s | CPU s | peak memory MB | speed-up vs MAGMA |
|---|---|---|---|---|---|
| dev | MAGMA v1.10 | 561.3 | 558.5 | 174 |  |
| dev | falconer, 1 thread | 82.6 | 81.5 | 618 | 6.8 |
| dev | falconer, 8 threads | 36.7 | 114.2 | 614 | 15.3 |
| test | MAGMA v1.10 | 214.0 | 211.8 | 224 |  |
| test | falconer, 1 thread | 31.5 | 30.7 | 401 | 6.8 |
| test | falconer, 8 threads | 15.6 | 47.2 | 358 | 13.7 |
| multi | MAGMA v1.10 | 752.5 | 745.1 | 130 |  |
| multi | falconer, 1 thread | 47.9 | 45.1 | 259 | 15.7 |
| multi | falconer, 8 threads | 19.3 | 58.2 | 258 | 38.9 |

dev: 2 GWAS, 18,127 genes, 1.19 M panel SNPs, 1,921 gene sets.  test: 4 GWAS, 1,184 genes on a
dense panel (0.50 M SNPs on three chromosomes; most genes are analysed in blocks).  multi: 24
GWAS, 2,555 genes.  Peak memory is 1.8 to 3.6 times MAGMA's (Python, pandas and SciPy, the
annotation and the GWAS tables in memory, dense blocks of linked genes in the gene-set step).

Steps (wall s): MAGMA's gene analysis takes 528.4 of 561.3 s on dev (gene sets 31.2 s), 211.6
of 214.0 s on test and 718.0 of 752.5 s on multi; falconer's one call for genes and sets takes
79.7 / 33.8 s (dev, 1 / 8 threads), 29.9 / 14.0 s (test) and 46.9 / 18.3 s (multi).  With one
thread about a third of falconer's gene analysis is the matrix products for the gene-gene
correlations; reading the inputs, writing and the gene-set step are not parallel, which is why
8 threads give only a factor 2 to 2.6.

### Many traits (set multi, one thread)

* all 24 traits, 6 of which each report their own subset of the SNPs: one call 46.9 s, one call
  per trait 231.1 s in total (4.9x); peak memory of the one call 259 MB;
* the 18 traits that report the same SNPs: one call 16.0 s, one call per trait 173.6 s in total
  (10.9x); a single trait alone takes about 9.6 s, so a further trait costs about 0.4 s.

### Equivalence with MAGMA (Track A)

| set | pass | gene p-values compared | outside tolerance | reference p < 1e-8 (at MAGMA's floor 5e-10) | NSNPS / NPARAM / N different | gene-gene correlations compared | outside 1e-4 | largest difference | gene sets from MAGMA's gene results | gene sets end to end: required, informational |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | yes | 36,253 | 18 | 189 (23) | 0 | 1,912,118 | 0 | 7e-06 | 2/2 traits | 0/0, 1/2 |
| test | yes | 4,718 | 0 | 24 (4) | 0 | 230,545 | 0 | 1e-05 | 4/4 | 1/1, 1/3 |
| multi | yes | 61,320 | 16 | 210 (8) | 0 | 5,723,136 | 0 | 6e-06 | 24/24 | 8/8, 5/16 |

The same for 1 and 8 threads.  Annotation files are identical on all sets.

* "outside tolerance": gene p-values of 1e-8 or more in MAGMA that differ by more than
  `1e-3 P + 1e-10`.  The scoring rule allows 0.1% of a set's gene p-values to do so (a rule added
  after the first comparison; without it dev and multi fail).  For the largest differences
  (`check_tail.py`, 28 genes on dev and 15 on multi) the tail probability was recomputed by
  importance sampling (4e6 draws) and, for genes with two components, by numerical
  convolution: all agree with falconer.  Examples (MAGMA / falconer / sampling):
  4.82e-06 / 4.96e-07 / 4.97e-07 (two SNPs, PRAD); 1.99e-08 / 4.55e-12 / 4.53e-12 (six SNPs,
  multi); 6.9669e-04 / 7.0418e-04 / 7.039e-04 (two SNPs).
* "reference p < 1e-8": not compared (only required to be below 1e-7 in the submission):
  MAGMA's values there are its floor 5e-10 or quadrature noise; on PRAD, 5e-10 is printed for
  genes whose p-values are 3e-46 and 6e-34.
* "gene sets end to end": the gene-set results from each program's own gene results agree
  (BETA and SE within 1%, log10 P within 0.02) for every trait without a gene below 1e-8 in
  MAGMA (required: 9 of 9) and for 7 of the 21 traits that have such genes (informational:
  there MAGMA's regression uses Z-scores of its most significant genes that are too small).
  On PRAD (dev) 264 of 1,921 BETA values differ by more than the tolerance, the largest by 0.36.
  From MAGMA's own `.genes.raw` files the gene-set results are the same on all 30 traits
  (within `1e-4 |x| + 1e-7`).
* MAGMA's order of genes with identical coordinates differs between runs; correlations are
  compared per gene pair.

### Accuracy against the simulation truth (Track B)

| set | run | null genes | FPR 0.05 | FPR 0.001 | causal genes | power (Bonferroni) | random sets | set FPR 0.05 | enriched sets | set power 0.01 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | MAGMA | 16,632 | 0.0500 | 0.00054 | 48 | 0.271 | 200 | 0.0550 | 3 | 0.333 |
| dev | falconer | 16,632 | 0.0500 | 0.00054 | 48 | 0.271 | 200 | 0.0550 | 3 | 0.333 |
| test | MAGMA | 2,748 | 0.0506 | 0.00036 | 38 | 0.237 | 600 | 0.0567 | 4 | 0.500 |
| test | falconer | 2,748 | 0.0506 | 0.00036 | 38 | 0.237 | 600 | 0.0567 | 4 | 0.500 |
| multi | MAGMA | 45,954 | 0.0535 | 0.00094 | 445 | 0.414 | 4,800 | 0.0456 | 32 | 0.438 |
| multi | falconer | 45,954 | 0.0535 | 0.00094 | 445 | 0.414 | 4,800 | 0.0454 | 32 | 0.438 |

Null genes: all genes of traits without signal plus the genes more than 1 Mb from any causal
SNP of the other traits (exactly null by construction).  The simulation uses the panel's own
LD, so these numbers test the null distribution of the statistic, not panel mismatch.  The
two programs are level, as expected of the same method; they differ only for genes with
p-values below about 1e-8, which no threshold used here separates.
