# falconer smr

SMR and HEIDI (Zhu et al. 2016, *Nat Genet* 48:481; the program `smr --smr` of the Yang lab):
does the expression of a gene affect a trait?  One eQTL data set against one or many GWAS
in one call.

```bash
falconer smr --beqtl-summary eqtl --bfile 1000G.EUR --sumstats t1.ma t2.sumstats.gz --threads 8 --out res
#  -> res.t1.smr, res.t2.smr     (the table of the published program)
falconer smr prep --beqtl-summary eqtl --out eqtl_native      # optional one-time conversion
```

## In plain words

A genetic variant that changes the expression of a gene (an eQTL) is a natural experiment:
people who carry it have more or less of the gene's product for life.  If the same variant
is also associated with a disease in a GWAS, the ratio of the two associations estimates
how much the disease risk changes per unit of expression.  That is the SMR test, done for
every gene with a strong eQTL near it, using the gene's strongest eQTL variant.

The catch is linkage: the eQTL variant may only be a neighbour, inherited together with a
different variant that affects the disease.  If one variant drives both, every nearby
variant that is correlated with it must show the same ratio of the two associations; if two
different variants are involved, the ratios differ along the region.  The HEIDI test checks
this on up to 20 nearby variants, using the correlations between variants from a reference
panel.  A gene is of interest when SMR is significant and HEIDI does *not* reject.

Most of the work does not involve the GWAS at all: which variants are shared by the eQTL
data, the panel and the study, which is each gene's strongest eQTL, which neighbours enter
the HEIDI test and how they are correlated.  `falconer smr` does that once for all GWAS
that report the same variants; a further trait costs a small calculation per gene (and the
reading of its file).

## Method

For the top cis-eQTL of a probe (z = variant, x = expression, y = trait):
`b_xy = b_zy / b_zx`, `se² = (se_zy² b_zx² + se_zx² b_zy²) / b_zx⁴`,
`T_SMR = b_xy² / se² = z_zy² z_zx² / (z_zy² + z_zx²)`, chi-square with 1 df.
HEIDI: with `d_i = b_xy(top) − b_xy(i)` for the other SNPs of the test, the statistic
`Σ d_i² / var(d_i)` is a weighted sum of 1-df chi-squares; the weights are the eigenvalues of
the correlation matrix of the `d_i`, which follows from the LD of the SNPs.

Options and defaults are the published program's:

| option | default | meaning |
|---|---|---|
| `--peqtl-smr` | 5e-8 | a probe is tested when its top cis-eQTL has a p-value below this |
| `--cis-wind` | 2000 kb | cis window on each side of the probe position |
| `--peqtl-heidi` | 1.5654e-3 (the program's value; its documentation says 1.57e-3) | eQTL p-value of the SNPs of the HEIDI test |
| `--ld-upper-limit`, `--ld-lower-limit` | 0.9, 0.05 | SNPs with LD r² with the top SNP outside this range are removed; then one of each pair with r² > 0.9 |
| `--heidi-min-m`, `--heidi-max-m` | 3, 20 | fewest and most SNPs of a HEIDI test (the 20 with the largest eQTL \|z\|) |
| `--diff-freq`, `--diff-freq-prop` | 0.2, 0.05 | SNPs whose allele frequency differs by more between two of the three data sets are removed; the trait is stopped when more than this proportion fails |
| `--disable-freq-ck`, `--heidi-off`, `--psmr` | | as in the program |

Inputs: eQTL summary data as BESD (`.besd/.esi/.epi`; the current sparse and dense layouts) or
the native `.npz`; a PLINK reference panel (one prefix, or `@` for the chromosome); GWAS in
SMR's `.ma` format (`SNP A1 A2 freq b se p n`) or in the suite's format (`SNP A1 A2 Z N`,
optionally `BETA SE FRQ P`).  The methods need per-allele effects: without `BETA` and `SE`
they are derived as `se = 1 / sqrt(2 f (1 − f) (N + Z²))`, `b = Z se` with `f` from `FRQ` or,
failing that, from the panel.  The SMR p-value does not depend on this; `b_SMR` and the
HEIDI test then carry the error of `f`.

Nothing is imputed.  A GWAS that covers less than 80% of the eQTL SNPs that are in the
panel gets the suite's warning to run `falconer impute` first.

## What follows the published program, including what its documentation does not say

Established from the source (github.com/jianyangqt/smr) and checked against the binary
(version 1.3.1); the function of the source is in brackets.

* **SNPs used**: present by name in the eQTL data, the panel and the GWAS; alleles compared
  as upper-case strings, equal to the eQTL data's in the same or the swapped order (no
  strand flips; other SNPs are dropped) `[allele_check]`.  The frequency check uses the
  panel's frequency and whichever of the GWAS and `.esi` frequencies are given `[freq_check]`.
  The reported `Freq` is the panel's frequency of the eQTL effect allele.
* **Top SNP**: the largest eQTL |z| among the probe's cis SNPs that are in all three data
  sets (so it depends on which SNPs the GWAS reports); among values within 1e-6 of each
  other the last one in the order of the data wins `[max_abs_id]`.  The order is that of the
  file for sparse BESD and that of the panel for dense BESD.
* **HEIDI SNPs** `[heidi_test_new]`: eQTL z² above the threshold of `--peqtl-heidi` (the
  program finds it by step halving, 10.0000027); if more than 500, the 500 with the largest
  |z|; LD with the top SNP from the panel, missing calls set to the SNP's mean (the top
  SNP's sum and sum of squares pass through single precision); pairwise pruning: of each
  pair with |r| > sqrt(0.9) the SNP that is in more such pairs is removed, the earlier one
  when equal `[rm_cor_sbat]`; then the 20 with the largest |z|, exact ties in favour of the
  later SNP `[update_snidx]`.
* **p_HEIDI** `[bxy_hetero3, pchisqsum]`: the tail probability of the weighted sum of
  chi-squares is a saddle-point approximation (Kuonen 1999) whose root is found by Brent's
  method to 1e-8, with a five-term polynomial for the normal tail (Abramowitz and Stegun
  26.2.17), a Satterthwaite approximation when the saddle point fails, and the result rounded
  to single precision.  All of that is reproduced; a more accurate tail probability would
  differ from the program in the third or fourth digit.
* **Output**: six significant digits for effects, `%e` for p-values, `NA` where no HEIDI test
  was possible; `p_GWAS` is the p-value column of a `.ma` file as given.

## What differs from the published program

* A trait that fails the frequency check (more than `--diff-freq-prop` of the SNPs) is
  skipped with an error message, the other traits of the call are still analysed, and the
  exit status is non-zero; the program, which handles one trait, stops.
* `p_HEIDI` agrees to about six digits, not to the last one: the eigenvalues come from a
  different routine (Householder + implicit QL instead of Eigen's solver), and Brent's search,
  which stops at 1e-8, ends on a slightly different point.
* `.ma` files are read as white-space separated (the program also accepts commas).  Later
  rows of a duplicated SNP name are ignored (the program renames them `<name>_<row>`, which
  matches nothing unless another file uses that name).
* Not implemented: `--smr-multi` (multi-SNP SMR), `--heidi-mtd 0`, `--target-snp`, the
  `--extract-*` / `--exclude-*` / `--maf` filters, LD from `.bld` files, trans analyses, the
  sample-overlap correction, plots, and the two oldest BESD layouts (the program says to
  update those with `--make-besd`).  X-chromosome SNPs are treated like autosomal ones when
  the panel's allele frequency is counted (the program uses sex-specific weights).
* Version: everything above is SMR 1.3.1.  The release on the program's site at the time of
  writing, 1.4.3, gives the same table except for some HEIDI p-values: none of 3,230 on the
  real data, 6 of 2,778 and 13 of 9,170 on the simulations whose reference panel is the
  simulated-from sample, and 1,104 of 8,058 (median difference 0.3%, 4 calls changed at
  p = 0.01) on the simulation with a separate reference panel.  The pattern fits one cause:
  it keeps different SNPs among those with *exactly* equal eQTL |z| when it takes the 500 or
  20 largest.  Such ties are SNPs with identical genotypes in the simulated-from sample;
  they are common in statistics simulated from a few hundred genomes and absent from the
  real data.  The source on
  GitHub behaves like 1.3.1; reversing our tie order reproduces some of the 1.4.3 cases and
  breaks others, so 1.4.3's order is not emulated.
* Extensions: the suite's GWAS format; a panel split by chromosome (`@`); many traits per call.

## What makes it fast (`../falconer/smr.py`, `../falconer/_smr.c`)

**1. Per set of SNPs, not per trait.**  Traits are grouped by the eQTL SNPs they can use
(a bit mask after the allele and frequency checks).  Per group and probe the top SNP, the
HEIDI SNPs and their LD matrix are computed once; per trait only

```c
cov[i*m+j] = C[i*m+j] * ((sy[i]*sy[j]) / (bxz[i]*bxz[j]) + bb / zz) - bb / (zz * zz);   /* m <= 20 */
...
fsg_smr_eigvals(cov, k, lam, e);  p[t] = fsg_smr_pchisqsum(sumchi, lam, k, aux + 2 * t);
```

**2. Probes screened in one pass.**  For sparse data the largest cis |z| of every probe is
found with a few array operations over all entries; only probes that can pass
`--peqtl-smr` are visited.

**3. Genotypes stay packed.**  The panel is memory-mapped; allele frequencies are counted on
the packed bytes, and dosages are decoded only for the (at most 500) SNPs of a probe's
HEIDI test.  The published program holds the genotypes of all shared SNPs in memory.

**4. Parallel where it is independent**: GWAS files are read and aligned, and probes
analysed, by `--threads` worker processes.

**The native layout** (`falconer smr prep`): one uncompressed `.npz` with the SNP and probe
tables as arrays and only the cis entries (within `--cis-wind`, default 2000 kb), effects
next to standard errors.  It saves parsing `.esi` / `.epi` and, for dense BESD, the scan of
every probe's full row.  For a sparse BESD the gain is small (see the benchmarks).

What is *not* fast: this is Python.  Start-up and imports cost about a second, a GWAS file
of a million rows takes more than a second to parse, and a probe costs about a millisecond
of interpreter overhead.  On a small problem (a few thousand probes, a HapMap3 GWAS) one
thread is therefore only a little faster than the published program; the gain comes with
dense SNP sets (LD of 500 SNPs per probe) and with the number of traits.

## Benchmarks

Recorded by the evaluation task `eval/tasks/13_smr` (published program and `falconer smr`
back to back in one job on one otherwise idle node; 1000 Genomes Europeans as genotypes).
All tables match the published program within the task's tolerance.

| set | what | published `smr` 1.3.1 | `falconer smr`, 1 thread | 8 threads |
|---|---|---|---|---|
| `dev` | 6 simulated traits, 691 probes, 280k SNPs (chr 21 + 22) | 66.3 s | 7.0 s | 3.3 s |
| | Westra blood eQTLs x prostate cancer, HapMap3 panel (chr 16-22) | 5.1 s | 3.9 s | 2.3 s |
| | whole set: wall / CPU / peak memory | 71.3 s / 68.9 s / 441 MB | 10.9 s / 10.0 s / 380 MB | 5.6 s / 14.1 s / 355 MB |
| `test` | 6 simulated traits, 2,028 probes, 452k SNPs (chr 19 + 20) | 99.8 s | 11.8 s | 5.4 s |
| | Westra x prostate cancer (chr 9-15) | 7.3 s | 4.1 s | 3.4 s |
| | dense BESD, 40 probes, 1 trait | 4.8 s | 2.0 s | 2.0 s |
| | whole set | 111.9 s / 108.9 s / 886 MB | 18.0 s / 17.1 s / 631 MB | 10.8 s / 25.5 s / 650 MB |
| `multi` | 30 simulated traits, 450 probes, 141k SNPs (chr 22) | 180.3 s / 176.3 s / 248 MB | 13.0 s / 11.6 s / 372 MB | 4.6 s / 19.0 s / 423 MB |

* Speed-up of a whole set: 6.6x / 6.2x / 13.9x with one thread, 12.7x / 10.4x / 39.5x with eight.
  It is large where the SNPs are dense and the traits many, and small (1.3x to 1.8x with one
  thread) for the HapMap3-density real-data analysis of one trait, where start-up, file
  parsing and interpreter overhead are most of our time.
* **Many traits**: the 30 traits of `multi` one call each take 73.6 s (2.5 s per call); one
  call for all takes 13.0 s (5.7x), of which most is reading the 30 GWAS files.
* **Memory** is about that of the published program, not lower: its peak is 1.2x and 1.4x ours
  on `dev` and `test` and 0.7x ours on `multi`.
* **Native layout**: on `multi` the same call on the BESD files takes 12.2 s against 13.0 s on
  the native file, i.e. no gain for a sparse BESD.
* **SMR 1.4.3** (the newer release, run next to 1.3.1 for information) takes 39.5 s, 63.0 s
  and 102.6 s on the three sets, so against it the one-thread speed-ups are 3.6x, 3.5x and
  7.9x, and on the two real-data analyses it is level with or faster than our single thread
  (3.2 s and 4.6 s against 3.9 s and 4.1 s).
* Results: every one of the 23,408 rows of the 45 tables has the same probe, top SNP and number
  of HEIDI SNPs as SMR 1.3.1; the other numeric columns agree within a relative 6e-7 and the
  23,276 HEIDI p-values within 4e-6.

`bench/bench_traits.py` times one call with T traits against T calls on synthetic data
without any external file.

## Tests

```bash
python3 smr/tests/selfcheck.py      # simulated panel, BESD and GWAS: against a literal transcription
                                    # of the published procedure; formats; grouping; the kernel
```

The comparison with the published binary (three sets, 18 further cases with irregular
files, missing genotype calls and non-default options) is `eval/tasks/13_smr`.
