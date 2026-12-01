# The DGRM with many chromosomes

`falconer.grm.dgrm` (and `falconer grm --dgrm`) builds the disequilibrium relationship matrix
(DGRM) of DGREML (Zhang et al. 2025, *Nature Genetics* 57:1418; the authors' program
`makeDGRM`, Zenodo record 14429245). This note gives the definition, explains why the authors'
way of computing it does not scale to thousands of chromosomes (simulated genomes with many
independent sites), and derives the computation Falconer uses instead, which gives the same
matrix.

## Notation

- `n` individuals, `M` SNPs that vary in the sample, `K` chromosomes, `M_c` SNPs on chromosome
  `c`, and `pi_c = M_c / M`.
- `Z` is the `n x M` matrix of standardized genotypes, `z_ij = (x_ij - 2p_j) / sqrt(2p_j(1 - p_j))`,
  with in-sample `p_j`. A missing call is set to 0, which is the same as filling it in with the
  mean. `Z_c` holds the columns of chromosome `c`.
- `S = Z Z'` (`n x n`) is the GRM before division by `M`, so `G = S / M`. `S_c = Z_c Z_c'`.
- `R = Z'Z` (`M x M`) is the SNP-by-SNP cross-product, the in-sample LD matrix times `n`.
  `R_cc = Z_c'Z_c` is its diagonal block for chromosome `c`.

## The two DGRMs of the paper

**Genome-wide** (main text eq. 2, Methods eq. 5):

    H = G G - (n / M) G,        D = H / (tr(H) / n)        (mean diagonal 1)

**Between-chromosome** (Supplementary Note 6, eq. 6.2). The paper recommends this one for real
data, and it is what `makeDGRM` writes:

    B = (S S - sum_c S_c S_c) / (n M^2),        D = (1 - sum_c pi_c^2) B / (tr(B) / n)

Its mean diagonal is `1 - sum_c pi_c^2`, the share of SNP pairs that lie on different
chromosomes.

Both matrices have the form `Z A Z'` for an `M x M` matrix `A`. To see this, note that
`S S = Z (Z'Z) Z' = Z R Z'` and `S_c S_c = Z_c R_cc Z_c'`. Then:

    M^2 H        = Z (R - n I) Z'
    n M^2 B      = Z (R - R_within) Z',     R_within = blockdiag(R_11, ..., R_KK)

So the genome-wide DGRM drops each SNP's (expected) product with itself, `n` on the diagonal of
`R`. The between-chromosome DGRM drops every product of two SNPs on the same chromosome, so
within-chromosome LD does not enter. With every SNP on its own chromosome (independent sites),
`R_within = diag(R)`. The between-chromosome DGRM then differs from the genome-wide one only in
removing the observed `||z_j||^2` instead of `n` from the diagonal (with binomial
standardization `||z_j||^2 = n (1 + F_j)` on average), and in its scaling: mean diagonal
`1 - 1/M` instead of 1.

## Why makeDGRM's computation does not scale to many chromosomes

`makeDGRM` reads one chromosome at a time. It decodes `Z_c` into an `n x max_c M_c` matrix,
forms `S_c`, adds it to `S`, adds `S_c S_c` to `W`, and finally computes `S S - W`. That is
"total minus within", so it does not loop over chromosome **pairs**. But every chromosome
costs one dense `n x n` by `n x n` product, `S_c S_c`, which is `n^3` multiply-adds whatever
`M_c` is. The total is:

    makeDGRM:  n^2 M + (K + 1) n^3   multiply-adds,   4 n x n float64 matrices

popstatgensim's `dgrm(method='between_chroms')` does the same: per chromosome it builds a GRM
and adds `S_c @ S_c`. For 22 autosomes the `K n^3` term is fine. For simulated genomes with
thousands of chromosomes it dominates and grows linearly in `K`:

| n | M | K | `(K + 1) n^3` (makeDGRM, psgs) | Falconer (below) |
|---|---|---|---|---|
| 4,000 | 20,000 | 22 | 1.5e12 | 1.2e12 |
| 4,000 | 20,000 | 2,000 | 1.3e14 | 1.0e12 |
| 4,000 | 20,000 | 20,000 (one SNP each) | 1.3e15 | 1.0e12 |
| 20,000 | 100,000 | 10,000 | 8e16 | 1.3e14 |

At about 1e11 double-precision multiply-adds per second (4 cores), the last three rows take
about 20 minutes, 3.5 hours and 9 days with the per-chromosome construction. There are two
further limits. `makeDGRM` needs chromosome codes `1..K` in sorted blocks, and it stops at the
first monomorphic SNP. popstatgensim refuses an unlinked map, because all its sites sit on one
nominal chromosome.

## What Falconer computes instead

The within-chromosome term for one chromosome can be formed two ways:

    S_c S_c = Z_c (Z_c'Z_c) Z_c'

| route | cost (multiply-adds) |
|---|---|
| square: form `S_c` (shared with `S`), then `S_c S_c` | `n^3` |
| low rank: `R_cc = Z_c'Z_c`, `T_c = Z_c R_cc`, `W += Z_c T_c'` | `3 n M_c^2 + 2 n^2 M_c` |

The low-rank route wins when `M_c < n / 3` (from `2r + 3r^2 < 1` with `r = M_c / n`), which
covers any chromosome with fewer SNPs than a third of the sample size. Several small
chromosomes are processed together in one block of SNPs: `T` is built chromosome by chromosome
(for a one-SNP chromosome, `T_j = ||z_j||^2 z_j`), and one symmetric rank-2k BLAS update
(`dsyr2k`) adds the whole block to `W`. Python therefore never makes one `n x n` update per
chromosome.

Falconer then picks, by operation count, one of two strategies for the whole matrix:

- **Individual space** (`strategy='individuals'`): accumulate `S` and `W` in one pass, taking
  each chromosome's cheaper route, then compute `S S - W` with a single `dsyrk`. Cost:

      n^2 M + n^3 + sum_c min(n^3, 3 n M_c^2 + 2 n^2 M_c)

  This is bounded by about `3 n^2 M + 3 n sum_c M_c^2 + n^3` however many chromosomes there
  are. Memory is three `n x n` float64 matrices (`S`, `W`, and one `S_c` if a chromosome takes
  the square route).
- **SNP space** (`strategy='snps'`): hold `Z`, form `R`, zero its within-chromosome blocks (or
  subtract `n` from its diagonal for the genome-wide DGRM), and compute `Z (R - .) Z'` directly
  with `T = (R - .) Z'` and one `dsyr2k`. Cost `3 n M^2 + 2 n^2 M`, with no `n^3` term at all.
  It wins when `M` is below roughly `0.4 n`, for example a simulation with 1,000 causal sites
  and 10,000 individuals. Memory is `Z` and `T` (`n x M` float64 each), `R` (`M x M`), and the
  result.

Neither cost depends on `K` beyond `sum_c M_c^2`, which only shrinks as chromosomes get
smaller. Many chromosomes, or one SNP per chromosome (`chrom=np.arange(m)`, or
`--dgrm-chrom-per-snp`), are the cheap case.

The normalization is applied last: `D = (1 - sum_c pi_c^2) n X / tr(X)` with `X = S S - W` or
`Z (R - R_within) Z'`. The constant factors `1 / (n M^2)` cancel. The genome-wide DGRM uses
`D = n X / tr(X)` with `X = S S - n S` or `Z (R - n I) Z'`.

### Numerical precision

Genotypes are decoded to float32 standardized values, as in `grm.build`, and every product
after that is in float64, as in `makeDGRM` and popstatgensim. The SNP-space strategy forms the
between-chromosome part directly, so there is no cancellation. The individual-space strategy
subtracts `W` from `S S`. Their diagonals are about `M^2 + nM` and `sum_c M_c^2 + nM`, so about
`log10(1 + n/M)` digits are lost, which is harmless in double precision. The result is stored
in single precision, like every GRM in `falconer greml`.

## Checks

- `tests/api/test_grm_family_api.py` compares Falconer with the dense reference construction,
  `S S - sum_c S_c S_c` with one `S_c S_c` per chromosome as in `makeDGRM`, and with the
  genome-wide `G G - (n/M) G`. It covers both strategies, both within-chromosome routes, packed
  and dense input, missing calls, given frequencies and subsets of individuals, on 3, 50 and
  200 chromosomes (the last with one SNP per chromosome). Max |difference| is below 2e-6, the
  float32 rounding of the stored matrix.
- `greml/tests/grm_selfcheck.py` (with `MAKEDGRM=/path/to/makeDGRM`) runs the authors'
  `makeDGRM`, built from the Zenodo source, on a simulated PLINK fileset with 1% missing calls.
  Its `.grm.bin` and `.gpd.grm.bin` equal `falconer grm --dgrm` to float32 rounding.
- `greml/bench/family_grms_vs_refs.py` compares Falconer with popstatgensim's `dgrm`, both
  methods, and with `makeDGRM`. It also records time and memory; see `greml/README.md`.

## Measured

Simulated sibling pairs, 20,000 sites, 4 threads on a shared node, between-chromosome DGRM
(`greml/bench/family_grms_vs_refs.py`):

| children | chromosomes | popstatgensim | makeDGRM | Falconer |
|---|---|---|---|---|
| 4,000 | 22 | 21.2 s | 147.6 s | 10.8 s |
| 2,000 | 2,000 | 816 s | about 25 min (estimated) | 3.4 s |
| 4,000 | 2,000 | about 2 h (estimated) | | 12.4 s |
| 4,000 | 20,000 (one site each) | not supported (one nominal chromosome) | | 21.0 s |
| 10,000 | 22 / 20,000 | | | 81.0 s / 86.3 s |

Falconer matches popstatgensim to at most 2.2e-7 and makeDGRM to at most 1.2e-7. Its time
barely changes from 22 chromosomes to one per site, while the per-chromosome construction
grows linearly with the number of chromosomes.
