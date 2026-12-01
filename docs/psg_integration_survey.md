# Falconer integration survey: where an in-memory API can be cut (ldsc, greml, prscs)

Input to the popstatgensim redesign, in which popstatgensim's estimators become thin wrappers
around Falconer, fed simulated data in memory. This document changes no Falconer source. It
records:

- what it takes to run the tools on this cluster;
- for each of `ldsc`, `greml` and `prscs`, the path from the command line to the numbers, the
  in-memory objects the numerical core consumes, how the tool reports, and its global side
  effects;
- how the packages import, and what a normal `pip install -e` needs;
- a recommended seam for each tool;
- one or two lines on each of the other tools.

Line references are `path:line` against commit `b5ed30b`, which is identical to upstream
`main` and to branch `psg-integration` when this was written. Claims marked **(verified)**
were checked by running code: the self-checks, plus a scratch prototype that drove each core
from in-memory arrays without touching the source (section 7.0).

---

## 0. The findings that most constrain the API

1. **The numerical cores of ldsc and prscs are already in-memory. greml's is too, but its
   reporting is not, so greml needs the only real surgery.**
   - LDSC: `regressions.Hsq` / `Hsq.fast` / `RG.fast` take plain arrays and return objects
     that hold every number.
   - PRS-CS: `mcmc.LD` + `mcmc.Chain` + `mcmc.run` take a list of LD blocks and a vector of
     standardized marginal effects, and leave the posterior in the chain object.
   - greml: `fastgreml.reml.Model` takes a GRM container and arrays. But
     `fastgreml.py:main` is a 330-line function whose numbers after the fit (original-unit
     variances, PVE, standard errors including Monte-Carlo inflation, enrichment, genetic
     correlations, BLUEs, liability scale) are computed **inside the file-writing code**
     (`fastgreml.py:348-427`, `inout.py:73-153`). None of it is returned. The shared-core
     `falconer.reml.reml(A, y, X, eig=...)` is already a clean in-memory function for the
     single-GRM case and returns a dict (verified: it matches `Model` to 2e-8 in h2).
2. **Process-global thread and BLAS state.** The tools assume one process per run:
   - Loading the PRS-CS kernel calls `threadpoolctl.threadpool_limits(1)` and
     `openblas_set_num_threads(1)` for the whole process (`prscs/fastprscs/kernel.py:40-67`,
     called at `:138`), and never restores them. **(verified: BLAS threads 2 → 1 in the
     simulator process.)**
   - ldsc and greml set `*_NUM_THREADS` environment variables, which only take effect
     before NumPy is imported (`ldsc/fastldsc.py:110-115`, `greml/fastgreml.py:82-83`).
   - The ldsc C kernel calls `omp_set_num_threads` (process-global,
     `ldsc/fastldsc/_kernel.c:300,829`).
   - ldsc's many-trait path forks worker processes through a module global
     (`ldsc/fastldsc/sumstats.py:96-140`).

   An embedded API must take an explicit `n_threads`, scope its BLAS limits with a
   `threadpoolctl` context manager, and never rely on environment variables.
3. **Conventions differ between the tools' in-memory layers, so the simulator must match
   each one.** The main ones:
   - which allele is counted: A1 in `falconer/geno.py:24-29`, A2 in
     `ldsc/fastldsc/ldscore.py:184`;
   - the genotype SD divisor: n-1 in `falconer/geno.py:109`, n in `ldscore.py:195`;
   - LDSC's LD Score window is rounded up to a multiple of `--chunk-size` (default 50);
     **verified: max |Δ| 0.147 against a strict window, 1e-14 with chunk 1**;
   - LDSC's `M` defaults to the count of MAF > 5% SNPs (the `.M_5_50` files);
   - the GRM is `G / wt` (greml);
   - the intercept is always added by `falconer.reml`, but by fastgreml only when no
     covariates are named;
   - phenotypes are standardized with the population SD (greml);
   - PRS-CS's input is `beta/se/sqrt(N)` and its output is per standardized genotype,
     converted to per-allele with the **reference panel's** MAF.

   Section 2-4 lists them per tool. The API should state each convention once, in its
   docstrings.
4. **SNP identity and order drive both joins and jackknife blocks.**
   - ldsc and prscs join summary statistics to the reference by SNP-id string (a C hash join
     in ldsc), apply an allele policy, and reorder to the reference's (CHR, BP) order.
   - LDSC's block-jackknife blocks are contiguous runs of SNPs in that order
     (`regressions.py:31`).
   - PRS-CS pairs LD-block rows with effects **by position** (`mcmc.py:91-110`).

   Data from a simulator is aligned by construction, so the API should offer an "aligned
   arrays" entry point that skips ids and alleles altogether. That is also where most of the
   per-replicate cost goes.

Smaller but load-bearing:
- The `falconer` dispatcher can't be called in-process: `falconer/cli.py:77-83` overwrites
  `sys.argv` and `sys.modules['__main__']` and `exec`s the tool script.
- `prscs` calls `sys.exit` on bad arguments (`prscs/fastprscs.py:81-140`).
- Kernels compile on first use **into the source tree** (section 1).

---

## 1. Running here

| check | result | wall time (2 threads) | peak RSS |
|---|---|---|---|
| `python3 ldsc/tests/selfcheck.py` | **18 / 19 ok**, 1 tolerance failure (below) | 41 s | 0.20 GB |
| `python3 greml/tests/smoke_test.py` | **19 / 19 ok** ("ALL OK") | 100 s | 0.14 GB |
| `python3 prscs/tests/selfcheck.py` | **34 / 34 ok** | 11 s | 0.18 GB |

Peak RSS is from `/usr/bin/time -v` on each command. None of the three needs reference data
from outside the repository: each check synthesizes its own panel in a temporary directory
(prscs through `prscs/tests/make_data.py`).

**Nothing had to be installed.** The shared venv (`~/alkes_nuno/.venv_py13`, Python 3.13.1)
already has numpy 2.4.3 (scipy-openblas 0.3.31, ILP64), scipy 1.17.1, pandas 3.0.2,
h5py 3.16.0 (needed by prscs) and threadpoolctl 3.6.0 (used by prscs if present).

**Environment trap.** `module load gcc/14.2.0` also loads the system `python/3.13.1` module
and puts its `python3` ahead of the venv's on `PATH`. Loading the module *after* activating
the venv therefore runs the system Python, which has no numpy. The working order is:

```bash
module load gcc/14.2.0
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
```

**The one failure** is `core: REML estimate is a stationary point (h2 > 0) with a valid LRT`
(`ldsc/tests/selfcheck.py:118-119`). It requires a score of max |score| < 1e-6 at the fitted
optimum; here it is 1.28e-6. The fit itself is fine (h2 0.319, se 0.100, LRT p 1.7e-4). The
cause is the Newton polish in `falconer/reml.py:104`, which stops once the predicted log-L
gain is below 1e-9. At that point a score of about 1e-6 is expected, and whether it lands
just under or just over the test's bound depends on BLAS rounding. This is a test tolerance,
not a numerical defect. The bound could be relaxed, or the stopping rule tightened; the
first is the right fix.

**Build products in the source tree.** All are gitignored (`.gitignore` covers `*.so`):

| file | written by | flags | if no compiler |
|---|---|---|---|
| `ldsc/fastldsc/_kernel.so` | `ldsc/fastldsc/kernel.py:25-42` | `-O3 -fopenmp` | NumPy fallback, message on stderr |
| `greml/fastgreml/_kernel.so` | `greml/fastgreml/kernel.py:15-39` | `-O3 -march=x86-64-v3 -fopenmp` | **none: `GRMSet` fails** |
| `prscs/fastprscs/_kernel-<sha1>.so` | `prscs/fastprscs/kernel.py:110-131` | `-O2 -ffp-contract=off -pthread` | tries `$TMPDIR/fastprscs-<uid>/` next, then raises |
| `falconer/_<name>.so` (`_penreg`, `_geno`, `_susie`, ...) | `falconer/build.py:18-53` | `-O3 -ffp-contract=off` | returns None, callers fall back |

Plus `__pycache__/` directories. Consequences:
- Each library is built with `mkstemp` and then an atomic rename, so many array jobs hitting
  first use at once are safe.
- The source tree must be writable. That rules out a non-editable install into a read-only
  site-packages (section 5).
- greml's `-march=x86-64-v3` binary, built once and shared over the network file system,
  would crash with SIGILL on a node without AVX2. O2's current nodes appear to have AVX2,
  but this is worth knowing.

---

## 2. ldsc

### 2.1 Call graph

```
bin/falconer ldsc ...            -> falconer/cli.py:58 main -> exec ldsc/fastldsc.py
ldsc/fastldsc.py:94 main(argv)   argparse; BLAS env vars (:99-115); Logger (:118); dispatch
 ├─ --l2   -> fastldsc/ldscore.py:501 ldscore(args, log)
 │     PlinkBIMFile/FAMFile (:509, :566), annot readers (:516-563)
 │     BedFile(.bed memmap, keep, MAF filter)          ldscore.py:96-154
 │     get_block_lefts(coords, max_dist)               ldscore.py:203-216
 │     dense_to_csr(annot)                             ldscore.py:249-266
 │     ld_scores(geno, block_left, chunk, csr, n_a)    ldscore.py:269-287   <- numerical core
 │        └─ C fl_ld_scores | _ld_scores_numpy (:290-317, reference implementation)
 │     write_ldscore / .M / .M_5_50 / log summaries    ldscore.py:681-746
 ├─ --h2   -> fastldsc/sumstats.py:781 estimate_h2(args, log)
 │     Reference(args, log)                            sumstats.py:413-501
 │        ldscore_fromlist (files, cache)              :269-295   M_fromlist :298-315
 │     Trait(path, ref)  (_read_sumstats + hash join)  :528-638
 │     _h2_one(args, log, ref, t, out)                 :705-757
 │        _merge_ref (drop rows without w)             :650-670
 │        defaults: two_step=30 | chisq_max            :716-731
 │        regressions.Hsq.fast(...) | regressions.Hsq(...)   :733-740   <- numerical core
 │        hsqhat.summary(...) -> log; .cov/.delete/.results files   :741-756
 │     many traits: _pmap_fork(work, ...) -> .h2_summary.tsv  :797-845
 ├─ --rg   -> sumstats.py:1099 estimate_rg -> _pair_data (:952-1012) -> _rg_pair (:1015-1057)
 │        regressions.RG.fast | RG                       <- numerical core
 └─ --h2-cts -> sumstats.py:856 cell_type_specific
```

### 2.2 What the core consumes (verified by driving it from arrays)

**LD Scores** (`ldscore.ld_scores`, `ldscore.py:269`):
- `geno` is a `BedFile`-like object with these attributes:
  - `bed`: flat uint8, SNP-major PLINK 2-bit;
  - `n_all`, `bps` = ceil(n/4), `n`;
  - `keep`: int64 individual indices, or None;
  - `kept_snps`: int64, after the MAF filter;
  - `m`;
  - `counts`: (m, 4) int32 genotype counts.

  `BedFile.__init__` (`:99-154`) only needs the file for `np.memmap` (`:104`). Everything
  after that is array code.
- Allele coding: `unpack` (`:172-184`) maps 2-bit codes {0, 1, 2, 3} to {0, missing, 1, 2},
  that is, **copies of A2**. The sign does not matter for r², which is all ldsc computes.
- Standardization: mean-imputed, divided by the **population SD** (`mean(g²)`, `:195`).
- r² is LDSC's unbiased version, `r² − (1 − r²)/(n − 2)` (`:297-298`).
- `block_left[j]` is the first SNP within `max_dist` of SNP j (`:203-216`). The coordinates
  are SNP index (`--ld-wind-snps`), BP (`--ld-wind-kb` × 1000) or cM.
- **The pairs actually used follow LDSC's chunk plan** (`make_plan`, `:219-246`): the window
  is rounded up to a multiple of `chunk` (default `--chunk-size 50`). For an exact window,
  pass `chunk=1`, which gives the same speed in the C kernel.
- Annotations are a CSR triple `(indptr int64, indices int32, data float64)` of the
  (m, n_annot) matrix. Output: (m, n_annot) float64 with `l2[j, k] = Σ_i r²_ij a_ik`.
- `M` per annotation is the column sum of the annotation matrix. `M_5_50` restricts it to
  panel MAF > 0.05 (`:694-702`). With no annotation, `M = m` and `M_5_50` is the count of
  MAF > 0.05 SNPs.

**h2 regression** (`regressions.py`). Two equivalent cores:
- `Hsq.fast(z, N, ld, wld, idx, M, n_blocks=200, intercept=None, twostep=None, want_lambda=True)`
  (`:514-535`) handles a single LD Score column:
  - `z`, `N`: (k,) float64 for the k merged SNPs;
  - `ld`: (m_ref,) reference LD Scores (CLI: `ref.x_tot`, the row sums);
  - `wld`: (m_ref,) weight LD Scores;
  - `idx`: (k,) int64, strictly ascending rows of `ld` / `wld`;
  - `M`: shape **(1, 1)**.

  Everything has to be C-contiguous float64 / int64 because it goes straight to C.
- `Hsq(y=chi², X (m_ref, n_annot), rows (k,) or None, w (k,), N (k,), M (1, n_annot), n_blocks, intercept, twostep, old_weights, extra, x_tot)`
  (`:491-500`) handles any number of annotations.
- Verified: on the same inputs the two agree to 1e-10.
- **Weights:** `w` is the LD Score of the regression SNPs (the `--w-ld` file). Reference rows
  with no weight are dropped before the regression (`sumstats.py:659-663`).
- **Defaults set by the CLI, not by the core** (`sumstats.py:716-731`):
  - one annotation and a free intercept: `twostep = 30`;
  - several annotations: `old_weights = True` and
    `chisq_max = max(0.001·max N, 80)`;
  - `--no-intercept` means `intercept = 1`.

  **An in-memory API must reproduce these defaults, or it will not give the CLI's numbers.**
- The jackknife uses `n_blocks = min(n_snp, n_blocks)` contiguous blocks in the merged order
  (`get_separators`, `regressions.py:31-33`).
- `N` enters per SNP. The design is scaled by `N/Nbar` with `Nbar = mean(N)`
  (`regressions.py:252, 413-417`).
- The fit runs under `np.errstate(divide='raise', invalid='raise')` (`:233-236`), so a
  negative weight raises `FloatingPointError` instead of returning NaN.

**rg** (`RG.fast(z1, z2, N1, N2, ld, wld, idx, M, intercept_hsq1, intercept_hsq2, intercept_gencov, n_blocks, twostep, hsq1, hsq2)`,
`regressions.py:720-733`):
- `z2` must already be sign-aligned to trait 1. `_pair_data` (`sumstats.py:952-1012`) does
  the merge and allele check, using the LDSC policy from `falconer/sumstats.py:130`.
- Passing `hsq1` / `hsq2` reuses a trait's h2 fit across pairs (`sumstats.py:1038-1049`).

### 2.3 Entanglement

- **Clean:** `regressions.py` as a whole, and `ldscore.ld_scores` / `get_block_lefts` /
  `make_plan` / `dense_to_csr`.
- **Entangled:**
  - `Reference.__init__` mixes file reads (`:423-433`, `:465-477`) with pure array set-up
    (`:445-501`).
  - `_h2_one` mixes the default-setting decisions, logging, the call to the core, and three
    optional file writes.
  - `ldscore()` interleaves file parsing, filters, the kernel call and writing.
  - The whole CLI passes the argparse `Namespace` (`args`) down, and `copy.copy`s it to vary
    per trait (`sumstats.py:707, 814`).

### 2.4 What it reports

| quantity | where it lives | returned? |
|---|---|---|
| h2 (observed scale), se | `Hsq.tot`, `.tot_se` | `estimate_h2` returns the `Hsq` for one trait, a `DataFrame` for many. **`fastldsc.main` discards both** (`fastldsc.py:173`) |
| intercept, se; ratio, se | `.intercept`, `.intercept_se`, `.ratio`, `.ratio_se` | in the object, but **`'NA'` strings** when not defined (`regressions.py:257, 510-511`) |
| mean χ², λ_GC | `.mean_chisq`, `.lambda_gc` | in the object |
| partitioned: coef, cat, prop, enrichment (+cov, se) | `.coef`, `.coef_cov`, `.cat`, `.prop`, `.enrichment`, `.M_prop` | in the object |
| partitioned with `--overlap-annot`: Prop._h2, Enrichment_p, ... | `_overlap_output` (`regressions.py:548-589`) returns a `DataFrame` | written to `.results` |
| jackknife delete values | `.tot_delete_values` (n_blocks, 1), `.part_delete_values`, `.intercept_delete_values`, `.jknife` (`JK` namedtuple) | in the object; files only with `--print-delete-vals` |
| liability-scale h2 | `h2_obs_to_liab(1, P, K)` × tot | **only in the printed summary** and the many-trait table |
| rg, se, z, p | `RG.rg_ratio`, `.rg_se`, `.z`, `.p` (`'NA'` when an h2 ≤ 0) | `estimate_rg` returns the list. The \|rg\| > 1.2 "out of bounds" rule applies **only in `summary()`** |
| timings | global `TIMER` (`util.py:70-101`) | `--timing` prints them |
| LD Scores | (m, n_annot) array | written to `.l2.ldscore.gz`, `.M`, `.M_5_50`; summaries to the log |

### 2.5 Global state and side effects

- BLAS environment variables are set before NumPy is imported, and only if NumPy is not
  already imported (`fastldsc.py:110-115`).
- `Logger` always opens `<out>.log` for writing, even with `--quiet` (`util.py:41`).
- `set_print_options` changes pandas and NumPy print options globally (`util.py:59-67`); the
  CLI needs this for LDSC-identical output text.
- Module caches:
  - `_LD_MEMO` holds the last reference read (`sumstats.py:266-275`);
  - the C SNP hash map is created in `Reference.__init__` (`:488`), and the
    `fl_snpmap_free` the kernel offers is never called;
  - `TIMER` is a module global.
- The many-trait path forks with `multiprocessing` ('fork' context) through the global
  `_WORK` (`sumstats.py:111-140`); children call `fl_serial(1)`.
- The kernel calls `omp_set_num_threads` (`_kernel.c:300, 829`).
- `--cache-dir` writes `.npz` caches.
- No `sys.exit` calls; errors are exceptions.

---

## 3. greml

### 3.1 Call graph

```
bin/falconer greml ... -> exec greml/fastgreml.py
greml/fastgreml.py:14 main(argv)
   argparse (:15-80); BLAS env vars = --num_threads (:82-83, no effect if numpy already imported)
   inout.read_grm_list (:106) / read_ids (:111) / read_table (:112-113)
   jobs: one joint model | --each_trait | --pairwise | Cox (:120-141)
   inout.build_design(ids, phen, traits, weights, covar, names)   inout.py:32-56
   GRMSet(prefixes, ids, nthreads)            grm.py:62-105   (reads .grm.bin once, union of individuals)
   per job (:158-342):
      independent_columns(X)                  inout.py:59-70  (pivoted QR, float32, rel. tol 1e-5)
      standardize Y: center, / population SD  :170-173
      Q, Rq = qr(X, economic)                 :184
      subset / mask / eigendecomposition      :189-225
      solver = auto -> direct if n*T <= 12000 else chol     :227-231
      Model(grms, Y, Q, rw, n_probes, seed, distribution, solver, double, cg_tol, ..., share=prev, mask)
                                              reml.py:421-490          <- numerical core
      binary / Cox: glmm.fit_pql | marginal.fit_reml (:245-291), writes .glmm.*.csv inline
      Gaussian: theta0 = he_init | mph | falconer.reml.profile (:293-320)
                theta = model.fit(theta0, max_iter, tol)   reml.py:903-989
                write_outputs(...)              :348-427   <- all derived numbers computed here
   .summary.csv when several jobs (:343-344)
```

### 3.2 What the core consumes

**`GRMSet`** (`grm.py:62-105`) holds:
- `G`: list of K packed lower triangles, **column-major, float32, length n(n+1)/2**,
  **not yet divided** by `wt`;
- `wt`: (K,) float64 normalizers;
- `names`, `ids`, `n`, `K`;
- `lib`: the C kernel;
- `nt`: number of threads;
- `_ptrs`.

The effective GRM is `G[k] / wt[k]`, applied inside every kernel call. MPH files store
`int32 n, float32 wt` and then the packed triangle (`:85-90`); GCTA files have `wt = 1`
(`:91-93`). `__init__` takes only file prefixes and ids. But every other method is array
code, and a GRMSet built through `__new__` from a dense matrix works (verified, about 10
lines: `G = [A.T[np.triu_indices(n)].astype(float32)]`, `wt = [1]`).

**`Model(grms, Y, Q, rw=None, n_probes=100, seed=0, distribution='Rademacher', solver='pcg', double=False, cg_tol=1e-5, control_variates=True, log=print, share=None, nystrom=True, mask=None)`**
(`reml.py:421-490`):
- `Y`: (n, T) float64, **already centered and divided by the population SD**
  (`fastgreml.py:170-173`).
- `Q`: (n, c) orthonormal basis of the covariates (economic QR). The covariates are
  **as given**: an intercept column is only made when no `--covariate_names` are given
  (`inout.py:46-50`, the MPH convention).
- `rw`: (n, T) error-variance weights.
- `theta` layout: one block per trait pair (g, k) with k ≤ g, in `model.blocks` order; each
  block has K GRM components followed by the error term (`reml.py:436-440`). `theta` is in
  standardized-phenotype units.
- Probes come from `np.random.RandomState(seed)` (`reml.py:523`); Z and G·Z are computed for
  **every** solver in `_make_base` (`:516-541`).
- `share=prev`: a model on the same `GRMSet` reuses the probes and G·probes (`:485-489`).
  This is the many-traits and many-replicates handle.
- `fit(theta0, max_iter=20, tol=0.01)` uses MPH's trust-region dogleg with average
  information (`:903-989`). It converges when the predicted Δlog-L < tol and the Newton
  fraction is ≥ 0.995 (`:945`); the CLI floors tol at 1e-4 (`fastgreml.py:104`). On
  convergence, the returned `theta` includes the final dogleg step, which is never evaluated.
  `AI` / `ev`, and so the standard errors and `Py`, are those of the iterate before it
  (`:944-981`). The step is below tolerance by construction and this matches MPH's output, but
  a structured result should say so.
- `--solver direct` uses **single precision** unless `--double` (`reml.py:464`). The smoke
  test shows the two agree to within 0.0000 SE.
- log-L is reported relative to the null model (`reml.py:991-997`).

**`falconer.reml.reml(A, y, X=None, eig=None)`** (`falconer/reml.py:174-218`, the shared core):
- `A`: n×n float64 kinship; `y`: (n,); `X`: (n, c) **without** an intercept, which is always
  added (`:181`).
- `eig=(S, U)` reuses a decomposition (`eigen(K)`, `:167-171`). Several traits on one GRM
  then cost O(n²) each for the rotation.
- Returns `dict(vg, ve, vp, se_vg, hsq, hsq_se, logL, logL0, lrt, pval, n)`.
- `kinship(X)` (`:160-164`) expects **SNP-major** standardized genotypes (p × n) and divides
  by the number of polymorphic SNPs.
- fastgreml's `--solver eigen` uses `profile` only to start the iterations (`fastgreml.py:308-316`).

**Falconer never builds a GRM from genotypes for greml.** The GRM is the caller's: its
scaling, its SNP weighting and its `wt`. popstatgensim keeps ownership of that convention.

### 3.3 Entanglement

`main` has a single body for parsing, design building, GRM loading, choosing the solver and
mask or cache, fitting, deriving results, writing files, and printing.
- `write_outputs` (`:348-427`) computes `cov = inv(AI)` plus the Monte-Carlo inflation
  (`:355-358`), BLUEs (`:372-378`), the liability scale (`:406-427`) and P y, interleaved
  with `open()` / `write`.
- `inout.write_vc` computes the original-unit variances, PVE, enrichment and their
  covariances, and writes them in the same loop. It does return `par, cov_s, pve, pve_var`
  (`inout.py:73-120`).
- `write_cor` computes genetic correlations with delta-method SEs, writes a CSV, and returns
  the rows (`:123-153`).
- The binary and Cox path writes its CSVs inline (`fastgreml.py:270-279`).

The numerical pieces are each small, so carving them out is mechanical. But it is the one
place where the result really does not exist as a value today.

### 3.4 What it reports

| quantity | where | returned? |
|---|---|---|
| (co)variance components, original units, se | `.mq.vc.csv` `var`, `seV` | no (file and print) |
| PVE (= h2 per component), se; enrichment, se | `.mq.vc.csv` | no |
| full sampling covariance of all parameters | `.mq.vc.csv` trailing columns | no |
| genetic correlations per component and total, se | `.mq.cor.csv` | no |
| fixed effects, se, p, covariance | `.mq.blue.csv` | no |
| P y per individual | `.mq.py.csv` | no |
| iteration history: logLL, Δlog-L predicted, Newton fraction, gradient norm | `.mq.iter.csv` (the gradient norm is only in `model.history`) | no |
| converged flag, iterations, Monte-Carlo error of SEs | printed | `model.converged`, `model.mc_rel` exist |
| timings, CG statistics | printed | `model.timing`, `model.solver.n_cg` |
| liability h2 (`--prevalence`) | `.liab.csv` | no |
| binary / Cox: tau, se, h2 on the underlying scale, BLUEs | `.glmm.vc.csv`, `.glmm.blue.csv` | `res` dict from `fit_pql` / `fit_reml` |
| multi-job summary (trait, n, h2, iterations, converged, seconds) | `.summary.csv` | no |

`main` returns `None`.

### 3.5 Global state and side effects

- BLAS environment variables (`fastgreml.py:82-83`).
- `log = print` throughout; `Model(log=...)` is injectable.
- The kernel has **no NumPy fallback** (`kernel.py:42-48`) and is built with
  `-march=x86-64-v3` (`:22`).
- The kernel functions take an explicit thread count (`self.nt`), so nothing in OpenMP is
  global.
- No forking, no `sys.exit`, no temporary files.
- Memory: the direct solver holds n×n float32 or float64; the probes hold K·n·T·100 float32.

---

## 4. prscs

### 4.1 Call graph

```
bin/falconer prscs ... -> exec prscs/fastprscs.py
prscs/fastprscs.py  (module level :45-47: all *_NUM_THREADS = 1 at import)
 :149 main(argv)
   parse_param(argv)  getopt; print; sys.exit on errors / --help   :64-146
   kernel.check()  (compiles, binds SciPy LAPACK + NumPy CBLAS, pins BLAS to 1 thread,
                    checks the RNG is bit-identical to NumPy)        kernel.py:134-236
   parse.Reference(ref_dir) snpinfo_<1kg|ukbb>_hm3                    parse.py:47-94
   parse.Bim(bim_prefix)                                             parse.py:97-120
   parse.Sumstats(file) ; parse_sumstats(ref, bim, sst, n, chrom)    parse.py:123-229
        -> sst_dict: SNP, BP, A1, A2, MAF, BETA (standardized), FLP
   per chromosome batch:
     LDReader.load(chrom, sst_dict, nthr, svd_fallback)              mcmc.py:112-159
        h5py blocks -> subset + flip -> PSD projection -> LD(blocks, sizes)
     Chain(ld, BETA, n, a, b, phi, n_iter, n_burnin, thin, seed, ...)   mcmc.py:174-216   <- core
     run(chains, nthr, verbose, stream)                              mcmc.py:288-308   <- core
     ch.check(); write_chain(...)                                    mcmc.py:229-241, 311-345
```

### 4.2 What the core consumes (verified)

- **`LD(blocks, sizes)`** (`mcmc.py:23-49`):
  - `blocks` is a list of C-contiguous float64 (m_b, m_b) **correlation** matrices for the
    matched SNPs.
  - Each block is already subset to the matched SNPs and sign-flipped by
    `outer(FLP, FLP)`. In the CLI it has also been replaced by `(R + V'SV)/2`
    (`psd_block`, `:52-71`, PRS-CS's PSD projection).
  - `sizes` is cosmetic; the sampler uses only the cumulative boundaries `bs`.
  - `LD` copies each block into C memory (`fp_ld_new`) and must be `close()`d.
- **`Chain(ld, beta_mrg, n, a=1, b=0.5, phi=None, n_iter=1000, n_burnin=500, thin=5, seed=None, write_pst=False, count_kept=False, label=None, linalg='fast')`**
  (`:177-216`):
  - `beta_mrg` is (p,) float64, the **standardized marginal effect** with respect to the
    target `.bim` A1. It is computed as `BETA/SE/sqrt(N)`, or as
    `sign(BETA)·|Φ⁻¹(P/2)|/sqrt(N)`, and is sign-flipped if the summary-statistic alleles are
    swapped (`parse.py:205-216`). In other words it is `z/sqrt(N)`.
  - It must be in the same SNP order as the concatenated blocks; `plan` checks the order and
    the count (`mcmc.py:100-109`).
  - `n` is a scalar GWAS sample size.
  - `phi=None` means phi is learned from the data ("auto").
  - The RNG is `np.random.RandomState(seed)`, legacy MT19937 (`:197`). `seed=None` is not
    reproducible.
- `run(chains, n_threads, verbose, stream)` runs any number of chains (traits ×
  chromosomes × phi) in the C thread pool. The result does not depend on `n_threads`; the
  self-check verifies this.
- **Results stay in the chain:**
  - `beta_est` (p,): posterior mean, **per standardized genotype**;
  - `psi_est` (p,);
  - `beta_pst` (p, n_kept): with `write_pst=True`;
  - `phi_est`, `sigma_est` (set by `collect`, `:221-227`);
  - `info` (sampler diagnostics: error code, block, LAPACK info, GIG draws and trials).

  The CLI writes `beta_est / sqrt(2·MAF·(1−MAF))` using the **reference snpinfo MAF**,
  flipped to the `.bim` A1 (`mcmc.py:317-322`, `parse.py:220-225`).
- Verified: built from in-memory correlation blocks of simulated genotypes, it runs and
  returns `beta_est`, `phi_est` and `sigma_est`.

### 4.3 Entanglement

- Parsing is file-bound but separate from the numerics: `parse.py` builds `sst_dict` with
  plain Python lists.
- `LDReader.load` mixes HDF5 reads (`:120-128`) with the PSD projection (`:129-159`); the
  projection is easy to split off.
- `main` interleaves batching, printing and writing, but contains no numerics of its own.
- `sigma_est` is **never written**, though PRS-CS users sometimes want it.

### 4.4 What it reports

| quantity | where | returned? |
|---|---|---|
| posterior mean effects (per allele, or standardized with `--beta_std`) | `<out>_pst_eff_a1_b0.5_phi<...>_chr<c>.txt` | in `Chain.beta_est` (standardized) |
| psi (local shrinkage) | `_pst_psi_` file with `--write_psi` | `Chain.psi_est` |
| posterior samples | in the effect file with `--write_pst` | `Chain.beta_pst` |
| phi (auto) | printed | `Chain.phi_est` |
| residual variance sigma | **not reported** | `Chain.sigma_est` |
| matched / wanted SNP counts, overlap warning | printed, stderr | in `sst_dict` (`n_comm`, `n_wanted`) |
| SVD fallback blocks, GIG diagnostics | stderr | `LD.svd_fallback_blocks`, `Chain.info` |
| sampling time | printed | `run()` returns `{'stream', 'seconds'}` |

### 4.5 Global state and side effects

- At import, the script sets all `*_NUM_THREADS = 1` (`fastprscs.py:45-47`).
- `kernel.lib()` **limits BLAS to one thread process-wide, permanently**
  (`kernel.py:40-67, 138`). This is required for bit-for-bit agreement with PRS-CS, because
  OpenBLAS's threaded `dpotrf` rounds differently. It **changes every later NumPy BLAS call
  in an embedding process** (verified).
- The kernel binds function pointers into SciPy's LAPACK and NumPy's CBLAS
  (`kernel.py:79-107, 164-187`). Swapping NumPy or SciPy inside one process would invalidate
  them; that is not a practical concern.
- `sys.exit` in `parse_param` (`fastprscs.py:81-140`).
- Output goes to stdout through `print`; warnings go to `sys.stderr`.
- Compiles to the package directory, or to `$TMPDIR` (`kernel.py:116`).
- `LD` and `Chain` own C memory; `__del__` frees it, but explicit `close()` is better.

---

## 5. How the packages import, and what `pip install -e` needs

**Today:**
- `falconer/` is a real package. Its `__init__.py` is a docstring only and imports nothing
  heavy, on purpose: tools pin BLAS before NumPy is loaded.
- The tool packages are top-level names that live inside the tool directories:
  `ldsc/fastldsc/`, `greml/fastgreml/`, `prscs/fastprscs/` (and `twas/fasttwas/`).
- They are found because the CLI puts the tool directory first on `sys.path`
  (`cli.py:76`). They then find `falconer` through path hacks:
  - `ldsc/fastldsc/__init__.py:7-10` inserts the checkout root **and `twas/`**, because
    MESC uses fasttwas;
  - `greml/fastgreml/__init__.py:8-10`;
  - `prscs/fastprscs/parse.py:28-31`.
- Each tool directory holds **both** a script and a package of the same name
  (`ldsc/fastldsc.py` next to `ldsc/fastldsc/`). The package shadows the script, so the
  `main()` functions are not importable by module name. The CLI runs them with `exec`.

**Tested** on a throwaway copy of the tree in a throwaway venv; the shared venv was not
touched. A `pyproject.toml` with a setuptools `package-dir` mapping works with
`pip install -e`:

```toml
[tool.setuptools]
packages = ["falconer", "fastldsc", "fastgreml", "fastprscs", "fasttwas"]
[tool.setuptools.package-dir]
falconer = "falconer"
fastldsc = "ldsc/fastldsc"
fastgreml = "greml/fastgreml"
fastprscs = "prscs/fastprscs"
fasttwas = "twas/fasttwas"
[tool.setuptools.package-data]
"*" = ["*.c", "*.h"]
```

All four packages then import from any working directory. The in-memory prototype gives
identical numbers through the installed packages, and the kernels compile into the package
directories (that is, into the checkout) on first use.

**What it takes to expose `import falconer.ldsc` / `.greml` / `.prscs`:**
- The cheapest route is to keep the physical layout and the mapping above, and add thin
  modules to `falconer/`: `falconer/ldsc.py`, `falconer/greml.py`, `falconer/prscs.py`
  (alternatively a PEP 562 `__getattr__`). These would hold the new API functions and import
  `fastldsc` / `fastgreml` / `fastprscs` **lazily inside functions**, so that
  `import falconer` stays light.
- Moving the packages physically under `falconer/` would break the `_ROOT` path arithmetic
  (three `dirname`s), every script and bench path (`eval/`, `*/bench`, `*/tests` invoke
  `ldsc/fastldsc.py` etc. by path), and `cli.COMMANDS`. Not worth it now.

**What breaks or stays awkward:**
- The **CLI only works from a checkout**: `cli.py` finds the scripts at `ROOT/<tool>/fast*.py`.
  An editable install is fine. A wheel would ship no scripts unless the `main()` functions
  move into the packages (for example `fastldsc/cli.py`), with the scripts kept as shims.
- A **non-editable install** puts the kernel sources into site-packages:
  - if that is read-only, ldsc silently falls back to NumPy (much slower);
  - greml **fails** (it has no fallback);
  - prscs uses `$TMPDIR`;
  - `falconer.build` returns None, so `_geno`, `_susie` and the rest fall back or fail per
    caller.

  The real fix is to build the kernels at install time (setuptools `Extension`s loaded with
  ctypes, or a build hook). **Recommendation: editable only, for now.**
- The path hacks remain and are harmless. They still put the checkout root and `twas/` on
  `sys.path` (verified), which makes `ldsc`, `greml`, ... importable as namespace packages.
  This is pollution, but no name clashes with popstatgensim or common libraries were found.
- `numpy`, `scipy`, `pandas` are the dependencies; `h5py` is optional (prscs file path only)
  and `threadpoolctl` is optional.

---

## 6. Shared core: which pieces should accept in-memory genotypes

| module | today | recommendation |
|---|---|---|
| `falconer/geno.py` `Bed` | `__init__(prefix, bim=None, fam=None, mmap=False)` reads `.bed` (`:46-61`); everything else works on `self.packed` (m, ceil(n/4)) uint8. Dosage = copies of **A1** (`:24-29`); `standardized` divides by the **n−1** SD (`:109`) and returns SNP-major (m, n) | Add `Bed.from_packed(packed, n, bim=None)` and `Bed.from_dosage(G (n, m) int8, bim=None)` (packing to 2 bits takes about 15 lines; prototyped for this survey). `bim` optional (a DataFrame of SNP / A1 / A2 / CHR / BP) |
| `ldsc/fastldsc/ldscore.py` `BedFile` | its own reader: **A2**, **n** SD, LDSC's MAF filter rule (`:145`) | Give it the same two constructors (verified: a subclass that skips the memmap reproduces direct r² to 1e-14). Do **not** switch it to `falconer.geno`; its conventions are LDSC's. |
| `falconer/reml.py` | already in-memory | Use as is. Expose `eig` reuse prominently |
| `falconer/sumstats.py` | allele algebra is pure array code (`:29-147`); `read` is file-bound (`:157-168`) | Keep. In-memory paths take aligned arrays and skip alignment; add `from_frame(df)` only if popstatgensim wants id and allele checks |
| `falconer/threads.py` | `pin_blas` sets environment variables (`:15-23`) | Add a `blas_threads(n)` context manager wrapping `threadpoolctl` (an optional dependency, already present) for in-process callers |

**One in-memory genotype source, two readers.** The API should define a single genotype input
type: packed 2-bit (m, ceil(n/4)) plus `n`, plus optional per-SNP metadata. It can also
accept a dense int8 (n, m) dosage and pack it once. `falconer.geno.Bed` and
`fastldsc.ldscore.BedFile` would both be constructed from it, each keeping its own allele and
SD rule. The simulator must record which allele its dosage counts. Packing costs O(n·m/4)
and is negligible next to LD Scores. A dense float path would make the C kernels
inapplicable.

---

## 7. Recommended seams

### 7.0 The prototype behind these recommendations

A scratch script (not committed) drove each core from arrays, with no files:
- packed simulated genotypes → `ldscore.ld_scores` (matches direct r²);
- → `Hsq.fast` and `Hsq` (agree);
- `falconer.reml.reml`, and fastgreml `Model` on a `GRMSet` built from a dense matrix
  (agree to 2e-8);
- correlation blocks → `mcmc.LD` → `Chain` → `run` (runs, posterior tracks the simulated
  effects).

It ran both with explicit `sys.path` entries and through the editable install above. The
functions below are named for the module that would hold them; all are new code that *calls*
the existing cores, with no duplicated numerics.

### 7.1 Result objects (all tools)

Each function returns a dataclass with:
- the scalar estimates and their SEs as floats, using **NaN where the code uses `'NA'`**;
- arrays (delete values, covariance matrices, per-SNP posteriors) as NumPy arrays;
- `converged` / `n_iter` / `diagnostics` where applicable;
- `timing` (a dict of seconds);
- `messages` (a list of the log lines the CLI would print);
- `to_dict()`: a flat `{name: float}` view for popstatgensim's logs.

The CLI keeps its exact text by formatting from the result object. The existing
`Hsq.summary`, `Gencov.summary` and `RG.summary` methods become formatters over it. For
greml, the file writers take the result object instead of computing.

### 7.2 ldsc

```python
# falconer/ldsc.py
def ld_scores(geno, window, coords=None, annot=None, chunk=50, maf_min=None, keep=None,
              n_threads=1) -> LDScoreResult      # l2 (m, k), M (k,), M_5_50 (k,), maf (m,), kept (m,)
    # carved from ldscore.ldscore():571-649 (BedFile -> get_block_lefts -> dense_to_csr -> ld_scores)
    # and :694-702 (M, M_5_50). geno: packed/dense source (section 6). window in units of coords
    # (SNP index when coords is None). chunk=50 reproduces LDSC; chunk=1 gives the exact window.

class LDSCReference:                                # carved from Reference.__init__:445-501
    @classmethod
    def from_arrays(cls, ld, w_ld, M, names=None, snp=None): ...
    #   ld (m, k) float64, w_ld (m,) (NaN = no weight), M (k,); snp ids optional (only for id joins)
    #   holds x_tot, novar_cols, has_w; reused across every trait and replicate

def h2(z, N, ref, rows=None, *, n_blocks=200, intercept=None, two_step='auto', chisq_max='auto',
       samp_prev=None, pop_prev=None) -> H2Result
    # carved from sumstats._h2_one:709-740 minus logging; 'auto' reproduces :716-722.
    # rows: positions into ref (ascending); None = all rows. Chooses Hsq.fast vs Hsq as :733-740.
    # H2Result: h2, h2_se, intercept, intercept_se, ratio, ratio_se, mean_chisq, lambda_gc,
    #   coef, coef_se, coef_cov, cat, cat_se, prop, prop_se, enrichment, M_prop, delete_values,
    #   n_snp, n_blocks, twostep_filtered, h2_liab, h2_liab_se (when prevalences given)

def rg(z1, N1, z2, N2, ref, rows=None, *, n_blocks=200, intercepts=(None, None, None),
       two_step='auto', h2_cache=None) -> RGResult
    # carved from sumstats._rg_pair:1015-1057 (already nearly pure: replace args.* with keywords).
    # z2 must be aligned to trait 1. RGResult: rg, rg_se, z, p, h2_1, h2_2 (H2Result), gencov, gencov_se,
    #   gencov_intercept(_se), out_of_bounds flag (the |rg| > 1.2 rule from summary(), now a field)

def h2_files(...), rg_files(...)    # the existing file path, now calling h2() / rg()
```

What can be precomputed and reused:
- **LD Scores** and the `LDSCReference` built from them: once per genotype panel, shared by
  every trait and replicate. This is the expensive part (O(n · m · window)).
- **The jackknife separators** depend only on the number of SNPs, so they come free.
- With `h2_cache`, an rg sweep reuses each trait's h2 fit; the CLI already does this.

The per-trait cost is then O(m) with the single-annotation C path.

### 7.3 greml

```python
# falconer/greml.py
class GRMSet:  # existing class, plus
    @classmethod
    def from_arrays(cls, grms, wt=None, names=None, n_threads=1): ...
    #   grms: list of (n, n) arrays or of packed float32 lower triangles; wt: (K,) normalizers (default 1)

def fit(grms, Y, X=None, rw=None, *, solver='auto', init='he', double=False, n_probes=100, seed=0,
        distribution='Rademacher', cg_tol=1e-5, max_iter=20, tol=0.01, add_intercept=True,
        prevalence=None, share=None, log=None) -> GremlResult
    # carved from fastgreml.main's per-job body :166-334 (standardize, QR, solver choice, Model, init, fit)
    # plus the arithmetic of write_outputs :355-358, :372-378, :406-427, write_vc :76-97 and write_cor :127-150.
    # Y (n, T) raw phenotypes; X (n, c) covariates; add_intercept=True differs from the MPH CLI default
    # (inout.py:46-50) on purpose: say so in the docstring.
    # GremlResult: theta (std units), var (original units), var_se, pve, pve_se, enrichment, enrichment_se,
    #   cov (full), rg / rg_se (T > 1), blue / blue_se, Py (optional), logL, history (list of dicts),
    #   converged, mc_rel, timing, model (for share=)

def fit_glmm(grms, y, X=None, *, family='logit'|'probit'|'cox', event=None, estimator='reml',
             prevalence=None, ...) -> GlmmResult      # carved from :245-291

def h2_eigen(K=None, y=..., X=None, eig=None) -> dict     # = falconer.reml.reml, re-exported
```

What can be precomputed and reused:
- `GRMSet` (one packing per GRM; the dominant memory);
- `Model(share=prev)`, which reuses the probes and G·probes across traits and replicates on
  the same GRM and individuals (`reml.py:485-489`);
- for one GRM and a quantitative trait, **`eig = falconer.reml.eigen(K)` once, then
  `falconer.reml.reml(None, y, X, eig=eig)` per replicate**: O(n²) per trait after one
  O(n³) decomposition. This is the right default for simulation loops.

Missing individuals per trait are handled by masking in `fastgreml.py:189-200`
(`Model(mask=...)`), which avoids gathering a sub-GRM.

### 7.4 prscs

```python
# falconer/prscs.py
def ld_from_blocks(blocks, psd=True, svd_fallback=True, n_threads=1) -> mcmc.LD
    # carved from LDReader.load:129-159 (PSD projection on the kernel's threads) after the HDF5 read.
    # blocks: list of (m_b, m_b) correlation matrices, already in the effect vector's order and allele
    # orientation. Reusable across traits, phi values and replicates; close() when done.

def standardized_marginal(beta=None, se=None, p=None, n=...) -> np.ndarray
    # parse.py:205-216: beta/se/sqrt(n), or sign(beta)*|ndtri(p/2)|/sqrt(n)

def fit(ld, beta_mrg, n, *, a=1.0, b=0.5, phi=None, n_iter=1000, n_burnin=500, thin=5, seed=None,
        keep_samples=False, count_kept=False, linalg='fast', n_threads=1, maf=None) -> PrscsResult
    # carved from fastprscs.main:224-256 (Chain + run + check + collect), no files.
    # beta_mrg may be (p,) or (p, T), and phi a list: one chain per (trait, phi), all in one run().
    # PrscsResult: beta_std (posterior mean per SD), beta_per_allele (if maf given; mcmc.py:317-322),
    #   psi, phi_est, sigma_est, samples (optional), diagnostics (Chain.info), seconds
```

What can be precomputed and reused: the `LD` object, which the CLI already caches per
(SNP list, flips) (`fastprscs.py:217-222`). The SVD projection is the expensive set-up; each
chain is O(n_iter · Σ m_b²).

`fit` must wrap its work in a `threadpoolctl` limit that is *restored* on exit, instead of
calling `kernel.lib()`'s permanent `limit_blas_threads()`. That means changing `kernel.lib`
to apply the limit only for the duration of a call, and taking care that bit-identity with
PRS-CS still holds (prscs's self-check covers it).

### 7.5 Thread and process discipline (all tools)

- All new functions take `n_threads` and run inside
  `threadpoolctl.threadpool_limits(n_blas)`.
- None of them sets environment variables or forks.
- The many-trait fork pool stays a CLI feature: popstatgensim parallelizes replicates
  itself.
- Never call `falconer.cli.main` in-process.

---

## 8. The rest of the suite: what a simulator would feed each

| tool | in-memory entry today | inputs a simulator would supply |
|---|---|---|
| susie | `falconer.susie.susie(X, y)`, `susie_ss(XtX, Xty, yty, n)`, `susie_rss(z, R, n)` (`susie.py:486-640`): already in-memory | per locus: genotypes and phenotype, or z with an LD matrix R and n; true causal set for scoring |
| coloc | `falconer.coloc.abf(beta1, varbeta1, beta2, varbeta2)`, `coloc.susie(fit1, fit2)` (`coloc.py:55, 230`): in-memory | two traits' per-SNP beta / var, or two SuSiE fits, at one locus with shared SNP order |
| twas | `fasttwas.weights.fit_gene(win, pheno, opt, ...)` (`weights.py:229`); `win` is a genotype window object | expression panel genotypes plus expression per gene (cis-window), GWAS z on the same SNPs, an LD reference |
| impute | `falconer.impute.dense(C, typed, untyped, Zo)`, `from_blocks` (`impute.py:110-155`): in-memory | reference LD (or genotypes) and z of typed SNPs; masks of typed and untyped SNPs |
| smr | `falconer.smr.run(ref, traits)` (`smr.py:949`) on aligned objects; BESD readers | eQTL summary data (probe × cis-SNP beta / se), GWAS beta / se, reference genotypes for HEIDI LD |
| magma | `falconer.magma.gene_analysis(beds, genes, traits)` (`magma.py:604`) takes `geno.Bed` objects plus per-SNP χ² and N | reference genotypes (in-memory `Bed`), gene → SNP map, per-SNP χ² and N; gene sets |
| pops | `falconer.pops.run(annot, store, magmas, opt, sink)` (`pops.py:687`) | gene × feature matrix, MAGMA gene z-scores per trait, gene locations for leave-one-chromosome-out |
| mesc | CLI only (`ldsc/fastmesc.py`); runs the TWAS engine, then LDSC-style regression | individual expression and genotypes (or expression scores), GWAS z, LD Scores; same LD Score inputs as ldsc |
| sldp | CLI only (`ldsc/fastsldp.py`), four preprocessing stages to files | reference genotypes (for the SVD of each LD block), signed annotations, GWAS z, LD-block boundaries |

Common data contracts suggested by this table:
1. an in-memory genotype source with per-SNP metadata;
2. per-SNP summary statistics as aligned arrays (beta, se, z, N) on that source's SNP order;
3. LD blocks or matrices keyed by block boundaries in that order;
4. a GRM container.

A popstatgensim design that offers these four will serve ldsc, greml and prscs now, and
susie, coloc, impute, magma and sldp later.

---

## 9. Open points for a decision

- **Intercept default for greml.** The CLI follows MPH and adds no intercept when covariates
  are named; `falconer.reml` always adds one. An API default of `add_intercept=True` is
  proposed.
- **PRS-CS thread pinning.** Keep exact bit-identity with PRS-CS by scoping the one-thread
  limit to the call, or drop the identity guarantee for in-process use. Scoping is proposed;
  it keeps both.
- **Install mode.** Editable `pip install -e` with the package-dir mapping (works today with
  no source moves, once `pyproject.toml` is added), against building the kernels at install
  time (more work, needed only for non-checkout installs).
- **The tolerance of the ldsc self-check's REML stationarity test**
  (`ldsc/tests/selfcheck.py:119`) fails on this cluster's BLAS by a factor of about 1.3; this
  is upstream's call.
