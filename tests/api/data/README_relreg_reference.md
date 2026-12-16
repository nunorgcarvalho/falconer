# Reference for the relreg and sibreg equivalence tests

`falconer/relreg.py` and `falconer/sibreg.py` port the estimators of the PI's unpublished
sibling-regression replication package (modules `sibibd_lib`, `zipmech_lib`, `chain_lib` and
`sibrule_lib`). The package is not part of this repository, and none of its code is stored here.

The equivalence tests (`tests/api/test_relreg_api.py`, `tests/api/test_sibreg_api.py`, with
shared helpers in `tests/api/_relreg_reference.py`) check falconer against it in two layers:

- **Golden values (always run).** `relreg_golden.npz` holds the package's outputs (numbers,
  booleans and short text labels only) on seeded inputs that the tests generate themselves. The
  `test_golden__<function>` tests compare falconer's outputs on the same inputs with them, to a
  relative tolerance of 1e-10.
- **Live comparison (optional).** When the environment variable `FALCONER_SIBREG_REF` names a
  directory holding the package's modules, the `test_live__<function>` tests run the package on
  the same inputs and compare its outputs both with falconer and with the stored golden values
  (so a stale golden file is caught). Without the variable they are skipped.

On the O2 cluster our copy of the package is at

    /n/scratch/users/n/nur479/ukb_data/sibreg/reference/ukb_replication_package

so the live tests run with

    FALCONER_SIBREG_REF=/n/scratch/users/n/nur479/ukb_data/sibreg/reference/ukb_replication_package pytest tests/api/test_relreg_api.py tests/api/test_sibreg_api.py

Regenerate `relreg_golden.npz` (only needed when the seeded inputs in the tests or the reference
itself change) with

    FALCONER_SIBREG_REF=/path/to/ukb_replication_package python3 tests/api/_relreg_reference.py

The array keys are `<package function>__<output>`; the file loads with `allow_pickle=False`.

## Round 2: two traits, relationship types, strata and moderators

The PI's second, also unpublished, package (modules `relreg_lib` and `ukbext_lib`) extends the
first to the genetic covariance and correlation of two traits, pooling over relationship
types, strata with any number of levels, moderated regression and a few utilities. falconer's
counterparts (`relreg.fit_cross`, `relreg.pool`, `relreg.fit_by_reltype`,
`relreg.fit_cross_by_reltype`, `relreg.by_stratum`, `relreg.gxe` and the utilities
listed in the `relreg` module docstring) are checked against it in `tests/api/test_relreg_cross_api.py`
the same way, and its population-level covariance for several traits in unrelated samples
(`population_cross_covariance`) against `he.fit_cross` in `tests/api/test_he_cross_api.py`:

- **Golden values (always run).** `relreg_round2_golden.npz` (numbers only; keys
  `<package function>__<output>`), to a relative tolerance of 1e-10, except where the package
  computes in single precision (the covariate projection of a matrix and the population
  covariance: 1e-5).
- **Live comparison (optional).** Set `FALCONER_SIBREG_REF_ROUND2` to a directory holding the
  round-2 package. On the O2 cluster our copy is at

      /n/groups/price/nuno/h2est/data/input/sibreg_packages/round2/ukb_extension_package

  so the live tests run with

      FALCONER_SIBREG_REF_ROUND2=/n/groups/price/nuno/h2est/data/input/sibreg_packages/round2/ukb_extension_package pytest tests/api/test_relreg_cross_api.py tests/api/test_he_cross_api.py

Regenerate `relreg_round2_golden.npz` with

    FALCONER_SIBREG_REF_ROUND2=/path/to/ukb_extension_package python3 tests/api/_relreg_reference.py --round 2

Where falconer's convention differs from the package's (for example, differences between
relationship types are reported as "set minus reference"), the test converts before comparing; the module
docstring of `falconer/relreg.py` lists the differences.
