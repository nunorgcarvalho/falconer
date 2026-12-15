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
