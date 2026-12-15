# falconer fam_impute

Imputation of the genotypes of family members who are not genotyped: the parents of a genotyped
proband (the parental sum $G_m+G_f$ that RDR and trio-style direct-effect analyses use), each
parent separately, any latent member of a pedigree, and effect-weighted sums of these (imputed
parental genetic values).

`fam_impute` is not one method but a registry of them, sharing one family input
(`FamilyGraph`), one streaming engine over genotypes in any Falconer form (`Bed`, packed, or
dense), and one result (`FamImputeResult`, `NodeImputeResult`). Every method except snipar is
linear in the genotypes, so it reduces to a sparse weight matrix fixed once per run, with closed-form
accuracies. It is distinct from `falconer impute` (summary-statistics imputation).

## In Python

```python
import numpy as np
from falconer import fam_impute as fi

# a sibship of two genotyped children (rows 0, 1) of latent parents (nodes 0, 1)
fam = fi.FamilyGraph.from_pedigree(mother=[-1, -1, 0, 0], father=[-1, -1, 1, 1], row=[-1, -1, 0, 1])
geno = np.random.default_rng(0).binomial(2, 0.3, size=(2, 1000)).astype(float)

res = fi.impute(geno, fam, method='best')      # or 'glaive', 'lin_FS', 'snipar', ...
res.par_sum                                     # (probands, SNPs) imputed G_m + G_f on 0..4
res.frame()                                     # per proband: target, source, theta, theta_perp, tau2,
                                                # and the information profile (profile.md)
fi.plan(fam, 'lin_FS').theta_perp               # accuracies without genotypes
fi.methods()                                    # the registry
```

Families come from a pedigree (`from_pedigree`), parent rows (`from_parents`), a PLINK-style
table (`from_table`), a pair table (`from_pairs`), alternative pedigrees (`from_ensemble`), or
pedImpute's output (`from_structure`).

## Methods and their explainers

Each explainer is one page of the mathematics behind a method or class of methods, states what it
assumes, and names the functions that implement it.

| key | explainer |
|---|---|
| notation, accuracy ($\theta$, $\theta^\perp$, $P$), when to use which | [methods/overview.md](methods/overview.md) |
| `observed`, and the $2p$ fill of missing calls | [methods/observed.md](methods/observed.md) |
| `af_pop`, `uaf_pop`, `af_pc`, `uaf_pc`, and the PC mean model | [methods/frequency.md](methods/frequency.md) |
| `lin_FS`, `lin_eqK`, `lin_leqK` (BLUP or equal weights) | [methods/linear.md](methods/linear.md) |
| `glaive` (covariance and precision forms, node targets) | [methods/gaussian.md](methods/gaussian.md) |
| input from pedImpute (expected or realized kinship, mixtures, soft membership) | [methods/pedimpute_input.md](methods/pedimpute_input.md) |
| dense cohorts (capped neighborhoods) | [methods/dense_cohorts.md](methods/dense_cohorts.md) |
| `snipar` (wrapper; see the snipar paper) | [methods/snipar.md](methods/snipar.md) |
| `snipar_pc` | [methods/snipar_pc.md](methods/snipar_pc.md) |
| `snipar_rel` (snipar with the relatives' prior) | [methods/snipar_rel.md](methods/snipar_rel.md) |
| `best` (transmission first, then the allele-level cascade), `best_proband` | [methods/best.md](methods/best.md) |
| imputed genetic values | [methods/genetic_values.md](methods/genetic_values.md) |
| imputed parents in RDR: who is left out ($\theta^\perp$ threshold) | [methods/rdr.md](methods/rdr.md) |
| the information profile: $\theta^\perp$ by source, the mean model and the mean weight | [methods/profile.md](methods/profile.md) |
| effective sample size (N_eff) for family GWAS and RDR, calibration check (`fam_impute.neff`); `plan.neff()`, `result.neff()`, `result.calibration()` and the per-SNP sums of stage 5 | [methods/neff.md](methods/neff.md) |

`snipar`, `snipar_pc` and `snipar_rel` need the in-memory API of the snipar fork:
`pip install "snipar @ git+https://github.com/nunorgcarvalho/snipar@arrays"`.

## Code and tests

The package is `falconer/fam_impute/` (one module per method in `falconer/fam_impute/methods/`);
tests are `tests/api/test_fam_impute_*.py`. The design these follow is
`notes/fam_impute/fam_impute_design.md` (revision 1).
