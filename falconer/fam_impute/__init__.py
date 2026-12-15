"""fam_impute: imputation of non-genotyped relatives' genotypes in families (design:
notes/fam_impute/fam_impute_design.md).

Data structures (task FI-1a): `FamilyGraph` (the family input, MZ groups collapsed, int8 sex),
kinship, Meuwissen-Luo inbreeding and Henderson's A^-1 on the pedigree DAG (`_kinship`), and
the result records `FamImputeResult` and `NodeImputeResult`.

Machinery (task FI-1b), for the method authors (FI-2 lin, FI-3a glaive, FI-4 PC frequencies,
FI-5 snipar):
  * `Method`, `register`, `register_cascade`, `methods`: the registry (`_registry`): a method
    is a class in falconer/fam_impute/methods/<name>.py, registered under its keys, declaring
    coverage by tokens (`requires`) and, for a linear method, building a `LinearPlan`;
  * `LinearPlan`, `stack_plans`, `parent_moments`, `node_entries`, `assemble`: the sparse
    weight matrix and accuracies a linear method returns (`_plan`);
  * `impute`, `plan`: the streaming engine and the plan-only entry (`_engine`), over genotypes
    in any falconer form;
  * N_eff (fam_impute/methods/neff.md): the pure functions in `neff`; `plan.neff()` /
    `plan_neff(plans)` before genotypes, and at stage 5 the result's `neff_snp`,
    `theta_perp_emp`, `neff()` and `calibration()` (`_neff_stage`);
  * `MeanModel` (`_freq`): population ('pop', 'given') means; the expected-value fill
    (2 p, never p) is in `_fill`;
  * the PC mean (task FI-4, `MeanModel.pc` / `PCMeanModel`, `_pcfreq`): an ancestry-specific
    mean from a shrunk per-variant regression on PCs of unrelated individuals, with the shrunk
    latent-parent ancestry model; the covariance stays pooled;
  * `read_v1`, `write_v1`: the `fam_impute.v1` fileset (`_sink`);
  * RDR: `FamImputeResult.rdr_args()` and `rdr_inputs` (a fileset) feed `falconer.grm.rdr`,
    leaving out probands with theta_perp below `RDR_MIN_THETA_PERP` (`rdr_information`,
    decision D-0065);
  * methods so far: `observed`, `af_pop`, `uaf_pop`, `af_pc`, `uaf_pc`, and `snipar` (task
    FI-5: block method on the snipar fork's `snipar.imputation.arrays`; needs the fork, see
    methods/snipar.py,
    `snipar_pc` (FI-8: the same core on PC frequencies, the one-parent mate's through the fork's
    `mate_freqs`, backup on) and the `best` cascade (methods/best.py), the default of
    `impute`: `transmission` first whenever the run gives a pedigree and haplotype IBD segments
    in cM (D-0167; its kinship tilt off for now, on once the rare-SNP fix lands, D-0168; kappa 1, D-0165; `best:tilt=`, `best:tilt_kappa=`
    pass through), then the fallback cascade snipar_rel, glaive, lin_*, uaf_*, af_* for the runs
    and probands it does not serve; in a cascade a block method's NaN SNPs are filled per SNP
    by the next covering method and the probands marked 'transmission+glaive').  `source`,
    `result.transmission['path']` and `diagnostics['cascade_skipped']` record which method
    served each proband.

Gaussian engine, covariance form (task FI-3a): `glaive` (methods/gaussian.py) on
`_gaussian.covariance_plan` (per-group conditional-Gaussian solves, theta, theta_perp and its
decomposition by relationship class, block-diagonal P: a `GaussianPlan`);
`FamilyGraph.from_pairs` (the augmented pedigree of a pair table, `_augment`) and
`FamilyGraph.from_ensemble` (weighted alternative pedigrees, `FamilyEnsemble`, mixed by
glaive).

Gaussian engine, precision form and node targets (task FI-3b): `glaive:form=precision`
(`_precision.precision_plan`: Henderson's Q_LL factored once, the same BLUP as the covariance
form on the whole pedigree component, tau2 from a selected inverse by Takahashi's recurrences,
`selected_inverse`); `impute_nodes` (any pedigree node, latent or masked, ->
`NodeImputeResult`) and `node_plan` (its tau2 and theta without genotypes).

Sex is int8 in popstatgensim's coding (0 female, 1 male, -1 unknown), shared with
falconer.ped_impute; `sex_from_plink` and `sex_from_ukb` convert file codes."""
from ._family import FamilyGraph, Couples, Components, Relatives, ProbandParents  # noqa: F401
from ._kinship import (inbreeding, kinship, kinship_matrix, a_inverse,  # noqa: F401
                       degree_of_kinship)
from ._result import (FamImputeResult, NodeImputeResult, STATUS_OBSERVED,  # noqa: F401
                      STATUS_IMPUTED, STATUS_NONE, RDR_MIN_THETA_PERP, rdr_information)
from ._plan import (LinearPlan, BlockPlan, stack_plans, parent_moments, accuracy,  # noqa: F401
                    node_entries, assemble)
from ._freq import MeanModel  # noqa: F401
from ._pcfreq import PCMeanModel, ScoreModel, unrelated_rows  # noqa: F401
from ._registry import (Method, Context, Coverage, Cascade, register, register_cascade,  # noqa: F401
                        resolve, GRAPH_TOKENS, RUN_TOKENS)
from . import _registry
from ._sink import read_v1, write_v1, rdr_inputs, V1Sums, FixedPointView, encode_u16, decode_u16  # noqa: F401
from ._engine import impute, plan, Block  # noqa: F401
from ._neff_stage import plan_table as plan_neff  # noqa: F401
from ._gv import genetic_values, pgs, PGS, GeneticValues  # noqa: F401
from ._gaussian import GaussianPlan, covariance_plan, THETA_PERP_CLASSES  # noqa: F401
from ._ensemble import FamilyEnsemble  # noqa: F401
from ._precision import (impute_nodes, node_plan, NodePlan, precision_plan,  # noqa: F401
                         selected_inverse, PrecisionSystem)
from . import _fill  # noqa: F401
# Import the method modules now (they register themselves), THEN bind `methods`: importing the
# subpackage `methods` sets the attribute `fam_impute.methods` to the module, and the registry
# listing `methods()` (design 10.1) must be the name that survives.
_registry._load_builtin()
methods = _registry.methods
from ..ped_impute.schema import (SEX_FEMALE, SEX_MALE, SEX_UNKNOWN,  # noqa: F401
                                 sex_from_plink, sex_from_ukb)
