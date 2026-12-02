"""fam_impute: imputation of non-genotyped relatives' genotypes in families (design:
notes/fam_impute/fam_impute_design.md).

So far (task FI-1a) the data structures: `FamilyGraph` (the family input, with MZ groups
collapsed and int8 sex), kinship, Meuwissen-Luo inbreeding and Henderson's A^-1 on the
pedigree DAG (`_kinship`), and the result records `FamImputeResult` and `NodeImputeResult`.
The methods, the engine and `impute()` come with the later tasks.

Sex is int8 in popstatgensim's coding (0 female, 1 male, -1 unknown), shared with
falconer.ped_impute; `sex_from_plink` and `sex_from_ukb` convert file codes."""
from ._family import FamilyGraph, Couples, Components, Relatives, ProbandParents  # noqa: F401
from ._kinship import (inbreeding, kinship, kinship_matrix, a_inverse,  # noqa: F401
                       degree_of_kinship)
from ._result import (FamImputeResult, NodeImputeResult, STATUS_OBSERVED,  # noqa: F401
                      STATUS_IMPUTED, STATUS_NONE)
from ..ped_impute.schema import (SEX_FEMALE, SEX_MALE, SEX_UNKNOWN,  # noqa: F401
                                 sex_from_plink, sex_from_ukb)
