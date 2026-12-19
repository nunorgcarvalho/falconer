"""Summary statistics: one reader and one allele-alignment routine for the whole suite.

Every tool that takes GWAS (or eQTL) summary statistics has to do the same two things:
read a white-space separated table with some subset of SNP / A1 / A2 / Z / BETA / SE / P /
OR / N / CHR / BP, and decide for each SNP whether its alleles agree with a reference
(same, swapped, on the other strand) and whether the effect has to change sign.  The
original programs differ in the details; those details are kept here as named policies, so
that each tool keeps its rule but there is one implementation of the allele algebra:

    policy    alleles compared   SNP usable when                          sign flipped when
    LDSC      upper-case         both pairs non-ambiguous SNPs and they    swapped (either strand)
                                 match in one of the 4 orientations
    FOCUS     as given           as LDSC                                   as LDSC
    FUSION    upper-case         GWAS alleles are two different A/C/G/T    swapped (either strand)
                                 bases, not strand ambiguous (no match
                                 required)
    PRSCS     as given           both pairs are two different A/C/G/T      swapped, unless they also
                                 bases and match in one of the 4           match unswapped
                                 orientations (ambiguous SNPs kept)

Alleles are handled as small integer codes: A, C, G, T -> 0..3, anything else -> 4; the
complement of code c is 3 - c.
"""
import numpy as np
import pandas as pd

_CODE = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
OTHER = 4


class Coder(object):
    """Allele strings as small integers: A, C, G, T -> 0..3; every other string gets its own
    id >= 4 (so that equality of, say, two indel alleles can still be tested), missing
    values an id of their own.  With distinct=False everything else is 4.

    The ids of non-ACGT strings are assigned in order of first appearance: encode in one
    process (the parent) when several processes must agree on them."""

    def __init__(self, upper=True, distinct=True):
        self.upper, self.distinct = upper, distinct
        self.ids = dict(_CODE)

    def encode(self, arr):
        codes, uniq = pd.factorize(np.asarray(arr, dtype=object), use_na_sentinel=False)
        ids = np.empty(len(uniq), dtype=np.int32)
        for k, u in enumerate(uniq):
            if not self.distinct:
                ids[k] = _CODE.get(u.upper() if self.upper else u, OTHER) if isinstance(u, str) else OTHER
                continue
            # every missing value gets one id (it used to depend on its position in each call)
            key = (u.upper() if self.upper else u) if isinstance(u, str) else ('\0NA',)
            v = self.ids.get(key)
            if v is None:
                v = self.ids[key] = len(self.ids)
            ids[k] = v
        return ids[codes] if len(uniq) else np.zeros(0, dtype=np.int32)


CODER = Coder(upper=True)                       # upper-cased, distinct ids for non-ACGT alleles
_PLAIN = {True: Coder(True, False), False: Coder(False, False)}


def encode(arr, upper=True):
    """allele strings -> codes (A, C, G, T -> 0..3; anything else, including missing -> 4)"""
    return _PLAIN[bool(upper)].encode(arr).astype(np.int8)


def complement(c):
    """codes of the complementary alleles (non-ACGT codes unchanged)"""
    return np.where(c < 4, 3 - c, c)


def is_acgt(a1, a2):
    return (a1 < 4) & (a2 < 4)


def ambiguous(a1, a2):
    """A/T or C/G: the two strands cannot be told apart"""
    return is_acgt(a1, a2) & (a2 == 3 - a1)


def valid_snp(a1, a2):
    """two different bases that are not complementary"""
    return is_acgt(a1, a2) & (a1 != a2) & (a2 != 3 - a1)


class Relation(object):
    """How the allele pair (a1, a2) relates to the reference pair (r1, r2)."""

    def __init__(self, a1, a2, r1, r2):
        c1, c2 = complement(r1), complement(r2)
        self.same = (a1 == r1) & (a2 == r2)
        self.same_strand = (a1 == c1) & (a2 == c2)          # identical on the other strand
        self.swap = (a1 == r2) & (a2 == r1)
        self.swap_strand = (a1 == c2) & (a2 == c1)          # swapped on the other strand

    @property
    def unswapped(self):
        return self.same | self.same_strand

    @property
    def swapped(self):
        return self.swap | self.swap_strand

    @property
    def any(self):
        return self.same | self.same_strand | self.swap | self.swap_strand


class Policy(object):
    """An alignment rule (see the module docstring)."""

    def __init__(self, name, upper=True, need_valid=True, need_match=True, unswapped_first=False,
                 need_acgt=False):
        self.name, self.upper = name, upper
        self.need_valid, self.need_match, self.unswapped_first = need_valid, need_match, unswapped_first
        self.need_acgt = need_acgt

    def encode(self, arr):
        return CODER.encode(arr) if self.name == 'FUSION' else encode(arr, self.upper)

    def align(self, a1, a2, r1, r2):
        """(keep, flip) for allele codes a1, a2 of the data and r1, r2 of the reference"""
        rel = Relation(a1, a2, r1, r2)
        if self.name == 'FUSION':
            keep = is_acgt(a1, a2) & (a2 != complement(a1)) & (a1 != a2)
        elif self.need_valid:
            keep = valid_snp(a1, a2) & valid_snp(r1, r2) & rel.any
        else:
            keep = rel.any if self.need_match else np.ones(len(a1), dtype=bool)
        if self.need_acgt:
            # non-ACGT alleles all share one code, so two indels would 'match'; PRS-CS reads
            # only single A/C/G/T letters
            keep = keep & is_acgt(a1, a2) & is_acgt(r1, r2) & (a1 != a2) & (r1 != r2)
        flip = rel.swapped & ~rel.unswapped if self.unswapped_first else rel.swapped
        return keep, flip


LDSC = Policy('LDSC')
FOCUS = Policy('FOCUS', upper=False)
FUSION = Policy('FUSION', need_valid=False, need_match=False)
PRSCS = Policy('PRSCS', upper=False, need_valid=False, unswapped_first=True, need_acgt=True)
POLICIES = {p.name: p for p in (LDSC, FOCUS, FUSION, PRSCS)}


def align(a1, a2, r1, r2, policy=LDSC):
    return policy.align(a1, a2, r1, r2)


def lookup_tables(policy=LDSC):
    """(match, flip) boolean tables of length 625 indexed by ((a1*5 + a2)*5 + r1)*5 + r2,
    for kernels that align alleles by table look-up."""
    g = np.arange(625)
    a1, a2, r1, r2 = g // 125, (g // 25) % 5, (g // 5) % 5, g % 5
    keep, flip = policy.align(a1, a2, r1, r2)
    return keep.copy(), (keep & flip)


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def header(path):
    return list(pd.read_csv(path, sep=r'\s+', nrows=0).columns)


def read(path, required=('SNP', 'A1', 'A2', 'Z'), optional=(), strings=('SNP', 'A1', 'A2', 'CHR'),
         keep_default_na=False, na_values=('NA', '')):
    """A summary-statistics table as a DataFrame with the `required` columns and those of
    `optional` that the file has.  Identifier and allele columns are read as strings (so
    'T' is never a boolean and 'NA' is a missing value, not the string)."""
    head = header(path)
    for c in required:
        if c not in head:
            raise ValueError('%s: column %s not found' % (path, c))
    use = list(required) + [c for c in optional if c in head and c not in required]
    return pd.read_csv(path, sep=r'\s+', usecols=use, dtype={c: str for c in strings if c in use},
                       keep_default_na=keep_default_na, na_values=list(na_values))


# --------------------------------------------------------------------------
# overlap with a reference
# --------------------------------------------------------------------------
MIN_OVERLAP = 0.8


def overlap_note(found, wanted, name='', what='reference SNPs', threshold=MIN_OVERLAP):
    """No tool of the suite imputes summary statistics internally: imputation is a
    pre-processing step (`falconer impute`).  Each tool calls this after matching a GWAS to
    its reference and prints the returned line: a warning that recommends imputing when
    the GWAS has statistics for fewer than `threshold` of the `wanted` SNPs (None otherwise)."""
    if wanted <= 0 or found >= threshold * wanted:
        return None
    return ('WARNING: %sonly %d of %d %s (%.1f%%) have summary statistics. Nothing is imputed in this step; '
            'impute the summary statistics first (falconer impute --sumstats <file> --bfile <reference panel> '
            '--out <prefix>) and run this step on the imputed file.'
            % (name + ': ' if name else '', found, wanted, what, 100.0 * found / wanted))
