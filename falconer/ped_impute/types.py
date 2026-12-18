"""Relationship types of pedImpute: codes, labels, degree, kinship and reversal.

A pair (id1, id2) of people has a type read from id1's point of view.  With one most recent
common ancestor (a = 1) or a couple of them (a = 2), at u generations above id1 and v
generations above id2, the type is the code

    u{u}v{v}a{a}

so 'u1v0a1' is "id2 is id1's parent", 'u2v1a2' is "id2 is id1's aunt or uncle" and
'u1v1a2' is "full siblings".  A human label (PAR, FS, HS, ...) is a view of the code.
Reversing the pair swaps u and v: the reverse of 'u1v0a1' is 'u0v1a1' (id2's child).
Twins and duplicates are one person, 'u0v0a1'.

The type space of version 1 (design section 2.2, decisions D-0045 and D-0047, Q4):

    degree 0   TW   twin or duplicate
    degree 1   PAR CHI FS
    degree 2   HS GP GC AV NN DFC
    degree 3   1C  HAV HNN  GAV GNN  GGP GGC
    degree 4+  deg4, deg5, ...   one class per degree (degree only, no type)
    distant    DS a relative of degree d_max + 1 to D, degree not distinguished (D-0063)
    other      UN unrelated (beyond degree D, or no common ancestor);  CX complex (anything else)

There is no consanguinity in version 1: kinship is the outbred value
phi = a * (1/2)**(u + v + 1), and the degree is the nearest integer to -log2(phi) - 1, so
the kinship of degree d is 2**-(d + 1).  A double first cousin pair has two couples of common
ancestors (a = 4 ancestors, u = v = 2) and kinship 1/8, degree 2.  The degree classes
'deg1', 'deg2', ... also exist as codes, for evidence that only speaks of degrees (their
kinship is that of the degree).  'UN' has kinship 0 and no degree; 'CX' has neither (NaN
kinship, no degree).  'DS' (distant) has no single degree either: it covers the degrees just
beyond the last degree class up to a conventional D (`pairs.D_DISTANT_DEFAULT`), above which
pairs are called unrelated, and is scored by a mixture over those degrees (`distant`); its
nominal kinship is 0, like 'UN', since no path is implied.

Scalar functions take a code or a label and return Python values; the `*_array` functions
take a sequence of codes and return NumPy arrays (degree -1 where there is none).

Public names: RelType, TYPES, EXPLICIT_CODES, UNRELATED, DISTANT, COMPLEX, NO_DEGREE, type_code,
parse_code, degree_class, is_degree_class, get_type, label, degree, kinship, reverse,
is_symmetric, type_space, degree_of_kinship, kinship_of_degree, kinship_array, degree_array,
reverse_array.
"""
import math
import re
from dataclasses import dataclass

import numpy as np

__all__ = ['RelType', 'TYPES', 'EXPLICIT_CODES', 'UNRELATED', 'DISTANT', 'COMPLEX', 'NO_DEGREE',
           'type_code', 'parse_code', 'degree_class', 'is_degree_class', 'get_type', 'label',
           'degree', 'kinship', 'reverse', 'is_symmetric', 'type_space', 'degree_of_kinship',
           'kinship_of_degree', 'kinship_array', 'degree_array', 'reverse_array']

UNRELATED = 'UN'
DISTANT = 'DS'
COMPLEX = 'CX'
NO_DEGREE = -1          # degree in the array functions for 'UN', 'DS' and 'CX'

_CODE = re.compile(r'^u(\d+)v(\d+)a(\d+)$')
_DEG = re.compile(r'^deg(\d+)$')


def type_code(u, v, a):
    """The code 'u{u}v{v}a{a}' of a type."""
    return 'u%dv%da%d' % (int(u), int(v), int(a))


def parse_code(code):
    """(u, v, a) of an explicit code 'u{u}v{v}a{a}'; ValueError for anything else."""
    m = _CODE.match(str(code))
    if m is None:
        raise ValueError('%r is not a type code of the form u{u}v{v}a{a}' % (code,))
    return tuple(int(x) for x in m.groups())


def degree_class(d):
    """The code 'deg{d}' of the degree class d (d >= 1)."""
    d = int(d)
    if d < 1:
        raise ValueError('degree classes start at 1, got %d' % d)
    return 'deg%d' % d


def is_degree_class(code):
    """True for 'deg{d}' codes."""
    return _DEG.match(str(code)) is not None


def kinship_of_degree(d):
    """The kinship of degree d: 2**-(d + 1) (degree 0, twins: 1/2)."""
    return 2.0 ** -(int(d) + 1)


def degree_of_kinship(phi):
    """The degree of an outbred kinship phi > 0: round(-log2(phi) - 1); None for phi <= 0 or
    NaN."""
    if not (phi > 0):
        return None
    return int(round(-math.log2(phi) - 1))


@dataclass(frozen=True)
class RelType:
    """One relationship type.

    code      'u{u}v{v}a{a}', 'deg{d}', 'DS', 'UN' or 'CX'
    label     short name ('FS', 'AV', 'deg4', 'UN', ...)
    u, v, a   ancestry of an explicit type (None for degree classes, 'DS', 'UN', 'CX')
    degree    int, or None for 'DS', 'UN' and 'CX'
    kinship   outbred kinship (0.0 for 'DS' and 'UN', NaN for 'CX')
    text      what the type says, from id1's point of view
    """
    code: str
    label: str
    u: object
    v: object
    a: object
    degree: object
    kinship: float
    text: str

    @property
    def explicit(self):
        """True for an explicit u{u}v{v}a{a} type."""
        return self.u is not None

    @property
    def reverse_code(self):
        """The code of the same pair read from id2's point of view."""
        if self.explicit:
            return type_code(self.v, self.u, self.a)
        return self.code

    @property
    def reverse(self):
        """The `RelType` of the same pair read from id2's point of view."""
        return TYPES[self.reverse_code]

    @property
    def symmetric(self):
        """True when reversing the pair leaves the type unchanged."""
        return self.reverse_code == self.code


def _explicit(u, v, a, lab, text):
    phi = a * 0.5 ** (u + v + 1)
    return RelType(type_code(u, v, a), lab, u, v, a, degree_of_kinship(phi), phi, text)


# (u, v, a, label, text); every reverse is in the list too
_EXPLICIT = [
    (0, 0, 1, 'TW', 'twin or duplicate'),
    (1, 0, 1, 'PAR', 'id2 is a parent of id1'),
    (0, 1, 1, 'CHI', 'id2 is a child of id1'),
    (1, 1, 2, 'FS', 'full siblings'),
    (1, 1, 1, 'HS', 'half siblings'),
    (2, 0, 1, 'GP', 'id2 is a grandparent of id1'),
    (0, 2, 1, 'GC', 'id2 is a grandchild of id1'),
    (2, 1, 2, 'AV', 'id2 is an aunt or uncle of id1'),
    (1, 2, 2, 'NN', 'id2 is a niece or nephew of id1'),
    (2, 2, 4, 'DFC', 'double first cousins'),
    (2, 2, 2, '1C', 'first cousins'),
    (2, 1, 1, 'HAV', 'id2 is a half aunt or uncle of id1'),
    (1, 2, 1, 'HNN', 'id2 is a half niece or nephew of id1'),
    (3, 1, 2, 'GAV', 'id2 is a great aunt or uncle of id1'),
    (1, 3, 2, 'GNN', 'id2 is a great niece or nephew of id1'),
    (3, 0, 1, 'GGP', 'id2 is a great-grandparent of id1'),
    (0, 3, 1, 'GGC', 'id2 is a great-grandchild of id1'),
]

TYPES = {}
for _t in _EXPLICIT:
    _r = _explicit(*_t)
    TYPES[_r.code] = _r
TYPES[UNRELATED] = RelType(UNRELATED, 'UN', None, None, None, None, 0.0,
                           'unrelated, or related only through the background')
TYPES[DISTANT] = RelType(DISTANT, 'DS', None, None, None, None, 0.0,
                         'a distant relative, beyond the last degree class up to degree D '
                         '(degree not distinguished)')
TYPES[COMPLEX] = RelType(COMPLEX, 'CX', None, None, None, None, math.nan,
                         'related through more than one line, not modeled explicitly')

# explicit codes in the order of the table above (degree, then listing order)
EXPLICIT_CODES = tuple(type_code(t[0], t[1], t[2]) for t in _EXPLICIT)
_BY_LABEL = {t.label: t.code for t in TYPES.values()}
_TYPE_CACHE = dict(TYPES)
for _lab, _code in _BY_LABEL.items():
    _TYPE_CACHE[_lab] = TYPES[_code]


def _degree_type(d):
    return RelType(degree_class(d), degree_class(d), None, None, None, d, kinship_of_degree(d),
                   'a relative of degree %d, type not distinguished' % d)


def get_type(code):
    """The `RelType` of a code ('u1v1a2', 'deg4', 'DS', 'UN', 'CX') or label ('FS', ...).  Any
    degree class 'deg{d}' with d >= 1 is accepted.  KeyError for anything else."""
    s = code if type(code) is str else str(code)
    t = _TYPE_CACHE.get(s)
    if t is not None:
        return t
    m = _DEG.match(s)
    if m:
        d = int(m.group(1))
        if d >= 1:
            t = _degree_type(d)
            _TYPE_CACHE[s] = t
            return t
    raise KeyError('unknown relationship type %r' % (s,))


def label(code):
    """The short label of a code ('u1v1a2' -> 'FS'); 'deg{d}', 'DS', 'UN' and 'CX' are their
    own."""
    return get_type(code).label


def degree(code):
    """The degree of a type (int), or None for 'DS', 'UN' and 'CX'."""
    return get_type(code).degree


def kinship(code):
    """The outbred kinship of a type: a * (1/2)**(u + v + 1), 2**-(d + 1) for a degree
    class, 0.0 for 'DS' and 'UN', NaN for 'CX'."""
    return get_type(code).kinship


def reverse(code):
    """The code of the same pair read from id2's point of view (u and v swapped).  Degree
    classes, 'DS', 'UN' and 'CX' are their own reverse.  A label gives a code."""
    return get_type(code).reverse_code


def is_symmetric(code):
    """True when the type is its own reverse (TW, FS, HS, 1C, DFC, degree classes, ...)."""
    return get_type(code).symmetric


def type_space(d_max=4, *, include_other=True, distant=False):
    """The codes of the type space up to degree d_max (design section 2.2): the explicit
    types through degree 3, 'deg4' ... 'deg{d_max}', 'DS' when `distant`, and 'UN' and 'CX'
    when include_other.  d_max >= 3 (the default 4 is KING-only input; 6 when segments are
    present)."""
    d_max = int(d_max)
    if d_max < 3:
        raise ValueError('d_max must be at least 3 (explicit types go through degree 3)')
    out = list(EXPLICIT_CODES) + [degree_class(d) for d in range(4, d_max + 1)]
    if distant:
        out.append(DISTANT)
    if include_other:
        out += [UNRELATED, COMPLEX]
    return out


def kinship_array(codes):
    """Kinship of each code in a sequence, as a float array."""
    if isinstance(codes, np.ndarray) and codes.ndim == 1 and codes.size > 64:
        u, inv = np.unique(codes, return_inverse=True)
        vals = np.array([get_type(c).kinship for c in u.tolist()], dtype=np.float64)
        return vals[inv.ravel()]
    return np.array([get_type(c).kinship for c in codes], dtype=np.float64)


def degree_array(codes):
    """Degree of each code in a sequence, as an int array (NO_DEGREE = -1 for 'DS', 'UN',
    'CX')."""
    if isinstance(codes, np.ndarray) and codes.ndim == 1 and codes.size > 64:
        u, inv = np.unique(codes, return_inverse=True)
        vals = np.array([NO_DEGREE if get_type(c).degree is None else get_type(c).degree
                         for c in u.tolist()], dtype=np.int64)
        return vals[inv.ravel()]
    return np.array([NO_DEGREE if get_type(c).degree is None else get_type(c).degree
                     for c in codes], dtype=np.int64)


def reverse_array(codes):
    """Reverse of each code in a sequence, as a str array."""
    if isinstance(codes, np.ndarray) and codes.ndim == 1 and codes.size > 64:
        u, inv = np.unique(codes, return_inverse=True)
        vals = np.array([reverse(c) for c in u.tolist()], dtype=str)
        return vals[inv.ravel()]
    return np.array([reverse(c) for c in codes], dtype=str)
