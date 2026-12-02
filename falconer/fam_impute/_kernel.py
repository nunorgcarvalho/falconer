"""The fused C kernel of the engine (design section 9.2, kernel 3; task FI-10).

`_famimpute.c` applies a stacked LinearPlan's sparse W straight from the packed 2-bit
genotypes: for each SNP of a block and each target it sums $w \\cdot \\mathrm{lut}_j[\\text{code}]$ over
the target's non-zeros, so the decoded (b, r) block and scipy's transposed copy of it are never
built.  `Fused` binds one stacked group to the kernel; the engine builds one per centered or
renormalized group when `Fused.available(...)` holds and otherwise runs its NumPy path, which is
the reference: the kernel sums the same non-zeros in the same order in float32 without
floating-point contraction, so its (b, t) block equals the NumPy path bit for bit, for every
block size and thread count.

It is used when the genotypes are packed (`Bed` or a `(packed, n)` tuple) and the mean model is
uniform; dense input and non-uniform means (`MeanModel.apply_centered`) take the NumPy path.
`FSG_NO_KERNEL=1` (all of falconer's kernels) or `use_fused(False)` (this one only) force the
NumPy path.
"""
import contextlib
import ctypes
import os

import numpy as np

from .. import build as _build
from . import _fill

__all__ = ['Fused', 'use_fused', 'available']

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_famimpute.c')
_state = {'on': True}


def _lib():
    lib = _build.load(_SRC, openmp=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        p, i64, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        # packed, bps, cols, b, indptr, nzrow, data, t, gptr, gmptr, gmem, gw, lut, mu, scale,
        # tcols, Y, ldy, filled, nt
        lib.fsg_fi_apply_centered.argtypes = [p, i64, p, i64, p, p, p, i64, p, p, p, p, p, p, p,
                                              p, p, i64, p, ci]
        lib.fsg_fi_apply_centered.restype = None
        # packed, bps, cols, b, indptr, nzrow, data, t, gptr, gmptr, gmem, gw, mu, scale, tcols,
        # Y, ldy, nt
        lib.fsg_fi_apply_renormalized.argtypes = [p, i64, p, i64, p, p, p, i64, p, p, p, p, p, p,
                                                  p, p, i64, ci]
        lib.fsg_fi_apply_renormalized.restype = None
        lib._fsg_ready = True
    return lib


@contextlib.contextmanager
def use_fused(flag):
    """Switch the fused kernel on or off inside a `with` block (the NumPy path is the
    reference the kernel is tested against)."""
    old = _state['on']
    _state['on'] = bool(flag)
    try:
        yield
    finally:
        _state['on'] = old


def available(src, mu):
    """True when the kernel can serve a run: it compiled and is not switched off, the genotype
    source is packed, and the mean model is uniform."""
    return bool(_state['on'] and src.packed is not None and mu.uniform and _lib() is not None)


class Fused:
    """A stacked group (`_plan.Stacked`) bound to the kernel.

    `apply(src, cols, mub, Y, nt)` writes the group's stored values for the block's SNPs into
    the columns `tcols` of the (b, t_total) float32 block Y, exactly as the NumPy path does.
    With `count_filled`, `filled` (t,) collects, per stacked target, the number of SNPs at
    which some stored member's call is missing (centered mode)."""

    def __init__(self, stk, tcols, count_filled=False):
        self.lib = _lib()
        W = stk.W0 if stk.W0 is not None else stk.W     # without the MZ groups' entries
        self.mode = stk.mode
        self.rows = stk.rows
        self.plans, self.offset = stk.plans, stk.offset
        self.t = int(W.shape[0])
        self.indptr = np.ascontiguousarray(W.indptr, dtype=np.int64)
        self.nzrow = np.ascontiguousarray(stk.rows[W.indices], dtype=np.int64)
        self.data = np.ascontiguousarray(W.data, dtype=np.float32)
        self.scale = np.ascontiguousarray(stk.scale, dtype=np.float32)
        self.tcols = np.ascontiguousarray(tcols, dtype=np.int64)
        # MZ groups: per target the groups (gptr), per group its member genotype rows (gmptr,
        # gmem) and whole weight (gw); empty when the stack holds none
        mz = stk.mz
        if mz is None:
            self.gptr = np.zeros(self.t + 1, dtype=np.int64)
            self.gmptr = np.zeros(1, dtype=np.int64)
            self.gmem = np.zeros(1, dtype=np.int64)
            self.gw = np.zeros(1, dtype=np.float32)
        else:
            self.gptr = np.ascontiguousarray(mz.tptr, dtype=np.int64)
            self.gmptr = np.concatenate([[0], np.cumsum(mz.k)]).astype(np.int64)
            self.gmem = np.ascontiguousarray(np.concatenate(
                [stk.rows[mz.members[g, :mz.k[g]]] for g in range(mz.target.size)]),
                dtype=np.int64)
            self.gw = np.ascontiguousarray(mz.weight, dtype=np.float32)
        self.filled = np.zeros(self.t, dtype=np.int64) if count_filled else None

    def apply(self, src, cols, mub, Y, nt):
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        mu32 = np.ascontiguousarray(mub, dtype=np.float32)
        ldy = Y.strides[0] // 4
        if Y.strides[1] != 4:
            raise ValueError('the output block must be C-contiguous along the targets')
        common = (_build.ptr(src.packed), src.bps, _build.ptr(cols), len(cols),
                  _build.ptr(self.indptr), _build.ptr(self.nzrow), _build.ptr(self.data), self.t,
                  _build.ptr(self.gptr), _build.ptr(self.gmptr), _build.ptr(self.gmem),
                  _build.ptr(self.gw))
        if self.mode == 'centered':
            lut = np.ascontiguousarray(_fill.decode_luts(src, mub, 'centered'), dtype=np.float32)
            self.lib.fsg_fi_apply_centered(
                *common, _build.ptr(lut), _build.ptr(mu32), _build.ptr(self.scale),
                _build.ptr(self.tcols), _build.ptr(Y), ldy, _build.ptr(self.filled), nt)
        else:
            self.lib.fsg_fi_apply_renormalized(
                *common, _build.ptr(mu32), _build.ptr(self.scale), _build.ptr(self.tcols),
                _build.ptr(Y), ldy, nt)
