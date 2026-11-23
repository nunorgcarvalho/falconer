#!/usr/bin/env python3
"""The GSL-compatible random numbers of the kernel vs libgsl itself (via ctypes).
usage: test_gslrng.py /path/to/libgsl.so [/path/to/libgslcblas-or-openblas.so]"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import kernel  # noqa: E402

if len(sys.argv) > 2:
    ctypes.CDLL(sys.argv[2], mode=ctypes.RTLD_GLOBAL)
gsl = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
vp, d, ul = ctypes.c_void_p, ctypes.c_double, ctypes.c_ulong
gsl.gsl_rng_alloc.restype = vp
gsl.gsl_rng_alloc.argtypes = [vp]
gsl.gsl_rng_set.argtypes = [vp, ul]
gsl.gsl_rng_uniform.restype = d; gsl.gsl_rng_uniform.argtypes = [vp]
gsl.gsl_ran_gaussian.restype = d; gsl.gsl_ran_gaussian.argtypes = [vp, d]
gsl.gsl_ran_gaussian_ziggurat.restype = d; gsl.gsl_ran_gaussian_ziggurat.argtypes = [vp, d]
gsl.gsl_ran_gamma.restype = d; gsl.gsl_ran_gamma.argtypes = [vp, d, d]
gsl.gsl_rng_uniform_int.restype = ul; gsl.gsl_rng_uniform_int.argtypes = [vp, ul]
gsl.gsl_ran_discrete_preproc.restype = vp; gsl.gsl_ran_discrete_preproc.argtypes = [ctypes.c_size_t, vp]
gsl.gsl_ran_discrete.restype = ctypes.c_size_t; gsl.gsl_ran_discrete.argtypes = [vp, vp]
T = vp.in_dll(gsl, 'gsl_rng_mt19937')
lib = kernel.load()
bad = 0
for seed in (1, 7, 12345, 86399, 0):
    r = gsl.gsl_rng_alloc(T)
    gsl.gsl_rng_set(r, seed)
    ref = [gsl.gsl_rng_uniform(r) for _ in range(5)] + [gsl.gsl_ran_gaussian(r, 1.0) for _ in range(5)]
    for _ in range(1000):
        gsl.gsl_ran_gaussian(r, 1.0)
    ref.append(gsl.gsl_rng_uniform(r))
    ref += [gsl.gsl_ran_gamma(r, 200.0, 0.01) for _ in range(5)]
    ref += [float(gsl.gsl_rng_uniform_int(r, 20)) for _ in range(5)]
    ref += [gsl.gsl_ran_gaussian_ziggurat(r, 1.0) for _ in range(5)]
    P = np.array([0.7 * (0.0005 * (1 - 0.0005) ** i) + 0.3 / 50.0 for i in range(50)])
    g = gsl.gsl_ran_discrete_preproc(50, P.ctypes.data_as(vp))
    ref += [float(gsl.gsl_ran_discrete(r, g)) for _ in range(10)]
    ref.append(gsl.gsl_ran_gamma(r, 0.5, 2.0))
    ref.append(gsl.gsl_rng_uniform(r))
    out = np.zeros(len(ref))
    lib.ft_grng_test(seed, kernel.ptr(out))
    ref = np.array(ref)
    nd = int((ref != out).sum())
    bad += nd
    if nd:
        k = int(np.nonzero(ref != out)[0][0])
        print('seed %d: first difference at draw %d: gsl %.17g kernel %.17g' % (seed, k, ref[k], out[k]))
print('%d draws compared for 5 seeds, %d differ' % (5 * len(ref), bad))
