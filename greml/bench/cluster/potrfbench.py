import time, numpy as np, sys, ctypes, os
n = int(sys.argv[1]); mk = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(0)
A = rng.standard_normal((n, 300), dtype=np.float32)
H0 = np.asfortranarray(A @ A.T / 300 + 2 * np.eye(n, dtype=np.float32))
from scipy.linalg import lapack, blas
B = np.asfortranarray(rng.standard_normal((n, 111), dtype=np.float32))
for rep in range(2):
    H = H0.copy(order="F")
    t = time.time(); L, info = lapack.spotrf(H, lower=1, overwrite_a=1); t1 = time.time() - t
    t = time.time(); X, info = lapack.spotrs(L, B, lower=1); t2 = time.time() - t
    print("scipy   spotrf %.2fs  spotrs(111) %.2fs  inplace=%s" % (t1, t2, L is H or np.shares_memory(L, H)), flush=True)
if mk:
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    lib = ctypes.CDLL(mk, mode=ctypes.RTLD_GLOBAL)
    ci = ctypes.c_int
    for rep in range(2):
        H = H0.copy(order="F")
        info = ci(0); nn = ci(n); nr = ci(111)
        t = time.time(); lib.spotrf_(b"L", ctypes.byref(nn), H.ctypes.data_as(ctypes.c_void_p), ctypes.byref(nn), ctypes.byref(info)); t1 = time.time() - t
        X = B.copy(order="F")
        t = time.time(); lib.spotrs_(b"L", ctypes.byref(nn), ctypes.byref(nr), H.ctypes.data_as(ctypes.c_void_p), ctypes.byref(nn), X.ctypes.data_as(ctypes.c_void_p), ctypes.byref(nn), ctypes.byref(info)); t2 = time.time() - t
        print("mkl     spotrf %.2fs  spotrs(111) %.2fs info=%d" % (t1, t2, info.value), flush=True)
    H = H0.copy(order="F")
    t = time.time(); L, info = lapack.spotrf(H, lower=1, overwrite_a=1); t1 = time.time() - t
    print("scipy again spotrf %.2fs" % t1)
