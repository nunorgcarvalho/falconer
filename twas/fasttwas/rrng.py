"""R's default random number generator (Mersenne-Twister, set.seed scrambling) and
`sample()` with R >= 3.6 "Rejection" sampling, so that the cross-validation folds drawn
by FUSION (`set.seed(1); sample(N)`) and by cv.glmnet (`sample(rep(seq(nfolds), length = N))`)
can be reproduced without R."""
import numpy as np

_M32 = 0xFFFFFFFF


class RRandom(object):
    def __init__(self, seed):
        s = int(seed) & _M32
        for _ in range(50):
            s = (69069 * s + 1) & _M32
        key = np.empty(625, dtype=np.uint32)
        for j in range(625):
            s = (69069 * s + 1) & _M32
            key[j] = s
        # i_seed[0] is the position (set to 624 by FixupSeeds), the rest is the MT state
        self._bg = np.random.MT19937()
        self._bg.state = {'bit_generator': 'MT19937', 'state': {'key': key[1:].copy(), 'pos': 624}}
        self._buf = np.empty(0, dtype=np.uint64)
        self._pos = 0

    def _raw(self):
        if self._pos >= len(self._buf):
            self._buf = self._bg.random_raw(4096)
            self._pos = 0
        v = int(self._buf[self._pos])
        self._pos += 1
        return v

    def unif_rand(self):
        u = self._raw() * 2.3283064365386963e-10
        if u <= 0.0:
            return 0.5 * 2.328306437080797e-10
        if 1.0 - u <= 0.0:
            return 1.0 - 0.5 * 2.328306437080797e-10
        return u

    def _rbits(self, bits):
        v = 0
        n = 0
        while n <= bits:
            v1 = int(np.floor(self.unif_rand() * 65536))
            v = 65536 * v + v1
            n += 16
        if bits < 64:
            v &= (1 << bits) - 1
        return v

    def unif_index(self, dn):
        if dn <= 0:
            return 0
        bits = int(np.ceil(np.log2(dn)))
        while True:
            dv = self._rbits(bits)
            if dv < dn:
                return dv

    def sample(self, n):
        """sample(n) / sample.int(n): a random permutation of 1..n (returned 1-based)."""
        x = list(range(n))
        out = np.empty(n, dtype=np.int64)
        m = n
        for i in range(n):
            j = self.unif_index(m)
            out[i] = x[j] + 1
            m -= 1
            x[j] = x[m]
        return out

    def sample_vec(self, values):
        """sample(values) for a vector of length > 1."""
        values = np.asarray(values)
        return values[self.sample(len(values)) - 1]
