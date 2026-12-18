r"""The chain over copy configurations: TM-2b (design `descent_design.md` 4.5.3, decision
D-0106).

**Why.**  Most of the live states of the exact chain (`_chain`) are bookkeeping that the data
cannot see and the answer does not use: dormant meioses (they deliver an allele nobody
observed carries) and the ancestry of unshared haplotypes.  Many states share one **copy
configuration**, the joint IBD partition of the observed people's alleles and the targets'
alleles (design 2.3), which is all that the observation and stage C read.  Where the exact
chain exceeds its limits, this chain runs on configurations instead: up to $10^4$ live states
become at most a few hundred classes.

**The lumped chain.**  A class $c$ is a set of states with one key: the configuration (the
targets' two alleles told apart only by whom they share with, as in the prototype), the
window's own partition when links are in use, and the values of the bits whose value the
chain reads directly (the constant orientation bits, which choose the maps; label bits with
origin evidence; link value bits, which choose the link rates and the stationary law).  Inside
a class the states are weighted by their stationary law, which is uniform there, and the
chain forgets which state of the class it is in.  With $f_e(c\to c')$ the share of the states
of $c$ that event $e$ takes into $c'$:
  * hidden moves over an interval: the generator $\bar Q_{cc'}=\sum_e \ell_e f_e(c\to c')$,
    $\bar Q_{cc}=-\sum_e\ell_e\,(1-f_e(c\to c))$ (link events into invalid states are not
    moves), restricted to the classes compatible with the interval;
  * a point breakpoint: weight $\sum_e\lambda_e(x) f_e(c\to c')$;
  * a merged window: the events one at a time, each $(1-p_e)$ stay or $p_e$ move by $f_e$,
    keeping at most `kmax` events, as the exact chain;
  * start and restart weight: $|c|$ times the per-state stationary weight.
The shares do not depend on the position, so each class is **profiled once per chromosome**.
Its states are enumerated by the compiler's own depth-first search (`CompiledPedigree._search`)
on a **joint view** of the compiled pedigree (`joint_view`: the targets also observed, so its
observed partition is the configuration), with the key bits fixed, up to `lump_enum` states.
(The states of a class are not connected by single events: two children receiving the same
allele of a latent mother either way differ in two bits, so moves inside the class cannot
enumerate it.)  Every event is then applied to every state, or to a uniform sample of
`lump_samples` states of a larger class.  With the class enumerated whole and every state
used, this is exactly the prototype's lumped matrix (`descent_sim.Model.lumped_matrix`) in
continuous time; the tests check it against a brute-force lumping of the full chain.  A class
with more than `lump_enum` states (its enumeration stopped) has its shares from the states
found and its size from detailed balance with profiled neighbors of known size
($|c|\sum_e f_e(c\to c')=|c'|\sum_e f_e(c'\to c)$); with none, the enumeration cap is used
('guess'), and `log_z_complete` is False whenever a size is not exact.

**Root and restarts.**  An interval's classes are those of up to `lump_seed` states of a
capped enumeration (`StateSpace.start`) and every class reached from them by single events
inside the interval's compatible set (the class closure).  The root is the candidate interval
with the fewest classes.

**What it costs and what it gives.**  A class costs one search and up to `lump_samples` times
the number of events class evaluations (`lump_max_steps` bounds both per chromosome).  The
posteriors are weights on classes; `ChainResult.live` holds one representative state per class
(its configuration is the class's) and `ChainResult.bit_mean` the share of the class's states
with each bit set (label posteriors use it).  The prototype found the lumped chain
indistinguishable from the exact one unphased and within 0.003 of $\theta$ phased (the label of
a haplotype shared with no one is forgotten).  Its $\log Z$ is that of the lumped chain, not a
density of the segments under the pedigree: it is reported for comparison with the exact chain
and is **not for comparing pedigrees** (D-0106).

`mode='state'` keys each state by itself: the machinery then equals the exact chain (a test).
Lazy links (`StateSpace.lazy`) are not supported.

With the C kernel (`_kernel`), a class's listing (`members`) and the class ids of states
(`ids`) run in C, with the same outputs exactly; the Python code is the reference.
"""
import numpy as np
import scipy.linalg
import scipy.sparse as sps

from ._states import LimitExceeded
from . import _kernel
from ._rows import unique_rows
from ._chain import (_Runner, _Op, _Mat, _Dense, _Sparse, _Restart, ChainError, _Impossible,
                     ChainResult, _BASE_FILTER, _BASE_BACKWARD, _BASE_RERUN,
                     _TIE_RTOL, _TIE_ATOL)
from ._track import WINDOW, MASKED

__all__ = ['LumpedRunner']


class _UnifT(_Op):
    """exp(A) of a generator that is not symmetric, by uniformization (K10): back applies
    exp(A), fwd exp(A^T)."""

    def __init__(self, g, gt, src_idx, n):
        self.g, self.gt, self.src_idx, self.n = g, gt, src_idx, int(n)
        self.kept = np.arange(self.n)

    def fwd(self, v):
        x = np.zeros(self.n)
        x[self.src_idx] = v
        return self.gt.expm(x)[self.kept]

    def back(self, v):
        x = np.zeros(self.n)
        x[self.kept] = v
        return self.g.expm(x)[self.src_idx]

    def restrict(self, kept):
        self.kept = self.kept[kept]


def joint_view(cp):
    """The compiled pedigree with its targets also observed (unlabeled): the same bits,
    events and allele sources, so the same states; its observed partition is the joint
    partition of the observed people and the targets, the targets' two alleles told apart only
    by whom they share with, which is the configuration of the lumped chain."""
    from dataclasses import replace
    gen = np.asarray(cp.genotyped, bool).copy()
    gen[np.asarray(cp.targets, np.int64)] = True
    observed = np.flatnonzero(gen).astype(np.int64)
    observed = observed[np.argsort(np.asarray(cp.nodes)[observed], kind='stable')]
    obs_pos = np.full(cp.n, -1, dtype=np.int64)
    obs_pos[observed] = np.arange(observed.size)
    no = observed.size
    return replace(cp, genotyped=gen, observed=observed, _obs_pos=obs_pos,
                   pair_index=[(a, b) for a in range(no) for b in range(a + 1, no)])


class _Profile:
    """A class's event shares (module notes), over the usable events (positions into
    `_Classes.ev`): stay (Ef,), inv (Ef,) the share going to an invalid state, and the moves to
    other classes as flat arrays (event position de, class dc, share df)."""
    __slots__ = ('stay', 'inv', 'de', 'dc', 'df', 'by_e', 'n', 'complete', 'bitmean')

    def __init__(self, Ef, cnt_stay, cnt_inv, de, dc, cnt, n, complete, bitmean):
        self.n, self.complete, self.bitmean = n, complete, bitmean
        self.stay = cnt_stay / n
        self.inv = cnt_inv / n
        self.de, self.dc, self.df = de, dc, cnt / n
        self.by_e = [None] * Ef
        order = np.argsort(de, kind='stable')
        de_s = de[order]
        bounds = np.searchsorted(de_s, np.arange(Ef + 1))
        for e in range(Ef):
            sl = order[bounds[e]:bounds[e + 1]]
            self.by_e[e] = (dc[sl], self.df[sl])


class _Classes:
    """The classes of one chromosome's chain: keys, representatives, profiles (module
    notes)."""

    def __init__(self, runner, mode='config'):
        r = runner
        sp, cp, spec, o = r.sp, r.sp.cp, r.spec, r.o
        self.r, self.sp, self.cp, self.o = r, sp, cp, o
        self.mode = mode
        self.ev = np.flatnonzero(r.free)
        self.Ef = int(self.ev.size)
        self.masks = sp.event_masks[self.ev] if self.Ef else np.zeros((0, sp.nbytes), np.uint8)
        self.islink = r.link_ev[self.ev] if self.Ef else np.zeros(0, bool)
        kb = set(int(b) for b in spec.const_bits)
        for _, b, ob, _ in spec.evidence:
            kb.add(int(b))
            if ob >= 0:
                kb.add(int(ob))
        for g in spec.links:
            kb.update(int(b) for b in g['bits'])
        self.keybits = np.array(sorted(kb - set(sp.fixed)), np.int64)
        no = int(cp.observed.size)
        codes = []
        for j in range(no):
            codes += [2 * j, 2 * j + 1] if sp.lab_obs[j] else [2 * j, 2 * j]
        for t in range(int(cp.targets.size)):
            codes += [2 * no + 2 * t] * 2
        self.slot_codes = np.array(codes, np.int64)
        self.kid = {}
        self.reps = []
        self.rep_index = {}
        self.prof = []
        self.size = []                     # log size: exact, estimated, or None
        self.size_kind = []                # 'exact', 'balance', 'guess', or None
        self._pc = []                      # pair codes of the representative
        self._mi = []                      # map index of every event
        self.steps = 0
        self.n_sampled = 0
        self.max_enum = 0
        self.rng = np.random.default_rng(12345)
        self.cpj = joint_view(cp)
        # the C kernel (module notes), chosen once: its class table and `kid` must not mix
        self._kon = mode != 'state' and sp._kernel() is not None
        self._kj = None                    # the C kernel's plan of the joint view, on first use
        self._ktab = None                  # the C kernel's class table, on first use


    # -- keys -------------------------------------------------------------------------------

    @staticmethod
    def _canon(ids):
        """Each slot labeled by the first slot with its founder id (as
        `StateSpace.configurations`)."""
        S = ids.shape[1]
        order = np.argsort(ids, axis=1, kind='stable')
        srt = np.take_along_axis(ids, order, axis=1)
        newg = np.ones_like(srt, dtype=bool)
        newg[:, 1:] = srt[:, 1:] != srt[:, :-1]
        pos = np.where(newg, np.arange(S)[None, :], 0)
        pos = np.maximum.accumulate(pos, axis=1)
        firstslot = np.take_along_axis(order, pos, axis=1)
        canon = np.empty_like(firstslot)
        np.put_along_axis(canon, order, firstslot, axis=1)
        return canon.astype(np.int16 if S < 30000 else np.int32)

    def _partition(self, row):
        cls = {}
        for s, lab in enumerate(row.tolist()):
            cls.setdefault(lab, []).append(int(self.slot_codes[s]))
        return tuple(sorted(tuple(sorted(c)) for c in cls.values()))

    def ids(self, P, chunk=20000):
        """(k,) class id of each state of P (new classes are created with the state as
        representative); -1 for an invalid state.  Counts the states as class evaluations."""
        k = P.shape[0]
        out = np.empty(k, np.int64)
        if k == 0:
            return out
        self.steps += k
        if self.steps > self.o.lump_max_steps:
            raise LimitExceeded('steps', 'lumped chain: %d class evaluations' % self.steps)
        sp, cp = self.sp, self.cp
        if self._kon:
            if self._ktab is None:
                self._ktab = _kernel.ClassTable(sp._kplan[0], self.slot_codes, self.keybits)
            ids, new = self._ktab.ids(P, chunk)
            for i in new.tolist():                   # the classes created, in order (`_get`)
                self._new(P[i])
            return ids
        for a in range(0, k, chunk):
            Pc = P[a:a + chunk]
            if self.mode == 'state':
                valid = sp.valid(Pc)
                for i in range(Pc.shape[0]):
                    out[a + i] = self._get((bytes(Pc[i]),), Pc[i]) if valid[i] else -1
                continue
            bits = sp.unpack(Pc)
            valid = sp.resolve(bits)[1] if sp.has_links else np.ones(Pc.shape[0], bool)
            parts = []
            for links in ((True, False) if sp.has_links else (True,)):
                cm = sp.founder_ids(Pc, bits, links)
                H = sp.observed_ids(Pc, bits, cm)
                T = cm[:, cp.targets, :]
                parts.append(self._canon(np.concatenate(
                    [H.reshape(H.shape[0], -1), T.reshape(T.shape[0], -1)], axis=1)))
            S = parts[0].shape[1]
            kb = bits[:, self.keybits].astype(np.int16) if self.keybits.size else \
                np.zeros((Pc.shape[0], 0), np.int16)
            row = np.concatenate(parts + [kb], axis=1)
            u, first, inv = unique_rows(row, return_index=True)
            uid = np.empty(u.shape[0], np.int64)
            for q in range(u.shape[0]):
                i0 = int(first[q])
                if not valid[i0]:
                    uid[q] = -1
                    continue
                key = tuple(self._partition(u[q, m * S:(m + 1) * S]) for m in range(len(parts)))
                key = key + (tuple(u[q, len(parts) * S:].tolist()),)
                uid[q] = self._get(key, Pc[i0])
            out[a:a + Pc.shape[0]] = np.where(valid, uid[inv], -1)
        return out

    def _get(self, key, row):
        c = self.kid.get(key)
        if c is None:
            c = self.kid[key] = self._new(row)
        return c

    def _new(self, row):
        """A new class with representative `row`: its id."""
        c = len(self.reps)
        r = np.array(row, np.uint8).copy()
        self.reps.append(r)
        self.rep_index[bytes(r)] = c
        self.prof.append(None)
        self.size.append(None)
        self.size_kind.append(None)
        self._pc.append(None)
        self._mi.append(None)
        return c

    def of_reps(self, P):
        """Class ids of representative rows."""
        return np.array([self.rep_index[bytes(r)] for r in np.asarray(P, np.uint8)], np.int64)

    def rep_rows(self, cids):
        if len(cids) == 0:
            return np.zeros((0, self.sp.nbytes), np.uint8)
        return np.stack([self.reps[int(c)] for c in cids])

    def pair_codes(self, c):
        if self._pc[c] is None:
            self._pc[c] = self.sp.pair_codes(self.reps[c][None])[0]
        return self._pc[c]

    def compatible(self, cids, codes):
        """(len(cids),) bool: classes whose observation matches `codes` (negative: free).
        Pair codes of new classes are computed in one batch."""
        cids = [int(c) for c in cids]
        todo = sorted({c for c in cids if c >= 0 and self._pc[c] is None})
        if todo:
            pc = self.sp.pair_codes(self.rep_rows(todo))
            for c, row in zip(todo, pc):
                self._pc[c] = row
        m = np.asarray(codes) >= 0
        cv = np.asarray(codes)[m]
        return np.array([c >= 0 and bool(np.all(self._pc[c][m] == cv)) for c in cids], bool)

    def mapidx(self, c):
        """(Ef,) map index of each usable event in class c (constant over the class: the bits
        that choose maps are in the key)."""
        if self._mi[c] is None:
            self._mi[c] = self.r._mapidx(self.reps[c][None])[0][self.ev]
        return self._mi[c]

    # -- profiles ---------------------------------------------------------------------------

    def _neighbors(self, X):
        """Class ids (len(X), Ef) of every usable event applied to the states X."""
        n = X.shape[0]
        if self._kon and not self.sp.has_links and self.Ef:
            # K9: the same ids and classes, created in the same order
            if self._ktab is None:
                self._ktab = _kernel.ClassTable(self.sp._kplan[0], self.slot_codes, self.keybits)

            def count(k):
                if k == 0:
                    return
                self.steps += k
                if self.steps > self.o.lump_max_steps:
                    raise LimitExceeded('steps', 'lumped chain: %d class evaluations'
                                        % self.steps)
            D, new = self._ktab.neighbors(X, self.ev, 20000, count)
            for r in new:
                self._new(r)
            return D, None
        cand = (X[:, None, :] ^ self.masks[None, :, :]).reshape(-1, self.sp.nbytes)
        U, inv = self.sp.unique(cand)
        return self.ids(U)[inv].reshape(n, self.Ef), cand.reshape(n, self.Ef, -1)

    def _counts(self, c, D):
        """Aggregate a (n, Ef) table of destination classes into share counts."""
        Ef = self.Ef
        stay = (D == c).sum(axis=0).astype(float)
        inv = (D < 0).sum(axis=0).astype(float)
        e_idx = np.broadcast_to(np.arange(Ef)[None, :], D.shape)
        m = (D != c) & (D >= 0)
        de, dc = e_idx[m], D[m]
        if de.size:
            code = dc * Ef + de
            u, cnt = np.unique(code, return_counts=True)
            return stay, inv, (u % Ef).astype(np.int64), (u // Ef).astype(np.int64), \
                cnt.astype(float)
        return stay, inv, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)

    def members(self, c):
        """(states of class c (packed), complete): the class enumerated by the compiler's
        search on the joint view (`joint_view`: its observed partition is the
        configuration) with the key bits fixed, up to `lump_enum` states."""
        sp = self.sp
        seed = self.reps[c][None]
        if self.mode == 'state':
            return seed, True
        st = sp.to_ints(seed)[0]
        part = self.cpj.partition(st)
        fixed = dict(sp.fixed)
        for b in self.keybits.tolist():
            fixed[b] = (st >> b) & 1
        cap = max(1, int(self.o.lump_enum))
        if self._kj is None:
            self._kj = _kernel.plan(self.cpj) if self._kon and _kernel.fits(self.cpj) else False
        if self._kj:
            exp, si, final = self.cpj._expectations(part)
            expc = np.array([exp[ab] for ab in self.cpj.pair_index], np.int8)
            X, steps, stopped = _kernel.enum_partition(
                self._kj, fixed, expc, np.array(si, np.int8), final,
                int(self.o.lump_enum_steps), cap + 1)
            self.steps += steps
            complete = X.shape[0] <= cap and stopped != 2
            X = X[:cap] if X.shape[0] else seed
        else:
            info, out = {}, []
            for x in self.cpj._search(part, fixed, int(self.o.lump_enum_steps), info):
                out.append(x)
                if len(out) > cap:
                    break
            self.steps += int(info.get('steps', 0))
            complete = len(out) <= cap and not info.get('stopped')
            X = sp.pack_ints(out[:cap]) if out else seed
        if self._kj and not sp.has_links:
            # every state listed has the class's configuration (the search's final check)
            # and its key bits (fixed), so `ids(X)` is c for each: count them as `ids` would
            self.steps += X.shape[0]
            if self.steps > self.o.lump_max_steps:
                raise LimitExceeded('steps', 'lumped chain: %d class evaluations' % self.steps)
        else:
            X = X[self.ids(X) == c]                   # the rest of the key (links)
        if X.shape[0] == 0 or sp.lookup(sp.unique(X)[0], seed)[0] < 0:
            X = np.concatenate([seed, X])
        return X, complete

    def profile(self, c):
        c = int(c)
        if self.prof[c] is not None:
            return self.prof[c]
        sp, Ef = self.sp, self.Ef
        X, complete = self.members(c)
        n = int(X.shape[0])
        self.max_enum = max(self.max_enum, n)
        if not complete:
            self.n_sampled += 1
        W = max(1, int(self.o.lump_samples))
        Xs = X if n <= W else X[np.sort(self.rng.choice(n, W, replace=False))]
        if Ef:
            D, _ = self._neighbors(Xs)
        else:
            D = np.zeros((Xs.shape[0], 0), np.int64)
        stay, inv, de, dc, cnt = self._counts(c, D)
        p = _Profile(Ef, stay, inv, de, dc, cnt, Xs.shape[0], complete,
                     sp.unpack(Xs).mean(axis=0) if sp.B else np.zeros(0))
        self.prof[c] = p
        if complete:
            self.size[c], self.size_kind[c] = float(np.log(n)), 'exact'
        return p

    def log_size(self, c):
        """log |c|: exact for an enumerated class; from detailed balance with profiled
        neighbors of known size otherwise; else the enumeration cap ('guess')."""
        c = int(c)
        p = self.profile(c)
        if self.size[c] is not None:
            return self.size[c]
        est = []
        F = {}
        for d, f in zip(p.dc.tolist(), p.df.tolist()):
            F[d] = F.get(d, 0.0) + f
        for d, f in F.items():
            if self.size[d] is None or self.prof[d] is None or f <= 0:
                continue
            q = self.prof[d]
            back = float(q.df[q.dc == c].sum())
            if back > 0:
                est.append(self.size[d] + np.log(back) - np.log(f))
        if est:
            self.size[c], self.size_kind[c] = float(np.mean(est)), 'balance'
        else:
            self.size[c], self.size_kind[c] = float(np.log(max(1, self.o.lump_enum))), 'guess'
        return self.size[c]


class LumpedRunner(_Runner):
    """The chain over copy configurations (module notes), on the `_Runner` machinery: live
    sets are representative states of classes, one per class."""

    def __init__(self, spec, track, opts, mode='config'):
        super().__init__(spec, track, opts)
        if self.sp.lazy and self.has_links:
            raise ValueError('the lumped chain does not support lazy links')
        self.C = _Classes(self, mode)
        self._compat_cache = {}
        self.root_truncated = False

    # -- classes of an interval ---------------------------------------------------------------

    def _compat(self, j, cids, codes=None):
        """Compatibility of classes with interval j's observation, or with `codes` (cached per
        code set)."""
        codes = self.track.codes[j] if codes is None else np.asarray(codes, np.int8)
        cache = self._compat_cache.setdefault(codes.tobytes(), {})
        out = np.empty(len(cids), bool)
        todo = [i for i, c in enumerate(cids) if int(c) not in cache]
        if todo:
            ok = self.C.compatible([cids[i] for i in todo], codes)
            for i, v in zip(todo, ok.tolist()):
                cache[int(cids[i])] = v
        for i, c in enumerate(cids):
            out[i] = cache[int(c)]
        return out

    def _closure(self, cids, j, cap=None, codes=None):
        """The classes compatible with interval j (or `codes`) reached from `cids` by single
        events, and whether the closure is complete (False when it passed `cap` classes: then
        the classes found so far)."""
        S = list(dict.fromkeys(int(c) for c in cids))
        inS = set(S)
        i = 0
        while i < len(S):
            if cap is not None and len(S) > cap:
                return S, False
            p = self.C.profile(S[i])
            i += 1
            d = [int(x) for x in np.unique(p.dc).tolist() if x not in inS]
            if not d:
                continue
            ok = self._compat(j, d, codes)
            for x, v in zip(d, ok.tolist()):
                if v:
                    S.append(x)
                    inS.add(x)
            if len(S) > self.o.closure_cap:
                raise LimitExceeded('live', 'class closure of %d classes' % len(S))
        return S, True

    def _interval_classes(self, j, max_steps, cap=None, codes=None):
        """(classes of interval j (or of `codes`), why the seed search stopped, closure
        complete): seeds from a capped enumeration, then the class closure up to `cap` classes
        (module notes)."""
        codes = self.track.codes[j] if codes is None else codes
        P, st, stopped = self.sp.start(codes, cap=self.o.lump_seed, max_steps=max_steps)
        self._count(st)
        if P.shape[0] == 0:
            return [], stopped, True
        cids = self.C.ids(P)
        cids = np.unique(cids[cids >= 0])
        cids = [int(c) for c, ok in zip(cids.tolist(), self._compat(j, cids.tolist(), codes))
                if ok]
        if not cids:
            return [], stopped, True
        S, complete = self._closure(cids, j, cap, codes)
        return S, stopped, complete

    def _root_candidates(self):
        tr, o = self.track, self.o
        if o.root is not None:
            return [int(o.root)]
        order = np.lexsort((-(tr.end - tr.start), -tr.n_active))
        return order[:max(1, o.n_start, o.lump_root_tries)].tolist()

    def _choose_root(self):
        """The candidate with the smallest complete class closure (each capped at
        `lump_root_cap` classes); if none completes, the smallest truncated set (its start
        weights then miss the classes not found: `root_truncated`)."""
        o = self.o
        best, part = None, None
        tried = []
        for j in self._root_candidates():
            cap = o.lump_root_cap if best is None else min(o.lump_root_cap, len(best[1]))
            S, stopped, complete = self._interval_classes(
                j, max(1, min(o.start_steps, self._budget())), cap)
            tried.append((int(j), len(S), stopped if complete else 'cap'))
            if not S:
                continue
            if complete and len(S) <= o.max_live and (best is None or len(S) < len(best[1])):
                best = (j, S)
            elif not complete and (part is None or len(S) < len(part[1])):
                part = (j, S)
        self.root_truncated = best is None and part is not None
        if best is None:
            best = part
        if best is None:
            if all(t[1] == 0 and t[2] is None for t in tried):
                raise _Impossible('no state matches the observation at the start',
                                  [t[0] for t in tried])
            raise LimitExceeded('start', 'lumped: ' + str(tried))
        return best[0], self.C.rep_rows(best[1]), tried

    # -- weights ------------------------------------------------------------------------------

    def _pi(self, P):
        cids = self.C.of_reps(P)
        ls = np.array([self.C.log_size(c) for c in cids])
        return np.exp(self.log_prior + ls) * self.spec.const_weight(P) * self.spec.link_weight(P)

    # -- operators ----------------------------------------------------------------------------

    def _generator(self, S, lens):
        """The lumped generator on the classes S (all profiled), and the rates from S into the
        compatible classes outside S (`_hidden`): (A (n, n) csr, boundary {class: (rows,
        rates)})."""
        n = len(S)
        pos = {c: i for i, c in enumerate(S)}
        rows, cols, vals = [], [], []
        out_r, out_c, out_v = [], [], []
        diag = np.zeros(n)
        for i, c in enumerate(S):
            p = self.C.profile(c)
            L = lens[self.C.mapidx(c)]
            diag[i] = -(L * (1.0 - p.inv * self.C.islink)).sum() + (L * p.stay).sum()
            if p.dc.size:
                ix = np.array([pos.get(int(x), -1) for x in p.dc.tolist()], np.int64)
                v = L[p.de] * p.df
                m = ix >= 0
                rows.append(np.full(int(m.sum()), i))
                cols.append(ix[m])
                vals.append(v[m])
                o = ~m & (v > 0)
                out_r.append(np.full(int(o.sum()), i))
                out_c.append(p.dc[o])
                out_v.append(v[o])
        idx = np.arange(n)
        A = sps.csr_matrix((np.concatenate(vals + [diag]),
                            (np.concatenate(rows + [idx]), np.concatenate(cols + [idx]))),
                           shape=(n, n))
        return A, (np.concatenate(out_r + [np.zeros(0, np.int64)]),
                   np.concatenate(out_c + [np.zeros(0, np.int64)]),
                   np.concatenate(out_v + [np.zeros(0)]))

    def _expm_op(self, A, src_idx):
        n = A.shape[0]
        g = self._gen(A)
        if g is not None:
            # K10: uniformization, applied to vectors (`_chain`, module notes); the lumped
            # generator is not symmetric, so fwd uses its transpose
            return _UnifT(g, self._gen(A.T), src_idx, n)
        if n <= max(self.o.dense_max, 2000):
            Ex = scipy.linalg.expm(A.toarray())
            np.maximum(Ex, 0.0, out=Ex)
            return _Dense(Ex, src_idx)
        return _Sparse(A, src_idx, n)

    def _gen(self, A):
        """`_kernel.Generator` of a sparse generator (nonnegative off the diagonal), or None
        without the kernel or with links."""
        if self.has_links or not _kernel.active():
            return None
        A = sps.coo_matrix(A)
        off = A.row != A.col
        n = A.shape[0]
        L = np.zeros(n)
        np.add.at(L, A.row[~off], -A.data[~off])
        return _kernel.Generator(_kernel._lib(), n, A.row[off], A.col[off], A.data[off], L,
                                 uexp_tail=getattr(self.o, 'uexp_tail', 1e-18))

    def _hidden(self, k, src, alpha, codes=None):
        """Hidden moves over a stretch of interval j on a growing class set (finite-state
        projection): the compatible classes just outside the set absorb what flows to them;
        while more than `lump_fsp_tol` of the (normalized) mass is absorbed, the absorbing
        classes holding mass are added.  What is still absorbed at the end is dropped and
        counted in the discarded mass (as pruning).  `codes`: the observation (default: the
        interval's)."""
        lens = self.cum[:, k + 1] - self.cum[:, k]
        j = int(self.itv[k])
        if self._active(lens).size == 0:
            return _Mat(sps.identity(src.shape[0], format='csr')), src, alpha.copy()
        cids = [int(c) for c in self.C.of_reps(src)]
        a0 = alpha / alpha.sum() if alpha.sum() > 0 else alpha
        S = list(cids)
        tol = min(float(self.o.lump_fsp_tol), float(self.o.prune))   # prune 0: exact
        while True:
            A, (br, bc, bv) = self._generator(S, lens)
            if bc.size:
                cand = np.unique(bc)
                ok = self._compat(j, cand.tolist(), codes)
                comp = set(cand[ok].tolist())
                keep = np.array([c in comp for c in bc.tolist()], bool)
                br, bc, bv = br[keep], bc[keep], bv[keep]
            if not bc.size:
                lost = 0.0
                break
            B = np.unique(bc)
            bpos = {c: q for q, c in enumerate(B.tolist())}
            n, nb = len(S), B.size
            # absorbing boundary: columns for B, no rows out of B
            Aext = sps.bmat([[A, sps.csr_matrix((bv, (br, [bpos[c] for c in bc.tolist()])),
                                                shape=(n, nb))],
                             [sps.csr_matrix((nb, n)), sps.csr_matrix((nb, nb))]]).tocsr()
            x = np.zeros(n + nb)
            x[:len(cids)] = a0
            g = self._gen(Aext.T)
            if g is not None:
                y = np.maximum(g.expm(x), 0.0)                 # K10
            else:
                from scipy.sparse.linalg import expm_multiply
                y = np.maximum(expm_multiply(Aext.T.tocsr(), x), 0.0)
            yb = y[n:]
            lost = float(yb.sum())
            if lost <= tol or len(S) >= self.o.closure_cap:
                break
            add = B[yb > tol / max(1, nb)]
            if not add.size:
                # the heaviest class; among classes tied with it (the tie tolerance of
                # pruning, `_chain`) the first in class order, so float noise never decides
                ym = float(yb.max())
                add = B[[int(np.flatnonzero(yb >= ym - (_TIE_RTOL * ym + _TIE_ATOL))[0])]]
            S += [int(c) for c in add.tolist()]
            if len(S) > self.o.closure_cap:
                raise LimitExceeded('live', 'class closure of %d classes' % len(S))
        self.discarded += lost
        self.fsp_lost = getattr(self, 'fsp_lost', 0.0) + lost
        op = self._expm_op(A, np.arange(len(cids)))
        return op, self.C.rep_rows(S), np.maximum(op.fwd(alpha), 0.0)

    def _to_op(self, n_src, ent, j_next):
        """An operator from accumulated (source index, class) weights into the classes
        compatible with interval j_next (None when there are none)."""
        if not ent:
            return None
        keys = list(ent)
        dst = sorted({c for _, c in keys})
        ok = dict(zip(dst, self._compat(j_next, dst).tolist()))
        dst = [c for c in dst if ok[c]]
        if not dst:
            return None
        col = {c: q for q, c in enumerate(dst)}
        r, cc, v = [], [], []
        for (i, c), w in ent.items():
            if c in col and w > 0:
                r.append(i)
                cc.append(col[c])
                v.append(w)
        if not v:
            return None
        M = sps.csr_matrix((v, (r, cc)), shape=(n_src, len(dst)))
        return _Mat(M), self.C.rep_rows(dst)

    def _jump(self, k, src, alpha, j_next, x):
        if src.shape[0] == 0:
            return None
        rates = np.array([m.slope(x) for m in self.spec.maps], float)
        if self._active(rates).size == 0:
            return None
        cids = self.C.of_reps(src)
        ent = {}
        for i, c in enumerate(cids.tolist()):
            p = self.C.profile(c)
            L = rates[self.C.mapidx(c)]
            st = float((L * p.stay).sum())
            if st > 0:
                ent[(i, c)] = ent.get((i, c), 0.0) + st
            if p.dc.size:
                w = L[p.de] * p.df
                for d, x_ in zip(p.dc.tolist(), w.tolist()):
                    if x_ > 0:
                        ent[(i, d)] = ent.get((i, d), 0.0) + x_
        r = self._to_op(src.shape[0], ent, j_next)
        if r is None:
            return None
        op, dst = r
        return op, dst, np.maximum(op.fwd(alpha), 0.0)

    def _window(self, k, src, alpha, j_next, lo, hi, kmax, reverse=False):
        lens = np.array([(m.at(hi) - m.at(lo)) / 100.0 for m in self.spec.maps])
        act = self._active(lens).tolist()
        if reverse:
            act = act[::-1]
        epos = {int(e): q for q, e in enumerate(self.C.ev.tolist())}
        cids = self.C.of_reps(src)
        ent = {(i, int(c), 0): 1.0 for i, c in enumerate(cids.tolist())}
        n_ent = 0
        for e in act:
            q = epos[int(e)]
            new = {}
            for (i, c, nn), w in ent.items():
                mi = int(self.C.mapidx(c)[q])
                l1 = lens[mi]
                if not self.link_ev[e]:
                    p = 0.5 * (1.0 - np.exp(-2.0 * l1))
                else:
                    tot = l1 + lens[mi ^ 1]
                    p = l1 / tot * (1.0 - np.exp(-tot)) if tot > 0 else 0.0
                new[(i, c, nn)] = new.get((i, c, nn), 0.0) + w * (1.0 - p)
                if p <= 0 or (kmax >= 0 and nn >= kmax):
                    continue
                pr = self.C.profile(c)
                n1 = nn + 1 if kmax >= 0 else 0          # counts matter only under kmax
                if pr.stay[q] > 0:
                    key = (i, c, n1)
                    new[key] = new.get(key, 0.0) + w * p * pr.stay[q]
                dc, df = pr.by_e[q]
                for d, f in zip(dc.tolist(), df.tolist()):
                    key = (i, d, n1)
                    new[key] = new.get(key, 0.0) + w * p * f
            ent = new
            n_ent = max(n_ent, len(ent))
            if n_ent > self.o.closure_cap:
                raise LimitExceeded('live', 'lumped window expansion')
        agg = {}
        for (i, c, _), w in ent.items():
            agg[(i, c)] = agg.get((i, c), 0.0) + w
        r = self._to_op(src.shape[0], agg, j_next)
        if r is None:
            return None
        op, dst = r
        return op, dst, np.maximum(op.fwd(alpha), 0.0)

    def _restart(self, src, j_next, where=None):
        if self.o.on_contradiction == 'fail' and not getattr(self, '_masking', False):
            raise ChainError('no compatible state is reached at %s' % (where,))
        S, stopped, complete = self._interval_classes(
            j_next, max(1, min(self.o.start_steps, self._budget())), self.o.lump_root_cap)
        self.root_truncated = self.root_truncated or not complete
        if not S:
            if stopped is not None:
                raise LimitExceeded('steps', 'lumped restart')
            raise _Impossible('no state matches the observation of interval %d' % j_next,
                              [j_next])
        if len(S) > self.o.max_live:
            raise LimitExceeded('live', 'lumped restart')
        self.restarts += 1
        if where is not None:
            self.restart_pos.append(where)
        P = self.C.rep_rows(S)
        return _Restart(src.shape[0], self._pi(P)), P

    # -- run ----------------------------------------------------------------------------------

    def _run_c(self, h):
        """Exact C port of `LumpedRunner.run()` via `tm_run_lumped`."""
        tr, o, sp, spec, C = self.track, self.o, self.sp, self.spec, self.C
        if sp._kplan[1] is None:
            sp._kplan[1] = _kernel.SearchPlan(h, sp.fixed)
        splan = sp._kplan[1]
        if C._kj is None:
            C._kj = _kernel.plan(C.cpj)
        hj = C._kj
        J = int(tr.J)
        n_maps = len(spec.maps)
        if J > 1:
            X = np.asarray(tr.lo, dtype=np.float64)
            rates = np.ascontiguousarray(
                np.array([m.slope(X) for m in spec.maps], dtype=np.float64).reshape(n_maps, J - 1).T
            )
        else:
            rates = np.zeros((0, n_maps), dtype=np.float64)
        evid_ptr = np.zeros(self.K + 1, dtype=np.int32)
        eb_l, eo_l, epr_l = [], [], []
        for k, evs in enumerate(self.site_ev):
            for b, ob, pr in evs:
                eb_l.append(int(b))
                eo_l.append(int(ob))
                epr_l.append(float(pr))
            evid_ptr[k + 1] = len(eb_l)
        evid_b = np.array(eb_l, dtype=np.int32)
        evid_o = np.array(eo_l, dtype=np.int32)
        evid_pr = np.array(epr_l, dtype=np.float64)
        const_bits = np.array(self.const, dtype=np.int32)
        const_tab = self._const_tab()
        root_cands = np.array(self._root_candidates(), dtype=np.int64)
        rc = _kernel.run_lumped_c(
            h, hj, splan, sp.fixed, C.slot_codes, C.keybits, C.ev,
            self.K, J, n_maps, self.itv, self.pos, tr.codes, tr.kind, tr.lo, tr.hi,
            self.cum, rates, root_cands, spec.ev_base, spec.ev_orient, self.free,
            evid_ptr, evid_b, evid_o, evid_pr,
            const_bits, const_tab, self.log_prior,
            o.max_live, o.max_steps, o.start_steps, o.closure_cap, o.beam_k,
            o.lump_seed, o.lump_enum, o.lump_enum_steps, o.lump_samples,
            o.lump_max_steps, o.lump_root_cap,
            o.lump_fsp_tol, o.prune, _TIE_RTOL, _TIE_ATOL, o.uexp_tail,
            o.on_contradiction == 'fail', C.rng, sp.B,
        )
        self.steps = rc['steps']
        st = rc['status']
        if st != 0:
            if st == 1:
                if rc['err_int0'] == 1:
                    raise LimitExceeded('live', 'class closure of %d classes' % rc['err_int1'])
                if rc['err_int0'] == 2:
                    raise LimitExceeded('live', '%d states at site %d'
                                        % (rc['err_int1'], int(rc['err_d0'])))
                raise LimitExceeded('live', 'lumped restart')
            if st == 2:
                if rc['err_int0'] == 4:
                    raise LimitExceeded('steps', 'lumped chain: %d class evaluations'
                                        % rc['err_int1'])
                if rc['err_int0'] == 3:
                    raise LimitExceeded('steps', 'lumped restart')
                raise LimitExceeded('steps')
            if st == 8:
                raise LimitExceeded('start', 'lumped: ' + str(rc['tried']))
            if st == 3:
                raise ChainError('no compatible state is reached at %s'
                                 % ((rc['err_d0'], rc['err_d1']),))
            if st == 4:
                jn = rc['err_int0']
                if jn < 0:
                    raise _Impossible('no state matches the observation at the start',
                                      [t[0] for t in rc['tried']])
                raise _Impossible('no state matches the observation of interval %d' % jn, [jn])
            if st == 5:
                raise ChainError('zero normalizer: the observation has probability zero')
            raise ChainError('no weight after a restart')
        j0 = rc['j0']
        k0 = int(np.flatnonzero(self.itv == j0)[0])
        self.max_live = rc['max_live']
        self.discarded = rc['discarded']
        self.fsp_lost = rc['fsp_lost']
        self.restarts = rc['restarts']
        self.restart_pos = rc['rpos']
        self.root_truncated = rc['root_truncated']
        log_z = rc['log_z']
        ls_sum = rc['ls_sum']
        site_off = rc['site_off']
        all_words = rc['all_words']
        all_post = rc['all_post']
        all_bm = rc['all_bm']
        all_packed = _kernel.to_packed(all_words, sp.nbytes)
        live = [all_packed[site_off[k]:site_off[k + 1]] for k in range(self.K)]
        post = [all_post[site_off[k]:site_off[k + 1]] for k in range(self.K)]
        bit_mean = [all_bm[site_off[k]:site_off[k + 1]]
                    if site_off[k + 1] > site_off[k] else np.zeros((0, sp.B))
                    for k in range(self.K)]
        root = live[k0]
        lzc = {}
        if self.const:
            e0 = self._emit(k0, root)
            msgL0, msgR0 = rc['msgL0'], rc['msgR0']
            cv = np.stack([sp.bit(root, b) for b in self.const], axis=1)
            base = np.exp(self.log_prior) * e0 * msgR0 * msgL0
            for vals in {tuple(int(x) for x in r) for r in cv}:
                m = np.all(cv == np.array(vals), axis=1)
                zc = float(base[m].sum())
                lzc[vals] = float(np.log(zc) + ls_sum) if zc > 0 else -np.inf
        else:
            lzc[()] = float(log_z)
        g0 = post[k0]
        orient = {}
        for b in sp.cp._orient_bits:
            if b in sp.fixed:
                orient[b] = float(sp.fixed[b])
            else:
                orient[b] = float(g0[sp.bit(root, b) == 1].sum())
        lim = dict(max_live=int(o.max_live), max_steps=int(o.max_steps), prune=float(o.prune))
        if o.beam_k is not None:
            lim['beam_k'] = int(o.beam_k)
        if o.uexp_tail != 1e-18:
            lim['uexp_tail'] = float(o.uexp_tail)
        diag = dict(root=int(j0), root_size=int(root.shape[0]), candidates=rc['tried'],
                    steps=int(self.steps), max_live=int(self.max_live),
                    discarded=float(self.discarded), restarts=int(self.restarts),
                    restart_pos=list(self.restart_pos),
                    restart_skipped_cm=float(sum(h_ - l_ for l_, h_ in self.restart_pos)),
                    limits=lim,
                    states=int(rc['total_states']), sites=int(self.K),
                    intervals=int(tr.J))
        diag.update(self._mask_diag())
        if self.restarts or self.mask_restarts:
            diag['log_z_pieces'] = True
        diag['lump'] = dict(mode=C.mode, classes=rc['n_classes'],
                            profiled=rc['n_profiled'],
                            sampled=rc['n_sampled'], incomplete=rc['n_sampled'],
                            max_enum=rc['max_enum'],
                            evaluations=rc['c_steps'],
                            size_balance=rc['n_balance'], size_guess=rc['n_guess'],
                            root_truncated=bool(self.root_truncated),
                            fsp_lost=float(self.fsp_lost))
        diag['log_z_complete'] = rc['n_guess'] == 0 and rc['n_balance'] == 0 \
            and not self.root_truncated
        diag['log_z_for_scoring'] = False
        res = ChainResult(float(log_z), self.pos, self.itv, live, post, orient, diag, lzc,
                          list(self.const))
        res.bit_mean = bit_mean
        res._c_words = all_words
        res._c_post = all_post
        res._c_off = site_off
        return res

    def run(self):
        tr, sp = self.track, self.sp
        h = sp._kernel()
        if (type(self) is LumpedRunner and self.C.mode == 'config'
                and h is not None and not self.has_links
                and sp.memo and len(self.const) <= 16
                and _kernel.fits(self.C.cpj)
                and _Runner.filter is _BASE_FILTER and _Runner.backward is _BASE_BACKWARD
                and _Runner.rerun is _BASE_RERUN
                and not (tr.kind.size and np.any((tr.kind == WINDOW) | (tr.kind == MASKED)))):
            return self._run_c(h)
        return self._lump_extras(super().run())

    def _lump_extras(self, res):
        """The lumped chain's additions to a result: bit means and diagnostics."""
        C = self.C
        res.bit_mean = [np.stack([C.profile(c).bitmean for c in C.of_reps(P)])
                        if P.shape[0] else np.zeros((0, self.sp.B)) for P in res.live]
        kinds = [C.size_kind[c] for c in range(len(C.reps)) if C.size_kind[c] is not None]
        d = res.diagnostics
        d['lump'] = dict(mode=C.mode, classes=len(C.reps),
                         profiled=sum(1 for p in C.prof if p is not None),
                         sampled=int(C.n_sampled), incomplete=int(C.n_sampled),
                         max_enum=int(C.max_enum),
                         evaluations=int(C.steps),
                         size_balance=kinds.count('balance'), size_guess=kinds.count('guess'))
        d['lump']['root_truncated'] = bool(self.root_truncated)
        d['lump']['fsp_lost'] = float(getattr(self, 'fsp_lost', 0.0))
        d['log_z_complete'] = kinds.count('guess') == 0 and kinds.count('balance') == 0 \
            and not self.root_truncated
        d['log_z_for_scoring'] = False
        return res
