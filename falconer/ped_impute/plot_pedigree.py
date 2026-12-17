r"""Pedigree drawings with uncertainty (design section 10, "a family"; task B5).

Matplotlib only.  One *block* of a `result.PedImputeResult` is a group of sampled people that
may be related; pedImpute keeps several candidate pedigrees for it with weights $w_H$ (the
`pedigrees` and `pedigree_weights` tables).  `fig_block` draws the most probable pedigree large,
with the alternatives beside it.  Terminology: a *nuclear family* is a couple and their children
(drawn as the couple line and the lines down to the children); a *family* is the whole network
of related people, which is what a block is.

What the drawing shows
----------------------
* **Sampled and latent people.**  Sampled people (rows of the genotype source) are filled blue
  and labeled with their id.  Latent people (parents and other relatives the pedigree adds) are
  filled with an orange ramp that deepens with the probability that the person exists, $P(\text{latent})=\sum_H
  w_H\,1[\text{latent in }H]$ (`PedImputeResult.latent`), and carry that probability as text.
* **Sex** by shape (circle female, square male, diamond unknown); **birth year** under the
  label where it is known (`years`), nothing where it is not.
* **Uncertain links.**  Each child-to-parent link is drawn with an opacity equal to its
  marginal probability $P(\text{link})=\sum_H w_H\,1[\text{link in }H]$ over the block's kept
  pedigrees, dashed and labeled with the probability when it is below 0.95.  In an alternative
  pedigree the links that the most probable pedigree does not have are drawn in vermillion.
* **What fam_impute will impute** (`targets=True`): a latent parent of a sampled person has a
  green ring, and the text above it says how many of the couple's sampled children and how many
  other genotyped relatives inform the imputation (from `result.moments`).

Color is never the only carrier: shape gives sex, text gives the probabilities, and dashing
gives uncertainty.  Colors are the Okabe-Ito set already used by `plots`.

Public names: pedigree_layout, link_marginals, latent_probabilities, draw_pedigree, fig_block,
pick_blocks, save_block_figures.
"""
import os

import numpy as np

from .plots import OKABE, _plt

__all__ = ['pedigree_layout', 'link_marginals', 'latent_probabilities', 'draw_pedigree',
           'fig_block', 'pick_blocks', 'save_block_figures']

SAMPLED = OKABE['blue']
LATENT = OKABE['orange']
TARGET = OKABE['green']
DIFFERS = OKABE['vermillion']
INK = '#222222'
R = 0.3                         # node radius in layout units (x spacing between neighbors is 1.2)
DY = 2.3                        # generation spacing


# ---- helpers on the tables ----------------------------------------------------------------

def _block_tables(result, block):
    """(rows of the pedigrees table of `block` grouped by pedigree, {pedigree: weight})."""
    ped = result.pedigrees
    if ped is None:
        raise ValueError('the result has no pedigrees')
    w = result.pedigree_weights
    wm = np.asarray(w['block']) == block
    if not wm.any():
        raise ValueError('block %s has no pedigrees (a lone person, or no layer 3)' % block)
    weights = dict(zip(np.asarray(w['pedigree'])[wm].tolist(), np.asarray(w['p'])[wm].tolist()))
    m = np.asarray(ped['block']) == block
    out = {}
    for k in sorted(weights, key=lambda k: -weights[k]):
        mk = m & (np.asarray(ped['pedigree']) == k)
        out[k] = {c: np.asarray(ped[c])[mk] for c in ('iid', 'father', 'mother', 'sex', 'sampled')}
    return out, weights


def _links(rows):
    """{(child, parent)} of one pedigree's rows."""
    s = set()
    for c, f, m in zip(rows['iid'].tolist(), rows['father'].tolist(), rows['mother'].tolist()):
        if f:
            s.add((c, f))
        if m:
            s.add((c, m))
    return s


def link_marginals(result, block):
    r"""{(child, parent): probability} over the kept pedigrees of `block`: the weight of the
    pedigrees that contain the link, $\sum_H w_H 1[(c,p)\in H]$ (weights normalized over the
    kept pedigrees, so the residual mass is not in it)."""
    peds, w = _block_tables(result, block)
    out = {}
    for k, rows in peds.items():
        for e in _links(rows):
            out[e] = out.get(e, 0.0) + w[k]
    return {e: min(p, 1.0) for e, p in out.items()}


def latent_probabilities(result, block):
    """{latent person name: probability that it exists} over the kept pedigrees of `block`
    (the same numbers as `result.latent`, recomputed from the tables)."""
    peds, w = _block_tables(result, block)
    out = {}
    for k, rows in peds.items():
        for i, s in zip(rows['iid'].tolist(), rows['sampled'].tolist()):
            if not s:
                out[i] = out.get(i, 0.0) + w[k]
        for e in _links(rows):                       # a parent named but with no row of its own
            if e[1] not in set(rows['iid'].tolist()):
                out[e[1]] = out.get(e[1], 0.0) + w[k]
    return {i: min(p, 1.0) for i, p in out.items()}


# ---- layout -------------------------------------------------------------------------------

def pedigree_layout(rows, sep=1.2, gap=0.5):
    """Positions of the people of one pedigree: {iid: (x, y)} with y = -generation * DY.

    The generation of a person is one more than their latest parent's, and the two parents of a
    nuclear family are on the same generation.  Within a generation the couples are adjacent (a
    person with several partners sits between them), the units are ordered by the mean position
    of their parents, then of their children, and placed left to right with the parents'
    mean as the wanted position.  Latent people with no listed row (a named parent) are added."""
    ids = list(rows['iid'].tolist())
    fa = dict(zip(ids, rows['father'].tolist()))
    mo = dict(zip(ids, rows['mother'].tolist()))
    for p in list(fa.values()) + list(mo.values()):
        if p and p not in fa:
            ids.append(p)
            fa[p] = mo[p] = ''
    kids = {i: [] for i in ids}
    couples = set()
    for c in ids:
        for p in (fa[c], mo[c]):
            if p:
                kids[p].append(c)
        if fa[c] and mo[c]:
            couples.add((mo[c], fa[c]))
    gen = {i: 0 for i in ids}
    for _ in range(2 * len(ids) + 2):
        moved = False
        for c in ids:
            g = max([gen[p] + 1 for p in (fa[c], mo[c]) if p] or [0])
            if g > gen[c]:
                gen[c] = g
                moved = True
        for m, f in couples:
            g = max(gen[m], gen[f])
            if gen[m] != g or gen[f] != g:
                gen[m] = gen[f] = g
                moved = True
        if not moved:
            break
    ngen = max(gen.values()) + 1
    partner = {i: [] for i in ids}
    for m, f in sorted(couples):
        partner[m].append(f)
        partner[f].append(m)
    # units: connected sets of partners in one generation, as chains
    unit_of, units = {}, []
    for i in sorted(ids):
        if i in unit_of:
            continue
        comp, stack = [], [i]
        while stack:
            j = stack.pop()
            if j in comp:
                continue
            comp.append(j)
            stack.extend(partner[j])
        start = next((j for j in comp if len(partner[j]) <= 1), comp[0])
        chain, seen = [], set()
        stack = [start]
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            chain.append(j)
            stack.extend(sorted(partner[j], reverse=True))
        for j in chain:
            unit_of[j] = len(units)
        units.append(chain)
    by_gen = [[u for u, ch in enumerate(units) if gen[ch[0]] == g] for g in range(ngen)]
    x = {}
    desired = {}

    def place(g):
        us = by_gen[g]
        key = {}
        for u in us:
            ks = [desired[j] for j in units[u] if j in desired]
            key[u] = float(np.mean(ks)) if ks else None
        known = [key[u] for u in us if key[u] is not None]
        fill = float(np.mean(known)) if known else 0.0
        order = sorted(us, key=lambda u: (key[u] if key[u] is not None else fill + 1e3,
                                          min(units[u])))
        cur = None
        pos = {}
        for u in order:
            ch = units[u]
            width = (len(ch) - 1) * sep
            want = key[u] if key[u] is not None else (cur + sep + gap if cur is not None else 0.0)
            left = want - width / 2
            if cur is not None:
                left = max(left, cur + sep + gap)
            for q, j in enumerate(ch):
                pos[j] = left + q * sep
            cur = left + width
        shift = 0.0
        d = [pos[j] - desired[j] for j in pos if j in desired]
        if d:
            shift = -float(np.mean(d))
        for j in pos:
            x[j] = pos[j] + shift

    for sweep in range(3):
        for g in range(ngen):                                  # parents -> children
            desired = {c: float(np.mean([x[p] for p in (fa[c], mo[c]) if p in x]))
                       for c in ids if gen[c] == g and any(p in x for p in (fa[c], mo[c]))}
            if g == 0 and sweep == 0:
                desired = {}
            place(g)
        for g in range(ngen - 2, -1, -1):                      # children -> parents
            desired = {p: float(np.mean([x[c] for c in kids[p]])) for p in ids
                       if gen[p] == g and kids[p]}
            place(g)
    x0 = min(x.values())
    return {i: (x[i] - x0, -gen[i] * DY) for i in ids}


# ---- drawing ------------------------------------------------------------------------------

def _name_lines(i):
    """A latent person's name `~<iid>.<slot>` on two lines (`~<iid>`, `.<slot>`) to save width."""
    if i.startswith('~') and '.' in i:
        a, _, b = i.rpartition('.')
        return [a, '.' + b]
    return [i]


def _pfmt(p):
    return '%.2f' % p if p >= 0.01 else '%.0e' % p


def _shade(p):
    """White to the latent orange as the existence probability goes from 0 to 1."""
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(LATENT))
    return tuple(1 - np.clip(p, 0, 1) * (1 - c))


def _node(ax, xy, sex, face, edge, ls, lw=1.2, z=3, scale=1.0):
    from matplotlib.patches import Circle, Polygon, Rectangle
    x, y = xy
    r = R * scale
    kw = dict(facecolor=face, edgecolor=edge, linestyle=ls, linewidth=lw, zorder=z)
    if sex == 'female':
        a = Circle((x, y), r, **kw)
    elif sex == 'male':
        a = Rectangle((x - r, y - r), 2 * r, 2 * r, **kw)
    else:
        a = Polygon([(x, y - 1.25 * r), (x + 1.25 * r, y), (x, y + 1.25 * r), (x - 1.25 * r, y)],
                    closed=True, **kw)
    ax.add_patch(a)
    return a


def _contrast(rgb):
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return 'black' if lum > 0.55 else 'white'


def draw_pedigree(ax, rows, *, latent_p=None, link_p=None, years=None, reference_links=None,
                  targets=None, small=False):
    """Draw one pedigree (`rows`: the arrays iid, father, mother, sex, sampled of one pedigree)
    on `ax`.

    latent_p         {latent name: existence probability} (default 1)
    link_p           {(child, parent): marginal probability} (default 1): opacity of the link,
                     dashed and labeled when below 0.95
    years            {iid: birth year} for the sampled people, printed when known
    reference_links  a set of (child, parent) of the reference pedigree: links not in it are
                     drawn in vermillion
    targets          {couple key (mother, father): (text, latent parents)} annotates a couple; the latent parents
                     in it get a green ring (see `fig_block`)
    small            smaller labels, for the alternatives
    Returns the layout {iid: (x, y)}."""
    pos = pedigree_layout(rows)
    sex = dict(zip(rows['iid'].tolist(), rows['sex'].tolist()))
    sampled = dict(zip(rows['iid'].tolist(), rows['sampled'].tolist()))
    fa = dict(zip(rows['iid'].tolist(), rows['father'].tolist()))
    mo = dict(zip(rows['iid'].tolist(), rows['mother'].tolist()))
    latent_p, link_p, years = latent_p or {}, link_p or {}, years or {}
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.9, max(xs) + 0.9)
    ax.set_ylim(min(ys) - 1.4, max(ys) + 1.0)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.grid(False)
    ax.apply_aspect()
    # point size of one layout unit, to fit the labels between neighbors
    bb = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    pt = 72 * min(bb.width * fw / (ax.get_xlim()[1] - ax.get_xlim()[0]),
                  bb.height * fh / (ax.get_ylim()[1] - ax.get_ylim()[0]))
    longest = max([max(len(t) for t in _name_lines(i)) for i in pos] + [4])
    fs = float(np.clip(min(0.95 * pt / (0.62 * longest), 0.6 * pt / 2.3 + 1.0), 4.5, 8.0))
    # nuclear-family lines: the couple line, and each child's links to its parents
    for c in rows['iid'].tolist():
        f, m = fa[c], mo[c]
        if f and m:
            (xm, ym), (xf, yf) = pos[m], pos[f]
            ax.plot([xm, xf], [ym, yf], color=INK, lw=1.0, alpha=0.6, zorder=1)
        both = bool(f and m) and abs(link_p.get((c, f), 1.0) - link_p.get((c, m), 1.0)) < 0.02
        for p in ((f,) if both else (f, m)):
            if not p:
                continue
            pr = float(link_p.get((c, p), 1.0))
            diff = reference_links is not None and (c, p) not in reference_links
            col = DIFFERS if diff else INK
            (xp, yp), (xc, yc) = pos[p], pos[c]
            ymid = yc + 0.5 * DY
            if both:               # one drop from the middle of the couple line
                xs = (pos[f][0] + pos[m][0]) / 2
                path = ([xs, xs, xc, xc], [yp, ymid, ymid, yc + R])
            else:                  # the two parents' links differ: each drawn on its own
                ymid += 0.1 if p == m else -0.1
                path = ([xp, xp, xc, xc], [yp - R, ymid, ymid, yc + R])
            ax.plot(*path, color=col, lw=1.6, alpha=max(pr, 0.12),
                    ls='-' if pr >= 0.95 else (0, (3, 2)), zorder=2, solid_capstyle='butt')
            if pr < 0.95:
                ax.text(xc + (0.0 if both else (0.2 if p == m else -0.2)),
                        (ymid + yc + R) / 2, '%.2f' % pr, fontsize=fs - 0.5, color=col,
                        ha='center', va='center', zorder=6,
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
    # people
    for i, (x, y) in pos.items():
        s = sex.get(i, 'unknown')
        if sampled.get(i, False):
            face, edge, ls = SAMPLED, INK, '-'
            _node(ax, (x, y), s, face, edge, ls)
            tcol = 'white'
            lab = None
        else:
            p = float(latent_p.get(i, 1.0))
            face, edge, ls = _shade(p), INK, (0, (3, 2))
            _node(ax, (x, y), s, face, edge, ls)
            tcol = _contrast(face)
            lab = '%.2f' % p
        if lab:
            ax.text(x, y, lab, fontsize=fs - 1.0, ha='center', va='center', color=tcol, zorder=5)
        sub = i if sampled.get(i, False) else '\n'.join(_name_lines(i))
        yr = years.get(i)
        if yr is not None and np.isfinite(yr):
            sub += '\nb. %d' % int(round(yr))
        ax.text(x, y - R - 0.07, sub, fontsize=fs, ha='center', va='top', zorder=5, color=INK,
                linespacing=1.0)
        if targets and any(i in t[1] for t in targets.values()):
            txt = [t[0] for t in targets.values() if i in t[1]][0]
            ax.text(x, y - R - 0.07 - 0.3 * (1 + sub.count('\n')) * fs / 7.5 - 0.1, txt,
                    fontsize=fs - 0.5, ha='center', va='top', color='#006b4f',
                    fontweight='bold', zorder=6, linespacing=1.0)
    # what fam_impute imputes
    if targets:
        from matplotlib.patches import Circle
        for (m, f), (txt, parents) in targets.items():
            for p in parents:
                x, y = pos[p]
                ax.add_patch(Circle((x, y), R * 1.45, facecolor='none', edgecolor=TARGET,
                                    linewidth=2.2, zorder=2))
    return pos


def _targets(result, rows, link_p_unused=None):
    """{(mother, father): (text, [latent parents])} for the couples of a pedigree whose parents
    include a latent person and that have a sampled child: how many of the couple's sampled
    children and how many other genotyped relatives inform fam_impute's imputation."""
    mom = result.moments
    if mom is None:
        return {}
    row_of = {str(i): k for k, i in enumerate(result.iids)}
    pc = dict(zip(np.asarray(mom['proband_couple']['row']).tolist(),
                  np.asarray(mom['proband_couple']['couple_id']).tolist()))
    cr = mom['couple_relative']
    out = {}
    iids = rows['iid'].tolist()
    sampled = dict(zip(iids, rows['sampled'].tolist()))
    for c, f, m in zip(iids, rows['father'].tolist(), rows['mother'].tolist()):
        if not (sampled[c] and f and m) or (m, f) in out:
            continue
        lat = [p for p in (m, f) if not sampled.get(p, False)]
        if not lat or c not in row_of or row_of[c] not in pc:
            continue
        cid = pc[row_of[c]]
        kids = [r for r, k in pc.items() if k == cid]
        cm = np.asarray(cr['couple_id']) == cid
        rel = np.asarray(cr['genotyped_row'])[cm]
        ph = np.maximum(np.asarray(cr['phi_mother'])[cm], np.asarray(cr['phi_father'])[cm])
        other = int(np.sum((ph > 0.01) & ~np.isin(rel, kids)))
        out[(m, f)] = ('%d+%d' % (len(kids), other), lat)
    return out


def _legend(ax, with_targets):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch
    ax.axis('off')
    h = [Line2D([], [], marker='o', ls='', mfc=SAMPLED, mec=INK, ms=9, label='sampled, female'),
         Line2D([], [], marker='s', ls='', mfc=SAMPLED, mec=INK, ms=9, label='sampled, male'),
         Line2D([], [], marker='D', ls='', mfc=SAMPLED, mec=INK, ms=8, label='sex unknown')]
    for p in (0.25, 0.6, 1.0):
        h.append(Line2D([], [], marker='o', ls='', mfc=_shade(p), mec=INK, ms=9,
                        label='latent person, exists with p=%.2f' % p))
    h.append(Line2D([], [], color=INK, lw=1.6, label='link, probability 1 (opacity = probability)'))
    h.append(Line2D([], [], color=INK, lw=1.6, ls=(0, (3, 2)), alpha=0.5,
                    label='uncertain link (below 0.95), labeled'))
    h.append(Line2D([], [], color=DIFFERS, lw=1.6, label='link not in the most probable pedigree'))
    if with_targets:
        h.append(Patch(facecolor='none', edgecolor=TARGET, linewidth=2, label='parent fam_impute imputes (a+b: sampled children + other relatives)'))
    ax.legend(handles=h, loc='center', ncol=3, fontsize=7.5, frameon=False, handlelength=2.2)


def fig_block(result, block, *, top=3, years=None, targets=True, title=None):
    """The block's most probable pedigree (large) beside its next `top` alternatives, each with
    its probability, uncertain links, latent people shaded by existence probability and, with
    `targets`, the parents fam_impute imputes.  `years` maps iid to birth year (for example
    `dict(zip(individuals['iid'], individuals['birth_year']))`).  Returns the Figure."""
    plt = _plt()
    from matplotlib.gridspec import GridSpec
    peds, w = _block_tables(result, block)
    order = list(peds)
    shown = order[:1 + top]
    lm, lp = link_marginals(result, block), latent_probabilities(result, block)
    ref = _links(peds[order[0]])
    lay = {k: pedigree_layout(peds[k]) for k in shown}

    def extent(k):
        xs = [p[0] for p in lay[k].values()]
        ys = [p[1] for p in lay[k].values()]
        return max(xs) + 1.8, max(-min(ys), 0) + 2.1

    wm, hm = extent(shown[0])
    alts = shown[1:]
    ha = [extent(k) for k in alts]
    scale = 0.55 if alts else 1.0
    wa = max([a[0] for a in ha] or [0])
    fig_w = max(6.0, wm * 0.6) + (max(3.0, wa * 0.5) if alts else 0)
    fig_h = max(4.2, hm * 0.5, sum(a[1] * 0.42 for a in ha)) + 0.9
    fig = plt.figure(figsize=(min(fig_w, 22), min(fig_h, 16)))
    nrow = max(len(alts), 1)
    gs = GridSpec(nrow + 1, 2 if alts else 1, figure=fig,
                  width_ratios=[max(wm, 3), max(wa, 3) * 0.8] if alts else None,
                  height_ratios=[1] * nrow + [0.16], hspace=0.12, wspace=0.05)
    ax = fig.add_subplot(gs[:nrow, 0])
    tg = _targets(result, peds[order[0]]) if targets else None
    draw_pedigree(ax, peds[order[0]], latent_p=lp, link_p=lm, years=years, targets=tg)
    ax.set_title('most probable pedigree, p = %s' % _pfmt(w[order[0]]), fontsize=10, loc='left')
    for r, k in enumerate(alts):
        a = fig.add_subplot(gs[r, 1])
        draw_pedigree(a, peds[k], latent_p=lp, link_p=lm, years=years, reference_links=ref,
                      small=True)
        a.set_title('alternative %d, p = %s' % (r + 1, _pfmt(w[k])), fontsize=8.5, loc='left')
    _legend(fig.add_subplot(gs[nrow, :]), bool(tg))
    nsamp = int(np.sum(peds[order[0]]['sampled']))
    res = float(np.asarray(result.blocks['residual'])[np.asarray(result.blocks['block']) == block][0]) \
        if result.blocks is not None and (np.asarray(result.blocks['block']) == block).any() else float('nan')
    kept = sum(w[k] for k in shown)
    fig.suptitle(title or ('Block %d: %d sampled people, %d pedigree%s kept (shown: %d, %.0f%% of '
                           'the kept mass), mass outside the kept pedigrees %.2f'
                           % (block, nsamp, len(order), '' if len(order) == 1 else 's', len(shown), 100 * kept, res)),
                 fontsize=10, y=0.995)
    return fig


def pick_blocks(result, n=10, seed=0, min_sampled=3):
    """`n` blocks for a gallery: half with several kept pedigrees (uncertain), half with one,
    drawn at random (seeded) among blocks with at least `min_sampled` sampled people; fewer of
    either kind fill up from the other.  Returns a sorted list of block ids."""
    ped = result.pedigrees
    b = np.asarray(ped['block'])
    s = np.asarray(ped['sampled'], bool)
    w = result.pedigree_weights
    nped = dict(zip(*np.unique(np.asarray(w['block']), return_counts=True)))
    ub, inv = np.unique(b, return_inverse=True)
    counts = np.bincount(inv[s], minlength=ub.size)
    blocks = [int(x) for x, c in zip(ub.tolist(), counts.tolist())
              if c >= min_sampled]
    multi = [x for x in blocks if nped.get(x, 0) > 1]
    single = [x for x in blocks if nped.get(x, 0) <= 1]
    rng = np.random.default_rng(seed)
    k1 = min(len(multi), n - n // 2)
    k0 = min(len(single), n - k1)
    pick = list(rng.choice(multi, k1, replace=False)) if k1 else []
    pick += list(rng.choice(single, k0, replace=False)) if k0 else []
    rest = [x for x in multi + single if x not in pick]
    if len(pick) < n and rest:
        pick += list(rng.choice(rest, min(n - len(pick), len(rest)), replace=False))
    return sorted(int(x) for x in pick)


def save_block_figures(result, out_dir, blocks=None, *, years=None, fmt='png', **kw):
    """Write `block_<id>.<fmt>` for each of `blocks` (default `pick_blocks(result)`) to
    `out_dir`; returns the list of paths."""
    os.makedirs(out_dir, exist_ok=True)
    plt = _plt()
    paths = []
    for b in (pick_blocks(result) if blocks is None else blocks):
        fig = fig_block(result, int(b), years=years, **kw)
        p = os.path.join(out_dir, 'block_%04d.%s' % (b, fmt))
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths
