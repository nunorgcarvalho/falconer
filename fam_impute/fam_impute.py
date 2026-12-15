#!/usr/bin/env python3
'''
falconer fam-impute: imputation of the genotypes of non-genotyped parents (and other relatives)
from the genotyped members of a family, in one pass over a PLINK fileset.

  falconer fam-impute --bfile geno [--pedigree ped.txt | --pairs pairs.txt] [--ibd seg.txt]
                      [--pcs pcs.txt] [--method best | --method glaive lin_eq2 uaf_pop ...]
                      [--kinship expected|realized] [--mean pop|given|pc] [--freq freq.txt]
                      [--betas betas.txt [--gv-only]] [--targets probands.txt] [--pgen]
                      [--chrom 1-22] [--dtype float32|uint16] [--threads 4] --out out/prefix

Inputs
  --bfile prefix       PLINK 1 .bed/.bim/.fam; --pfile prefix: PLINK 2 .pgen/.pvar/.psam instead
                       (read whole into memory as dosages of the ALT allele, which is the counted
                       allele A1)
  --pedigree file      the pedigree: a table FID IID FATHER_ID MOTHER_ID [SEX] with a header (also
                       PID / MID), or a headerless PED / .fam.  Parents named but not genotyped
                       are latent founders.  Default: the PID / MID columns of the .fam
  --pairs file         a pair table instead of a known pedigree (from pedImpute or KING):
                       a header with IID1 IID2 KIND [P] [KINSHIP]; KIND is a relationship code
                       ('FS', 'PO', 'MZ', 'u2v1a2', ...) or a degree.  The .fam parents, where
                       it has any, are the skeleton
  --ibd file           IBD segments for the snipar methods: IID1 IID2 CHR START_BP END_BP STATE.
                       These are IBD states in bp, so --method best runs its fallback cascade
                       (snipar_rel first); transmission, which best runs first on haplotype
                       segments in cM (D-0167), is reached through the Python API for now
  --pcs file           principal components: FID IID PC1 PC2 ... (every .fam individual), for the
                       'pc' mean and the *_pc methods.  With PCs (or --mean pc) the default
                       --method best runs its PC form (decision D-0115); --method best:mean=pop
                       keeps the population-mean members
  --freq file          allele frequencies of A1: SNP and FREQ columns (PLINK 2 .afreq: ID,
                       ALT_FREQS), for --mean given
  --betas file         SNP effects of A1: SNP, optional A1, then one column per trait; effects
                       given for the other allele are sign-flipped.  Imputed parental genetic
                       values are written to <out>.gv.tsv
  --targets file       FID IID of the probands (default: every genotyped individual with a known
                       parent)

Methods: `falconer fam-impute --list-methods`.  Several --method values are a cascade (each proband
takes the first covering method); options go after a colon (glaive:degree=3).

Outputs (the fam_impute.v1 fileset, design section 10.3)
  <out>.par_sum.npy  (SNPs x targets) imputed parental sums on [0, 4]; <out>.bim; <out>.probands.tsv;
  <out>.targets.tsv; <out>.json (manifest); <out>.gv.tsv with --betas; <out>.pcov.npz when a
  method gives it; <out>.log.
  --pgen             also <out>.pgen/.pvar/.psam: one sample per proband, the imputed mean-parent
                     dosage (the sum / 2; PLINK 2 holds 0..2) in units of 1/16384; needs pgenlib
  --sidecars-only    write only <out>.plan.tsv (theta, theta_perp, tau2 per proband), no genotypes
  --gv-only          with --betas, keep only the genetic values (no .par_sum.npy)
Options are accepted with dashes or underscores.
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

MISSING = ['NA', 'NaN', 'nan', '.', '-9', '-9.0']


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def add(name, **kw):
        names = [name] + ([name.replace('-', '_').replace('__', '--', 1)] if '-' in name[2:] else [])
        p.add_argument(*names, **kw)
    add('--bfile', default=None, help='PLINK .bed/.bim/.fam prefix')
    add('--pfile', default=None, help='PLINK 2 .pgen/.pvar/.psam prefix')
    add('--pedigree', default=None, help='pedigree table (default: PID / MID of the .fam)')
    add('--pairs', default=None, help='pair table IID1 IID2 KIND [P] [KINSHIP]')
    add('--ibd', default=None, help='IBD segments IID1 IID2 CHR START_BP END_BP STATE')
    add('--pcs', default=None, help='principal components FID IID PC1 ...')
    add('--n-pcs', type=int, default=None, help='PCs used by the pc mean (default: the method\'s)')
    add('--method', nargs='+', default=['best'], help='registry key(s); several make a cascade')
    add('--list-methods', action='store_true', help='print the registry and exit')
    add('--kinship', default='expected', choices=['expected', 'realized'])
    add('--mean', default=None, choices=['pop', 'given', 'pc'], help='mean model (default: given with '
                                                                      '--freq, pc for *_pc, else pop)')
    add('--freq', default=None, help='allele frequencies of A1 (SNP, FREQ)')
    add('--betas', default=None, help='effects: SNP [A1] trait ...')
    add('--gv-only', action='store_true', help='keep only the genetic values of --betas')
    add('--targets', default=None, help='probands: FID IID per line')
    add('--chrom', default=None, help='chromosomes to impute, e.g. 1-22 or 1,3,X (default: all SNPs)')
    add('--pgen', action='store_true', help='also write <out>.pgen/.pvar/.psam')
    add('--sidecars-only', action='store_true', help='write the plan table only')
    add('--dtype', default='float32', choices=['float32', 'uint16'])
    add('--threads', type=int, default=1)
    add('--block-snps', type=int, default=None, help='SNPs per block (default: about 128 MB)')
    add('--mmap', action='store_true', help='memory-map the .bed instead of reading it')
    add('--out', default=None, help='output prefix')
    return p


def read_table(path, what, required=()):
    import pandas as pd
    t = pd.read_csv(path, sep=r'\s+', dtype=str, na_values=MISSING, keep_default_na=False)
    t.columns = [c.lstrip('#') for c in t.columns]
    miss = [c for c in required if c not in t.columns]
    if miss:
        raise SystemExit('%s: the %s table needs column(s) %s' % (path, what, ', '.join(miss)))
    return t


def read_pedigree(path):
    import pandas as pd
    with open(path) as f:
        first = f.readline().split()
    if first and first[0].lstrip('#').upper() == 'FID':
        t = read_table(path, 'pedigree')
        return t.fillna('0')
    t = pd.read_csv(path, sep=r'\s+', header=None, dtype=str, keep_default_na=False)
    if t.shape[1] < 4:
        raise SystemExit('%s: a headerless pedigree has FID IID FATHER MOTHER [SEX ...]' % path)
    names = ['FID', 'IID', 'PID', 'MID', 'SEX'][:min(5, t.shape[1])]
    t = t.iloc[:, :len(names)]
    t.columns = names
    return t


def row_index(fam, ids, what):
    """Genotype row of each IID in `ids` (an error when one is not in the fam)."""
    import numpy as np
    key = {i: r for r, i in enumerate(fam['IID'])}
    try:
        return np.array([key[i] for i in ids], dtype=np.int64)
    except KeyError as e:
        raise SystemExit('%s: IID %s is not in the genotype data' % (what, e.args[0]))


def read_pfile(prefix):
    """(dense (n, m) float32 dosages of ALT, bim, fam) of a PLINK 2 fileset."""
    import numpy as np
    import pandas as pd
    from falconer.fam_impute._pgen import read_pgen_dosages
    pv = pd.read_csv(prefix + '.pvar', sep='\t', comment='#', header=None, dtype=str,
                     names=['CHR', 'BP', 'SNP', 'REF', 'ALT'], usecols=range(5))
    bim = pd.DataFrame({'CHR': pv['CHR'], 'SNP': pv['SNP'], 'CM': 0.0, 'BP': pv['BP'].astype(int),
                        'A1': pv['ALT'], 'A2': pv['REF']})
    with open(prefix + '.psam') as f:
        head = f.readline().rstrip('\n').lstrip('#').split()
    ps = pd.read_csv(prefix + '.psam', sep='\t', skiprows=1, header=None, names=head, dtype=str,
                     keep_default_na=False)
    iid = ps['IID']
    fam = pd.DataFrame({'FID': ps['FID'] if 'FID' in ps else iid, 'IID': iid,
                        'PID': ps['PAT'] if 'PAT' in ps else '0',
                        'MID': ps['MAT'] if 'MAT' in ps else '0',
                        'SEX': pd.to_numeric(ps['SEX'], errors='coerce').fillna(0).astype(int)
                        if 'SEX' in ps else 0, 'PHENO': -9})
    fam = fam.replace({'PID': {'': '0', '.': '0'}, 'MID': {'': '0', '.': '0'}})
    G = read_pgen_dosages(prefix)               # (m, n), NaN missing
    return np.ascontiguousarray(G.T), bim, fam


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.list_methods:
        from falconer import fam_impute as fi
        for r in fi.methods():
            print('%-10s %-8s requires: %s' % (r['key'], r['kind'], ', '.join(r['requires']) or '-'))
        return 0
    if (a.bfile is None) == (a.pfile is None):
        raise SystemExit('give exactly one of --bfile and --pfile')
    if a.out is None:
        raise SystemExit('--out is required')
    if a.pedigree and a.pairs:
        raise SystemExit('give --pedigree or --pairs, not both')
    if a.gv_only and not a.betas:
        raise SystemExit('--gv-only needs --betas')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + '.log', 'w')

    def log(msg):
        print(msg)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('falconer fam-impute ' + ' '.join(sys.argv[1:] if argv is None else argv))
    from falconer.threads import pin_blas
    pin_blas(a.threads)
    import numpy as np
    import pandas as pd
    from falconer import geno, fam_impute as fi

    if a.bfile:
        bed = geno.Bed(a.bfile, mmap=a.mmap)
        G, bim, fam = bed, bed.bim, bed.fam
        n, m = bed.n, bed.m
    else:
        G, bim, fam = read_pfile(a.pfile)
        n, m = G.shape
    log('%d individuals and %d SNPs in %s' % (n, m, a.bfile or a.pfile))
    ids = fam[['FID', 'IID']]

    # the family
    if a.pairs:
        pt = read_table(a.pairs, 'pair', ['IID1', 'IID2', 'KIND'] if 'IID1' in open(a.pairs).readline()
                        else ['ID1', 'ID2', 'KIND'])
        c1, c2 = ('IID1', 'IID2') if 'IID1' in pt else ('ID1', 'ID2')
        kw = {}
        if (fam['PID'] != '0').any() or (fam['MID'] != '0').any():
            r_of = {i: r for r, i in enumerate(fam['IID'])}
            kw['mother_row'] = np.array([r_of.get(i, -1) if i != '0' else -1 for i in fam['MID']], dtype=np.int64)
            kw['father_row'] = np.array([r_of.get(i, -1) if i != '0' else -1 for i in fam['PID']], dtype=np.int64)
        kw['sex'] = fi.sex_from_plink(fam['SEX'].to_numpy(dtype=np.float64))
        graph = fi.FamilyGraph.from_pairs(
            row_index(fam, pt[c1], '--pairs'), row_index(fam, pt[c2], '--pairs'), pt['KIND'].to_numpy(),
            p=pt['P'].to_numpy(dtype=float) if 'P' in pt else None,
            kinship=pt['KINSHIP'].to_numpy(dtype=float) if 'KINSHIP' in pt else None, n_rows=n, **kw)
        log('family from %d pair rows' % len(pt))
    else:
        table = read_pedigree(a.pedigree) if a.pedigree else fam
        graph = fi.FamilyGraph.from_table(table, fam)
        log('pedigree from %s: %d people' % (a.pedigree or 'the .fam', len(table)))

    targets = None
    if a.targets:
        tt = pd.read_csv(a.targets, sep=r'\s+', header=None, usecols=[0, 1], dtype=str, comment='#')
        targets = row_index(fam, tt[1], '--targets')
        log('--targets: %d probands' % len(targets))

    sites = None
    if a.chrom:
        want = set()
        for part in a.chrom.split(','):
            lo, _, hi = part.partition('-')
            want.update(str(c) for c in (range(int(lo), int(hi) + 1) if hi else [lo]))
        sites = np.flatnonzero(bim['CHR'].astype(str).isin(want).to_numpy())
        log('--chrom %s: %d SNPs' % (a.chrom, len(sites)))

    pcs = None
    if a.pcs:
        pt = read_table(a.pcs, 'PC', ['FID', 'IID'])
        idx = pt.set_index(['FID', 'IID']).apply(pd.to_numeric, errors='coerce')
        key = pd.MultiIndex.from_arrays([fam['FID'], fam['IID']])
        if not key.isin(idx.index).all():
            raise SystemExit('--pcs: %d individuals of the .fam have no PCs' % (~key.isin(idx.index)).sum())
        pcs = idx.reindex(key).to_numpy(dtype=np.float64)
        log('%d PCs' % pcs.shape[1])

    freq = None
    if a.freq:
        ft = pd.read_csv(a.freq, sep=r'\s+', dtype={0: str}, na_values=MISSING)
        ft.columns = [c.lstrip('#') for c in ft.columns]
        sc = next((c for c in ('SNP', 'ID') if c in ft), None)
        fc = next((c for c in ('FREQ', 'ALT_FREQS', 'A1_FREQ') if c in ft), None)
        if sc is None or fc is None:
            raise SystemExit('--freq needs SNP (or ID) and FREQ (or ALT_FREQS) columns')
        s = ft.set_index(ft[sc].astype(str))[fc]
        freq = s.reindex(bim['SNP'].astype(str)).to_numpy(dtype=np.float64)
        if np.isnan(freq).any():
            raise SystemExit('--freq: %d SNPs of the genotype data have no frequency' % np.isnan(freq).sum())

    betas, trait_names = None, None
    if a.betas:
        bt = read_table(a.betas, 'betas', ['SNP'])
        trait_names = [c for c in bt.columns if c not in ('SNP', 'A1', 'A2')]
        v = bt.set_index(bt['SNP'])[trait_names].apply(pd.to_numeric, errors='coerce')
        B = v.reindex(bim['SNP'].astype(str)).to_numpy(dtype=np.float64).copy()
        if 'A1' in bt:
            a1 = bt.set_index(bt['SNP'])['A1'].reindex(bim['SNP'].astype(str)).to_numpy(dtype=object)
            flip = (a1 == bim['A2'].to_numpy(dtype=object)) & (a1 != bim['A1'].to_numpy(dtype=object))
            B[flip] *= -1
            bad = ~np.isnan(B[:, 0]) & ~flip & (a1 != bim['A1'].to_numpy(dtype=object))
            if bad.any():
                raise SystemExit('--betas: A1 matches neither allele of %d SNPs' % bad.sum())
        log('--betas: %d of %d SNPs have effects, %d trait(s)' % ((~np.isnan(B[:, 0])).sum(), m, len(trait_names)))
        betas = np.nan_to_num(B)

    method = a.method[0] if len(a.method) == 1 else list(a.method)
    mean_options = {'n_pcs': a.n_pcs} if a.n_pcs else None

    if a.sidecars_only:
        plans = fi.plan(graph, method, targets, n_rows=n)
        plans = plans if isinstance(plans, list) else [plans]
        frames = []
        for p in plans:
            frames.append(pd.DataFrame({
                'FID': ids['FID'].to_numpy()[p.probands], 'IID': ids['IID'].to_numpy()[p.probands],
                'method': p.key, 'target': p.target, 'status_mother': p.status[:, 0],
                'status_father': p.status[:, 1], 'theta': p.theta[p.target],
                'theta_perp': p.theta_perp[p.target],
                'tau2': (p.var_target[p.target] if getattr(p, 'var_target', None) is not None else np.nan)}))
        pd.concat(frames).to_csv(a.out + '.plan.tsv', sep='\t', index=False, na_rep='NA')
        log('plan table -> %s.plan.tsv' % a.out)
        logf.close()
        return 0

    ibd = None
    if a.ibd:
        it = read_table(a.ibd, 'IBD segment', ['IID1', 'IID2', 'CHR', 'START_BP', 'END_BP', 'STATE'])
        ibd = {'row1': row_index(fam, it['IID1'], '--ibd'), 'row2': row_index(fam, it['IID2'], '--ibd'),
               'chrom': it['CHR'].to_numpy(dtype=str), 'start_bp': it['START_BP'].to_numpy(dtype=np.int64),
               'end_bp': it['END_BP'].to_numpy(dtype=np.int64), 'state': it['STATE'].to_numpy(dtype=np.int64)}
        log('%d IBD segments' % len(it))

    kw = {}
    if a.bfile is None:
        kw.update(chrom=bim['CHR'].astype(str).to_numpy(), pos=bim['BP'].to_numpy())
    res = fi.impute(G, graph, method, targets=targets, freq=freq, mean=a.mean, sites=sites,
                    block_snps=a.block_snps, out=None if a.gv_only else a.out, dtype=a.dtype,
                    n_threads=a.threads, log=log, ids=ids, bim=bim, ibd=ibd, pcs=pcs,
                    kinship=a.kinship, betas=betas, store=not a.gv_only,
                    mean_options=mean_options, **kw)
    log('%d probands, %d targets; sources: %s' % (res.n, res.n_targets, ', '.join(
        '%s %d' % (s or 'none', c) for s, c in zip(*np.unique(res.source, return_counts=True)))))
    flt = res.rdr_filter()
    if flt['n_excluded']:
        log(flt['message'].replace('are left out', 'will be left out by falconer grm --rdr '
                                   '--parental-sum (--all-probands keeps them)'))
    if a.gv_only:
        res_frame = res.frame(ids)
        res_frame.to_csv(a.out + '.probands.tsv', sep='\t', index=False, na_rep='NA')
    if betas is not None:
        gv = pd.DataFrame({'FID': ids['FID'].to_numpy()[res.individuals],
                           'IID': ids['IID'].to_numpy()[res.individuals]})
        for k, name in enumerate(trait_names):
            gv[name] = res.gv[:, k]
            if res.gv_var is not None:
                gv[name + '_var'] = res.gv_var[:, k]
        gv.to_csv(a.out + '.gv.tsv', sep='\t', index=False, na_rep='NA', float_format='%.8g')
        log('imputed parental genetic values -> %s.gv.tsv' % a.out)
    if res.pcov is not None and not a.gv_only:
        import scipy.sparse as sp
        sp.save_npz(a.out + '.pcov.npz', res.pcov)
    if a.pgen:
        if a.gv_only:
            raise SystemExit('--pgen needs the imputed values: drop --gv-only')
        from falconer.fam_impute._pgen import write_pgen
        write_pgen(res, a.out, bim=bim, ids=ids, block_snps=a.block_snps)
        log('.pgen/.pvar/.psam -> %s' % a.out)
    log('done in %.1f s' % (time.time() - t0))
    logf.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
