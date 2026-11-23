"""The two sets of task 11: region and simulated traits.  Imported by simulate.py and score.py."""
# region = consecutive LD blocks (1-based, as in the HDF5 file) of the official PRS-CS 1000G EUR panel
SETS = {
    'dev': dict(chrom=22, blocks=(1, 6), seed=1101, n_target=2000),
    'test': dict(chrom=21, blocks=(3, 9), seed=1102, n_target=2000),
    # many traits against one LD panel region (the region of dev, other effects and individuals)
    'multi': dict(chrom=22, blocks=(1, 6), seed=1103, n_target=2000),
}
# name, h2 of the region, GWAS N, fraction of causal SNPs, file layout, fraction of SNPs missing from the file
TRAITS = {
    'dev': [('d1', 0.010, 200000, 0.010, 'BETA_SE', 0.00),
            ('d2', 0.005, 100000, 0.100, 'BETA_P', 0.00),
            ('d3', 0.020, 50000, 0.003, 'OR_SE', 0.00),
            ('d4', 0.010, 500000, 1.000, 'BETA_SE', 0.03)],
    'test': [('x1', 0.010, 100000, 0.030, 'BETA_SE', 0.00),
             ('x2', 0.003, 300000, 0.300, 'OR_P', 0.03),
             ('x3', 0.030, 20000, 0.002, 'BETA_P', 0.00),
             ('x4', 0.005, 1000000, 0.010, 'OR_SE', 0.10)],
    'multi': [('m01', 0.010, 100000, 0.010, 'BETA_SE', 0.00),
              ('m02', 0.010, 100000, 0.100, 'BETA_SE', 0.00),
              ('m03', 0.010, 300000, 0.003, 'BETA_P', 0.00),
              ('m04', 0.005, 200000, 0.030, 'OR_SE', 0.00),
              ('m05', 0.005, 500000, 1.000, 'BETA_SE', 0.00),
              ('m06', 0.020, 50000, 0.010, 'OR_P', 0.00),
              ('m07', 0.020, 100000, 0.300, 'BETA_SE', 0.03),
              ('m08', 0.003, 300000, 0.010, 'BETA_P', 0.03),
              ('m09', 0.030, 30000, 0.003, 'OR_SE', 0.03),
              ('m10', 0.010, 1000000, 0.030, 'BETA_SE', 0.10)],
}
SEED_TIMED = 1                 # --seed of the timed runs
SEEDS_CALIB = (2, 3, 4)        # further chains of the published tool (calib/<set>/seed<k>)


def eff_file(trait, chrom):
    return '%s_pst_eff_a1_b0.5_phiauto_chr%d.txt' % (trait, chrom)
