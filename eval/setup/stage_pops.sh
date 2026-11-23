#!/bin/bash
# Stage task 15 (PoPS): the published program, MAGMA, the feature subsets, MAGMA gene-level results and
# simulated traits into $EVAL/tools/pops and $EVAL/data/pops; truth into tasks/15_pops/truth/<set>.
# Re-running skips what exists.   usage (inside a job): stage_pops.sh [tools|features|sets|magma|traits|all]
#   sbatch -p short,normal -n 1 -c 4 --mem 16G -t 1:30:00 setup/stage_pops.sh all
#
# Provenance
#   tools/pops/pops_src     https://github.com/FinucaneLab/pops, commit 76eb86cba10254490003c8f4dc7ff5ce492d3667
#                           (pops.py, munge_feature_directory.py, example/: MAGMA results of the schizophrenia GWAS
#                           "PASS_Schizophrenia", gene annotation gene_annot_jun10.txt, control-feature list)
#   tools/pops/env          python -m venv --system-site-packages on the Python 3.12 module + pip scikit-learn
#   tools/pops/magma        MAGMA v1.10 static binary (https://cncr.nl/research/magma/ -> vu.data.surfsara.nl)
#   data/pops/features      PoPS.features.txt.gz of the Finucane lab (the Dropbox link of the PoPS README; 7.6 GB
#                           compressed, 57,742 features x 18,383 genes).  The file is streamed, never stored: the
#                           columns chosen by tasks/15_pops/choose_features.py (NDEV + NTEST random features, seed
#                           1501, disjoint, plus the 84 control features in both) are cut out on the fly.
#   data/pops/{dev,test}/features   the feature subsets in the published layout: munge_feature_directory.py
#                           (--max_cols 1000) on the columns of the subset; native/{dev,test}: the same matrices in
#                           the suite's one-file layout (`falconer pops munge`, timed into native/prep.tsv)
#   data/pops/ref/1000G.EUR $FALCONER_REF/TWAS/LDREF/1000G.EUR.<chr> (FUSION's 1000 Genomes Phase 3 LD reference, 489
#                           Europeans, HapMap3 SNPs) merged into one PLINK file set for MAGMA
#   data/pops/magma/PRAD    MAGMA (--gene-model snp-wise=mean, genes = gene_annot_jun10.txt, no window) on the
#                           prostate-cancer GWAS staged for task 02 (data/ldsc/sumstats/dev/PRAD.sumstats.gz)
#   data/pops/magma/GWsim1  the same MAGMA analysis of a GWAS simulated for task 02 (data/ldsc/sumstats/dev/sim.1)
#   data/pops/magma/SCZ     the repository's example MAGMA results (copied)
#   data/pops/<set>/magma   the traits of each set (traits.txt): real ones and traits simulated by
#                           tasks/15_pops/simulate.py (see task.md for the parameters)
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/pops.sh"; use_py312; threads 1
WHAT=${1:-all}; NDEV=${NDEV:-4000}; NTEST=${NTEST:-4000}; NMULTI=${NMULTI:-16}
T=$EVAL/tasks/15_pops; TOOLS=$EVAL/tools/pops; D=$POPS_DATA
URL_FEAT='https://www.dropbox.com/scl/fo/ne7xhxkt4dwhvd52a59ub/AFKkJu7ACaun1uuE99kmTkc/data/PoPS.features.txt.gz?rlkey=ltdbcld1enyr1zefg1lfqm61i&dl=1'
mkdir -p $TOOLS $D/features $D/magma $D/ref $POPS_NATIVE
cd $D || exit 1
ANNOT=$POPS_SRC/example/data/utils/gene_annot_jun10.txt
CONTROL=$POPS_SRC/example/data/utils/features_jul17_control.txt

if [ $WHAT = tools ] || [ $WHAT = all ]; then
  echo "== tools"
  if [ ! -f $POPS_SRC/pops.py ]; then
    mkdir -p $TOOLS/dl && cd $TOOLS/dl
    curl -sL -o pops.tar.gz https://codeload.github.com/FinucaneLab/pops/tar.gz/76eb86cba10254490003c8f4dc7ff5ce492d3667 || exit 1
    tar xzf pops.tar.gz --exclude='*/example/data/features_raw' && mv pops-76eb86c* $POPS_SRC
    cd $D
  fi
  if [ ! -x $POPS_PY ]; then
    python3 -m venv --system-site-packages $TOOLS/env && $TOOLS/env/bin/pip install -q scikit-learn || exit 1
  fi
  $POPS_PY -c "import sys, numpy, scipy, pandas, sklearn; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'scikit-learn', sklearn.__version__)" | tee $TOOLS/env.versions.txt
  if [ ! -x $MAGMA ]; then
    mkdir -p $TOOLS/magma && cd $TOOLS/magma
    curl -sL -o magma_v1.10.zip https://vu.data.surfsara.nl/index.php/s/zkKbNeNOZAhFXZB/download && unzip -q -o magma_v1.10.zip && chmod +x magma || exit 1
    cd $D
  fi
  $MAGMA --version 2>&1 | head -2
fi

if [ $WHAT = features ] || [ $WHAT = all ]; then
  echo "== features"; F=$D/features
  # subset.tsv.gz (1.2 GB) is only the input of the next step and was deleted on the cluster once both feature
  # matrices existed; it is fetched again only if a matrix is missing
  if [ ! -s $F/subset.tsv.gz ] && { [ ! -s $D/dev/features/pops_features.rows.txt ] || [ ! -s $D/test/features/pops_features.rows.txt ]; }; then
    [ -s $F/full.header.txt ] || curl -sL "$URL_FEAT" | zcat 2>/dev/null | head -1 > $F/full.header.txt
    python3 $T/choose_features.py $F/full.header.txt $CONTROL $NDEV $NTEST 1501 $F | tee $F/choose.log || exit 1
    date; curl -sL "$URL_FEAT" | zcat | cut -f "$(cat $F/cut_fields.txt)" | gzip -1 > $F/subset.tmp.gz && mv $F/subset.tmp.gz $F/subset.tsv.gz; date
  fi
  ls -l $F
fi

if [ $WHAT = sets ] || [ $WHAT = all ]; then
  echo "== feature matrices"; F=$D/features
  for s in dev test; do
    if [ ! -s $D/$s/features/pops_features.rows.txt ]; then
      mkdir -p $D/$s/features $D/$s/raw
      FIELDS=$(python3 -c "
import gzip
h = gzip.open('$F/subset.tsv.gz', 'rt').readline().rstrip('\n').split('\t')
want = set(open('$F/$s.features.txt').read().split())
print(','.join(['1'] + [str(i + 1) for i, c in enumerate(h) if c in want]))")
      zcat $F/subset.tsv.gz | cut -f "$FIELDS" > $D/$s/raw/$s.txt
      $POPS_PY $POPS_SRC/munge_feature_directory.py --gene_annot_path $ANNOT --feature_dir $D/$s/raw \
          --save_prefix $D/$s/features/pops_features --max_cols 1000 || exit 1
      # the text copy (1.4 GB) is only the input of the munge step
      rm "${D:?}"/"${s:?}"/raw/"${s:?}".txt; rmdir "${D:?}"/"${s:?}"/raw
    fi
    NCH=$(ls $D/$s/features/pops_features.mat.*.npy | wc -l); echo $NCH > $D/$s/features/num_chunks.txt
    if [ ! -s $POPS_NATIVE/$s/meta.json ]; then
      $TI munge.$s $POPS_NATIVE/prep.tsv -- $FPOPS munge --feature-mat-prefix $D/$s/features/pops_features \
          --num-feature-chunks $NCH --out $POPS_NATIVE/$s || exit 1
    fi
  done
  cat $POPS_NATIVE/prep.tsv; du -sh $D/dev/features $D/test/features $POPS_NATIVE/dev $POPS_NATIVE/test
fi

if [ $WHAT = magma ] || [ $WHAT = all ]; then
  echo "== MAGMA"; M=$D/magma; LDREF=${FALCONER_REF:?set FALCONER_REF to the reference-data directory}/TWAS/LDREF
  : "${PLINK19:?set PLINK19 to the PLINK 1.9 binary}"
  if [ ! -s $D/ref/1000G.EUR.bed ]; then
    for c in $(seq 2 22); do echo $LDREF/1000G.EUR.$c; done > $D/ref/merge.txt
    $PLINK19 --bfile $LDREF/1000G.EUR.1 --merge-list $D/ref/merge.txt --make-bed --out $D/ref/1000G.EUR > /dev/null || exit 1
  fi
  [ -s $M/genes.loc ] || awk 'NR > 1 {print $1, $3, $4, $5}' $ANNOT > $M/genes.loc
  [ -s $M/genes.genes.annot ] || $MAGMA --annotate --snp-loc $D/ref/1000G.EUR.bim --gene-loc $M/genes.loc --out $M/genes > $M/annotate.log || exit 1
  for spec in PRAD=$DATA/ldsc/sumstats/dev/PRAD.sumstats.gz GWsim1=$DATA/ldsc/sumstats/dev/sim.1.sumstats.gz; do
    nm=${spec%%=*}; f=${spec#*=}
    if [ ! -s $M/$nm.genes.raw ]; then
      python3 -c "
import pandas as pd, numpy as np, scipy.special as sp
d = pd.read_csv('$f', sep='\t')
d = d[np.isfinite(d.Z) & np.isfinite(d.N)]
d['P'] = sp.erfc(np.abs(d.Z.values) / np.sqrt(2.0))
d['N'] = d.N.round().astype(int)
d[['SNP', 'P', 'N']].to_csv('$M/$nm.pval', sep='\t', index=False)"
      $MAGMA --bfile $D/ref/1000G.EUR --gene-annot $M/genes.genes.annot --pval $M/$nm.pval ncol=N \
          --gene-model snp-wise=mean --out $M/$nm > $M/$nm.magma.log || exit 1
    fi
  done
  for e in out raw; do cp -n $POPS_SRC/example/data/magma_scores/PASS_Schizophrenia.genes.$e $M/SCZ.genes.$e; done
  wc -l $M/*.genes.out
fi

if [ $WHAT = traits ] || [ $WHAT = all ]; then
  echo "== traits"; M=$D/magma
  SIM="python3 $T/simulate.py --suite $SUITE --gene-annot $ANNOT --control $CONTROL"
  feat() { echo "--feature-mat-prefix $D/$1/features/pops_features --num-feature-chunks $(cat $D/$1/features/num_chunks.txt)"; }
  link() { mkdir -p $D/$1/magma; for e in out raw; do cp -n $M/$2.genes.$e $D/$1/magma/$2.genes.$e; done; }
  # dev: schizophrenia (the repository's example) and three traits simulated on its gene correlations
  if [ ! -s $T/truth/dev/params.json ]; then
    link dev SCZ
    $SIM --base $M/SCZ $(feat dev) --seed 1511 --out $D/dev/magma --truth $T/truth/dev --spec d1:30:0.05:1.5 d2:100:0.10:1.2 d3:300:0.20:2.0 || exit 1
    echo "SCZ d1 d2 d3" | tr ' ' '\n' > $D/dev/traits.txt
  fi
  # test: other features, other MAGMA results (computed here), other seeds and architectures
  if [ ! -s $T/truth/test/params.json ]; then
    link test PRAD; link test GWsim1
    $SIM --base $M/PRAD $(feat test) --seed 1512 --out $D/test/magma --truth $T/truth/test --spec t1:10:0.03:1.0 t2:1000:0.15:1.8 || exit 1
    echo "PRAD GWsim1 t1 t2" | tr ' ' '\n' > $D/test/traits.txt
  fi
  # multi: the dev features, NMULTI traits simulated on the schizophrenia gene correlations
  if [ ! -s $T/truth/multi/params.json ]; then
    SPEC=$(python3 -c "
import numpy as np
r = np.random.default_rng(1513)
print(' '.join('m%d:%d:%.3f:%.2f' % (i + 1, r.choice([20, 50, 100, 200, 500]), r.choice([0.02, 0.05, 0.1, 0.2]), r.uniform(1.0, 2.5)) for i in range($NMULTI)))")
    $SIM --base $M/SCZ $(feat dev) --seed 1513 --out $D/multi/magma --truth $T/truth/multi --spec $SPEC || exit 1
    for i in $(seq 1 $NMULTI); do echo m$i; done > $D/multi/traits.txt
  fi
  wc -l $D/*/traits.txt
fi
du -sh $D
