#!/bin/bash
# Option coverage of compute_weights: FUSION (deterministic lasso via the plink wrapper) vs fasttwas
# on the first NG heritable genes of work/wsim/eur.
ROOT=$FT_ROOT; SIM=$ROOT/work/wsim/eur; NG=${1:-6}
W=$ROOT/work/wopts; rm -rf $W; mkdir -p $W/in
cd $ROOT
GENES=$(awk "NR>1 && \$6>0.05{print \$1}" $SIM/genes.tsv | head -$NG)
run_fusion() { # name gene extra...
  local name=$1 g=$2; shift 2
  mkdir -p $W/fusion_$name/tmp
  ( module load R/4.5.1 >/dev/null 2>&1; export R_LIBS_USER=$FT_ENVS/Rlib LASSO_LAMBDA=0.12
    cd $ROOT/ext/fusion_twas
    Rscript FUSION.compute_weights.R --tmp $W/fusion_$name/tmp/$g --out $W/fusion_$name/$g --PATH_plink $ROOT/jobs/plink_fixed_lambda.sh --PATH_gcta $FUSION_DIR/gcta_nr_robust --models lasso,top1,enet "$@" > $W/fusion_$name/tmp/$g.stdout 2>&1 )
}
run_fast() { # name gene extra...
  local name=$1 g=$2; shift 2
  mkdir -p $W/fast_$name
  ( module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python3 src/fasttwas.py weights --fusion_compat --out $W/fast_$name/$g --models lasso,top1,enet --lasso_lambda 0.12 --verbose 0 "$@" 2> $W/fast_$name/$g.stderr )
}
for g in $GENES; do
  # the phenotype in the .fam (no --pheno), and private phenotype copies (FUSION --rn rewrites its --pheno file)
  cp $SIM/genes/$g.bed $W/in/$g.bed; cp $SIM/genes/$g.bim $W/in/$g.bim
  paste -d" " <(cut -d" " -f1-5 $SIM/genes/$g.fam) <(cut -d" " -f3 $SIM/genes/$g.pheno) > $W/in/$g.fam
  for o in rn rncov; do cp $SIM/genes/$g.pheno $W/in/$g.$o.pheno; done
  cp $SIM/genes/$g.pheno $W/in/$g.orig.pheno
  run_fusion fam $g --bfile $W/in/$g;                        run_fast fam $g --bfile $W/in/$g
  run_fusion rn $g --bfile $SIM/genes/$g --pheno $W/in/$g.rn.pheno --rn
  run_fast rn $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --rn
  run_fusion rncov $g --bfile $SIM/genes/$g --pheno $W/in/$g.rncov.pheno --rn --covar $SIM/covar.txt
  run_fast rncov $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --rn --covar $SIM/covar.txt
  cp $SIM/genes/$g.pheno $W/in/$g.resid.pheno
  run_fusion resid $g --bfile $SIM/genes/$g --pheno $W/in/$g.resid.pheno --covar $SIM/covar.txt --resid
  run_fast resid $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --covar $SIM/covar.txt --resid
  run_fusion hsqset $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --hsq_set 0.1
  run_fast hsqset $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --hsq_set 0.1
  run_fusion nocv $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --crossval 0
  run_fast nocv $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --crossval 0
  run_fusion cv3 $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --crossval 3 --hsq_p 1
  run_fast cv3 $g --bfile $SIM/genes/$g --pheno $W/in/$g.orig.pheno --crossval 3 --hsq_p 1
done
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
for o in fam rn rncov resid hsqset nocv cv3; do
  echo "=== option set: $o"
  python3 src/bench/compare_weights.py $W/fusion_$o $W/fast_$o --stochastic none
done
