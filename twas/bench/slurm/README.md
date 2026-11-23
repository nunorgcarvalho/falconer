# Job scripts used for the benchmarks

These are the SLURM job scripts that produced `bench/results/` (copied from the cluster,
with site paths replaced by variables). They expect

    FT_ROOT     working directory: $FT_ROOT/src = this repository, $FT_ROOT/ext/fusion_twas =
                gusevlab/fusion_twas, $FT_ROOT/bin/plink = PLINK 1.9, $FT_ROOT/work, $FT_ROOT/logs
    FT_ENVS     $FT_ENVS/Rlib (R library with optparse, here, glmnet), $FT_ENVS/focus39 (venv with pyfocus 0.803)
    FUSION_DIR  directory with gcta_nr_robust and glist-hg19 (shipped with FUSION)
    LDREF       FUSION's 1000 Genomes LD reference (1000G.EUR.<chr>, 1000G.AFR.<chr>)
    WEIGHTS     FUSION weight panels (CMC.BRAIN.RNASEQ.pos + directory)

`timeit.py LABEL LOG -- cmd` appends wall/CPU/peak-RSS of a command to the timing log;
`bench/summarize_timings.py` turns the log into the table of the README.

| script | purpose |
|---|---|
| `pipe_sim.sh`, `pipe_sim_afr.sh` | simulate expression (EUR, AFR) and 20 GWAS per ancestry |
| `pipe_fusion_weights.sh` | FUSION.compute_weights.R baseline (array over chromosomes) |
| `pipe_fast_weights.sh`, `pipe_fast_weights_t1.sh` | `fasttwas weights` on the same data + comparison |
| `pipe_twas_fusion.sh`, `pipe_fast.sh` | TWAS + post-processing, FUSION vs fasttwas, + comparison |
| `pipe_focus_db.sh`, `pipe_focus_arr.sh`, `pipe_focus_fast.sh` | FOCUS / MA-FOCUS, pyfocus vs fasttwas |
| `final_regress.sh` | all fasttwas steps on the real-data benchmark, compared with stored FUSION / pyfocus outputs |
| `fusion_assoc.sh`, `fusion_arr.sh`, `fusion_post.sh`, `focus_base.sh`, `focus_arr.sh` | the stored real-data baselines |
| `gcta_logs.sh`, `stress_reml.sh` | gcta_nr_robust runs for `bench/test_reml.py` |
| `weights_eval.sh`, `weights_eval_fix.sh`, `weights_opts.sh`, `lasso_eval.sh` | weight-fitting equivalence tests (40 genes; deterministic lasso; option coverage; lasso kernel) |
| `plink_fixed_lambda.sh` | plink wrapper giving FUSION a deterministic lasso |
| `uni_eval.sh` | unified engine: timing (8 processes / 1 process; `cal` = exact mode and unified engine back to back on one node), comparison with the exact mode, out-of-sample accuracy against the simulated truth |
