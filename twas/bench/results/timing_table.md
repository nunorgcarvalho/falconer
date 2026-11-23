| benchmark | runs | wall (s) | CPU (s) | peak RSS (MB) |
|---|---:|---:|---:|---:|
| **Weights, 40 genes (EUR, n=400), lasso+top1+enet: FUSION.compute_weights.R** | 40 | 390.4 | 325.9 | 270 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, one process per gene, 1 thread | 40 | 143.7 | 141.7 | 127 |
| **Weights, 40 genes, with covariates: FUSION** | 40 | 804.1 | 338.1 | 273 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, one process per gene, 1 thread | 40 | 144.5 | 142.9 | 127 |
| **Weights, genome-wide simulation EUR (covariates, lasso+top1+enet): FUSION** | 440 | 4376.0 | 3945.8 | 280 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, batch mode, 8 processes | 1 | 176.4 | 1333.3 | 279 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, batch mode, 1 process | 1 | 1313.5 | 1304.8 | 188 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, 8 proc., blup+lasso+top1+enet | 1 | 283.2 | 1355.6 | 197 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, 8 proc., blup+lasso+top1 (no enet) | 1 | 23.9 | 167.0 | 304 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, exact solvers without the defects (earlier default), 8 processes | 1 | 135.2 | 1021.8 | 284 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, 8 processes, in the same job as the unified 8-process rows | 1 | 153.0 | 1095.6 | 284 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, unified engine (default), lasso+top1+enet, 8 processes | 1 | 38.2 | 259.3 | 280 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, unified engine, blup+lasso+top1+enet, 8 processes | 1 | 38.6 | 276.3 | 284 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, unified engine, blup+lasso+top1+enet, 1 process | 1 | 239.0 | 226.5 | 310 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, unified engine, all five models (with BSLMM), 8 processes | 1 | 457.8 | 3380.3 | 288 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, unified engine, all five models (with BSLMM), 1 process | 1 | 2220.3 | 2205.5 | 318 |
| **Weights, all five models (BLUP and BSLMM via GEMMA), 6 genes: FUSION** | 6 | 4832.8 | 6702.5 | 268 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights --fusion_compat, one process per gene, 1 thread | 6 | 874.4 | 869.8 | 138 |
| **Weights, genome-wide simulation AFR: FUSION** | 439 | 7860.0 | 7417.9 | 282 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas weights, batch mode, 8 processes | 1 | 344.9 | 2701.6 | 285 |
| **One-time panel conversion, CMC brain panel (5,419 .wgt.RDat), 8 threads** | 1 | 25.6 | 27.3 | 993 |
| **TWAS, CMC brain panel (5,419 genes), 1 trait (PRAD), 22 chr: FUSION.assoc_test.R** | 22 | 687.7 | 907.9 | 1482 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas assoc, packed panel, 1 process | 1 | 31.1 | 30.4 | 875 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas assoc, packed panel, 8 processes | 1 | 14.4 | 42.8 | 875 |
| **TWAS, CMC panel, 1 simulated trait, 22 chr: FUSION** | 22 | 904.1 | 1160.5 | 1621 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas assoc, 50 traits in one run, 8 processes | 1 | 95.7 | 444.8 | 2112 |
| **TWAS, simulated panel, 1 trait, 22 chr: FUSION** | 22 | 357.9 | 367.1 | 1539 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas assoc, 1 trait, 1 process | 1 | 9.2 | 8.9 | 638 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas assoc, 20 traits in one run, 8 processes | 1 | 33.7 | 102.6 | 1084 |
| **Joint/conditional, CMC panel, PRAD, 22 chr: FUSION.post_process.R** | 22 | 455.5 | 320.6 | 1978 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas post | 1 | 26.1 | 22.1 | 637 |
| **Joint/conditional, simulated panel, trait 1: FUSION** | 22 | 301.7 | 292.4 | 1861 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas post | 1 | 13.2 | 9.7 | 328 |
| **FOCUS, CMC panel, PRAD, 22 chr: pyfocus** | 22 | 463.6 | 438.8 | 417 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas focus, one process | 1 | 15.9 | 14.2 | 927 |
| **MA-FOCUS (EUR+AFR), CMC panel, 22 chr: pyfocus** | 22 | 684.0 | 703.8 | 568 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas focus, one process | 1 | 29.8 | 27.6 | 1458 |
| **FOCUS, simulated panel, trait 1: pyfocus** | 22 | 376.0 | 361.9 | 419 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas focus | 1 | 20.8 | 18.4 | 570 |
| **MA-FOCUS, simulated panels (EUR+AFR), trait 1: pyfocus** | 22 | 459.9 | 429.9 | 545 |
| &nbsp;&nbsp;&nbsp;↳ fasttwas focus | 1 | 29.1 | 24.6 | 1007 |
