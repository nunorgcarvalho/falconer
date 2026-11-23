# Recorded results: published tool vs Falconer

| task | set | run | matches published tool | wall s | CPU s | peak memory MB | speed-up | memory ratio | accuracy (Track B) |
|---|---|---|---|---|---|---|---|---|---|
| 01_ldscore | dev | ours.t1 | yes | 17.26 | 16.87 | 661.5 | 7.42 | 1.85 |  |
| 01_ldscore | dev | ours.t8 | yes | 6.21 | 21.83 | 827.6 | 20.63 | 1.48 |  |
| 01_ldscore | dev | reference | reference | 128.14 | 126.65 | 1221.0 |  |  |  |
| 01_ldscore | test | ours.t1 | yes | 85.53 | 84.02 | 1939.0 | 8.03 | 2.19 |  |
| 01_ldscore | test | ours.t8 | yes | 21.63 | 94.69 | 2182.9 | 31.75 | 1.94 |  |
| 01_ldscore | test | reference | reference | 686.8 | 682.41 | 4245.5 |  |  |  |
| 02_ldsc_regression | dev | ours.t1 | yes | 64.31 | 53.75 | 1389.2 | 9.29 | 5.08 | h2_bias -0.004087; h2_rmse 0.03089; h2_cover95 0.8125; rg_bias -0.007124; rg_rmse 0.02828; rg_cover95 0.9524 |
| 02_ldsc_regression | dev | ours.t8 | yes | 30.17 | 69.17 | 1346.7 | 19.81 | 5.24 | h2_bias -0.004087; h2_rmse 0.03089; h2_cover95 0.8125; rg_bias -0.007124; rg_rmse 0.02828; rg_cover95 0.9524 |
| 02_ldsc_regression | dev | reference | reference | 597.56 | 587.6 | 7054.8 |  |  | h2_bias -0.004087; h2_rmse 0.03089; h2_cover95 0.8125; rg_bias -0.007124; rg_rmse 0.02828; rg_cover95 0.9524 |
| 02_ldsc_regression | test | ours.t1 | yes | 56.49 | 51.83 | 1405.8 | 10.3 | 5.04 | h2_bias -0.00862; h2_rmse 0.01629; h2_cover95 0.6875; rg_bias -0.003848; rg_rmse 0.02963; rg_cover95 1 |
| 02_ldsc_regression | test | ours.t8 | yes | 29.25 | 67.2 | 1342.9 | 19.9 | 5.27 | h2_bias -0.00862; h2_rmse 0.01629; h2_cover95 0.6875; rg_bias -0.003848; rg_rmse 0.02963; rg_cover95 1 |
| 02_ldsc_regression | test | reference | reference | 581.96 | 577.36 | 7081.4 |  |  | h2_bias -0.00862; h2_rmse 0.01629; h2_cover95 0.6875; rg_bias -0.003848; rg_rmse 0.02963; rg_cover95 1 |
| 02_ldsc_regression | multi | ours.t1 | yes | 58.61 | 55.86 | 1406.4 | 19.57 | 5.07 | h2_bias -0.001579; h2_rmse 0.02306; h2_cover95 0.875; rg_bias 0.0004621; rg_rmse 0.03367; rg_cover95 0.9556 |
| 02_ldsc_regression | multi | ours.t8 | yes | 18.37 | 69.72 | 1346.1 | 62.45 | 5.29 | h2_bias -0.001579; h2_rmse 0.02306; h2_cover95 0.875; rg_bias 0.0004621; rg_rmse 0.03367; rg_cover95 0.9556 |
| 02_ldsc_regression | multi | reference | reference | 1147.25 | 1129.19 | 7125.6 |  |  | h2_bias -0.001579; h2_rmse 0.02306; h2_cover95 0.875; rg_bias 0.0004605; rg_rmse 0.03367; rg_cover95 0.9556 |
| 03_mesc | dev | ours.t1 | yes | 69.96 | 67.66 | 200.1 | 6.4 | 0.9 | h2med_rel_bias -0.4249; h2med_rmse 0.005042; prop_bias -0.04581; prop_rmse 0.08254 |
| 03_mesc | dev | ours.t8 | yes | 59.65 | 141.74 | 213.2 | 7.51 | 0.84 | h2med_rel_bias -0.4249; h2med_rmse 0.005042; prop_bias -0.04581; prop_rmse 0.08254 |
| 03_mesc | dev | reference | reference | 448.06 | 353.03 | 179.6 |  |  | h2med_rel_bias -0.4179; h2med_rmse 0.005006; prop_bias -0.04385; prop_rmse 0.08214 |
| 03_mesc | test | ours.t1 | yes | 70.03 | 67.95 | 204.7 | 5.73 | 0.88 | h2med_rel_bias -0.3525; h2med_rmse 0.004265; prop_bias -0.0681; prop_rmse 0.1709 |
| 03_mesc | test | ours.t8 | yes | 59.29 | 142.18 | 206.2 | 6.77 | 0.87 | h2med_rel_bias -0.3525; h2med_rmse 0.004265; prop_bias -0.0681; prop_rmse 0.1709 |
| 03_mesc | test | reference | reference | 401.49 | 314.58 | 179.7 |  |  | h2med_rel_bias -0.3489; h2med_rmse 0.00428; prop_bias -0.0644; prop_rmse 0.1732 |
| 03_mesc | multi | ours.t1 | yes | 277.25 | 263.28 | 146.7 | 0.91 | 1.1 | h2med_rel_bias -0.3581; h2med_rmse 0.005281; prop_bias -0.02664; prop_rmse 0.1135 |
| 03_mesc | multi | ours.t8 | yes | 39.26 | 297.21 | 146.6 | 6.4 | 1.11 | h2med_rel_bias -0.3581; h2med_rmse 0.005281; prop_bias -0.02664; prop_rmse 0.1135 |
| 03_mesc | multi | reference | reference | 251.1 | 230.8 | 162.0 |  |  | h2med_rel_bias -0.3581; h2med_rmse 0.005281; prop_bias -0.02664; prop_rmse 0.1135 |
| 04_sldp | dev | ours.t1 | yes | 167.07 | 156.37 | 557.2 | 2.9 | 1.97 | fpr_0.05 0.05181; power_0.05 1; power_0.01 0.7143; null_z_sd 1.043 |
| 04_sldp | dev | ours.t8 | yes | 105.69 | 169.33 | 540.7 | 4.58 | 2.03 | fpr_0.05 0.05181; power_0.05 1; power_0.01 0.7143; null_z_sd 1.043 |
| 04_sldp | dev | reference | reference | 483.68 | 449.31 | 1099.6 |  |  | fpr_0.05 0.05181; power_0.05 1; power_0.01 0.7143; null_z_sd 1.043 |
| 04_sldp | test | ours.t1 | yes | 180.34 | 169.53 | 560.5 | 2.87 | 2.22 | fpr_0.05 0.05181; power_0.05 0.5714; power_0.01 0.4286; null_z_sd 1.004 |
| 04_sldp | test | ours.t8 | yes | 110.06 | 180.04 | 544.9 | 4.71 | 2.28 | fpr_0.05 0.05181; power_0.05 0.5714; power_0.01 0.4286; null_z_sd 1.004 |
| 04_sldp | test | reference | reference | 518.29 | 492.13 | 1243.7 |  |  | fpr_0.05 0.05181; power_0.05 0.5714; power_0.01 0.4286; null_z_sd 1.004 |
| 04_sldp | multi | ours.t1 | yes | 272.06 | 256.27 | 560.7 | 3.26 | 1.96 | fpr_0.05 0.06838; power_0.05 0.5833; power_0.01 0.5; null_z_sd 1.053 |
| 04_sldp | multi | ours.t8 | yes | 189.03 | 281.27 | 546.7 | 4.7 | 2.02 | fpr_0.05 0.06838; power_0.05 0.5833; power_0.01 0.5; null_z_sd 1.053 |
| 04_sldp | multi | reference | reference | 887.97 | 840.46 | 1101.7 |  |  | fpr_0.05 0.06838; power_0.05 0.5833; power_0.01 0.5; null_z_sd 1.053 |
| 05_twas_weights | dev | ours.t1 | NO (0 of 1 checks) | 28.27 | 27.79 | 124.2 | 13.64 | 2.21 | r2_best 0.6698; genes_with_weights 28/36; r2_top1 0.7284; r2_lasso 0.8553; r2_enet 0.8382; r2_blup 0.6623 |
| 05_twas_weights | dev | ours.t8 | NO (0 of 1 checks) | 5.59 | 31.26 | 102.6 | 68.96 | 2.67 | r2_best 0.6698; genes_with_weights 28/36; r2_top1 0.7284; r2_lasso 0.8553; r2_enet 0.8382; r2_blup 0.6623 |
| 05_twas_weights | dev | reference | reference | 385.49 | 320.89 | 274.4 |  |  | r2_best 0.6728; genes_with_weights 29/36; r2_top1 0.7377; r2_lasso 0.8528; r2_enet 0.8124; r2_blup 0.6172 |
| 05_twas_weights | test | ours.t1 | NO (0 of 2 checks) | 35.51 | 34.41 | 121.3 | 12.11 | 2.24 | r2_best 0.5997; genes_with_weights 37/52; r2_top1 0.7082; r2_lasso 0.8169; r2_enet 0.7962; r2_blup 0.5874 |
| 05_twas_weights | test | ours.t8 | NO (0 of 2 checks) | 7.03 | 36.08 | 105.6 | 61.16 | 2.57 | r2_best 0.5997; genes_with_weights 37/52; r2_top1 0.7082; r2_lasso 0.8169; r2_enet 0.7962; r2_blup 0.5874 |
| 05_twas_weights | test | reference | reference | 429.97 | 374.76 | 271.5 |  |  | r2_best 0.6041; genes_with_weights 37/52; r2_top1 0.7082; r2_lasso 0.8169; r2_enet 0.8221; r2_blup 0.5803 |
| 05_twas_weights | multi | ours.t1 | NO (0 of 1 checks) | 72.74 | 71.22 | 156.9 | 18.78 | 1.72 | r2_best 0.6864; genes_with_weights 89/112; r2_top1 0.6537; r2_lasso 0.8425; r2_enet 0.8235; r2_blup 0.6297 |
| 05_twas_weights | multi | ours.t8 | NO (0 of 1 checks) | 10.67 | 73.19 | 134.9 | 128.01 | 2.0 | r2_best 0.6864; genes_with_weights 89/112; r2_top1 0.6537; r2_lasso 0.8425; r2_enet 0.8235; r2_blup 0.6297 |
| 05_twas_weights | multi | reference | reference | 1365.91 | 1190.78 | 269.7 |  |  | r2_best 0.6843; genes_with_weights 89/112; r2_top1 0.6537; r2_lasso 0.8423; r2_enet 0.8316; r2_blup 0.6221 |
| 06_twas_assoc | dev | ours.t1 | yes | 9.9 | 8.25 | 198.5 | 22.89 | 3.73 | power 21/34; false_positive_rate 0.0042; mean_chisq_causal 31.1 |
| 06_twas_assoc | dev | ours.t8 | yes | 6.41 | 10.23 | 188.4 | 35.35 | 3.93 | power 21/34; false_positive_rate 0.0042; mean_chisq_causal 31.1 |
| 06_twas_assoc | dev | reference | reference | 226.61 | 216.32 | 740.0 |  |  | power 21/34; false_positive_rate 0.0042; mean_chisq_causal 31.1 |
| 06_twas_assoc | test | ours.t1 | yes | 12.55 | 10.95 | 311.0 | 26.86 | 3.57 | power 22/51; false_positive_rate 0.0013; mean_chisq_causal 20.8 |
| 06_twas_assoc | test | ours.t8 | yes | 7.78 | 13.9 | 271.0 | 43.33 | 4.1 | power 22/51; false_positive_rate 0.0013; mean_chisq_causal 20.8 |
| 06_twas_assoc | test | reference | reference | 337.14 | 329.42 | 1111.4 |  |  | power 22/51; false_positive_rate 0.0013; mean_chisq_causal 20.8 |
| 06_twas_assoc | multi | ours.t1 | yes | 9.54 | 8.39 | 164.5 | 53.78 | 2.05 |  |
| 06_twas_assoc | multi | ours.t8 | yes | 3.0 | 10.01 | 172.0 | 171.01 | 1.96 |  |
| 06_twas_assoc | multi | reference | reference | 513.03 | 485.17 | 337.3 |  |  |  |
| 07_focus | dev | ours.t1 | yes | 12.5 | 11.76 | 283.1 | 19.83 | 0.84 | causal_pip>0.5 1035/1935; causal_pip>0.9 874; false_pip>0.5 106; calibration_error 0.00578; frac_causal_in_0.5-0.9 0.617 |
| 07_focus | dev | ours.t8 | yes | 12.17 | 13.68 | 283.2 | 20.36 | 0.84 | causal_pip>0.5 1035/1935; causal_pip>0.9 874; false_pip>0.5 106; calibration_error 0.00578; frac_causal_in_0.5-0.9 0.617 |
| 07_focus | dev | reference | reference | 247.83 | 231.21 | 237.6 |  |  | causal_pip>0.5 1035/1935; causal_pip>0.9 874; false_pip>0.5 106; calibration_error 0.00578; frac_causal_in_0.5-0.9 0.617 |
| 07_focus | test | ours.t1 | yes | 17.59 | 17.14 | 287.4 | 12.61 | 0.84 | causal_pip>0.5 3281/5407; causal_pip>0.9 2874; false_pip>0.5 131; calibration_error 0.00513; frac_causal_in_0.5-0.9 0.774 |
| 07_focus | test | ours.t8 | yes | 17.54 | 18.85 | 289.0 | 12.64 | 0.84 | causal_pip>0.5 3281/5407; causal_pip>0.9 2874; false_pip>0.5 131; calibration_error 0.00513; frac_causal_in_0.5-0.9 0.774 |
| 07_focus | test | reference | reference | 221.79 | 220.5 | 242.0 |  |  | causal_pip>0.5 3281/5407; causal_pip>0.9 2874; false_pip>0.5 131; calibration_error 0.00513; frac_causal_in_0.5-0.9 0.774 |
| 07_focus | multi | ours.t1 | yes | 82.76 | 77.93 | 285.8 | 9.1 | 0.88 | causal_pip>0.5 2210/4137; causal_pip>0.9 1833; false_pip>0.5 158; calibration_error 0.00425; frac_causal_in_0.5-0.9 0.724 |
| 07_focus | multi | ours.t8 | yes | 78.63 | 79.44 | 290.5 | 9.57 | 0.87 | causal_pip>0.5 2210/4137; causal_pip>0.9 1833; false_pip>0.5 158; calibration_error 0.00425; frac_causal_in_0.5-0.9 0.724 |
| 07_focus | multi | reference | reference | 752.71 | 746.25 | 251.3 |  |  | causal_pip>0.5 2210/4137; causal_pip>0.9 1833; false_pip>0.5 158; calibration_error 0.00425; frac_causal_in_0.5-0.9 0.724 |
| 08_greml | dev | ours.t1 | yes | 86.0 | 84.19 | 930.4 | 1.59 | 0.56 | h2_bias 0.01632; h2_rmse 0.04181; se_over_sd 0.9232; coverage95 0.85; complete True |
| 08_greml | dev | ours.t8 | yes | 19.84 | 164.51 | 988.4 | 6.9 | 0.53 | h2_bias 0.01632; h2_rmse 0.04181; se_over_sd 0.9232; coverage95 0.85; complete True |
| 08_greml | dev | reference | reference | 136.81 | 134.55 | 523.6 |  |  | h2_bias 0.01739; h2_rmse 0.04172; se_over_sd 0.9486; coverage95 0.8; complete True |
| 08_greml | test | ours.t1 | yes | 206.71 | 204.36 | 1379.5 | 1.23 | 0.58 | h2_bias 0.03472; h2_rmse 0.04795; se_over_sd 0.8845; coverage95 0.75; complete True |
| 08_greml | test | ours.t8 | yes | 40.81 | 321.55 | 1449.5 | 6.25 | 0.55 | h2_bias 0.03472; h2_rmse 0.04795; se_over_sd 0.8845; coverage95 0.75; complete True |
| 08_greml | test | reference | reference | 254.91 | 252.21 | 794.9 |  |  | h2_bias 0.03419; h2_rmse 0.04733; se_over_sd 0.9068; coverage95 0.75; complete True |
| 08_greml | multi | ours.t1 | yes | 55.14 | 40.47 | 299.0 | 15.51 | 0.92 | h2_bias 0.01065; h2_rmse 0.09823; se_over_sd 0.869; coverage95 0.95; complete True; rg_bias 0.05935; rg_rmse 0.2241; rg_coverage95 0.9608 |
| 08_greml | multi | ours.t8 | yes | 38.4 | 296.52 | 355.8 | 22.28 | 0.78 | h2_bias 0.01065; h2_rmse 0.09823; se_over_sd 0.869; coverage95 0.95; complete True; rg_bias 0.05935; rg_rmse 0.2241; rg_coverage95 0.9608 |
| 08_greml | multi | reference | reference | 855.36 | 835.88 | 276.0 |  |  | h2_bias 0.01331; h2_rmse 0.09799; se_over_sd 0.8872; coverage95 0.95; complete True; rg_bias 0.06896; rg_rmse 0.2359; rg_coverage95 0.9608 |
| 08_greml | survival_cohort | ours.t1 | n/a | 39.0 | 37.53 | 183.9 | 18.5 | 3.56 | relative_bias_cohort 0.4216; rmse_cohort 0.4608; coverage95 1; complete True |
| 08_greml | survival_cohort | ours.t8 | n/a | 30.35 | 71.71 | 258.0 | 23.78 | 2.53 | relative_bias_cohort 0.4216; rmse_cohort 0.4608; coverage95 1; complete True |
| 08_greml | survival_cohort | reference | reference | 721.66 | 719.04 | 654.0 |  |  | relative_bias_cohort -0.6086; rmse_cohort 0.4177; complete True |
| 08_greml | survival_dev | ours.t1 | n/a | 56.96 | 55.88 | 181.2 | 27.33 | 3.45 | relative_bias_nm10 0.0503; relative_bias_nm0.1 0.1578; rmse_nm10 0.0698; rmse_nm0.1 0.4969; coverage95 1; complete True |
| 08_greml | survival_dev | ours.t8 | n/a | 47.76 | 104.19 | 246.2 | 32.6 | 2.54 | relative_bias_nm10 0.0503; relative_bias_nm0.1 0.1578; rmse_nm10 0.0698; rmse_nm0.1 0.4969; coverage95 1; complete True |
| 08_greml | survival_dev | reference | reference | 1556.8 | 1551.17 | 625.6 |  |  | relative_bias_nm10 0.0079; relative_bias_nm0.1 -0.6509; rmse_nm10 0.0415; rmse_nm0.1 0.5213; complete True |
| 08_greml | survival_test | ours.t1 | n/a | 15.01 | 14.83 | 176.4 | 24.79 | 3.73 | relative_bias_nm1 0.1451; rmse_nm1 0.095; coverage95 1; complete True |
| 08_greml | survival_test | ours.t8 | n/a | 11.89 | 31.39 | 246.7 | 31.3 | 2.67 | relative_bias_nm1 0.1451; rmse_nm1 0.095; coverage95 1; complete True |
| 08_greml | survival_test | reference | reference | 372.17 | 370.74 | 658.0 |  |  | relative_bias_nm1 -0.0641; rmse_nm1 0.0515; complete True |
| 09_susie | dev | ours.t1 | yes | 6.29 | 5.64 | 145.9 | 33.93 | 22.25 | cs_coverage 0.939; cs_power 0.896; pip50_power 0.237; cs_mean_size 39.94; pip_calibration_error 0.0245; pip90_false_discoveries 0.0303 |
| 09_susie | dev | ours.t8 | yes | 5.13 | 19.31 | 155.3 | 41.6 | 20.9 | cs_coverage 0.939; cs_power 0.896; pip50_power 0.237; cs_mean_size 39.94; pip_calibration_error 0.0245; pip90_false_discoveries 0.0303 |
| 09_susie | dev | reference | reference | 213.39 | 198.88 | 3246.4 |  |  | cs_coverage 0.939; cs_power 0.896; pip50_power 0.237; cs_mean_size 39.94; pip_calibration_error 0.0245; pip90_false_discoveries 0.0303 |
| 09_susie | test | ours.t1 | yes | 20.55 | 19.52 | 260.4 | 23.25 | 12.05 | cs_coverage 0.8806; cs_power 0.8618; pip50_power 0.3527; cs_mean_size 14.29; pip_calibration_error 0.0634; pip90_false_discoveries 0.1364 |
| 09_susie | test | ours.t8 | yes | 12.15 | 53.57 | 267.8 | 39.33 | 11.72 | cs_coverage 0.8806; cs_power 0.8618; pip50_power 0.3527; cs_mean_size 14.29; pip_calibration_error 0.0634; pip90_false_discoveries 0.1364 |
| 09_susie | test | reference | reference | 477.81 | 460.64 | 3138.0 |  |  | cs_coverage 0.8806; cs_power 0.8618; pip50_power 0.3527; cs_mean_size 14.29; pip_calibration_error 0.0634; pip90_false_discoveries 0.1364 |
| 09_susie | multi | ours.t1 | yes | 31.44 | 30.67 | 520.9 | 32.29 | 5.92 | cs_coverage 0.9452; cs_power 0.9016; pip50_power 0.4164; cs_mean_size 15; pip_calibration_error 0.0259; pip90_false_discoveries 0.0259 |
| 09_susie | multi | ours.t8 | yes | 15.93 | 45.85 | 517.8 | 63.72 | 5.96 | cs_coverage 0.9452; cs_power 0.9016; pip50_power 0.4164; cs_mean_size 15; pip_calibration_error 0.0259; pip90_false_discoveries 0.0259 |
| 09_susie | multi | reference | reference | 1015.13 | 997.39 | 3085.5 |  |  | cs_coverage 0.9461; cs_power 0.9024; pip50_power 0.4164; cs_mean_size 15; pip_calibration_error 0.0259; pip90_false_discoveries 0.0259 |
| 10_coloc | dev | ours.t1 | yes | 5.31 | 4.72 | 138.4 | 47.09 | 24.08 | abf_shared_called_H4 0.3297; abf_distinct_called_H3 0.9663; abf_not_shared_called_H4 0.0041; susie_shared_called_H4 0.8571; susie_distinct_called_H3 0.9551; susie_not_shared_called_H4 0.0286 |
| 10_coloc | dev | ours.t8 | yes | 3.91 | 17.95 | 151.8 | 63.95 | 21.96 | abf_shared_called_H4 0.3297; abf_distinct_called_H3 0.9663; abf_not_shared_called_H4 0.0041; susie_shared_called_H4 0.8571; susie_distinct_called_H3 0.9551; susie_not_shared_called_H4 0.0286 |
| 10_coloc | dev | reference | reference | 250.05 | 241.44 | 3333.0 |  |  | abf_shared_called_H4 0.3297; abf_distinct_called_H3 0.9663; abf_not_shared_called_H4 0.0041; susie_shared_called_H4 0.8571; susie_distinct_called_H3 0.9551; susie_not_shared_called_H4 0.0286 |
| 10_coloc | test | ours.t1 | yes | 18.64 | 17.95 | 259.4 | 25.64 | 13.64 | abf_shared_called_H4 0.2282; abf_distinct_called_H3 0.9062; abf_not_shared_called_H4 0.0033; susie_shared_called_H4 0.7718; susie_distinct_called_H3 0.9018; susie_not_shared_called_H4 0.0234 |
| 10_coloc | test | ours.t8 | yes | 9.72 | 52.97 | 266.1 | 49.17 | 13.3 | abf_shared_called_H4 0.2282; abf_distinct_called_H3 0.9062; abf_not_shared_called_H4 0.0033; susie_shared_called_H4 0.7718; susie_distinct_called_H3 0.9018; susie_not_shared_called_H4 0.0234 |
| 10_coloc | test | reference | reference | 477.91 | 467.59 | 3539.1 |  |  | abf_shared_called_H4 0.2282; abf_distinct_called_H3 0.9062; abf_not_shared_called_H4 0.0033; susie_shared_called_H4 0.7718; susie_distinct_called_H3 0.9018; susie_not_shared_called_H4 0.0234 |
| 10_coloc | multi | ours.t1 | yes | 15.39 | 14.74 | 440.2 | 61.93 | 9.93 | abf_shared_called_H4 0.2902; abf_distinct_called_H3 0.95; abf_not_shared_called_H4 0.0022; susie_shared_called_H4 0.9012; susie_distinct_called_H3 0.9459; susie_not_shared_called_H4 0.0074 |
| 10_coloc | multi | ours.t8 | yes | 8.38 | 24.56 | 448.8 | 113.74 | 9.74 | abf_shared_called_H4 0.2902; abf_distinct_called_H3 0.95; abf_not_shared_called_H4 0.0022; susie_shared_called_H4 0.9012; susie_distinct_called_H3 0.9459; susie_not_shared_called_H4 0.0074 |
| 10_coloc | multi | reference | reference | 953.1 | 941.36 | 4372.3 |  |  | abf_shared_called_H4 0.2902; abf_distinct_called_H3 0.95; abf_not_shared_called_H4 0.0022; susie_shared_called_H4 0.9012; susie_distinct_called_H3 0.9459; susie_not_shared_called_H4 0.0074 |
| 11_prscs | dev | ours.t1 | yes | 81.45 | 78.62 | 167.5 | 5.69 | 1.52 | r2_relative_mean 0.5767; r2_mean 0.006934 |
| 11_prscs | dev | ours.t8 | yes | 14.09 | 81.97 | 225.9 | 32.87 | 1.12 | r2_relative_mean 0.5767; r2_mean 0.006934 |
| 11_prscs | dev | reference | reference | 463.15 | 459.31 | 253.9 |  |  | r2_relative_mean 0.5767; r2_mean 0.006934 |
| 11_prscs | test | ours.t1 | yes | 96.68 | 96.17 | 189.9 | 5.85 | 1.21 | r2_relative_mean 0.5708; r2_mean 0.008159 |
| 11_prscs | test | ours.t8 | yes | 17.24 | 100.38 | 258.9 | 32.81 | 0.89 | r2_relative_mean 0.5708; r2_mean 0.008159 |
| 11_prscs | test | reference | reference | 565.66 | 562.97 | 229.8 |  |  | r2_relative_mean 0.5708; r2_mean 0.008159 |
| 11_prscs | multi | ours.t1 | yes | 190.38 | 189.33 | 211.0 | 5.99 | 1.21 | r2_relative_mean 0.5789; r2_mean 0.007462 |
| 11_prscs | multi | ours.t8 | yes | 30.08 | 197.07 | 303.0 | 37.89 | 0.84 | r2_relative_mean 0.5789; r2_mean 0.007462 |
| 11_prscs | multi | reference | reference | 1139.84 | 1134.57 | 254.7 |  |  | r2_relative_mean 0.5789; r2_mean 0.007462 |
| 12_impute | dev | ours.t1 | NO (0 of 5 checks) | 16.64 | 15.87 | 250.5 | 25.71 | 7.63 | coverage 0.7364; correlation 0.9526; rmse 0.4741; slope 1.008; r2_calibration_error 0.0511; complete True |
| 12_impute | dev | ours.t8 | NO (0 of 5 checks) | 8.95 | 16.79 | 188.3 | 47.81 | 10.15 | coverage 0.7364; correlation 0.9526; rmse 0.4741; slope 1.008; r2_calibration_error 0.0511; complete True |
| 12_impute | dev | reference | reference | 427.89 | 421.74 | 1910.7 |  |  | coverage 0.1776; correlation 0.9684; rmse 0.4492; slope 0.9491; r2_calibration_error 0.0561; complete True |
| 12_impute | test | ours.t1 | NO (0 of 3 checks) | 47.81 | 47.12 | 497.0 | 33.9 | 6.56 | coverage 0.7905; correlation 0.9376; rmse 0.4413; slope 1.009; r2_calibration_error 0.0277; complete True |
| 12_impute | test | ours.t8 | NO (0 of 3 checks) | 25.24 | 50.83 | 422.4 | 64.2 | 7.72 | coverage 0.7905; correlation 0.9376; rmse 0.4413; slope 1.009; r2_calibration_error 0.0277; complete True |
| 12_impute | test | reference | reference | 1620.52 | 1599.42 | 3262.4 |  |  | coverage 0.1782; correlation 0.9673; rmse 0.3489; slope 0.9557; r2_calibration_error 0.0576; complete True |
| 12_impute | multi | ours.t1 | NO (0 of 16 checks) | 45.14 | 42.73 | 356.2 | 28.11 | 5.36 | coverage 0.7256; correlation 0.9534; rmse 0.4679; slope 1.018; r2_calibration_error 0.0503; complete True |
| 12_impute | multi | ours.t8 | NO (0 of 16 checks) | 26.15 | 44.4 | 323.7 | 48.52 | 5.9 | coverage 0.7256; correlation 0.9534; rmse 0.4679; slope 1.018; r2_calibration_error 0.0503; complete True |
| 12_impute | multi | reference | reference | 1268.92 | 1259.71 | 1910.6 |  |  | coverage 0.1693; correlation 0.9717; rmse 0.4107; slope 0.983; r2_calibration_error 0.0515; complete True |
| 13_smr | dev | ours.t1 | yes | 10.87 | 9.98 | 379.7 | 6.56 | 1.16 | power_causal 0.6034; heidi_reject_causal 0.0175; heidi_reject_linkage 0.3111; smr_fpr_null_at_0_05 0.0556; called_causal 0.5862; called_linkage 0.3261; called_null 0; traits 6; complete True |
| 13_smr | dev | ours.t8 | yes | 5.62 | 14.14 | 354.8 | 12.69 | 1.24 | power_causal 0.6034; heidi_reject_causal 0.0175; heidi_reject_linkage 0.3111; smr_fpr_null_at_0_05 0.0556; called_causal 0.5862; called_linkage 0.3261; called_null 0; traits 6; complete True |
| 13_smr | dev | reference | reference | 71.31 | 68.91 | 441.0 |  |  | power_causal 0.6034; heidi_reject_causal 0.0175; heidi_reject_linkage 0.3111; smr_fpr_null_at_0_05 0.0556; called_causal 0.5862; called_linkage 0.3261; called_null 0; traits 6; complete True |
| 13_smr | test | ours.t1 | yes | 17.96 | 17.13 | 630.9 | 6.23 | 1.4 | power_causal 0.7742; heidi_reject_causal 0.0556; heidi_reject_linkage 0.3373; smr_fpr_null_at_0_05 0.0421; called_causal 0.7204; called_linkage 0.2471; called_null 0; traits 6; complete True |
| 13_smr | test | ours.t8 | yes | 10.76 | 25.52 | 649.7 | 10.4 | 1.36 | power_causal 0.7742; heidi_reject_causal 0.0556; heidi_reject_linkage 0.3373; smr_fpr_null_at_0_05 0.0421; called_causal 0.7204; called_linkage 0.2471; called_null 0; traits 6; complete True |
| 13_smr | test | reference | reference | 111.89 | 108.89 | 885.8 |  |  | power_causal 0.7742; heidi_reject_causal 0.0556; heidi_reject_linkage 0.3373; smr_fpr_null_at_0_05 0.0421; called_causal 0.7204; called_linkage 0.2471; called_null 0; traits 6; complete True |
| 13_smr | multi | ours.t1 | yes | 12.96 | 11.57 | 372.2 | 13.91 | 0.67 | power_causal 0.7568; heidi_reject_causal 0.0272; heidi_reject_linkage 0.3385; smr_fpr_null_at_0_05 0.0407; called_causal 0.7297; called_linkage 0.3435; called_null 0; traits 30; complete True |
| 13_smr | multi | ours.t8 | yes | 4.57 | 18.95 | 423.1 | 39.45 | 0.59 | power_causal 0.7568; heidi_reject_causal 0.0272; heidi_reject_linkage 0.3385; smr_fpr_null_at_0_05 0.0407; called_causal 0.7297; called_linkage 0.3435; called_null 0; traits 30; complete True |
| 13_smr | multi | reference | reference | 180.27 | 176.25 | 247.6 |  |  | power_causal 0.7568; heidi_reject_causal 0.0272; heidi_reject_linkage 0.3385; smr_fpr_null_at_0_05 0.0407; called_causal 0.7297; called_linkage 0.3435; called_null 0; traits 30; complete True |
| 14_magma | dev | ours.t1 | yes | 82.57 | 81.49 | 618.2 | 6.8 | 0.28 | complete True; gene_fpr_0.05 0.05; gene_fpr_0.001 0.00054; gene_power_bonferroni 0.2708; set_fpr_0.05 0.055; set_power_0.01 0.3333 |
| 14_magma | dev | ours.t8 | yes | 36.72 | 114.17 | 614.4 | 15.29 | 0.28 | complete True; gene_fpr_0.05 0.05; gene_fpr_0.001 0.00054; gene_power_bonferroni 0.2708; set_fpr_0.05 0.055; set_power_0.01 0.3333 |
| 14_magma | dev | reference | reference | 561.34 | 558.52 | 174.5 |  |  | complete True; gene_fpr_0.05 0.05; gene_fpr_0.001 0.00054; gene_power_bonferroni 0.2708; set_fpr_0.05 0.055; set_power_0.01 0.3333 |
| 14_magma | test | ours.t1 | yes | 31.53 | 30.74 | 401.4 | 6.79 | 0.56 | complete True; gene_fpr_0.05 0.0506; gene_fpr_0.001 0.00036; gene_power_bonferroni 0.2368; set_fpr_0.05 0.0567; set_power_0.01 0.5 |
| 14_magma | test | ours.t8 | yes | 15.62 | 47.23 | 357.6 | 13.7 | 0.63 | complete True; gene_fpr_0.05 0.0506; gene_fpr_0.001 0.00036; gene_power_bonferroni 0.2368; set_fpr_0.05 0.0567; set_power_0.01 0.5 |
| 14_magma | test | reference | reference | 213.99 | 211.85 | 223.6 |  |  | complete True; gene_fpr_0.05 0.0506; gene_fpr_0.001 0.00036; gene_power_bonferroni 0.2368; set_fpr_0.05 0.0567; set_power_0.01 0.5 |
| 14_magma | multi | ours.t1 | yes | 47.85 | 45.11 | 259.1 | 15.73 | 0.5 | complete True; gene_fpr_0.05 0.0535; gene_fpr_0.001 0.00094; gene_power_bonferroni 0.4135; set_fpr_0.05 0.0454; set_power_0.01 0.4375 |
| 14_magma | multi | ours.t8 | yes | 19.34 | 58.18 | 258.0 | 38.91 | 0.5 | complete True; gene_fpr_0.05 0.0535; gene_fpr_0.001 0.00094; gene_power_bonferroni 0.4135; set_fpr_0.05 0.0454; set_power_0.01 0.4375 |
| 14_magma | multi | reference | reference | 752.53 | 745.06 | 130.1 |  |  | complete True; gene_fpr_0.05 0.0535; gene_fpr_0.001 0.00094; gene_power_bonferroni 0.4135; set_fpr_0.05 0.0456; set_power_0.01 0.4375 |
| 15_pops | dev | ours.t1 | yes | 46.29 | 40.98 | 1508.6 | 21.75 | 4.95 | loco_corr 0.7157; fit_corr_in_sample 0.7312; causal_selected 0.68; noncausal_selected 0.2802; feature_auc 0.7702; complete True |
| 15_pops | dev | ours.t8 | yes | 19.5 | 49.03 | 1701.2 | 51.64 | 4.39 | loco_corr 0.7157; fit_corr_in_sample 0.7312; causal_selected 0.68; noncausal_selected 0.2802; feature_auc 0.7702; complete True |
| 15_pops | dev | reference | reference | 1006.95 | 996.66 | 7468.9 |  |  | loco_corr 0.7157; fit_corr_in_sample 0.7312; causal_selected 0.68; noncausal_selected 0.2802; feature_auc 0.7702; complete True |
| 15_pops | test | ours.t1 | yes | 36.0 | 31.28 | 1373.2 | 21.96 | 5.4 | loco_corr 0.6949; fit_corr_in_sample 0.7284; causal_selected 0.6975; noncausal_selected 0.237; feature_auc 0.7852; complete True |
| 15_pops | test | ours.t8 | yes | 18.1 | 37.34 | 1708.1 | 43.67 | 4.34 | loco_corr 0.6949; fit_corr_in_sample 0.7284; causal_selected 0.6975; noncausal_selected 0.237; feature_auc 0.7852; complete True |
| 15_pops | test | reference | reference | 790.41 | 781.91 | 7412.5 |  |  | loco_corr 0.6949; fit_corr_in_sample 0.7284; causal_selected 0.6975; noncausal_selected 0.237; feature_auc 0.7852; complete True |
| 15_pops | multi | ours.t1 | yes | 59.16 | 56.79 | 2156.6 | 16.61 | 3.45 | fit_corr_in_sample 0.6915; causal_selected 0.5381; noncausal_selected 0.1945; feature_auc 0.7371; complete True |
| 15_pops | multi | ours.t8 | yes | 20.4 | 76.5 | 1953.0 | 48.16 | 3.81 | loco_corr_all_chromosomes 0.6536; fit_corr_in_sample 0.6915; causal_selected 0.5381; noncausal_selected 0.1945; feature_auc 0.7371; complete True |
| 15_pops | multi | reference | reference | 982.55 | 974.57 | 7448.5 |  |  | fit_corr_in_sample 0.6915; causal_selected 0.5381; noncausal_selected 0.1945; feature_auc 0.7371; complete True |
| 15_pops | dev_loco22 | ours.t1 | yes | 50.34 | 46.08 | 1153.2 | 26.67 | 6.36 | complete False |
| 15_pops | dev_loco22 | ours.t8 | yes | 21.1 | 55.35 | 1254.1 | 63.63 | 5.85 | complete False |
| 15_pops | dev_loco22 | reference | reference | 1342.54 | 1329.94 | 7336.0 |  |  | complete False |
