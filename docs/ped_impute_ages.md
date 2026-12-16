# pedImpute: user age values and known participation (birth-year model)

pedImpute weighs relationship types by the gap between two people's birth years
(`falconer/ped_impute/ages.py`). Its parameters are the parents' mean ages at the couple's
center (`mean_mother`, `mean_father`), the spread of a parent's age there (`sd_interval`) and the
spread of the children around it (`sd_spacing`). By default the EM learns them from confident
parent-offspring and full-sibling pairs (`learn._update_ages`), conditioning on a flat window of
the sample's birth years.

## Why the flat window is not enough for a recruited cohort

When eligibility is on age at a visit and participation changes with that age, the sampled
relatives of a person are not a flat slice of birth years. In UK Biobank, participants were 40-69
on their visit date (2006-2010), and participation was about 3% at 40-44 and 9% at 60 and over
(Fry et al. 2017). Parent-offspring gaps above about 29 years are then almost never observed, and
the young cohorts are thin. Learned on such pairs, the parents' ages collapse (mother 24.9,
father 26.6, `sd_interval` about 0.5 years on all KING PO/FS pairs).

## What the code now takes

* **User age values.** `params={'ages': {'mean_mother': ..., 'mean_father': ...,
  'sd_interval': ...}}` holds those values fixed (provenance 'user'); whatever is not set is
  still learned (for UK Biobank, only `sd_spacing`, from full siblings).
* **Known participation** (`ages.Participation`): relative participation by band of age at the
  visit, zero outside the bands, passed as `params={'recruitment': {'age_edges': [...],
  'weights': [...], 'source': '...'}}`, together with an optional `visit_year` column in the
  individuals table (the visit date in years). Where age parameters are learned, the density of
  the conditioned relative's birth year is then proportional to $g_R(b_j - b_i)\, w(v_j - b_j)$,
  normalized by $\int g_R(b - b_i)\, w(v_j - b)\, db$ (`Ages.log_window_mass`, band by band),
  with $v_j$ that relative's own visit. Rows without a visit year keep the flat window. The
  participation is an input, not fitted.
* **Standard errors** of every learned age value (`SampleParams.ages_se`), from a numerical
  Hessian of the penalized likelihood at the optimum.
* The learned sample parameters report the participation used (`SampleParams.recruitment`).

The participation factor cancels between types for posteriors when both birth years are known
(layers 1 and 3 are unchanged); it enters only where age parameters are learned.

## UK Biobank values (h2est, D-0193)

h2est's `scripts/05_intermediates/pedImpute/10_ukb_age_model.py` derives them: the mother's mean
age and total SD at a live birth from ONS births by age of mother (summary tables 2022, Table 2,
1938-1972), pooled with the participants' birth-year counts as weights; the father's mean as the
mother's plus the 1964-1970 father-mother difference of ONS's standardized mean ages (3.0 years);
the participation bands from Fry et al. 2017; `sd_spacing` learned from KING full siblings with
that participation; `sd_interval` as the square root of the total variance less
`sd_spacing`$^2$. Its output (`user_params`) is what h2est passes to pedImpute.
