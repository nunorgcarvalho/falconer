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

## Right-skewed generation interval (D-0225)

Mothers' and fathers' ages at a birth are right-skewed: in England and Wales births of 1938-1972,
5% were to mothers under 20 but 15% to mothers 35 and over, about a mean of 28. A Gaussian with
that mean and SD puts too much mass on young parents.

**Glossary.**
$b_x$ is a person's birth year. A couple's *center* $c$ is the mean birth year of its children.
The *generation interval* $G = c - b_{\text{parent}}$ is a parent's age at the center, and the
*spacing* $S = b_{\text{child}} - c$. A parent's age at a birth is $A = G + S$. A *part* is one
normal component of the mixture for $G$; a *part bit* is the choice of part for one parent in
the joint form.

**Parameters.**

| name | meaning | default | UK Biobank (h2est) | pinned down by |
|---|---|---|---|---|
| `mean_mother`, `mean_father` ($\mu_s$) | mean of $G$ for a mother / father | 27.3, 30.8 | 28.34, 31.29 | ONS births by age of mother; father = mother + ONS father-mother gap (2.94) |
| `late_weight` ($w$) | probability of the late part | 0 (Gaussian) | 0.217 | ONS grouped counts |
| `late_shift` ($d$) | years between the parts | 0 | 9.25 | ONS grouped counts |
| `sd_interval` ($\sigma_G$) | SD within each part | 4.5 | 1.0 (held; see below) | floor |
| `sd_spacing` ($\sigma_S$) | SD of a child's birth around the center | 3.0 | 4.64 | KING full siblings with participation (D-0193) |

**Model.** With probability $1 - w$, $G \sim \mathcal N(\mu_s - w d, \sigma_G^2)$ (early part);
with probability $w$, $G \sim \mathcal N(\mu_s + (1 - w) d, \sigma_G^2)$ (late part). The mean is
$\mu_s$, the variance $\sigma_G^2 + w(1 - w) d^2$, and the skewness positive for $w < 1/2$. Each
parent factor of a pedigree draws its part independently (the father's parts are the mother's
shifted by the gap). $w = 0$ is the old Gaussian model, unchanged to the bit.

**Why this representation.** The parts share one SD and differ only in their means. In the pair
form, a path with $n$ interval steps then stays a finite normal mixture: the number of late parts
on each side is Binomial$(n, w)$. In the joint form (layer 3), choosing a part only moves one
factor's mean, exactly as a mirror image moves a parent's mean between the mother's and the
father's. So each surviving parent factor adds one *part bit* to the affine quadratic form
(`ages.joint_log_density` and `_ped_ages.c`), with log weight $\log(w / (1 - w))$ in the linear term
and $\log(1 - w)$ in the constant. The precision matrix and its Cholesky factor are shared by all
images and parts, so the density stays exact. Parts with different SDs would need one Cholesky
factor per assignment. The sum over part bits is exact up to `MAX_EXACT_PARTS = 8`, and the
mirror groups up to `MAX_EXACT_IMAGES = 4` as before. Beyond that, the PED-A4 bounded
approximation runs over all bits, with min(k, 4) + min(parts, 8) of them enumerated exactly. On
random pedigrees of 2-8 people, its error against 16 exact part bits was at most 0.0008 nats.

**How it is fit (h2est `10_ukb_age_model.py derive-skew`).** Take ONS Table 2 (live births by
age group of mother, 1938-1972), pool it with EUR participants' birth-year counts as weights, and
maximize the multinomial likelihood of $A = G + S$ over $(\mu_{\text{mother}}, d, w)$, with
$\sigma_S$ from the full siblings. SEs combine three parts: a jackknife over the 33 contributing
years, the propagation of $\sigma_S$'s SE, and the ONS sampling variance. The full covariance is
saved.

**The floor on `sd_interval`.** The likelihood is largest at $\sigma_G = 0$ (a two-point $G$). The
left side of the ONS distribution is steeper than the spacing kernel $\mathcal N(0, \sigma_S^2)$
alone allows, so the model leaves no room for any spread of $G$ within a part. The joint form
needs $\sigma_G > 0$, so it is held at 1 year. The fit barely depends on it: KL to the grouped
counts is 0.0069 at 0, 0.0080 at 1, and 0.0115 at 2, against the Gaussian's 0.0249.

**What it changes (UK Biobank, 6,003 KING parent-offspring pairs, with participation).**
Predicted vs observed in-sample parent-offspring gap, mean / SD in years:

| | mother | father |
|---|---|---|
| Gaussian (D-0193) | 21.81 / 3.72 | 23.14 / 3.56 |
| skewed | 22.13 / 3.45 | 23.67 / 3.20 |
| observed | 23.03 / 2.66 | 24.27 / 2.49 |

The skew closes part of the gap, but in-sample gaps stay narrower than the model predicts. Their
SD, 2.7 years, is even below $\sigma_S$. The half-sib vs avuncular crossing of the birth-year
term moves only from 16.4 to 16.5 years.
