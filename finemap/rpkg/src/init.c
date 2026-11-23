#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

SEXP fm_susie_ibss(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP fm_is_symmetric(SEXP);
SEXP fm_diag(SEXP);
SEXP fm_purity_sym(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP fm_read_bed(SEXP, SEXP, SEXP);
SEXP fm_pair_logsum(SEXP, SEXP, SEXP);
SEXP fm_bench_exp(SEXP);
SEXP fm_purity_screen_x(SEXP, SEXP, SEXP, SEXP);

static const R_CallMethodDef CallEntries[] = {
    {"fm_susie_ibss", (DL_FUNC)&fm_susie_ibss, 15},
    {"fm_is_symmetric", (DL_FUNC)&fm_is_symmetric, 1},
    {"fm_diag", (DL_FUNC)&fm_diag, 1},
    {"fm_purity_sym", (DL_FUNC)&fm_purity_sym, 5},
    {"fm_read_bed", (DL_FUNC)&fm_read_bed, 3},
    {"fm_pair_logsum", (DL_FUNC)&fm_pair_logsum, 3},
    {"fm_bench_exp", (DL_FUNC)&fm_bench_exp, 1},
    {"fm_purity_screen_x", (DL_FUNC)&fm_purity_screen_x, 4},
    {NULL, NULL, 0}
};

void R_init_falconer(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
