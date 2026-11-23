# LD matrices of a simulated locus (sim/simulate_loci.R): in-sample R and the
# half-panel "external reference" R_ref.
locus_ld <- function(d, ref = FALSE) {
  cr <- function(X) {
    n <- nrow(X)
    cm <- colMeans(X)
    css <- colSums(X^2) - n * cm^2
    s <- 1 / sqrt(css); s[css <= 0] <- 0
    Xs <- (X - rep(cm, each = n)) * rep(s, each = n)
    R <- crossprod(Xs)
    diag(R) <- 1
    dimnames(R) <- list(colnames(X), colnames(X))
    R
  }
  d$R <- cr(d$X)
  if (ref) d$R_ref <- cr(d$X[d$half, ])
  d
}
