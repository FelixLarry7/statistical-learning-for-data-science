# Checks the compiled solver and the conditional limits against glmnet and selectiveInference.
# Run: Rscript verify_solver.R EXPORT_DIR OUT_DIR      (export written by export_for_R.py)
.libPaths(c(Sys.getenv("MSP_RLIB"), .libPaths())); suppressPackageStartupMessages({library(glmnet); library(selectiveInference)})
a <- commandArgs(TRUE); E <- a[1]; O <- a[2]; m <- read.csv(file.path(E, "meta.csv")); cond <- read.csv(file.path(E, "cond.csv"))
rd <- function(f, k) readBin(file.path(E, f), "double", k)
gfit <- function(X, y, lam, a) as.numeric(coef(glmnet(X, y, alpha = a, lambda = lam*c(8, 4, 2, 1), standardize = FALSE, intercept = FALSE, control = list(thresh = 1e-22, maxit = 1e8)), s = lam))[-1]
res <- do.call(rbind, lapply(seq_len(nrow(m)), function(i) { n <- m$n[i]; p <- m$p[i]; lam <- m$lam[i]
  X <- matrix(rd(paste0("X", m$c[i], ".bin"), n*p), n, p); y <- rd(paste0("y", m$c[i], ".bin"), n); b <- matrix(rd(paste0("b", m$c[i], ".bin"), 3*p), p, 3)
  rms <- sqrt(mean(y^2)); sd0 <- sqrt(mean((y - mean(y))^2)); lg <- .5*lam + .5*lam*rms; g <- function(u, k) max(abs(u - b[, k]))
  data.frame(setting = m$c[i], n, p, lasso = g(gfit(X, y, lam, 1), 1), ridge_unmatched = g(gfit(X, y, .5, 0), 3), ridge_sd_scale = g(gfit(X, y, .5*sd0, 0), 3), ridge_rms_scale = g(gfit(X, y, .5*rms, 0), 3),
    enet_unmatched = g(gfit(X, y, lam, .5), 2), enet_matched = g(gfit(X, y, lg, .5*lam/lg), 2)) }))
write.csv(res, file.path(O, "R_solver_check.csv"), row.names = FALSE); print(apply(res[, -(1:3)], 2, max))
out <- do.call(rbind, lapply(m$c[m$p <= 200], function(cc) { i <- which(m$c == cc); q <- cond[cond$c == cc, ]; if (!nrow(q)) return(NULL); n <- m$n[i]; p <- m$p[i]
  X <- matrix(rd(paste0("X", cc, ".bin"), n*p), n, p); y <- rd(paste0("y", cc, ".bin"), n); b <- rd(paste0("b", cc, ".bin"), 3*p)[1:p]
  f <- suppressWarnings(fixedLassoInf(X, y, b, m$lam[i]*n, intercept = FALSE, sigma = 1, alpha = .05)); o <- match(q$var, f$vars)
  cbind(q, sign = sign(b[q$var]), R_lo = f$ci[o, 1], R_hi = f$ci[o, 2], R_vlo = f$vlo[o], R_vup = f$vup[o]) }))
write.csv(out, file.path(O, "R_conditional_check.csv"), row.names = FALSE); cat(nrow(out), "intervals\n")
