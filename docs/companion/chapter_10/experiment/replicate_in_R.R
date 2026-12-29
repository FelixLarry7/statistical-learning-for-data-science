# Separate replication of one setting in R alone: own generator, glmnet for the lasso, selectiveInference for the conditional intervals.
# Setting: n = 100, p = 50, s = 5, r = 0.5, evenly spread effects of 0.5, sigma = 1.   Run: Rscript replicate_in_R.R 1000 OUT.csv
.libPaths(c(Sys.getenv("MSP_RLIB"), .libPaths())); suppressPackageStartupMessages({library(glmnet); library(selectiveInference); library(parallel)})
a <- commandArgs(TRUE); B <- as.integer(a[1]); n <- 100; p <- 50; s <- 5; lam <- .8*sqrt(2*log(p)/n); z <- qnorm(.975)
beta <- numeric(p); beta[floor((0:(s-1) + .5)*p/s) + 1] <- .5; R <- chol(.5^abs(outer(1:p, 1:p, "-")))
las <- function(X, y, l) as.numeric(coef(glmnet(X, y, lambda = l*c(4, 2, 1), standardize = FALSE, intercept = FALSE, control = list(thresh = 1e-18)), s = l))[-1]
one <- function(r) { set.seed(5e6 + r); X <- matrix(rnorm(n*p), n) %*% R; mu <- drop(X %*% beta); y <- mu + rnorm(n); b <- las(X, y, lam); S <- which(b != 0); o <- NULL
  f3 <- function(X, y, mu, S) { G <- solve(crossprod(X[, S, drop = FALSE])); e <- drop(G %*% crossprod(X[, S, drop = FALSE], y)); t <- drop(G %*% crossprod(X[, S, drop = FALSE], mu)); h <- z*sqrt(diag(G)); list(ok = abs(e - t) <= h, t = t) }
  if (length(S)) { q <- f3(X, y, mu, S); o <- rbind(o, data.frame(rep = r, method = "ordinary", null = beta[S] == 0, ok = q$ok))
    g <- try(suppressWarnings(fixedLassoInf(X, y, b, lam*n, intercept = FALSE, sigma = 1, alpha = .05)), silent = TRUE)
    if (!inherits(g, "try-error")) { k <- match(g$vars, S); o <- rbind(o, data.frame(rep = r, method = "conditional", null = beta[g$vars] == 0, ok = g$ci[, 1] <= q$t[k] & q$t[k] <= g$ci[, 2])) } }
  i <- sample(n, n/2); S1 <- which(las(X[i, ], y[i], lam*sqrt(2)) != 0); if (length(S1)) { q <- f3(X[-i, ], y[-i], mu[-i], S1); o <- rbind(o, data.frame(rep = r, method = "split", null = beta[S1] == 0, ok = q$ok)) }; o }
d <- do.call(rbind, mclapply(seq_len(B), one, mc.cores = 2)); t <- do.call(rbind, by(d, d$method, function(u) { f <- function(v, g) { a <- tapply(v$ok, v$rep, sum); m <- tapply(v$ok, v$rep, length); c <- sum(a)/sum(m)
  data.frame(method = u$method[1], group = g, coverage = c, mcse = sqrt(sum((a - c*m)^2))/sum(m), intervals = nrow(v)) }; rbind(f(u, "all"), f(u[u$null, ], "null")) })); write.csv(t, a[2], row.names = FALSE); print(t)
