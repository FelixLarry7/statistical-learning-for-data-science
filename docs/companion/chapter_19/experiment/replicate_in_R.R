# Independent replication of settings 1 and 6 in base R: own data, own random numbers, own code. Usage: Rscript replicate_in_R.R REPS OUT.csv
a <- commandArgs(TRUE); if (!length(a)) a <- c("1000", "pilotB/R_replication.csv"); B <- as.integer(a[1]); n <- 500; ks <- c(2, 15, 50); set.seed(19002026)
nn <- function(D2, use, T) { D2[, !use] <- Inf; o <- apply(D2, 1, function(d) order(d)[1:50]); lapply(ks, function(k) vapply(1:ncol(T), function(j) colMeans(matrix(T[o[1:k, ], j], k)), numeric(n))) }
fit <- function(D2, use, T, fold) { if (!is.null(fold)) D2[outer(fold, fold, "==")] <- Inf; nn(D2, use, T) }
one <- function() { out <- NULL
  X <- matrix(runif(3 * n), n); D2 <- as.matrix(dist(X))^2; diag(D2) <- -1; fold <- sample(rep(1:5, length.out = n))
  D <- sin(pi * X[, 1]) + X[, 2] + rnorm(n); Y <- .5 * D + cos(pi * X[, 1]) + X[, 2]^2 + X[, 3] + rnorm(n)
  for (cf in 0:1) { h <- fit(D2, rep(TRUE, n), cbind(Y, D), if (cf) fold); for (i in 1:3) { u <- Y - h[[i]][, 1]; v <- D - h[[i]][, 2]; t <- sum(u * v) / sum(v^2); s <- sqrt(mean(v^2 * (u - t * v)^2) / n) / mean(v^2); out <- rbind(out, c(1, ks[i], cf, t, s, abs(t - .5) <= qnorm(.975) * s)) } }
  m <- plogis(1.5 * (X[, 1] - .5) + X[, 2] - .5); D <- as.numeric(runif(n) < m); Y <- 2 * X[, 1] + X[, 2]^2 + D * (1 + X[, 3]) + rnorm(n)
  for (cf in 0:1) { f <- if (cf) fold; p <- fit(D2, rep(TRUE, n), cbind(D), f); g1 <- fit(D2, D == 1, cbind(Y), f); g0 <- fit(D2, D == 0, cbind(Y), f)
    for (i in 1:3) { q <- pmin(pmax(p[[i]][, 1], .05), .95); a1 <- g1[[i]][, 1]; a0 <- g0[[i]][, 1]; s <- a1 - a0 + D * (Y - a1) / q - (1 - D) * (Y - a0) / (1 - q); t <- mean(s); e <- sqrt(mean((s - t)^2) / n); out <- rbind(out, c(6, ks[i], cf, t, e, abs(t - 1.5) <= qnorm(.975) * e)) } }
  out }
r <- do.call(rbind, lapply(seq_len(B), function(b) one())); colnames(r) <- c("setting", "neighbours", "crossfit", "estimate", "se", "covered"); r <- as.data.frame(r)
s <- aggregate(cbind(estimate, se, covered) ~ setting + neighbours + crossfit, r, mean); s$spread <- aggregate(estimate ~ setting + neighbours + crossfit, r, sd)$estimate; s$reps <- B; write.csv(s, a[2], row.names = FALSE); print(s)

