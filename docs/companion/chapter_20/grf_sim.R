suppressMessages(library(grf))
a <- commandArgs(TRUE); B <- as.integer(a[1]); th <- as.integer(a[2])
tau <- function(x) 1 / (1 + exp(-10 * (x - .5)))
out <- NULL
for (d in c(2, 10)) for (n in c(500, 1000, 2000, 4000)) {
  r <- NULL
  for (b in 1:B) {
    set.seed(200000 + 1000 * d + b)
    X <- matrix(runif(n * d), n); W <- rbinom(n, 1, .5); Y <- tau(X[, 1]) * W + X[, 1] + rnorm(n)
    X0 <- matrix(runif(200 * d), 200); t0 <- tau(X0[, 1])
    for (h in c(TRUE, FALSE)) {
      f <- causal_forest(X, Y, W, W.hat = .5, num.trees = 1000, honesty = h, seed = b, num.threads = th)
      p <- predict(f, X0, estimate.variance = TRUE); s <- sqrt(p$variance.estimates)
      r <- rbind(r, c(h, mean(abs(p$predictions - t0) < 1.96 * s), sqrt(mean((p$predictions - t0)^2)), mean(s),
                      mean(abs(p$predictions - t0)[abs(X0[,1]-.5) > .4] < 1.96 * s[abs(X0[,1]-.5) > .4])))
    }
  }
  for (h in 1:0) { q <- r[r[, 1] == h, ]; out <- rbind(out, c(d, n, h, colMeans(q[, -1]))); cat(d, n, h, round(colMeans(q[, -1]), 3), "\n") }
}
colnames(out) <- c("d", "n", "honest", "cover", "rmse", "se", "cover_edge"); write.csv(out, "../grf_sim.csv", row.names = FALSE)
