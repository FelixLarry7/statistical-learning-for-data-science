d <- read.csv("village_features.csv")
y <- d$log_consumption - mean(d$log_consumption)
X <- as.matrix(d[, -(1:2)]); n <- nrow(X); p <- ncol(X); omega <- 0.1
A <- crossprod(X); b <- crossprod(X, y)
sigma <- exp(seq(log(0.1), log(1), length.out = 2000))
at <- lapply(sigma, function(s) {             # beta given sigma is normal
  P <- A / s^2 + diag(p) / omega^2
  V <- solve(P); m <- drop(V %*% b) / s^2
  logw <- -(n - 1) * log(s) - determinant(P)$modulus / 2 -
    (sum(y^2) / s^2 - sum(b * m) / s^2) / 2   # log posterior of log sigma
  list(m = m, v = diag(V), logw = logw)
})
w <- sapply(at, `[[`, "logw"); w <- exp(w - max(w)); w <- w / sum(w)
m <- sapply(at, `[[`, "m"); v <- sapply(at, `[[`, "v")
mean <- drop(m %*% w)
sd <- sqrt(drop((v + (m - mean)^2) %*% w))
quantile_of <- function(j, u) uniroot(function(x)
  sum(w * pnorm(x, m[j, ], sqrt(v[j, ]))) - u, c(-1, 1), tol = 1e-8)$root
limits <- t(sapply(1:p, function(j)
  c(low = quantile_of(j, 0.025), high = quantile_of(j, 0.975))))
print(round(cbind(mean, sd, limits), 3))
cat("sigma", round(sum(w * sigma), 3), "\n")
