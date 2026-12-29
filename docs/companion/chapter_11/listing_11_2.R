library(glmnet)
set.seed(1111)
right <- function(n, r, p = 20, reps = 500) {
  lambda <- 1.5 * sqrt(2 * log(p) / n)
  mean(replicate(reps, {
    X <- matrix(rnorm(n * p), n)
    X[, 3] <- r * X[, 1] + r * X[, 2] + sqrt(1 - 2 * r^2) * X[, 3]
    y <- X[, 1] + X[, 2] + rnorm(n)              # predictor 3 is null
    fit <- glmnet(X, y, lambda = lambda, standardize = FALSE,
                  intercept = FALSE)
    identical(unname(which(coef(fit)[-1] != 0)), 1:2)
  }))
}
for (r in c(0.4, 0.6))
  cat("r =", r, " irrepresentable value", 2 * r, " exact selection:",
      sapply(c(100, 400, 1600), right, r = r), "\n")
