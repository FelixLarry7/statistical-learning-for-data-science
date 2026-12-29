library(selectiveInference)
v <- read.csv("ghana_villages.csv", check.names = FALSE)
y <- v$log_consumption - mean(v$log_consumption)
X <- scale(as.matrix(v[, -(1:2)])) * sqrt(154 / 153)
n <- 154; p <- 240; sigma <- 0.27                   # fixed beforehand
lambda <- 0.8 * sigma * sqrt(2 * log(p) / n)
b <- coef(glmnet::glmnet(X, y, lambda = lambda, standardize = FALSE,
      intercept = FALSE, control = list(thresh = 1e-20)))[-1]
S <- which(b != 0)
G <- solve(crossprod(X[, S])); e <- G %*% crossprod(X[, S], y)
half <- qnorm(0.975) * sigma * sqrt(diag(G))
ci <- fixedLassoInf(X, y, b, lambda * n, sigma = sigma,
                    intercept = FALSE, alpha = 0.05)$ci
print(round(cbind(estimate = e[, 1], lower = e[, 1] - half,
                  upper = e[, 1] + half, cond = ci), 2))
