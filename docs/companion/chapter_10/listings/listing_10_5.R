library(selectiveInference)

b <- fit(lam, 1)                 # lasso from Listing 10.2
S <- which(b != 0); z <- qnorm(0.975); sigma <- 1

ordinary <- function(X, y, S) {  # least squares, sigma known
  G <- solve(crossprod(X[, S])); e <- G %*% crossprod(X[, S], y)
  cbind(lower = e - z*sigma*sqrt(diag(G)),
        upper = e + z*sigma*sqrt(diag(G)))
}
same <- ordinary(X, y, S)        # reuses the selection data

conditional <- fixedLassoInf(X, y, b, lam*nrow(X), sigma = sigma,
                             intercept = FALSE, alpha = 0.05)

y0 <- y[half]; X0 <- X[half, ]   # choose on one half
n0 <- length(y0); lam0 <- lam*sqrt(nrow(X)/n0)
g0 <- glmnet(X0, y0, lambda = lam0, standardize = FALSE,
             intercept = FALSE, control = list(thresh = 1e-20))
S0 <- which(as.numeric(coef(g0))[-1] != 0)
split <- ordinary(X[!half, ], y[!half], S0)   # infer on the other
