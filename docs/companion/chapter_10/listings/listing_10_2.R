library(glmnet)

fit <- function(l, a) {
  g <- glmnet(X, y, alpha = a, lambda = l, standardize = FALSE,
              intercept = FALSE, control = list(thresh = 1e-20))
  as.numeric(coef(g))[-1]
}
lam <- 0.15; rho <- 0.50
sy <- sqrt(mean(y^2))            # use the SD if an intercept is fitted
total <- rho*lam + (1 - rho)*lam*sy

lasso <- fit(lam, 1)                     # same penalty
ridge <- fit(lam*sy, 0)                  # ridge part times sy
enet  <- fit(total, rho*lam/total)       # both parts matched
