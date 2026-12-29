d <- read.csv("ghana_linear.csv")
d$x <- log2(d$consumption / 43)
fit <- glm(security ~ x + business + loan, data = d)   # normal family
X <- model.matrix(fit)
e <- residuals(fit, type = "response")
A <- solve(crossprod(X))
hc0 <- A %*% crossprod(X * e) %*% A
S <- rowsum(X * e, d$village)
n <- nrow(X); p <- ncol(X); J <- nrow(S)
cl <- A %*% crossprod(S) %*% A * J / (J - 1) * (n - 1) / (n - p)
print(round(cbind(b = coef(fit), classical = sqrt(diag(vcov(fit))),
                  HC0 = sqrt(diag(hc0)), village = sqrt(diag(cl))), 4))

mean_fit <- glm(consumption ~ business + loan, data = d,
                family = quasipoisson(link = "log"))
log_fit <- lm(log(consumption) ~ business + loan, data = d)
cat("mean", round(mean(d$consumption), 2),
    " log link", round(mean(fitted(mean_fit)), 2),
    " exp of log fit", round(mean(exp(fitted(log_fit))), 2), "\n")
