d <- read.csv("ghana_hunger.csv")
d$x <- log2(d$consumption / 43)
fit <- glm(hungry ~ x, family = binomial, data = d)
print(round(coef(summary(fit))[, 1:2], 4))
cat("log-likelihood", round(as.numeric(logLik(fit)), 3), "\n")
print(round(confint(fit)["x", ], 4))       # profile likelihood
