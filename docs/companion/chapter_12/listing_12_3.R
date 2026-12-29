library(hdi)
v <- read.csv("ghana_villages.csv", check.names = FALSE)
X <- scale(as.matrix(v[, -(1:2)])); y <- v$log_consumption
set.seed(1202)
fit <- lasso.proj(X, y)                  # one lasso for each column
ci <- confint(fit, level = 0.95)
named <- c("m_food", "m_nonfood", "s_farm", "treated")
print(round(cbind(estimate = fit$bhat[named], ci[named, ],
                  p = fit$pval[named]), 3))
cat("intervals that exclude zero:", sum(fit$pval < 0.05), "of 240\n")
cat("after adjustment for 240 tests:", sum(fit$pval.corr < 0.05), "\n")
