library(glmnet)
d <- read.csv("features.csv")                     # written by Listing 27.1
x <- as.matrix(d[, setdiff(names(d), c("part", "default"))])
fit <- d$part == "fit"; cal <- d$part == "calib"; test <- d$part == "test"
y <- d$default
auc <- function(p, y) {
  r <- rank(p)
  n1 <- sum(y)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * sum(y == 0))
}
value <- function(p, y)
  100 * mean(ifelse(p < 1 / 6, ifelse(y == 0, 1, -5), 0))
s <- 1 / (15000 * 0.23357)                        # the same penalty
balance <- ifelse(y[fit] == 1, 0.5 / mean(y[fit]), 0.5 / mean(1 - y[fit]))
for (w in list(rep(1, sum(fit)), balance)) {
  m <- glmnet(x[fit, ], y[fit], family = "binomial", weights = w,
              standardize = FALSE, lambda = c(.01, .001, s), thresh = 1e-12)
  p <- predict(m, x, s = s, type = "response")[, 1]
  l <- qlogis(p)
  r <- glm(y[cal] ~ l[cal], family = binomial())
  q <- plogis(coef(r)[1] + coef(r)[2] * l)
  slope <- coef(glm(y[test] ~ l[test], family = binomial()))[2]
  cat(sprintf("area %.3f  mean %.1f  slope %.2f  value %.1f and %.1f\n",
              auc(p[test], y[test]), 100 * mean(p[test]), slope,
              value(p[test], y[test]), value(q[test], y[test])))
}
