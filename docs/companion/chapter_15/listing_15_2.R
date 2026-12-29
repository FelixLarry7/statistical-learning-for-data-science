d <- read.csv("hunger_forecasts.csv")
d$x <- qlogis(d$boosted)
one <- function(seed) {
  set.seed(seed)
  v <- sample(unique(d$village))
  a <- d[d$village %in% v[1:40], ]           # villages for recalibration
  b <- d[d$village %in% v[41:77], ]          # villages for the test
  shift <- glm(hungry ~ offset(x), binomial, a)
  logistic <- glm(hungry ~ x, binomial, a)
  o <- order(a$boosted)
  iso <- as.stepfun(isoreg(a$boosted[o], a$hungry[o]))
  q <- list(raw = b$boosted,
            shift = predict(shift, b, type = "response"),
            logistic = predict(logistic, b, type = "response"),
            isotonic = pmin(pmax(iso(b$boosted), 0), 1),
            constant = rep(mean(a$hungry), nrow(b)))
  c(sapply(q, function(p) mean((b$hungry - p)^2)),
    slope = coef(logistic)[[2]])
}
print(round(rowMeans(sapply(1:200, one)), 4))
