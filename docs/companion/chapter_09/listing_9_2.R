library(ranger)
d <- read.csv("ghana_folds.csv")
x <- setdiff(names(d), c("village", "fold", "hungry"))
score <- function(m, trees) {
  p <- numeric(nrow(d))
  for (k in 1:5) {                                # folds of whole villages
    held <- d$fold == k
    fit <- ranger(x = d[!held, x], y = d$hungry[!held], mtry = m,
                  num.trees = trees, min.bucket = 5, seed = k)
    p[held] <- predict(fit, d[held, x])$predictions
  }
  mean((d$hungry - p)^2)
}
for (m in c(1, 2, 4, 8)) {
  cat("m", m, " one tree", round(score(m, 1), 4),
      " 500 trees", round(score(m, 500), 4), "\n")
}
all <- ranger(x = d[, x], y = d$hungry, mtry = 2, num.trees = 500,
              min.bucket = 5, seed = 9)
cat("out-of-bag error, m = 2:", round(all$prediction.error, 4), "\n")
