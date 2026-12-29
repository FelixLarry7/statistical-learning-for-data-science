library(glmnet)
library(ranger)
d <- read.csv("us_maize.csv")
y <- log(d$yield)
f <- setdiff(names(d), c("adm_id", "state", "yield", "random", "block"))
late <- d$year >= 2011
s <- function(p) {                       # R squared in tonnes per hectare
  e <- (exp(p) - d$yield)[late]
  1 - mean(e^2) / mean((d$yield[late] - mean(d$yield[late]))^2)
}
for (design in c("random", "block")) {
  k <- d[[design]]
  x <- model.matrix(~ .^2 - 1, d[f])
  enet <- cv.glmnet(x, y, alpha = 0.5, foldid = k, keep = TRUE)
  p <- enet$fit.preval[, enet$index["min", 1]]
  q <- numeric(nrow(d))
  for (i in 1:10) {
    m <- ranger(x = d[k != i, f], y = y[k != i], num.trees = 200,
                mtry = 5, min.node.size = 5, seed = i)
    q[k == i] <- predict(m, d[k == i, f])$predictions
  }
  cat(design, " elastic net", round(s(p), 2))
  cat("  forest", round(s(q), 2), "\n")
}
