library(grf)
d <- read.csv("graduation.csv")
d <- d[!is.na(d$index_second), ]; d$country <- factor(d$country)
before <- names(subset(d, select = cons:index_before))
x <- cbind(as.matrix(d[, before]), model.matrix(~ country - 1, d))
effect <- function(y, id) {            # village effects, clustered errors
  k <- !is.na(y); D <- d$assigned[k]; v <- id[k]
  Z <- cbind(D, d$index_before[k])
  Z <- Z - apply(Z, 2, ave, v); y <- y[k] - ave(y[k], v)
  A <- solve(crossprod(Z)); b <- A %*% crossprod(Z, y)
  U <- rowsum(Z * as.vector(y - Z %*% b), v); J <- nrow(U)
  c(b[1], sqrt((A %*% crossprod(U) %*% A)[1, 1] * J / (J - 1)))
}
print(round(effect(d$index_second, d$village), 3))
set.seed(2901)                                    # half the villages learn
learn <- d$village %in% unlist(tapply(d$village, d$country, function(v) {
  u <- unique(v); sample(u, length(u) %/% 2) }))
none <- learn & d$assigned == 0
grow <- function(k) regression_forest(x[k, ], d$index_second[k],
          clusters = d$village[k], num.threads = 2, seed = 1)
gain <- causal_forest(x[learn, ], d$index_second[learn], d$assigned[learn],
          W.hat = d$share[learn], clusters = d$village[learn],
          num.threads = 2, seed = 1)
t <- d[!learn, ]; xt <- x[!learn, ]
signal <- (t$index_second - predict(grow(learn), xt)$predictions) *
  (t$assigned - t$share) / (t$share * (1 - t$share))
score <- cbind(poorest = -predict(grow(none), xt)$predictions,
               gain = predict(gain, xt)$predictions)
place <- function(s) rank(s) / length(s)
score <- cbind(score,
               gain.in.country = ave(score[, 2], t$country, FUN = place))
served <- function(k) c(gain = mean(signal[k]),
                        without = mean(t$index_second[k & t$assigned == 0]))
top <- apply(score, 2, function(s) served(place(s) > 0.7))
print(round(cbind(everyone = served(signal < Inf), top), 2))
