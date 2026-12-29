d <- read.csv("six_countries.csv", stringsAsFactors = TRUE)
alpha <- 0.10
one <- function(seed, n = 100) {
  set.seed(seed)
  o <- sample(nrow(d)); a <- d[o[1:n], ]; new <- d[o[n + 1:2000], ]
  X <- model.matrix(consumption ~ ., a); y <- a$consumption
  Z <- model.matrix(consumption ~ ., new)
  A <- solve(crossprod(X)); b <- A %*% crossprod(X, y)
  e <- drop(y - X %*% b); h <- rowSums((X %*% A) * X)
  loo <- e / (1 - h)                           # leave-one-out residuals
  # prediction for new case j without case i, for all i and j at once
  pred <- rep(drop(Z %*% b), each = n) - (X %*% A %*% t(Z)) * loo
  low  <- apply(pred - abs(loo), 2, sort)[floor(alpha * (n + 1)), ]
  high <- apply(pred + abs(loo), 2, sort)[ceiling((1 - alpha) * (n + 1)), ]
  q <- sort(abs(e))[ceiling((1 - alpha) * (n + 1))]   # training residuals
  f <- drop(Z %*% b); z <- new$consumption
  c(plus = mean(low <= z & z <= high), width = mean(high - low),
    training = mean(abs(z - f) <= q))
}
print(round(rowMeans(sapply(1:200, one)), 3))
