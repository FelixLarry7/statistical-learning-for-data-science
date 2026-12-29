library(glmnet)
v <- read.csv("ghana_villages.csv", check.names = FALSE)
x <- as.matrix(v[, -(1:2)]); y <- v$log_consumption
mix <- c(0.1, 0.5, 1)                          # ridge-like to lasso
search <- function(x, y) {                     # best of 300 settings
  fold <- sample(rep(1:10, length.out = length(y)))
  fits <- lapply(mix, function(a) cv.glmnet(x, y, alpha = a, foldid = fold))
  best <- which.min(sapply(fits, function(f) min(f$cvm)))
  list(fit = fits[[best]], reported = min(fits[[best]]$cvm))
}
one <- function(seed) {
  set.seed(seed); loss <- numeric(length(y))
  outer <- sample(rep(1:10, length.out = length(y)))
  for (k in 1:10) {                            # the search is repeated here
    held <- outer == k
    s <- search(x[!held, ], y[!held])
    loss[held] <- (y[held] -
      predict(s$fit, x[held, ], s = "lambda.min"))^2
  }
  c(reported = search(x, y)$reported, nested = mean(loss))
}
r <- sapply(1:20, one)
print(round(c(rowMeans(r), sd = sd(r[2, ]), var = mean((y - mean(y))^2)), 4))
