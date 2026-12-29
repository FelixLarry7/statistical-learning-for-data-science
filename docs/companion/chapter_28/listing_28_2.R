library(glmnet)
p <- read.csv("cpi_items.csv", row.names = 1)
pen <- read.csv("penalties.csv")                  # chosen every January
known <- !is.na(p$SA0); n <- nrow(p); month <- rownames(p)
fill <- function(x) exp(approx(seq_along(x), log(x), seq_along(x))$y)
p <- sapply(p, fill)
r <- 100 * (p[-(1:12), ] / p[1:(n - 12), ] - 1)   # twelve-month changes
r <- rbind(matrix(NA, 12, ncol(r)), r)
back <- function(m, k)
  rbind(matrix(NA, k, ncol(m)), m[1:(n - k), , drop = FALSE])
Y <- r[, "SA0", drop = FALSE]
lags <- do.call(cbind, lapply(c(0, 1, 2, 3, 6, 11), function(k)
  if (k == 0) Y else back(Y, k)))
x <- cbind(lags, r[, colnames(r) != "SA0"], r - back(r, 3))
first <- which(complete.cases(x))[1]
scale0 <- function(A, B) {                 # by the training sample only
  m <- colMeans(A); s <- sqrt(colMeans(sweep(A, 2, m)^2)); s[s == 0] <- 1
  sweep(sweep(B, 2, m), 2, s, "/")
}
for (h in c(1, 3, 12)) {
  q <- pen[pen$horizon == h, ]; e <- NULL
  for (t in which(month >= "1998-01" & known & seq_len(n) <= n - h)) {
    if (!known[t + h] || month[t + h] < "2003-01") next
    s <- first:(t - h); s <- s[known[s] & known[s + h]]
    y <- Y[s + h] - Y[s]
    l <- tail(q$lasso[q$origin <= month[t]], 1)
    A <- scale0(x[s, ], x[s, ]); b <- scale0(x[s, ], x[t, , drop = FALSE])
    f <- glmnet(A, y, standardize = FALSE, lambda = l * 2^(6:0),
                thresh = 1e-9)
    e <- c(e, Y[t + h] - Y[t] - predict(f, b, s = l)[1])
  }
  cat(sprintf("%2d months: lasso error %.2f from %d forecasts\n",
              h, sqrt(mean(e^2)), length(e)))
}
