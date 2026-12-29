n <- 40; sigma <- 0.5
mu <- function(x) sin(pi * x) + 0.6 * x
x <- (1:n - 0.5) * 2 / n - 1
new <- (1:1000 - 0.5) / 500 - 1
for (degree in c(1, 3, 5, 9, 15)) {
  basis <- poly(x, degree)
  A <- cbind(1, basis)
  B <- cbind(1, predict(basis, new))
  S <- B %*% solve(crossprod(A), t(A))          # fit = S y
  bias2 <- mean((S %*% mu(x) - mu(new))^2)
  var <- sigma^2 * mean(rowSums(S^2))
  cat(sprintf("degree %2d  bias2 %.3f  variance %.3f  new case %.3f\n",
              degree, bias2, var, bias2 + var + sigma^2))
}
