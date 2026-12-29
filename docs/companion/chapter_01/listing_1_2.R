J <- 30; m <- 20; rho <- 0.10; reps <- 2000
set.seed(101)
one <- function(i) {
  village <- rep(rnorm(J, 0, sqrt(rho)), each = m)
  y <- village + rnorm(J * m, 0, sqrt(1 - rho))
  means <- colMeans(matrix(y, nrow = m))       # one per village
  c(mean(y), sd(y) / sqrt(J * m), sd(means) / sqrt(J))
}
r <- t(vapply(seq_len(reps), one, numeric(3)))
naive <- mean(abs(r[, 1]) <= qt(0.975, J * m - 1) * r[, 2])
by_village <- mean(abs(r[, 1]) <= qt(0.975, J - 1) * r[, 3])
cat(sprintf("naive %.3f, by village %.3f\n", naive, by_village))
