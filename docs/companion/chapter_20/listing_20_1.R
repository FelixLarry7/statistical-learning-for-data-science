library(grf)
s <- read.csv("six_countries.csv")
m <- ave(s$treated, s$village)               # share offered in the village
s <- s[m > 0 & m < 1, ]; m <- m[m > 0 & m < 1]
s$country <- factor(s$country)
X <- model.matrix(~ . - village - treated - y - 1, s)

set.seed(2010)                               # half the villages to learn
A <- s$village %in% unlist(tapply(s$village, s$country, function(v) {
  u <- unique(v); sample(u, length(u) %/% 2) }))
fit <- causal_forest(X[A, ], s$y[A], s$treated[A], W.hat = m[A],
                     clusters = s$village[A], num.threads = 1, seed = 1)
out <- regression_forest(X[A, ], s$y[A], clusters = s$village[A],
                         num.threads = 1, seed = 1)

T <- s[!A, ]; p <- m[!A]                     # the other half to test
score <- predict(fit, X[!A, ])$predictions
signal <- (T$y - predict(out, X[!A, ])$predictions) *
  (T$treated - p) / (p * (1 - p))            # its mean given X is tau(X)
ols <- function(Z, cl) {                     # errors clustered by village
  V <- solve(crossprod(Z)); b <- V %*% crossprod(Z, signal)
  U <- rowsum(Z * as.vector(signal - Z %*% b), cl); J <- nrow(U)
  se <- sqrt(diag(V %*% crossprod(U) %*% V) * J / (J - 1))
  round(cbind(estimate = as.vector(b), se = se), 3)
}
print(ols(cbind(average = 1, slope = score - mean(score)), T$village))
quarter <- cut(rank(score), 4, labels = FALSE)
print(cbind(predicted = round(tapply(score, quarter, mean), 3),
            ols(model.matrix(~ factor(quarter) - 1), T$village)))
print(table(T$country, quarter))
