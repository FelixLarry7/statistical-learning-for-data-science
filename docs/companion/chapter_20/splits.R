suppressMessages(library(grf)); s0 <- read.csv("six_countries.csv"); m0 <- ave(s0$treated, s0$village); ok <- m0 > 0 & m0 < 1; s0 <- s0[ok, ]; m0 <- m0[ok]
cl <- function(design, y, cl) { A <- solve(crossprod(design)); b <- A %*% crossprod(design, y); U <- rowsum(design * as.vector(y - design %*% b), cl); J <- nrow(U); c(b[ncol(design)], sqrt(diag(A %*% crossprod(U) %*% A) * J / (J - 1))[ncol(design)]) }
one <- function(s, m, seed) { set.seed(seed); s$country <- factor(s$country); X <- if (nlevels(s$country) > 1) model.matrix(~ . - village - treated - y - 1, s) else as.matrix(s[, -(1:4)])
 L <- s$village %in% unlist(tapply(s$village, s$country, function(v) { u <- unique(v); sample(u, length(u) %/% 2) }))
 f <- causal_forest(X[L, ], s$y[L], s$treated[L], W.hat = m[L], clusters = s$village[L], seed = seed, num.trees = 1000, num.threads = 1); o <- regression_forest(X[L, ], s$y[L], clusters = s$village[L], seed = seed, num.trees = 1000, num.threads = 1)
 T <- s[!L, ]; p <- m[!L]; sc <- predict(f, X[!L, ])$predictions; g <- (T$y - predict(o, X[!L, ])$predictions) * (T$treated - p) / (p * (1 - p))
 r <- cl(cbind(1, sc - mean(sc)), g, T$village); w <- if (nlevels(s$country) > 1) { ff <- model.matrix(~ T$country - 1); cl(cbind(ff, sc), g, T$village) } else c(NA, NA); q <- rank(sc) > .75 * length(sc)
 c(r, w, mean(g[q]), mean(g[!q]), sd(sc)) }
for (k in 1:20) cat("all", k, round(one(s0, m0, 3000 + k), 4), "\n")
gh <- s0$country == 2; for (k in 1:20) cat("ghana", k, round(one(s0[gh, ], m0[gh], 4000 + k), 4), "\n")
