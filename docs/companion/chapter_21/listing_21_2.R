library(MASS)
s <- read.csv("india.csv")                   # 816 households
effects <- function(s) {
  wide <- rlm(spend ~ treated + before, s, psi = psi.huber, k = 1.345,
              maxit = 100)
  strict <- rlm(spend ~ treated + before, s, method = "MM", maxit = 100)
  out <- sapply(list(least_squares = lm(spend ~ treated + before, s),
                     huber = wide, mm = strict),
                function(f) coef(summary(f))["treated", 1:2])
  round(out, 2)
}
print(effects(s))

error <- s                                   # one entry in the wrong unit
row <- which.max(error$treated)
error$spend[row] <- 100 * error$spend[row]
print(effects(error))

w <- rlm(spend ~ treated + before, s, k = 1.345, maxit = 100)$w
cat("weight below one:", sum(w < 1), "households, mean spending",
    round(mean(s$spend[w < 1])), "against",
    round(mean(s$spend[w == 1])), "\n")
