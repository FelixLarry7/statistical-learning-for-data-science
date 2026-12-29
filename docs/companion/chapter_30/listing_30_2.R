f <- read.csv("forecasts.csv")
q <- as.matrix(f[, grep("^q", names(f))])
level <- as.numeric(sub("q", "", colnames(q))) / 100
loss <- function(y, a, u) ifelse(y >= a, u * (y - a), (1 - u) * (a - y))
for (m in unique(f$method)) {
  k <- f$method == m; y <- f$trips[k]
  mean_loss <- function(u) colMeans(loss(y, q[k, ], u))
  pin <- diag(sapply(level, mean_loss))
  cost <- 5 * mean_loss(0.8)                      # 4 short, 1 idle
  cat(sprintf("%-23s loss %5.2f, covered %2.0f%%, cost %5.1f,", m, mean(pin),
              100 * mean(y <= q[k, "q80"]), cost[level == 0.8]),
      "least at", level[which.min(cost)], "\n")
}
pay <- function(m) with(f[f$method == m, ], 5 * loss(trips, q80, 0.8))
date <- as.Date(f$date[f$method == "boosting"])
week <- as.integer(date - min(date)) %/% 7        # whole weeks are drawn
gap <- function(a, b) {
  s <- tapply(pay(a) - pay(b), week, sum); n <- tapply(week, week, length)
  set.seed(3001)
  draw <- replicate(4000, { i <- sample(length(s), replace = TRUE)
    sum(s[i]) / sum(n[i]) })
  round(c(saving = sum(s) / sum(n), quantile(draw, c(0.025, 0.975))), 1)
}
print(rbind("like days to boosting" = gap("like days", "boosting"),
            "regression to like days" = gap("regression", "like days"),
            "knowing the weather" =
              gap("boosting", "boosting, weather known")))
