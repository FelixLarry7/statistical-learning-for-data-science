d <- read.csv("ghana_rules.csv")
d$village <- NULL
set.seed(611)
sizes <- c(50, 100, 200, 400, 800, 1600)
one <- function(r) {
  o <- sample(nrow(d))
  new <- d[o[2001:nrow(d)], ]
  sapply(sizes, function(n) {
    fit <- lm(hungry ~ ., data = d[o[1:n], ])
    mean((new$hungry - predict(fit, new))^2)
  })
}
error <- rowMeans(sapply(1:200, one))
small <- sizes <= 400
curve <- lm(e ~ I(1 / n), data = data.frame(e = error, n = sizes)[small, ])
guess <- predict(curve, data.frame(n = sizes))
print(round(rbind(sizes, error, guess), 4))
