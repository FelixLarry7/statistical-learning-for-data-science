s <- read.csv("constructed_study.csv")
s$country <- factor(s$country)
x <- setdiff(names(s), c("treated", "y"))
m <- fitted(glm(reformulate(x, "treated"), binomial, s,
                control = glm.control(epsilon = 1e-12)))
form <- reformulate(c(x, "I(assets^2)"), "y")
g <- function(d) predict(lm(form, s[s$treated == d, ]), s)
g1 <- g(1); g0 <- g(0); D <- s$treated; Y <- s$y
w1 <- D / m; w0 <- (1 - D) / (1 - m)
phi <- g1 - g0 + w1 * (Y - g1) - w0 * (Y - g0)
round(c(raw = mean(Y[D == 1]) - mean(Y[D == 0]),
        outcome = mean(g1 - g0),
        weighting = weighted.mean(Y, w1) - weighted.mean(Y, w0),
        augmented = mean(phi),
        se = sd(phi) / sqrt(nrow(s))), 4)
