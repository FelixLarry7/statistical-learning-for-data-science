library(survey)
library(glmnet)
h <- read.csv("chile_households.csv")
d <- svydesign(ids = ~psu, strata = ~stratum, weights = ~weight, data = h)
r <- svymean(~poor, d, deff = "replace")
print(round(c(mean = 100 * coef(r), se = 100 * SE(r), deff = deff(r)), 2))

f <- poor ~ head_school + head_female + children + elderly + crowding +
  cars + broadband + owner
s <- svyglm(f, d, family = quasibinomial())      # errors follow the design
g <- glm(f, data = h, family = binomial())       # errors ignore it
print(round(cbind(weighted = coef(s), se = SE(s), unweighted = coef(g),
                  se = sqrt(diag(vcov(g)))), 3))

x <- as.matrix(h[, 7:27])                        # lasso without region 9
i <- h$region != 9
m <- cv.glmnet(x[i, ], h$poor[i], family = "binomial", nfolds = 5,
               weights = h$weight[i] / mean(h$weight))
p <- predict(m, x[!i, ], type = "response", s = "lambda.min")
w <- h$weight[!i]
print(round(100 * c(forecast = weighted.mean(p, w),
                    observed = weighted.mean(h$poor[!i], w)), 1))
