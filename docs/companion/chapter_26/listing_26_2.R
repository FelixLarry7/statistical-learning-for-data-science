library(survey)
d <- read.csv("adults.csv")
d$a <- (d$age - 50) / 10
d <- d[!is.na(d$high) & d$weight > 0, ]
all <- svydesign(ids = ~psu, strata = ~stratum, weights = ~weight, data = d)
early <- subset(all, period != "2021-2023")
m <- svyglm(high ~ (a + I(a^2) + I(a^3)) * female + bmi + I(bmi^2) + a:bmi +
              waist + diabetes + smoking + factor(schooling) + income +
              income_known + regular_care + insured,
            design = early, family = quasibinomial())
late <- subset(all, period == "2021-2023")
late <- update(late, gap = 100 * (high - predict(m, late$variables,
                                                 type = "response")))
cat("prevalence", round(100 * coef(svymean(~high, late)), 1), "\n")
r <- svyby(~gap, ~race, late, svymean)
ci <- confint(r, df = degf(late))                 # 15 degrees of freedom
print(cbind(gap = round(r$gap, 1), round(ci, 1)))
u <- svymean(~gap, subset(late, told == 0))
cat("never told", round(coef(u), 1), "s.e.", round(SE(u), 1), "\n")
