d <- read.csv("ghana_outcomes.csv")        # one row for each test
later <- d[d$round != "baseline", ]
rules <- c("none", "bonferroni", "holm", "BH", "BY")
adjusted <- sapply(rules, function(m) p.adjust(later$p, method = m))
print(colSums(adjusted <= 0.05))
keep <- order(later$p)[1:10]
print(data.frame(later[keep, 1:3], round(adjusted[keep, -2], 3)),
      row.names = FALSE, digits = 2)
