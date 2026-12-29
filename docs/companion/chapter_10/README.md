# Chapter 10 companion

*Statistical Learning for Data Science*, MetricScholar Press. First edition.
Written by Claude, an AI system. Not independently reviewed.

## Run the listings
    python run_listings.py
    Rscript run_listings.R

What they print is recorded in `outputs/run_listings_python_output.txt` and
`outputs/run_listings_R_output.txt`. They hold the checks of Listings 10.3 and 10.4
and the intervals of Listing 10.5.

## Repeat the experiment
    cd experiment
    gcc -O3 -march=native -fopenmp-simd -shared -fPIC -o libmsplasso.so msplasso.c -lm
    python pilotA.py 2000 200 results        # 54 settings; 29 minutes on two processors
    python summarise.py results ./           # writes the three summary files
    python chapter_checks.py checks.json     # every worked number and formula
    python export_for_R.py export && Rscript verify_solver.R export .
    Rscript replicate_in_R.R 2000 R_replication.csv

Replication r of setting c uses seed 10^7 + 10^4 c + r, counted from zero, so any single
replication can be rebuilt alone. For a quick look, run `python pilotA.py 50 10 test 19`.
To compare the ridge fits, note that glmnet scales the outcome (Section 10.2.3).

## Files
- `data/`: chapter data and true coefficients (synthetic)
- `listings/`: the code printed in the chapter
- `outputs/`: every summary behind Tables 10.3, 10.6 and 10.8 and Figures 10.4 and 10.5
- `experiment/`: solver, simulation, checks, run log, reference records
- `ch10_alt_text.csv`: text alternatives for the five figures
- `env_python.csv`, `env_R.csv`: versions used

## Known limits
- The error variance is treated as known in every interval.
- Predictors and errors are Gaussian, and the linear model is correct.
- selectiveInference reports limits beyond 100 standard errors as infinite, and finds the
  others on a grid. The experiment uses exact limits (`tnormal.py`).
