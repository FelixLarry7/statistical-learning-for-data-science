# Chapter 19 companion

*Statistical Learning for Data Science*, MetricScholar Press. First edition.
Written by Claude, an AI system. Not independently reviewed.

## Run the listings
    python run_listings.py          # Listings 19.1, 19.2 and 19.4
    Rscript run_listings.R          # Listing 19.3 and two further comparisons
    python compare_with_R.py        # the gaps in Table 19.6

What the first two print is recorded in `outputs/run_listings_python_output.txt` and
`outputs/run_listings_R_output.txt`.

## Repeat the experiment
    cd experiment
    gcc -O3 -march=native -ffast-math -fopenmp-simd -shared -fPIC -o libmsplearn3.so msplearn.c msplasso.c -lm
    python pilotB.py 2000 results   # twelve settings; run_log.txt gives the time for each
    python readoff.py 2000 results/readoff3.npz
    python least_squares_check.py 2000 least_squares_check.json
    python summarise.py results ./  # writes pilotB_summary.csv
    python sensitivity_check.py results hidden_truth.json pilotB_sensitivity.csv
    python doubleml_check.py own_code_vs_doubleml.csv
    python chapter_checks.py checks.json ..
    Rscript replicate_in_R.R 1000 R_replication.csv

Replication r of setting c uses seed 2 x 10^7 + 10^4 c + r, counted from zero, so any single
replication can be rebuilt alone. For a quick look, run `python pilotB.py 50 test 6`.

## Repeat the Ghana example
Download `pooled_hh` from https://doi.org/10.7910/DVN/NHIXNT and save it as CSV. Then
    python experiment/published_check.py pooled_hh.csv published_check.csv
    python experiment/graduation.py pooled_hh.csv graduation.json 10
    python experiment/graduation_benchmark.py pooled_hh.csv graduation_benchmark.json
The survey records are not included here.

## Files
- `data/`: two simulated samples with their folds
- `listings/`: the code printed in the chapter
- `outputs/`: the numbers behind Tables 19.2 and 19.5 to 19.7 and Figures 19.4 and 19.5
- `experiment/`: learners, simulation, dated run plan, checks, run log, reference records
- `ch19_alt_text.csv`: text alternatives for the five figures
- `env_python.csv`, `env_R.csv`: versions used

## Known limits
- The forest is our own: 100 trees, 32 quantile bins. It is slightly less accurate than scikit-learn's.
- The R package DoubleML is a development build, 1.0.3.9000. Use the released version if you can.
- `-ffast-math` lets the compiler reorder sums, so another machine may differ in the last digits.
