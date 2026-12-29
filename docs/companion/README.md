# Companion files

*Statistical Learning for Data Science: Theory, Inference, Prediction, and Computational Applications*
Felix Larry Essilfie, PhD. MetricScholar Press. First edition. Companion files, version 1.0.1.

## What is here
- `chapter_01` to `chapter_30`: the listings as printed, the data they read, what they print
  (`..._output.txt`), the figures, and the numbers behind figures and tables.
- `proofs/full_proofs.pdf`: full proofs of Theorems 1.5, 2.3, 3.1, 3.4, 12.7, 13.1 and 18.6.
- `environment.csv`: versions of Python, R and the packages used.

## Run a listing
Copy the folder, open a terminal inside it and type, for example,

    python listing_9_1.py
    Rscript listing_9_2.R

Chapters 10 and 19 print fragments that work on data already in memory. In those folders run
`python run_listings.py` and `Rscript run_listings.R`. The listings are in the folder `listings`,
and what they print is in `outputs/run_listings_python_output.txt` and `outputs/run_listings_R_output.txt`.
Other versions of the software may change the last digits.

Longest running times on two processors: Listing 24.2 about seven minutes, Listing 13.2 about
two and a half, Listings 12.3 and 16.3 about one, all others less.

## Data, source and licence
| Chapters | Data | Source | Licence |
| --- | --- | --- | --- |
| 1 to 22 where a survey is used, and 29 | Graduation study, six countries | Banerjee et al. (2015b), https://doi.org/10.7910/DVN/NHIXNT, version 3.1 | CC0 1.0 |
| 23 | Casen 2017, Chile, release of 2018 | Ministerio de Desarrollo Social, https://bidat.gob.cl/details/ficha/dataset/bases-de-datos-casen-2017 | CC BY 4.0 |
| 24 | Maize yields and weather | CY-Bench 1.10, https://doi.org/10.5281/zenodo.17279151 | EUPL 1.2 |
| 25 | Rice farms, West Java | `RiceFarms` in the R package `plm`; Erwidodo (1990) | GPL (package) |
| 26 | NHANES, harmonised copy | Samara and Harry (2026), https://doi.org/10.5281/zenodo.24984551 | CC BY 4.0 |
| 27 | Card holders, Taiwan | Yeh (2009), https://doi.org/10.24432/C55S3H | CC BY 4.0 |
| 28 | Consumer prices, United States | Bureau of Labor Statistics, through the Python package `cpi` 2.1.0 | Public domain; package MIT |
| 30 | Bicycle trips, Washington, D.C. | Fanaee-T (2013), https://doi.org/10.24432/C5W894 | CC BY 4.0 |

The files were reduced and cleaned for the chapters. The appendix of each chapter describes the
changes. No file names a person or household. Data marked as constructed or simulated are not real.

## What has been checked
The code, text and proofs were written with Claude, an AI system. The drafter has rerun every
listing. No independent person has verified the proofs or the computations.
