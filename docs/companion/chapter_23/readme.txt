chile_households.csv: one row per household, CASEN 2017 (Ministerio de Desarrollo Social, Chile), release of September 2018.
Built by build_file.py from the person file of the ministry (216,439 persons). To repeat the step, save that file as casen_2017.dta
in this folder and run: python build_file.py
On 29 December 2026 the script gave this data file again, byte for byte, from the R copy of the person file in the project
https://github.com/pachadotdev/casen (docs/data-rds/2017.rds). It has not been run on the ministry's own Stata download.
Weights and poverty status are those of the 2018 release. In February 2026 the
ministry published a consolidated file with recomputed weights and a new measure of poverty, which gives other rates.
Licence of the ministry's data bank: Creative Commons Attribution (CC BY 4.0), https://bidat.gob.cl/details/ficha/dataset/bases-de-datos-casen-2017 (read 29 December 2026).
