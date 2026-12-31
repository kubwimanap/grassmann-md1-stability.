# Data

Only the synthetic matrix is stored here. The other files are built by `experiments/prepare_data.py`. They are not redistributed, because the terms of the original data sets do not clearly allow it.

| Data set | Source | Preparation |
|---|---|---|
| Synthetic | `synthetic_covariance_100x100.csv` in this folder | known eigenvectors, relative eigengap 0.2574 for p = 10 |
| Handwritten digits | Alpaydin and Kaynak (1998), https://doi.org/10.24432/C50P49 (copy in scikit-learn) | none |
| COIL-100 | Nene, Nayar and Murase (1996), https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php | gray values; 128 x 128 reduced to 32 x 32 by block averages |
| Indian Pines | Baumgardner, Biehl and Landgrebe (2015), https://doi.org/10.4231/R7RX991C; corrected 200-band version | every 2nd row and column |
| Pavia Centre | https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes | every 6th row and column of a 1096 x 715 x 102 cube |

The experiments center every column. Except for the digits, they also divide it by its standard deviation.
