# grassmann-md1-stability

Code and numerical results for the manuscript

> P. Kubwimana, B. Prabhakar Reddy, J. M. Mkenyeleye.
> *Stochastic Stability Analysis of Grassmann Manifold Optimization Under State-Dependent Gradient Noise.*
> Manuscript in revision, 2026.

**Contact:** Pascal Kubwimana, Department of Mathematics and Statistics, University of Dodoma — kubwimanap4@gmail.com

## The problem

Riemannian stochastic gradient descent for the leading `p`-dimensional subspace of a covariance matrix `C`, with gradient noise `e` that satisfies `E‖e‖² ≤ σ₀² + σ₁²‖grad f‖²`. With `L = λ₁ − λₙ` and the eigengap `δ = λₚ − λₚ₊₁`, the experiments compare three step-size rules:

| Rule | Step |
|---|---|
| 1 | `1 / (L(1 + σ₁²))` |
| 2 | `min{1 / (L(1 + σ₁²)), sqrt(2 D₀ / (L σ₀² K))}` for a fixed number `K` of steps |
| 3 | `4 / (δk + 4L(1 + σ₁²))`, decreasing |

## Contents

```
src/                        basic Grassmann utilities and a small example
experiments/
  prepare_data.py           builds the data files from the original downloads
  ijcm_experiments.py       tests of the theory; constant steps on real data
  ijcm_convergence.py       convergence to the subspace; comparison with Riemannian Adam and SVRG
  check_pavia_noise.py      second check of formula (34) with 400,000 draws
  plot_figures.py           Figures 1 to 4 from the result files
data/                       synthetic matrix, and where to get the other data
results/                    all numerical results (CSV)
figures/                    figures drawn from the results
```

## How to reproduce the results

Requires Python 3.9 or later.

```bash
pip install -r requirements.txt
python experiments/prepare_data.py RAW_FOLDER data      # see data/README.md
python experiments/ijcm_experiments.py data results     # about 20 minutes
python experiments/ijcm_convergence.py data results     # about 27 minutes
python experiments/check_pavia_noise.py data
python experiments/plot_figures.py results figures
```

All random seeds are fixed. Last digits can differ between machines.

| Result file | Used in |
|---|---|
| `table_threshold.csv`, `table_bias.csv` | Table 1, Figure 1 |
| `realdata_all_runs.csv` | Tables 2, 3 and 4, Figure 2 |
| `realdata_curves.csv` | Figure 3 |
| `methods_all_runs.csv`, `methods_curves.csv` | Table 5, Figure 4 |
| `table_decreasing_steps.csv` | Table 6 |
| `table_idempotency.csv`, `check_smoothness.csv`, `check_noise_model.csv`, `check_gradient_bound.csv`, `table_convergence.csv` | Tests in Sections 6.2 and 6.3 |

## License

MIT for the code — see [LICENSE](LICENSE). The image data sets have their own terms and are not included.
