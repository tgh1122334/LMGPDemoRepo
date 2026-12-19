# LMGPDemoRepo
Data and code for [Prediction for Distributional Outcomes in High-Performance Computing I/O Variability](https://academic.oup.com/jrsssc/article/73/3/561/7584958)

# IOzone data
The IOzone data is in `Data`:
- AllThroughputs.Rda: Throughputs on each configuration.
- AllThroughputs_summarized.Rda: Summary statistics for each configuration.
- initial_writers/random_readers/random_writers/re-readers/readers/rewriters.RData: fitted spline coefficients for configurations in each mode.

# Code
The R and C++ functions are in `src`:
- lib_funcategp_seppar.cpp contains the model code, for example, the likelihood function.
- lib_lmgp_final.r uses the C++ likelihood function and performs the maximum likelihood optimization.
- lib_simulation.R contains the code doing simulation. For example, it has wrap functions that perform the data train-test splitting, model fitting and predicting, and calculating error metrics.
- lib_funmetrics.R contains error metrics (e.g., KS_dist_L1).
- sim_core.R contains data generation, estimation wrappers and summaries for the parameter-level (w-level) simulation.
- sim_fun_core.R contains data generation, estimation wrappers and summaries for the function-level simulation (spline coefficients, SVD, reconstruction and function norms).

# Example
The `example.R` provides an example using the functions to generate the train-test dataset, and train 4 models in the paper (GP, CGP, LMGP, and LMGP-S).

# Simulation
Two simulation drivers are in `sim`:

- `sim/run_sim_wlevel.R [tiny|small|big] [n_workers]`
  Parameter-level simulation: generates the LMGP outcomes w for five true-parameter scenarios, estimates the parameters by the EM algorithm and compares the estimates with the true values (bias, SD, RMSE).
- `sim/run_sim_fun.R [tiny_fun|small_fun] [n_workers]`
  Function-level simulation: generates quantile functions through I-spline coefficients, decomposes the training coefficient matrix by SVD, selects d0 by the cumulative singular-value proportion (90%), fits the LMGP model to the first d0 columns of W, reconstructs the predicted quantile functions and compares them with the true functions.

Both scripts write results to `output/` (created automatically; `output/rcpp_cache/` is the `Rcpp::sourceCpp` build cache). They require the R packages `Rcpp`, `RcppArmadillo`, `mvtnorm`, `lhs`, `tidyverse`, `MICsplines`, `MASS` (and a C++ compiler for `Rcpp::sourceCpp`).

## Example results (function-level)
Settings: p = 3 continuous inputs, c = 3 categories (n_k = 60 configurations per category, random 70/30 train/test split), 20 replications; d0 is selected by the cumulative singular-value proportion > 0.90; `num_iter = 500`, EM stopping based on the likelihood values. `rmax = 3.0` means no truncation for x in [0,1]^3, and `rmax = 0.89` corresponds to about 20% of pairs being outside the compact-support range. Norms are averaged over the test configurations and over the 20 replications. `oracle` is the error when the true test coefficients are projected onto the first d0 SVD directions (i.e., truncation only).

| rmax | d0   | var.explained | EL1    | L2     | sup    | L1_rel | L2_rel | L1_qrel | sup_rel | oracle L1 | actual/oracle |
|------|------|---------------|--------|--------|--------|--------|--------|---------|---------|-----------|---------------|
| 3.0  | 6.35 | 0.907         | 0.0290 | 0.0344 | 0.0707 | 1.02%  | 1.83%  | 1.71%   | 2.26%   | 0.0202    | 1.43          |
| 0.89 | 8.00 | 0.908         | 0.0375 | 0.0446 | 0.0917 | 1.32%  | 2.37%  | 2.21%   | 2.93%   | 0.0208    | 1.80          |

Norm definitions: `EL1` = L1 = integral |Q_hat(p) - Q(p)| dp; `L2` = (integral (Q_hat - Q)^2 dp)^(1/2); `sup` = max_p |Q_hat(p) - Q(p)|; `L1_rel` = L1 / (max Q - min Q); `L2_rel` = L2 / ||Q||_2; `L1_qrel` = L1 / ||Q||_1; `sup_rel` = sup / max Q. EM iterations: median 313 (rmax = 3.0) and 423 (rmax = 0.89); about 25% and 40% of the fits reach `num_iter = 500`.
