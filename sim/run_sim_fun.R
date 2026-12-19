## ---------------------------------------------------------------------------
## run_sim_fun.R : function-level simulation driver
##
## Usage (from anywhere):
##   Rscript sim/run_sim_fun.R [cfg] [n_workers]
##     cfg      : "tiny_fun" | "small_fun"   [default: small_fun]
##     n_workers: number of PSOCK workers     [default: 14]
##
## Output: output/simfun_raw_<cfg>.rds,
##         output/simfun_fun_summary_<cfg>.csv,
##         output/simfun_par_summary_<cfg>.csv
##
## Design (data-driven principal decomposition, d = 20):
##   Gamma : I-spline design matrix (1 intercept + 19 I-spline bases = 20 coefs)
##   data generation: W (n x 20) columns from the LMGP model (per-component
##           theta_j, g_j, rho_j fixed-seed draws; lambda_j decays; mu_w =
##           beta_bar %*% V0, V0 a fixed rotation only used to build B); then
##           B = W V0^T; negative spline coefs -> 0; Q_true = B_trunc %*% t(Gamma)
##   pipeline (as in the paper, NO fixed V):
##           B_train -> svd() -> dvec, Vhat; d0 = smallest k with
##           cumsum(dvec)/sum(dvec) > VAR_THRESH (0.90);
##           W_train = B_train Vhat; fit LMGP to columns 1..d0
##           (fit_predict_col: lmgp_EM + predict_lmgp_EM);
##           beta_hat = w_hat %*% t(Vhat[,1:d0]); truncate negatives;
##           Q_hat = beta_hat Gamma^T; norms l1/l2/sup (+ relative);
##           oracle = true test W projected on the first d0 SVD directions
## ---------------------------------------------------------------------------

## ---- locate the project root ------------------------------------------------
get_script_dir <- function() {
  ca <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", ca[grepl("^--file=", ca)])
  if (length(f) == 0) return(getwd())
  normalizePath(dirname(f[1]))
}
ROOT <- normalizePath(file.path(get_script_dir(), ".."))
setwd(ROOT)

args <- commandArgs(trailingOnly = TRUE)
CFG <- if (length(args) >= 1) args[1] else "small_fun"
N_WORKERS <- if (length(args) >= 2) as.integer(args[2]) else 14L

## ---- packages ---------------------------------------------------------------
suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mvtnorm)
  library(lhs)
  library(tidyverse)
  library(parallel)
  library(MICsplines)
  library(MASS)
})

## ---- load the computation code ----------------------------------------------
RCPP_CACHE <- file.path(ROOT, "output", "rcpp_cache")
dir.create(RCPP_CACHE, recursive = TRUE, showWarnings = FALSE)
sourceCpp(file.path("src", "lib_funcategp_seppar.cpp"), cacheDir = RCPP_CACHE)
source(file.path("src", "lib_lmgp_final.r"))
source(file.path("src", "sim_core.R"))
source(file.path("src", "lib_funmetrics.R"))
source(file.path("src", "sim_fun_core.R"))

## ---- fixed design constants -------------------------------------------------
P_DIM <- 3L
C_NUM <- 3L
D <- 20L             # number of spline coefficients / SVD components
VAR_THRESH <- 0.90   # d0: cumulative singular-value proportion threshold (as in paper code)
TRAIN_RATIO <- 0.70

BASIS <- build_isfun_basis(df = 19, n_grid = 1000)
V <- make_fixed_V(d = D, seed = 20250101)
BETA_BAR <- make_beta_bar(BASIS$Gamma, BASIS$vec_p, target = "linear", offset = 0.05)
TRUTH <- make_fun_truth(d = D, p = P_DIM, c_num = C_NUM,
                        sigma_eps_sq = 1, sigma_alp_sq = 1,
                        lambda_delta = 0.0025, lambda_decay = 0.85,
                        seed = 20250102)

## ---- configuration ----------------------------------------------------------
cfg <- switch(
  CFG,
  tiny_fun = list(n_k = 60, reps = 1, rmax = 3.0,
                  num_iter = 300, stop_early = TRUE),
  ## rmax = 0.89 -> ~20% of pairs are beyond the compact-support range
  ## (80% quantile of pairwise distance in [0,1]^3); rmax = 3.0 -> no truncation
  small_fun = list(n_k = 60, reps = 20, rmax = c(0.89, 3.0),
                   num_iter = 500, stop_early = TRUE),
  stop("unknown cfg: ", CFG)
)
NUM_ITER <- cfg$num_iter
STOP_EARLY <- cfg$stop_early
grid <- expand.grid(n_k = cfg$n_k, rmax = cfg$rmax, rep_id = seq_len(cfg$reps),
                    stringsAsFactors = FALSE)
grid$seed <- 200000L + grid$rep_id * 7919L   # same seed for both rmax (paired)
rownames(grid) <- NULL

## ---- one replication ---------------------------------------------------------
run_one_fun <- function(row) {
  t_start <- Sys.time()
  set.seed(row$seed)
  n_cate_vec <- rep(as.integer(row$n_k), C_NUM)
  dat <- sim_fun_data(n_cate_vec, truth = TRUTH, V = V, basis = BASIS,
                      beta_bar = BETA_BAR, rmax = row$rmax, p = P_DIM,
                      x_design = "lhs")
  n <- nrow(dat$x)
  n_tr <- round(n * TRAIN_RATIO)
  tr_idx <- sample.int(n, n_tr)
  te_idx <- setdiff(seq_len(n), tr_idx)
  ## sort by category within train/test (block functions need contiguous blocks)
  tr_rows <- tr_idx[order(dat$z[tr_idx])]
  te_rows <- te_idx[order(dat$z[te_idx])]
  num_lev_tr <- as.integer(table(dat$z[tr_rows]))
  num_lev_te <- as.integer(table(dat$z[te_rows]))
  if (length(num_lev_tr) != C_NUM || length(num_lev_te) != C_NUM) {
    stop("some category is missing in the train/test split")
  }
  x_tr <- dat$x[tr_rows, , drop = FALSE]
  z_tr <- dat$z[tr_rows]
  x_te <- dat$x[te_rows, , drop = FALSE]
  z_te <- dat$z[te_rows]

  ## --- data-driven principal decomposition (as in the paper) -----------------
  B_all <- dat$B_trunc                      # observed spline coefficients
  B_tr <- B_all[tr_rows, , drop = FALSE]    # training
  B_te <- B_all[te_rows, , drop = FALSE]    # test (only used for the oracle)
  sv <- svd(B_tr)
  dvec <- sv$d
  Vhat <- sv$v
  cumprop <- cumsum(dvec) / sum(dvec)
  d0 <- which(cumprop > VAR_THRESH)[1]
  if (is.na(d0)) d0 <- length(dvec)
  W_tr <- B_tr %*% Vhat

  w_hat <- matrix(NA_real_, nrow = length(te_rows), ncol = d0)
  est_list <- vector("list", d0)
  for (j in seq_len(d0)) {
    fit <- fit_predict_col(x_tr, z_tr, num_lev_tr, W_tr[, j],
                           x_te, z_te, num_lev_te, rmax = row$rmax,
                           num_iter = NUM_ITER, stop_early = STOP_EARLY)
    w_hat[, j] <- fit$w_hat
    est_list[[j]] <- fit$est
  }
  beta_hat <- w_hat %*% t(Vhat[, seq_len(d0), drop = FALSE])
  beta_hat[, -1] <- pmax(beta_hat[, -1], 0)
  Q_hat <- beta_hat %*% t(BASIS$Gamma)

  Q_true_te <- dat$Q_true[te_rows, , drop = FALSE]
  nr <- fun_norms(Q_true_te, Q_hat, BASIS$vec_p)

  ## oracle baseline: true test coefficients projected on first d0 SVD dirs
  W_te_true <- B_te %*% Vhat
  b_or <- W_te_true[, seq_len(d0), drop = FALSE] %*%
    t(Vhat[, seq_len(d0), drop = FALSE])
  b_or[, -1] <- pmax(b_or[, -1], 0)
  Q_or <- b_or %*% t(BASIS$Gamma)
  nro <- fun_norms(Q_true_te, Q_or, BASIS$vec_p)

  par_df <- est_fun_par_df(est_list, d0 = d0, rep_id = row$rep_id)
  par_df$n_k <- row$n_k
  par_df$rmax <- row$rmax
  fun_df <- data.frame(
    rep = row$rep_id, n_k = row$n_k, rmax = row$rmax,
    n_train = n_tr, n_test = length(te_rows),
    d0 = d0, var_explained = cumprop[d0],
    trunc_rate = dat$trunc_rate,
    el1_mean = mean(nr$l1), el1_median = median(nr$l1),
    el1_q90 = as.numeric(stats::quantile(nr$l1, 0.9)), el1_max = max(nr$l1),
    l2_mean = mean(nr$l2), l2_q90 = as.numeric(stats::quantile(nr$l2, 0.9)),
    sup_mean = mean(nr$sup), sup_q90 = as.numeric(stats::quantile(nr$sup, 0.9)),
    l1_rel_mean = mean(nr$l1_rel), l2_rel_mean = mean(nr$l2_rel),
    l1_qrel_mean = mean(nr$l1_qrel), sup_rel_mean = mean(nr$sup_rel),
    or_l1_mean = mean(nro$l1), or_l2_mean = mean(nro$l2),
    or_sup_mean = mean(nro$sup), or_l2_rel_mean = mean(nro$l2_rel),
    or_l1_qrel_mean = mean(nro$l1_qrel), or_sup_rel_mean = mean(nro$sup_rel),
    time_rep = as.numeric(difftime(Sys.time(), t_start, units = "secs")),
    stringsAsFactors = FALSE
  )
  list(par = par_df, fun = fun_df)
}

## ---- run ---------------------------------------------------------------------
t_start <- Sys.time()
rows <- split(grid, seq_len(nrow(grid)))
## PSOCK cluster setup with retry (worker startup occasionally fails on Windows)
setup_cluster <- function(n_workers, max_try = 6) {
  for (i in seq_len(max_try)) {
    cl <- tryCatch(makePSOCKcluster(n_workers), error = function(e) NULL)
    if (is.null(cl)) {
      Sys.sleep(2)
      next
    }
    ok <- tryCatch({
      clusterEvalQ(cl, {
        suppressPackageStartupMessages({
          library(Rcpp); library(RcppArmadillo); library(mvtnorm)
          library(lhs); library(tidyverse); library(MICsplines); library(MASS)
        })
        NULL
      })
      clusterExport(cl, c("ROOT", "RCPP_CACHE"), envir = .GlobalEnv)
      clusterEvalQ(cl, {
        setwd(ROOT)
        sourceCpp(file.path("src", "lib_funcategp_seppar.cpp"), cacheDir = RCPP_CACHE)
        source(file.path("src", "lib_lmgp_final.r"))
        source(file.path("src", "sim_core.R"))
        source(file.path("src", "lib_funmetrics.R"))
        source(file.path("src", "sim_fun_core.R"))
        NULL
      })
      clusterExport(cl,
                    c("TRUTH", "V", "BASIS", "BETA_BAR", "P_DIM", "C_NUM", "D",
                      "VAR_THRESH", "TRAIN_RATIO", "NUM_ITER", "STOP_EARLY",
                      "run_one_fun"),
                    envir = .GlobalEnv)
      TRUE
    }, error = function(e) {
      message("cluster setup attempt ", i, " failed: ", conditionMessage(e))
      FALSE
    })
    if (isTRUE(ok)) return(cl)
    try(stopCluster(cl), silent = TRUE)
    Sys.sleep(2)
  }
  stop("could not set up the PSOCK cluster after ", max_try, " attempts")
}

if (N_WORKERS > 1) {
  cl <- setup_cluster(N_WORKERS)
  res_list <- tryCatch(
    clusterApplyLB(cl, rows, function(r) run_one_fun(as.list(r))),
    error = function(e) {
      try(stopCluster(cl), silent = TRUE)
      stop(e)
    })
  try(stopCluster(cl), silent = TRUE)
} else {
  res_list <- lapply(rows, function(r) run_one_fun(as.list(r)))
}
par_raw <- do.call(rbind, lapply(res_list, `[[`, "par"))
fun_raw <- do.call(rbind, lapply(res_list, `[[`, "fun"))

## ---- save + summarize ---------------------------------------------------------
dir.create("output", showWarnings = FALSE)
saveRDS(list(par = par_raw, fun = fun_raw, truth = TRUTH, V = V,
             beta_bar = BETA_BAR, vec_p = BASIS$vec_p, Gamma = BASIS$Gamma,
             cfg = cfg,
             elapsed = as.numeric(difftime(Sys.time(), t_start, units = "secs"))),
        file = file.path("output", paste0("simfun_raw_", CFG, ".rds")))

cat("done: reps =", nrow(fun_raw),
    "; elapsed =", round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 2),
    "min; mean time per rep =", round(mean(fun_raw$time_rep), 1), "s\n")

fun_sum <- fun_raw %>%
  dplyr::group_by(n_k, rmax) %>%
  dplyr::summarise(
    n_rep = dplyr::n(),
    dplyr::across(c(d0, var_explained,
                    el1_mean, el1_median, el1_q90, el1_max,
                    l2_mean, l2_q90, sup_mean, sup_q90,
                    l1_rel_mean, l2_rel_mean, l1_qrel_mean, sup_rel_mean,
                    or_l1_mean, or_l2_mean, or_sup_mean, or_l2_rel_mean,
                    or_l1_qrel_mean, or_sup_rel_mean,
                    trunc_rate, time_rep), mean),
    .groups = "drop")
write.csv(fun_sum, file.path("output", paste0("simfun_fun_summary_", CFG, ".csv")),
          row.names = FALSE)
print(as.data.frame(fun_sum), digits = 3)

## parameter estimates (descriptive only: with the data-driven SVD the fitted
## columns are not the generating components, so no per-column truth is kept)
param_cols <- c("mu", "sigma_eps_sq", "sigma_alp_sq",
                "theta1", "theta2", "theta3", "g", "rho1", "rho2", "rho3")
par_long <- par_raw %>%
  tidyr::pivot_longer(dplyr::all_of(param_cols),
                      names_to = "parameter", values_to = "estimate")
par_sum <- par_long %>%
  dplyr::group_by(parameter, n_k, rmax) %>%
  dplyr::summarise(n = dplyr::n(), mean_est = mean(estimate),
                   median_est = stats::median(estimate),
                   sd = stats::sd(estimate), .groups = "drop")
write.csv(par_sum, file.path("output", paste0("simfun_par_summary_", CFG, ".csv")),
          row.names = FALSE)
print(as.data.frame(par_sum), digits = 3)

