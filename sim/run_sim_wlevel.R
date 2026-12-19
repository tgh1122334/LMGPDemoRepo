## ---------------------------------------------------------------------------
## run_sim_wlevel.R : driver for the LMGP parameter-level (w-level) simulation study
##
## Usage (from anywhere):
##   Rscript sim/run_sim_wlevel.R [cfg] [n_workers]
##     cfg      : "tiny" (smoke test) | "small" (first run) | "big"   [default: small]
##     n_workers: number of PSOCK workers                              [default: 14]
##
## Output: output/sim_raw_<cfg>.rds, output/sim_summary_<cfg>.csv
##         output/rcpp_cache/ (sourceCpp build cache, shared by workers)
##
## Note on parameterization: theta_l (kernel of epsilon) = 1 / nu_l in the paper;
## the kernel is exp( -sum_l (x_il - x_i'l)^2 * theta_l + g * delta_ii' ).
## ---------------------------------------------------------------------------

## ---- locate the project root (folder that contains src/ and sim/) -----------
get_script_dir <- function() {
  ca <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", ca[grepl("^--file=", ca)])
  if (length(f) == 0) return(getwd())
  normalizePath(dirname(f[1]))
}
ROOT <- normalizePath(file.path(get_script_dir(), ".."))
setwd(ROOT)

args <- commandArgs(trailingOnly = TRUE)
CFG <- if (length(args) >= 1) args[1] else "small"
N_WORKERS <- if (length(args) >= 2) as.integer(args[2]) else 14L

## ---- packages ---------------------------------------------------------------
suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(mvtnorm)
  library(lhs)
  library(tidyverse)
  library(parallel)
})

## ---- load the computation code ----------------------------------------------
RCPP_CACHE <- file.path(ROOT, "output", "rcpp_cache")
dir.create(RCPP_CACHE, recursive = TRUE, showWarnings = FALSE)
sourceCpp(file.path("src", "lib_funcategp_seppar.cpp"), cacheDir = RCPP_CACHE)
source(file.path("src", "lib_lmgp_final.r"))
source(file.path("src", "sim_core.R"))

## ---- fixed design constants -------------------------------------------------
P_DIM <- 3L
C_NUM <- 3L

## true-parameter scenarios (c = 3 categories, p = 3):
##   S1 : LMGP baseline
##   S2 : LMGP, weak category effect (sigma_alp_sq = 0.25)
##   S3 : LMGP, short spatial range (theta = 3 => paper's nu = 1/3), g = 0.1
##   S4 : LMGP, large nugget (g = 0.3)
##   S5 : LMGP-S truth (category-specific mu_k, sigma_eps_sq_k, theta_k, g_k)
SCENARIOS <- list(
  S1 = list(type = "lmgp", mu = 0, sigma_eps_sq = 1, sigma_alp_sq = 1,
            theta = c(1, 1, 1), g = 0.05, rho = c(1, 1, 1)),
  S2 = list(type = "lmgp", mu = 0, sigma_eps_sq = 1, sigma_alp_sq = 0.25,
            theta = c(1, 1, 1), g = 0.05, rho = c(1, 1, 1)),
  S3 = list(type = "lmgp", mu = 0, sigma_eps_sq = 1, sigma_alp_sq = 1,
            theta = c(3, 3, 3), g = 0.1, rho = c(1, 1, 1)),
  S4 = list(type = "lmgp", mu = 0, sigma_eps_sq = 1, sigma_alp_sq = 1,
            theta = c(1, 1, 1), g = 0.3, rho = c(1, 1, 1)),
  S5 = list(type = "lmgps", mu = c(0, 1, 2), sigma_eps_sq = c(1, 1.5, 2),
            sigma_alp_sq = 1,
            theta = rbind(c(1, 1, 1), c(2, 2, 2), c(0.5, 0.5, 0.5)),
            g = c(0.05, 0.1, 0.2), rho = c(1, 1, 1))
)

## ---- configuration ----------------------------------------------------------
cfg <- switch(
  CFG,
  tiny = list(scen = c("S1", "S5"), n_k = 30, rmax = 3.0, reps = 1,
              num_iter = 60, stop_early = TRUE),
  small = list(scen = names(SCENARIOS), n_k = c(30, 60), rmax = c(1.0, 3.0),
               reps = 20, num_iter = 500, stop_early = TRUE),
  big = list(scen = names(SCENARIOS), n_k = c(30, 60, 120), rmax = c(1.0, 3.0),
             reps = 100, num_iter = 500, stop_early = TRUE),
  stop("unknown cfg: ", CFG)
)
scen_list <- SCENARIOS[cfg$scen]
NUM_ITER <- cfg$num_iter
STOP_EARLY <- cfg$stop_early

## ---- build the simulation grid ----------------------------------------------
grid <- expand.grid(
  scenario = cfg$scen, n_k = cfg$n_k, rmax = cfg$rmax, rep_id = seq_len(cfg$reps),
  stringsAsFactors = FALSE
)
grid$seed <- 100000L + seq_len(nrow(grid)) * 7919L
rownames(grid) <- NULL

## ---- one replication ---------------------------------------------------------
run_one <- function(row) {
  scen_name <- row$scenario
  sc <- scen_list[[scen_name]]
  n_cate_vec <- rep(as.integer(row$n_k), C_NUM)
  set.seed(row$seed)
  dat <- tryCatch(
    if (sc$type == "lmgp") {
      sim_lmgp_data(n_cate_vec, p = P_DIM, rmax = row$rmax,
                    mu = sc$mu, sigma_eps_sq = sc$sigma_eps_sq,
                    sigma_alp_sq = sc$sigma_alp_sq, theta = sc$theta,
                    g = sc$g, rho = sc$rho, x_design = "lhs",
                    centering = "global")
    } else {
      sim_lmgp_seppar_data(n_cate_vec, p = P_DIM, rmax = row$rmax,
                    mu = sc$mu, sigma_eps_sq = sc$sigma_eps_sq,
                    sigma_alp_sq = sc$sigma_alp_sq, theta = sc$theta,
                    g = sc$g, rho = sc$rho, x_design = "lhs",
                    centering = "category")
    },
    error = function(e) NULL
  )
  if (is.null(dat)) {
    return(est_fail_df(scen_name, row$n_k, row$rmax, row$rep_id,
                       ifelse(sc$type == "lmgp", "lmgp", "lmgps")))
  }
  est <- tryCatch(
    if (sc$type == "lmgp") {
      estimate_lmgp(dat, rmax = row$rmax, num_iter = NUM_ITER,
                    stop_early = STOP_EARLY)
    } else {
      estimate_lmgp_seppar(dat, rmax = row$rmax, num_iter = NUM_ITER,
                           stop_early = STOP_EARLY)
    },
    error = function(e) NULL
  )
  if (is.null(est)) {
    return(est_fail_df(scen_name, row$n_k, row$rmax, row$rep_id,
                       ifelse(sc$type == "lmgp", "lmgp", "lmgps")))
  }
  est_to_df(est, scen_name, row$n_k, row$rmax, row$rep_id)
}

## ---- run ---------------------------------------------------------------------
t_start <- Sys.time()
rows <- split(grid, seq_len(nrow(grid)))

if (N_WORKERS > 1) {
  cl <- makePSOCKcluster(N_WORKERS)
  clusterEvalQ(cl, {
    suppressPackageStartupMessages({
      library(Rcpp); library(RcppArmadillo); library(mvtnorm)
      library(lhs); library(tidyverse)
    })
    NULL
  })
  clusterExport(cl, c("ROOT", "RCPP_CACHE"), envir = .GlobalEnv)
  clusterEvalQ(cl, {
    setwd(ROOT)
    sourceCpp(file.path("src", "lib_funcategp_seppar.cpp"), cacheDir = RCPP_CACHE)
    source(file.path("src", "lib_lmgp_final.r"))
    source(file.path("src", "sim_core.R"))
    NULL
  })
  clusterExport(cl,
                c("scen_list", "P_DIM", "C_NUM", "NUM_ITER", "STOP_EARLY", "run_one"),
                envir = .GlobalEnv)
  res_list <- clusterApplyLB(cl, rows, function(r) run_one(as.list(r)))
  stopCluster(cl)
} else {
  res_list <- lapply(rows, function(r) run_one(as.list(r)))
}

raw <- do.call(rbind, res_list)

## ---- save + summarize ---------------------------------------------------------
dir.create("output", showWarnings = FALSE)
out_rds <- file.path("output", paste0("sim_raw_", CFG, ".rds"))
saveRDS(list(raw = raw, cfg = cfg, scenarios = scen_list, grid = grid,
             elapsed = as.numeric(difftime(Sys.time(), t_start, units = "secs"))),
        file = out_rds)

cat("done:", nrow(raw), "rows; failed fits:", sum(!(raw$ok %in% TRUE)),
    "; elapsed:", round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 2),
    "min\n")

summ <- summarize_sim(raw, scen_list, c_num = C_NUM)
if (!is.null(summ)) {
  write.csv(summ, file.path("output", paste0("sim_summary_", CFG, ".csv")),
            row.names = FALSE)
  print(as.data.frame(summ), digits = 3)
}
