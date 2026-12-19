## ---------------------------------------------------------------------------
## sim_core.R
## Data generation, estimation wrappers and summaries for the LMGP simulation
## study.
##
## Before sourcing this file, the following must already be loaded:
##   - Rcpp, RcppArmadillo and the compiled C++ file lib_funcategp_seppar.cpp
##     (via sourceCpp), and lib_lmgp_final.r (via source)
##   - packages: mvtnorm, lhs, tidyverse
##
## Parameterization (follows the C++ code / lib_lmgp_final.r):
##   epsilon kernel:  Corr(eps_i, eps_i') = exp( -sum_l (x_il - x_i'l)^2 * theta_l
##                                               + g * delta_ii' )   (same category)
##   NOTE: theta_l is the inverse of the paper's nu_l, i.e. theta_l = 1 / nu_l.
##   alpha kernel:    Omega_alpha = A^T (P \otimes Phi) A with
##                    P = L L^T,  L = c_inverse_hsd(rho, c),
##                    Phi_ii' = (1 - r_ii'/rmax)_+^{(p+1)/2}  (CSK_W).
##   Model:           w = mu + C alpha + eps,  eps ~ N(0, sigma_eps_sq * Omega_eps),
##                    alpha ~ N(0, sigma_alp_sq * Omega_alpha),  C = centering matrix.
## ---------------------------------------------------------------------------

## correlation matrix P_kk' implied by rho = (theta_ks) via the cosine
## parametrization P = L L^T, L = c_inverse_hsd(rho, c)
rho_to_P <- function(rho, c) {
  L <- c_inverse_hsd(as.numeric(rho), as.integer(c))
  P <- L %*% t(L)
  (P + t(P)) / 2
}

## centering matrix: global (I - J/n) or blockwise by category
centering_matrix <- function(num_lev, type = c("global", "category")) {
  type <- match.arg(type)
  n <- sum(num_lev)
  if (type == "global") {
    return(diag(n) - matrix(1, n, n) / n)
  }
  C <- matrix(0, n, n)
  s <- 0
  for (j in seq_along(num_lev)) {
    idx <- s + seq_len(num_lev[j])
    C[idx, idx] <- diag(num_lev[j]) - matrix(1, num_lev[j], num_lev[j]) / num_lev[j]
    s <- s + num_lev[j]
  }
  C
}

## stack a scalar or a length-c vector into a length-sum(num_lev) vector
stack_by_category <- function(x, num_lev) {
  if (length(x) == 1) {
    return(rep(x, sum(num_lev)))
  }
  stopifnot(length(x) == length(num_lev))
  rep(x, times = num_lev)
}

## generate design points x (p columns in [0,1]) and category labels z
## (sorted by category, as required by block_corrM / block_inv)
sim_design <- function(n_cate_vec, p = 3, x_design = c("lhs", "uniform")) {
  x_design <- match.arg(x_design)
  num_lev <- as.integer(n_cate_vec)
  n <- sum(num_lev)
  z <- rep(seq_along(num_lev) - 1L, times = num_lev)
  X <- switch(
    x_design,
    lhs = lhs::randomLHS(n, p),
    uniform = matrix(stats::runif(n * p), ncol = p)
  )
  X <- as.matrix(X)
  storage.mode(X) <- "double"
  list(x = X, z = z, num_lev = num_lev)
}

## ---------------------------------------------------------------------------
## Data generation
## ---------------------------------------------------------------------------

## data from the LMGP model (common parameters over categories):
##   w = mu + C alpha + eps
## arguments mu, sigma_eps_sq, sigma_alp_sq, g are scalars; theta is length p;
## rho is length c*(c-1)/2.
## centering = "global" matches LMGP (lmgp_EM with using_C = TRUE);
## "category" gives the blockwise centering used by LMGP-S (lmgp_EM_seppar).
sim_lmgp_data <- function(n_cate_vec, p = 3, rmax = 3.0,
                          mu = 0, sigma_eps_sq = 1, sigma_alp_sq = 1,
                          theta = rep(1, p), g = 0.05,
                          rho = rep(1, length(n_cate_vec) * (length(n_cate_vec) - 1) / 2),
                          x_design = c("lhs", "uniform"),
                          centering = c("global", "category")) {
  x_design <- match.arg(x_design)
  centering <- match.arg(centering)
  des <- sim_design(n_cate_vec, p = p, x_design = x_design)
  X <- des$x
  z <- des$z
  num_lev <- des$num_lev
  c_num <- length(num_lev)

  Omega_eps <- block_corrM(X, as.numeric(theta), as.numeric(g), num_lev)
  Omega_alp <- sigma_alpha_inv_gen_CSK_W(X, z, as.numeric(rho), as.numeric(rmax),
                                         c_num, FALSE)
  Omega_alp <- (Omega_alp + t(Omega_alp)) / 2

  eps <- as.numeric(mvtnorm::rmvnorm(1, sigma = as.matrix(Omega_eps) * sigma_eps_sq))
  alp <- as.numeric(mvtnorm::rmvnorm(1, sigma = as.matrix(Omega_alp) * sigma_alp_sq))
  Cmat <- centering_matrix(num_lev, centering)
  y <- stack_by_category(mu, num_lev) + as.numeric(Cmat %*% alp) + eps

  list(x = X, z = z, y = y, num_lev = num_lev,
       truth = list(model = "lmgp", mu = mu, sigma_eps_sq = sigma_eps_sq,
                    sigma_alp_sq = sigma_alp_sq, theta = theta, g = g,
                    rho = rho, rmax = rmax, P = rho_to_P(rho, c_num),
                    centering = centering, x_design = x_design))
}

## data from the LMGP-S model (category-specific mu_k, sigma_eps_sq_k,
## theta_k, g_k; common sigma_alp_sq and rho):
##   theta is a c x p matrix (row k = theta for category k);
##   mu, sigma_eps_sq, g are length c vectors.
sim_lmgp_seppar_data <- function(n_cate_vec, p = 3, rmax = 3.0,
                                 mu = rep(0, length(n_cate_vec)),
                                 sigma_eps_sq = rep(1, length(n_cate_vec)),
                                 sigma_alp_sq = 1,
                                 theta = matrix(1, nrow = length(n_cate_vec), ncol = p),
                                 g = rep(0.05, length(n_cate_vec)),
                                 rho = rep(1, length(n_cate_vec) * (length(n_cate_vec) - 1) / 2),
                                 x_design = c("lhs", "uniform"),
                                 centering = c("category", "global")) {
  x_design <- match.arg(x_design)
  centering <- match.arg(centering)
  des <- sim_design(n_cate_vec, p = p, x_design = x_design)
  X <- des$x
  z <- des$z
  num_lev <- des$num_lev
  c_num <- length(num_lev)

  theta_mat <- matrix(theta, nrow = c_num, ncol = p)
  theta_vec <- as.numeric(t(theta_mat))   # category-stacked (as block_corrM_seppar expects)
  Sigma_eps <- sigma_eps_seppar(X, theta_vec, as.numeric(g),
                                as.numeric(sigma_eps_sq), num_lev, FALSE)
  Sigma_eps <- (as.matrix(Sigma_eps) + t(Sigma_eps)) / 2
  Omega_alp <- sigma_alpha_inv_gen_CSK_W(X, z, as.numeric(rho), as.numeric(rmax),
                                         c_num, FALSE)
  Omega_alp <- (Omega_alp + t(Omega_alp)) / 2

  eps <- as.numeric(mvtnorm::rmvnorm(1, sigma = Sigma_eps))
  alp <- as.numeric(mvtnorm::rmvnorm(1, sigma = as.matrix(Omega_alp) * sigma_alp_sq))
  Cmat <- centering_matrix(num_lev, centering)
  y <- stack_by_category(mu, num_lev) + as.numeric(Cmat %*% alp) + eps

  list(x = X, z = z, y = y, num_lev = num_lev,
       truth = list(model = "lmgps", mu = mu, sigma_eps_sq = sigma_eps_sq,
                    sigma_alp_sq = sigma_alp_sq, theta = theta_mat, g = g,
                    rho = rho, rmax = rmax, P = rho_to_P(rho, c_num),
                    centering = centering, x_design = x_design))
}

## ---------------------------------------------------------------------------
## Estimation wrappers
## ---------------------------------------------------------------------------

## starting values for the EM algorithm: GP per category + CGP
## (as in lib_lmgp_final.r::ini_val); fixed fallback if ini_val fails
get_cgp_start <- function(dat, fallback = NULL) {
  p <- ncol(dat$x)
  c_num <- length(dat$num_lev)
  if (is.null(fallback)) {
    fallback <- c(rep(1, p), 0.1, rep(pi / 2, c_num * (c_num - 1) / 2))
  }
  out <- tryCatch(suppressWarnings(ini_val(dat)$cgp), error = function(e) NULL)
  if (is.null(out) || any(!is.finite(out))) fallback else as.numeric(out)
}

## fit LMGP (common parameters) by EM; returns the estimates of the last EM step
estimate_lmgp <- function(dat, rmax, num_iter = 200, stop_early = TRUE,
                          cgp_start = NULL) {
  p <- ncol(dat$x)
  c_num <- length(dat$num_lev)
  if (is.null(cgp_start)) cgp_start <- get_cgp_start(dat)
  t0 <- Sys.time()
  em <- lmgp_EM(dat, num_iter = num_iter, rmax = rmax, using_C = TRUE,
                cgp_start = cgp_start, stop_early = stop_early)
  el <- em[[length(em)]]
  par1 <- el$mod_nll1$par
  list(
    estimator = "lmgp", ncates = c_num,
    mu = as.numeric(el$num_mu),
    sigma_eps_sq = as.numeric(el$num_sigmasq_eps),
    sigma_alp_sq = as.numeric(el$num_sigmasq_alp),
    theta = as.numeric(par1[1:p]),
    g = as.numeric(par1[p + 1]),
    rho = as.numeric(el$mod_nll2$par),
    n_iter = length(em),
    time = as.numeric(difftime(Sys.time(), t0, units = "secs")),
    ok = TRUE
  )
}

## fit LMGP-S (category-specific parameters) by EM
estimate_lmgp_seppar <- function(dat, rmax, num_iter = 200, stop_early = TRUE,
                                 cgp_start = NULL) {
  p <- ncol(dat$x)
  c_num <- length(dat$num_lev)
  if (is.null(cgp_start)) cgp_start <- get_cgp_start(dat)
  t0 <- Sys.time()
  em <- lmgp_EM_seppar(dat, num_iter = num_iter, rmax = rmax, using_C = TRUE,
                       cgp_start = cgp_start, stop_early = stop_early)
  el <- em[[length(em)]]
  par_mat <- t(vapply(el$ll_mod_nll1, function(z) as.numeric(z$par), numeric(p + 1)))
  list(
    estimator = "lmgps", ncates = c_num,
    mu = as.numeric(el$muhat),
    sigma_eps_sq = as.numeric(el$sigma_eps_sq),
    sigma_alp_sq = as.numeric(el$sigma_alp_sq),
    theta = par_mat[, seq_len(p), drop = FALSE],  # c x p
    g = as.numeric(par_mat[, p + 1]),
    rho = as.numeric(el$mod_nll2$par),
    n_iter = length(em),
    time = as.numeric(difftime(Sys.time(), t0, units = "secs")),
    ok = TRUE
  )
}

## ---------------------------------------------------------------------------
## Tidy tables + summaries
## ---------------------------------------------------------------------------

## parameter columns shared by the raw-estimate table and the truth table
PARAM_COLS <- c("mu", "sigma_eps_sq", "sigma_alp_sq",
                "theta1", "theta2", "theta3", "g", "P12", "P13", "P23")

## convert an estimate (output of estimate_lmgp / estimate_lmgp_seppar) to a
## data.frame with the common columns; LMGP -> one row (category = 0),
## LMGP-S -> one row per category
est_to_df <- function(est, scenario, n_k, rmax, rep_id) {
  P <- rho_to_P(est$rho, est$ncates)
  if (est$estimator == "lmgp") {
    th <- est$theta
    data.frame(
      scenario = scenario, n_k = n_k, rmax = rmax, rep = rep_id,
      estimator = est$estimator, category = 0L,
      mu = est$mu, sigma_eps_sq = est$sigma_eps_sq,
      sigma_alp_sq = est$sigma_alp_sq,
      theta1 = th[1], theta2 = th[2], theta3 = th[3], g = est$g,
      P12 = P[1, 2], P13 = P[1, 3], P23 = P[2, 3],
      n_iter = est$n_iter, time = est$time, ok = est$ok,
      stringsAsFactors = FALSE
    )
  } else {
    th <- est$theta
    data.frame(
      scenario = scenario, n_k = n_k, rmax = rmax, rep = rep_id,
      estimator = est$estimator, category = seq_len(est$ncates),
      mu = est$mu, sigma_eps_sq = est$sigma_eps_sq,
      sigma_alp_sq = est$sigma_alp_sq,
      theta1 = th[, 1], theta2 = th[, 2], theta3 = th[, 3], g = est$g,
      P12 = P[1, 2], P13 = P[1, 3], P23 = P[2, 3],
      n_iter = est$n_iter, time = est$time, ok = est$ok,
      stringsAsFactors = FALSE
    )
  }
}

## a row of NAs with the right shape (for failed fits)
est_fail_df <- function(scenario, n_k, rmax, rep_id, estimator = NA_character_) {
  out <- data.frame(
    scenario = scenario, n_k = n_k, rmax = rmax, rep = rep_id,
    estimator = estimator, category = 0L, ok = FALSE,
    n_iter = NA_real_, time = NA_real_,
    stringsAsFactors = FALSE
  )
  for (cc in PARAM_COLS) out[[cc]] <- NA_real_
  out
}

## truth table from a scenario definition (see run_sim.R for the scenarios);
## scen$type is "lmgp" or "lmgps", c_num = number of categories
truth_to_df <- function(scen_name, scen, c_num = 3L) {
  P <- rho_to_P(scen$rho, c_num)
  if (scen$type == "lmgp") {
    data.frame(
      scenario = scen_name, estimator = "lmgp", category = 0L,
      mu = scen$mu, sigma_eps_sq = scen$sigma_eps_sq,
      sigma_alp_sq = scen$sigma_alp_sq,
      theta1 = scen$theta[1], theta2 = scen$theta[2], theta3 = scen$theta[3],
      g = scen$g, P12 = P[1, 2], P13 = P[1, 3], P23 = P[2, 3],
      stringsAsFactors = FALSE
    )
  } else {
    th <- matrix(scen$theta, nrow = c_num)
    data.frame(
      scenario = scen_name, estimator = "lmgps", category = seq_len(c_num),
      mu = scen$mu, sigma_eps_sq = scen$sigma_eps_sq,
      sigma_alp_sq = scen$sigma_alp_sq,
      theta1 = th[, 1], theta2 = th[, 2], theta3 = th[, 3],
      g = scen$g, P12 = P[1, 2], P13 = P[1, 3], P23 = P[2, 3],
      stringsAsFactors = FALSE
    )
  }
}

## summarize raw estimates against the truth: bias, SD, RMSE, MC s.e. of bias
## (only successful fits, raw$ok == TRUE, are used)
summarize_sim <- function(raw, scen_list, c_num = 3L) {
  raw <- raw[raw$ok %in% TRUE, , drop = FALSE]
  if (nrow(raw) == 0) {
    return(NULL)
  }
  tr <- do.call(rbind, lapply(names(scen_list),
                              function(s) truth_to_df(s, scen_list[[s]], c_num)))
  raw_long <- tidyr::pivot_longer(raw, cols = dplyr::all_of(PARAM_COLS),
                                  names_to = "parameter", values_to = "estimate")
  tr_long <- tidyr::pivot_longer(tr, cols = dplyr::all_of(PARAM_COLS),
                                 names_to = "parameter", values_to = "truth")
  d <- dplyr::left_join(raw_long, tr_long,
                        by = c("scenario", "estimator", "category", "parameter"))
  d <- dplyr::group_by(d, scenario, estimator, category, parameter, n_k, rmax)
  dplyr::summarise(
    d,
    n_ok = dplyr::n(),
    mean_est = mean(estimate),
    bias = mean(estimate - truth),
    sd = stats::sd(estimate),
    rmse = sqrt(mean((estimate - truth)^2)),
    mc_se_bias = stats::sd(estimate) / sqrt(dplyr::n()),
    .groups = "drop"
  )
}

