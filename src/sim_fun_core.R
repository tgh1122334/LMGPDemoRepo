## ---------------------------------------------------------------------------
## sim_fun_core.R
## Function-level simulation utilities for LMGP.
##
## Representation (same as the paper):
##   quantile function  Q(p) = Gamma(p) %*% beta   (p in (0,1))
##   Gamma : I-spline design matrix (1 intercept + df = 19 I-spline bases,
##           so d = 20 spline coefficients == 20 SVD components)
##   The spline coefficient matrix B (n x d) is decomposed by SVD:
##   Vhat are the right singular vectors of the training B, and W = B Vhat;
##   LMGP is fitted to the first d0 columns of W, where d0 is chosen by the
##   cumulative singular-value proportion.
##
## Requires (loaded/sourced before):
##   Rcpp / RcppArmadillo + compiled lib_funcategp_seppar.cpp,
##   lib_lmgp_final.r, sim_core.R, lib_funmetrics.R,
##   packages: MICsplines, mvtnorm, lhs, MASS
## ---------------------------------------------------------------------------

## I-spline design matrix Gamma (n_grid x d) on p in [0, 1]; d = df + 1
build_isfun_basis <- function(df = 19, n_grid = 1000) {
  vec_p <- seq(0, 1, length.out = n_grid)
  bas <- MICsplines::MIC.splines.basis.fast(
    x = vec_p, df = df, knots = NULL, boundary.knots = NULL,
    type = "Is", degree = 3, delta = 0.001, eq.alloc = FALSE
  )
  Gamma <- cbind(1, bas$mat)
  list(vec_p = vec_p, Gamma = Gamma, df = df, d = ncol(Gamma))
}

## fixed orthogonal d x d matrix (Haar: QR of a standard normal matrix)
make_fixed_V <- function(d = 20, seed = 20250101) {
  old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  set.seed(seed)
  Z <- matrix(stats::rnorm(d * d), d, d)
  qrz <- qr(Z)
  V <- qr.Q(qrz)
  sgn <- ifelse(diag(qr.R(qrz)) < 0, -1, 1)
  V <- sweep(V, 2, sgn, "*")
  if (!is.null(old)) assign(".Random.seed", old, envir = globalenv())
  V
}

## mean spline coefficients beta_bar: constrained (nonnegative) I-spline fit
## (clse) of a monotone target quantile function, plus a small offset on the
## spline coefficients so that the true beta's are bounded away from zero
## (limits the negative coefficient truncation in the simulation).
make_beta_bar <- function(Gamma, vec_p, target = c("linear", "lognormal"),
                          offset = 0.05, intercept_shift = 0.5) {
  target <- match.arg(target)
  q_target <- switch(
    target,
    linear = 0.25 + 1.9 * vec_p,
    lognormal = exp(0.3 * stats::qnorm(pmin(pmax(vec_p, 1e-4), 1 - 1e-4)))
  )
  dat.obj <- list(y = q_target, mat = Gamma,
                  lam = c(0, rep(1, ncol(Gamma) - 1)))
  fit <- tryCatch(MICsplines::clse(dat.obj = dat.obj), error = function(e) NULL)
  if (is.null(fit)) {
    beta <- qr.solve(Gamma, q_target)
    beta[-1] <- pmax(beta[-1], 0)
  } else {
    beta <- as.numeric(fit$beta.vec)
  }
  beta[-1] <- beta[-1] + offset
  beta[1] <- beta[1] + intercept_shift   # keep the quantile function positive
  beta
}

## per-component true parameters for the d components:
## theta_j, g_j, rho_j vary with j (fixed seed draws); lambda_j decays with j
make_fun_truth <- function(d = 20, p = 3, c_num = 3,
                           sigma_eps_sq = 1, sigma_alp_sq = 1,
                           lambda_delta = 0.0025, lambda_decay = 0.85,
                           theta_range = c(0.5, 2.0),
                           g_range = c(0.02, 0.2),
                           rho_range = c(0.4, 2.6),
                           seed = 20250102) {
  old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  set.seed(seed)
  theta <- matrix(stats::runif(d * p, theta_range[1], theta_range[2]), nrow = d)
  g <- stats::runif(d, g_range[1], g_range[2])
  nrho <- c_num * (c_num - 1) / 2
  rho <- matrix(stats::runif(d * nrho, rho_range[1], rho_range[2]), nrow = d)
  lambda <- lambda_delta * lambda_decay^(seq_len(d) - 1)
  if (!is.null(old)) assign(".Random.seed", old, envir = globalenv())
  list(d = d, p = p, c_num = c_num, theta = theta, g = g, rho = rho,
       lambda = lambda, sigma_eps_sq = sigma_eps_sq,
       sigma_alp_sq = sigma_alp_sq,
       theta_range = theta_range, g_range = g_range, rho_range = rho_range,
       lambda_delta = lambda_delta, lambda_decay = lambda_decay, seed = seed)
}

## simulate the d LMGP outcomes W (n x d) from the per-component truth:
##   w_{ij} = mu_j + (C alpha_j)_i + eps_{ij}
##   eps_j ~ N(0, lambda_j sigma_eps_sq Omega_eps(theta_j, g_j))
##   alp_j ~ N(0, lambda_j sigma_alp_sq Omega_alp(rho_j, rmax))
sim_W_lmgp <- function(x, z, num_lev, truth, rmax = 3.0, mu_w = NULL,
                       centering = "global") {
  n <- nrow(x)
  d <- truth$d
  Cmat <- centering_matrix(num_lev, centering)
  W <- matrix(0, n, d)
  for (j in seq_len(d)) {
    Omega_eps <- block_corrM(x, as.numeric(truth$theta[j, ]), truth$g[j], num_lev)
    Omega_alp <- sigma_alpha_inv_gen_CSK_W(x, z, as.numeric(truth$rho[j, ]),
                                           rmax, truth$c_num, FALSE)
    Omega_alp <- (Omega_alp + t(Omega_alp)) / 2
    eps <- as.numeric(mvtnorm::rmvnorm(
      1, sigma = as.matrix(Omega_eps) * truth$lambda[j] * truth$sigma_eps_sq))
    alp <- as.numeric(mvtnorm::rmvnorm(
      1, sigma = as.matrix(Omega_alp) * truth$lambda[j] * truth$sigma_alp_sq))
    W[, j] <- (if (is.null(mu_w)) 0 else mu_w[j]) + as.numeric(Cmat %*% alp) + eps
  }
  W
}

## a full function-level data set:
##   design x/z  ->  W (n x d)  ->  B = W V^T  ->  beta (negative spline coefs
##   truncated to 0)  ->  Q_true (n x n_grid)
sim_fun_data <- function(n_cate_vec, truth, V, basis, beta_bar, rmax = 3.0,
                         p = 3, x_design = "lhs") {
  des <- sim_design(n_cate_vec, p = p, x_design = x_design)
  x <- des$x
  z <- des$z
  num_lev <- des$num_lev
  mu_w <- as.numeric(beta_bar %*% V)
  W <- sim_W_lmgp(x, z, num_lev, truth, rmax = rmax, mu_w = mu_w)
  B <- W %*% t(V)
  trunc_rate <- mean(B[, -1] < 0)
  B_trunc <- B
  B_trunc[, -1] <- pmax(B_trunc[, -1], 0)
  Q_true <- B_trunc %*% t(basis$Gamma)
  list(x = x, z = z, num_lev = num_lev, W = W, B = B, B_trunc = B_trunc,
       Q_true = Q_true, mu_w = mu_w, trunc_rate = trunc_rate,
       truth = truth, V = V, rmax = rmax)
}

## fit LMGP to one column j (training data) and predict the test configurations
## returns the parameter estimates and the predicted test values w_hat
fit_predict_col <- function(x_tr, z_tr, num_lev_tr, y_tr,
                            x_te, z_te, num_lev_te,
                            rmax = 3.0, num_iter = 200, stop_early = TRUE) {
  p <- ncol(x_tr)
  dat_tr <- list(x = x_tr, z = z_tr, y = as.numeric(y_tr), num_lev = num_lev_tr)
  dat_te <- list(x = x_te, z = z_te, y = rep(0, nrow(x_te)), num_lev = num_lev_te)
  cgp_start <- get_cgp_start(dat_tr)
  t0 <- Sys.time()
  em <- lmgp_EM(dat_tr, num_iter = num_iter, rmax = rmax, using_C = TRUE,
                cgp_start = cgp_start, stop_early = stop_early)
  el <- em[[length(em)]]
  est <- list(
    mu = as.numeric(el$num_mu),
    sigma_eps_sq = as.numeric(el$num_sigmasq_eps),
    sigma_alp_sq = as.numeric(el$num_sigmasq_alp),
    theta = as.numeric(el$mod_nll1$par[1:p]),
    g = as.numeric(el$mod_nll1$par[p + 1]),
    rho = as.numeric(el$mod_nll2$par),
    n_iter = length(em),
    time = as.numeric(difftime(Sys.time(), t0, units = "secs"))
  )
  w_hat <- predict_lmgp_EM(el, dat_tr, dat_te, rmax = rmax)
  list(est = est, w_hat = as.numeric(w_hat))
}

## reconstruct the predicted quantile curves for the test configurations:
##   beta_hat = w_hat %*% t(V[, 1:d0]); negative spline coefs -> 0
##   Q_hat = beta_hat %*% t(Gamma)
reconstruct_Q <- function(w_hat, V, d0, Gamma) {
  w_hat <- as.matrix(w_hat)
  beta <- w_hat %*% t(V[, seq_len(d0), drop = FALSE])
  beta[, -1] <- pmax(beta[, -1], 0)
  list(beta = beta, Q = beta %*% t(Gamma))
}

## EL1 between true and predicted quantile curves (rows of Q matrices);
## same metric as in the paper (lib_funmetrics.R::KS_dist_L1)
fun_el1 <- function(Q_true, Q_hat, vec_p) {
  n <- nrow(Q_true)
  vapply(seq_len(n), function(i) {
    KS_dist_L1(Q_true[i, ], vec_p, Q_hat[i, ], vec_p)
  }, numeric(1))
}

## trapezoid weights for integration over a sorted grid p:
##   integral f(p) dp ~ sum(w * f)
trapezoid_weights <- function(vec_p) {
  m <- length(vec_p)
  w <- numeric(m)
  h <- diff(vec_p)
  w[-m] <- w[-m] + h / 2
  w[-1] <- w[-1] + h / 2
  w
}

## function-distance norms between true and predicted quantile curves (rows of
## Q matrices); all are norms of the function difference d(p) = Q_hat - Q_true:
##   l1      = integral |d(p)| dp             (= EL1 = 1-Wasserstein)
##   l2      = sqrt( integral d(p)^2 dp )     (= 2-Wasserstein)
##   sup     = max_p |d(p)|
##   l1_rel  = l1 / (max(Q_true) - min(Q_true))
##   l2_rel  = l2 / sqrt( integral Q_true^2 dp )       (||d||_2 / ||Q||_2)
##   l1_qrel = l1 / integral Q_true dp                 (||d||_1 / ||Q||_1)
##   sup_rel = sup / max(Q_true)
fun_norms <- function(Q_true, Q_hat, vec_p) {
  w <- trapezoid_weights(vec_p)
  Q_true <- as.matrix(Q_true)
  D <- as.matrix(Q_hat) - Q_true
  l1 <- as.numeric(abs(D) %*% w)
  l2 <- sqrt(as.numeric((D^2) %*% w))
  sup <- apply(abs(D), 1, max)
  rng <- apply(Q_true, 1, function(v) max(v) - min(v))
  nrm2 <- sqrt(as.numeric((Q_true^2) %*% w))
  nrm1 <- as.numeric(Q_true %*% w)          # Q_true > 0 in our simulation
  mx <- apply(abs(Q_true), 1, max)
  data.frame(l1 = l1, l2 = l2, sup = sup,
             l1_rel = l1 / rng, l2_rel = l2 / nrm2,
             l1_qrel = l1 / nrm1, sup_rel = sup / mx)
}

## truth table for components j = 1..d0 (long format for bias summaries)
truth_fun_par_df <- function(truth, d0, mu_w) {
  j <- seq_len(d0)
  data.frame(
    j = j,
    mu = mu_w[j],
    sigma_eps_sq = truth$lambda[j] * truth$sigma_eps_sq,
    sigma_alp_sq = truth$lambda[j] * truth$sigma_alp_sq,
    theta1 = truth$theta[j, 1], theta2 = truth$theta[j, 2],
    theta3 = truth$theta[j, 3], g = truth$g[j],
    rho1 = truth$rho[j, 1], rho2 = truth$rho[j, 2], rho3 = truth$rho[j, 3],
    stringsAsFactors = FALSE
  )
}

## estimates (list from fit_predict_col, for j = 1..d0) -> wide data.frame
est_fun_par_df <- function(est_list, d0, rep_id) {
  rows <- lapply(seq_len(d0), function(j) {
    e <- est_list[[j]]
    data.frame(
      rep = rep_id, j = j,
      mu = e$mu, sigma_eps_sq = e$sigma_eps_sq,
      sigma_alp_sq = e$sigma_alp_sq,
      theta1 = e$theta[1], theta2 = e$theta[2], theta3 = e$theta[3],
      g = e$g, rho1 = e$rho[1], rho2 = e$rho[2], rho3 = e$rho[3],
      n_iter = e$n_iter, time = e$time, stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}
