## @knitr methods
library(Rcpp)
library(glmnet)
library(rare)
library(Matrix)
source("rare.group.R")
#sourceCpp("AB_compute.cpp")
#sourceCpp("oursolver_copy.cpp")
source("original_knife.R")
Rcpp::sourceCpp("kernel_rare_polynomial.cpp")

# Add custom functions from my_method.Rmd
tree.matrix <- function(hc) {
  p <- nrow(hc$merge) + 1
  n_interior <- nrow(hc$merge)
  A_i <- c(as.list(seq(p)), sapply(seq(n_interior), function(x) find.leaves(x, hc$merge)))
  A_j <- sapply(seq(length(A_i)), function(x) rep(x, len=length(A_i[[x]])))
  A <- sparseMatrix(i = unlist(A_i), j = unlist(A_j), x = rep(1, len=length(unlist(A_i))))
  A
}

find.leaves <- function(ind, merge) {
  n_interior <- nrow(merge)
  stopifnot(ind >= -n_interior - 1 & ind <= n_interior)
  c(find_leaves(ind, merge)) # return as vector
}


find_leaves <- function(ind, merge) {
  .Call('_rare_find_leaves', PACKAGE = 'rare', ind, merge)
}

############################ Paralleled version of Polynomial ######################################
# at top of method_functions.R (once)
library(future)
library(future.apply)


############################ Polynomial (parallel over lambda1 × lambda2) ######################
# keep once at top of file:
# library(future)
# library(future.apply)

name_and_flatten <- function(fit, A_tilde, p, lambda1, lambda2) {
  stopifnot(is.list(fit$w), is.list(fit$alpha), is.list(fit$gamma) || is.null(fit$gamma))
  
  # names come from input grids
  outer_names <- sprintf("lambda1=%.6g", as.numeric(lambda1))
  inner_names <- sprintf("lambda2=%.6g", as.numeric(lambda2))
  
  A_tilde <- as.matrix(A_tilde)
  
  # ---- Project weights to feature space (β) and name columns by lambda2 ----
  w_proj <- vector("list", length(fit$w))      # each p × n_lambda2
  for (i in seq_along(fit$w)) {
    WT <- fit$w[[i]]                 # |T| × n_lambda2 (tree space)
    if (!is.null(WT)) {
      Wp <- A_tilde %*% WT           # p × n_lambda2
      if (ncol(Wp) == length(inner_names)) colnames(Wp) <- inner_names
      w_proj[[i]] <- Wp
    } else {
      w_proj[[i]] <- NULL
    }
  }
  names(w_proj) <- outer_names
  
  # ---- Name alpha the same way ----
  for (i in seq_along(fit$alpha)) {
    AL <- fit$alpha[[i]]
    if (!is.null(AL) && ncol(AL) == length(inner_names)) {
      colnames(AL) <- inner_names
      fit$alpha[[i]] <- AL
    }
  }
  names(fit$alpha) <- outer_names
  
  # ---- gamma_named mirrors original tree-space weights (res$w), named like w_named ----
  gamma_named <- vector("list", length(fit$w))
  super_sup_named<-vector("list", length(fit$w))
  for (i in seq_along(fit$w)) {
    WT <- fit$w[[i]]                 # |T| × n_lambda2
    if (!is.null(WT) && ncol(WT) == length(inner_names)) colnames(WT) <- inner_names
    gamma_named[[i]] <- WT
    super_sup_named[[i]]<-as.integer(WT != 0)
  }
  names(gamma_named) <- outer_names
  names(super_sup_named) <- outer_names
  
  # ---- support from projected weights (feature space) ----
  support <- vector("list", length(w_proj))
  names(support) <- outer_names
  for (i in seq_along(w_proj)) {
    Wp <- w_proj[[i]]     # p × n_lambda2
    if (is.null(Wp)) { support[[i]] <- NULL; next }
    SUP <- matrix(0L, nrow = p, ncol = ncol(Wp))
    for (t in seq_len(ncol(Wp))) {
      SUP[, t] <- as.integer(as.numeric(Wp[, t]) != 0)
    }
    colnames(SUP) <- colnames(Wp)
    support[[i]] <- SUP
  }
  
  list(
    w_named     = w_proj,       # list over lambda1; each p × n_lambda2
    alpha_named = fit$alpha,    # list over lambda1; each n × n_lambda2
    gamma_named = gamma_named,  # list over lambda1; each |T| × n_lambda2 (tree-space)
    support     = support       # list over lambda1; each p × n_lambda2 (0/1)
  )
}

# Like name_and_flatten_single_lam, but also names tree-space weights W_T
name_and_flatten_single_lam_superset <- function(W_p, lambda2, p, alpha = NULL, W_T = NULL) {
  stopifnot(is.matrix(W_p), length(lambda2) == ncol(W_p))
  inner_names <- sprintf("lambda2=%.6g", as.numeric(lambda2))
  colnames(W_p) <- inner_names
  
  # Name alpha (if provided)
  if (!is.null(alpha)) {
    if (is.matrix(alpha) && ncol(alpha) == length(lambda2)) {
      colnames(alpha) <- inner_names
    }
  }
  
  # Name tree-space weights W_T the same way as W_p (if provided)
  if (!is.null(W_T)) {
    if (is.matrix(W_T) && ncol(W_T) == length(lambda2)) {
      colnames(W_T) <- inner_names
    }
  }
  
  # Build support for each lambda2 column (from feature-space W_p)
  SUP <- matrix(0L,nrow = p, ncol = ncol(W_p))
  for (t in seq_len(ncol(W_p))) {
    wv <- as.numeric(W_p[, t])
    z  <- which(wv == 0)
    SUP[, t] <- as.integer(wv != 0)
  }
  colnames(SUP) <- inner_names
  
  SUPER_SUP <- NULL
  if (!is.null(W_T) && is.matrix(W_T)) {
    SUPER_SUP <- matrix(as.integer(W_T != 0),nrow = nrow(W_T), ncol = ncol(W_T),dimnames = list(rownames(W_T), colnames(W_T)))
    if (is.null(colnames(SUPER_SUP)) && ncol(W_T) == length(lambda2)) {
      colnames(SUPER_SUP) <- inner_names
    }
  }
  
  if (!is.null(alpha)){
    list(
      w_named      = W_p,        # feature-space β (p × nlam2)
      alpha_named  = alpha,      # n × nlam2
      super_coeff  = W_T,        # tree-space weights (|T| × nlam2), named like w_named
      super_support=SUPER_SUP,
      support      = SUP
    )
  }else{
    list(
      w_named      = W_p,        # feature-space β (p × nlam2)
      super_coeff  = W_T,        # tree-space weights (|T| × nlam2), named like w_named
      super_support=SUPER_SUP,
      support      = SUP
    )
  }
  
}


############################ Paralleled version of Polynomial (λ2-parallel) ######################
# keep these once at top of file:
# library(future)
# library(future.apply)

polynomial <- new_method("polynomial", "polynomial", method = function(model, draw) {
  # --- build A_tilde and prepare X %*% A_tilde ---
  A_tilde <- tree.matrix(model$hc)
  print(draw)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  #print(A_tilde)
  A_tilde <- as.matrix(A_tilde)
  X_aggr <- model$X %*% A_tilde
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  print(X_aggr)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(1, 7, length.out = 100))    # adjust as you like
  deg       <- 2
  c0        <- 1
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
	Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))

      lam2j <- lam2_seq[j]
      res <- knife_algorithm_polynomial_once(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j,         # still a *vector* (length 1) per your API
        degree   = deg,
        coef0    = c0
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_T   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # |T| × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  
  # project back to original p features
  W_p <- A_tilde %*% W_T                                  # p × nlam2
  
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p     = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T     = as.matrix(W_T)
  )
  #print(list(list(nf$super_support)))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff=list(nf$super_coeff),
    super_sup = list(nf$super_support),    # T × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})

########################### New polynomial: updated penalty and used weighted lasso instead of stepwise decrease ###################

polynomial_new <- new_method("polynomial_new", "polynomial_new", method = function(model, draw) {
  # --- build A_tilde and prepare X %*% A_tilde ---
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  #print(A_tilde)
  A_tilde <- as.matrix(A_tilde)
  weights<- colSums(A_tilde)
  #weights[ncol(A_tilde)]<-0.5
  #weights<-1/(colSums(A_tilde))**(0.3)
  
  X_aggr <- model$X %*% A_tilde
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_vals  <- exp(seq(5, 10, length.out = 100))    # adjust as you like
  # mu=0 means we only use weights, mu=1 means we only use flat L1
  mu_vals<-seq(0, 1, length.out = 8)
  #mu_vals<-c(0)
  deg       <- 2
  c0        <- 1
  
  grid <- expand.grid(mu_idx = seq_along(mu_vals),
                      lam_idx = seq_along(lam2_vals),
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  
  # ---------- keep nodes from over-threading ----------
  # (very important on Rhino to avoid oversubscription)
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1)
  }
  Sys.setenv(OMP_NUM_THREADS = "1")
  
  # ---------- one job per (mu, λ2) ----------
  jobs <- future_lapply(
    seq_len(nrow(grid)),
    function(ii) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
        Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))
      
      i <- grid$mu_idx[ii]
      j <- grid$lam_idx[ii]
      mu_val    <- mu_vals[i]
      lambda2_v <- lam2_vals[j]
      res <- knife_algorithm_polynomial_new(
        X        = X_aggr,
        Y        = y,
        A_tilde  = A_tilde,
        lambda1  = lambda1,
        weights  = weights,
        lambda2  = lambda2_v,         # still a *vector* (length 1) per your API
        mu       = mu_val,
        degree   = deg,
        coef0    = c0
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # Each is a list of length 1 (because nmu=1), each element is matrix with 1 column
      list(
        mu_idx  = i,
        lam_idx = j,
        gamma   = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  ## Collect per mu into big matrices with inner names "lambda2=..."
  Tn <- ncol(A_tilde)                   # number of tree columns
  lam_names <- sprintf("lambda2=%.6g", lam2_vals)
  
  gamma_by_mu <- setNames(vector("list", length(mu_vals)), sprintf("mu=%.6g", mu_vals))
  alpha_by_mu <- setNames(vector("list", length(mu_vals)), sprintf("mu=%.6g", mu_vals))
  
  for (i in seq_along(mu_vals)) {
    sel <- vapply(jobs, function(z) z$mu_idx == i, logical(1))
    Ji  <- jobs[sel]
    ord <- order(vapply(Ji, `[[`, integer(1), "lam_idx"))
    Ji  <- Ji[ord]
    
    G <- do.call(cbind, lapply(Ji, `[[`, "gamma"))
    A <- do.call(cbind, lapply(Ji, `[[`, "alpha"))
    if (!is.null(G)) colnames(G) <- lam_names
    if (!is.null(A)) colnames(A) <- lam_names
    
    ## Ensure base matrices with correct dims even if empty
    if (is.null(G)) G <- matrix(NA_real_, nrow = Tn, ncol = 0)
    if (is.null(A)) A <- matrix(NA_real_, nrow = n,  ncol = 0)
    
    gamma_by_mu[[i]] <- G
    alpha_by_mu[[i]] <- A
  }
  
  ## Project TREE-space gamma -> FEATURE-space beta; build supports.
  ## Use outer names "mu=..." and inner names "lambda2=..."
  outer_names <- names(gamma_by_mu)
  w_by_mu     <- vector("list", length(gamma_by_mu))
  sup_by_mu   <- vector("list", length(gamma_by_mu))
  names(w_by_mu)   <- outer_names
  names(sup_by_mu) <- outer_names
  
  for (i in seq_along(gamma_by_mu)) {
    WT <- gamma_by_mu[[i]]                 # |T| × nlam2
    WP <- A_tilde %*% WT                   # p × nlam2
    colnames(WP) <- lam_names
    w_by_mu[[i]] <- WP
    
    SUP <- matrix(0L, nrow = p, ncol = ncol(WP))
    if (ncol(WP) > 0) {
      for (t in seq_len(ncol(WP))) SUP[, t] <- as.integer(as.numeric(WP[, t]) != 0)
      colnames(SUP) <- lam_names
    }
    sup_by_mu[[i]] <- SUP
  }
  
  ## Name alpha the same way (outer "mu=...", inner "lambda2=...")
  alpha_named <- alpha_by_mu
  for (i in seq_along(alpha_named)) if (ncol(alpha_named[[i]]) > 0) colnames(alpha_named[[i]]) <- lam_names
  
  ## Final return (match your other kernel methods: beta/alpha/super_sup/support)
  list(
    beta      = w_by_mu,         # list over mu; each p × nlam2, cols "lambda2=..."
    alpha     = alpha_named,     # list over mu; each n × nlam2, cols "lambda2=..."
    super_sup = gamma_by_mu,     # list over mu; each |T| × nlam2, cols "lambda2=..."
    support   = sup_by_mu        # list over mu; each p × nlam2 (0/1), cols "lambda2=..."
  )
})


########################### New stepwise polynomial: only updated penalty, still used stepwise gradient decrease for knife ###################

polynomial_new_stepwise <- new_method("polynomial_new_stepwise", "polynomial_new_stepwise", method = function(model, draw) {
  # --- build A_tilde and prepare X %*% A_tilde ---
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  #print(A_tilde)
  A_tilde <- as.matrix(A_tilde)
  weights<- colSums(A_tilde)
  
  X_aggr <- model$X %*% A_tilde
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_vals  <- exp(seq(5, 8, length.out = 50))    # adjust as you like
  mu_vals<-seq(0, 1, length.out = 8)
  deg       <- 2
  c0        <- 1
  
  grid <- expand.grid(mu_idx = seq_along(mu_vals),
                      lam_idx = seq_along(lam2_vals),
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  
  # ---------- keep nodes from over-threading ----------
  # (very important on Rhino to avoid oversubscription)
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1)
  }
  Sys.setenv(OMP_NUM_THREADS = "1")
  
  # ---------- one job per (mu, λ2) ----------
  jobs <- future_lapply(
    seq_len(nrow(grid)),
    function(ii) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
        Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))
      #cat("get 1","\n")
      i <- grid$mu_idx[ii]
      j <- grid$lam_idx[ii]
      mu_val    <- mu_vals[i]
      lambda2_v <- lam2_vals[j]
      res <- knife_algorithm_polynomial_new_stepwise(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        weights  = weights,
        lambda2  = lambda2_v,         # still a *vector* (length 1) per your API
        mu       = mu_val,
        degree   = deg,
        coef0    = c0
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      #cat("get 2","\n")
      # Each is a list of length 1 (because nmu=1), each element is matrix with 1 column
      list(
        mu_idx  = i,
        lam_idx = j,
        gamma   = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  #cat("get 3","\n")
  ## Collect per mu into big matrices with inner names "lambda2=..."
  Tn <- ncol(A_tilde)                   # number of tree columns
  lam_names <- sprintf("lambda2=%.6g", lam2_vals)
  
  gamma_by_mu <- setNames(vector("list", length(mu_vals)), sprintf("mu=%.6g", mu_vals))
  alpha_by_mu <- setNames(vector("list", length(mu_vals)), sprintf("mu=%.6g", mu_vals))
  cat("get 4","\n")
  for (i in seq_along(mu_vals)) {
    sel <- vapply(jobs, function(z) z$mu_idx == i, logical(1))
    Ji  <- jobs[sel]
    ord <- order(vapply(Ji, `[[`, integer(1), "lam_idx"))
    Ji  <- Ji[ord]
    
    G <- do.call(cbind, lapply(Ji, `[[`, "gamma"))
    A <- do.call(cbind, lapply(Ji, `[[`, "alpha"))
    if (!is.null(G)) colnames(G) <- lam_names
    if (!is.null(A)) colnames(A) <- lam_names
    
    ## Ensure base matrices with correct dims even if empty
    if (is.null(G)) G <- matrix(NA_real_, nrow = Tn, ncol = 0)
    if (is.null(A)) A <- matrix(NA_real_, nrow = n,  ncol = 0)
    
    gamma_by_mu[[i]] <- G
    alpha_by_mu[[i]] <- A
  }
  cat("get 5","\n")
  ## Project TREE-space gamma -> FEATURE-space beta; build supports.
  ## Use outer names "mu=..." and inner names "lambda2=..."
  outer_names <- names(gamma_by_mu)
  w_by_mu     <- vector("list", length(gamma_by_mu))
  sup_by_mu   <- vector("list", length(gamma_by_mu))
  names(w_by_mu)   <- outer_names
  names(sup_by_mu) <- outer_names
  cat("get 6","\n")
  for (i in seq_along(gamma_by_mu)) {
    WT <- gamma_by_mu[[i]]                 # |T| × nlam2
    WP <- A_tilde %*% WT                   # p × nlam2
    colnames(WP) <- lam_names
    w_by_mu[[i]] <- WP
    
    SUP <- matrix(0L, nrow = p, ncol = ncol(WP))
    if (ncol(WP) > 0) {
      for (t in seq_len(ncol(WP))) SUP[, t] <- as.integer(as.numeric(WP[, t]) != 0)
      colnames(SUP) <- lam_names
    }
    sup_by_mu[[i]] <- SUP
  }
  cat("get 7","\n")
  ## Name alpha the same way (outer "mu=...", inner "lambda2=...")
  alpha_named <- alpha_by_mu
  for (i in seq_along(alpha_named)) if (ncol(alpha_named[[i]]) > 0) colnames(alpha_named[[i]]) <- lam_names
  cat("get 8","\n")
  ## Final return (match your other kernel methods: beta/alpha/super_sup/support)
  list(
    beta      = w_by_mu,         # list over mu; each p × nlam2, cols "lambda2=..."
    alpha     = alpha_named,     # list over mu; each n × nlam2, cols "lambda2=..."
    super_sup = gamma_by_mu,     # list over mu; each |T| × nlam2, cols "lambda2=..."
    support   = sup_by_mu        # list over mu; each p × nlam2 (0/1), cols "lambda2=..."
  )
  cat("get 9","\n")
})


################# Helper function for KRR to find its lambda range
krr <- function(x, y, kernel, lambda) {
  X <- as.matrix(x)
  y <- as.numeric(y)
  K <- kernel(X)                     # n x n Gram matrix
  n <- nrow(K)
  
  # Solve (K + λI) α = y  using Cholesky for stability
  L <- chol(K + (2*n*lambda) * diag(n))
  alpha <- backsolve(L, forwardsolve(t(L), y))
  
  structure(list(x = X, y = y, kernel = kernel, lambda = lambda, alpha = alpha),
            class = "krr_like")
}

alpha <- function(object) {
  if (inherits(object, "krr_like")) return(object$alpha)
  stop("alpha() not defined for object of class: ", paste(class(object), collapse = "/"))
}

predict.krr_like <- function(object, newdata = NULL) {
  if (is.null(newdata)) newdata <- object$x  # in-sample fitted values
  Knew <- object$kernel(as.matrix(newdata), object$x)  # K(new, train)
  drop(Knew %*% object$alpha)
}

############ Oracle polynomial KRR: knows both the true groups and the true support ############
oracle_polynomial <-new_method("oracle_polynomial", "oracle_polynomial", method = function(model, draw) {
  X_use<-as.matrix(model$X.active)
  y <- as.numeric(draw)
  cat("norm of true y is", sqrt(sum(y^2)),"\n")
  poly2Kernel <- function(x, y = NULL) {
    if (is.null(y)) y <- x
    x <- as.matrix(x)
    y <- as.matrix(y)
    K <- tcrossprod(x, y)
    K <- (K + 1)^2
    return(K)
  }
  class(poly2Kernel) <- "kernel"
  lam_grid <- exp(seq(5,-5,length=50))
  
  fits <- lapply(lam_grid, function(lam) krr(x = X_use, y = y, kernel = poly2Kernel, lambda = lam))
  
  alpha_mat <- do.call(cbind, lapply(fits, function(f) as.numeric(alpha(f))))
  colnames(alpha_mat) <- sprintf("lambda=%.6g", lam_grid)
  
  yhat_mat <- sapply(fits, function(f) as.numeric(predict(f, newdata = X_use)))
  colnames(yhat_mat) <- sprintf("lambda=%.6g", lam_grid)
  
  resid_mat <- sweep(yhat_mat, 1, y, FUN = "-")
  yhat_l2   <- sqrt(colSums(resid_mat^2))
  names(yhat_l2) <- colnames(yhat_mat)
  print(yhat_l2)
  
  support<-model$support
  beta<-model$beta
  group.agg <- model$groups
  group.agg <- list(group.agg)
  support <- list(support)
  #print(list(alpha_mat))
  list(beta=list(beta),alpha=list(alpha_mat), yhat=list(yhat_mat), group.agg = group.agg, support = support)
})


############ helper function to identify the super_sup from membership_assign ###############
.col_keys <- function(M) {
  if (inherits(M, "CsparseMatrix")) {
    M <- as(M, "dgCMatrix")
    p <- M@p; i <- M@i; x <- M@x
    nc <- ncol(M)
    keys <- character(nc)
    for (j in seq_len(nc)) {
      rng <- if (p[j] < p[j + 1]) (p[j] + 1L):(p[j + 1L]) else integer(0)
      if (length(rng)) {
        # encode as "row:value" pairs to distinguish non-binary columns too
        pairs <- paste0(i[rng] + 1L, ":", formatC(x[rng], digits = 16, format = "g"))
        keys[j] <- paste0(length(pairs), "|", paste(pairs, collapse = ","))
      } else {
        # truly all-zero column
        keys[j] <- "0|"
      }
    }
    keys
  } else {
    apply(as.matrix(M), 2, function(col)
      paste0(length(col), "|", paste(formatC(col, digits = 16, format = "g"), collapse = ",")))
  }
}

match_columns_in_membership <- function(membership_assign, A_tilde) {
  keys_M <- .col_keys(membership_assign)
  keys_A <- .col_keys(A_tilde)
  
  exists <- keys_A %in% keys_M
  idx    <- match(keys_A, keys_M)  # NA when no match
  
  list(
    exists_in_membership = exists,
    match_index          = idx
  )
}

################## Oracle group polynomial: knows the true groups but not the true support ##############
oracle_group_polynomial <-new_method("oracle_group_polynomial", "oracle_group_polynomial", method = function(model, draw) {
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  A_tilde <- as.matrix(A_tilde)
  X_aggr <- model$X.pool
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(3, 6, length.out = 50))    # adjust as you like
  deg       <- 2
  c0        <- 1
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
        Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))
      
      lam2j <- lam2_seq[j]
      res <- knife_algorithm_polynomial(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j,         # still a *vector* (length 1) per your API
        degree   = deg,
        coef0    = c0
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_k   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # k × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  W_T<-matrix(0, nrow = ncol(A_tilde), ncol = ncol(W_k))
  #cat("dim of W_T is", dim(W_T),"\n")
  # project back to original p features
  groups<- model$groups
  k<-ncol(X_aggr)
  membership_assign <- matrix(0, nrow = p, ncol = k)
  for (i in 1:k) membership_assign[which(groups == i), i] <- 1
  out <- match_columns_in_membership(membership_assign, A_tilde)
  true_super_sup<-as.numeric(out$exists_in_membership)# p × nlam2
  for (i in 1:ncol(W_k)){
    idx <- out$match_index                          # idx has length = ncol(A_tilde)
    mapped <- ifelse(is.na(idx), 0, W_k[idx,i]) 
    #cat("length of mapped is",length(mapped),"\n")
    W_T[ ,i]<-mapped
  }
  W_p<-A_tilde%*%W_T
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p     = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T     = as.matrix(W_T)
  )
  #print(list(list(nf$super_support)))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff = list(nf$super_coeff), 
    super_sup = list(nf$super_support),    # T × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})

################################################ Radial #######################################################
# at top of method_functions.R (once)
library(future)
library(future.apply)

radial <- new_method("radial", "radial", method = function(model, draw) {
  # --- build A_tilde and prepare X %*% A_tilde ---
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  #print(A_tilde)
  A_tilde <- as.matrix(A_tilde)
  print(sum(draw**2))
  
  X_aggr <- model$X %*% A_tilde
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(1,7, length.out = 50))    # adjust as you like
  lambda       <- 1/(model$p)
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
	Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))

      lam2j <- lam2_seq[j]
      res <- knife_algorithm_radial(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j,         # still a *vector* (length 1) per your API
        lambda   = lambda
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_T   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # |T| × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  
  # project back to original p features
  W_p <- A_tilde %*% W_T                                  # p × nlam2
  
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p       = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T     = as.matrix(W_T)
  )
  #print(list(nf$w_named))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff=list(nf$super_coeff),
    super_sup = list(nf$super_support),    # p × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})


################## Oracle group radial: knows the true groups but not the true support ##############
oracle_group_radial <-new_method("oracle_group_radial", "oracle_group_radial", method = function(model, draw) {
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  A_tilde <- as.matrix(A_tilde)
  X_aggr <- model$X.pool
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(-3, 5, length.out = 50))    # adjust as you like
  lambda       <- 1/ncol(X_aggr)
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
        Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))
      
      lam2j <- lam2_seq[j]
      res <- knife_algorithm_radial(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j,         # still a *vector* (length 1) per your API
        lambda   = lambda
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_k   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # k × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  W_T<-matrix(0, nrow = ncol(A_tilde), ncol = ncol(W_k))
  #cat("dim of W_T is", dim(W_T),"\n")
  # project back to original p features
  groups<- model$groups
  k<-ncol(X_aggr)
  membership_assign <- matrix(0, nrow = p, ncol = k)
  for (i in 1:k) membership_assign[which(groups == i), i] <- 1
  out <- match_columns_in_membership(membership_assign, A_tilde)
  true_super_sup<-as.numeric(out$exists_in_membership)# p × nlam2
  for (i in 1:ncol(W_k)){
    idx <- out$match_index                          # idx has length = ncol(A_tilde)
    mapped <- ifelse(is.na(idx), 0, W_k[idx,i]) 
    #cat("length of mapped is",length(mapped),"\n")
    W_T[ ,i]<-mapped
  }
  W_p<-A_tilde%*%W_T
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p     = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T     = as.matrix(W_T)
  )
  #print(list(list(nf$super_support)))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff = list(nf$super_coeff), 
    super_sup = list(nf$super_support),    # T × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})

################################################ Linear #######################################################
# at top of method_functions.R (once)
library(future)
library(future.apply)

linear <- new_method("linear", "linear", method = function(model, draw) {
  # --- build A_tilde and prepare X %*% A_tilde ---
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  #print(A_tilde)
  A_tilde <- as.matrix(A_tilde)
  
  X_aggr <- model$X %*% A_tilde
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(-2, 6, length.out = 50))    # adjust as you like
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
	Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))

      lam2j <- lam2_seq[j]
      res <- knife_algorithm_linear(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j         # still a *vector* (length 1) per your API
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_T   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # |T| × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  
  # project back to original p features
  W_p <- A_tilde %*% W_T                                  # p × nlam2
  
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p       = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T=as.matrix(W_T)
  )
  #print(list(nf$w_named))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff=list(nf$super_coeff),
    super_sup = list(nf$super_support),    # p × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})


################## Oracle group linear: knows the true groups but not the true support ##############
oracle_group_linear <-new_method("oracle_group_linear", "oracle_group_linear", method = function(model, draw) {
  A_tilde <- tree.matrix(model$hc)
  if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
  A_tilde <- as.matrix(A_tilde)
  X_aggr <- model$X.pool
  y      <- as.numeric(draw)
  n      <- nrow(X_aggr)
  p      <- ncol(model$X)
  
  # ---- hyperparams / grids ----
  lambda1   <- 1/(2*model$n)
  lam2_seq  <- exp(seq(-2, 6, length.out = 50))    # adjust as you like
  
  # ---------- avoid oversubscription on Rhino ----------
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(1L)
  }
  Sys.setenv(OMP_NUM_THREADS = "1",
             OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1")
  
  # ---------- one job per λ2 (pass vector of length 1) ----------
  jobs <- future_lapply(
    seq_along(lam2_seq),
    function(j) {
      suppressPackageStartupMessages({
        library(Rcpp)
        library(Matrix)
        library(glmnet)    # needed because your C++ calls R's glmnet via Rcpp::Function
        Rcpp::sourceCpp("kernel_rare_polynomial.cpp")
      })
      path_cpp <- getOption("PATH_CPP", default = normalizePath("kernel_rare_polynomial.cpp"))
      
      lam2j <- lam2_seq[j]
      res <- knife_algorithm_linear(
        X        = X_aggr,
        Y        = y,
        lambda1  = lambda1,
        lambda2  = lam2j
        # you can forward max_iter, max_inner, tol, eta here if you want non-defaults
      )
      # res$w is |T| x 1 (T = ncol(A_tilde)); res$alpha is n x 1
      list(
        lam_idx = j,
        w       = as.matrix(res$w),
        alpha   = as.matrix(res$alpha)
      )
    }
  )
  
  # ---------- collect in λ2 order ----------
  ord <- order(vapply(jobs, `[[`, integer(1), "lam_idx"))
  jobs <- jobs[ord]
  
  W_k   <- do.call(cbind, lapply(jobs, `[[`, "w"))       # k × nlam2 (aggregated weights)
  ALPHA <- do.call(cbind, lapply(jobs, `[[`, "alpha"))   # n × nlam2
  W_T<-matrix(0, nrow = ncol(A_tilde), ncol = ncol(W_k))
  #cat("dim of W_T is", dim(W_T),"\n")
  # project back to original p features
  groups<- model$groups
  k<-ncol(X_aggr)
  membership_assign <- matrix(0, nrow = p, ncol = k)
  for (i in 1:k) membership_assign[which(groups == i), i] <- 1
  out <- match_columns_in_membership(membership_assign, A_tilde)
  true_super_sup<-as.numeric(out$exists_in_membership)# p × nlam2
  for (i in 1:ncol(W_k)){
    idx <- out$match_index                          # idx has length = ncol(A_tilde)
    mapped <- ifelse(is.na(idx), 0, W_k[idx,i]) 
    #cat("length of mapped is",length(mapped),"\n")
    W_T[ ,i]<-mapped
  }
  W_p<-A_tilde%*%W_T
  # ---------- naming & post-processing ----------
  nf <- name_and_flatten_single_lam_superset(
    W_p     = as.matrix(W_p),
    lambda2 = lam2_seq,
    p       = p,
    alpha   = as.matrix(ALPHA),
    W_T     = as.matrix(W_T)
  )
  #print(list(list(nf$super_support)))
  list(
    beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
    alpha     = list(nf$alpha_named),  # n × nlam2, same colnames
    super_coeff = list(nf$super_coeff), 
    super_sup = list(nf$super_support),    # T × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})


################################################ Lasso with superset features #######################################
#name_and_flatten_single_lam <- function(w, lambda2, p, alpha = NULL) {
#  stopifnot(is.matrix(w), length(lambda2) == ncol(w))
#  inner_names <- sprintf("lambda2=%.6g", as.numeric(lambda2))
#  colnames(w) <- inner_names
#  
#  if (!is.null(alpha)) {
#    if (is.matrix(alpha) && ncol(alpha) == length(lambda2)) {
#      colnames(alpha) <- inner_names
#    }
#  }
  
  # Build group_agg / support for each lambda2 column
#  GA  <- matrix(NA_integer_, nrow = p, ncol = ncol(w))
#  SUP <- matrix(0L,           nrow = p, ncol = ncol(w))
#  for (t in seq_len(ncol(w))) {
#    wv <- as.numeric(w[, t])
#    ga <- seq_len(p)
#    z  <- which(wv == 0)
#    if (length(z) > 0) ga[z] <- min(ga[z])
#    GA[, t]  <- ga
#    SUP[, t] <- as.integer(wv != 0)
#  }
#  colnames(GA)  <- inner_names
#  colnames(SUP) <- inner_names
  
#  list(
#    w_named    = w,
#    alpha_named= alpha,   # may be NULL; not used in the method’s return
#    group_agg  = GA,
#    support    = SUP
#  )
#}


# Lasso_superset
lasso_superset <-
  new_method("lasso_superset", "lasso_superset", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    A_tilde <- tree.matrix(model$hc)
    X_aggr  <- model$X %*% A_tilde
    y       <- as.numeric(draw)
    p       <- model$p
    lamlist <- max(abs(t(X_aggr) %*% y))/model$n * exp(seq(0, log(1e-6), len = 50))
    lam_names <- sprintf("lambda=%.6g", as.numeric(lamlist))
    W_T <- glmnet(x=X_aggr, y=y, family = "gaussian", lambda = lamlist, standardize = F, intercept=F, alpha=1, maxit = 1e7)$beta
    
    W_T <-as.matrix(W_T)
    W_p <- as.matrix(A_tilde %*% W_T)
    
    nf <- name_and_flatten_single_lam_superset(
      W_p     = W_p,
      lambda2 = lamlist,
      p       = p,
      alpha   = NULL,
      W_T     = W_T
    )
    
    list(
      beta      = list(nf$w_named),         # p × nlam, colnames "lambda2=..."
      alpha     = as.list(NA),
      super_coeff = list(nf$super_coeff),
      super_sup = list(nf$super_support),   # |T| × nlam (tree-space weights), same colnames
      support   = list(nf$support)          # p × nlam (0/1), same colnames
    )
  })



################################################ Original KNIFE#######################################################

################ helper function for naming outputs with only tuning parameter lambda #############
name_and_flatten_single_lam <- function(w, lambda2, p, alpha = NULL) {
  stopifnot(is.matrix(w), length(lambda2) == ncol(w))
  inner_names <- sprintf("lambda2=%.6g", as.numeric(lambda2))
  colnames(w) <- inner_names
  
  if (!is.null(alpha)) {
    if (is.matrix(alpha) && ncol(alpha) == length(lambda2)) {
      colnames(alpha) <- inner_names
    }
  }
  
  # Build group_agg / support for each lambda2 column
  GA  <- matrix(NA_integer_, nrow = p, ncol = ncol(w))
  SUP <- matrix(0L,           nrow = p, ncol = ncol(w))
  SUPER_COEFF<-matrix(0L, nrow = 2*p-1, ncol = ncol(w))
  SUPER_SUP<-matrix(0L, nrow = 2*p-1, ncol = ncol(w))
  for (t in seq_len(ncol(w))) {
    wv <- as.numeric(w[, t])
    ga <- seq_len(p)
    z  <- which(wv == 0)
    if (length(z) > 0) ga[z] <- min(ga[z])
    GA[, t]  <- ga
    SUP[, t] <- as.integer(wv != 0)
    SUPER_COEFF[1:p,t]<-w[, t]
    SUPER_SUP[1:p,t]<-SUP[, t]
  }
  colnames(GA)  <- inner_names
  colnames(SUP) <- inner_names
  colnames(SUPER_COEFF) <- inner_names
  colnames(SUPER_SUP) <- inner_names
  
  list(
    w_named    = w,
    alpha_named= alpha,   # may be NULL; not used in the method’s return
    super_coeff=SUPER_COEFF,
    super_sup=SUPER_SUP,
    group_agg  = GA,
    support    = SUP
  )
}

########

#knife_polynomial
knife_poly <-new_method("knife_poly", "knife_poly", method = function(model, draw) {
  # Initialize parameters for the knife algorithm
  lambda1 <- 1/2*model$n
  lam2_seq <- exp(seq(-1, 6, length.out = 50))
  #lam2_seq<-c(5.78404)
  omega <- rep(1,(ncol(model$X)))
  
  # Fit the model using the knife_algorithm
  fit<-knife_algorithm_polynomial(
    X=model$X, Y=draw,
    lambda1 = lambda1,
    lambda2 = lam2_seq,
    degree  = 2,    # or whatever you want
    coef0   = 1  # or your chosen offset
  )
  # Prepare the results
  cat("finished polynomial origianl knife\n")
  w     <- as.matrix(fit$w)
  alpha <- if (!is.null(fit$alpha)) as.matrix(fit$alpha) else NULL
  
  # Name columns & build group/support per lambda2
  nf <- name_and_flatten_single_lam(w = w, lambda2 = lam2_seq, p = ncol(model$X), alpha = alpha)
  #print(list(nf$super_sup))
  # Return only easy-to-slice structures; one-element lists for consistency
  list(
    beta      = list(nf$w_named),      # each column named "lambda2=..."
    alpha = list(nf$alpha_named),
    super_coeff = list(nf$super_coeff),
    super_sup = list(nf$super_sup),
    group.agg = list(nf$group_agg),    # p × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})

#knife_radial
knife_radial <-new_method("knife_radial", "knife_radial", method = function(model, draw) {
  # Initialize parameters for the knife algorithm
  lambda1 <- 1/2*model$n
  lam2_seq <- exp(seq(-5, 8, length.out = 50))
  omega <- rep(1,(ncol(model$X)))
  
  # Fit the model using the knife_algorithm
  fit<-knife_algorithm_radial(
    X=model$X, Y=draw,
    lambda1 = 1,
    lambda2 = lam2_seq,
    lambda  = 1    # or whatever you want
  )
  # Prepare the results
  cat("finished radial origianl knife\n")
  w     <- as.matrix(fit$w)
  alpha <- if (!is.null(fit$alpha)) as.matrix(fit$alpha) else NULL
  
  # Name columns & build group/support per lambda2
  nf <- name_and_flatten_single_lam(w = w, lambda2 = lam2_seq, p = ncol(model$X), alpha = alpha)
  #print(nf$w_named)
  # Return only easy-to-slice structures; one-element lists for consistency
  list(
    beta      = list(nf$w_named),      # each column named "lambda2=..."
    alpha = list(nf$alpha_named),
    super_coeff = list(nf$super_coeff),
    super_sup = list(nf$super_sup),
    group.agg = list(nf$group_agg),    # p × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})

#knife_linear
knife_linear <-new_method("knife_linear", "knife_linear", method = function(model, draw) {
  # Initialize parameters for the knife algorithm
  lambda1 <- 1/2*model$n
  lam2_seq <- exp(seq(-1, 7, length.out = 50))
  omega <- rep(1,(ncol(model$X)))
  
  # Fit the model using the knife_algorithm
  fit<-knife_algorithm_linear(
    X=model$X, Y=draw,
    lambda1 = 1,
    lambda2 = lam2_seq
  )
  # Prepare the results
  cat("finished linear origianl knife\n")
  w     <- as.matrix(fit$w)
  alpha <- if (!is.null(fit$alpha)) as.matrix(fit$alpha) else NULL
  
  # Name columns & build group/support per lambda2
  nf <- name_and_flatten_single_lam(w = w, lambda2 = lam2_seq, p = ncol(model$X), alpha = alpha)
  #print(nf$w_named)
  # Return only easy-to-slice structures; one-element lists for consistency
  list(
    beta      = list(nf$w_named),      # each column named "lambda2=..."
    alpha = list(nf$alpha_named),
    super_coeff = list(nf$super_coeff),
    super_sup = list(nf$super_sup),
    group.agg = list(nf$group_agg),    # p × nlam2 (integer labels)
    support   = list(nf$support)       # p × nlam2 (0/1)
  )
})


####################separation of bad method and good methods######################

############### helper function to name the outputs of rare #######################
name_and_flatten_rare <- function(fit, p, A = NULL) {
  stopifnot(is.list(fit$beta), !is.null(fit$lambda), !is.null(fit$alpha))
  
  # --- grids and names ---
  alpha_vals <- as.numeric(fit$alpha)
  lambda_vals <- as.numeric(fit$lambda)
  
  outer_names <- sprintf("alpha=%.6g", alpha_vals)
  inner_names <- sprintf("lambda=%.6g", lambda_vals)
  
  # ensure column names on each beta matrix; set outer list names
  for (i in seq_along(fit$beta)) {
    Bi <- fit$beta[[i]]
    if (!is.null(Bi) && ncol(Bi) == length(inner_names)) {
      colnames(Bi) <- inner_names
      fit$beta[[i]] <- Bi
    }
  }
  names(fit$beta) <- outer_names
  
  has_gamma <- !is.null(fit$gamma) && is.list(fit$gamma)
  
  gamma_named <- vector("list", length(fit$beta))
  super_sup   <- vector("list", length(fit$beta))
  names(gamma_named) <- outer_names
  names(super_sup)   <- outer_names
  
  if (has_gamma) {
    for (i in seq_along(fit$beta)) {
      Gi <- fit$gamma[[i]]
      if (!is.null(Gi) && is.matrix(Gi)) {
        if (ncol(Gi) == length(inner_names)) {
          colnames(Gi) <- inner_names
        }
        gamma_named[[i]] <- Gi
        # 0/1 version of gamma (tree-space super-support)
        SS <- matrix(as.integer(Gi != 0), nrow = nrow(Gi), ncol = ncol(Gi),
                     dimnames = list(rownames(Gi), colnames(Gi)))
        super_sup[[i]] <- SS
      } else {
        gamma_named[[i]] <- matrix(0L, nrow = 2*nrow(fit$beta[[i]])-1, ncol = ncol(fit$beta[[i]]))
        gamma_named[[i]][1:nrow(fit$beta[[i]]), ]<-fit$beta[[i]]
        colnames(gamma_named[[i]]) <- inner_names
        super_sup[[i]]   <- matrix(as.integer(gamma_named[[i]] != 0), nrow = nrow(gamma_named[[i]]), ncol = ncol(gamma_named[[i]]),
                                   dimnames = list(rownames(gamma_named[[i]]), colnames(gamma_named[[i]])))
      }
    }
  }
  
  A_mat <- if (!is.null(A)) as.matrix(A) else as.matrix(fit$A)
  
  group_agg <- vector("list", length(fit$beta))
  support   <- vector("list", length(fit$beta))
  names(group_agg) <- outer_names
  names(support)   <- outer_names
  
  for (i in seq_along(fit$beta)) {
    B <- fit$beta[[i]]  # p × n_lambda
    if (is.null(B)) next
    nlam <- ncol(B)
    
    GA  <- matrix(NA_integer_, nrow = p, ncol = nlam)
    SUP <- matrix(0L,           nrow = p, ncol = nlam)
    
    for (t in seq_len(nlam)) {
      wv <- as.numeric(B[, t])
      
      if (i==1){
        ga <- seq_len(p)
        z  <- which(wv == 0)
        if (length(z) > 0) ga[z] <- min(ga[z])
      }else{
        gv <- as.numeric(fit$gamma[[i]][, t])
        grp <- group.recover(gv, A_mat)   # list of leaf index sets
        ga  <- rep(NA_integer_, p)
        for (g in seq_along(grp)) ga[grp[[g]]] <- g
      }
      
      GA[, t]  <- ga
      SUP[, t] <- as.integer(wv != 0)
    }
    
    colnames(GA)  <- colnames(B)
    colnames(SUP) <- colnames(B)
    
    group_agg[[i]] <- GA
    support[[i]]   <- SUP
  }
  
  list(
    beta_named = fit$beta,  # list over alpha; each p × n_lambda, colnames "lambda=..."
    gamma_named = gamma_named,
    super_sup   = super_sup,
    group_agg  = group_agg, # list over alpha; each p × n_lambda (integer labels)
    support    = support    # list over alpha; each p × n_lambda (0/1)
  )
}
###################

# Rare
rare <-
  new_method("rare", "rare", method = function(model, draw) {
    X_use <- as.matrix(model$X)
    y_use <- as.vector(draw)
    lambda <-max(abs(t(X_use) %*% y_use))/model$n * exp(seq(1, log(1e-4), len = 50))
    fit <- rarefit(y = draw, X = model$X, hc = model$hc, intercept = F,lambda = lambda, nlam = 50, lam.min.ratio = 1e-4, nalpha = 8, rho = 0.01, eps1 = 1e-6, eps2 = 1e-5, maxite = 1e4)
    nf <- name_and_flatten_rare(fit, p = ncol(model$X))
    #cat("--------- beta ----------","\n")
    #print(nf$beta_named)
    
    list(
      alpha  =NA,
      beta      = nf$beta_named,  # list over "alpha=..."; each p × n_lambda
      super_coeff     = nf$gamma_named,
      super_sup = nf$super_sup,
      group.agg = nf$group_agg,   # same shape, integer labels
      support   = nf$support      # same shape, 0/1
    )
  })

# Least squares
lsq <-
  new_method("lsq", "least squares", method = function(model, draw) {
    if (model$n <= model$p) browser()
    beta <- lsfit(model$X, draw, intercept = F)$coef
    #### For recovered aggregations
    group.agg <- list(1:model$p)
    #### For recovered support
    support <- list(rep(1, len = model$p))
    #print(list(as.matrix(beta)))
    list(beta = list(as.matrix(beta)), yhat = list(model$X %*% beta), group.agg = group.agg, support = support)
  })

# Oracle least squares
# The oracle lsq knows both the true groups and the true support.
lsq_oracle <-
  new_method("lsq_oracle", "oracle least squares", method = function(model, draw) {
    if (model$sparsity > 1) browser()
    X.group <- model$X.pool[, as.logical(model$group.support)]
    beta.group <- rep(0, len = model$k)
    beta.group[as.logical(model$group.support)] <- lsfit(X.group, draw, intercept = F)$coef
    beta <- beta.group[model$groups]
    #### For recovered aggregations
    group.agg <- model$groups
    if (model$sparsity > 0) {
      group.agg[as.logical(model$support - 1)] <- min(group.agg[as.logical(model$support - 1)])
    }
    group.agg <- list(group.agg)
    #### For recovered support
    support <- list(model$support)
    list(beta = list(as.matrix(beta)), yhat = list(model$X %*% beta), group.agg = group.agg, support = support)
  })

# Oracle lasso
# The oracle lasso knows the true group but not the true support.
lasso_oracle <-
  new_method("lasso_oracle", "oracle lasso", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    lamlist <- max(abs(t(model$X.pool) %*% draw))/model$n * exp(seq(0, log(1e-6), len = 50))
    lam_names <- sprintf("lambda=%.6g", as.numeric(lamlist))
    beta.pool <- glmnet(x=model$X.pool, y=draw, family = "gaussian", lambda = lamlist, standardize = F, intercept=F, alpha=1, maxit = 1e7)$beta
    beta <- matrix(NA, nrow = model$p, ncol = ncol(beta.pool))
    for (j in seq(ncol(beta.pool))) {
      beta[, j] <- beta.pool[model$groups, j]
    }
    colnames(beta) <- lam_names
    p    <- model$p
    nlam <- ncol(beta.pool)
    GA  <- matrix(NA_integer_, nrow = p, ncol = nlam)
    SUP <- matrix(0L,           nrow = p, ncol = nlam)
    
    base_groups <- model$groups                     # starting labels
    for (t in seq_len(nlam)) {
      wv <- beta[, t]
      ga <- base_groups
      z  <- which(wv == 0)
      if (length(z) > 0) ga[z] <- min(ga[z])        # collapse zeros to one group
      GA[, t]  <- ga
      SUP[, t] <- as.integer(wv != 0)
    }
    colnames(GA)  <- lam_names
    colnames(SUP) <- lam_names
    
    # here starts the 
    beta.pool<-as.matrix(beta.pool)
    A_tilde <- tree.matrix(model$hc)
    if (!inherits(A_tilde, "dgCMatrix")) stop("A_tilde is not sparse.")
    A_tilde <- as.matrix(A_tilde)
    W_T<-matrix(0, nrow = ncol(A_tilde), ncol = ncol(beta.pool))
    #cat("dim of W_T is", dim(W_T),"\n")
    # project back to original p features
    groups<- model$groups
    k<-ncol(model$X.pool)
    membership_assign <- matrix(0, nrow = p, ncol = k)
    for (i in 1:k) membership_assign[which(groups == i), i] <- 1
    out <- match_columns_in_membership(membership_assign, A_tilde)
    true_super_sup<-as.numeric(out$exists_in_membership)# p × nlam2
    for (i in 1:ncol(beta.pool)){
      idx <- out$match_index                          # idx has length = ncol(A_tilde)
      mapped <- ifelse(is.na(idx), 0, beta.pool[idx,i]) 
      #cat("length of mapped is",length(mapped),"\n")
      W_T[ ,i]<-mapped
    }
    W_p<-A_tilde%*%W_T
    # ---------- naming & post-processing ----------
    nf <- name_and_flatten_single_lam_superset(
      W_p     = as.matrix(W_p),
      lambda2 = lamlist,
      p       = p,
      W_T     = as.matrix(W_T)
    )
    #print(list(list(nf$super_support)))
    #print(dim(beta))
    list(
      beta      = list(nf$w_named),      # p × nlam2, colnames "lambda2=..."
      group.agg = list(GA),
      alpha=NA,
      super_coeff = list(nf$super_coeff), 
      super_sup = list(nf$super_support),    # T × nlam2 (integer labels)
      support   = list(nf$support)       # p × nlam2 (0/1)
    )
    #print(list(beta))
    #list(
    #  beta      = list(beta),  # p × nλ, columns "lambda=..."
    #  group.agg = list(GA),    # p × nλ, integer labels, same colnames
    #  support   = list(SUP)    # p × nλ, 0/1, same colnames
    #)
  })

# Lasso
lasso <-
  new_method("lasso", "lasso", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    lamlist <- max(abs(t(model$X) %*% draw))/model$n * exp(seq(0, log(1e-6), len = 50))
    lam_names <- sprintf("lambda=%.6g", as.numeric(lamlist))
    beta <- glmnet(x=model$X, y=draw, family = "gaussian", lambda = lamlist, standardize = F, intercept=F, alpha=1, maxit = 1e7)$beta
    
    beta<-as.matrix(beta)
    
    colnames(beta) <- lam_names
    p    <- model$p
    nlam <- ncol(beta)
    GA  <- matrix(NA_integer_, nrow = p, ncol = nlam)
    SUP <- matrix(0L,           nrow = p, ncol = nlam)
    SUPER_COEFF<-matrix(0L,   nrow = 2*p-1, ncol = nlam)
    SUPER_SUP<-matrix(0L,   nrow = 2*p-1, ncol = nlam)
    
    base_groups <- 1:p                    # starting labels
    for (t in seq_len(nlam)) {
      wv <- beta[, t]
      ga <- base_groups
      z  <- which(wv == 0)
      if (length(z) > 0) ga[z] <- min(ga[z])        # collapse zeros to one group
      GA[, t]  <- ga
      SUP[, t] <- as.integer(wv != 0)
      SUPER_COEFF[1:p,t]<-wv
      SUPER_SUP[1:p,t]<-SUP[, t]
    }
    colnames(GA)  <- lam_names
    colnames(SUP) <- lam_names
    colnames(SUPER_COEFF) <- lam_names
    colnames(SUPER_SUP) <- lam_names
    #print(list(beta))
    list(
      beta      = list(beta),  # p × nλ, columns "lambda=..."
      alpha=NA,
      super_coeff=list(SUPER_COEFF),
      super_sup=list(SUPER_SUP),
      group.agg = list(GA),    # p × nλ, integer labels, same colnames
      support   = list(SUP)    # p × nλ, 0/1, same colnames
    )
  })


# Ridge
ridge <-
  new_method("ridge", "ridge", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    lamlist <- exp(seq(-5, 5, len = 50))
    lam_names <- sprintf("lambda=%.6g", as.numeric(lamlist))
    beta <- glmnet(x=model$X, y=draw, family = "gaussian", lambda = lamlist, standardize = F, intercept=F, alpha=0, maxit = 1e7)$beta
    beta<-as.matrix(beta)
    colnames(beta) <- lam_names
    #### For recovered aggregations
    group.agg <- list(1:model$p)
    #### For recovered support
    support <- list(rep(1, len = model$p))
    super_sup<-list(c(rep(1,model$p),rep(0,model$p-1)))
    super_coeff<-matrix(0L, nrow = 2*model$p-1, ncol = ncol(beta))
    super_coeff[1:model$p,]<-beta
    #print(list(beta))
    list(
      beta=list(beta), 
      super_coeff=list(super_coeff),
      super_sup=super_sup,
      alpha=NA,
      yhat=list(model$X %*% beta), 
      group.agg = group.agg, 
      support = support
      )
  })

# L1-dense
l1dense <-
  new_method("l1dense", "L1-dense", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    ID <- 1*(model$X > 0)
    # For X elements drawn from Pois(0.1), the quantiles of colMeans(ID) are
    #   0%  25%  50%  75% 100%
    # 0.02 0.08 0.10 0.11 0.21
    dense.features <- colMeans(ID) > 1/100
    membership <- diag(model$p)[, dense.features]
    fit <- glmnet(x=model$X[, dense.features], y=draw, family = "gaussian", nlambda=50, lambda.min.ratio = 1e-6, standardize = F, intercept = F, alpha=1, maxit = 1e7)
    beta.dense <- as.matrix(fit$beta)
    beta <- as.matrix(membership %*% beta.dense)
    #### For recovered aggregations and support and naming
    inner_names <- sprintf("lambda=%.6g", as.numeric(fit$lambda))
    colnames(beta) <- inner_names
    
    p <- model$p
    nlam <- ncol(beta)
    GA  <- matrix(NA_integer_, nrow = p, ncol = nlam)
    SUP <- matrix(0L,           nrow = p, ncol = nlam)
    SUPER_SUP <- matrix(0L,           nrow = 2*p-1, ncol = nlam)
    SUPER_COEFF<-matrix(0L,           nrow = 2*p-1, ncol = nlam)
    
    for (t in seq_len(nlam)) {
      wv <- beta[, t]
      ga <- seq_len(p)            # each feature its own group
      z  <- which(wv == 0)        # collapse zeros to a single group (min label among zeros)
      if (length(z) > 0) ga[z] <- min(ga[z])
      GA[, t]  <- ga
      SUP[, t] <- as.integer(wv != 0)
      SUPER_COEFF[1:p,t]<-wv
      SUPER_SUP[1:p,t]<-SUP[, t]
    }
    colnames(GA)  <- inner_names
    colnames(SUP) <- inner_names
    colnames(SUPER_COEFF) <- inner_names
    colnames(SUPER_SUP) <- inner_names
    #print(list(beta))
    list(
      beta      = list(beta),   # p × nλ, colnames "lambda=..."
      alpha=NA,
      super_coeff=list(SUPER_COEFF),
      super_sup=list(SUPER_SUP),
      group.agg = list(GA),     # p × nλ, integer labels
      support   = list(SUP)     # p × nλ, 0/1
    )
  })

# L1-ag-h
l1agh <-
  new_method("l1agh", "L1-ag-h", method = function(model, draw) {
    library(glmnet)  # Ensure glmnet is loaded in parallel workers
    ######### Cut tree at various heights and generate membership matrices #########
    hc <- model$hc
    p  <- model$p
    nhseq <- 8
    h_grid <- seq(min(model$hc$height), max(model$hc$height), len = nhseq)
    #cat("min(model$hc$height)=",min(model$hc$height),"max(model$hc$height)=",max(model$hc$height),"\n")
    h_names <- sprintf("height[%d]", seq_along(h_grid))
    beta_list   <- vector("list", length(h_grid))
    group_list  <- vector("list", length(h_grid))
    sup_list    <- vector("list", length(h_grid))
    memberships <- vector("list", length(h_grid))
    names(beta_list)  <- h_names
    names(group_list) <- h_names
    names(sup_list)   <- h_names
    for (k in seq(nhseq)) {
      h <- h_grid[k]
      #cat("finished getting h","\n")
      #cat("length(unique(cl)) =", length(unique(as.numeric(cl))),"max(cl)=",K,"\n")
      
      member <- as.numeric(cutree(hc, h=h))
      #cat("finished getting member","\n")
      i <- sapply(unique(member), function(x) which(member == x))
      j <- sapply(1:length(i), function(x) rep(x, len=length(i[[x]])))
      stopifnot(length(unlist(i)) == length(unlist(j)))
      group_list[[k]] <- member
      memberships[[k]] <- as.matrix(sparseMatrix(i = unlist(i), j = unlist(j), x = rep(1, len=length(unlist(i)))))
    }
    
    ######### Fit lasso on features aggregated based on memberships #########
    lammax <- max(sapply(seq(nhseq), function(m) max(abs(t(memberships[[m]]) %*% (t(model$X) %*% draw)))/model$n))
    lam <- lammax * exp(seq(0, log(1e-6), len = 3))
    nlam <- length(lam)
    lam_names <- sprintf("lambda=%.6g", as.numeric(lam))
    beta <- list()
    
    for (k in seq(nhseq)) {
      beta[[k]] <- memberships[[k]] %*% glmnet(model$X %*% memberships[[k]], draw, family = "gaussian", lambda = lam,
                                               standardize = F, intercept = F, alpha = 1, maxit = 1e7)$beta
      colnames(beta[[k]]) <- lam_names
      
      # build group.agg / support for EACH lambda column
      GA   <- matrix(NA_integer_, nrow = p, ncol = nlam)
      SUP  <- matrix(0L,           nrow = p, ncol = nlam)
      
      base_groups <- group_list[[k]]  # cluster labels from the cut
      
      for (t in seq_len(nlam)) {
        wv <- beta[[k]][, t]
        
        # start from cluster labels, then collapse zero entries to one group
        ga <- base_groups
        z  <- which(wv == 0)
        if (length(z) > 0) ga[z] <- min(ga[z])
        
        GA[, t]  <- ga
        SUP[, t] <- as.integer(wv != 0)
      }
      colnames(GA)  <- lam_names
      colnames(SUP) <- lam_names
      
      beta_list[[k]]  <- beta[[k]]
      group_list[[k]] <- GA
      sup_list[[k]]   <- SUP
    }
    #print(beta_list)
    list(
      beta      = beta_list,   # list "height[i]": each p × nλ, colnames "lambda=..."
      group.agg = group_list,  # list "height[i]": each p × nλ (integer labels)
      support   = sup_list     # list "height[i]": each p × nλ (0/1)
    )
  })

##### Auxiliary functions for L1-ag-d #####

leaves.size <- function(ind_max, merge) {
  # Find number of descendant leaves for all interior nodes {1, ..., ind_max}
  # Args:
  #     ind_max: number of interior nodes.
  #     merge: merge matrix of tree object
  leaves_size <- rep(NA, len = ind_max)
  recur.size <- function(ind) {
    ifelse(merge[ind, 1] < 0, 1, leaves_size[merge[ind, 1]]) +
      ifelse(merge[ind, 2] < 0, 1, leaves_size[merge[ind, 2]])
  }
  for (i in 1:ind_max) leaves_size[i] <- recur.size(i);
  leaves_size
}

leaf.group <- function(ind, ind_len, ind_max, merge) {
  # Wrapper function for finding descendant leaves of node ind
  # Args:
  #     ind: node index in the range of (-ind_max - 1, ind_max).
  #     ind_len: number of descendant leaves of node ind.
  #     ind_max: number of interior nodes.
  #     merge: merge matrix of tree object
  stopifnot(ind >= -ind_max - 1 & ind <= ind_max)
  out <- .C("leaf_group", as.integer(ind), as.integer(ind_max), as.integer(merge),
            leaves = as.integer(rep(0, len = ind_len)))
  out$leaves
}

density.find <- function(s, ID) {
  # Compute proportion of nonzero entries in the column aggregated from
  # the columns of X with indices in s
  # Args:
  #      s: indices of the columns to be aggregated.
  #      ID: binary matrix (0-1 values) indicating an entry non-zero.
  stopifnot(min(s) >= 1 && max(s) <= ncol(ID))
  if (is(ID, 'sparseMatrix')) {
    aggreg <- Matrix::rowSums(ID[, s, drop = F], sparseResult = T) > 0
  } else {
    aggreg <- base::rowSums(ID[, s, drop = F]) > 0
  }
  sum(aggreg)/length(aggreg)
}

agg.nodes.find <- function(ind0 = NULL, ind1, merge, ID, dens_thres, leaves_size, p) {
  # Recursively find all the nodes at which groups are formed
  # so that density of the aggregated column is above dens_thres.
  # Negative values indicate leaves and positive values indicate interior nodes.
  # Args:
  #      ind0: index of the anscestor node; null if none.
  #      ind1: index of the current node; negative values are for
  #            leaves and positive values are for interior nodes.
  #      merge: a matrix containing merging information for tree (i.e., tree$merge)
  #      ID: binary matrix (0-1 values) indicating an entry non-zero.
  #      dens_thres: density threshold.
  #      leaves_size: number of descendant leaves of each node.
  agg.nodes <- NULL
  s <- NA
  if (ind1 < 0) {
    s <- -ind1
  } else {
    s <- leaf.group(ind1, leaves_size[ind1], p - 1, merge)
  }
  if (density.find(s, ID) >= dens_thres) {
    # Can potentially further split
    if (ind1 > 0) {
      # further split: the current node ind1 is an interior node
      left_group <- agg.nodes.find(ind1, merge[ind1, 1], merge, ID, dens_thres, leaves_size, p)
      right_group <- agg.nodes.find(ind1, merge[ind1, 2], merge, ID, dens_thres, leaves_size, p)
      if (left_group[1] == ind1 || right_group[1] == ind1) {
        agg.nodes <- ind1
      } else {
        agg.nodes <- c(left_group, right_group)
      }
    } else {
      # stop splitting: the currentnode ind1 is a leaf
      agg.nodes <- ind1
    }
  } else {
    # The current node indicates previous split is where one should stop
    agg.nodes <- ind0
  }
  agg.nodes
}

# L1-ag-d
l1agd <-
  new_method("l1agd", "L1-ag-d", method = function(model, draw) {
    ######### Aggregate subtrees to reach various cluster density and generate membership matrices #########
    dens.min <- 1/100
    dens.max <- 1
    ndens <- 8
    denslevel <- seq(dens.min, dens.max, len = ndens)
    leaves_size <- leaves.size(model$p - 1, model$hc$merge)
    ID <- 1*(model$X > 0)
    d_names <- sprintf("denslevel[%d]", seq_along(denslevel))
    beta_list   <- vector("list", length(denslevel))
    group_list  <- vector("list", length(denslevel))
    sup_list    <- vector("list", length(denslevel))
    memberships <- vector("list", length(denslevel))
    names(beta_list)  <- d_names
    names(group_list) <- d_names
    names(sup_list)   <- d_names
    memberships <- list()
    for (k in seq(ndens)) {
      splits <- agg.nodes.find(NULL, model$p - 1, model$hc$merge, ID, denslevel[k], leaves_size, model$p)
      if (is.null(splits)) splits <- model$p - 1 # dens.max is beyond the largest density from aggregating all features
      i <- sapply(splits, function(x) if (x < 0) {-x} else{leaf.group(x, leaves_size[x], model$p - 1, model$hc$merge)})
      j <- sapply(1:length(i), function(x) rep(x, len=length(i[[x]])))
      stopifnot(length(unlist(i)) == length(unlist(j)))
      memberships[[k]] <- as.matrix(sparseMatrix(i = unlist(i), j = unlist(j), x = rep(1, len=length(unlist(i)))))
      group_list[[k]] <- as.numeric(memberships[[k]] %*% seq(ncol(memberships[[k]])))
    }
    ######### Fit lasso on features aggregated based on memberships #########
    lammax <- max(sapply(seq(ndens), function(m) max(abs(t(memberships[[m]]) %*% (t(model$X) %*% draw)))/model$n))
    lam <- lammax * exp(seq(0, log(1e-6), len = 3))
    nlam <- length(lam)
    lam_names <- sprintf("lambda=%.6g", as.numeric(lam))
    beta <- list()
    for (k in seq(ndens)) {
      beta[[k]] <- memberships[[k]] %*% glmnet(model$X %*% memberships[[k]], draw, family = "gaussian", lambda = lam,
                                               standardize = F, intercept = F, alpha = 1, maxit = 1e7)$beta
      colnames(beta[[k]]) <- lam_names
      
      # build group.agg / support for EACH lambda column
      GA   <- matrix(NA_integer_, nrow = model$p, ncol = nlam)
      SUP  <- matrix(0L,           nrow = model$p, ncol = nlam)
      
      base_groups <- group_list[[k]]  # cluster labels from the cut
      
      for (t in seq_len(nlam)) {
        wv <- beta[[k]][, t]
        
        # start from cluster labels, then collapse zero entries to one group
        ga <- base_groups
        z  <- which(wv == 0)
        if (length(z) > 0) ga[z] <- min(ga[z])
        
        GA[, t]  <- ga
        SUP[, t] <- as.integer(wv != 0)
      }
      colnames(GA)  <- lam_names
      colnames(SUP) <- lam_names
      
      beta_list[[k]]  <- beta[[k]]
      group_list[[k]] <- GA
      sup_list[[k]]   <- SUP
    }
    #print(beta_list)
    list(
      beta      = beta_list,   # list "height[i]": each p × nλ, colnames "lambda=..."
      group.agg = group_list,  # list "height[i]": each p × nλ (integer labels)
      support   = sup_list     # list "height[i]": each p × nλ (0/1)
    )
  })

