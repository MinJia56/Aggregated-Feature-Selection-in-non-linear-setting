#include <stdlib.h> // for malloc and free
#include <string.h> // for memcpy
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]
using namespace Rcpp;


// [[Rcpp::export]]
Rcpp::List computeAB_polynomial(const arma::mat& Kw,
                       const arma::mat& X,
                       const arma::vec& w,
                       const arma::vec& alpha_new,
                       double degree,
                       double coef0)
{
  // X is n x p
  int n = X.n_rows;
  int p = X.n_cols;

  // 1) Build M = X but each column k scaled by w(k)
  arma::mat M = X; // copy
  for(int k=0; k<p; k++){
    M.col(k) *= w(k);
  }

  // 2) S = M * M^T => n x n
  arma::mat H = M * M.t();

  // 3) Add 1 to every element of S
  arma::mat S = H + coef0 *arma::ones<arma::mat>(n, n);
  S = arma::pow(S, degree - 1);

  // 4) Construct A => n x p
  arma::mat A(n, p, arma::fill::zeros);

  // For each j:
  //   v_j = alpha_new % X.col(j)   (elementwise multiply)
  //   T_j = S * v_j
  //   A.col(j) = 4 * w(j) * X.col(j) % T_j
  for(int j=0; j<p; j++){
    // v_j
    arma::vec v_j = alpha_new % X.col(j);
    // T_j
    arma::vec T_j = S * v_j;
    // final
    A.col(j) = (2.0*degree) * w(j) * ( X.col(j) % T_j );
  }

  arma::mat B = Kw - (2.0*degree) * ( S % H );

  return Rcpp::List::create(
    Rcpp::Named("A") = A,
    Rcpp::Named("B") = B
  );
}

// [[Rcpp::export]]
Rcpp::List computeAB_radial(const arma::mat& Kw,   // n x n precomputed radial kernel matrix
                            const arma::mat& X,    // n x p
                            const arma::vec& w,    // length p
                            const arma::vec& alpha,// length n
                            double lambda)         // radial kernel param
{
  // Dimensions
  int n = X.n_rows;
  int p = X.n_cols;

  // We'll build A (n x p) and B (n x n).
  arma::mat A(n, p, arma::fill::zeros);
  arma::mat B(n, n, arma::fill::zeros);

  // Precompute M = X * diag(w), i.e. scale each column j of X by w[j]
  // so that M(i, j) = X(i, j)* w[j]
  arma::mat M = X; 
  for(int j = 0; j < p; j++){
    M.col(j) *= w[j];
  }

  for(int i = 0; i < n; i++){
    // Extract row i of M and row i of X
    arma::rowvec Mi = M.row(i);   // length p
    arma::rowvec Xi = X.row(i);   // length p

    for(int k = 0; k < n; k++){
      // Weighted difference
      arma::rowvec Mk = M.row(k);
      arma::rowvec Xk = X.row(k);

      arma::rowvec D = Mi - Mk; // p-vector
      double norm2 = arma::dot(D, D);

      // radial kernel value
      double Kw_ik = Kw(i, k);

      arma::rowvec Xik = Xi - Xk;
      arma::rowvec grad_ik = -2.0 * lambda * Kw_ik * (D % Xik); // elementwise product

      // 1) Update A.row(i): add alpha[k]*grad_ik
      A.row(i) += alpha[k] * grad_ik;

      // 2) B(i,k) = Kw_ik - dot(grad_ik, w)
      double dot_gw = 0.0;
      for(int m=0; m < p; m++){
        dot_gw += grad_ik[m] * w[m];
      }
      B(i, k) = Kw_ik - dot_gw;
    }
  }

  // Return A and B in a List
  return Rcpp::List::create(
    Rcpp::Named("A") = A,
    Rcpp::Named("B") = B
  );
}

// [[Rcpp::export]]
Rcpp::List computeAB_linear(const arma::mat& Kw,
                            const arma::mat& X,
                            const arma::vec& w,
                            const arma::vec& alpha)
{
  // ------- dimension checks -------
  const std::size_t n = X.n_rows;
  const std::size_t p = X.n_cols;

  // ------- build A -------
  // t = X^T * alpha  (length p)
  arma::vec t = X.t() * alpha;            // p x 1

  // A_{ij} = 2 * w_j * t_j * X_{ij}
  arma::mat A = X;                        // n x p
  //arma::vec scal = 2.0 * (w % t);         // length p; per‑column scaling
  arma::rowvec scal = (2.0 * (w % t)).t();
  A.each_row() %= scal;                   // scale every column j by scal(j)

  // ------- build B -------
  // For linear kernel: B = Kw - 2 Kw = -Kw
  arma::mat B = -Kw;

  return Rcpp::List::create(
    Rcpp::Named("A") = A,
    Rcpp::Named("B") = B
  );
}

// [[Rcpp::export]]
NumericVector threshold(const NumericVector& b1, const NumericVector& b2, const NumericVector& b3, const NumericVector& b,
                        const NumericVector& r1, const NumericVector& r2, const NumericVector& r, const NumericVector& v1,
                        const NumericVector& v2, const NumericVector& v3, const NumericVector& u1, const NumericVector& u2, double eps1, double eps2) {
  // Compute threshold values for primal residual and dual residual in ADMM.
  int p = b.size(), t_size = b.size();
  NumericVector thres(3);
  thres[0] = std::sqrt((double) 3.0 * p + 2.0 * t_size) * eps1; // absolute error bound
  thres[1] = std::max(std::sqrt(std::inner_product(b1.begin(), b1.end(), b1.begin(), 0.0)
                                + std::inner_product(b2.begin(), b2.end(), b2.end(), 0.0)
                                + std::inner_product(b3.begin(), b3.end(), b3.begin(), 0.0)
                                + std::inner_product(r1.begin(), r1.end(), r1.begin(), 0.0)
                                + std::inner_product(r2.begin(), r2.end(), r2.begin(), 0.0)),
                      std::sqrt(3.0 * std::inner_product(b.begin(), b.end(), b.begin(), 0.0)
                                + 2.0 * std::inner_product(r.begin(), r.end(), r.begin(), 0.0))) * eps2;
  thres[2] = std::sqrt(std::inner_product(v1.begin(), v1.end(), v1.begin(), 0.0)
                       + std::inner_product(v2.begin(), v2.end(), v2.begin(), 0.0)
                       + std::inner_product(v3.begin(), v3.end(), v3.begin(), 0.0)
                       + std::inner_product(u1.begin(), u1.end(), u1.begin(), 0.0)
                       + std::inner_product(u2.begin(), u2.end(), u2.begin(), 0.0)) * eps2;
  return thres;
}

// [[Rcpp::export]]
double pri_Resid(const NumericVector& b1, const NumericVector& b2, const NumericVector& b3, const NumericVector& b,
                 const NumericVector& r1, const NumericVector& r2, const NumericVector& r) {
  // Compute primal residual in ADMM.
  NumericVector diff_b1 = b1 - b;
  NumericVector diff_b2 = b2 - b;
  NumericVector diff_b3 = b3 - b;
  NumericVector diff_r1 = r1 - r;
  NumericVector diff_r2 = r2 - r;
  double ret = std::sqrt(std::inner_product(diff_b1.begin(), diff_b1.end(), diff_b1.begin(), 0.0)
                         + std::inner_product(diff_b2.begin(), diff_b2.end(), diff_b2.begin(), 0.0)
                         + std::inner_product(diff_b3.begin(), diff_b3.end(), diff_b3.begin(), 0.0)
                         + std::inner_product(diff_r1.begin(), diff_r1.end(), diff_r1.begin(), 0.0)
                         + std::inner_product(diff_r2.begin(), diff_r2.end(), diff_r2.begin(), 0.0));
  return ret;
}

// [[Rcpp::export]]
double dual_Resid(const NumericVector& b0, const NumericVector& b, const NumericVector& r0, const NumericVector& r, double rho) {
  NumericVector diff_b = b - b0;
  NumericVector diff_r = r - r0;
  double ret = std::sqrt(3.0 * std::inner_product(diff_b.begin(), diff_b.end(), diff_b.begin(), 0.0)
                         + 2.0 * std::inner_product(diff_r.begin(), diff_r.end(), diff_r.begin(), 0.0)) * rho;
  return ret;
}

// [[Rcpp::export]]
double objval(const arma::mat& X, const arma::mat& y, const NumericVector& b, const NumericVector& r, double lam, double alpha, int n, int t_size) {
  arma::mat b_vec(as<arma::vec>(b));
  arma::mat r_vec(as<arma::vec>(r));
  arma::mat resid = y - X * b_vec;
  double ret = dot(resid, resid)/(2.0 * n) + lam * alpha * accu(abs(r_vec.rows(0, t_size - 2))) + lam * (1.0 - alpha) * accu(abs(b_vec));
  return ret;
}

// [[Rcpp::export]]
List our_solver(const arma::mat& X, const arma::mat& y, const arma::mat& Q, const arma::mat& E, 
                const NumericVector& lam, double alpha, double rho, double eps1, double eps2, int maxite) {
  // Solve our optimization problem at the given alpha value and for a sequence of lambda values
  arma::mat Xty0(X.t() * y);
  NumericVector Xty = wrap(Xty0);
  // Iterate all lambda at the given alpha
  int n = X.n_rows;
  int p = X.n_cols;
  int t_size = Q.n_cols;   // Q.n_cols = dim(null(I|-A)), dimension of the null space of [I|-A], which is |T|
  int nlam = lam.size();
  IntegerVector ites(nlam);
  NumericMatrix bma(p, nlam), rma(t_size, nlam);
  NumericVector b(p), v1(p), v2(p), v3(p), r(t_size), u1(t_size), u2(t_size);
  for (int k = 0; k < nlam; ++k) {
    int ite = 0;
    double pri_resid, dual_resid;
    NumericVector thres, b1, b2, b3(p), b_mean0, r1, r2(t_size), r_mean0, temp1, temp2(p + t_size), b3r2;
    //Rcpp::Rcout << "lambda2: " << lam[k] << std::endl;
    do {
      checkUserInterrupt();
      temp1 = Xty + n * rho * b - n * v1;
      b1 = wrap(E * as<arma::vec>(temp1));

      //Rcpp::Rcout << "--- Iteration: " << ite + 1 << " ---" << std::endl;
      //Rcpp::Rcout << "b: " << b << std::endl;
      //Rcpp::Rcout << "v2: " << v2 << std::endl;
      //Rcpp::Rcout << "b1: " << b1 << std::endl;

      NumericVector term_b = rho *b - v2;
      //b2=lam[k] * (1.0 - alpha)/abs(term_b);
      //Rcpp::Rcout << "temp: " << b2 << std::endl;
      b2 = ifelse(term_b == 0, 0, (b - v2/rho) * pmax((1.0 - lam[k] * (1.0 - alpha)/abs(term_b)),0.0));
      //Rcpp::Rcout << "b2: " << b2 << std::endl;
    
      //b2 = (b - v2/rho) * pmax((1.0 - lam[k] * (1.0 - alpha)/abs(rho * b - v2)), 0.0);

      NumericVector term_r = rho * r - u1;
      r1 = ifelse(term_r == 0, 0, (r - u1/rho) * pmax((1.0 - lam[k] * alpha/abs(term_r)),0.0));

      //r1 = (r - u1/rho) * pmax((1.0 - lam[k] * alpha/abs(rho * r - u1)), 0.0); 
      
      r1[t_size - 1] = r[t_size - 1] - u1[t_size - 1]/rho;  //only w_r=0 where r is the index of root
      for (int i = 0; i < (p + t_size); ++i) {
        if (i < p) {
          temp2[i] = b[i] - v3[i]/rho;
        } else {
          temp2[i] = r[i - p] - u2[i - p]/rho;
        }
      }
      b3r2 = wrap(Q * (Q.t() * as<arma::vec>(temp2)));
      for (int j = 0; j < (p + t_size); ++j) {
        if (j < p) {
          b3[j] = b3r2[j];
        } else {
          r2[j - p] = b3r2[j];
        }
      }
      b_mean0 = clone(b);
      
      b = (b1 + b2 + b3)/3.0;
      //NumericVector b_avg = (b1 + b2 + b3) / 3.0;
      //for(int j = 0; j < p; ++j) {
        //if (b_avg[j] < 0.0){
            //b_avg[j] = 0.0;
        //}else if (b_avg[j] >= 1.0) {
            //b_avg[j] = 1.0;
        //}
      //}
      //b = b_avg;

      v1 += rho * (b1 - b);
      v2 += rho * (b2 - b);
      v3 += rho * (b3 - b);
      r_mean0 = clone(r);
      r = (r1 + r2)/2.0;
      u1 += rho * (r1 - r);
      u2 += rho * (r2 - r);
      // Update ite, threshold values and residual values for comparison
      ite += 1;
      thres = threshold(b1, b2, b3, b, r1, r2, r, v1, v2, v3, u1, u2, eps1, eps2);
      pri_resid = pri_Resid(b1, b2, b3, b, r1, r2, r);
      dual_resid = dual_Resid(b_mean0, b, r_mean0, r, rho);
      //if (ite % 100 == 0) {
      //  Rcout << "Iteration " << ite << "at lam[" << k << "]) with objval = " << objval(X, y, b, r, lam[k], alpha, n, t_size)
      //        << ", pri_resid = " << pri_resid << " and dual_resid = " << dual_resid << "." << std::endl;
      //}
    } while (ite < maxite && !(pri_resid <= thres[0] + thres[1] && dual_resid <= thres[0] + thres[2]) && !(pri_resid <= 1.0e-7 && dual_resid <= 1.0e-7));
    bma(_, k) = b2; // returning b2 for exact sparsity in beta
    rma(_, k) = r1; // returning r1 for exact sparsity in gamma
    ites(k) = ite;
  }
  List ret;
  ret["beta"] = bma;
  ret["gamma"] = rma;
  ret["ites"] = ites;
  return ret;
}

// [[Rcpp::export]]
arma::mat svdA (const arma::sp_mat& A) {
  // Compute the null space of (I:-A)
  int p = A.n_rows;
  arma::mat M(join_rows(arma::speye(p, p), -A));
  arma::mat Q = null(M);
  return Q;
}

// [[Rcpp::export]]
arma::mat svdX (const arma::mat& X, double rho) {
  // Compute matrix E in updating beta 1
  int n = X.n_rows;
  int p = X.n_cols;
  arma::mat U;
  arma::vec s;
  arma::mat V;
  svd_econ(U, s, V, X);
  arma::mat E;
  if (n < p) {
    E = V * diagmat(arma::pow(square(s) + 1.0 * n * rho, -1.0)) * V.t() + (arma::eye(p, p) - V * V.t()) / (1.0 * n * rho);
  } else {
    E = V * diagmat(arma::pow(square(s) + 1.0 * n * rho, -1.0)) * V.t();
  }
  return E;
}


// [[Rcpp::export]]
arma::mat computeKw_polynomial(const arma::mat& X,
                        const arma::vec& w,
                        double degree,
                        double coef0) {
  // Scale columns of X by w
  arma::mat M = X;
  for(int j = 0; j < X.n_cols; ++j) {
    M.col(j) *= w(j);
  }
  // Gram matrix + coef0
  arma::mat K = M * M.t();
  K += coef0;
  // Raise to power
  if(degree != 1.0) K = arma::pow(K, degree);
  return K;
}


// [[Rcpp::export]]
arma::mat computeKw_radial(const arma::mat& X, const arma::vec& w, double lambda) {
    int n = X.n_rows;
    
    // Precompute weighted X: each row i multiplied elementwise by w
    arma::mat weightedX = X.each_row() % w.t();
    
    arma::mat Kw(n, n);
    
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            arma::rowvec diff = weightedX.row(i) - weightedX.row(j);
            double sqsum    = arma::dot(diff, diff);
            Kw(i, j)        = std::exp(-lambda * sqsum);
        }
    }
    
    return Kw;
}

// [[Rcpp::export]]
arma::mat computeKw_linear(const arma::mat& X, const arma::vec& w) {
  arma::mat M = X;                       // n x p
  for (arma::uword j = 0; j < M.n_cols; ++j) {
    M.col(j) *= w(j);
  }

  // Weighted Gram matrix
  // Kw = (X * diag(w)) * (X * diag(w))^T = X * diag(w^2) * X^T
  arma::mat Kw = M * M.t();              // n x n

  return Kw;
}


// [[Rcpp::export]]
Rcpp::List knife_algorithm_polynomial_cpp(const arma::mat& X,
                                          const arma::vec& Y,
                                          double lambda1,
                                          const arma::vec& lambda2,
                                          const arma::mat& A_tilde,
                                          const arma::mat& Q,
                                          const arma::vec& omega,
                                          const arma::vec& omega_prime,
                                          const arma::vec& gamma_init,
                                          const arma::vec& w_init,
                                          double mu,
                                          double degree,
                                          double coef0,
                                          int max_iter = 100,
                                          double tol = 1e-4,
                                          double rho = 1e-2,
                                          double eps1 = 1e-6,
                                          double eps2 = 1e-5,
                                          int maxite = 100000) {
  int n = X.n_rows;
  int p = X.n_cols;
  int T = A_tilde.n_cols;
  int L = lambda2.n_elem;

  arma::mat alpha_mat(n, L);
  arma::mat gamma_mat(T, L);
  arma::mat w_mat(p, L);

  Rcpp::Function glmnet("glmnet");
  arma::vec gamma;
  arma::vec w;
  arma::vec alpha(n);

  // — warm‐start set up —
  if ( gamma_init.n_elem == static_cast<arma::uword>(T) ) {
    gamma = gamma_init;
  } else {
    gamma = arma::randu<arma::vec>(T) / (T - p + 1);
  }

  if ( w_init.n_elem == static_cast<arma::uword>(p) ) {
    w = w_init;
  } else {
    w = A_tilde * gamma;
  }


  // now loop over lambda2, always starting from the *previous* (gamma,w)
  for(int i2 = 0; i2 < L; ++i2) {
    for(int iter = 0; iter < max_iter; ++iter) {
      arma::mat Kw = computeKw_polynomial(X, w, degree, coef0);
      arma::mat M = (1.0/n) * Kw + 2.0 * lambda1 * arma::eye<arma::mat>(n, n);
      arma::vec alpha_new = (1.0/n) * arma::solve(M, Y);

      // Compute A and B via C++ helper
      Rcpp::List out = computeAB_polynomial(Kw, X, w, alpha_new, degree, coef0);
      arma::mat A = out["A"];
      arma::mat B = out["B"];

      arma::mat X_use = A;
      arma::vec y_use = Y - (B * alpha_new + (n * lambda1) * alpha_new);

      arma::mat E = svdX(X_use, rho);

      arma::vec gamma_new;
      arma::vec w_new;
      // in the glmnet we have tried wrap(X_use * A_tilde) and wrap(y_use) before but now removed since A_tilde is not sparse anymore
      if(mu == 1.0) {
        // Call glmnet R function for lasso 
        Rcpp::List fit = glmnet(X_use * A_tilde, y_use,
                                Named("family") = "gaussian",
                                Named("lambda") = NumericVector::create(lambda2[i2]),
                                Named("standardize") = false,
                                Named("intercept") = false,
                                Named("penalty.factor") = wrap(omega_prime),
                                Named("thresh") = std::min(eps1, eps2),
                                Named("maxit") = maxite);
        NumericMatrix beta = fit["beta"];
        NumericVector beta_col = beta(_, 0);
        gamma_new = as<arma::vec>(beta_col);
        w_new = A_tilde * gamma_new;
      } else {
        // Call our_solver for general case
        NumericVector lam_vec = NumericVector::create(lambda2[i2]);
        Rcpp::List fit = our_solver(X_use, arma::mat(y_use), Q, E,
                                    lam_vec, mu, rho, eps1, eps2, maxite);
        w_new = as<arma::vec>(fit["beta"]);
        gamma_new = as<arma::vec>(fit["gamma"]);
      }
      // Convergence check
      if(arma::max(arma::abs(w - w_new)) < tol &&
         arma::max(arma::abs(gamma - gamma_new)) < tol &&
         arma::max(arma::abs(alpha_new - alpha)) < tol) {
        alpha = alpha_new;
        w = w_new;
        gamma = gamma_new;
        Rcpp::Rcout << "    lambda2[" << i2  << "] converged at iter " << iter << "\n";
        break;
      }

      alpha = alpha_new;
      w = w_new;
      gamma = gamma_new;
      Rcpp::Rcout << "    Completed iter " << iter  << " for lambda2[" << i2 << "]\n";
    }

    alpha_mat.col(i2) = alpha;
    gamma_mat.col(i2) = gamma;
    w_mat.col(i2)     = w;
    Rcpp::Rcout << "Finished cycle for lambda2[" << i2  << "] = " << lambda2[i2] << "\n";
  }

  List ret;
  ret["alpha"] = alpha_mat;
  ret["gamma"] = gamma_mat;
  ret["w"] = w_mat;
  return ret;
}


// [[Rcpp::export]]
Rcpp::List kernel_fit_polynomial_cpp(const arma::mat& X,
                                    const arma::vec& y,
                                    const arma::mat& A_tilde,
                                    const arma::mat& Q,
                                    const arma::vec& omega,
                                    const arma::vec& omega_prime,
                                    double lambda1 = 1.0,
                                    Nullable<NumericVector> lambda2_in = R_NilValue,
                                    Nullable<NumericVector> mu_in = R_NilValue,
                                    int nlam2 = 50,
                                    int nmu   = 10,
                                    double lam2_min_ratio = 1e-6,
                                    int max_iter = 300,
                                    double tol = 1e-4) {
  NumericVector lambda2_vec;
  if(lambda2_in.isNull()) {
    arma::vec tXy = arma::abs(X.t() * y) / X.n_rows;
    //Rcpp::Rcout << "max lambda2: " << tXy << std::endl;
    double maxv = tXy.max();
    arma::vec seqv = maxv * arma::exp(arma::linspace(0, std::log(lam2_min_ratio), nlam2));
    seqv = arma::reverse(seqv);
    lambda2_vec = wrap(seqv);
  } else {
    lambda2_vec = lambda2_in.get();
  }
  arma::vec lambda2 = as<arma::vec>(lambda2_vec);

  NumericVector mu_vec;
  if(mu_in.isNull()) {
    // still haven't figured out how to deal with mu=0 and 1, maybe need to write mu=0 separately in cpp and mu=1 in R
    mu_vec = wrap( arma::linspace(0.1, 0.9, nmu) );
  } else {
    mu_vec = mu_in.get();
  }

  int nmu_len = mu_vec.size();

  List w_list(nmu_len), gamma_list(nmu_len), alpha_list(nmu_len);

  // placeholders for the *last* (gamma,w) of the previous mu
  arma::mat prev_w, prev_gamma;
  int T = A_tilde.n_cols;
  int p = X.n_cols;
  for(int i = 0; i < nmu_len; ++i) {
    double mu_val = mu_vec[i];
    arma::vec gamma_seed=arma::randu<arma::vec>(T) / (T - p + 1);
    arma::vec w_seed=A_tilde*gamma_seed;
    Rcpp::List res = knife_algorithm_polynomial_cpp(
      X, y, lambda1, lambda2, A_tilde, Q,
      omega, omega_prime,
      gamma_seed, w_seed,
      mu_val, 2.0, 1.0,
      max_iter, tol, 1e-2, 1e-6, 1e-5, 100000);

    w_list[i]     = res["w"];
    gamma_list[i] = res["gamma"];
    alpha_list[i] = res["alpha"];
    Rcpp::Rcout << "Finished cycle for mu[" << i  << "] = " << mu_val << "\n";

    // stash for the next mu‐iteration
    prev_w      = as<arma::mat>( res["w"]     );
    prev_gamma  = as<arma::mat>( res["gamma"] );
  }

  return Rcpp::List::create(
    Named("w")       = w_list,
    Named("gamma")   = gamma_list,
    Named("alpha")   = alpha_list,
    Named("lambda2") = lambda2,
    Named("mu")      = mu_vec
  );
}


// [[Rcpp::export]]
Rcpp::List knife_algorithm_radial_cpp(const arma::mat& X,
                                          const arma::vec& Y,
                                          double lambda1,
                                          const arma::vec& lambda2,
                                          const arma::mat& A_tilde,
                                          const arma::mat& Q,
                                          const arma::vec& omega,
                                          const arma::vec& omega_prime,
                                          const arma::vec& gamma_init,
                                          const arma::vec& w_init,
                                          double mu,
                                          double lambda,
                                          int max_iter = 100,
                                          double tol = 1e-4,
                                          double rho = 1e-2,
                                          double eps1 = 1e-6,
                                          double eps2 = 1e-5,
                                          int maxite = 100000) {
  int n = X.n_rows;
  int p = X.n_cols;
  int T = A_tilde.n_cols;
  int L = lambda2.n_elem;

  arma::mat alpha_mat(n, L);
  arma::mat gamma_mat(T, L);
  arma::mat w_mat(p, L);

  Rcpp::Function glmnet("glmnet");
  arma::vec gamma;
  arma::vec w;
  arma::vec alpha(n);

  // — warm‐start set up —
  if ( gamma_init.n_elem == static_cast<arma::uword>(T) ) {
    gamma = gamma_init;
  } else {
    gamma = arma::randu<arma::vec>(T) / (T - p + 1);
  }

  if ( w_init.n_elem == static_cast<arma::uword>(p) ) {
    w = w_init;
  } else {
    w = A_tilde * gamma;
  }


  // now loop over lambda2, always starting from the *previous* (gamma,w)
  for(int i2 = 0; i2 < L; ++i2) {
    for(int iter = 0; iter < max_iter; ++iter) {
      arma::mat Kw = computeKw_radial(X, w, lambda);
      arma::mat M = (1.0/n) * Kw + 2.0 * lambda1 * arma::eye<arma::mat>(n, n);
      arma::vec alpha_new = (1.0/n) * arma::solve(M, Y);

      // Compute A and B via C++ helper
      Rcpp::List out = computeAB_radial(Kw, X, w, alpha_new, lambda);
      arma::mat A = out["A"];
      arma::mat B = out["B"];

      arma::mat X_use = A;
      arma::vec y_use = Y - (B * alpha_new + (n * lambda1) * alpha_new);

      arma::mat E = svdX(X_use, rho);

      arma::vec gamma_new;
      arma::vec w_new;
      // in the glmnet we have tried wrap(X_use * A_tilde) and wrap(y_use) before but now removed since A_tilde is not sparse anymore
      if(mu == 1.0) {
        // Call glmnet R function for lasso 
        Rcpp::List fit = glmnet(X_use * A_tilde, y_use,
                                Named("family") = "gaussian",
                                Named("lambda") = NumericVector::create(lambda2[i2]),
                                Named("standardize") = false,
                                Named("intercept") = false,
                                Named("penalty.factor") = wrap(omega_prime),
                                Named("thresh") = std::min(eps1, eps2),
                                Named("maxit") = maxite);
        NumericMatrix beta = fit["beta"];
        NumericVector beta_col = beta(_, 0);
        gamma_new = as<arma::vec>(beta_col);
        w_new = A_tilde * gamma_new;
      } else {
        // Call our_solver for general case
        NumericVector lam_vec = NumericVector::create(lambda2[i2]);
        Rcpp::List fit = our_solver(X_use, arma::mat(y_use), Q, E,
                                    lam_vec, mu, rho, eps1, eps2, maxite);
        w_new = as<arma::vec>(fit["beta"]);
        //Rcpp::Rcout << "w: " << w_new << std::endl;
        gamma_new = as<arma::vec>(fit["gamma"]);
      }
      // Convergence check
      if(arma::max(arma::abs(w - w_new)) < tol &&
         arma::max(arma::abs(gamma - gamma_new)) < tol &&
         arma::max(arma::abs(alpha_new - alpha)) < tol) {
        alpha = alpha_new;
        w = w_new;
        gamma = gamma_new;
        Rcpp::Rcout << "    lambda2[" << i2  << "] converged at iter " << iter << "\n";
        break;
      }

      alpha = alpha_new;
      w = w_new;
      gamma = gamma_new;
      Rcpp::Rcout << "    Completed iter " << iter  << " for lambda2[" << i2 << "]\n";
    }

    alpha_mat.col(i2) = alpha;
    gamma_mat.col(i2) = gamma;
    w_mat.col(i2)     = w;
    Rcpp::Rcout << "Finished cycle for lambda2[" << i2  << "] = " << lambda2[i2] << "\n";
  }
  
  List ret;
  ret["alpha"] = alpha_mat;
  ret["gamma"] = gamma_mat;
  ret["w"] = w_mat;
  return ret;
}


// [[Rcpp::export]]
Rcpp::List kernel_fit_radial_cpp(const arma::mat& X,
                                    const arma::vec& y,
                                    const arma::mat& A_tilde,
                                    const arma::mat& Q,
                                    const arma::vec& omega,
                                    const arma::vec& omega_prime,
                                    double lambda1 = 1.0,
                                    Nullable<NumericVector> lambda2_in = R_NilValue,
                                    Nullable<NumericVector> mu_in = R_NilValue,
                                    int nlam2 = 50,
                                    int nmu   = 10,
                                    double lam2_min_ratio = 1e-6,
                                    int max_iter = 1,
                                    double tol = 1e-4) {
  NumericVector lambda2_vec;
  if(lambda2_in.isNull()) {
    //arma::vec tXy = arma::abs(X.t() * y) / X.n_rows;
    //double maxv = tXy.max();
    //arma::vec seqv = maxv * arma::exp(arma::linspace(-4, std::log(lam2_min_ratio), nlam2));
    arma::vec seqv = arma::exp(arma::linspace(-5, std::log(lam2_min_ratio), nlam2));
    seqv = arma::reverse(seqv);
    lambda2_vec = wrap(seqv);
  } else {
    lambda2_vec = lambda2_in.get();
  }
  arma::vec lambda2 = as<arma::vec>(lambda2_vec);

  NumericVector mu_vec;
  if(mu_in.isNull()) {
    // still haven't figured out how to deal with mu=0 and 1, maybe need to write mu=0 separately in cpp and mu=1 in R
    mu_vec = wrap( arma::linspace(0.1, 0.9, nmu) );
  } else {
    mu_vec = mu_in.get();
  }

  int nmu_len = mu_vec.size();

  List w_list(nmu_len), gamma_list(nmu_len), alpha_list(nmu_len);

  // placeholders for the *last* (gamma,w) of the previous mu
  arma::mat prev_w, prev_gamma;
  int T = A_tilde.n_cols;
  int p = X.n_cols;
  for(int i = 0; i < nmu_len; ++i) {
    double mu_val = mu_vec[i];
    arma::vec gamma_seed=arma::randu<arma::vec>(T) / (T - p + 1);
    arma::vec w_seed=A_tilde*gamma_seed;
    Rcpp::List res = knife_algorithm_radial_cpp(
      X, y, lambda1, lambda2, A_tilde, Q,
      omega, omega_prime,
      gamma_seed, w_seed,
      mu_val, (0.1/p),
      max_iter, tol, 1e-5, 1e-6, 1e-5, 100000);

    w_list[i]     = res["w"];
    gamma_list[i] = res["gamma"];
    alpha_list[i] = res["alpha"];
    Rcpp::Rcout << "Finished cycle for mu[" << i  << "] = " << mu_val << "\n";

    // stash for the next mu‐iteration
    prev_w      = as<arma::mat>( res["w"]     );
    prev_gamma  = as<arma::mat>( res["gamma"] );
  }

  return Rcpp::List::create(
    Named("w")       = w_list,
    Named("gamma")   = gamma_list,
    Named("alpha")   = alpha_list,
    Named("lambda2") = lambda2,
    Named("mu")      = mu_vec
  );
}

// [[Rcpp::export]]
Rcpp::List knife_algorithm_linear_cpp(const arma::mat& X,
                                          const arma::vec& Y,
                                          double lambda1,
                                          const arma::vec& lambda2,
                                          const arma::mat& A_tilde,
                                          const arma::mat& Q,
                                          const arma::vec& omega,
                                          const arma::vec& omega_prime,
                                          const arma::vec& gamma_init,
                                          const arma::vec& w_init,
                                          double mu,
                                          int max_iter = 100,
                                          double tol = 1e-4,
                                          double rho = 1e-2,
                                          double eps1 = 1e-6,
                                          double eps2 = 1e-5,
                                          int maxite = 100000) {
  int n = X.n_rows;
  int p = X.n_cols;
  int T = A_tilde.n_cols;
  int L = lambda2.n_elem;

  arma::mat alpha_mat(n, L);
  arma::mat gamma_mat(T, L);
  arma::mat w_mat(p, L);

  Rcpp::Function glmnet("glmnet");
  arma::vec gamma;
  arma::vec w;
  arma::vec alpha(n);

  // — warm‐start set up —
  if ( gamma_init.n_elem == static_cast<arma::uword>(T) ) {
    gamma = gamma_init;
  } else {
    gamma = arma::randu<arma::vec>(T) / (T - p + 1);
  }

  if ( w_init.n_elem == static_cast<arma::uword>(p) ) {
    w = w_init;
  } else {
    w = A_tilde * gamma;
  }


  // now loop over lambda2, always starting from the *previous* (gamma,w)
  for(int i2 = 0; i2 < L; ++i2) {
    for(int iter = 0; iter < max_iter; ++iter) {
      arma::mat Kw = computeKw_linear(X, w);
      arma::mat M = (1.0/n) * Kw + 2.0 * lambda1 * arma::eye<arma::mat>(n, n);
      arma::vec alpha_new = (1.0/n) * arma::solve(M, Y);

      // Compute A and B via C++ helper
      Rcpp::List out = computeAB_linear(Kw, X, w, alpha_new);
      arma::mat A = out["A"];
      arma::mat B = out["B"];

      arma::mat X_use = A;
      arma::vec y_use = Y - (B * alpha_new + (n * lambda1) * alpha_new);

      arma::mat E = svdX(X_use, rho);

      arma::vec gamma_new;
      arma::vec w_new;
      // in the glmnet we have tried wrap(X_use * A_tilde) and wrap(y_use) before but now removed since A_tilde is not sparse anymore
      if(mu == 1.0) {
        // Call glmnet R function for lasso 
        Rcpp::List fit = glmnet(X_use * A_tilde, y_use,
                                Named("family") = "gaussian",
                                Named("lambda") = NumericVector::create(lambda2[i2]),
                                Named("standardize") = false,
                                Named("intercept") = false,
                                Named("penalty.factor") = wrap(omega_prime),
                                Named("thresh") = std::min(eps1, eps2),
                                Named("maxit") = maxite);
        NumericMatrix beta = fit["beta"];
        NumericVector beta_col = beta(_, 0);
        gamma_new = as<arma::vec>(beta_col);
        w_new = A_tilde * gamma_new;
      } else {
        // Call our_solver for general case
        NumericVector lam_vec = NumericVector::create(lambda2[i2]);
        Rcpp::List fit = our_solver(X_use, arma::mat(y_use), Q, E,
                                    lam_vec, mu, rho, eps1, eps2, maxite);
        w_new = as<arma::vec>(fit["beta"]);
        gamma_new = as<arma::vec>(fit["gamma"]);
      }
      // Convergence check
      if(arma::max(arma::abs(w - w_new)) < tol &&
         arma::max(arma::abs(gamma - gamma_new)) < tol &&
         arma::max(arma::abs(alpha_new - alpha)) < tol) {
        alpha = alpha_new;
        w = w_new;
        gamma = gamma_new;
        Rcpp::Rcout << "    lambda2[" << i2  << "] converged at iter " << iter << "\n";
        break;
      }

      alpha = alpha_new;
      w = w_new;
      gamma = gamma_new;
      Rcpp::Rcout << "    Completed iter " << iter  << " for lambda2[" << i2 << "]\n";
    }

    alpha_mat.col(i2) = alpha;
    gamma_mat.col(i2) = gamma;
    w_mat.col(i2)     = w;
    Rcpp::Rcout << "Finished cycle for lambda2[" << i2  << "] = " << lambda2[i2] << "\n";
  }

  List ret;
  ret["alpha"] = alpha_mat;
  ret["gamma"] = gamma_mat;
  ret["w"] = w_mat;
  return ret;
}


// [[Rcpp::export]]
Rcpp::List kernel_fit_linear_cpp(const arma::mat& X,
                                    const arma::vec& y,
                                    const arma::mat& A_tilde,
                                    const arma::mat& Q,
                                    const arma::vec& omega,
                                    const arma::vec& omega_prime,
                                    double lambda1 = 1.0,
                                    Nullable<NumericVector> lambda2_in = R_NilValue,
                                    Nullable<NumericVector> mu_in = R_NilValue,
                                    int nlam2 = 50,
                                    int nmu   = 10,
                                    double lam2_min_ratio = 1e-6,
                                    int max_iter = 10,
                                    double tol = 1e-4) {
  NumericVector lambda2_vec;
  if(lambda2_in.isNull()) {
    arma::vec tXy = arma::abs(X.t() * y) / X.n_rows;
    double maxv = tXy.max();
    arma::vec seqv = maxv * arma::exp(arma::linspace(-1, std::log(lam2_min_ratio), nlam2));
    seqv = arma::reverse(seqv);
    lambda2_vec = wrap(seqv);
  } else {
    lambda2_vec = lambda2_in.get();
  }
  arma::vec lambda2 = as<arma::vec>(lambda2_vec);

  NumericVector mu_vec;
  if(mu_in.isNull()) {
    // still haven't figured out how to deal with mu=0 and 1, maybe need to write mu=0 separately in cpp and mu=1 in R
    mu_vec = wrap( arma::linspace(0.1, 0.9, nmu) );
  } else {
    mu_vec = mu_in.get();
  }

  int nmu_len = mu_vec.size();

  List w_list(nmu_len), gamma_list(nmu_len), alpha_list(nmu_len);

  // placeholders for the *last* (gamma,w) of the previous mu
  arma::mat prev_w, prev_gamma;
  int T = A_tilde.n_cols;
  int p = X.n_cols;
  for(int i = 0; i < nmu_len; ++i) {
    double mu_val = mu_vec[i];
    arma::vec gamma_seed=arma::randu<arma::vec>(T) / (T - p + 1);
    arma::vec w_seed=A_tilde*gamma_seed;
    Rcpp::List res = knife_algorithm_linear_cpp(
      X, y, lambda1, lambda2, A_tilde, Q,
      omega, omega_prime,
      gamma_seed, w_seed,
      mu_val, 
      max_iter, tol, 1e-2, 1e-6, 1e-5, 100000);

    w_list[i]     = res["w"];
    gamma_list[i] = res["gamma"];
    alpha_list[i] = res["alpha"];
    Rcpp::Rcout << "Finished cycle for mu[" << i  << "] = " << mu_val << "\n";

    // stash for the next mu‐iteration
    prev_w      = as<arma::mat>( res["w"]     );
    prev_gamma  = as<arma::mat>( res["gamma"] );
  }

  return Rcpp::List::create(
    Named("w")       = w_list,
    Named("gamma")   = gamma_list,
    Named("alpha")   = alpha_list,
    Named("lambda2") = lambda2,
    Named("mu")      = mu_vec
  );
}


// [[Rcpp::export]]
double backtracking_line_search(
    const arma::vec &w,
    const arma::vec &delta_w,
    const arma::mat &A,
    const arma::mat &B,
    const arma::vec &alpha,
    const arma::vec &Y,
    double lambda1,
    double lambda2,
    double tol = 1e-6   // min step size
) {
    int n = Y.n_elem;

    // 1) full objective as before
    auto full_obj = [&](const arma::vec &wv) {
        arma::vec resid = Y - (B * alpha + A * wv);
        double loss = arma::dot(resid, resid) / (2.0 * n);
        double pen1 = lambda1 * arma::as_scalar(alpha.t() * A * wv);
        double pen2 = lambda2 * arma::accu(arma::abs(wv));
        return loss + pen1 + pen2;
    };

    // 2) slice(u) ≔ full_obj(w + u·delta_w), no clamping here
    auto slice = [&](double u) {
        return full_obj(w + u * delta_w);
    };

    // 3) compute the largest u_max so that 0 ≤ w + u*delta_w ≤ 1
    double u_max = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < w.n_elem; ++i) {
        if (delta_w[i] > 0.0) {
            // w[i] + u*delta_w[i] ≤ 1  ⇒  u ≤ (1−w[i]) / delta_w[i]
            u_max = std::min(u_max, (1.0 - w[i]) / delta_w[i]);
        }
        else if (delta_w[i] < 0.0) {
            // w[i] + u*delta_w[i] ≥ 0  ⇒  u ≤ w[i] / (−delta_w[i])
            u_max = std::min(u_max, w[i] / -delta_w[i]);
        }
        // if delta_w[i] == 0, no constraint from that coordinate
    }

    // if there's no positive feasible step, return 0
    if (u_max <= 0.0 || ! std::isfinite(u_max)) {
        return 0.0;
    }

    // 4) backtracking: start at the maximum feasible step
    double u      = u_max;
    const double beta = 0.5;         // shrink factor
    double f0     = slice(0.0);      // objective at u = 0
    double f_trial= slice(u);

    // keep halving u until we get descent or u falls below tol
    while (f_trial > f0 && u > tol) {
        u *= beta;
        f_trial = slice(u);
    }

    return u;
}


// [[Rcpp::export]]
double backtracking_line_search_weighted(
    const arma::vec &w,
    const arma::vec &delta_w,
    const arma::vec &weights,
    const arma::mat &A,
    const arma::mat &B,
    const arma::vec &alpha,
    const arma::vec &Y,
    double lambda1,
    double lambda2,
    double mu,
    double tol = 1e-6   // min step size
) {
    int n = Y.n_elem;

    // 1) full objective as before
    auto full_obj = [&](const arma::vec &wv) {
        arma::vec resid = Y - (B * alpha + A * wv);
        double loss = arma::dot(resid, resid) / (2.0 * n);
        double pen1 = lambda1 * arma::as_scalar(alpha.t() * A * wv);
        double pen2 = lambda2 * mu * arma::accu(arma::abs(wv));
        double pen3 = lambda2 * (1-mu) * arma::as_scalar(weights.t() * arma::abs(wv));
        return loss + pen1 + pen2 + pen3;
    };

    // 2) slice(u) ≔ full_obj(w + u·delta_w), no clamping here
    auto slice = [&](double u) {
        return full_obj(w + u * delta_w);
    };

    // 3) compute the largest u_max so that 0 ≤ w + u*delta_w ≤ 1
    double u_max = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < w.n_elem; ++i) {
        if (delta_w[i] > 0.0) {
            // w[i] + u*delta_w[i] ≤ 1  ⇒  u ≤ (1−w[i]) / delta_w[i]
            u_max = std::min(u_max, (1.0 - w[i]) / delta_w[i]);
        }
        else if (delta_w[i] < 0.0) {
            // w[i] + u*delta_w[i] ≥ 0  ⇒  u ≤ w[i] / (−delta_w[i])
            u_max = std::min(u_max, w[i] / -delta_w[i]);
        }
        // if delta_w[i] == 0, no constraint from that coordinate
    }

    // if there's no positive feasible step, return 0
    if (u_max <= 0.0 || ! std::isfinite(u_max)) {
        return 0.0;
    }

    // 4) backtracking: start at the maximum feasible step
    double u      = u_max;
    const double beta = 0.5;         // shrink factor
    double f0     = slice(0.0);      // objective at u = 0
    double f_trial= slice(u);

    // keep halving u until we get descent or u falls below tol
    while (f_trial > f0 && u > tol) {
        u *= beta;
        f_trial = slice(u);
    }

    return u;
}
