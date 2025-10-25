data {
  int<lower=1> N;                      // Total number of patients
  int<lower=0> M;                      // Number of covariates
  matrix[N, M] X;                      // Covariate matrix
  int<lower=0> K;                      // Number of binary codes
  int<lower=0, upper=1> codes[N, K];   // Binary code matrix
  int<lower=0> J;                      // Number of continuous vars with missingness
  real Y_miss[N, J];                   // Continuous variables with missingness
  int<lower=0, upper=1> missing[N, J]; // Missingness indicator

  // Pass in prior specifications
  real beta0_mean;       // prior mean for latent class intercept
  real<lower=0> beta0_sd;                                                // prior sd for latent class intercept
  vector[M] betas_mean;  // prior mean for latent class coefficients
  vector<lower=0>[M] betas_sd;                                           // prior sd for latent class coefficients
  
  vector<lower=0, upper=1>[K] betaD_codes_dependent;     // indicators to make prior for D coefficient depend on intercept
  matrix[K, 2] betas_codes_mean;         // priors mean for codes coefficients
  matrix<lower=0>[K, 2] betas_codes_sd;  // priors sd for codes coefficients
 
  // int<lower=0, upper=1> betaD_Y_miss_dependent[J];     // indicators to make prior for D coefficient depend on intercept
  vector<lower=0, upper=1>[J] betaD_Y_miss_dependent;     // indicators to make prior for D coefficient depend on intercept
  matrix[J, 2] betas_Y_miss_mean;            // priors mean for Y_miss coefficients
  matrix<lower=0>[J, 2] betas_Y_miss_sd;     // priors sd for Y_miss coefficients
  vector[J] Y_miss_sigma_mean;              // priors for mean of sd of Y_miss
  vector<lower=0>[J] Y_miss_sigma_sd;       // priors for sd of sd of Y_miss

  matrix[(2 + M), J] betas_missing_mean;         // priors mean for missing indicators coefficients
  matrix<lower=0>[(2 + M), J] betas_missing_sd;  // priors sd for  missing indicators coefficients
  
  // Pass in parameter boundaries
  real beta0_lower;                      // lower bound for latent class intercept
  real beta0_upper;                      // upper bound for latent class intercept
  
  vector[M] betas_lower;                // lower bound for latent class coefficients
  vector[M] betas_upper;                // upper bound for latent class coefficients
  
  matrix[K,2] betas_codes_lower;        // lower bound for codes coefficients
  matrix[K,2] betas_codes_upper;        // upper bound for codes coefficients
  
  matrix[J,2] betas_Y_miss_lower;       // lower bound for Y_miss coefficients
  matrix[J,2] betas_Y_miss_upper;       // upper bound for Y_miss coefficients
  
  matrix[2 + M,2] betas_missing_lower;  // lower bound for missing coefficients
  matrix[2 + M,2] betas_missing_upper;  // upper upper for missing coefficients
}

transformed data {
  int D[2] = {0, 1};  // Possible values of D (0 and 1)
}

parameters {
  real<lower=beta0_lower, upper=beta0_upper> beta0;                      // Intercept for latent variable
  vector<lower=betas_lower, upper=betas_upper>[M] betas;                 // Coefficients for latent variable
//   real a0[N];                   // can be used if want random intercept

  vector<lower=betas_codes_lower[,1], upper=betas_codes_upper[,1]>[K] betas_codes_int;        // Coefficients for binary codes (intercept)
  vector<lower=betas_codes_lower[,2] - betas_codes_int.*betaD_codes_dependent, upper=betas_codes_upper[,2]- betas_codes_int.*betaD_codes_dependent>[K] betas_codes_D;        // Coefficients for binary codes (slope)

  matrix<lower=betas_missing_lower, upper=betas_missing_upper>[2 + M, J] betas_missing;         // Coefficients for missingness
  matrix<lower=betas_Y_miss_lower, upper=betas_Y_miss_upper>[J, 2] betas_Y_miss;            // Coefficients for continuous variables (no missing)
  real<lower=0> Y_miss_sigma[J];        // SD for continuous variables (no missing)
}

transformed parameters {
  
  matrix[K, 2] betas_codes = append_col(betas_codes_int, betas_codes_D);
  
  // Likelihood
  matrix[N, 2] lp = rep_matrix(0, N, 2);

  for (j in 1:2) {
    vector[K] lp_codes = betas_codes[,1] + D[j]*betas_codes[,2];
    vector[J] lp_Y_miss = betas_Y_miss[,1] + D[j]*betas_Y_miss[,2];

    for (n in 1:N) {
    
      real lq = bernoulli_logit_lpmf(D[j] | beta0 + dot_product(X[n], betas));
      // real lq = bernoulli_logit_lpmf(D[j] |  a0[n] + dot_product(X[n], betas));

      real lq_codes = 0;
      real lq_missing = 0;
      real lq_Y_miss = 0;

      // Contributions from binary codes
      for (k in 1:K) {
        lq_codes += bernoulli_logit_lpmf(codes[n, k] | lp_codes[k]);
      }
      
      // Contributions from missingness indicators
      for (l in 1:J) {
        lq_missing += bernoulli_logit_lpmf(missing[n, l] | betas_missing[1, l] + dot_product(X[n], betas_missing[2:M+1, l]) + D[j] * betas_missing[M+2, l]);
        if (missing[n, l] == 0) {
          lq_Y_miss += normal_lpdf(Y_miss[n, l] | lp_Y_miss[l], Y_miss_sigma[l]);
        }
      }
      
      lp[n, j] = lq + lq_codes + lq_missing + lq_Y_miss;
    }
  }
}

model {
  
  // Pass in priors
  beta0 ~ normal(beta0_mean, beta0_sd);
  betas ~ normal(betas_mean, betas_sd);
  
  to_vector(betas_codes) ~ normal(to_vector(betas_codes_mean), to_vector(betas_codes_sd));
  betas_codes[,1] ~ normal(betas_codes_mean[,1], betas_codes_sd[,1]);
  betas_codes[,2] ~ normal((betas_codes_mean[,2] - 2*betas_codes[,1].*betaD_codes_dependent)/2, betas_codes_sd[:,2]);
   
  betas_Y_miss[:,1] ~ normal(betas_Y_miss_mean[:,1], betas_Y_miss_sd[:,1]);
  betas_Y_miss[:,2] ~ normal(betas_Y_miss_mean[:,2] - betas_Y_miss[:,1].*betaD_Y_miss_dependent, betas_Y_miss_sd[:,2]);
  Y_miss_sigma ~ normal(Y_miss_sigma_mean, Y_miss_sigma_sd);
  
  to_vector(betas_missing) ~ normal(to_vector(betas_missing_mean), to_vector(betas_missing_sd));
  
  // Log likelihood: Add to the target
  for(n in 1:N){
    target += log_sum_exp(lp[n]);
  }
}


generated quantities {
  vector[N] pD_post;
  vector[N] pD_post_final;
  real mean_pD;
  
  for(n in 1:N){
    pD_post[n] = exp(lp[n, 2] - log_sum_exp(lp[n]));
  }
  
  mean_pD = mean(pD_post);
  
  // Ensure D=0 is always more probable
  if (mean_pD > 0.5) {
    pD_post_final = 1 - pD_post;
  } else {
    pD_post_final = pD_post;
  }
}

