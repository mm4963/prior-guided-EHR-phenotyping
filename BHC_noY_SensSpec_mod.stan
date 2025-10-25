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
  real beta0_mean;              // prior mean for latent class intercept
  real<lower=0> beta0_sd;       // prior sd for latent class intercept
  vector[M] betas_mean;         // prior mean for latent class coefficients
  vector<lower=0>[M] betas_sd;  // prior sd for latent class coefficients
  
  vector[K] spec_codes_mean;
  vector[K] sens_codes_mean;
  vector[K] spec_codes_sd;
  vector[K] sens_codes_sd;
  
  // matrix[K, 2] betas_codes_mean;         // priors mean for codes coefficients
  // matrix<lower=0>[K, 2] betas_codes_sd;  // priors sd for codes coefficients
  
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
  
  // matrix[K,2] betas_codes_lower;        // lower bound for codes coefficients
  // matrix[K,2] betas_codes_upper;        // upper bound for codes coefficients
  
  vector[K] spec_codes_lower;        
  vector[K] spec_codes_upper;        
  vector[K] sens_codes_lower;        
  vector[K] sens_codes_upper;        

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

  // matrix<lower=betas_codes_lower, upper=betas_codes_upper>[K, 2] betas_codes;        // Coefficients for codes
  
  vector[K] spec_codes_unbound;
  vector[K] sens_codes_unbound;
  // vector<lower=spec_codes_lower, upper=spec_codes_upper>[K] spec_codes;
//  vector<lower=sens_codes_lower, upper=sens_codes_upper>[K] sens_codes;
  
  matrix<lower=betas_missing_lower, upper=betas_missing_upper>[2 + M, J] betas_missing;         // Coefficients for missingness
  matrix<lower=betas_Y_miss_lower, upper=betas_Y_miss_upper>[J, 2] betas_Y_miss;            // Coefficients for continuous variables (no missing)
  real<lower=0> Y_miss_sigma[J];        // SD for continuous variables (no missing)
}

transformed parameters {
  vector[K] spec_codes = spec_codes_lower + (spec_codes_upper - spec_codes_lower) .* inv_logit(spec_codes_unbound);
  vector[K] sens_codes = sens_codes_lower + (sens_codes_upper - sens_codes_lower) .* inv_logit(sens_codes_unbound);
  vector[K] betas_codes_int = logit(1 - spec_codes);
  vector[K] betas_codes_D = logit(sens_codes) - betas_codes_int;

  // Likelihood
  matrix[N, 2] lp = rep_matrix(0, N, 2);

  for (j in 1:2) {
    vector[K] lp_codes = betas_codes_int + D[j]*betas_codes_D;
    vector[J] lp_Y_miss = betas_Y_miss[:,1] + D[j]*betas_Y_miss[:,2];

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
  
  // to_vector(betas_codes) ~ normal(to_vector(betas_codes_mean), to_vector(betas_codes_sd));
  // spec_codes ~ normal(spec_codes_mean, spec_codes_sd);
  spec_codes_unbound ~ normal(spec_codes_mean, spec_codes_sd);
  sens_codes_unbound ~ normal(sens_codes_mean, sens_codes_sd);
  
  
  // to_vector(betas_Y_miss) ~ normal(to_vector(betas_Y_miss_mean), to_vector(betas_Y_miss_sd));
  to_vector(betas_Y_miss) ~ std_normal();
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

