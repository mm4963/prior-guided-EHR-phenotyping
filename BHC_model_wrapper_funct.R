library(tidyverse)
library(rstan)
#install.packages("cmdstanr", repos = c('https://stan-dev.r-universe.dev', getOption("repos")))
library(cmdstanr)

### Stan wrapper function
# Pass in:
#### X: matrix of covariates
#### codes: matrix of binary codes from EHR (e.g. ICD codes), no missing
#### Y: matrix of continuous variables from EHR, no missing
#### Y_miss: matrix of continuous variables from EHR, with missing (coded as NA)
#### priors: parameter priors, only if don't want defaults
#### ranges: constrained range for coefficient parameters, optional

BHC_mod <- function(X, codes, Y = NULL, Y_miss,
                    priors = list(),
                    ranges = list(),
                    sens_spec = F,
                    iter_warmup = 100,
                    iter_sampling = 300,
                    chains = 4,
                    cores = 4,
                    seed = 2020){
  
  N <- nrow(X)              # number of observations
  M <- ncol(X)                # number of covariates
  K <- ncol(codes)            # number of binary codes
  J <- ncol(Y_miss)           # number of continuous variables with missingness
  R <- ncol(Y)                # number of continuous variables without missingness

  missing <- matrix(as.numeric(is.na(Y_miss)), ncol = ncol(Y_miss))
  Y_miss <- Y_miss %>% replace(is.na(.), 0)
  
  # Default priors
  default_priors <- list(
    #beta0 default distr: std normal
    beta0_mean = 0,
    beta0_sd = 1,
    
    #betas default distr: std normal
    betas_mean = rep(0, M),
    betas_sd = rep(1, M,),

    #betas_Y_miss default distr: N(0, 0.1)
    betas_Y_miss_mean = matrix(rep(0, J*2), ncol = 2),
    betas_Y_miss_sd =  matrix(rep(1, J*2), ncol = 2),
    
    #sd of Y_miss default distr: truncated normal(1, 0.1, 0, Inf)
    Y_miss_sigma_mean = rep(1, J),
    Y_miss_sigma_sd = rep(0.1, J),
    
    #betas_miss (indicators) default distr: std normal
    betas_missing_mean = matrix(rep(0, (2 + M)*J), ncol = J),
    betas_missing_sd = matrix(rep(1, (2 + M)*J), ncol = J),
    
    #betas_codes default distr: std normal
    betas_codes_mean = matrix(rep(0, K*2), ncol = 2),
    betas_codes_sd = matrix(rep(1, K*2), ncol = 2),
    
    #for sens/spec models  
    spec_codes_mean =  rep(0.5, K),
    sens_codes_mean =  rep(0.5, K),
    spec_codes_sd =  rep(1, K),
    sens_codes_sd =  rep(1, K)
    )
  
  
  #betas_Y default distr: std normal
  if(is.null(R)){default_priors$betas_Y_mean = NA}else{default_priors$betas_Y_mean = matrix(rep(0, R*2), ncol = 2)}
  if(is.null(R)){default_priors$betas_Y_sd = NA}else{default_priors$betas_Y_sd = matrix(rep(1, R*2), ncol = 2)}
  
  #sd of Y default distr: truncated normal(1, 0.1, 0, Inf)
  if(is.null(R)){default_priors$Y_sigma_mean = NA}else{default_priors$Y_sigma_mean = matrix(rep(1, R), ncol = 2)}
  if(is.null(R)){default_priors$Y_sigma_sd = NA}else{default_priors$Y_sigma_sd = matrix(rep(0.1, R), ncol = 2)}
  
  # Merge user-provided overrides
  pri <- utils::modifyList(default_priors, priors, keep.null = TRUE)
  
  range_passIn <- !is_empty(ranges)
    
  # Defaults: unbounded coefficients
  default_ranges <- list(
    beta0_lower = -100,
    beta0_upper = 100,
    
    betas_lower = rep(-100, M),
    betas_upper = rep( 100, M),
    
    betas_codes_lower = matrix(rep(-1e9, K*2), ncol = 2),
    betas_codes_upper = matrix(rep( 1e9, K*2), ncol = 2),
    
    spec_codes_lower = rep(0.001, K),
    sens_codes_lower = rep(0.001, K),
    spec_codes_upper = rep(0.999, K),
    sens_codes_upper = rep(0.999, K),
    
    betas_Y_miss_lower = matrix(rep(-100, J*2), ncol = 2),
    betas_Y_miss_upper = matrix(rep( 100, J*2), ncol = 2),
    
    betas_missing_lower = matrix(rep(-100, (2 + M)*J), ncol = J),
    betas_missing_upper = matrix(rep( 100, (2 + M)*J), ncol = J)
    
  )
  
  if(is.null(R)){default_ranges$betas_Y_lower = NA}else{default_ranges$betas_Y_lower = matrix(rep(-100, R*2), ncol = 2)}
  if(is.null(R)){default_ranges$betas_Y_upper = NA}else{default_ranges$betas_Y_upper = matrix(rep(100, R*2), ncol = 2)}
  
  ranges <- utils::modifyList(default_ranges, ranges, keep.null = TRUE)
  
  stan_data <- list(N = N,
                    M = M,
                    X = X,
                    K = K,
                    codes = codes,
                    J = J,
                    Y_miss = Y_miss,
                    missing = missing,
                    R = R,
                    Y = Y,
                    beta0_lower = ranges$beta0_lower,
                    beta0_upper = ranges$beta0_upper,                         
                    betas_lower = array(ranges$betas_lower, M),
                    betas_upper = array(ranges$betas_upper, M),
                    betas_Y_lower = ranges$betas_Y_lower,
                    betas_Y_upper = ranges$betas_Y_upper,                         
                    betas_codes_lower = ranges$betas_codes_lower,
                    betas_codes_upper = ranges$betas_codes_upper,
                    spec_codes_lower = ranges$spec_codes_lower,
                    spec_codes_upper = ranges$spec_codes_upper,
                    sens_codes_lower = ranges$sens_codes_lower,
                    sens_codes_upper = ranges$sens_codes_upper,
                    betas_Y_miss_lower = ranges$betas_Y_miss_lower,
                    betas_Y_miss_upper = ranges$betas_Y_miss_upper,
                    betas_missing_lower = ranges$betas_missing_lower,
                    betas_missing_upper = ranges$betas_missing_upper,
                    beta0_mean = pri$beta0_mean,
                    beta0_sd = pri$beta0_sd,
                    betas_mean = array(pri$betas_mean, M),
                    betas_sd = array(pri$betas_sd, M),
                    betas_codes_mean = array(pri$betas_codes_mean, dim = c(K, 2)),
                    betas_codes_sd = array(pri$betas_codes_sd, dim = c(K, 2)),
                    spec_codes_mean = pri$spec_codes_mean,
                    spec_codes_sd = pri$spec_codes_sd,
                    sens_codes_mean = pri$sens_codes_mean,
                    sens_codes_sd = pri$sens_codes_sd,
                    betas_Y_miss_mean = array(pri$betas_Y_miss_mean, dim = c(J, 2)),
                    betas_Y_miss_sd = array(pri$betas_Y_miss_sd, dim = c(J, 2)),
                    Y_miss_sigma_mean = array(pri$Y_miss_sigma_mean, dim = J),
                    Y_miss_sigma_sd = array(pri$Y_miss_sigma_sd, dim = J),
                    betas_missing_mean  = pri$betas_missing_mean,
                    betas_missing_sd = pri$betas_missing_sd)
  
  if(is.null(R)){stan_data$betas_Y_mean = NA}else{stan_data$betas_Y_mean = array(pri$betas_Y_mean, dim = c(R, 2))}
  if(is.null(R)){stan_data$betas_Y_sd = NA}else{stan_data$betas_Y_sd = array(pri$betas_Y_sd, dim = c(R, 2))}  
  
  if(is.null(R)){stan_data$Y_sigma_mean = NA}else{stan_data$Y_sigma_mean = array(pri$Y_sigma_mean, dim = R)}
  if(is.null(R)){stan_data$Y_sigma_sd = NA}else{stan_data$Y_sigma_sd = array(pri$Y_sigma_sd, dim = R)}
  
  Stan_mod <- ifelse(is.null(R), 
                     ifelse(sens_spec == F, 
                            ifelse(range_passIn == F, "BHC_noY_noRanges", "BHC_noY_model"),
                            "BHC_noY_SensSpec_mod"), 
                     ifelse(sens_spec == F, 
                            ifelse(range_passIn == F, "BHC_noRanges", "BHC_model"),
                            "BHC_SensSpec_mod"))
  
  # Run Stan model
  fit = stan(file = paste0("./", Stan_mod, ".stan"),
             data = stan_data,
             chains = chains,
             cores = cores,
             iter = iter_sampling,
             init = 0,
             warmup = iter_warmup,
             seed = seed)  
  

  return(invisible(list(fit = fit, priors = pri, mod = Stan_mod)))
}
