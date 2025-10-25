library(truncnorm)

expit <- function(x) exp(x)/(1 + exp(x))
logit <- function(p) log(p / (1 - p))

sim_data <- function(n = 1000,
                     minC1 = 9, maxC1 = 18,
                     pC2 = 0.524, 
                     D_b_int = -2.64, SD_D = 0.04,
                     D_b_C1 = 0.1, D_b_C2 = -0.7,
                     C3_mean_D = 2.0, C3_mean_noD = 2.2, C3_sd = 0.3,
                     X1_b_int = 5.4, X1_b_D = 1, X1_var = 0.2,
                     X2_b_int = 90.6, X2_b_D = 42, X2_var = 286.5,
                     miss_param_X1 = 8, miss_param_X2 = 8,
                     sensCode1 = .80, specCode1 = .996,
                     sensCode2 = .50, specCode2 = .922,
                     sensCode3 = .20, specCode3 = .9888){
  
  # generate covariates
  C1 <- sample(minC1:maxC1, n, replace = TRUE)
  C2 <- rbinom(n, size = 1, prob = pC2)
  
  # generate true latent state of disease
  D_b_int_i <- rnorm(n, D_b_int, SD_D)
  p_D <- expit(D_b_int_i + D_b_C1*C1 + D_b_C2*C2)
  D <- rbinom(n, size = 1, prob = p_D)
  
  # generate covar that is different for D = 1 and D = 0
  C3 <- rtruncnorm(n,
                   mean = ifelse(D == 1, C3_mean_D, C3_mean_noD),
                   sd = C3_sd, 
                   a = 1.645, b = Inf)
  
  # generate EHR data different for D = 1 and D = 0
  X1 <- rnorm(n, X1_b_int + X1_b_D*D, sqrt(X1_var))
  X2 <- X1 + rnorm(n, X2_b_int + X2_b_D*D, sqrt(X2_var)) 
  ### true variance will be larger than X2_var
  
  # generate missingness in X1 and X2 (MNAR)
  X1_p_miss <- expit(miss_param_X1 - 0.5*C1 - 0.5*C2 - 0.5*C3 - D)
  X2_p_miss <- expit(miss_param_X2 - 0.6*C1 - 0.6*C2 - 0.6*C3 - D)
  
  X1_miss_ind <- rbinom(n, 1, X1_p_miss)
  X2_miss_ind <- rbinom(n, 1, X2_p_miss)
  
  X1 <- ifelse(X1_miss_ind == 1, NA, X1)
  X2 <- ifelse(X2_miss_ind == 1, NA, X2)
  
  # generate codes differently for D=1 and D=0
  code1_b_int = logit(1 - specCode1)
  code1_b_D = logit(sensCode1) - logit(1 - specCode1)
  code2_b_int = logit(1 - specCode2)
  code2_b_D = logit(sensCode2) - logit(1 - specCode2)
  code3_b_int = logit(1 - specCode3)
  code3_b_D = logit(sensCode3) - logit(1 - specCode3)

  code1 <- rbinom(n, size = 1, prob = expit(code1_b_int + code1_b_D*D))
  code2 <- rbinom(n, size = 1, prob = expit(code2_b_int + code2_b_D*D))
  code3 <- rbinom(n, size = 1, prob = expit(code3_b_int + code3_b_D*D))
  
  X1_miss <- ifelse(is.na(X1), 1, 0)
  X2_miss <- ifelse(is.na(X2), 1, 0)
  
  # combine into a single data.frame
  df <- data.frame(C1, C2, C3,
                   D,
                   X1, X2, 
                   code1, code2, code3, 
                   X1_miss, X2_miss)
  return(df)
}

sim_df <- sim_data()
saveRDS(sim_df, "sim_df.Rds")
