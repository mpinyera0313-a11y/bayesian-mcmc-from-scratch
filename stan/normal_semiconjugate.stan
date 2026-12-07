// Normal data with independent priors on the mean and the variance.
data {
  int<lower=1> N;
  vector[N] y;
  real mu0;
  real<lower=0> tau0;
  real<lower=0> a0;
  real<lower=0> b0;
}
parameters {
  real mu;
  real<lower=0> sigma2;
}
model {
  mu ~ normal(mu0, tau0);
  sigma2 ~ inv_gamma(a0, b0);
  y ~ normal(mu, sqrt(sigma2));
}
