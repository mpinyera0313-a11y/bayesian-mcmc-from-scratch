// Normal data, unknown mean and variance, conjugate normal-inverse-gamma prior.
data {
  int<lower=1> N;
  vector[N] y;
  real mu0;
  real<lower=0> kappa0;
  real<lower=0> a0;
  real<lower=0> b0;
}
parameters {
  real mu;
  real<lower=0> sigma2;
}
model {
  sigma2 ~ inv_gamma(a0, b0);
  mu ~ normal(mu0, sqrt(sigma2 / kappa0));
  y ~ normal(mu, sqrt(sigma2));
}
generated quantities {
  real y_new = normal_rng(mu, sqrt(sigma2));
}
