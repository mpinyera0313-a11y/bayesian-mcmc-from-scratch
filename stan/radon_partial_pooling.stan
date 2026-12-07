// County intercepts drawn from a common distribution (non-centred), plus a shared floor effect.
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> county;
  vector[N] floor;
  vector[N] y;
}
parameters {
  real mu_alpha;
  real<lower=0> sigma_alpha;
  vector[J] z;
  real beta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] alpha = mu_alpha + sigma_alpha * z;
}
model {
  mu_alpha ~ normal(0, 10);
  sigma_alpha ~ exponential(1);
  z ~ std_normal();
  beta ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(alpha[county] + beta * floor, sigma);
}
generated quantities {
  vector[N] log_lik;
  for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | alpha[county[n]] + beta * floor[n], sigma);
}
