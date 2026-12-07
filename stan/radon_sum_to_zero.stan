// The same model with the county effects constrained to sum to zero, so mu is the average county level.
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> county;
  vector[N] floor;
  vector[N] y;
}
parameters {
  real mu;
  sum_to_zero_vector[J] alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  alpha ~ normal(0, 10);
  beta ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(mu + alpha[county] + beta * floor, sigma);
}
generated quantities {
  real alpha_mean = mean(alpha);
}
