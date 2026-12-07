// Overall level mu plus unconstrained county effects alpha: only mu + alpha[j] is pinned down by the data.
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> county;
  vector[N] floor;
  vector[N] y;
}
parameters {
  real mu;
  vector[J] alpha;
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
