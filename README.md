# bayesian-mcmc-from-scratch

I wrote Gibbs and Metropolis samplers and the standard MCMC diagnostics in NumPy, checked them against closed-form
answers, ArviZ and Stan, and then used Stan on two classic hierarchical examples.

## Key results

| What | Result | Where |
|---|---|---|
| Closed-form posterior of the mean vs brute-force grid (1601 x 1601) | max absolute error 2.0e-15 | `notebooks/01` |
| Closed-form posterior of the mean vs adaptive quadrature | max absolute error 2.0e-15 | `notebooks/01` |
| Closed-form posterior predictive vs quadrature | max absolute error 6.7e-16 | `notebooks/01` |
| NumPy Gibbs, 4 chains x 100,000 draws, posterior mean of mu | 1.8084 (MCSE 0.0003) vs exact 1.8086 | `notebooks/02` |
| Random-walk Metropolis vs Gibbs, ESS of mu from 400,000 draws | 47,600 vs 393,914 | `notebooks/02` |
| My Geyer ESS, rank R-hat and HPD vs ArviZ | equal to 1e-10 relative (ESS), 1e-12 (R-hat), exact (HPD) | `tests/test_diagnostics.py` |
| Stan port, 4 chains: largest R-hat | 1.0005 (normal models), 1.0060 (three radon pooling models) | `notebooks/03`, `04` |
| Radon, PSIS-LOO: partial pooling vs no pooling | ΔELPD = 25.7 ± 6.3 | `notebooks/04` |
| Radon, PSIS-LOO: partial pooling vs complete pooling | ΔELPD = 52.5 ± 10.8 | `notebooks/04` |
| Non-identified model: corr(mu, mean of county effects) | -0.999 | `notebooks/05` |
| Same model, ESS bulk / R-hat of mu | 8.0 / 1.449 before, 4,323 / 1.000 with sum-to-zero | `notebooks/05` |
| Eight schools, divergent transitions out of 4,000 | 101 centred, 1 non-centred | `notebooks/05` |

![Trace plots of mu in the non-identified and the sum-to-zero radon model, and the ridge between mu and the mean county effect](figures/identifiability_traces.png)

![County intercepts under no pooling and partial pooling, and the PSIS-LOO comparison of the three radon models](figures/radon_loo.png)

## Approach

**1. Conjugate normal model.** Normal data with unknown mean and variance under a normal-inverse-gamma prior. I
derive the posterior (Student-t for the mean, inverse gamma for the variance) and the Student-t posterior predictive,
then check them without using any closed form: adaptive quadrature of the unnormalised joint density with relative
tolerance 1e-13, and Simpson's rule on a grid in (mu, log sigma2). The grid error drops from 5.7e-02 at 101 points
per axis to 2.0e-15 at 1601. The data are the 14 houses in Goodhue county from the Minnesota radon survey.

**2. Samplers in NumPy.** Gibbs for the conjugate model, Gibbs for a semi-conjugate model (independent priors on
the mean and the variance), and random-walk Metropolis on (mu, log sigma2) with the Jacobian included. Each runs 4
chains of 100,000 draws from dispersed starting points. The semi-conjugate model has no closed form, so the
reference there is an 801 x 801 grid. Metropolis accepts about 37% of proposals and has a lag-1 autocorrelation of 0.777
for mu, against 0.004 for Gibbs, so it needs about eight times as many draws for the same precision.

**3. Diagnostics from scratch** (`src/bayes_mcmc/diagnostics.py`). Multi-chain effective sample size with Geyer's
initial positive and initial monotone sequence estimators, rank-normalised bulk ESS, classic split R-hat, rank
R-hat (bulk and folded), and the HPD interval as the shortest window that holds 95% of the sorted draws. The tests
run them on AR(1) chains with known autocorrelation and compare with ArviZ.

**4. Stan port.** The same two normal models in Stan through cmdstanpy, 4 chains of 10,000 draws, summarised with
ArviZ. Stan's means, standard deviations and 2.5%/97.5% quantiles of mu and sigma2 are within 0.0025 of the exact
or grid values (within 0.03 for the predictive draw), and my ESS, R-hat and HPD on Stan's draws equal ArviZ's to the fourth decimal.

**5. Radon: complete, no and partial pooling.** 919 houses in 85 counties, log radon on a floor indicator. I
compare one state-wide intercept, an independent intercept per county, and a hierarchical model (non-centred) with
PSIS-LOO through ArviZ. Partial pooling has the best expected log predictive density, by 25.7 ± 6.3 over no
pooling and 52.5 ± 10.8 over complete pooling.

**6. Identifiability.** Writing the county level as mu + alpha_j with no constraint lets mu and the alphas shift
by any constant in opposite directions. Only the weak priors hold mu in place. The posterior is a ridge with
correlation -0.999 between mu and the mean of alpha; mu has a bulk ESS of 8.0 from 4,000 draws and R-hat 1.449, and
the sampler needs 68.1 leapfrog steps per iteration. Declaring alpha as a `sum_to_zero_vector` fixes it: ESS 4,323,
R-hat 1.000, 15.0 leapfrog steps. The quantities the data identify (mu + mean alpha, the floor effect, the residual
scale) agree between the two fits. As an extra, the eight schools model gives 101 divergent transitions in centred
form (196 with `adapt_delta = 0.99`) and 1 in non-centred form.

## Repository structure

```
├── data/
│   ├── README.md              sources and citations
│   └── eight_schools.csv      Rubin (1981), 8 rows
├── figures/                   the two figures above, written by notebooks 04 and 05
├── notebooks/
│   ├── 01_conjugate_normal.ipynb
│   ├── 02_gibbs_and_metropolis.ipynb
│   ├── 03_stan_port.ipynb
│   ├── 04_radon_pooling_loo.ipynb
│   └── 05_identifiability_sum_to_zero.ipynb
├── scripts/
│   └── download_data.py       fetches the radon data into data/raw/ and checks its SHA-256
├── src/bayes_mcmc/
│   ├── conjugate.py           closed forms, quadrature and grid checks
│   ├── samplers.py            Gibbs and random-walk Metropolis
│   ├── diagnostics.py         ESS, R-hat, HPD, MCSE
│   ├── stan_models.py         cmdstanpy and ArviZ helpers
│   ├── data.py                loaders for both datasets
│   └── paths.py
├── stan/                      9 Stan programs
├── tests/                     pytest, including the checks against ArviZ
├── requirements.txt
└── pyproject.toml
```

## How to reproduce

Python 3.11 on macOS or Linux, with a C++ toolchain for CmdStan.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.40.0')"
python scripts/download_data.py
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

The notebooks use fixed seeds, so the numbers above come out the same on a rerun with the same versions. The
wall-clock times printed in notebooks 02 and 05 will differ by machine. Stan compiles each model the first time it
is used.

## Limitations and next steps

- The samplers are plain Python loops. They are fine for two parameters and 100,000 draws (under a second per
  chain) but would not scale to the radon models, which is why those go to Stan. Writing HMC by hand is the natural
  next step.
- In the semi-conjugate model, Metropolis puts the mean of mu 2.4 Monte Carlo standard errors from the grid value.
  That is within what sampling noise produces, but it is the largest gap in notebook 02.
- 10 houses have Pareto k above 0.7 in the no-pooling model, all in counties with four or fewer houses, so
  its PSIS-LOO estimate is less reliable than the other two. K-fold cross-validation or exact refits for those
  points would settle it.
- The radon models use only the floor indicator. Gelman and Hill add a county-level uranium measure, which I have
  not included.
- Raising `adapt_delta` did not remove the divergences in the centred eight schools model; I ran one seed per
  setting, so the exact counts depend on that seed.

## Data

- Eight schools: Rubin, D. B. (1981), "Estimation in parallel randomized experiments", Journal of Educational
  Statistics 6(4). Also in Gelman et al., Bayesian Data Analysis, 3rd edition, section 5.5.
- Minnesota radon survey as used in Gelman, A. and Hill, J. (2007), Data Analysis Using Regression and
  Multilevel/Hierarchical Models. Downloaded from a pinned commit of the PyMC examples repository by
  `scripts/download_data.py`; not committed here.

## License

MIT, see [LICENSE](LICENSE).
