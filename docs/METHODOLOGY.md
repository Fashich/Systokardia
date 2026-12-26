# Methodology

This document defines how Systokardia treats evidence. The same rules apply to every domain pack.

## Market ECG

The cardiology analogy is useful only if each term has a precise market definition. The mapping below is a hypothesis to test, not an assumption.

| Cardiac concept | Market analog |
|---|---|
| Heartbeat | One information-driven bar (dollar, volume, or tick-imbalance bar) |
| RR interval | Clock-time duration of each information-driven bar |
| SDNN | Standard deviation of bar durations in a window |
| RMSSD | Root mean square of successive duration differences |
| pNN50 | Share of successive duration differences above a threshold |
| Poincare SD1, SD2 | Short-term and long-term spread of the duration return map |
| LF/HF power | Lomb-Scargle band power ratio on the duration series |
| Sample entropy, DFA | Same estimators applied to durations and to returns |
| Ectopic beat | Detected outlier event |
| Arrhythmia | Detected regime break or loss of regularity |

Heart rate variability definitions follow the Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Sample entropy follows Richman and Moorman (2000), and detrended fluctuation analysis follows Peng et al. (1994).

### Interval series (FR-E1)

- **Reference.** ADR 0005. Dollar bars as information-driven sampling follow Lopez de Prado (2018).
- **Definition.** The interval of a bar is its close time minus the close time of the bar before it, in seconds, from trade timestamps. The primary series is the natural log of the interval; raw seconds are a separate variant and a separate member of the hypothesis family. An interval is a gap if the longest pause between two consecutive trades in it, the pause across its opening bar boundary included, exceeds the maximum pause. A gap is flagged, never imputed, and ends the segment; a window never crosses a segment. A long interval without a long pause is a slow bar and is valid.
- **Zero intervals.** Bars that close at the same instant give an interval of 0. It is flagged and counted. In the log series it is a missing beat that keeps its position; in raw seconds it is an ordinary value. It never ends a segment.
- **Bar size.** Mean daily dollar volume over the whole UTC days of a calibration range, divided by the target bars per day. The calibration range must end before the evaluation range starts.
- **Assumptions.** Trade timestamps are correct and in order. Time bars are refused, because their duration is constant. Volume and tick imbalance bars are accepted and flagged as not primary.
- **Known limits.** A pause does not say why trading stopped. A maximum pause inside the range of ordinary quiet pauses flags quiet markets, mostly in large bars, which hold more pauses; one that is too high misses short outages. If bars are small, more of them close at the same instant and the log series loses more beats, mostly in busy moments. The gap share and the zero share are therefore reported with every series.
- **Left to registration.** Target bars per day, calibration range, maximum pause, variant. The maximum pause is chosen on the calibration segment together with the bar size, and each tested value is a trial.
- **Cost.** Building a series of 100,000 beats took about 10 ms (median of 20 runs, one laptop, 2026-12-26).

## Hypotheses

- **H1.** Variability and entropy metrics of the bar-duration series carry information about subsequent realized volatility beyond a realized-volatility baseline.
- **H2.** Loss of duration regularity precedes or coincides with regime breaks detected by independent methods.

Hypotheses are registered in the ledger before testing. A null result is a valid outcome and is reported as prominently as a positive one.

## Validation principles

1. **No look-ahead.** Every rolling feature uses only past data at each timestamp.
2. **Purge and embargo** around every test fold, following Lopez de Prado (2018).
3. **Honest trial counts.** The Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014) reads the number of trials from the ledger, so exploration cannot be hidden.
4. **Overfitting probability.** The Probability of Backtest Overfitting is estimated with combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado, and Zhu, 2017).
5. **Uncertainty everywhere.** Every reported statistic carries an interval from the stationary bootstrap (Politis and Romano, 1994).
6. **Multiple testing.** Holm applies across the two primary hypotheses when a release reports both. Benjamini-Hochberg applies inside a family for secondary results (ADR 0006 section 5).
7. **Baselines are mandatory.** Every ECG-based signal is reported against realized volatility, a GARCH-family model, and a naive benchmark.

## Validation methods

### Walk-forward evaluation (FR-V1)

- **Definition.** Windows are counted in observations. Fold `k` tests the `test_size` observations starting at `train_size + gap + k * step`; `gap` observations before them are left out; training uses the `train_size` observations before the gap (rolling) or all observations from the first (anchored). Folds continue while a full test window fits. `step` is at least `test_size`, so test windows never overlap.
- **No look-ahead.** Each observation carries the time its label's horizon closes. Every training label must end by the time the test window starts. A gap that is too short is refused, with the gap the fold would need; observations are never dropped silently.
- **Assumptions.** Observation times are strictly increasing. The label end is supplied by the caller and is only as correct as that input.
- **Limits.** Window sizes are counts, not calendar spans, so on irregular data (event bars) folds cover unequal stretches of time. Walk-forward uses each observation for testing at most once and gives one backtest path; purged k-fold and CPCV (Lopez de Prado, 2018, chapters 7 and 12) use the data more fully.

### Purged k-fold with embargo (FR-V2)

Lopez de Prado (2018), chapter 7.

- **Definition.** The observations form `n_splits` contiguous test folds in time order, sizes differing by at most one. For each fold, every other observation is a training candidate. A candidate is purged if its label interval `(obs_time, label_end]` meets the fold's information interval, from the fold's first observation time to its latest label end. After purging, the first `embargo` remaining observations after the fold are embargoed.
- **Reduction.** With zero label horizon and zero embargo, nothing is purged or embargoed: ordinary contiguous k-fold. Because label intervals are half-open, the same holds for a return series whose labels end at the next observation.
- **Differences from the book's code.** Purging follows label intervals rather than index positions, so a long label far before a fold is purged too; with labels that end in time order the two agree. The embargo is counted in observations after purging, not as a fraction of the sample. A fold with no training observation left is an error.
- **Limits.** Training data on both sides of a test fold means later information trains a model tested on earlier data. That is acceptable for estimating out-of-sample error on stationary relations, not for simulating live trading; walk-forward covers that case.

### Combinatorial purged cross-validation (FR-V2)

Lopez de Prado (2018), chapter 12.

- **Definition.** The observations form `N` contiguous groups, sizes differing by at most one. Each choice of `k` test groups is a split: `C(N, k)` splits in lexicographic order. Each split is purged and embargoed as in purged k-fold, around every run of contiguous test observations; an embargo looks only up to the next test run.
- **Paths.** Each group is tested in `C(N - 1, k - 1) = k / N * C(N, k)` splits, the number of paths. Path `p` uses, for every group, the `p`-th split that tests it, so each path is one out-of-sample backtest over all observations and every split's test groups are used once across the paths.
- **Reduction.** With `k = 1` it is purged k-fold with one path.
- **Limits.** The paths share training data, so they are not independent; their spread understates the uncertainty of a single strategy's performance. The number of splits grows combinatorially; more than 10,000 splits is refused.

### Stationary bootstrap intervals (FR-V5)

Politis and Romano (1994).

- **Definition.** Each resample is built from blocks whose lengths are geometric with mean `L`. At each step a new block starts with probability `1 / L` (always at the first step) at a uniformly drawn index; otherwise the next index follows the previous one, wrapping from the end of the series to the start. The interval is the percentile interval: the `(1 - c) / 2` and `(1 + c) / 2` quantiles of the statistic over the resamples.
- **Statistics.** Mean, sample standard deviation (`ddof = 1`) and Sharpe ratio (mean over standard deviation), all per observation and never annualized.
- **Block length.** Given by the caller, or `n ** (1/3)` by default. The cube root matches the rate of the optimal block length (Politis and White, 2004) but not its data-driven constant; it is a convention and is recorded with each result. The automatic choice of Politis and White, with the correction of Patton, Politis and White (2009), is not implemented yet.
- **Not computable.** Fewer than `min_observations` (default 20) observations, a constant series, or any resample on which the statistic has no value.
- **Known limits.** Block bootstraps understate the variance of the mean in finite samples. For iid data the understatement is about `2L / n`, from centring at the sample mean. At `n = 200` the 95% interval for the mean covered the true value about 94% of the time on iid normal data and about 88 to 90% on an AR(1) series with coefficient 0.5, where the bootstrap variance was about 0.73 of the true variance. Ignoring the dependence (`L = 1`) gave about 70% on the same AR(1) data. Intervals on short, dependent series should be read as somewhat too narrow. The shortfall shrinks with length: with the exact bootstrap variance and a normal interval for the mean of iid normal data, coverage was 93.7% at `n = 250`, 94.6% at `n = 1000` and 95.0% at `n = 4000`. In the validation report this would make the bootstrap flag too easy to pass on short series, so its flag is at best a warning below 500 observations, and the report prints the measured coverage.
- **Measured coverage of the Sharpe ratio interval.** Independent normal returns without edge, default block length, 500 resamples, 4000 series per size (3000 at `n = 500`, 2000 at `n = 1000`); the standard error is 0.4 to 0.5 points for the 95% interval. Dependent or heavy-tailed returns can be covered less.

| Observations | 25 | 50 | 100 | 250 | 500 | 1000 |
|---|---|---|---|---|---|---|
| 95% interval | 89.6% | 91.6% | 92.6% | 93.7% | 94.3% | 94.8% |
| 90% interval | 84.1% | 86.4% | 86.7% | 88.6% | 88.8% | 89.6% |

### Deflated Sharpe ratio (FR-V3)

Bailey and Lopez de Prado (2014).

- **Units.** Every Sharpe ratio is per observation (mean over sample standard deviation, `ddof = 1`) at the frequency of the returns. Trial statistics stored in the ledger must be the same quantity at the same frequency. When the evaluated run stored a statistic, it is checked against its returns, which catches an annualized value stored by mistake. Annualized copies (times the square root of the periods per year) are added to the result for reading only.
- **Definition.** The probabilistic Sharpe ratio against a benchmark `SR*` is `Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))`, with skewness `g3` and raw kurtosis `g4` (3 for normal returns). The benchmark is the expected maximum Sharpe ratio of `N` trials of no skill, `sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))`, with the Euler-Mascheroni constant `gamma`; it is zero for one trial. The deflated Sharpe ratio is the probabilistic Sharpe ratio at that benchmark.
- **Trial count.** `N` is every counted trial of the family when the evaluated run was recorded (ADR 0006 section 5), including abandoned runs; the confirmatory count is reported next to it. `V` is the sample variance of the stored trial statistics. The paper's `N` is the number of independent trials; counting correlated trials as independent raises the benchmark, so the result errs on the strict side. An estimate of the effective number of trials is not implemented.
- **Not computable.** Fewer than `min_observations` returns (default 20, a convention), a constant series, or more than one trial with fewer than two stored statistics.
- **Checks.** The paper's numerical example is reproduced (0.9004 at `N = 100`, 0.9505 at `N = 46`, and for normal returns the 95% level crossed at `N = 88`). On synthetic zero-edge data the best of 20 trials passed a 0.95 threshold without deflation in 60 to 66% of cases, and with deflation in at most 0.5%. A single zero-edge trial passes at about the nominal 5%.
- **Known limits.** The expected maximum assumes normally distributed, independent trial Sharpe ratios. Skewness and kurtosis are plain sample moments without small-sample correction, so short or heavy-tailed series give noisy values.

### Probability of backtest overfitting (FR-V4)

Bailey, Borwein, Lopez de Prado and Zhu (2017), combinatorially symmetric cross-validation.

- **Definition.** The `T` by `N` matrix of trial returns is cut into `S` contiguous blocks (`S` even). Every choice of `S / 2` blocks is an in-sample set, and the other blocks are its out-of-sample set. For each of the `C(S, S/2)` combinations, the trial with the best in-sample performance is ranked among all trials out of sample (rank 1 is the worst, ties get the average rank). The logit of `rank / (N + 1)` is recorded, and PBO is the share of logits at or below zero, where the in-sample winner did no better than the out-of-sample median.
- **Performance.** The per-observation Sharpe ratio by default, or the mean return.
- **Ties.** Trials tied for the best in-sample value have their relative ranks averaged, so the result does not depend on trial order. With all trials identical every logit is zero and PBO is 1: when trials cannot be told apart, selection gains nothing over the median.
- **Degradation.** For each combination, the in-sample value of the selection is paired with its out-of-sample value. The result reports the least-squares slope and intercept of those pairs and the share of out-of-sample losses.
- **Limits.** `S` is capped at 16 (12870 combinations), and the cap is part of the result. Blocks differ in size by at most one row. The combinations share data, so PBO from one matrix is noisy: on 20 seeds of pure noise (20 trials, 1000 observations), PBO ranged from 0.13 to 0.86 around a mean of 0.47. A planted edge gave PBO 0. PBO says whether selection was overfit, not whether the selected trial is profitable.
- **Not computable.** Fewer than two trials, fewer than `2 * S` observations, or, for the Sharpe ratio, a trial that is constant on some in-sample or out-of-sample set.

### Multiple-testing correction (FR-V6)

Holm (1979); Benjamini and Hochberg (1995).

- **Definition.** For `m` sorted p-values, the Holm adjusted value is the running maximum of `(m - j + 1) * p(j)`. The Benjamini-Hochberg adjusted value is the running minimum, from the largest p-value down, of `m / j * p(j)`. Both are capped at 1. A test is rejected when its adjusted p-value is at or below `alpha`.
- **What is controlled.** Holm controls the probability of any false rejection, under every kind of dependence between tests. Benjamini-Hochberg controls the expected share of false rejections among the rejections, for independent or positively dependent tests only.
- **Use.** The method and `alpha` have no defaults; they come from the registration. No cross-family adjustment is applied beyond Holm on the two primary tests.
- **Known limits.** The correction is valid only if every test that was run is in the input. The function cannot detect tests that were left out. Benjamini-Hochberg has no guarantee under arbitrary dependence, which matters for metrics computed on the same series.
- **Not computable.** An empty set of tests.

### Minimum track record and backtest length (FR-V7)

Bailey and Lopez de Prado (2012); Bailey, Borwein, Lopez de Prado and Zhu (2014).

- **Units.** Lengths are in observations and Sharpe ratios are per observation. An annualized Sharpe ratio must first be divided by the square root of the periods per year. The length in years is added when the frequency is given.
- **Minimum track record length.** The number of observations at which the probabilistic Sharpe ratio reaches the confidence level, with the observed Sharpe ratio, skewness and kurtosis held fixed: `1 + (1 - g3 * SR + (g4 - 1) / 4 * SR^2) * (Phi^-1(confidence) / (SR - SR*))^2`.
- **Minimum backtest length.** The number of observations below which the best of `N` trials of no skill is expected to show the target Sharpe ratio or more: `(z(N) / target)^2`, where `z(N)` is the expected maximum of `N` standard normal draws used by the deflated Sharpe ratio. For an annualized target of 1, five years are enough for 45 trials and not for 46.
- **Assumptions.** The backtest length treats trials as independent and the variance of a no-skill Sharpe ratio as `1 / n`. In a simulation of 20 no-skill trials with a target of 0.2, the mean best Sharpe ratio at the minimum length was 0.199.
- **Known limits.** Both are necessary lengths, not proof of skill. The track record length uses the observed moments as if they were the true ones, so it is itself uncertain on short series. The confidence default of 0.95 is a convention.
- **Not computable.** A Sharpe ratio at or below the benchmark, a non-positive variance term, or a single trial.

### Baselines and forecast comparison (FR-V8)

Bollerslev (1986); Glosten, Jagannathan and Runkle (1993); Diebold and Mariano (1995).

- **Target.** The variance of the next observation. The realized variance is given by the caller; without intraday data it is the squared return, which is unbiased for a small mean return but very noisy.
- **Forecasters.** The mean of the last `window` realized variances, the last value, the mean of all earlier values in the fold, GARCH(1,1) and GJR-GARCH(1,1). A forecast for observation `t` uses observations before `t` only. Parameters come from the training window of each fold.
- **GARCH estimation.** Gaussian quasi-maximum likelihood on returns minus their training mean, from four fixed starting points. Persistence is limited to 0.9999. A fit that does not converge is "not computable" with the optimizer's message, and one failed fold makes the whole out-of-sample result "not computable". Parameters that end on a constraint are named in the result.
- **Losses.** Squared error and QLIKE, `ln(f) + y / f`. Both rank forecasts consistently with a noisy unbiased proxy (Patton, 2011). QLIKE needs positive forecasts, so it is "not computable" for the last value of a zero squared return.
- **Diebold-Mariano test.** The loss difference is tested with a Bartlett long-run variance (Newey and West, 1987), the small-sample correction of Harvey, Leybourne and Newbold (1997) and Student's t. The default number of lags is the larger of the horizon minus one and `floor(4 * (n / 100)^(2/9))`, a convention that is recorded.
- **Checks.** On 40 simulated series of 4000 returns, the mean GARCH estimates were 0.081 and 0.897 for true values of 0.08 and 0.90.
- **Known limits.** Forecasts are one step ahead; EGARCH is not implemented. With 1000 training returns, GARCH estimates vary a lot (`beta` had a standard deviation of 0.07). The Diebold-Mariano test rejects too often when loss differences are dependent: about 10% instead of 5% for a coefficient of 0.5 and 100 observations. It compares forecasts, not models, and its usual theory does not cover nested models with estimated parameters.
- **Not computable.** For the test: too few losses, identical losses, or a constant loss difference.

### Forecast calibration (FR-V8)

Mincer and Zarnowitz (1969).

- **Definition.** The realized value is regressed on the forecast, `y = a + b f + e`. A calibrated forecast has `a = 0` and `b = 1`, and one Wald test covers both. Two separate tests would miss defects that the two estimates share.
- **Overlapping horizons.** Forecasts several steps ahead have correlated errors, so the covariance is that of Newey and West (1987). The number of lags is the larger of `2 (h - 1)` and `floor(1.3 sqrt(n))`, the second being the rule of Lazarus, Lewis, Stock and Watson (2018). They advise fixed-b critical values; this code approximates them with an F distribution whose degrees of freedom follow from the kernel. The test uses the errors under the hypothesis; the printed standard errors use the regression residuals. These choices were made by comparing false-alarm rates in simulation.
- **Variance forecasts.** Errors of a variance forecast grow with its level, so a few turbulent periods dominate the plain regression. The flag therefore follows the weighted regression `y / f = a / f + b + e / f` (the generalised least squares form of Patton and Sheppard, 2009). The plain regression is printed next to it. The weighted one needs positive forecasts.
- **Why not on logs.** The mean of a logarithm lies below the logarithm of the mean. With a noisy realized variance, a regression on logs rejects a perfect forecast (Patton and Sheppard, 2009, section 2.2). With squared normal returns the intercept is -1.27 instead of 0.
- **Probabilities.** The test is for point forecasts. For a probability it is "not applicable".
- **Measured rates.** Share of rejections at the 5% level, from 10,000 to 20,000 calibrated series and a tenth of that with a defect. The realized value is one squared normal draw (horizon 1) or the mean of five overlapping ones (horizon 5). "Shifted" adds 40% of the mean variance; "too flat" keeps 40% of the variation around the right mean.

| Observations | Horizon | Calibrated, weighted | Calibrated, plain | Shifted, weighted | Too flat, weighted |
|---|---|---|---|---|---|
| 100 | 1 | 6.2% | 5.4% | 76% | 33% |
| 100 | 5 | 8.7% | 7.6% | 78% | 44% |
| 250 | 1 | 5.9% | 5.0% | 98% | 73% |
| 250 | 5 | 7.4% | 6.3% | 99% | 82% |
| 500 | 1 | 5.8% | 5.1% | 100% | 97% |
| 500 | 5 | 6.8% | 6.0% | 100% | 99% |
| 1000 | 1 | 5.7% | 5.3% | 100% | 100% |
| 1000 | 5 | 6.2% | 5.6% | 100% | 100% |

- **Known limits.** The test rejects slightly too often, most of all with few observations and long horizons. A pass is not proof of calibration: with 100 observations most forecasts that are too flat go unnoticed, so read the standard errors. It says nothing about forecasts that are calibrated but uninformative; the baselines cover that.
- **Not computable.** Fewer than `min_observations` (default 100) values, too few for the lags, a constant forecast, or an exact fit.

### Validation report (FR-V9)

One report per evaluated trial, with a flag for each method. A flag is a summary; the raw numbers are always printed with it. The thresholds are conventions of this project, not laws.

Thresholds version 1:

| Section | Pass | Warn | Fail |
|---|---|---|---|
| Walk-forward | pooled mean return above 0 and more than half of the folds positive | only one of the two | neither |
| Purged k-fold and CPCV | 5% quantile of the path Sharpe ratios above 0 | only the median above 0 | median not above 0 |
| Deflated Sharpe ratio | at least 0.95 | at least 0.90 | below 0.90 |
| PBO | at most 0.05 | at most 0.50 | above 0.50 |
| Stationary bootstrap | lower bound of the 95% interval of the Sharpe ratio above 0, and at least 500 observations | only that of the 90% interval, or fewer than 500 observations | neither |
| Multiple testing (alpha 0.05) | evaluated test significant after the correction | only before it | not significant |
| Baselines (alpha 0.05) | significantly better than every baseline | lower mean loss than every baseline, not all significant | not better than some baseline |
| Forecast calibration | p-value of the joint test at least 0.10 | at least 0.05 | below 0.05 |
| Known-answer tests | all passed | (none) | any failed |

- **Where they come from.** Rejecting a PBO above 0.05 is described as customary by Bailey, Borwein, Lopez de Prado and Zhu (2017). 0.95 and 0.05 are the usual 5% level. All warn bounds, the first two rows, the calibration bounds and the 500 observations are choices of this project. Version 1 was completed with the calibration bounds, the bootstrap minimum and the lists of sections that do not apply on 2026-12-26, before any case study was run.
- **Versions.** The version, its hash and every value are part of the report and of its configuration hash. A published version is never edited; new values get a new version.
- **Costs.** Every return-based number is net of fees and slippage: `net = gross - turnover * (fee_bps + slippage_bps) / 10000`. The assumptions and their source are printed. Forecast losses involve no trades, so no costs apply to them.
- **Overall flag.** If a known-answer test failed, the whole report is marked not valid. Otherwise the overall flag is the worst section flag, in the order fail, incomplete, warn, pass. `incomplete` means that nothing failed but at least one section was not run. A section that was not run is never a pass.
- **Not applicable.** A study that only compares forecasts has no traded returns. Its settings say `study = "forecast"`, and walk-forward, cross-validation, deflated Sharpe ratio, PBO and bootstrap are then `not_applicable`. Nothing is computed for them, and each is listed with its reason. This status is not a pass: the overall flag covers only the assessed sections, and the report says in a sentence which ones were not assessed. Such a study is judged by the forecast tests, calibration, baselines and known-answer tests. The report refuses a forecast study that supplies returns or whose run recorded a returns hash. Calibration is `not_applicable` for a study of returns without forecasts, and for probabilities. The lists are part of the thresholds version.
- **Return tests.** The p-value of a return series is `1 - PSR(0)` with the moments used for the deflated Sharpe ratio.
- **Several baselines.** Passing needs significance against every baseline, so the p-values are not corrected for the number of baselines.
- **Registration.** For a registered run the report lists the hypotheses, the evaluation passes, and any difference in alpha or correction method. The trial counts come from the ledger.
- **Known limits.** Costs are linear: market impact, funding and borrowing are not modelled. PBO covers only the trials that are supplied, so the report prints that number next to the ledger's count. The 5% quantile over few CPCV paths is close to their minimum. With a 5% test, about one calibrated forecast in 17 gets a calibration fail by chance, and about one in nine gets less than a pass.

## Known-answer tests

Each estimator runs first on synthetic data where the true answer is known: an AR process with a known Hurst exponent, a series with planted regime breaks, and a strategy with zero true edge tested over many random trials. The validation harness must flag the zero-edge strategy as non-significant at the expected rate. Detectors report precision, recall, and detection delay on the planted breaks.

### Validation harness

The suite in `runs.validation_checks` draws independent normal returns with a known per-observation Sharpe ratio (zero, or a planted edge), runs a method the way the validation report does, and compares a rate with its known value. The calibration check draws variance forecasts instead. It runs in the gate and in CI on every push, within a budget of two minutes. These numbers are test evidence about the code, not research results.

| Check | Setup | Known value | Accepted | Observed (seed 2026) |
|---|---|---|---|---|
| Single strategy | 4000 zero-edge series of 250 returns | DSR at or above 0.95 in 5% | 3.90% to 6.17% | 4.25% |
| | 4000 with Sharpe ratio 0.2 | detected with power above 80% | at least 81.95% | 93.25% |
| Best of 20 | 1000 zero-edge families of 500 returns, no deflation | 64.15% | 59.1% to 69.1% | 62.7% |
| | the same with deflation | at most 5% | at most 2.9% | 0.2% |
| | 1000 with one Sharpe ratio of 0.3 | power above 80% | at least 83.9% | 99.2% |
| PBO | 300 zero-edge families of 20 by 500, 8 blocks | mean PBO 0.5 | 0.461 to 0.539 | 0.509 |
| | 300 with one Sharpe ratio of 0.3 | PBO at most 0.05 with power above 80% | at least 87.0% | 98.0% |
| Correction | 1000 sets of 20 zero-edge tests, uncorrected | any false alarm in 64.15% | 59.1% to 69.1% | 63.1% |
| | the same with Holm | 4.88% | 2.8% to 7.3% | 4.7% |
| | 1000 sets with 5 edges of 0.25, Benjamini-Hochberg | false discovery share 3.75% | 2.97% to 4.53% | 3.69% |
| | the same sets with Holm | one given edge found with power above 80% | at least 83.9% | 99.9% |
| Bootstrap | 1000 zero-edge series of 250 returns, 500 resamples | coverage 95%, shortfall up to 2 points | 90.2% to 97.1% | 92.9% |
| | 1000 with Sharpe ratio 0.25 | lower bound above 0 with power above 80% | at least 83.9% | 98.4% |
| Calibration, horizon 1 | 1000 calibrated series of 1000 forecasts | rejected in 5%, excess up to 1.5 points | 2.9% to 9.2% | weighted 6.2%, plain 5.2% |
| | 1000 shifted by 40% of the mean | power above 80% | at least 83.9% | 100%, 100% |
| | 1000 too flat, 40% of the variation | power above 80% | at least 83.9% | 100%, 95.9% |
| Calibration, horizon 5 | 1000 calibrated series of 1000 forecasts | rejected in 5%, excess up to 1.5 points | 2.9% to 9.2% | weighted 6.3%, plain 5.9% |
| | 1000 shifted by 40% of the mean | power above 80% | at least 83.9% | 100%, 100% |
| | 1000 too flat, 40% of the variation | power above 80% | at least 83.9% | 100%, 97.3% |

- **Replications and seed.** One fixed seed starts every random stream; each replication is a new, independent draw.
- **Tolerance for rates.** The count of hits is binomial, so a two-sided check accepts the central 99.9% of the binomial distribution at the known rate. A correct method would fail one such check for about 1 seed in 1000, and a fixed seed makes the outcome repeatable. One-sided checks are stricter: the data must reject, at the 0.1% level, that the rate is on the wrong side of the bound. A passed power check therefore supports a power above 80%.
- **Tolerance for means.** PBO and the false discovery share are not yes or no outcomes, so their mean must lie within 3.29 observed standard errors of the known value.
- **Known values.** For `m` independent tests the chance of any false alarm is `1 - 0.95^m` without correction and `1 - (1 - 0.05 / m)^m` with Holm. With 5 planted edges among 20 tests, Benjamini-Hochberg has a false discovery share of `0.05 * 15 / 20`. With an even number of trials without edge, the out-of-sample rank of the in-sample winner is uniform, so the expected PBO is one half.
- **Other seeds.** Seeds 1 and 2 passed every check as well. Over the three seeds the zero-edge DSR rate was 4.25% to 4.83%, the Holm rate 4.7% to 6.1%, the mean PBO 0.506 to 0.514, the bootstrap coverage 91.3% to 93.2%, and the calibration false alarms 4.7% to 6.5%.
- **Bootstrap coverage.** The 95% interval covers less than 95% on short series, so this check allows a coverage from 93% to 95% before the binomial range is added. The shortfall belongs to the method, not to the code: the simulated variance matches the exact formula of Politis and Romano. See the limits of the stationary bootstrap above.
- **Calibration.** The two defects complement each other: a shifted forecast has the right slope, and one that is too flat has the right mean. The fast tests show that ignoring the overlap, testing the slope alone, never rejecting, or regressing on logs makes the check fail.
- **Limits.** Returns are independent and normal here. The suite says nothing about dependent or heavy-tailed returns, where the documented limits of each method apply.

HRV implementations are also checked against published reference values on public ECG RR data.

## Tail risk

VaR is backtested with the Kupiec (1995) unconditional coverage test and the Christoffersen (1998) independence test. Tail behavior is modeled with peaks-over-threshold and a generalized Pareto fit, following McNeil, Frey, and Embrechts (2015). Threshold diagnostics are always shown so the choice of threshold can be inspected.

## Cardio-Actuarial pack

- Survival analysis needs time-to-event data. Datasets with only a binary label serve as classification baselines and never support survival claims. The base model is Cox regression (Cox, 1972), with competing risks following Fine and Gray (1999).
- Models are judged on discrimination, calibration, and decision value, the last through decision curve analysis (Vickers and Elkin, 2006).
- Cost and tariff parameters in claims simulation are explicit assumptions in a config file. They are not presented as real insurer or national-scheme figures unless a public source is cited.
- Group-level fairness metrics are reported for audit. Protected attributes are never used as pricing inputs.
- Every trained model produces a model card covering data, intended use, limits, metrics, and fairness results.

## References

- Bailey, D. H., Borwein, J. M., Lopez de Prado, M., and Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: the effects of backtest overfitting on out-of-sample performance. *Notices of the American Mathematical Society*, 61(5), 458-471.
- Bailey, D. H., Borwein, J. M., Lopez de Prado, M., and Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39-69.
- Bailey, D. H., and Lopez de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3-44.
- Bailey, D. H., and Lopez de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*, 40(5), 94-107.
- Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289-300.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841-862.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187-220.
- Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253-263.
- Fine, J. P., and Gray, R. J. (1999). A proportional hazards model for the subdistribution of a competing risk. *Journal of the American Statistical Association*, 94(446), 496-509.
- Glosten, L. R., Jagannathan, R., and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779-1801.
- Harvey, D., Leybourne, S., and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73-84.
- Lazarus, E., Lewis, D. J., Stock, J. H., and Watson, M. W. (2018). HAR inference: recommendations for practice. *Journal of Business and Economic Statistics*, 36(4), 541-559.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- McNeil, A. J., Frey, R., and Embrechts, P. (2015). *Quantitative Risk Management* (rev. ed.). Princeton University Press.
- Mincer, J., and Zarnowitz, V. (1969). The evaluation of economic forecasts. In J. Mincer (ed.), *Economic Forecasts and Expectations*, 3-46. National Bureau of Economic Research.
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Patton, A. J., and Sheppard, K. (2009). Evaluating volatility and correlation forecasts. In *Handbook of Financial Time Series*. Springer.
- Patton, A., Politis, D. N., and White, H. (2009). Correction to "Automatic block-length selection for the dependent bootstrap". *Econometric Reviews*, 28(4), 372-375.
- Peng, C.-K., et al. (1994). Mosaic organization of DNA nucleotides. *Physical Review E*, 49(2), 1685-1689.
- Politis, D. N., and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303-1313.
- Politis, D. N., and White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews*, 23(1), 53-70.
- Richman, J. S., and Moorman, J. R. (2000). Physiological time-series analysis using approximate entropy and sample entropy. *American Journal of Physiology: Heart and Circulatory Physiology*, 278(6), H2039-H2049.
- Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation, and clinical use. *Circulation*, 93(5), 1043-1065.
- Vickers, A. J., and Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6), 565-574.
