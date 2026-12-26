# ADR 0005: Market ECG interval definition

- Status: Proposed
- Date: 2026-12-07

Blocks P1-19 and everything in the ECG and ectopic modules.

## Context

The PRD (section 7.1) maps a heartbeat to an information-driven bar and an RR interval to the duration of that bar. That mapping is a hypothesis, not a fact, and it leaves choices open that change the numbers: which bar type, how the bar size is set, how durations are measured, how gaps are treated, and what a rolling window means. If these are left to each estimator, results differ silently between modules and look-ahead can enter through the bar threshold or the window alignment. This ADR fixes the definitions once so every metric, detector and case study shares them.

## Decision

1. **Beat.** One dollar bar. Volume and tick-imbalance bars stay supported by the data layer (FR-D3) but are not the primary beat. Time bars are not used for ECG metrics, because their durations are constant and carry no information.
2. **Bar size.** The dollar threshold is a config parameter recorded in the config hash. It is set from a calibration segment that does not overlap the evaluation segment, for example the mean daily dollar volume of that segment divided by a target number of bars per day. The target is also a config parameter. Its value is chosen and registered before any test, never tuned on evaluation data.
3. **Interval.** The interval of bar k is the close time of bar k minus the close time of bar k-1, in seconds, taken from trade timestamps. The primary series is the natural log of the interval. The raw-seconds series is a secondary variant and counts as a separate member of the hypothesis family, so it adds one trial in the ledger.
4. **Gaps.** (Changed by owner decision on 2026-12-26, see the clarifications.) An interval is a gap when trading stopped inside it: the longest pause between two consecutive trades, including the pause from the last trade before the interval to the first trade in it, exceeds a configured maximum pause. A long interval without a long pause is a slow bar and is valid. A gap is flagged, not imputed, and not used inside any window. It ends the current window, and the next window starts after it with a full set of valid beats.
5. **Windows.** A window is a fixed number of consecutive beats, with a step measured in beats. A feature is stamped with the close time of the last beat in its window and uses only beats closed at or before that time. Forward targets such as realized volatility are measured over bars that start strictly after the feature timestamp.
6. **Metrics.** Time-domain, frequency-domain and nonlinear metrics are computed on the log-interval series using the standard formulas, named with an `_analog` suffix (`sdnn_analog`, `rmssd_analog`, `pnn_analog`). Documentation states that they are market analogs and not physiological quantities. Frequency-domain bands are config parameters in cycles per beat on an unevenly sampled series (Lomb-Scargle, no interpolation to a grid). No cardiac band values are copied.
7. **Ectopic events.** An event is an interval whose robust z-score, (x minus median) over 1.4826 times MAD, exceeds 3.5 in absolute value, with median and MAD taken from a trailing window only. The threshold 3.5 is the conventional cut-off for this statistic. It is a config parameter and each tested value is a trial.

## Alternatives considered

- **Time bars as the beat.** Rejected: constant duration, no interval information.
- **Volume or tick bars as the primary beat.** Kept available, not primary: dollar bars adjust better when the price level moves a lot over a long sample.
- **Centered or look-back-and-forward windows.** Rejected: look-ahead.
- **Interpolating durations to an even grid before spectral analysis.** Rejected: distorts the spectrum. Lomb-Scargle works on the uneven series directly.
- **Imputing gaps.** Rejected: invents data. Flagging and breaking the window keeps every beat real.

## Consequences

- Every estimator takes a validated interval series object, not raw bars, so the definitions live in one place (P1-19).
- Parameters that need a value (target bars per day, window length in beats, maximum trade pause, band edges, z threshold) are not fixed here. They are set and registered when the case studies are pre-registered (ADR 0006), and each tested setting counts as a trial.
- The raw-seconds variant and any extra z thresholds increase the trial count, which the Deflated Sharpe Ratio then charges for.
- If the analogy produces no signal, the definitions stay valid and the null result is reported as is.
- A third source of intervals (on-chain swap events, ADR 0009) needs its own definition as an amendment to this ADR before use.

## Clarifications from implementation

- **Bar times (P1-05).** For every bar kind, the start and close time are the times of the first and the last trade in the bar. Time bars use UTC buckets only to decide which trades belong together; the interval of decision 3 is therefore always measured between trade times.
- **Threshold helper (P1-05).** `suggest_threshold(calibration_segment, target_bars_per_day)` divides the segment's total measure (dollar volume by default) by the number of UTC calendar days from its first to its last trade, empty days included, and then by the target. It sees only the segment it is given.
- **Tick imbalance bars (P1-05).** The definition follows Lopez de Prado with expectations updated once per bar: `E[T]` and `E[b]` are EWMAs over bars of the bar length and of the mean sign per trade in the bar, with weight `2 / (span + 1)`. `E[T]` is clamped to configured bounds and `|E[b]|` has a configured floor, so the threshold cannot collapse to one trade or grow without limit. Under the tick rule, trades before the first price change get sign 0.
- **Ranges (P1-05).** Bars over several months are built as one stream: no reset at month boundaries, a bar across a boundary stays whole, and only the bar left open at the end of the range is partial.
- **Zero intervals (P1-19, owner decision 2026-12-26).** Two bars can close at the same instant, so an interval can be 0 and its log is undefined. A zero interval is a real observation: it is kept in the raw-seconds series, flagged, counted and reported. It never ends a window and is never replaced by an invented value. In the log series it is a missing beat that has no value but keeps its position. Only a gap ends a window. Dropping every window with a zero would bias results toward calm periods.
- **Gap rule changed (P1-19, owner decision 2026-12-26).** Decision 4 first flagged every interval longer than a maximum gap. On the owner's BNBBTC trades of 16 to 30 June 2024, at a target of 50 bars per day and a maximum of one hour, that rule flagged 138 of 489 bars, although the longest pause between two trades was under two minutes. Nothing was missing: large bars simply fill slowly in a quiet market, and those slow bars are what H1 is about. The rule now looks at pauses between trades (`max_pause_s`), and the duration rule is gone. With a maximum pause of 300 seconds no bar of that sample is flagged.
- **Longest pause per bar (P1-19).** The bar table stores `max_pause_us`, the longest pause that ends in the bar. A pause across a bar boundary belongs to the later bar, so every pause belongs to exactly one interval. This is bars version 2; bars built with version 1 must be built again before they can be used for intervals. The share of flagged intervals is reported with every series.
- **Choosing the maximum pause (P1-19).** `max_pause_s` has no default. It is chosen on the calibration segment together with the bar size and registered, and each tested value counts as a trial. A value inside the range of ordinary quiet pauses brings the old problem back: in the sample above, 60 seconds flags 69 of 488 intervals at 50 bars per day.
- **Segments (P1-19).** A gap belongs to no segment. The next segment starts with the next interval, the first one measured entirely after the gap.
- **Threshold calibration (P1-19).** `calibrate_dollar_threshold` takes the calibration range explicitly and averages over its whole UTC days. Trades in a partial day at an edge are left out and counted, and a day without trades counts as zero volume. The calibration range must end before the evaluation range starts, so calibrating on later data is refused too. Studies use this function; `suggest_threshold` stays as a quick helper that reads its day count off the first and last trade.
