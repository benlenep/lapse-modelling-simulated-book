# Lapse modelling on a simulated membership book

Survival and machine-learning models for membership lapse, tested on a simulated book where the **true** effects are known. Every model can be scored on whether it recovers the truth, not just on how well it predicts.

**Status:** in progress. The simulator, survival models, prediction models and evaluation are done. Backtesting is next.

## Why simulate?

On real lapse data you never know the true effect of a premium increase, so you can only judge a model by its fit. Simulating a book from a known hazard turns that around: build in the truth, fit the models, and see which ones get it right. It also means retention work can be shared publicly without using confidential member data.

## The simulated book

- **40,000 members** joining between January 2019 and June 2025, observed monthly to December 2025
- **Covariates:** age band, product tier, sales channel and last renewal premium increase
- **Censoring:** members still active at the end of 2025 are censored, as in real data
- **Result:** 43.7% lapsed, with a median of 26 months observed

Each member's monthly chance of lapsing is `1 - exp(-exp(eta))`, where `eta` adds up the baseline, tenure and member effects below. This is the discrete-time version of a proportional hazards model, so a Cox model should recover the member effects.

## The true effects, and why I chose them

These values are illustrative assumptions. They are not estimated from any real or employer data. I chose directions that seemed plausible for health insurance, and sizes large enough to detect but not so large that the modelling becomes trivial.

The baseline is about 1.2% a month, for an 18-30 year old on basic cover who joined directly and had no premium increase. The multiplier shows how each effect changes the underlying monthly hazard.

| Effect | True value | Multiplier | Why |
| --- | --- | --- | --- |
| First 6 months | +0.30 | 1.35 | New members have little attachment, and some join for a short-term need |
| Anniversary month | +0.90 | 2.46 | The renewal price lands, giving members a natural moment to compare. The largest single effect |
| After 36 months | -0.40 | 0.67 | Members likely to leave have mostly gone, and habit sets in |
| Age 31-45 (vs 18-30) | -0.25 | 0.78 | More likely to have family needs that make cover worth keeping |
| Age 46-60 | -0.40 | 0.67 | Expected to use their cover more, so they value it more |
| Age 61+ | -0.70 | 0.50 | Highest expected use, and the most to lose from a gap in cover |
| Mid tier (vs basic) | -0.20 | 0.82 | A more deliberate purchase than basic cover |
| Top tier | -0.45 | 0.64 | The most to give up by leaving |
| Broker (vs direct) | +0.25 | 1.28 | An intermediary may prompt members to review their options |
| Online (vs direct) | +0.35 | 1.42 | Likely to attract price comparers with less of a relationship |
| Premium increase (per point) | +0.06 | 1.06 | Small per point, but a 10-point increase raises the hazard by about 82% |

Some of these could reasonably go the other way. Top tier members also pay the most, for example, which could push them to leave. That does not affect the test, which is whether the models recover the values that were set.

## Does the simulator do what it was designed to do?

**Actual vs expected lapses: 0.996.** This is the number of simulated lapses divided by the number the true hazard predicts. A value close to 1 means the simulator is behaving as designed.

The simulated lapse rates also follow the intended pattern:

| Tenure | Average monthly lapse rate |
| --- | --- |
| First 6 months | 1.8% |
| Ordinary months, 7 to 36 | 1.3% |
| Anniversary months, up to 36 | 3.2% |
| Ordinary months after 36 | 0.8% |
| Anniversary months after 36 | 2.2% |

Nine automated tests cover the simulator, including that the same seed always gives the same members and that no member lapses more than once. The full checks are in [`notebooks/01_check_simulation.ipynb`](notebooks/01_check_simulation.ipynb).

## Did the models recover the truth?

**Yes.** The Cox model estimated every member effect to within 0.024 of its true value, and 8 of the 8 true values fall inside their 95% interval.

| Effect | Truth | Cox estimate | 95% interval |
| --- | --- | --- | --- |
| age_band[31-45] | -0.25 | -0.226 | -0.263 to -0.188 |
| age_band[46-60] | -0.40 | -0.383 | -0.424 to -0.342 |
| age_band[61+] | -0.70 | -0.679 | -0.726 to -0.632 |
| product_tier[mid] | -0.20 | -0.184 | -0.217 to -0.152 |
| product_tier[top] | -0.45 | -0.449 | -0.492 to -0.406 |
| channel[broker] | +0.25 | +0.267 | +0.228 to +0.306 |
| channel[online] | +0.35 | +0.340 | +0.306 to +0.374 |
| premium_increase | +0.06 | +0.058 | +0.054 to +0.063 |

The same model fitted in R (`survival::coxph`) gives the same estimates, with a largest difference of 0.000009.

Cox does not estimate the baseline or tenure effects. A binomial GLM with a cloglog link, fitted to one row per member per month, recovers those too:

| Effect | Truth | GLM estimate |
| --- | --- | --- |
| Baseline | -4.40 | -4.424 |
| early | +0.30 | +0.294 |
| anniversary | +0.90 | +0.947 |
| long | -0.40 | -0.376 |

## Predicting future lapses

Both models were trained on months before 2025 and tested on 2025: 285,095 member-months and 3,567 lapses they had never seen.

| Model | AUC | Log loss | Brier score | A/E |
| --- | --- | --- | --- | --- |
| Baseline (training lapse rate for everyone) | 0.500 | 0.06737 | 0.01236 | 0.874 |
| Logistic regression | 0.646 | 0.06545 | 0.01230 | 0.986 |
| Gradient boosting | 0.640 | 0.06567 | 0.01231 | 0.959 |

AUC measures ranking (higher is better). Log loss and Brier score measure the accuracy of the probabilities (lower is better). A/E is actual lapses divided by predicted lapses (1 is ideal).

**An AUC of 0.646 is close to the best possible here.** Predicting with the true hazard, which no real model could know, scores 0.647. What remains is chance: even a high-risk member usually stays in any given month.

**Gradient boosting did not beat logistic regression, as expected.** The simulated effects simply add together, so there are no hidden interactions for boosting to find. On real data, where those exist, it may well do better.

### Are the predicted rates right?

![Predicted vs actual lapse rates](charts/calibration.png)

Both models are well calibrated. Across ten equal-sized risk groups, the logistic model's predicted monthly rate is never more than 0.14 percentage points from the actual rate (0.28 for boosting). Neither needed recalibrating.

The logistic model also holds up within each product tier:

| Tier | A/E |
| --- | --- |
| basic | 0.975 |
| mid | 1.010 |
| top | 0.960 |

## Limitations

- Effects are proportional and constant over time by design. Real lapse behaviour often is not.
- Each member has a single premium increase, and it affects their hazard in every month rather than only around renewal.
- There is no seasonality, competitor pricing or change of cover, and lapse is the only way to leave.
- Recovering known effects shows that a method works when its assumptions hold. It does not show that those assumptions hold for real members.

## Run it

```bash
git clone https://github.com/benlenep/lapse-modelling-simulated-book.git
cd lapse-modelling-simulated-book
uv sync
uv run python python/simulate.py   # writes data/members.parquet
uv run pytest -v
```

## Files

```text
python/simulate.py                     the simulator and the true effects
tests/                                 tests for the simulator
notebooks/01_check_simulation.ipynb    checks on the simulated book
notebooks/02 to 06                     modelling notebooks, in progress
r/cox_check.R                          the Cox model in R, for comparison (in progress)
```