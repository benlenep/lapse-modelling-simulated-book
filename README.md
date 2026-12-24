# Lapse modelling on a simulated membership book

Survival and machine-learning models for membership lapse, tested on a simulated book where the **true** effects are known. Every model can be scored on whether it recovers the truth, not just on how well it predicts.

**Status:** in progress. The simulator is built, tested and checked. Kaplan-Meier, Cox, GLM and gradient boosting models are next.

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