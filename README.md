# Regime-conditioned Decision Transformer on BTC

Does telling a Decision Transformer which market regime it is in help it trade
Bitcoin? Tested with causal features, validation-only selection and controls.
It does not.

![Test-period equity of buy-and-hold and the Decision Transformer arms](results/figures/test_equity.png)

*Test period, after costs. Each model line is the mean equity over 5 seeds.
Drawn by `make_figure.py` from `results/runs/`.*

## What this shows

This is a negative result. Over the 22-month test window no model beats
buy-and-hold after costs (Sharpe 0.62), and the regime label makes no
measurable difference: RC-DT scores -0.23 and the shifted-label control
-0.19, with a paired 90% interval for the difference of -0.62 to 0.52.
Repeating the comparison on the arm that does not see its past actions, the
only one that actually trades, gives the same answer (-1.76 against -1.59,
interval -0.97 to 0.58). The plain DT's better number mostly comes from
runs that collapsed to 100% long.
What the repository does show is an evaluation setup that catches this kind
of failure: causal regime labels with a test for it, a shifted-label control,
validation-only selection with degenerate-policy checks, bootstrap intervals,
and a test split that each final model sees once. An earlier version of this
project reported a test Sharpe of 1.67, which turned out to be buy-and-hold
(see "Where this came from").

## Overview

A small offline-RL experiment on hourly BTCUSDT. A Decision Transformer
(Chen et al., 2021) chooses long, short or flat each hour. The regime-conditioned
version (RC-DT) also gets a market-regime label at every step. Both are
compared with controls and simple baselines, with causal features and
selection on validation only.

## Question

Does a causal market-regime label improve a Decision Transformer's
out-of-sample, after-cost performance? It is compared with the same model
without the label, the same model with a meaningless label, and buy-and-hold.

## Result

Test period 2024-07-08 to 2026-04-30, five seeds per model, 5 bps per side.
From `results/table.md`:

| Policy | Sharpe (mean ± std over seeds) | 90% CI | Sharpe before costs | Position changes/yr | Long/short/flat % | Degenerate runs |
|---|---|---|---|---|---|---|
| Buy-and-hold | 0.62 | -0.52 to 1.81 | 0.62 | 0.6 | 100/0/0 | 1/1 |
| Momentum 24h, daily | -0.28 | -1.42 to 0.88 | 0.11 | 184.2 | 51/49/0 | 0/1 |
| Momentum 168h, daily | -0.50 | -1.67 to 0.65 | -0.36 | 67.3 | 54/45/1 | 0/1 |
| DT, no regime | 0.31 ± 0.61 | -0.61 to 1.27 | 0.32 ± 0.59 | 7.6 | 85/14/2 | 5/5 |
| DT, shifted regime (control) | -0.19 ± 0.52 | -0.73 to 0.44 | -0.16 ± 0.50 | 11.5 | 51/8/41 | 4/5 |
| RC-DT | -0.23 ± 0.76 | -0.83 to 0.39 | -0.20 ± 0.75 | 12.1 | 38/14/48 | 3/5 |
| DT, no past actions | -0.62 ± 0.55 | -1.38 to 0.16 | 0.91 ± 0.37 | 803.8 | 76/17/6 | 0/5 |
| DT, shifted regime, no past actions | -1.59 ± 1.04 | -2.34 to -0.84 | 0.29 ± 0.73 | 947.4 | 73/19/8 | 0/5 |
| RC-DT, no past actions | -1.76 ± 0.68 | -2.59 to -0.92 | 0.07 ± 0.56 | 880.9 | 68/32/0 | 0/5 |

The file also has hourly-rebalanced momentum (worse), flat, and the
validation table. It also has two fitted baselines on the same inputs, with
no Decision Transformer:

- **Ridge 24h** regresses the forward 24h return on the state features. It
  goes long or short with the sign of the prediction, and flat below a
  threshold picked on validation.
- **Regime rule** goes long or short in each regime label according to that
  label's mean hourly return on train.

Both also lose to buy-and-hold after costs: ridge -0.70 hourly and -0.15
daily, regime rule -0.94.

How the columns are computed:

- **Sharpe** uses daily equity and is annualised with sqrt(365).
- **90% CI** comes from a block bootstrap over test days of the
  seed-averaged Sharpe. It holds the trained models fixed, so it covers
  market-path noise but not seed noise.
- **Degenerate** means the policy did at least one of the following: held one
  position for 95% or more of the time, changed position fewer than 12 times
  a year, had a daily correlation of 0.95 or more with buy-and-hold, or gave a
  Sharpe that moved by more than 0.25 depending on the starting position.

No model beats buy-and-hold after costs, and the regime label makes no
measurable difference. The paired bootstrap difference between RC-DT and the
shifted-label control has a 90% CI of -0.62 to 0.52. Every interval is wide:
22 months of daily returns cannot separate Sharpe ratios this close, and
even buy-and-hold's interval includes zero.

The plain DT's 0.31 mostly comes from buy-and-hold. For 3 of its 5 seeds,
every validation checkpoint was degenerate. Selection then fell back to the
best degenerate one, a 100%-long policy that scores exactly buy-and-hold's
0.62 on test. One shifted-label seed and one RC-DT seed went the same way.
The table file lists the count per arm ("No valid val. policy") and also
reports each arm with those runs removed. Without them, all three DT variants
have negative mean test Sharpe, and most of the remaining runs are still
degenerate on test.

What I think is going on:

- The behaviour policies repeat their previous position 46% to 97% of the
  time (`results/dataset.json`). A sequence model that sees its past actions
  learns to copy them, so it picks a side early and holds it. The three DT
  arms that see past actions change position 8 to 12 times a year on test.
- Hiding the past actions ("DT, no past actions") breaks the copying: that arm
  changes position about 800 times a year. Before costs its Sharpe is
  0.91 ± 0.37, above buy-and-hold, though the paired bootstrap difference
  (90% CI -0.31 to 0.84) does not separate them. It is also 76% long. After
  5 bps per side it falls to -0.62. So this arm has some signal, but not
  enough to pay for hourly trading.
- The trailing features are weak predictors at this horizon. On the training
  and validation splits, no feature has a correlation above 0.053 in absolute
  value with the forward 24-hour return (`results/dataset.json`). The oracle
  that generated the good trajectories saw the future.
- The regime label partly duplicates the features. Its volatility bit
  correlates 0.38 with 168h volatility, and its trend bit correlates 0.41
  with the 168h return.

### Regime arms without past actions

The three arms that see past actions mostly copy them (462 of their 480
validation candidates are degenerate), so comparing RC-DT with its controls
there compares near-buy-and-hold policies. `rcdt_no_actions` and
`dt_random_no_actions` repeat the regime comparison on the no-past-actions
arm, the only one that actually trades (last two rows of the table). The
answer is the same. RC-DT without past actions scores -1.76 and its
shifted-label control -1.59, with a paired 90% interval for the difference of
-0.97 to 0.58 (-0.99 to 0.53 before costs). Both regime versions do worse
than the same arm with no regime input (-0.62), before costs as well (0.07
and 0.29 against 0.91), and trade a little more. For RC-DT the paired interval
against that arm is -2.09 to -0.27. On validation the three no-past-actions
arms score about the same (0.28 without a regime, 0.22 and 0.26 with one, see
`results/validation_table.md`), so selection did not foresee this. Five seeds
each, so treat it as one more negative result, not as evidence that the label
hurts.

### Where this came from

An earlier version of this repository reported a test Sharpe of 1.67. Its
training logs printed `test/sharpe : 1.6721673316076875`. When I went back
through the code, that turned out to be buy-and-hold. The policies were 100%
long with zero turnover, and buy-and-hold over the same window gives the same
1.6722. The model held whichever position the environment drew at random on
reset, so each evaluation was a coin flip between long and short. The same code
also had these problems:

- The test set was evaluated every epoch, and the headline was read from those
  per-epoch logs.
- Daily regime labels used that day's close.
- The random-regime control fed the real labels at evaluation.
- Sharpe was annualised with 252 x 29 periods on 5-minute crypto bars.

This version is a rewrite to remove each of those problems. A first full run
of the new protocol went through a skeptical code review. The review led to
these changes, after which I reran everything once:

- seed-dependent offline data;
- a persistent shifted-label control instead of i.i.d. labels;
- a full hourly grid;
- the no-past-actions arm;
- momentum baselines;
- bootstrap intervals;
- separate reporting of runs without a valid validation policy.

The conclusion did not change. The test window overlaps the period the
earlier version was evaluated on many times, so it is not a pristine holdout
for me. No model or setting here was tuned on it.

### Protocol

- **Data.** Hourly closes from Binance 5-minute spot klines, on a full hourly
  grid. The 31 missing hours carry the last close forward.
- **Splits.** Train 2020-02-01 to 2022-12-31, validation 2023-01-08 to
  2024-06-30, test 2024-07-08 to 2026-04-30. There is a 7-day embargo between
  train and validation and between validation and test. January 2020 is only
  used to warm up the trailing features.
- **Fitting.** Feature scaling and regime thresholds are fitted on train only.
- **State.** Trailing log returns over 1, 4, 24 and 168 hours, trailing
  volatility over 24 and 168 hours, and the current position.
- **Regime.** Four labels: 7-day over 30-day volatility above or below its
  training median, crossed with the 30-day return above or below its
  training median. The label at bar t uses bars up to t only. A test checks
  that changing future prices leaves past labels unchanged.
- **Control.** The shifted-regime control uses the real label sequence rotated
  by a seeded random offset, in training and evaluation alike. It keeps the
  labels' frequencies and persistence but breaks their link to the market.
  The rotation is within each split, so early bars get labels from months
  later.
- **Offline data.** For each seed, two runs of each of five behaviour
  policies on the training split. Four are a 24-hour look-ahead oracle with
  0%, 10%, 25% and 50% random actions. The fifth is a random policy that
  draws a new position with probability 5% each hour. Every run starts flat. The oracle only sees
  bars inside the training split and is only used to make training data.
- **Return-to-go** is the sum of the next 24 hourly rewards in training, and
  a constant target at evaluation. This is a mismatch: in training the value
  moves from step to step.
- **Model.** A causal transformer over (return-to-go, state, action) tokens:
  2 layers, width 64, 24-step context, 4,000 training steps. RC-DT adds a
  learned regime embedding to every token. "No past actions" replaces the
  action tokens with a constant and zeroes the position feature.
- **Selection** uses validation only. Each model picks its checkpoint (every
  500 steps) and its target return-to-go (4 training quantiles) by validation
  Sharpe. Candidates that are degenerate on validation rank last, because a
  near-flat policy with one lucky trade can post a high Sharpe. This uses the
  first three degenerate tests; the start-position test is only run on test.
- **Test.** The test split is used once per final model, in `evaluate_test`,
  after selection. The reported run starts flat. Long and short starts are
  only used for the start-dependence check.

### Limitations

- One asset and one test window of about 22 months.
- Five seeds per arm.
- Costs: a flat 5 bps per side, with no funding cost on shorts and no
  slippage. The position is not closed at the end of the window, and keeping
  a constant notional each hour is free.
- No hyperparameter search. A different context, reward horizon, feature set
  or set of behaviour policies could change the result.

## Run

Python 3.13. A CPU is enough, and CUDA is used if available. One run takes
20 to 27 minutes on one CPU thread.

Quick start (no data download needed; the tests use synthetic prices):

```bash
python -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, smaller
pip install -r requirements.txt
python -m pytest -q                     # 12 tests, about a minute
```

Full experiment:

```bash
python download_data.py                 # 5m BTCUSDT klines 2020-01 to 2026-04 into data/raw/ (about 55 MB)
python run.py --arm rcdt --seed 0       # train, select on validation, test once
python run.py --all --jobs 4            # every arm x seed not yet done, 4 at a time (any OS)
python run.py --table                   # results/table.md, table.json, validation_table.md, dataset.json
python make_figure.py                   # results/figures/test_equity.png
```

With the downloaded data, `python run.py --table` rebuilds the committed
`results/` files exactly from the committed run JSONs, without retraining (on
another machine the `.md` tables match exactly and the JSON files can differ
in the last digits of some floats).

`--all` takes `--arms`, `--seeds`, `--steps` and `--force`, and skips runs
that already exist for the current config, so it can be stopped and resumed.

The two regime arms without past actions were run on their own afterwards
(see "Regime arms without past actions" above):

```bash
python run.py --all --arms dt_random_no_actions rcdt_no_actions --jobs 10
python run.py --table
```

### Provenance and data checks

Each run JSON stores the arm spec, every result-affecting setting in
`config.py`, a hash of those settings and the git commit (with a flag for
uncommitted `.py` changes). `--table` skips runs whose hash differs from the
current config, so the table never mixes settings; runs from before this was
added have no hash and are kept (this includes the first 20 committed runs in
`results/runs/`; the 10 regime runs without past actions have one).
`load_bars` raises on more than
`MAX_GAP_HOURS` (12) consecutive missing hours instead of forward-filling them
(the longest real gap is 5 hours, on 2020-02-19), and `prepare` raises if the
data does not cover every split.

## Layout

```
config.py          every setting: dates, costs, features, model, thresholds
data.py            hourly bars, causal features and regimes, splits, behaviour policies
model.py           Decision Transformer in plain PyTorch
backtest.py        policy rollout, daily-equity metrics, rule-based and fitted baselines
train.py           training, validation-only selection, the test evaluation, the parallel runner
report.py          results tables, bootstrap intervals, dataset facts
run.py             command-line entry point
make_figure.py     test-period equity figure for this README
download_data.py   Binance Data Vision downloader
tests/             causality, splits, metrics, gap/coverage checks, provenance, baseline leakage, end-to-end smoke test
results/           table.md, table.json, validation_table.md, dataset.json, runs/*.json, figures/
```

Model checkpoints go to `runs/` and the data to `data/raw/`; neither is
committed.

`results/runs/*.json` holds, for each run, the selected checkpoint, the full
validation grid, the test metrics, the test daily returns and every test
position change.

## Data

BTCUSDT spot klines come from [Binance Data Vision](https://data.binance.vision)
and are downloaded by `download_data.py`. Binance licenses this data under
CC BY-NC-SA 4.0 for non-commercial use, such as research and personal
backtesting (see the
[terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)).
The current tree does not include the data. This project is not affiliated
with or endorsed by Binance.

## Credits

- Decision Transformer: Chen, Lu, Rajeswaran, Lee, Grover, Laskin, Abbeel,
  Srinivas and Mordatch, "Decision Transformer: Reinforcement Learning via
  Sequence Modeling", NeurIPS 2021. The model here is a small reimplementation
  in plain PyTorch, not their code.
- Background: this project grew out of an earlier private replication of
  "Pretrained LLM Adapted with LoRA as a Decision Transformer for Offline RL in
  Quantitative Trading" (arXiv:2411.17900) on FinRL stock data. None of that
  code is used here.
- Price data: Binance Data Vision, CC BY-NC-SA 4.0 (see "Data").

Code: MIT licence (`LICENSE`).
