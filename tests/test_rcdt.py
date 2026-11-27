"""Tests on synthetic prices: causality, splits, metrics, data checks, provenance
and short end-to-end runs of three arms. No downloaded data needed."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import config as C
import report
import train as T
from backtest import fitted_baselines, metrics
from data import add_features, bar_returns, check_gaps, fit_regimes, prepare, regime_labels, shifted_regimes
from train import evaluate_test, train, uses_regime


def synthetic_bars(start, end, seed=0):
    idx = pd.date_range(start, end, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 20_000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    return pd.DataFrame({"close": close, "volume": 1.0}, index=idx)


def test_regime_labels_are_causal():
    bars = synthetic_bars("2020-01-01", "2020-04-01")
    feats = add_features(bars)
    th = fit_regimes(feats.dropna())
    cut = 1500
    changed = bars.copy()
    changed.iloc[cut + 1 :, :1] *= np.exp(np.random.default_rng(1).normal(0, 0.2, (len(bars) - cut - 1, 1)))
    feats2 = add_features(changed)
    pd.testing.assert_frame_equal(feats.iloc[: cut + 1], feats2.iloc[: cut + 1])
    ok = feats.iloc[: cut + 1].dropna().index
    assert (regime_labels(feats.loc[ok], th) == regime_labels(feats2.loc[ok], th)).all()
    assert not feats.iloc[cut + 1 :].equals(feats2.iloc[cut + 1 :])


def test_shifted_regimes_keep_frequencies_and_depend_on_seed():
    labels = np.repeat([0, 1, 2, 3, 1], 200)
    a = shifted_regimes(labels, seed=3)
    assert (np.bincount(a) == np.bincount(labels)).all()
    assert not (a == labels).all()
    assert (shifted_regimes(labels, seed=3) == a).all()
    assert not (shifted_regimes(labels, seed=4) == a).all()


def test_splits_disjoint_ordered_embargoed():
    data = prepare(synthetic_bars("2020-01-01", C.TEST_END + " 23:00"), "rcdt", 0)
    tr, va, te = (data[k]["time"] for k in ("train", "val", "test"))
    gap = pd.Timedelta(days=C.EMBARGO_DAYS)
    assert tr[-1] + gap < va[0] and va[-1] + gap < te[0]
    assert tr[0] >= pd.Timestamp(C.TRAIN_START, tz="UTC")
    assert te[-1] <= pd.Timestamp(C.TEST_END, tz="UTC") + pd.Timedelta("1D")


def test_metrics_on_hand_made_series():
    # Four days of hourly bars; price rises 1% in the first hour of day 1 and
    # falls 1% in the first hour of day 3.
    idx = pd.date_range("2024-01-01", periods=4 * 24, freq="1h", tz="UTC")
    close = np.full(len(idx), 101.0)
    close[0] = 100.0
    close[49:] = 101.0 * 0.99
    split = {"close": close, "time": idx}
    n = len(close) - 1

    # Long for the first hour only: +1% minus 5 bps in, 5 bps out.
    pos = np.zeros(n, dtype=int)
    pos[0] = 1
    r = bar_returns(pos, close)
    assert r[0] == pytest.approx(0.01 - C.COST) and r[1] == pytest.approx(-C.COST)

    bh = metrics(np.ones(n, dtype=int), split)
    d = np.array([0.01 - C.COST, 0.0, 0.99 - 1, 0.0])
    assert bh["sharpe"] == pytest.approx(d.mean() / d.std(ddof=1) * np.sqrt(365))
    assert bh["max_drawdown"] == pytest.approx(0.99 - 1)
    assert bh["pct_long"] == 100 and bh["corr_bh"] == pytest.approx(1.0)
    assert "one position >= 95% of the time" in bh["degenerate_reasons"]
    assert "daily correlation with buy-and-hold >= 0.95" in bh["degenerate_reasons"]

    flat = metrics(np.zeros(n, dtype=int), split)
    assert flat["sharpe"] is None and flat["ann_return"] == 0 and flat["degenerate_reasons"]

    flip = np.resize([1, -1], n)
    m = metrics(flip, split)
    years = n / (24 * 365)
    assert m["turnover_per_year"] == pytest.approx((1 + 2 * (n - 1)) / years)
    assert m["pct_long"] == pytest.approx(100 * 48 / 95) and m["pct_flat"] == 0


@pytest.mark.parametrize("arm", ["rcdt", "dt_no_actions", "rcdt_no_actions"])
def test_end_to_end_smoke(monkeypatch, arm):
    for k, v in {
        "TRAIN_START": "2021-01-01",
        "TRAIN_END": "2021-01-20",
        "VAL_START": "2021-01-28",
        "VAL_END": "2021-02-03",
        "TEST_START": "2021-02-11",
        "TEST_END": "2021-02-16",
    }.items():
        monkeypatch.setattr(C, k, v)
    torch.set_num_threads(1)
    bars = synthetic_bars("2020-11-15", "2021-02-17")
    data = prepare(bars, arm, 0)
    model, best, history = train(arm, 0, data, steps=20, eval_every=10, log=lambda s: None)
    assert len(history) == 2 * len(C.TARGET_QUANTILES)
    test = evaluate_test(model, best["target"], data, use_regime=uses_regime(arm))
    assert set(test["sharpe_by_start"]) == {"flat", "long", "short"}
    assert test["pct_long"] + test["pct_short"] + test["pct_flat"] == pytest.approx(100)
    assert len(test["daily_returns"]) == 6


def test_long_gap_raises_short_gap_is_filled():
    close = synthetic_bars("2020-01-01", "2020-01-10")["close"]
    short, long = close.copy(), close.copy()
    short.iloc[50 : 50 + C.MAX_GAP_HOURS] = np.nan
    long.iloc[50 : 51 + C.MAX_GAP_HOURS] = np.nan
    check_gaps(short)
    with pytest.raises(ValueError, match="consecutive missing hours"):
        check_gaps(long)


def test_prepare_rejects_data_that_does_not_cover_the_splits():
    with pytest.raises(ValueError, match="test split should cover"):
        prepare(synthetic_bars("2020-01-01", "2025-01-01"), "rcdt", 0)


def test_table_skips_runs_from_another_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path))
    (tmp_path / "runs").mkdir()
    for seed, h in ((0, T.config_hash()), (1, "other"), (2, None)):
        r = {"arm": "rcdt", "seed": seed, "train_steps": C.TRAIN_STEPS}
        if h:
            r["config_hash"] = h
        (tmp_path / "runs" / f"rcdt_seed{seed}.json").write_text(json.dumps(r))
    assert [r["seed"] for r in report.load_runs()["rcdt"]] == [0, 2]
    assert "rcdt_seed1.json" in capsys.readouterr().out
    assert T.is_done("rcdt", 0) and T.is_done("rcdt", 2) and not T.is_done("rcdt", 1)
    monkeypatch.setattr(C, "COST", 1e-3)
    assert not T.is_done("rcdt", 0)  # changing a setting invalidates the run


def test_every_arm_is_well_formed():
    for arm, spec in C.ARMS.items():
        assert spec["regime"] in (None, "real", "shifted") and isinstance(spec["see_actions"], bool)
        assert arm in report.NAMES


def test_fitted_baselines_never_look_at_test(monkeypatch):
    for k, v in {
        "TRAIN_START": "2021-01-01",
        "TRAIN_END": "2021-01-20",
        "VAL_START": "2021-01-28",
        "VAL_END": "2021-02-03",
        "TEST_START": "2021-02-11",
        "TEST_END": "2021-02-16",
    }.items():
        monkeypatch.setattr(C, k, v)
    data = prepare(synthetic_bars("2020-11-15", "2021-02-17"), "rcdt", 0)
    a = fitted_baselines(data)
    data["test"]["close"] = data["test"]["close"] * np.exp(
        np.random.default_rng(2).normal(0, 0.05, len(data["test"]["close"]))
    )
    b = fitted_baselines(data)
    for name in a:
        assert a[name]["fit"] == b[name]["fit"]
        assert a[name]["val"][0] == b[name]["val"][0]
        assert len(a[name]["test"][1]) == 6
