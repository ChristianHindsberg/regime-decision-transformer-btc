"""Bars, features, causal regime labels, splits and offline trajectories."""

import glob

import numpy as np
import pandas as pd

import config as C


def load_bars(raw_dir=None):
    """Read Binance 5m kline parquet files and aggregate them to hourly closes."""
    raw_dir = raw_dir or C.RAW_DIR
    files = sorted(glob.glob(f"{raw_dir}/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {raw_dir}; run download_data.py")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    t = df["open_time"].astype("int64")
    # Binance switched spot timestamps from milliseconds to microseconds in 2025.
    t = np.where(t > 10**14, t // 1000, t)
    df.index = pd.to_datetime(t, unit="ms", utc=True)
    df = df[~df.index.duplicated()].sort_index()
    bars = df[["close", "volume"]].astype(float).resample(C.BAR).agg({"close": "last", "volume": "sum"})
    # Keep a full hourly grid so trailing windows count hours, not rows.
    # Missing hours (exchange outages) carry the last close forward.
    bars = bars.loc[bars["close"].first_valid_index() :]
    check_gaps(bars["close"])
    bars["close"] = bars["close"].ffill()
    return bars


def check_gaps(close, max_gap=None):
    """Raise if more than max_gap consecutive hours are missing. Short outages
    are forward-filled; a long gap usually means a month failed to download."""
    max_gap = C.MAX_GAP_HOURS if max_gap is None else max_gap
    missing = close.isna().to_numpy()
    if not missing.any():
        return
    # Length and start of each run of missing hours.
    edges = np.flatnonzero(np.diff(np.concatenate([[0], missing.astype(int), [0]])))
    starts, ends = edges[::2], edges[1::2]
    longest = int(np.argmax(ends - starts))
    if ends[longest] - starts[longest] > max_gap:
        raise ValueError(
            f"{ends[longest] - starts[longest]} consecutive missing hours from "
            f"{close.index[starts[longest]]}; re-run download_data.py or raise "
            f"MAX_GAP_HOURS ({max_gap}) in config.py"
        )


def add_features(bars):
    """Trailing features. Row t only uses closes up to and including t."""
    out = pd.DataFrame(index=bars.index)
    out["close"] = bars["close"]
    logc = np.log(bars["close"])
    r1 = logc.diff()
    for w in C.RETURN_WINDOWS:
        out[f"ret_{w}"] = logc.diff(w)
    for w in C.VOL_WINDOWS:
        out[f"vol_{w}"] = r1.rolling(w).std()
    out["regime_vol"] = r1.rolling(168).std() / r1.rolling(C.REGIME_WINDOW).std()
    out["regime_trend"] = logc.diff(C.REGIME_WINDOW)
    return out


FEATURES = [f"ret_{w}" for w in C.RETURN_WINDOWS] + [f"vol_{w}" for w in C.VOL_WINDOWS]


def split(df, start, end):
    return df.loc[
        pd.Timestamp(start, tz="UTC") : pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D") - pd.Timedelta("1ns")
    ]


def fit_regimes(train):
    """Median thresholds for the regime inputs, from training rows only."""
    return {"vol": float(train["regime_vol"].median()), "trend": float(train["regime_trend"].median())}


def regime_labels(df, thresholds):
    """0: calm down, 1: calm up, 2: volatile down, 3: volatile up. Volatility is
    the 7-day over 30-day ratio, so the label stays balanced when the overall
    volatility level drifts between periods."""
    hi_vol = (df["regime_vol"] > thresholds["vol"]).astype(int)
    up = (df["regime_trend"] > thresholds["trend"]).astype(int)
    return (2 * hi_vol + up).to_numpy().copy()


def shifted_regimes(labels, seed):
    """Control labels: the real label sequence of a split rotated by a random
    offset of 1/4 to 3/4 of its length. It keeps the labels' frequencies and
    persistence but breaks their alignment with the market. Early bars get
    labels from later in the same split; at that distance they carry no
    usable information about the bar's own future."""
    rng = np.random.default_rng(10_000 + seed)
    return np.roll(labels, rng.integers(len(labels) // 4, 3 * len(labels) // 4))


def prepare(bars, arm, seed):
    """Everything a run needs: scaled features, closes and regime labels per split."""
    df = add_features(bars).dropna()
    bounds = {
        "train": (C.TRAIN_START, C.TRAIN_END),
        "val": (C.VAL_START, C.VAL_END),
        "test": (C.TEST_START, C.TEST_END),
    }
    parts = {k: split(df, *b) for k, b in bounds.items()}
    for k, (start, end) in bounds.items():
        want = (pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta("23h"))
        got = (parts[k].index[0], parts[k].index[-1]) if len(parts[k]) else (None, None)
        if got != want:
            raise ValueError(
                f"{k} split should cover {want[0]} to {want[1]} with features "
                f"warmed up, but the data gives {got[0]} to {got[1]}"
            )
    mean = parts["train"][FEATURES].mean()
    std = parts["train"][FEATURES].std()
    thresholds = fit_regimes(parts["train"])
    labels = {k: regime_labels(v, thresholds) for k, v in parts.items()}
    if C.ARMS[arm]["regime"] == "shifted":
        labels = {k: shifted_regimes(v, seed + i) for i, (k, v) in enumerate(labels.items())}
    out = {}
    for k, v in parts.items():
        out[k] = {
            "x": ((v[FEATURES] - mean) / std).to_numpy(np.float32),
            "close": v["close"].to_numpy().copy(),
            "time": v.index,
            "regime": labels[k],
        }
    return out


def bar_returns(positions, close, start_pos=0, cost=None):
    """Simple return of holding positions[t] from close t to close t+1, after costs."""
    cost = C.COST if cost is None else cost
    positions = np.asarray(positions, dtype=float)
    prev = np.concatenate([[start_pos], positions[:-1]])
    return positions * (close[1:] / close[:-1] - 1) - cost * np.abs(positions - prev)


def oracle_positions(close, horizon=None, threshold=None):
    """Long/short/flat from the forward return. Looks ahead; training data only."""
    horizon = horizon or C.ORACLE_HORIZON
    threshold = C.ORACLE_THRESHOLD if threshold is None else threshold
    logc = np.log(close)
    fwd = np.full(len(close), np.nan)
    fwd[:-horizon] = logc[horizon:] - logc[:-horizon]
    pos = np.where(fwd > threshold, 1, np.where(fwd < -threshold, -1, 0))
    return pos[:-1]  # the last bar has no next close


def behaviour_positions(close, kind, noise, rng):
    """Positions of one behaviour policy: the oracle with a share `noise` of random
    actions, or a random policy that switches with probability RANDOM_SWITCH_PROB per bar."""
    n = len(close) - 1
    if kind == "oracle":
        pos = oracle_positions(close)
        flip = rng.random(n) < noise
        pos[flip] = rng.integers(-1, 2, flip.sum())
        return pos
    pos = np.zeros(n, dtype=int)
    cur = 0
    for t in range(n):
        if rng.random() < C.RANDOM_SWITCH_PROB:
            cur = int(rng.integers(-1, 2))
        pos[t] = cur
    return pos


def rolling_rtg(rewards, horizon=None):
    """Sum of the next `horizon` rewards, truncated at the end of the data."""
    horizon = horizon or C.RTG_HORIZON
    c = np.concatenate([[0.0], np.cumsum(rewards)])
    idx = np.arange(len(rewards))
    return c[np.minimum(idx + horizon, len(rewards))] - c[idx]


def make_trajectories(split_data, seed, copies=2):
    """Offline dataset from mixed behaviour policies on one split. Each trajectory
    starts flat. Only bars inside the split are used, so the oracle cannot see
    past the split's end."""
    rng = np.random.default_rng(seed)
    close = split_data["close"]
    policies = [("oracle", eps) for eps in C.ORACLE_NOISE] + [("random", 1.0)]
    trajs = []
    for kind, eps in policies:
        for _ in range(copies):
            pos = behaviour_positions(close, kind, eps, rng)
            rew = bar_returns(pos, close) * C.REWARD_SCALE
            prev = np.concatenate([[0], pos[:-1]]).astype(np.float32)
            trajs.append(
                {
                    "x": np.column_stack([split_data["x"][:-1], prev]),
                    "action": pos + 1,
                    "rtg": rolling_rtg(rew).astype(np.float32),
                    "regime": split_data["regime"][:-1],
                    "policy": f"{kind}_{eps}",
                }
            )
    return trajs
