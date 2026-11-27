"""Policy rollout and metrics on daily equity."""

import numpy as np
import pandas as pd
import torch

import config as C
from data import bar_returns


@torch.inference_mode()
def rollout(model, split_data, targets, start_positions, use_regime):
    """Run the policy over a split, one rollout per (target, start position) pair.
    The return-to-go fed to the model is held at the constant target. In
    training it is a rolling 24h sum that moves from step to step, so this is
    a train/eval mismatch (see README). Returns positions (B, n-1)."""
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(split_data["x"], device=device)
    reg = torch.as_tensor(split_data["regime"], device=device).long()
    B, n, F = len(targets), len(x) - 1, x.shape[1]
    states = torch.zeros(B, n, F + 1, device=device)
    states[:, :, :F] = x[:n]
    rtg = torch.as_tensor(targets, dtype=torch.float32, device=device)[:, None].expand(B, n)
    actions = torch.ones(B, n, dtype=torch.long, device=device)
    prev = torch.as_tensor(start_positions, dtype=torch.float32, device=device)
    for t in range(n):
        states[:, t, F] = prev
        lo = max(0, t - C.CONTEXT + 1)
        r = reg[lo : t + 1].expand(B, -1) if use_regime else None
        logits = model(rtg[:, lo : t + 1], states[:, lo : t + 1], actions[:, lo : t + 1], r)
        actions[:, t] = logits[:, -1].argmax(-1)
        prev = actions[:, t].float() - 1
    return actions.cpu().numpy() - 1


def daily_returns(positions, split_data, start_pos=0, cost=None):
    """Compound hourly returns into calendar-day returns (UTC)."""
    r = bar_returns(positions, split_data["close"], start_pos, cost)
    days = split_data["time"][1:].floor("D")
    return pd.Series(1 + r, index=days).groupby(level=0).prod() - 1


def sharpe(d):
    sd = d.std()
    return float(d.mean() / sd * np.sqrt(365)) if sd > 0 else None


def metrics(positions, split_data, start_pos=0):
    positions = np.asarray(positions)
    d = daily_returns(positions, split_data, start_pos)
    bh = daily_returns(np.ones(len(positions)), split_data, 0)
    years = len(positions) / (C.BARS_PER_DAY * 365)
    equity = (1 + d).cumprod()
    changes = np.abs(np.diff(np.concatenate([[start_pos], positions])))
    sd = d.std()
    out = {
        "sharpe": sharpe(d),
        "sharpe_gross": sharpe(daily_returns(positions, split_data, start_pos, cost=0.0)),
        "ann_return": float(equity.iloc[-1] ** (365 / len(d)) - 1),
        "max_drawdown": float((equity / equity.cummax().clip(lower=1) - 1).min()),
        "turnover_per_year": float(changes.sum() / years),
        "changes_per_year": float((changes > 0).sum() / years),
        "pct_long": float((positions == 1).mean() * 100),
        "pct_short": float((positions == -1).mean() * 100),
        "pct_flat": float((positions == 0).mean() * 100),
        "corr_bh": float(np.corrcoef(d, bh)[0, 1]) if sd > 0 else None,
    }
    out["degenerate_reasons"] = degenerate_reasons(out)
    return out


def degenerate_reasons(m):
    reasons = []
    if max(m["pct_long"], m["pct_short"], m["pct_flat"]) >= C.DEGENERATE_MAX_SHARE * 100:
        reasons.append("one position >= 95% of the time")
    if m["changes_per_year"] < C.DEGENERATE_MIN_CHANGES_PER_YEAR:
        reasons.append("fewer than 12 position changes per year")
    if m["corr_bh"] is not None and m["corr_bh"] >= C.DEGENERATE_MAX_CORR_BH:
        reasons.append("daily correlation with buy-and-hold >= 0.95")
    return reasons


def baselines(split_data):
    """Rule-based policies: (metrics, daily returns) each. Momentum goes long or
    short with the sign of the trailing return, rebalanced hourly or daily; it
    is flat until it has enough history inside the split."""
    close = split_data["close"]
    n = len(close) - 1
    policies = {"buy_and_hold": np.ones(n, dtype=int), "flat": np.zeros(n, dtype=int)}
    for k in C.MOMENTUM_WINDOWS:
        pos = np.zeros(n, dtype=int)
        pos[k:] = np.sign(close[k:n] / close[: n - k] - 1).astype(int)
        policies[f"momentum_{k}h"] = pos
        policies[f"momentum_{k}h_daily"] = daily_execution(pos, split_data)
    return {
        name: (metrics(p, split_data), daily_returns(p, split_data).to_numpy())
        for name, p in policies.items()
    }


def daily_execution(pos, split_data):
    """The same signal, but only acted on at the first bar of each UTC day."""
    n = len(pos)
    daily = pd.Series(np.where(split_data["time"][:n].hour == 0, pos, np.nan)).ffill()
    return daily.fillna(0).to_numpy().astype(int)


def forward_log_return(close, horizon):
    """log(close[t + horizon] / close[t]) for every t with a full horizon."""
    return np.log(close[horizon:] / close[:-horizon])


def fitted_baselines(data):
    """Simple models fitted on train, tuned on validation, tested once, to show
    what the same inputs give without a Decision Transformer.

    Ridge: linear regression of the forward ORACLE_HORIZON-hour log return on
    the scaled state features. Long or short with the sign of the prediction,
    flat when |prediction| is below a threshold. The threshold (a quantile of
    |prediction| on train) is picked by validation Sharpe, with degenerate
    policies ranked last as for the models. Hourly and daily execution.

    Regime rule: on train, the mean next-hour return in each regime label;
    long in regimes where it is positive, short where negative. No tuning.

    Returns name -> {"val": (metrics, daily), "test": (metrics, daily), "fit": ...}."""
    h = C.ORACLE_HORIZON
    tr = data["train"]
    X = np.column_stack([tr["x"][:-h], np.ones(len(tr["x"]) - h)])
    y = forward_log_return(tr["close"], h)
    penalty = C.RIDGE_PENALTY * np.eye(X.shape[1])
    penalty[-1, -1] = 0  # no penalty on the intercept
    w = np.linalg.solve(X.T @ X + penalty, X.T @ y)

    def predict(split):
        return np.column_stack([split["x"], np.ones(len(split["x"]))])[:-1] @ w

    train_abs = np.abs(predict(tr))
    out = {}
    for execution in ("hourly", "daily"):
        candidates = []
        for q in C.RIDGE_THRESHOLD_QUANTILES:
            thr = float(np.quantile(train_abs, q))

            def policy(split, thr=thr):
                p = predict(split)
                pos = np.where(np.abs(p) > thr, np.sign(p), 0).astype(int)
                return daily_execution(pos, split) if execution == "daily" else pos

            m = metrics(policy(data["val"]), data["val"])
            key = (not m["degenerate_reasons"], m["sharpe"] if m["sharpe"] is not None else -np.inf)
            candidates.append((key, q, thr, policy))
        key, q, thr, policy = max(candidates, key=lambda c: c[0])
        out[f"ridge_{execution}"] = {
            **{k: _result(policy(data[k]), data[k]) for k in ("val", "test")},
            "fit": {
                "weights": w.tolist(),
                "threshold_quantile": q,
                "threshold": thr,
                "val_degenerate": not key[0],
            },
        }

    r1 = tr["close"][1:] / tr["close"][:-1] - 1
    mean = np.array(
        [
            r1[tr["regime"][:-1] == g].mean() if (tr["regime"][:-1] == g).any() else 0.0
            for g in range(C.N_REGIMES)
        ]
    )
    side = np.sign(mean).astype(int)
    out["regime_rule"] = {
        **{k: _result(side[data[k]["regime"][:-1]], data[k]) for k in ("val", "test")},
        "fit": {"position_by_regime": side.tolist(), "train_mean_hourly_return": mean.tolist()},
    }
    return out


def _result(pos, split):
    return metrics(pos, split), daily_returns(pos, split).to_numpy()
