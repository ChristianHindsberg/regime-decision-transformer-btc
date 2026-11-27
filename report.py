"""Results tables: baselines and finished runs, bootstrap intervals, and the
dataset facts quoted in the README."""

import glob
import json
import os

import numpy as np

import config as C
from backtest import baselines, daily_returns, fitted_baselines, sharpe
from data import FEATURES, load_bars, make_trajectories, prepare
from train import config_hash


def bootstrap_sharpe(returns, n=None, block=None):
    """Circular block bootstrap over test days. returns: name -> (runs, days).
    The same resampled days are used for every policy, so differences are
    paired. Gives name -> (n,) samples of the mean Sharpe over runs."""
    n = n or C.BOOTSTRAP_SAMPLES
    block = block or C.BOOTSTRAP_BLOCK_DAYS
    rng = np.random.default_rng(0)
    days = next(iter(returns.values())).shape[1]
    starts = rng.integers(days, size=(n, -(-days // block)))
    idx = ((starts[:, :, None] + np.arange(block)) % days).reshape(n, -1)[:, :days]
    out = {}
    for name, r in returns.items():
        x = r[:, idx]  # (runs, n, days)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(365)
        out[name] = np.nanmean(np.where(np.isfinite(s), s, np.nan), axis=0)
    return out


NAMES = {
    "buy_and_hold": "Buy-and-hold",
    "flat": "Flat",
    "momentum_24h": "Momentum 24h, hourly",
    "momentum_24h_daily": "Momentum 24h, daily",
    "momentum_168h": "Momentum 168h, hourly",
    "momentum_168h_daily": "Momentum 168h, daily",
    "ridge_hourly": "Ridge 24h, hourly",
    "ridge_daily": "Ridge 24h, daily",
    "regime_rule": "Regime rule",
    "dt": "DT, no regime",
    "dt_random": "DT, shifted regime",
    "rcdt": "RC-DT",
    "dt_no_actions": "DT, no past actions",
    "dt_random_no_actions": "DT, shifted regime, no past actions",
    "rcdt_no_actions": "RC-DT, no past actions",
}
METRICS = [
    "sharpe",
    "sharpe_gross",
    "ann_return",
    "max_drawdown",
    "turnover_per_year",
    "changes_per_year",
    "pct_long",
    "pct_short",
    "pct_flat",
    "corr_bh",
]


def summarise(rows):
    """Mean and std over runs for each metric."""
    out = {}
    for k in METRICS:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] if v else None
    out["degenerate"] = sum(bool(r["degenerate_reasons"]) for r in rows)
    return out


def fmt(x, scale=1, digits=2):
    if x is None:
        return "n/a"
    if x[1] == 0:
        return f"{x[0] * scale:.{digits}f}"
    return f"{x[0] * scale:.{digits}f} ± {x[1] * scale:.{digits}f}"


def markdown(table, title):
    cols = [
        "Policy",
        "Seeds",
        "Sharpe",
        "90% CI",
        "Sharpe before costs",
        "Ann. return %",
        "Max DD %",
        "Turnover/yr",
        "Changes/yr",
        "Long/short/flat %",
        "Corr. B&H",
        "Degenerate",
        "No valid val. policy",
    ]
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, t in table.items():
        lsf = "/".join(f"{t[k][0]:.0f}" for k in ("pct_long", "pct_short", "pct_flat"))
        ci = f"{t['ci'][0]:.2f} to {t['ci'][1]:.2f}" if t.get("ci") else "-"
        cells = [
            name,
            t["seeds"],
            fmt(t["sharpe"]),
            ci,
            fmt(t["sharpe_gross"]),
            fmt(t["ann_return"], 100, 1),
            fmt(t["max_drawdown"], 100, 1),
            fmt(t["turnover_per_year"], digits=1),
            fmt(t["changes_per_year"], digits=1),
            lsf,
            fmt(t["corr_bh"]),
            f"{t['degenerate']}/{t['n']}",
            t.get("no_valid", "-"),
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines) + "\n"


def dataset_stats(data):
    """Training-split facts quoted in the README: how often each behaviour
    policy repeats its previous position, how well each feature predicts the
    next 24h return, and how the regime label relates to the features."""
    policies = {}
    for t in make_trajectories(data["train"], seed=0):
        a = t["action"]
        policies.setdefault(t["policy"], []).append(float((a[1:] == a[:-1]).mean()))
    out = {"repeat_previous_position": {k: float(np.mean(v)) for k, v in policies.items()}}
    h = C.ORACLE_HORIZON
    for split in ("train", "val"):
        d = data[split]
        fwd = np.log(d["close"][h:] / d["close"][:-h])
        out[f"corr_feature_fwd24h_{split}"] = {
            f: float(np.corrcoef(d["x"][:-h, i], fwd)[0, 1]) for i, f in enumerate(FEATURES)
        }
    d = data["train"]
    out["corr_regime_bits_features_train"] = {
        bit: {f: float(np.corrcoef(v, d["x"][:, i])[0, 1]) for i, f in enumerate(FEATURES)}
        for bit, v in (("high_vol", d["regime"] >= 2), ("uptrend", d["regime"] % 2 == 1))
    }
    return out


def load_runs():
    """Finished runs per arm. Runs made with a different config are skipped so
    the table never mixes settings; legacy runs without a hash are kept."""
    runs, skipped, legacy = {}, [], 0
    current = config_hash()
    for arm in C.ARMS:
        for path in sorted(glob.glob(f"{C.RESULTS_DIR}/runs/{arm}_seed*.json")):
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            h = r.get("config_hash")
            if h is not None and h != current:
                skipped.append(os.path.basename(path))
                continue
            legacy += h is None
            runs.setdefault(arm, []).append(r)
    if skipped:
        print(f"warning: skipped {len(skipped)} runs made with a different config: {skipped}")
    if legacy:
        print(f"note: {legacy} runs have no config hash (made before provenance tracking)")
    return runs


def test_positions(run, n):
    """Rebuild a run's test positions from its stored position changes."""
    pos = np.zeros(n, dtype=int)
    for i, p in run["test"]["position_changes"]:
        pos[i:] = p
    return pos


def arm_row(rs, metric_rows):
    return {**summarise(metric_rows), "n": len(rs), "seeds": ",".join(str(r["seed"]) for r in rs)}


def test_table(data, runs, fitted):
    """Test metrics, bootstrap intervals and paired Sharpe differences. Before-cost
    Sharpe for the models is recomputed from the stored test positions."""
    split = data["test"]
    n = len(split["close"]) - 1
    base = {**baselines(split), **{k: v["test"] for k, v in fitted.items()}}
    table = {NAMES[k]: {**summarise([m]), "seeds": "-", "n": 1} for k, (m, _) in base.items()}
    returns = {NAMES[k]: np.array([d]) for k, (m, d) in base.items() if k != "flat"}
    for arm, rs in runs.items():
        rows = []
        for r in rs:
            gross = daily_returns(test_positions(r, n), split, cost=0.0)
            rows.append({**r["test"], "sharpe_gross": sharpe(gross)})
            if not C.ARMS[arm]["see_actions"]:
                returns.setdefault(NAMES[arm] + ", before costs", []).append(gross.to_numpy())
        table[NAMES[arm]] = {**arm_row(rs, rows), "no_valid": no_valid(rs)}
        returns[NAMES[arm]] = np.array([r["test"]["daily_returns"] for r in rs])
        valid = [(r, row) for r, row in zip(rs, rows) if not r["selected"]["val_degenerate"]]
        if valid and len(valid) < len(rs):
            name = NAMES[arm] + ", valid runs only"
            table[name] = arm_row([r for r, _ in valid], [row for _, row in valid])
            returns[name] = np.array([r["test"]["daily_returns"] for r, _ in valid])
    returns = {k: np.asarray(v) for k, v in returns.items()}
    boot = bootstrap_sharpe(returns)
    for name, smp in boot.items():
        if name in table:
            table[name]["ci"] = [float(np.nanpercentile(smp, 5)), float(np.nanpercentile(smp, 95))]
    pairs = [
        ("RC-DT", "DT, no regime"),
        ("RC-DT", "DT, shifted regime"),
        ("DT, no past actions", "DT, no regime"),
        ("RC-DT, no past actions", "DT, no past actions"),
        ("RC-DT, no past actions", "DT, shifted regime, no past actions"),
        ("RC-DT, no past actions, before costs", "DT, no past actions, before costs"),
        ("RC-DT, no past actions, before costs", "DT, shifted regime, no past actions, before costs"),
    ]
    pairs += [(x, "Buy-and-hold") for x in boot if x.endswith(", before costs")]
    pairs += [
        (x, "Buy-and-hold") for x in table if x in boot and x != "Buy-and-hold" and "valid runs only" not in x
    ]
    diffs = {}
    for x, y in pairs:
        if x in boot and y in boot:
            dlt = boot[x] - boot[y]
            diffs[f"{x} minus {y}"] = {
                "ci": [float(np.nanpercentile(dlt, 5)), float(np.nanpercentile(dlt, 95))],
                "p_leq_0": float(np.nanmean(dlt <= 0)),
            }
    return table, diffs


def no_valid(rs):
    return f"{sum(r['selected']['val_degenerate'] for r in rs)}/{len(rs)}"


def val_table(data, runs, fitted):
    """Validation metrics of the baselines and of each run's selected checkpoint."""
    table = {
        NAMES[k]: {**summarise([m]), "seeds": "-", "n": 1}
        for k, (m, _) in {**baselines(data["val"]), **{k: v["val"] for k, v in fitted.items()}}.items()
    }
    for arm, rs in runs.items():
        table[NAMES[arm]] = {**arm_row(rs, [r["selected"]["val"] for r in rs]), "no_valid": no_valid(rs)}
    return table


def make_table():
    """Write results/table.md, table.json, validation_table.md and dataset.json."""
    data = prepare(load_bars(), "dt", 0)
    with open(f"{C.RESULTS_DIR}/dataset.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(dataset_stats(data), f, indent=1)
    runs = load_runs()
    fitted = fitted_baselines(data)
    test, diffs = test_table(data, runs, fitted)
    val = val_table(data, runs, fitted)
    common = (
        f"Daily equity, Sharpe x sqrt(365), {C.COST * 1e4:.0f} bps per side unless marked "
        "before costs, no funding cost. Mean ± std over the listed seeds. Turnover counts "
        "a long-to-short flip as 2; changes counts it as 1. No valid val. policy: runs where "
        "every validation candidate was degenerate, so selection fell back to the best "
        "degenerate one."
    )
    ci_note = (
        f" 90% CI: circular block bootstrap over test days ({C.BOOTSTRAP_BLOCK_DAYS}-day "
        f"blocks, {C.BOOTSTRAP_SAMPLES} resamples) of the mean Sharpe over seeds. It holds "
        "the trained models fixed, so it covers market-path noise, not seed noise."
    )
    diff_md = [
        "## Paired bootstrap of test Sharpe differences",
        "",
        "| Comparison | 90% CI | Share of resamples <= 0 |",
        "|---|---|---|",
    ]
    diff_md += [
        f"| {k} | {v['ci'][0]:.2f} to {v['ci'][1]:.2f} | {v['p_leq_0']:.2f} |" for k, v in diffs.items()
    ]
    with open(f"{C.RESULTS_DIR}/table.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(
            markdown(test, f"Test {C.TEST_START} to {C.TEST_END}")
            + "\n"
            + "\n".join(diff_md)
            + "\n\n"
            + common
            + ci_note
            + "\n"
        )
    with open(f"{C.RESULTS_DIR}/validation_table.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(
            markdown(val, f"Validation {C.VAL_START} to {C.VAL_END} (selected checkpoint)")
            + "\n"
            + common
            + " Before-cost Sharpe on validation is only stored by runs made after it was added;"
            + " older runs show n/a.\n"
        )
    with open(f"{C.RESULTS_DIR}/table.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "test": test,
                "test_sharpe_differences": diffs,
                "val": val,
                "fitted_baselines": {k: v["fit"] for k, v in fitted.items()},
            },
            f,
            indent=1,
        )
    with open(f"{C.RESULTS_DIR}/table.md", encoding="utf-8") as f:
        print(f.read())
