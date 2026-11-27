"""Test-period equity curves: buy-and-hold against the Decision Transformer arms.

Reads the finished runs in results/runs/ and the price data in data/raw/ (for
buy-and-hold) and writes results/figures/test_equity.png. Each model line is
the mean over its seeds of the equity curve after costs.

    python make_figure.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import config as C
from backtest import daily_returns
from data import load_bars, prepare
from report import NAMES, load_runs

ARMS = ["dt", "dt_random", "rcdt", "dt_no_actions"]
OUT = f"{C.RESULTS_DIR}/figures/test_equity.png"


def main():
    test = prepare(load_bars(), "dt", 0)["test"]
    bh = daily_returns(np.ones(len(test["close"]) - 1, dtype=int), test)
    days = bh.index
    runs = load_runs()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(days, (1 + bh).cumprod(), color="black", lw=2, label="Buy-and-hold")
    for arm in ARMS:
        if arm not in runs:
            continue
        curves = np.array([np.cumprod(1 + np.array(r["test"]["daily_returns"])) for r in runs[arm]])
        ax.plot(days, curves.mean(0), lw=1.3, label=f"{NAMES[arm]} (mean of {len(curves)} seeds)")
    ax.axhline(1, color="grey", lw=0.8, ls=":")
    ax.set_ylabel("Equity (start = 1)")
    ax.set_title(f"BTCUSDT test period {C.TEST_START} to {C.TEST_END}, after {C.COST * 1e4:.0f} bps per side")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
