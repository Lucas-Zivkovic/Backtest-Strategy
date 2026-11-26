"""Momentum: interval search on IBKR bars, and a parameter grid on the S&P 500
in and out of sample."""
import os

import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from PerformanceAnalyzer import PerformanceAnalyzer
from Strategies.CrossSectionalMomentumStrategy import CrossSectionalMomentumStrategy

from tests.common import REAL_TICKERS, InMemoryDataSource, _interval_search, _liquid_universe, plotDir


@pytest.mark.realdata
def test_momentum_interval_search_ibkr():
    # Cross-sectional 12-1 momentum on IBKR bars of several sizes, best bar
    # size by Sharpe (see _interval_search). The lookback is the same 12-1
    # months for every interval (21 trading days a month, times the bars per
    # day); only how often the book is rebalanced changes.
    bars30m = IBKRLoader().getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "30m").dropna()
    days = bars30m.index.normalize().unique()
    _interval_search(
        bars30m, days[280],  # 12-1 signal needs 273 trading days of history
        lambda barsPerDay: CrossSectionalMomentumStrategy(
            skipMonths=1, lookbackMonth=12, tradingDayPerMonth=21 * barsPerDay),
        "12-1 momentum", "momentum_intervalSearch_ibkr.png",
    )


# Daily cross-sectional momentum on the S&P 500: parameter grid, in and out
# of sample. Lookback (months of 21 days) x skip (days), one matrix per
# rebalancing frequency. The universe is today's constituents with a price
# on every day since 2010 (survivorship bias: the same in both halves).
GRID_LOOKBACK_MONTHS = [1, 2, 3, 4, 6, 9, 12, 15, 18, 24]
GRID_SKIP_DAYS = [0, 5, 10, 21, 42, 63]
GRID_REBALANCE = {"daily": 1, "weekly": 5, "monthly": 21}
IN_SAMPLE = ("2013-01-01", "2019-01-01")
OUT_OF_SAMPLE = ("2019-01-01", "2025-01-01")


def _momentum_grid_returns(ohlcv, start, lookbackDays, skipDays, every, percentage=0.1,
                           transactionCostRate=0.0005, spread=0.0005, impactCoef=1, portfolioValue=1_000_000):
    """Net daily returns of BacktestEngine(CrossSectionalMomentumStrategy(...),
    rebalanceEvery=every) from `start`, vectorized: same signal (prices up to
    the day before), same top / bottom picks, same costs (fee, half-spread,
    square-root impact with the engine's expanding sigma and volume)."""
    close = ohlcv.xs("Close", axis=1, level=1)
    volume = ohlcv.xs("Volume", axis=1, level=1)
    returns = close.pct_change()
    score = close.shift(1 + skipDays) / close.shift(1 + skipDays + lookbackDays) - 1
    n = max(1, int(close.shape[1] * percentage))
    long = score.rank(axis=1, method="first", ascending=False) <= n
    short = score.rank(axis=1, method="first", ascending=True) <= n
    weights = (long.astype(float) - short.astype(float)) * (0.5 / n)

    run = close.index >= pd.Timestamp(start)
    weights = weights[run]
    step = np.arange(len(weights))
    held = weights.where(pd.Series(step % every == 0, index=weights.index), np.nan).ffill()
    trade = (held - held.shift(1).fillna(0.0)).abs()

    sigma = returns.expanding().std().shift(1)[run]
    avgVolume = volume.expanding().mean()[run]
    impact = impactCoef * sigma * np.sqrt(trade * portfolioValue / close[run] / avgVolume)
    cost = trade.sum(axis=1) * (transactionCostRate + spread / 2) + (trade * impact).sum(axis=1)
    return (held * returns[run]).sum(axis=1) - cost, held


def _sp500_daily_ibkr():
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    return _liquid_universe(ohlcv, IN_SAMPLE[0])


@pytest.mark.realdata
def test_momentum_grid_matches_engine_sp500_ibkr():
    # The vectorized grid must give the engine's returns: one cell (6-1m,
    # weekly) over the first months of the in-sample period.
    ohlcv = _sp500_daily_ibkr()
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp(IN_SAMPLE[0]))]
    end = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp("2013-04-01"))]
    strategy = CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=6)
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv.loc[:end]), rebalanceEvery=5)
    expected = engine.run(start, end)
    vectorized, held = _momentum_grid_returns(ohlcv.loc[:end], start, 6 * 21, 21, 5)
    np.testing.assert_allclose(held.values, engine.positions.reindex(columns=held.columns).values, atol=1e-12)
    np.testing.assert_allclose(vectorized.values, expected.values, atol=1e-10)


@pytest.mark.realdata
def test_momentum_parameter_grid_sp500_ibkr():
    # Sharpe of every (lookback, skip, rebalancing) cell, in sample
    # (2013-2018) and out of sample (2019-2024). The book runs continuously
    # from 2013; the returns are only split by date. A real effect shows a
    # broad region of good cells in both halves, not one isolated peak.
    ohlcv = _sp500_daily_ibkr()
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp(IN_SAMPLE[0]))]
    analyzer = PerformanceAnalyzer()
    rows = []
    for rebalance, every in GRID_REBALANCE.items():
        for months in GRID_LOOKBACK_MONTHS:
            for skip in GRID_SKIP_DAYS:
                net, held = _momentum_grid_returns(ohlcv, start, months * 21, skip, every)
                assert (held.abs().sum(axis=1) <= 1 + 1e-9).all()
                for period, (a, b) in {"in": IN_SAMPLE, "out": OUT_OF_SAMPLE}.items():
                    part = (net.index >= a) & (net.index < b)
                    m = analyzer.metrics(net[part], held[part])["value"]
                    rows.append({"rebalance": rebalance, "lookbackMonths": months, "skipDays": skip,
                                 "period": period, "sharpe": m["sharpeRatio"],
                                 "annualizedMean": m["annualizedMean"], "maxDrawdown": m["maxDrawdown"],
                                 "annualizedTurnover": m["annualizedTurnover"]})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(plotDir(), "momentum_parameterGrid_sp500_ibkr.csv"), index=False)

    sharpe = grid.pivot_table(index=["rebalance", "lookbackMonths", "skipDays"], columns="period", values="sharpe")
    best = sharpe["in"].idxmax()
    print(f"\n{grid.pivot_table(index=['rebalance', 'lookbackMonths'], columns=['period', 'skipDays'], values='sharpe').round(2).to_string()}")
    print(f"\nbest in sample: {best}, Sharpe in {sharpe.loc[best, 'in']:.2f}, out {sharpe.loc[best, 'out']:.2f}")
    print(f"rank correlation in vs out over all cells: {sharpe['in'].corr(sharpe['out'], method='spearman'):.2f}")
    for rebalance in GRID_REBALANCE:
        s = sharpe.loc[rebalance]
        print(f"{rebalance}: share of cells with Sharpe > 0, in {(s['in'] > 0).mean():.0%}, out {(s['out'] > 0).mean():.0%}; "
              f"best in {s['in'].idxmax()} -> neighbours' mean Sharpe in {_neighbours(s['in'], s['in'].idxmax()):.2f}, "
              f"out {_neighbours(s['out'], s['in'].idxmax()):.2f}")

    _plot_grid(sharpe, best)
    assert grid["sharpe"].notna().all()


def _neighbours(values: pd.Series, cell) -> float:
    """Mean of the cells next to `cell` (one step in lookback and/or skip)."""
    i, j = GRID_LOOKBACK_MONTHS.index(cell[0]), GRID_SKIP_DAYS.index(cell[1])
    around = [(GRID_LOOKBACK_MONTHS[a], GRID_SKIP_DAYS[b])
              for a in range(i - 1, i + 2) for b in range(j - 1, j + 2)
              if (a, b) != (i, j) and 0 <= a < len(GRID_LOOKBACK_MONTHS) and 0 <= b < len(GRID_SKIP_DAYS)]
    return float(values.loc[around].mean())


def _plot_grid(sharpe: pd.DataFrame, best):
    # one heatmap per (period, rebalancing): Sharpe on a diverging scale
    # centred on 0, the best in-sample cell outlined in every panel
    from matplotlib.colors import TwoSlopeNorm
    limit = float(np.nanmax(np.abs(sharpe.values)))
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    fig, axes = plt.subplots(2, len(GRID_REBALANCE), figsize=(5.2 * len(GRID_REBALANCE), 10), sharey=True)
    titles = {"in": f"in sample {IN_SAMPLE[0][:4]}-{int(IN_SAMPLE[1][:4]) - 1}",
              "out": f"out of sample {OUT_OF_SAMPLE[0][:4]}-{int(OUT_OF_SAMPLE[1][:4]) - 1}"}
    for r, period in enumerate(["in", "out"]):
        for c, rebalance in enumerate(GRID_REBALANCE):
            ax = axes[r, c]
            matrix = sharpe.loc[rebalance, period].unstack("skipDays").reindex(
                index=GRID_LOOKBACK_MONTHS, columns=GRID_SKIP_DAYS)
            image = ax.imshow(matrix.values, cmap="RdBu", norm=norm, aspect="auto")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    value = matrix.values[i, j]
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(value) > 0.6 * limit else "#222222")
            if best[0] == rebalance:
                i, j = GRID_LOOKBACK_MONTHS.index(best[1]), GRID_SKIP_DAYS.index(best[2])
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=2))
            ax.set_xticks(range(len(GRID_SKIP_DAYS)), GRID_SKIP_DAYS)
            ax.set_yticks(range(len(GRID_LOOKBACK_MONTHS)), GRID_LOOKBACK_MONTHS)
            ax.set_title(f"{titles[period]}, rebalanced {rebalance}", fontsize=10)
            if c == 0:
                ax.set_ylabel("Lookback (months of 21 days)")
            if r == 1:
                ax.set_xlabel("Skip (days)")
    fig.colorbar(image, ax=axes, shrink=0.6, label="Sharpe ratio (net of costs)")
    fig.suptitle("Cross-sectional momentum, S&P 500 IBKR daily, long top 10% / short bottom 10%: "
                 "Sharpe by lookback x skip (outlined: best in sample)")
    out = os.path.join(plotDir(), "momentum_parameterGrid_sp500_ibkr.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    assert os.path.exists(out)
