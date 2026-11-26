"""Helpers, constants and plots shared by several test files."""
import os

import Metrics
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from BacktestEngine import BacktestEngine
from DataLoaders.KrakenHistoryLoader import KrakenHistoryLoader
from DataLoaders.KrakenLoader import KrakenLoader
from PerformanceAnalyzer import PerformanceAnalyzer


REAL_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "XOM", "JNJ", "PG", "V", "UNH"]


# Crypto pairs on Kraken (XDG is Dogecoin). Kraken's API only serves the
# last 720 candles, so "1d" and "1h" use the most recent ones, dated from
# today: ~2 years of daily bars, ~29 days of hourly bars. "1h-history" reads
# a year of hourly bars from Kraken's downloadable archive instead
# (KrakenHistoryLoader, which ends with the last full quarter). Crypto
# trades every day, around the clock: 30-day months, 365-day years.
CRYPTO_PAIRS = [
    "XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "ADAUSD", "XDGUSD", "LTCUSD", "BCHUSD", "LINKUSD", "XLMUSD",
    "ETCUSD", "ATOMUSD", "AVAXUSD", "DOTUSD", "TRXUSD", "UNIUSD", "AAVEUSD", "NEARUSD", "FILUSD", "XMRUSD",
    "ALGOUSD", "SUIUSD", "APTUSD",
]


# Per interval: days of data, bars a day, and the strategies' settings in
# bars. Momentum/reversal: name -> (bars per unit, skipped units, lookback
# units); pairs: formation and refit bars.
CRYPTO_INTERVALS = {
    "1d": {
        "days": 715, "barsPerDay": 1, "momentumWarmup": 215,
        "momentum": {"1w": (7, 0, 1), "1m": (30, 0, 1), "3m": (30, 0, 3), "6-1m": (30, 1, 6)},
        "reversal": {"1w": (7, 0, 1), "1m": (30, 0, 1)},
        "formation": 180, "refit": 30,
    },
    "1h": {
        "days": 29, "barsPerDay": 24, "momentumWarmup": 200,
        "momentum": {"6h": (6, 0, 1), "1d": (24, 0, 1), "3d": (24, 0, 3), "1w-1d": (24, 1, 7)},
        "reversal": {"6h": (6, 0, 1), "1d": (24, 0, 1)},
        "formation": 168, "refit": 24,
    },
}


CRYPTO_INTERVALS["1h-history"] = {**CRYPTO_INTERVALS["1h"], "interval": "1h", "history": ("2025-10-01", "2026-10-01")}


# Kraken's taker fee for small accounts, and a retail-sized book: most of
# these pairs trade a few $M a day on Kraken
CRYPTO_ENGINE = {"transactionCostRate": 0.0026, "portfolioValue": 100_000}


PLOT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plots")


def plotDir() -> str:
    """Folder of the running test's charts: plots/<strategy>/, named after its
    test file (tests/test_pair_trading.py -> plots/pair_trading/). Created if
    missing. Outside pytest, plots/ itself."""
    current = os.environ.get("PYTEST_CURRENT_TEST", "")
    module = os.path.basename(current.split("::")[0])
    folder = os.path.join(PLOT_ROOT, module[len("test_"):-len(".py")]) if module.startswith("test_") else PLOT_ROOT
    os.makedirs(folder, exist_ok=True)
    return folder


class InMemoryDataSource:
    """Feeds BacktestEngine a growing window of price history, one date at a time."""

    def __init__(self, prices: pd.DataFrame):
        self.prices = prices

    def iterate(self, start_date, end_date):
        mask = (self.prices.index >= start_date) & (self.prices.index <= end_date)
        for i in np.where(mask)[0]:
            yield self.prices.index[i], self.prices.iloc[: i + 1]


def _interval_search(bars30m: pd.DataFrame, start, makeStrategy, label, filename):
    # Backtests makeStrategy(barsPerDay) on bars of 30m, 1h, 2h, 4h and 1d
    # from `start` to the end of the data, and picks the bar size with the
    # best Sharpe ratio. Every interval is built from the same 30m bars
    # (regular hours, 13 a day), so they cover the same prices; a bar of
    # k*30m groups k consecutive 30m bars of a day, starting at the open.
    # Bar returns are compounded into daily returns before scoring, so
    # Sharpe and volatility are annualized the same way for every interval.
    # The choice is in-sample, like test_meanReversion_window_search.
    intervals = {"30m": 1, "1h": 2, "2h": 4, "4h": 8, "1d": 13}  # 30m bars per bar
    results, metrics = {}, {}
    for name, k in intervals.items():
        ohlcv = _group_bars(bars30m, k)
        barsPerDay = -(-13 // k)
        engine = BacktestEngine(makeStrategy(barsPerDay), InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
        barReturns = engine.run(start, ohlcv.index[-1])

        assert barReturns.index[0].normalize() == start
        assert all(c >= 0 for c in engine.costs)
        assert (engine.positions.abs().sum(axis=1) <= 1.0 + 1e-9).all()

        daily = (1 + barReturns).groupby(barReturns.index.normalize()).prod() - 1
        endOfDayPositions = engine.positions.groupby(engine.positions.index.normalize()).last()
        results[name] = daily
        metrics[name] = PerformanceAnalyzer().metrics(daily, endOfDayPositions)["value"]
        # turnover counts every rebalance, intraday ones included
        metrics[name]["annualizedTurnover"] = Metrics.annualizedTurnover(engine.positions.values, 252 * barsPerDay)
        metrics[name]["annualizedCost"] = engine.costs.sum() / len(daily) * 252

    step_dates = results["1d"].index
    for name, daily in results.items():
        assert daily.index.equals(step_dates), name

    metrics = pd.DataFrame(metrics)  # rows: metric, columns: interval
    best = metrics.loc["sharpeRatio"].idxmax()
    print(f"\n{metrics.to_string()}\nbest interval (Sharpe): {best}")

    _plot_window_search(
        step_dates, results, metrics, best,
        f"{label} by bar interval on {len(REAL_TICKERS)} large-caps, IBKR (best by Sharpe: {best})",
        filename, legendPrefix="interval=", xlabel="Bar interval (rebalancing frequency)",
    )
    return metrics


def _group_bars(ohlcv: pd.DataFrame, k: int) -> pd.DataFrame:
    """OHLCV bars of k consecutive bars of the same day, starting at the
    open: the last bar of a day may be shorter. Indexed by the timestamp of
    the last bar in each group, i.e. when the grouped bar is complete."""
    day = ohlcv.index.normalize()
    group = pd.Series(ohlcv.groupby(day).cumcount().values // k, index=ohlcv.index)
    keys = [day, group.values]
    grouped = {}
    for ticker in ohlcv.columns.get_level_values(0).unique():
        bars = ohlcv[ticker].groupby(keys)
        grouped[ticker] = pd.DataFrame({
            "Open": bars["Open"].first(), "High": bars["High"].max(), "Low": bars["Low"].min(),
            "Close": bars["Close"].last(), "Volume": bars["Volume"].sum(),
        })
    result = pd.concat(grouped, axis=1)
    result.index = pd.Series(ohlcv.index, index=ohlcv.index).groupby(keys).last().values
    return result


def _kraken_prices(key: str, warmupBars: int):
    """Kraken OHLCV of CRYPTO_PAIRS for CRYPTO_INTERVALS[key] (the API's last
    `days` up to yesterday, or the archive's `history` period), and the first
    traded bar, `warmupBars` in. Pairs missing a bar (an hour without trades,
    from the API), or trading under $0.5M a day (median, over the warmup
    only: no look-ahead), are left out."""
    settings = CRYPTO_INTERVALS[key]
    interval = settings.get("interval", key)
    if "history" in settings:
        ohlcv = KrakenHistoryLoader().getOHLCV(*settings["history"], CRYPTO_PAIRS, interval)
    else:
        today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
        start = (today - pd.Timedelta(days=settings["days"])).strftime("%Y-%m-%d")
        ohlcv = KrakenLoader().getOHLCV(start, today.strftime("%Y-%m-%d"), CRYPTO_PAIRS, interval)
    close = ohlcv.xs("Close", axis=1, level=1)
    volume = ohlcv.xs("Volume", axis=1, level=1)  # in coins on Kraken
    first = close.index[warmupBars]
    dollarVolume = (close * volume)[close.index < first]
    dailyDollarVolume = dollarVolume.groupby(dollarVolume.index.normalize()).sum(min_count=1).median()
    universe = [p for p in CRYPTO_PAIRS if close[p].notna().all() and dailyDollarVolume[p] > 5e5]
    print(f"\nuniverse: {len(universe)} of {len(CRYPTO_PAIRS)} pairs, {key} bars from {close.index[0]}, "
          f"traded from {first}")
    assert len(universe) > 10
    return ohlcv[universe], first


def _rebalancing_search(ohlcv, start, candidates, settings, periodsPerYear, title, filename, **engineKwargs):
    # Backtests every strategy of `candidates` (name -> a function making a
    # fresh one) with each trading rule of `settings` (label -> engine
    # settings, e.g. {"rebalanceEvery": 5} or {"rebalanceBand": 0.01}), from
    # `start`. Prints and plots the metrics, with the return before costs
    # (`annualizedGrossMean`), and returns them.
    results, metrics = {}, {}
    for name, makeStrategy in candidates.items():
        for label, rule in settings.items():
            engine = BacktestEngine(makeStrategy(), InMemoryDataSource(ohlcv), periodsPerYear=periodsPerYear,
                                    **rule, **engineKwargs)
            every = rule.get("rebalanceEvery", 1)
            key = f"{name}, {label}"
            results[key] = engine.run(start, ohlcv.index[-1])
            m = engine.metrics["value"]
            m["annualizedCost"] = engine.costs.sum() / len(engine.costs) * periodsPerYear
            m["annualizedGrossMean"] = m["annualizedMean"] + m["annualizedCost"]
            metrics[key] = m
            assert all(c >= 0 for c in engine.costs)
            # trades only on the rebalancing bars
            traded = np.where(engine.costs > 0)[0]
            assert (traded % every == 0).all()

    metrics = pd.DataFrame(metrics)
    best = metrics.loc["sharpeRatio"].idxmax()
    rows = ["totalReturn", "sharpeRatio", "annualizedGrossMean", "annualizedCost", "annualizedMean",
            "annualizedTurnover", "maxDrawdown"]
    print(f"\n{metrics.loc[rows].T.to_string(float_format=lambda x: f'{x:.3f}')}\nbest (Sharpe): {best}")
    first = next(iter(results.values()))
    _plot_window_search(first.index, results, metrics.loc[rows], best, f"{title} (best by Sharpe: {best})",
                        filename, legendPrefix="", xlabel="Strategy, rebalancing frequency")
    return metrics


def _liquid_universe(ohlcv: pd.DataFrame, before) -> pd.DataFrame:
    """Tickers with a price on every bar and a median dollar volume over
    $5M a day before `before` (only data before it, no look-ahead)."""
    close = ohlcv.xs("Close", axis=1, level=1)
    volume = ohlcv.xs("Volume", axis=1, level=1)
    dollarVolume = (close * volume)[close.index < pd.Timestamp(before)]
    dailyDollarVolume = dollarVolume.groupby(dollarVolume.index.normalize()).sum(min_count=1).median()
    universe = [t for t in close.columns if close[t].notna().all() and dailyDollarVolume[t] > 5e6]
    print(f"\nuniverse: {len(universe)} of {len(close.columns)} tickers")
    assert len(universe) > 350
    return ohlcv[universe]


def _plot_backtest(dates, results, costs,metrics:pd.DataFrame, title, filename, events: dict = None):
    # events: optional {date: label}, drawn as dashed vertical lines
    results = pd.Series(results, index=dates)
    costs = pd.Series(costs, index=dates)
    cumulative = (1 + results).cumprod()

    fig, (ax_cum, ax_ret, ax_cost) = plt.subplots(
        3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]}
    )

    ax_cum.plot(cumulative.index, cumulative.values, color="tab:blue")
    ax_cum.set_title(title)
    for date, label in (events or {}).items():
        ax_cum.axvline(date, color="gray", linestyle="--", linewidth=0.8)
        ax_cum.annotate(label, xy=(date, 0.02), xycoords=("data", "axes fraction"),
                        rotation=90, fontsize=7, color="gray", ha="right", va="bottom")
    ax_cum.set_ylabel("Growth of $1")
    ax_cum.text(
        0.01, 0.98,
        "\n".join(f"{k}: {v:.4f}" for k, v in metrics["value"].items()),
        transform=ax_cum.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax_ret.bar(results.index, results.values, color="tab:green", width=1.0)
    ax_ret.set_ylabel("Step result")

    ax_cost.bar(costs.index, costs.values, color="tab:red", width=1.0)
    ax_cost.set_ylabel("Step cost")
    ax_cost.set_xlabel("Date")

    fig.tight_layout()
    out_path = os.path.join(plotDir(), filename)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    assert os.path.exists(out_path)


def _plot_window_search(dates, results: dict, metrics: pd.DataFrame, best, title, filename,
                        legendPrefix="window=", xlabel="OU calibration window (days)", logScale=False):
    # Top: growth of $1 for every window. Below: one bar chart per metric,
    # windows on the x axis, the best window highlighted.
    n_cols = 4
    n_rows = -(-len(metrics.index) // n_cols)
    fig = plt.figure(figsize=(16, 4 + 3.0 * n_rows))
    grid = fig.add_gridspec(n_rows + 1, n_cols, height_ratios=[2.2] + [1] * n_rows)

    ax_cum = fig.add_subplot(grid[0, :])
    for window, result in results.items():
        cumulative = (1 + pd.Series(result, index=dates)).cumprod()
        ax_cum.plot(cumulative.index, cumulative.values,
                    linewidth=2.5 if window == best else 1.2, label=f"{legendPrefix}{window}")
    ax_cum.set_title(title)
    ax_cum.set_ylabel("Growth of $1" + (" (log scale)" if logScale else ""))
    if logScale:
        ax_cum.set_yscale("log")
    ax_cum.legend(loc="upper left", fontsize=9)

    labels = [str(w) for w in metrics.columns]
    longLabels = max(len(l) for l in labels) > 8
    colors = ["tab:orange" if w == best else "tab:blue" for w in metrics.columns]
    for i, name in enumerate(metrics.index):
        ax = fig.add_subplot(grid[1 + i // n_cols, i % n_cols])
        ax.bar(labels, metrics.loc[name].values, color=colors)
        ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=8)
        if longLabels:  # tilted so long names do not overlap
            ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=7)
        ax.axhline(0, color="black", linewidth=0.6)
    fig.supxlabel(xlabel)

    fig.tight_layout()
    out_path = os.path.join(plotDir(), filename)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    assert os.path.exists(out_path)
