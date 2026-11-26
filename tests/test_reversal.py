"""Cross-sectional and residual reversal (S&P 500 and Kraken crypto)."""
import io
import zipfile

import DataLoader
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from DataLoaders.KrakenHistoryLoader import KrakenHistoryLoader, _RemoteFile
from Strategies.CrossSectionalMomentumStrategy import CrossSectionalMomentumStrategy
from Strategies.CrossSectionalReversalStrategy import CrossSectionalReversalStrategy
from Strategies.ResidualReversalStrategy import ResidualReversalStrategy
from Strategies.Strategy import Strategy

from tests.common import (
    CRYPTO_ENGINE, CRYPTO_INTERVALS, InMemoryDataSource, _kraken_prices, _liquid_universe, _plot_window_search)


def test_reversal_buysTheLosers_sellsTheWinners():
    # 20 tickers with steady trends, ticker i growing i% a day: the reversal
    # strategy is long the 2 slowest (10%), short the 2 fastest, at +-0.25
    # each, the exact opposite of the momentum strategy.
    dates = pd.bdate_range("2024-01-01", periods=60)
    growth = {f"T{i:02d}": (1 + i / 100) ** np.arange(60) for i in range(20)}
    prices = pd.DataFrame(growth, index=dates)

    reversal = CrossSectionalReversalStrategy(lookbackMonth=1).positions(prices).iloc[-1]
    momentum = CrossSectionalMomentumStrategy(skipMonths=0, lookbackMonth=1).positions(prices).iloc[-1]
    assert list(reversal[reversal > 0].index) == ["T00", "T01"]
    assert list(reversal[reversal < 0].index) == ["T18", "T19"]
    assert np.allclose(reversal[reversal != 0].abs(), 0.25)
    assert np.allclose(reversal, -momentum)


def test_residualReversal_ignoresTheMarketMove():
    # The market falls 1% a day for the last month. Ticker i has beta
    # 0.5 + i/10 and its own drift: the 2 high-beta names fell most, but
    # their residual is 0; T03 and T07 are the ones that did worse than
    # their beta explains, T05 and T09 better. Residual reversal is long
    # T03/T07 and short T05/T09; the raw reversal buys the high betas.
    rng = np.random.default_rng(0)
    n, tickers = 300, [f"T{i:02d}" for i in range(20)]
    market = np.r_[rng.normal(0, 0.01, n - 21), np.full(21, -0.01)]
    drift = pd.Series(0.0, index=tickers)
    drift[["T03", "T07"]] = -0.004
    drift[["T05", "T09"]] = 0.004
    returns = {}
    for i, t in enumerate(tickers):
        own = rng.normal(0, 0.002, n)
        own[-21:] += drift[t]
        returns[t] = (0.5 + i / 10) * market + own
    prices = 100 * (1 + pd.DataFrame(returns, index=pd.bdate_range("2023-01-02", periods=n))).cumprod()

    residual = ResidualReversalStrategy(lookbackDays=21, betaDays=252).positions(prices).iloc[-1]
    assert set(residual[residual > 0].index) == {"T03", "T07"}
    assert set(residual[residual < 0].index) == {"T05", "T09"}
    raw = CrossSectionalReversalStrategy(lookbackMonth=1).positions(prices).iloc[-1]
    assert set(raw[raw > 0].index) == {"T18", "T19"}


@pytest.mark.realdata
def test_residualReversal_lookback_search_sp500_ibkr():
    # Residual reversal on the same S&P 500 universe and period as
    # test_reversal_lookback_search_sp500_ibkr (IBKR daily, 2015-2024,
    # rebalanced every day): long the 10% worst residual returns over the
    # lookback, short the 10% best, betas on the year before. The raw 1m
    # reversal is the reference. `annualizedGrossMean` is the return before
    # trading costs, to tell the signal from what costs take.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    ohlcv = _liquid_universe(ohlcv, "2015-01-01")
    dates = ohlcv.index
    start = dates[np.searchsorted(dates, pd.Timestamp("2015-01-01"))]

    candidates = {
        "residual 1w": ResidualReversalStrategy(lookbackDays=5),
        "residual 1m": ResidualReversalStrategy(lookbackDays=21),
        "residual 3m": ResidualReversalStrategy(lookbackDays=63),
        "raw reversal 1m": CrossSectionalReversalStrategy(lookbackMonth=1),
    }
    results, metrics = {}, {}
    for name, strategy in candidates.items():
        engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
        results[name] = engine.run(start, dates[-1])
        metrics[name] = engine.metrics["value"]
        metrics[name]["annualizedCost"] = engine.costs.sum() / len(engine.costs) * 252
        metrics[name]["annualizedGrossMean"] = metrics[name]["annualizedMean"] + metrics[name]["annualizedCost"]
        assert all(c >= 0 for c in engine.costs)
        last = engine.positions.iloc[-1]
        assert np.isclose(last.sum(), 0) and np.isclose(last.abs().sum(), 1)

    metrics = pd.DataFrame(metrics)
    best = metrics.loc["sharpeRatio"].idxmax()
    print(f"\n{metrics.to_string()}\nbest (Sharpe): {best}")

    _plot_window_search(
        results["raw reversal 1m"].index, results, metrics, best,
        f"Residual reversal on {len(ohlcv.columns.get_level_values(0).unique())} S&P 500 stocks, "
        f"IBKR daily, 2015-2024 (best by Sharpe: {best})",
        "residualReversal_lookbackSearch_sp500_ibkr.png",
        legendPrefix="", xlabel="Strategy (lookback)",
    )


@pytest.mark.realdata
def test_reversal_lookback_search_sp500_ibkr():
    # Cross-sectional reversal on the S&P 500 (IBKR daily prices, the
    # tickers of test_backtestEngine_on_sp500_pairTrading_ibkr's universe):
    # long the 10% worst performers over the lookback, short the 10% best,
    # rebalanced every day, 2015-2024. Several lookbacks, with 12-1 momentum
    # (the opposite bet, on the year) as a reference; the best by Sharpe is
    # picked in-sample, like test_meanReversion_window_search.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    ohlcv = _liquid_universe(ohlcv, "2015-01-01")
    dates = ohlcv.index
    start = dates[np.searchsorted(dates, pd.Timestamp("2015-01-01"))]

    candidates = {
        "reversal 1w": CrossSectionalReversalStrategy(lookbackMonth=1, tradingDayPerMonth=5),
        "reversal 1m": CrossSectionalReversalStrategy(lookbackMonth=1),
        "reversal 3m": CrossSectionalReversalStrategy(lookbackMonth=3),
        "momentum 12-1": CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12),
    }
    results, metrics = {}, {}
    for name, strategy in candidates.items():
        engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
        results[name] = engine.run(start, dates[-1])
        metrics[name] = engine.metrics["value"]
        metrics[name]["annualizedCost"] = engine.costs.sum() / len(engine.costs) * 252
        assert all(c >= 0 for c in engine.costs)
        # dollar neutral: as much long as short, unit gross
        last = engine.positions.iloc[-1]
        assert np.isclose(last.sum(), 0) and np.isclose(last.abs().sum(), 1)

    metrics = pd.DataFrame(metrics)  # rows: metric, columns: strategy
    best = metrics.loc["sharpeRatio"].idxmax()
    print(f"\n{metrics.to_string()}\nbest (Sharpe): {best}")

    _plot_window_search(
        results["momentum 12-1"].index, results, metrics, best,
        f"Cross-sectional reversal on {len(ohlcv.columns.get_level_values(0).unique())} S&P 500 stocks, "
        f"IBKR daily, 2015-2024 (best by Sharpe: {best})",
        "reversal_lookbackSearch_sp500_ibkr.png",
        legendPrefix="", xlabel="Strategy (lookback)",
    )


@pytest.mark.realdata
@pytest.mark.parametrize("interval", list(CRYPTO_INTERVALS))
def test_crypto_momentum_reversal_search_kraken(interval):
    # Cross-sectional momentum and reversal on Kraken crypto pairs,
    # rebalanced every bar: long the top 25% by trailing return, short the
    # bottom 25% (reversal: the other way round). Daily: ~500 days traded
    # after a 215-day warmup (6-1 momentum needs 7 months of 30 days).
    # Hourly: ~20 days traded after a 200-hour warmup (1w-1d needs 8 days).
    # The best by Sharpe is picked in-sample. `annualizedGrossMean` is the
    # return before costs.
    settings = CRYPTO_INTERVALS[interval]
    ohlcv, start = _kraken_prices(interval, settings["momentumWarmup"])
    periodsPerYear = 365 * settings["barsPerDay"]
    candidates = {}
    for name, (unit, skip, lookback) in settings["momentum"].items():
        candidates[f"momentum {name}"] = CrossSectionalMomentumStrategy(
            0.25, skipMonths=skip, lookbackMonth=lookback, tradingDayPerMonth=unit)
    for name, (unit, skip, lookback) in settings["reversal"].items():
        candidates[f"reversal {name}"] = CrossSectionalReversalStrategy(
            0.25, skipMonths=skip, lookbackMonth=lookback, tradingDayPerMonth=unit)

    results, metrics = {}, {}
    for name, strategy in candidates.items():
        engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), periodsPerYear=periodsPerYear, **CRYPTO_ENGINE)
        results[name] = engine.run(start, ohlcv.index[-1])
        metrics[name] = engine.metrics["value"]
        metrics[name]["annualizedCost"] = engine.costs.sum() / len(engine.costs) * periodsPerYear
        metrics[name]["annualizedGrossMean"] = metrics[name]["annualizedMean"] + metrics[name]["annualizedCost"]
        assert results[name].index[0] == start
        assert all(c >= 0 for c in engine.costs)
        last = engine.positions.iloc[-1]
        assert np.isclose(last.sum(), 0) and np.isclose(last.abs().sum(), 1)

    metrics = pd.DataFrame(metrics)
    best = metrics.loc["sharpeRatio"].idxmax()
    print(f"\n{metrics.to_string()}\nbest (Sharpe): {best}")

    first = next(iter(results.values()))
    _plot_window_search(
        first.index, results, metrics, best,
        f"Crypto momentum and reversal on {len(ohlcv.columns.get_level_values(0).unique())} Kraken pairs, "
        f"{interval} bars (best by Sharpe: {best})",
        f"crypto_momentumReversal_kraken_{interval}.png",
        legendPrefix="", xlabel="Strategy (lookback)",
    )


class _PointInTimeUniverse(Strategy):
    """Runs `inner` each day on that day's `members` only (a date x ticker
    boolean table, known as of that date) with full price history over the
    last `historyBars`; every other ticker is held at 0."""

    def __init__(self, inner: Strategy, members: pd.DataFrame, historyBars: int):
        self.inner, self.members, self.historyBars = inner, members, historyBars

    def _universe(self, prices):
        members = self.members.loc[prices.index[-1]].reindex(prices.columns, fill_value=False)
        recent = prices.loc[:, members.to_numpy()].tail(self.historyBars)
        return recent.loc[:, recent.notna().all() & (len(recent) == self.historyBars)]

    def signal(self, prices):
        return self.inner.cachedSignal(self._universe(prices))

    def positions(self, prices):
        recent = self._universe(prices)
        if recent.shape[1] <= 10:  # too few for a cross-section
            return prices.iloc[[-1]].notna() * 0.0
        return self.inner.positions(recent).iloc[[-1]].reindex(columns=prices.columns, fill_value=0.0)


# stablecoins, fiat, gold and wrapped coins: not a cross-section of crypto
KRAKEN_NOT_CRYPTO = {
    "USDT", "USDC", "DAI", "TUSD", "PYUSD", "USDG", "USDD", "FDUSD", "USDE", "USDS", "RLUSD", "UST", "USDQ",
    "USDR", "EURT", "EURQ", "EURR", "EUROP", "EURC", "AUSD", "USD1", "EUR", "GBP", "AUD", "CAD", "CHF", "JPY",
    "PAXG", "XAUT", "TBTC", "WBTC", "CBETH", "ETH2", "ETH2.S", "LSETH", "METH", "WETH", "CBBTC",
}


def _kraken_history_daily(start, end, top=30):
    """Daily OHLCV of every USD pair of Kraken's archive (dead ones included,
    so no survivorship bias), and each day's universe: the `top` pairs by
    median dollar volume over the 30 days up to that day, among those
    moving like crypto (30-day daily volatility over 1%)."""
    loader = KrakenHistoryLoader()
    remote = _RemoteFile([loader.URL + part for part in loader.PARTS])
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as archive:
        names = [n[:-len("_1440.csv")] for n in archive.namelist() if n.endswith("USD_1440.csv")]
    pairs = sorted(p for p in names if p[:-3] not in KRAKEN_NOT_CRYPTO)
    # the whole archive, so every pair has data; sliced below
    ohlcv = loader.getOHLCV("2013-01-01", "2026-10-01", pairs, "1d")
    ohlcv = ohlcv[(ohlcv.index >= pd.Timestamp(start) - pd.Timedelta(days=400)) & (ohlcv.index < pd.Timestamp(end))]
    close = ohlcv.xs("Close", axis=1, level=1)
    dollarVolume = (close * ohlcv.xs("Volume", axis=1, level=1)).rolling(30, min_periods=30).median()
    volatility = close.pct_change(fill_method=None).rolling(30, min_periods=30).std()
    eligible = dollarVolume.where(volatility > 0.01)
    members = eligible.rank(axis=1, ascending=False, method="first") <= top
    ever = members.columns[members.any()]
    print(f"\n{len(pairs)} USD pairs in the archive, {len(ever)} ever in the top {top}")
    return ohlcv[ever], members[ever]


@pytest.mark.realdata
def test_crypto_reversal_full_history_kraken():
    # Crypto 1-month reversal (long the worst 25% of the last 30 days, short
    # the best 25%), traded every 30 days, on Kraken's daily archive
    # 2018-Sep 2026 with a point-in-time top-30 universe. Three rebalancing
    # days (offset 0, 10, 20 days) check it isn't luck of the calendar; daily
    # trading and 1-month momentum are there for comparison.
    ohlcv, members = _kraken_history_daily("2018-01-01", "2026-10-01")
    close = ohlcv.xs("Close", axis=1, level=1)
    first = close.index[np.searchsorted(close.index, pd.Timestamp("2018-01-01"))]
    history = 32

    def reversal():
        return _PointInTimeUniverse(CrossSectionalReversalStrategy(0.25, lookbackMonth=1, tradingDayPerMonth=30),
                                    members, history)

    def momentum():
        return _PointInTimeUniverse(CrossSectionalMomentumStrategy(0.25, skipMonths=0, lookbackMonth=1,
                                                                   tradingDayPerMonth=30), members, history)

    runs = {f"reversal 1m, every 30d, offset {o}d": (reversal, 30, o) for o in (0, 10, 20)}
    runs["reversal 1m, every 1d"] = (reversal, 1, 0)
    runs["momentum 1m, every 30d"] = (momentum, 30, 0)
    results, metrics = {}, {}
    for label, (make, every, offset) in runs.items():
        start = close.index[close.index.get_loc(first) + offset]
        engine = BacktestEngine(make(), InMemoryDataSource(ohlcv), periodsPerYear=365, rebalanceEvery=every,
                                **CRYPTO_ENGINE)
        results[label] = engine.run(start, close.index[-1]).loc[close.index[close.index.get_loc(first) + 20]:]
        m = engine.metrics["value"]
        m["annualizedCost"] = engine.costs.sum() / len(engine.costs) * 365
        m["annualizedGrossMean"] = m["annualizedMean"] + m["annualizedCost"]
        years = len(engine.result) / 365
        m["tStat"] = m["sharpeRatio"] * np.sqrt(years)
        metrics[label] = m
        assert all(c >= 0 for c in engine.costs)

    metrics = pd.DataFrame(metrics)
    rows = ["totalReturn", "sharpeRatio", "tStat", "annualizedGrossMean", "annualizedCost", "annualizedMean",
            "annualizedTurnover", "maxDrawdown"]
    yearly = pd.DataFrame({k: (1 + r).groupby(r.index.year).prod() - 1 for k, r in results.items()})
    print(f"\n{metrics.loc[rows].T.to_string(float_format=lambda x: f'{x:.3f}')}")
    print(f"\nreturn by year (same period for all):\n{yearly.to_string(float_format=lambda x: f'{x:+.1%}')}")
    best = metrics.loc["sharpeRatio"].idxmax()
    first_result = next(iter(results.values()))
    _plot_window_search(first_result.index, results, metrics.loc[rows], best,
                        f"Crypto reversal 1m, Kraken archive daily 2018-2026, top-30 universe (best: {best})",
                        "reversal_fullHistory_crypto_kraken.png", legendPrefix="", xlabel="Strategy")
