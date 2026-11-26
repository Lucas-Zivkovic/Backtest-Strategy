"""PairFinding and PairTrading: clustering, cointegration, z-score positions, backtests."""
import os

import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from Strategies.PairFinding import PairFinding, findPairs, findParameters, johansen
from Strategies.PairTrading import PairTrading
from Strategies.VolatilityTarget import VolatilityTarget
from Strategies.ZScorePositions import ZScorePositions

from tests.common import (
    CRYPTO_ENGINE, CRYPTO_INTERVALS, plotDir, InMemoryDataSource, _kraken_prices, _liquid_universe, _plot_backtest)


# Wider universe for pair finding: several names per sector so DBSCAN has
# groups to find. All listed before 2013, so dropna() keeps the full period.
PAIR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "INTC", "ORCL", "CSCO",  # tech
    "JPM", "BAC", "C", "WFC", "GS", "MS",                                    # banks
    "XOM", "CVX", "COP", "SLB", "EOG",                                       # energy
    "JNJ", "PFE", "MRK", "ABT", "LLY",                                       # pharma
    "PG", "KO", "PEP", "CL", "WMT",                                          # staples
    "DUK", "SO", "NEE", "AEP", "D",                                          # utilities
]


# Listed AI companies, by segment (Anthropic, OpenAI... are not listed),
# with the semiconductor ETFs SMH and SOXX and both Alphabet share classes.
# Some listed during the period (ALAB 2024-03, NBIS 2024-10, CRWV 2025-03):
# a formation only uses the tickers with a full history over its window.
AI_SEGMENTS = {
    "NVDA": "chips", "AMD": "chips", "AVGO": "chips", "INTC": "chips", "MU": "chips", "QCOM": "chips",
    "MRVL": "chips", "TSM": "chips", "ARM": "chips", "ALAB": "chips", "CRDO": "chips",
    "SMH": "chips", "SOXX": "chips",
    "ASML": "chip equipment", "AMAT": "chip equipment", "LRCX": "chip equipment", "KLAC": "chip equipment",
    "MSFT": "cloud & AI platforms", "GOOGL": "cloud & AI platforms", "GOOG": "cloud & AI platforms",
    "AMZN": "cloud & AI platforms", "META": "cloud & AI platforms", "ORCL": "cloud & AI platforms",
    "IBM": "cloud & AI platforms", "CRWV": "cloud & AI platforms", "NBIS": "cloud & AI platforms",
    "CRM": "AI software", "ADBE": "AI software", "NOW": "AI software", "PLTR": "AI software",
    "SNOW": "AI software", "AI": "AI software", "PATH": "AI software", "MDB": "AI software",
    "DDOG": "AI software",
    "ANET": "AI infrastructure", "SMCI": "AI infrastructure", "EQIX": "AI infrastructure",
    "DELL": "AI infrastructure", "VRT": "AI infrastructure", "HPE": "AI infrastructure",
    "CEG": "AI power", "VST": "AI power", "NRG": "AI power", "TLN": "AI power",
}


AI_TICKERS = list(AI_SEGMENTS)


AI_BARS_PER_DAY = 7


@pytest.mark.realdata
def test_pairFinding_on_real_data():
    # Clusters PAIR_TICKERS with PairFinding (correlation distance -> PCA ->
    # DBSCAN) over 2013-2025, then findPairs tests every pair inside a cluster
    # with the Johansen trace test on log prices, over the whole period and
    # each half. Correlation is measured on daily returns: prices trend, so
    # their correlation is spurious.
    ohlcv = DataLoader.getOHLCV("2013-01-01", "2025-01-01", PAIR_TICKERS, "1d").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)[PAIR_TICKERS]
    returns = close.pct_change().dropna()

    clusters = PairFinding(returns)

    assert list(clusters.index) == PAIR_TICKERS
    assert (clusters >= -1).all()
    assert (clusters >= 0).any(), "DBSCAN put every ticker in noise (-1); tune eps/min_samples"

    pairs = findPairs(close)
    assert not pairs.empty
    assert (clusters[pairs["a"]].values == clusters[pairs["b"]].values).all()
    weakest = pairs[["strength", "strengthFirst", "strengthSecond"]].min(axis=1)
    assert (pairs["stable"] == ((weakest > 1) & (pairs["beta"] > 0))).all()
    assert pairs["stable"].is_monotonic_decreasing  # stable pairs first

    # Johansen does not depend on which leg comes first, unlike Engle-Granger
    a, b = pairs.loc[0, "a"], pairs.loc[0, "b"]
    logClose = np.log(close)
    strengthAB, betaAB = johansen(logClose[a], logClose[b])
    strengthBA, betaBA = johansen(logClose[b], logClose[a])
    assert np.isclose(strengthAB, strengthBA) and np.isclose(betaAB * betaBA, 1.0)

    print(f"\nclusters:\n{clusters.sort_values().to_string()}\n\npairs:\n{pairs.to_string()}")

    _plot_pairs(
        close, returns, clusters, pairs,
        f"PairFinding on {len(PAIR_TICKERS)} large-caps, 2013-2025",
        "pairFinding_realData.png",
    )


@pytest.mark.realdata
def test_pairFinding_on_real_data_ibkr():
    # Clusters PAIR_TICKERS with PairFinding (correlation distance -> PCA ->
    # DBSCAN) over 2013-2025, then findPairs tests every pair inside a cluster
    # with the Johansen trace test on log prices, over the whole period and
    # each half. Correlation is measured on daily returns: prices trend, so
    # their correlation is spurious.
    ibkr = IBKRLoader()
    ohlcv = ibkr.getOHLCV("2020-01-01", "2025-01-01", PAIR_TICKERS, "30m").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)[PAIR_TICKERS]
    returns = close.pct_change().dropna()

    clusters = PairFinding(returns)

    assert list(clusters.index) == PAIR_TICKERS
    assert (clusters >= -1).all()
    assert (clusters >= 0).any(), "DBSCAN put every ticker in noise (-1); tune eps/min_samples"

    pairs = findPairs(close)
    assert not pairs.empty
    assert (clusters[pairs["a"]].values == clusters[pairs["b"]].values).all()
    weakest = pairs[["strength", "strengthFirst", "strengthSecond"]].min(axis=1)
    assert (pairs["stable"] == ((weakest > 1) & (pairs["beta"] > 0))).all()
    assert pairs["stable"].is_monotonic_decreasing  # stable pairs first

    # Johansen does not depend on which leg comes first, unlike Engle-Granger
    a, b = pairs.loc[0, "a"], pairs.loc[0, "b"]
    logClose = np.log(close)
    strengthAB, betaAB = johansen(logClose[a], logClose[b])
    strengthBA, betaBA = johansen(logClose[b], logClose[a])
    assert np.isclose(strengthAB, strengthBA) and np.isclose(betaAB * betaBA, 1.0)

    print(f"\nclusters:\n{clusters.sort_values().to_string()}\n\npairs:\n{pairs.to_string()}")

    _plot_pairs(
        close, returns, clusters, pairs,
        f"PairFinding on {len(PAIR_TICKERS)} large-caps, 2013-2025",
        "pairFinding_realData.png",
    )


def _ai_prices():
    """IBKR 1h bars of AI_TICKERS, January 2024 to September 2026: NaN
    before a ticker's first bar (listed during the period)."""
    ohlcv = IBKRLoader().getOHLCV("2024-01-01", "2026-10-01", AI_TICKERS, "1h")
    close = ohlcv.xs("Close", axis=1, level=1)
    # a bar most tickers do not have is not a regular trading hour (a stray
    # bar of one ticker): it would leave the others out of a formation
    return ohlcv[close.notna().sum(axis=1) > len(AI_TICKERS) / 2]


@pytest.mark.realdata
def test_pairFinding_on_ai_stocks_ibkr():
    # The pairs PairTrading would pick now: PairFinding clusters (correlation
    # of returns -> PCA -> DBSCAN) and the Johansen test on every pair of a
    # segment of AI_SEGMENTS, on the last 6 months of 1h bars, over the whole
    # window and each half. Tickers listed during the window are left out.
    ohlcv = _ai_prices()
    close = ohlcv.xs("Close", axis=1, level=1)[AI_TICKERS]
    close = close.tail(126 * AI_BARS_PER_DAY).dropna(axis=1)
    returns = close.pct_change().dropna()
    segments = pd.Series(AI_SEGMENTS)[close.columns]

    clusters = PairFinding(returns)
    assert list(clusters.index) == list(close.columns)
    assert (clusters >= -1).all()

    pairs = findPairs(close, groups=segments)
    assert not pairs.empty
    assert (segments[pairs["a"]].values == segments[pairs["b"]].values).all()
    weakest = pairs[["strength", "strengthFirst", "strengthSecond"]].min(axis=1)
    assert (pairs["stable"] == ((weakest > 1) & (pairs["beta"] > 0))).all()

    print(f"\n{close.index[0]} to {close.index[-1]}, {len(close)} bars, {len(close.columns)} tickers")
    table = pd.DataFrame({"cluster": clusters, "segment": segments}).sort_values(["cluster", "segment"])
    print(f"\nclusters (-1 = noise):\n{table.to_string()}")
    print(f"\nstable pairs: {int(pairs['stable'].sum())} of {len(pairs)}\n{pairs.head(20).to_string()}")

    _plot_pairs(
        close, returns, clusters, pairs,
        f"PairFinding on {len(close.columns)} AI stocks, IBKR 1h bars, "
        f"{close.index[0].date()} to {close.index[-1].date()}",
        "pairFinding_ai_ibkr.png",
    )


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [3, 5])
def test_backtestEngine_on_ai_stocks_pairTrading_ibkr(numberPair):
    # OU pair trading on the AI stocks with 1h bars, candidates paired
    # inside the segments of AI_SEGMENTS. The pairs are re-selected every
    # month on the 3 months before (a recent theme: relationships are short
    # lived), traded from April 2024 to September 2026, the first formation
    # on January-March 2024. The book is scaled to 10% expected annual
    # volatility, gross capped at 4; the volatility target and the metrics
    # are annualized over 252 * 7 bars.
    ohlcv = _ai_prices()
    segments = pd.Series(AI_SEGMENTS)
    periodsPerYear = 252 * AI_BARS_PER_DAY
    pairTrading = PairTrading(numberPair=numberPair, formationDays=63 * AI_BARS_PER_DAY,
                              refitDays=21 * AI_BARS_PER_DAY, groups=segments)
    strategy = VolatilityTarget(pairTrading, targetVol=0.10, lookback=60, maxGross=4.0,
                                periodsPerYear=periodsPerYear)
    _backtest_pair_trading(
        ohlcv, strategy,
        f"OU pair trading on {len(AI_TICKERS)} AI stocks by segment, IBKR 1h bars,\n"
        f"{numberPair} pairs re-selected every month on the 3 months before, 10% vol target, Apr 2024-Sep 2026",
        f"backtestEngine_pairTrading_ai_{numberPair}pairs_ibkr.png",
        start="2024-04-01", periodsPerYear=periodsPerYear,
    )
    for pairs in pairTrading.formations.values():
        assert (segments[pairs["a"]].values == segments[pairs["b"]].values).all()


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [2, 4])
@pytest.mark.parametrize("interval", list(CRYPTO_INTERVALS))
def test_crypto_pairTrading_kraken(interval, numberPair):
    # OU pair trading on Kraken crypto pairs: every two coins of the
    # universe are candidates. Daily: re-selected every 30 days on the 180
    # days before, ~535 days traded. Hourly: re-selected every day on the
    # week before, ~22 days traded. The book is scaled to 10% expected
    # annual volatility (365-day years), gross capped at 4.
    settings = CRYPTO_INTERVALS[interval]
    ohlcv, start = _kraken_prices(interval, settings["formation"])
    pairs = ohlcv.columns.get_level_values(0).unique()
    periodsPerYear = 365 * settings["barsPerDay"]
    pairTrading = PairTrading(numberPair=numberPair, formationDays=settings["formation"],
                              refitDays=settings["refit"], groups=pd.Series("crypto", index=pairs))
    strategy = VolatilityTarget(pairTrading, targetVol=0.10, lookback=60, maxGross=4.0, periodsPerYear=periodsPerYear)
    _backtest_pair_trading(
        ohlcv, strategy,
        f"OU pair trading on {len(pairs)} Kraken crypto pairs, {interval} bars,\n"
        f"{numberPair} pairs re-selected every {settings['refit']} bars on the {settings['formation']} before, "
        f"10% vol target",
        f"backtestEngine_pairTrading_crypto_{numberPair}pairs_kraken_{interval}.png",
        start=start, periodsPerYear=periodsPerYear, **CRYPTO_ENGINE,
    )


def test_zScorePositions_holds_until_exit_or_stop():
    # The trade rules shared by MeanReversion and PairTrading, no data: a
    # position opened past entryZ is held through the 0.5-1.5 band, closed
    # under exitZ, stopped past stopZ, and the ADF p-value only gates entries.
    # The fit is mu = 0, std = 1 every day, so the value is the z-score.
    strategy = ZScorePositions(entryZ=1.5, exitZ=0.5, stopZ=3.0, pValueMax=0.05)

    def run(zs, pValues, mus=None, stds=None):
        mus = mus or [0.0] * len(zs)
        stds = stds or [1.0] * len(zs)
        state, path = (0, False, np.nan, np.nan), []
        for z, p, mu, std in zip(zs, pValues, mus, stds):
            state, _ = strategy.nextPosition(state, z, mu, std, p)
            path.append(state[0])
        return path

    ok = [0.01] * 6
    # z rises past 1.5: short the spread, held while it reverts, closed under 0.5
    assert run([1.0, 1.6, 1.4, 1.0, 0.6, 0.4], ok) == [0, -1, -1, -1, -1, 0]
    # negative side: long the spread
    assert run([-1.6, -1.2, -0.3], ok[:3]) == [1, 1, 0]
    # no entry when the spread is not stationary
    assert run([1.6, 2.0], [0.5, 0.5]) == [0, 0]
    # a failing ADF test does not close an open trade
    assert run([1.6, 2.0, 0.4], [0.01, 0.5, 0.5]) == [-1, -1, 0]
    # stop past 3, then no re-entry until |z| came back under 0.5
    assert run([1.6, 3.2, 2.0, 1.6, 0.4, 1.6], ok) == [-1, 0, 0, 0, 0, -1]
    # no entry without a valid fit (OU not mean-reverting: NaN std)
    assert run([1.6, 1.6], ok[:2], stds=[np.nan, 1.0]) == [0, -1]
    # a jump through the mean closes the trade: z from +1.6 to -1.0 closes a
    # short, from -1.6 to +2.0 closes a long (without entering the other way)
    assert run([1.6, -1.0], ok[:2]) == [-1, 0]
    assert run([-1.6, 2.0], ok[:2]) == [1, 0]
    # exitZ = 0 exits at the mean, and re-enters after a stop once |z| < 0.5
    atMean = ZScorePositions(entryZ=1.5, exitZ=0.0, stopZ=3.0, pValueMax=0.05)
    state, path = (0, False, np.nan, np.nan), []
    for z in [1.6, 0.3, -0.1, 1.6, 3.2, 0.4, 1.6]:
        state, _ = atMean.nextPosition(state, z, 0.0, 1.0, 0.01)
        path.append(state[0])
    assert path == [-1, -1, 0, -1, 0, 0, -1]

    # in a trade, z is measured against the mu/std frozen at entry:
    # today's mu drifting up to the price is not a reversion...
    assert run([1.6, 1.6, 1.6], ok[:3], mus=[0.0, 1.4, 1.5]) == [-1, -1, -1]
    # ...the stop still fires when today's fit is not mean-reverting...
    assert run([1.6, 3.2], ok[:2], stds=[1.0, np.nan]) == [-1, 0]
    # ...and today's std shrinking does not push it past the stop
    assert run([1.6, 2.0], ok[:2], stds=[1.0, 0.5]) == [-1, -1]

    # a slow fit (half-life past maxHalfLife) cannot enter, but does not
    # close a trade already open
    slow = ZScorePositions(entryZ=1.5, exitZ=0.5, stopZ=3.0, pValueMax=0.05, maxHalfLife=30)
    state, _ = slow.nextPosition((0, False, np.nan, np.nan), 1.6, 0.0, 1.0, 0.01, halfLife=60)
    assert state[0] == 0
    state, _ = slow.nextPosition(state, 1.6, 0.0, 1.0, 0.01, halfLife=10)
    assert state[0] == -1
    state, _ = slow.nextPosition(state, 1.2, 0.0, 1.0, 0.01, halfLife=60)
    assert state[0] == -1


def test_pairTrading_formationWithoutCandidates_staysInCash():
    # Two tickers in different groups: no candidate pair at all. The
    # formation keeps an empty pair table and the book stays flat.
    dates = pd.bdate_range("2024-01-01", periods=60)
    prices = pd.DataFrame({"A": np.linspace(10, 20, 60), "B": np.linspace(30, 25, 60)}, index=dates)
    strategy = PairTrading(numberPair=2, formationDays=40, refitDays=40, groups=pd.Series({"A": "x", "B": "y"}))
    positions = strategy.positions(prices)
    assert strategy.pairs.empty and {"a", "b", "stable"} <= set(strategy.pairs.columns)
    assert (positions.iloc[-1] == 0).all()
    # per-ticker score, so a combiner can blend it with other strategies
    assert list(strategy.score(prices).columns) == ["A", "B"]


def test_zScorePositions_carries_state_only_within_a_run():
    rules = ZScorePositions()
    dates = pd.bdate_range("2024-01-01", periods=5)
    mu, std, p = pd.Series({"A": 0.0}), pd.Series({"A": 1.0}), pd.Series({"A": 0.001})
    enter, hold = pd.Series({"A": 2.0}), pd.Series({"A": 1.0})

    state = rules.update(dates[:2], enter, mu, std, p)
    assert state.loc["A", "position"] == -1
    assert (state.loc["A", "entryMu"], state.loc["A", "entryStd"]) == (0.0, 1.0)
    # next day of the same run: the trade is held
    assert rules.update(dates[:3], hold, mu, std, p).loc["A", "position"] == -1
    # same day again (signal recomputed): same answer, not a second step
    assert rules.update(dates[:3], hold, mu, std, p).loc["A", "position"] == -1
    # history that does not continue the last date: a new run, starts flat
    assert rules.update(dates[:2], hold, mu, std, p).loc["A", "position"] == 0


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [1,2])
def test_backtestEngine_on_real_data_pairTrading(numberPair):
    # PAIR_TICKERS, candidates paired inside the PairFinding clusters.
    ohlcv = DataLoader.getOHLCV("2013-01-01", "2025-01-01", PAIR_TICKERS, "1d").dropna()
    _backtest_pair_trading(
        ohlcv, PairTrading(numberPair=numberPair, formationDays=5 * 252, refitDays=2 * 252),
        f"OU pair trading on {len(PAIR_TICKERS)} large-caps, {numberPair} pairs re-selected every 2 years, 2020-2024",
        f"backtestEngine_pairTrading_{numberPair}pairs.png",
    )


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [1,2])
def test_backtestEngine_on_real_data_pairTrading_ibkr(numberPair):
    # PAIR_TICKERS, candidates paired inside the PairFinding clusters.
    ibkr = IBKRLoader()
    ohlcv = ibkr.getOHLCV("2020-01-01", "2025-01-01", PAIR_TICKERS, "30m").dropna()
    _backtest_pair_trading(
        ohlcv, PairTrading(numberPair=numberPair, formationDays=5 * 252, refitDays=2 * 252),
        f"OU pair trading on {len(PAIR_TICKERS)} large-caps, {numberPair} pairs re-selected every 2 years, 2020-2024",
        f"backtestEngine_pairTrading_{numberPair}pairs.png",
    )


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [30, 50])
def test_backtestEngine_on_sp500_pairTrading(numberPair):
    # Yahoo Finance daily prices, 2010-2024: traded on 2015-2024, 5
    # formations on the 5 years before, the first on 2010-2014.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = DataLoader.getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    _sp500_pair_trading(
        ohlcv, constituents, numberPair, start="2015-01-01", formationDays=5 * 252, refitDays=2 * 252,
        title=f"{numberPair} pairs re-selected every 2 years on the 5 years before, 10% vol target, 2015-2024",
        filename=f"backtestEngine_pairTrading_sp500_{numberPair}pairs.png",
    )


@pytest.mark.realdata
@pytest.mark.parametrize("numberPair", [1, 2, 3])
def test_backtestEngine_on_sp500_pairTrading_ibkr(numberPair):
    # IBKR 4h bars of 2025 (2 a day in regular hours: 9:30-13:30 and
    # 13:30-16:00 New York; intraday bars are split adjusted, not dividend
    # adjusted). Traded from April to December, pairs re-selected every
    # quarter on the quarter before, the first on January-March.
    # TWS or IB Gateway must be running for the first run: about 1 hour to
    # download the ~500 tickers (one request each, ~7 s), each ticker cached
    # as soon as it is downloaded; then ~5 min for the 3 backtests.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2025-01-01", "2026-01-01", list(constituents["Symbol"]), "4h")
    quarter = 63 * 2  # trading days in a quarter, 2 bars a day
    _sp500_pair_trading(
        ohlcv, constituents, numberPair, start="2025-04-01", formationDays=quarter, refitDays=quarter,
        barsPerDay=2,
        title=f"IBKR 4h bars, {numberPair} pairs re-selected every quarter on the quarter before, "
              f"10% vol target, Apr-Dec 2025",
        filename=f"backtestEngine_pairTrading_sp500_{numberPair}pairs_ibkr4h.png",
    )


def _sp500_pair_trading(ohlcv, constituents, numberPair, start, formationDays, refitDays, title, filename,
                        barsPerDay=1):
    # Current S&P 500 members with a full history over the data (survivorship
    # bias: companies dropped from the index are missing), candidates paired
    # inside each GICS sub-industry: ~1400 candidate pairs instead of ~35.
    # Traded from `start`; formationDays and refitDays count bars.
    # Stocks trading under $5M a day before `start` are left out: their early
    # history is not the S&P 500 company (e.g. a pre-merger listing), and the
    # square-root impact makes them very expensive. Only data before `start`
    # is used for this, so it does not look ahead into the backtest.
    # The book is scaled to 10% expected annual volatility, gross capped at 4.
    # With barsPerDay bars a day, the volatility target and the metrics are
    # annualized over 252 * barsPerDay bars.
    ohlcv = _liquid_universe(ohlcv, start)
    universe = list(ohlcv.columns.get_level_values(0).unique())

    periodsPerYear = 252 * barsPerDay
    groups = constituents.set_index("Symbol")["SubIndustry"]
    pairTrading = PairTrading(numberPair=numberPair, formationDays=formationDays, refitDays=refitDays,
                              groups=groups)
    strategy = VolatilityTarget(pairTrading, targetVol=0.10, lookback=60, maxGross=4.0,
                                periodsPerYear=periodsPerYear)
    _backtest_pair_trading(
        ohlcv, strategy,
        f"OU pair trading on {len(universe)} S&P 500 stocks by sub-industry,\n{title}",
        filename, start=start, periodsPerYear=periodsPerYear,
    )
    # every pair is two stocks of the same sub-industry
    for pairs in pairTrading.formations.values():
        assert (groups[pairs["a"]].values == groups[pairs["b"]].values).all()


def _backtest_pair_trading(ohlcv, strategy, title, filename, start="2023-01-01", periodsPerYear=252,
                           transactionCostRate=0.0005, **engineKwargs):
    # Traded from `start` to the end of the data. Pairs, hedge ratios and the
    # OU mean/std of each spread are re-fitted every refitDays on the
    # formationDays before, from the history the engine hands the strategy,
    # so no formation sees a price after the day it is made. Only stable
    # pairs (Johansen cointegrated on the whole formation and on each half)
    # are traded; a formation may find none, and then the strategy stays in
    # cash until the next one. `strategy` is a PairTrading, or a
    # VolatilityTarget around one (gross then capped at its maxGross).
    pairStrategy = strategy.strategy if isinstance(strategy, VolatilityTarget) else strategy
    maxGross = strategy.maxGross if isinstance(strategy, VolatilityTarget) else 1.0
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index
    warmup = int(np.searchsorted(dates, pd.Timestamp(start)))

    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=transactionCostRate,
                            periodsPerYear=periodsPerYear, **engineKwargs)
    results = engine.run(dates[warmup], dates[-1])

    for formedOn, pairs in pairStrategy.formations.items():
        print(f"\nformation on {formedOn.date()}: {len(pairs)} stable pairs\n{pairs.to_string()}")

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.positions) == n_steps
    assert all(c >= 0 for c in engine.costs)

    # one formation at the start, then one every refitDays steps, each on
    # history that ends before the first day it trades
    formedOn = list(pairStrategy.formations)
    assert len(formedOn) == 1 + (n_steps - 1) // pairStrategy.refitDays
    assert formedOn[0] == dates[warmup - 1]
    for pairs in pairStrategy.formations.values():
        assert len(pairs) <= pairStrategy.numberPair  # fewer, or none, if fewer pairs are stable
        assert pairs["stable"].all()
        assert {"mu", "std", "halfLife", "alpha", "beta"} <= set(pairs.columns)

    # only tickers that belong to a selected pair are ever traded
    pairTickers = set().union(*(set(p["a"]) | set(p["b"]) for p in pairStrategy.formations.values()))
    others = [t for t in engine.positions.columns if t not in pairTickers]
    assert (engine.positions[others] == 0).all().all()

    gross = engine.positions.abs().sum(axis=1)
    assert (gross <= maxGross + 1e-9).all()

    period_returns = close.pct_change()
    for i, date in enumerate(step_dates):
        expected_gross = float((engine.positions.iloc[i] * period_returns.loc[date]).sum())
        assert np.isclose(results.iloc[i], expected_gross - engine.costs.iloc[i])

    def label(pairs):
        names = [f"{a}/{b}" for a, b in zip(pairs["a"], pairs["b"])]
        if not names:
            return "no stable pair"
        return f"{len(names)} pairs: " + ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")

    _plot_backtest(
        step_dates, results, engine.costs, engine.metrics, f"BacktestEngine — {title}", filename,
        events={d: label(p) for d, p in pairStrategy.formations.items()},
    )
    return pairStrategy


def _plot_pairs(close: pd.DataFrame, returns: pd.DataFrame, clusters: pd.Series, pairs: pd.DataFrame, title, filename):
    # Left: return correlation matrix, tickers sorted by cluster, with the
    # cluster boundaries drawn. Right: the most cointegrated pair, its
    # normalized prices and the z-score of its log-price spread.
    order = clusters.sort_values(kind="stable").index
    corr = returns[order].corr()

    best = pairs.iloc[0]
    a, b = best["a"], best["b"]
    alpha, beta = findParameters(close, best)
    spread = np.log(close[a]) - beta * np.log(close[b]) - alpha
    zscore = (spread - spread.mean()) / spread.std()

    fig = plt.figure(figsize=(18, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.3])
    fig.suptitle(title)

    ax_corr = fig.add_subplot(grid[:, 0])
    im = ax_corr.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [f"{t} ({clusters[t]})" for t in order]
    ax_corr.set_xticks(range(len(order)), labels, rotation=90, fontsize=7)
    ax_corr.set_yticks(range(len(order)), labels, fontsize=7)
    sorted_labels = clusters[order].values
    for i in np.where(sorted_labels[1:] != sorted_labels[:-1])[0]:
        ax_corr.axhline(i + 0.5, color="black", linewidth=0.8)
        ax_corr.axvline(i + 0.5, color="black", linewidth=0.8)
    ax_corr.set_title("Return correlation by cluster (-1 = noise)")
    fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)

    ax_price = fig.add_subplot(grid[0, 1])
    ax_price.plot(close.index, close[a] / close[a].iloc[0], label=a)
    ax_price.plot(close.index, close[b] / close[b].iloc[0], label=b)
    ax_price.set_title(f"Best pair {a} / {b}: cluster {best['cluster']}, "
                       f"{'stable' if best['stable'] else 'NOT stable'}, Johansen trace / crit "
                       f"{best['strength']:.2f} (halves {best['strengthFirst']:.2f}, {best['strengthSecond']:.2f})")
    ax_price.set_ylabel("Price / first price")
    ax_price.legend(loc="upper left")
    ax_price.text(
        0.99, 0.98,
        "Top pairs: trace / crit (whole, 1st half, 2nd half)\n" + "\n".join(
            f"{'*' if r.stable else ' '} {r.a}/{r.b}: {r.strength:.2f}, {r.strengthFirst:.2f}, {r.strengthSecond:.2f}"
            for r in pairs.head(10).itertuples()
        ) + "\n* stable: > 1 on all three",
        transform=ax_price.transAxes, va="top", ha="right", fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax_spread = fig.add_subplot(grid[1, 1], sharex=ax_price)
    ax_spread.plot(zscore.index, zscore.values, color="tab:purple", linewidth=0.8)
    for level, style in [(0, "-"), (2, "--"), (-2, "--")]:
        ax_spread.axhline(level, color="black", linestyle=style, linewidth=0.7)
    ax_spread.set_title(f"Spread z-score: log {a} - {beta:.3f} log {b}")
    ax_spread.set_ylabel("z-score")
    ax_spread.set_xlabel("Date")

    fig.tight_layout()
    out_path = os.path.join(plotDir(), filename)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    assert os.path.exists(out_path)
