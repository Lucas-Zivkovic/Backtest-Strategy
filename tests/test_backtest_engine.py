"""BacktestEngine: real-data runs, rebalancing (every / band) and rebalancing studies."""
import DataLoader
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from Strategies.CrossSectionalMomentumStrategy import CrossSectionalMomentumStrategy
from Strategies.CrossSectionalReversalStrategy import CrossSectionalReversalStrategy
from Strategies.MeanReversion import MeanReversion
from Strategies.PairTrading import PairTrading
from Strategies.ResidualReversalStrategy import ResidualReversalStrategy
from Strategies.Strategy import Strategy
from Strategies.VolatilityTarget import VolatilityTarget

from tests.common import (
    CRYPTO_ENGINE, CRYPTO_INTERVALS, REAL_TICKERS, InMemoryDataSource, _kraken_prices, _liquid_universe,
    _plot_backtest, _rebalancing_search)


FIELDS_OHLCV = ["Open", "High", "Low", "Close", "Volume"]


@pytest.mark.realdata
def test_backtestEngine_on_real_data():
    ohlcv = DataLoader.getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "1d").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index
    warmup = 280  # skip (1mo) + lookback (12mo) = 273 trading days needed before the 12-1 signal is populated

    strategy = CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12)
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
    results = engine.run(dates[warmup], dates[-1])

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.costs) == n_steps
    assert all(c >= 0 for c in engine.costs)

    _plot_backtest(
        step_dates, results, engine.costs,engine.metrics,
        f"BacktestEngine — cross-sectional 12-1 momentum on {len(REAL_TICKERS)} large-caps",
        "backtestEngine_realData.png",
    )


@pytest.mark.realdata
def test_backtestEngine_on_real_data_ibkr():
    ibkr = IBKRLoader()
    ohlcv = ibkr.getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "4h").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index
    warmup = 280  # skip (1mo) + lookback (12mo) = 273 trading days needed before the 12-1 signal is populated

    strategy = CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12)
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
    results = engine.run(dates[warmup], dates[-1])

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.costs) == n_steps
    assert all(c >= 0 for c in engine.costs)

    _plot_backtest(
        step_dates, results, engine.costs,engine.metrics,
        f"BacktestEngine — cross-sectional 12-1 momentum on {len(REAL_TICKERS)} large-caps",
        "backtestEngine_realData.png",
    )


def test_backtestEngine_rebalanceEvery_and_band():
    # Flip: the target swaps between +0.5/-0.5 and -0.5/+0.5 every bar.
    # Rebalancing every 3 bars, the book trades on bars 0, 3, 6, 9 only and
    # pays costs only then. Wiggle: the target on A moves between 0.50 and
    # 0.51 every bar; with a band of 0.05 those moves are not traded, but
    # the first bar (from flat) is.
    
    class Flip(Strategy):
        def signal(self, prices):
            return prices.tail(1)

        def positions(self, prices):
            sign = 1 if len(prices) % 2 else -1
            return pd.DataFrame([[0.5 * sign, -0.5 * sign]], index=prices.index[-1:], columns=["A", "B"])

    class Wiggle(Flip):
        def positions(self, prices):
            a = 0.51 if len(prices) % 2 else 0.50
            return pd.DataFrame([[a, -0.5]], index=prices.index[-1:], columns=["A", "B"])

    dates = pd.bdate_range("2024-01-01", periods=12)
    prices = {(t, f): 100.0 + np.arange(12) * (1 if t == "A" else -1) for t in ["A", "B"] for f in FIELDS_OHLCV}
    ohlcv = pd.DataFrame(prices, index=dates)
    ohlcv.columns = pd.MultiIndex.from_tuples(ohlcv.columns)
    source = InMemoryDataSource(ohlcv)

    every = BacktestEngine(Flip(), source, rebalanceEvery=3)
    every.run(dates[2], dates[-1])
    traded = every.positions.diff().abs().sum(axis=1) > 0
    traded.iloc[0] = True
    assert list(np.where(traded)[0]) == [0, 3, 6, 9]
    assert list(np.where(every.costs > 0)[0]) == [0, 3, 6, 9]

    band = BacktestEngine(Wiggle(), source, rebalanceBand=0.05)
    band.run(dates[2], dates[-1])
    assert (band.positions["A"] == band.positions["A"].iloc[0]).all()
    assert list(np.where(band.costs > 0)[0]) == [0]
    daily = BacktestEngine(Wiggle(), source)
    daily.run(dates[2], dates[-1])
    assert (daily.costs > 0).all()

    # a position the strategy closes is closed, even when it is within the
    # band: 0.10 (traded), cut to 0.03 (a 0.07 move, traded), then 0 (a
    # 0.03 move, within the band, but a close)
    class Close(Flip):
        def positions(self, prices):
            a = 0.10 if len(prices) < 5 else 0.03 if len(prices) < 7 else 0.0
            return pd.DataFrame([[a, -a]], index=prices.index[-1:], columns=["A", "B"])

    closing = BacktestEngine(Close(), source, rebalanceBand=0.05)
    closing.run(dates[2], dates[-1])
    assert np.allclose(closing.positions["A"], [0.10] * 3 + [0.03] * 2 + [0.0] * 5)


def _every(frequencies: dict) -> dict:
    """{"1d": 1, ...} -> {"every 1d": {"rebalanceEvery": 1}, ...}"""
    return {f"every {label}": {"rebalanceEvery": n} for label, n in frequencies.items()}


BANDS = {f"band {band:.1%}": {"rebalanceBand": band} for band in [0.0, 0.005, 0.01, 0.02, 0.05]}


@pytest.mark.realdata
def test_rebalanceBand_crypto_pairTrading_kraken():
    # Pair trading on Kraken daily bars, as in test_crypto_pairTrading_kraken
    # (4 pairs, 10% vol target): the vol target resizes the book a little
    # every day. With a band, a leg is only traded when its target moved by
    # more than the band (closing a position is always traded).
    settings = CRYPTO_INTERVALS["1d"]
    ohlcv, start = _kraken_prices("1d", settings["formation"])
    pairs = ohlcv.columns.get_level_values(0).unique()

    def pairTrading():
        strategy = PairTrading(numberPair=4, formationDays=settings["formation"], refitDays=settings["refit"],
                               groups=pd.Series("crypto", index=pairs))
        return VolatilityTarget(strategy, targetVol=0.10, lookback=60, maxGross=4.0, periodsPerYear=365)

    _rebalancing_search(ohlcv, start, {"pairs 4": pairTrading}, BANDS, 365,
                        "Rebalancing band, crypto pair trading, Kraken daily",
                        "rebalanceBand_crypto_pairTrading_kraken_1d.png", **CRYPTO_ENGINE)


@pytest.mark.realdata
def test_rebalanceBand_sp500_pairTrading_ibkr_4h():
    # Pair trading on the S&P 500 with IBKR 4h bars of 2025, as in
    # test_backtestEngine_on_sp500_pairTrading_ibkr (3 pairs re-selected every
    # quarter, 10% vol target, traded April-December), with each band.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2025-01-01", "2026-01-01", list(constituents["Symbol"]), "4h")
    ohlcv = _liquid_universe(ohlcv, "2025-04-01")
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp("2025-04-01"))]
    quarter = 63 * 2
    groups = constituents.set_index("Symbol")["SubIndustry"]

    def pairTrading():
        strategy = PairTrading(numberPair=3, formationDays=quarter, refitDays=quarter, groups=groups)
        return VolatilityTarget(strategy, targetVol=0.10, lookback=60, maxGross=4.0, periodsPerYear=504)

    _rebalancing_search(ohlcv, start, {"pairs 3": pairTrading}, BANDS, 504,
                        "Rebalancing band, S&P 500 pair trading, IBKR 4h, Apr-Dec 2025",
                        "rebalanceBand_sp500_pairTrading_ibkr_4h.png", transactionCostRate=0.0005)


@pytest.mark.realdata
def test_rebalancing_crypto_daily_kraken():
    # The best daily crypto strategies of test_crypto_momentum_reversal_search_kraken
    # (Kraken API, last ~2 years), traded every day, week or month instead
    # of every day only. The signal is the same; only the trading changes.
    ohlcv, start = _kraken_prices("1d", CRYPTO_INTERVALS["1d"]["momentumWarmup"])
    candidates = {
        "momentum 1w": lambda: CrossSectionalMomentumStrategy(0.25, skipMonths=0, lookbackMonth=1, tradingDayPerMonth=7),
        "momentum 6-1m": lambda: CrossSectionalMomentumStrategy(0.25, skipMonths=1, lookbackMonth=6, tradingDayPerMonth=30),
        "reversal 1m": lambda: CrossSectionalReversalStrategy(0.25, lookbackMonth=1, tradingDayPerMonth=30),
    }
    _rebalancing_search(ohlcv, start, candidates, _every({"1d": 1, "7d": 7, "30d": 30}), 365,
                        "Crypto rebalancing, Kraken daily", "rebalancing_crypto_kraken_1d.png", **CRYPTO_ENGINE)


@pytest.mark.realdata
def test_rebalancing_crypto_hourly_kraken_history():
    # The best hourly crypto strategies of the 1h-history run (a year of
    # Kraken archive hourly bars): their signal every hour, traded every
    # hour, day or week.
    ohlcv, start = _kraken_prices("1h-history", CRYPTO_INTERVALS["1h-history"]["momentumWarmup"])
    candidates = {
        "reversal 6h": lambda: CrossSectionalReversalStrategy(0.25, lookbackMonth=1, tradingDayPerMonth=6),
        "momentum 1w-1d": lambda: CrossSectionalMomentumStrategy(0.25, skipMonths=1, lookbackMonth=7, tradingDayPerMonth=24),
    }
    _rebalancing_search(ohlcv, start, candidates, _every({"1h": 1, "1d": 24, "1w": 168}), 365 * 24,
                        "Crypto rebalancing, Kraken archive hourly, Oct 2025-Sep 2026",
                        "rebalancing_crypto_kraken_1h-history.png", **CRYPTO_ENGINE)


@pytest.mark.realdata
def test_rebalancing_residualReversal_sp500_ibkr():
    # Residual reversal on the S&P 500 (as in
    # test_residualReversal_lookback_search_sp500_ibkr, IBKR daily,
    # 2015-2024), traded every day, week (5 days) or month (21 days).
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    ohlcv = _liquid_universe(ohlcv, "2015-01-01")
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp("2015-01-01"))]
    candidates = {
        "residual 1m": lambda: ResidualReversalStrategy(lookbackDays=21),
        "residual 3m": lambda: ResidualReversalStrategy(lookbackDays=63),
    }
    _rebalancing_search(ohlcv, start, candidates, _every({"1d": 1, "5d": 5, "21d": 21}), 252,
                        "Residual reversal rebalancing, S&P 500 IBKR daily 2015-2024",
                        "rebalancing_residualReversal_sp500_ibkr.png", transactionCostRate=0.0005)


@pytest.mark.realdata
def test_rebalancing_momentum_sp500_ibkr():
    # Cross-sectional momentum on the S&P 500 (IBKR daily, 2015-2024): long
    # the top 10%, short the bottom 10%, traded every day, week or month.
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents["Symbol"]), "1d")
    ohlcv = _liquid_universe(ohlcv, "2015-01-01")
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp("2015-01-01"))]
    candidates = {
        "momentum 12-1m": lambda: CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12),
        "momentum 6-1m": lambda: CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=6),
    }
    _rebalancing_search(ohlcv, start, candidates, _every({"1d": 1, "5d": 5, "21d": 21}), 252,
                        "Momentum rebalancing, S&P 500 IBKR daily 2015-2024",
                        "rebalancing_momentum_sp500_ibkr.png", transactionCostRate=0.0005)


@pytest.mark.realdata
def test_rebalancing_meanReversion_ibkr():
    # OU mean reversion (120-day window) on the 12 large caps, IBKR daily,
    # 2023-2024 only: the OU fit is redone per ticker on every bar. Its
    # inverse-vol weights move a little every day, so bands are tried too.
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", REAL_TICKERS, "1d").dropna()
    start = ohlcv.index[np.searchsorted(ohlcv.index, pd.Timestamp("2023-01-01"))]
    ohlcv = ohlcv.loc[ohlcv.index >= ohlcv.index[ohlcv.index.get_loc(start) - 130]]
    settings = {**_every({"1d": 1, "5d": 5, "21d": 21}),
                "band 1%": {"rebalanceBand": 0.01}, "band 2%": {"rebalanceBand": 0.02}}
    _rebalancing_search(ohlcv, start, {"OU 120d": lambda: MeanReversion(window=120)}, settings, 252,
                        "Mean reversion rebalancing, 12 large caps IBKR daily 2023-2024",
                        "rebalancing_meanReversion_ibkr.png", transactionCostRate=0.0005)
