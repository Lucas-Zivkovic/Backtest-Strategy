"""Portfolio combiners: Uniform, InvVol, RiskParity."""
import DataLoader
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from Strategies.CrossSectionalMomentumStrategy import CrossSectionalMomentumStrategy
from Strategies.MeanReversion import MeanReversion
from Strategies.PairTrading import PairTrading
from Strategies.PortfolioCombiner.CalibratedCombiner import CalibratedCombiner
from Strategies.PortfolioCombiner.InvVol import InvVol
from Strategies.PortfolioCombiner.RiskParity import RiskParity
from Strategies.PortfolioCombiner.Uniform import Uniform

from tests.common import REAL_TICKERS, InMemoryDataSource, _liquid_universe, _plot_backtest


@pytest.mark.realdata
def test_backtestEngine_on_real_data_uniformCombiner():
    # Uniform 1/n blend of cross-sectional 12-1 momentum and OU mean reversion.
    # MeanReversion recalibrates per step, so like its own test we only backtest
    # the last 200 days; that start is well past momentum's 273-day warmup.
    ohlcv = DataLoader.getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "1d").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index
    warmup = len(dates) - 100

    strategy = Uniform([
        CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12),
        MeanReversion(window=120),
    ])
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
    results = engine.run(dates[warmup], dates[-1])

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.costs) == n_steps
    assert len(engine.positions) == n_steps
    assert all(c >= 0 for c in engine.costs)

    # each sub-book has gross <= 1 and the blend is not renormalized, so a
    # flat sub-strategy leaves its 1/2 in cash instead of levering the other
    gross = engine.positions.abs().sum(axis=1)
    assert (gross <= 1.0 + 1e-9).all()

    period_returns = close.pct_change()
    for i, date in enumerate(step_dates):
        expected_gross = float((engine.positions.iloc[i] * period_returns.loc[date]).sum())
        assert np.isclose(results.iloc[i], expected_gross - engine.costs.iloc[i])

    _plot_backtest(
        step_dates, results, engine.costs, engine.metrics,
        f"BacktestEngine — uniform momentum + mean reversion on {len(REAL_TICKERS)} large-caps",
        "backtestEngine_uniform_realData.png",
    )


@pytest.mark.realdata
def test_backtestEngine_on_real_data_invVolCombiner():
    strategy = _backtest_calibrated_combiner(InvVol, "inverse-vol", "backtestEngine_invVol_realData.png")

    vol = strategy.strategyMetrics.loc["activeVolatility"]
    traded = vol > 0
    weights = strategy.weights()
    # inverse-vol: weight * vol is the same constant for every strategy that traded
    assert np.allclose(weights[traded] * vol[traded], (weights[traded] * vol[traded]).iloc[0])


@pytest.mark.realdata
def test_backtestEngine_on_real_data_riskParityCombiner():
    strategy = _backtest_calibrated_combiner(RiskParity, "risk parity", "backtestEngine_riskParity_realData.png")

    # every strategy that traded carries the same share of the combined risk
    shares = strategy.riskContributions[strategy.weights() > 0]
    assert np.allclose(shares, 1 / len(shares), atol=1e-4)


def test_riskParity_accounts_for_correlation():
    # A and B are near-duplicates (correlation ~0.96), C is independent with
    # the same vol, D never trades. InvVol ignores correlation and gives A, B,
    # C a third each, i.e. two thirds of the risk to the A/B bet. RiskParity
    # cuts A and B so that each of the three carries a third of the risk.
    rng = np.random.default_rng(0)
    n = 2000
    common = rng.normal(0, 0.01, n)
    returns = pd.DataFrame({
        "A": common + rng.normal(0, 0.002, n),
        "B": common + rng.normal(0, 0.002, n),
        "C": rng.normal(0, 0.0102, n),
        "D": np.zeros(n),
    })

    combiner = RiskParity([], "2020-01-01", "2020-12-31")
    weights = combiner.computeWeights(returns, None)

    assert np.isclose(weights.sum(), 1.0)
    assert weights["D"] == 0.0
    assert weights["C"] > weights["A"] + 0.05 and weights["C"] > weights["B"] + 0.05
    assert np.allclose(combiner.riskContributions[["A", "B", "C"]], 1 / 3, atol=1e-4)


# Variants of the 4h combiner test. base: 100 calibration + 100 evaluated
# days. Mean reversion rarely enters there (its ADF test must pass at 1% on
# 240 bars), so the combiners mostly scale the momentum book: longWindows
# gives it a year each, looseADF lets it enter at 5%, pairTrading blends
# momentum with pair trading instead.
COMBINER_VARIANTS = {
    "base": {"days": 100, "second": "meanReversion", "pValueMax": 0.01},
    "longWindows": {"days": 252, "second": "meanReversion", "pValueMax": 0.01},
    "looseADF": {"days": 100, "second": "meanReversion", "pValueMax": 0.05},
    "pairTrading": {"days": 252, "second": "pairTrading"},
}


@pytest.mark.realdata
@pytest.mark.parametrize("variant", list(COMBINER_VARIANTS))
@pytest.mark.parametrize("combinerCls", [Uniform, InvVol, RiskParity], ids=["uniform", "invVol", "riskParity"])
def test_portfolioCombiner_on_ibkr_4h(combinerCls, variant):
    # The three combiners on IBKR 4h bars (2 a day), blending cross-sectional
    # 12-1 momentum with OU mean reversion (or pair trading), the daily
    # settings converted to bars: 21 * 2 bars a month, a 120-day OU window
    # of 240 bars. The calibrated combiners weight the strategies on the
    # `days` days before the evaluated last `days` days of 2022; Uniform is
    # scored on the same last `days` days. Pair trading: the 66 pairs of
    # REAL_TICKERS are candidates, re-selected every quarter on the year before.
    settings = COMBINER_VARIANTS[variant]
    barsPerDay = 2
    ohlcv = IBKRLoader().getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "4h").dropna()
    dates = ohlcv.index
    n = settings["days"] * barsPerDay
    if settings["second"] == "meanReversion":
        second = MeanReversion(window=120 * barsPerDay, pValueMax=settings["pValueMax"])
    else:
        second = PairTrading(numberPair=3, formationDays=252 * barsPerDay, refitDays=63 * barsPerDay,
                             groups=pd.Series("large-caps", index=REAL_TICKERS))
    strategies = [
        CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12, tradingDayPerMonth=21 * barsPerDay),
        second,
    ]
    periodsPerYear = 252 * barsPerDay
    if combinerCls is Uniform:
        strategy = Uniform(strategies)
    else:
        strategy = combinerCls(strategies, dates[-2 * n], dates[-n - 1],
                               transactionCostRate=0.0005, periodsPerYear=periodsPerYear)
    engine = _backtest_combiner(
        strategy, ohlcv, n, periodsPerYear,
        f"BacktestEngine — {combinerCls.__name__} momentum + {settings['second']} ({variant}) on "
        f"{len(REAL_TICKERS)} large-caps, IBKR 4h bars, last {settings['days']} days of 2022",
        f"backtestEngine_{combinerCls.__name__}_{variant}_ibkr4h.png",
    )
    metrics = engine.metrics["value"]
    weights = ", ".join(f"{k} {v:.1%}" for k, v in strategy.weights().items())
    print(f"\nRESULT {variant} {combinerCls.__name__}: weights {weights}; total return "
          f"{metrics['totalReturn']:.2%}, Sharpe {metrics['sharpeRatio']:.2f}, "
          f"vol {metrics['annualizedVolatility']:.2%}, max drawdown {metrics['maxDrawdown']:.2%}")
    if isinstance(strategy, CalibratedCombiner):
        print(f"calibration activeDays: {strategy.strategyMetrics.loc['activeDays'].round(3).to_dict()}")

    if combinerCls is InvVol:
        vol = strategy.strategyMetrics.loc["activeVolatility"]
        traded = vol > 0
        weights = strategy.weights()
        assert np.allclose(weights[traded] * vol[traded], (weights[traded] * vol[traded]).iloc[0])
    if combinerCls is RiskParity:
        shares = strategy.riskContributions[strategy.weights() > 0]
        assert np.allclose(shares, 1 / len(shares), atol=1e-4)


@pytest.mark.realdata
@pytest.mark.parametrize("rebalance", ["4h", "1d", "1w"])
@pytest.mark.parametrize("combinerCls", [Uniform, InvVol, RiskParity], ids=["uniform", "invVol", "riskParity"])
def test_portfolioCombiner_on_sp500_ibkr_4h(combinerCls, rebalance):
    # The three combiners on the S&P 500 with IBKR 4h bars of 2025 (2 a day),
    # blending cross-sectional momentum and pair trading by sub-industry.
    # One year of data, so momentum is 3-1 (3 months, skipping the last
    # one) instead of 12-1. Mean reversion is left out: its OU fit per
    # ticker per bar would take ~8 s a bar on ~500 tickers. The calibrated
    # combiners weight the strategies on July-September and are scored on
    # October-December, like Uniform. Pair trading: 10 pairs re-selected
    # every month on the quarter before. The book trades every 4h bar, every
    # day (2 bars) or every week (10 bars), in the calibration too.
    barsPerDay = 2
    every = {"4h": 1, "1d": barsPerDay, "1w": 5 * barsPerDay}[rebalance]
    constituents = DataLoader.getSP500Constituents()
    ohlcv = IBKRLoader().getOHLCV("2025-01-01", "2026-01-01", list(constituents["Symbol"]), "4h")
    dates = ohlcv.index
    n = 63 * barsPerDay
    ohlcv = _liquid_universe(ohlcv, dates[-2 * n])
    strategies = [
        CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=3, tradingDayPerMonth=21 * barsPerDay),
        PairTrading(numberPair=10, formationDays=63 * barsPerDay, refitDays=21 * barsPerDay,
                    groups=constituents.set_index("Symbol")["SubIndustry"]),
    ]
    periodsPerYear = 252 * barsPerDay
    if combinerCls is Uniform:
        strategy = Uniform(strategies)
    else:
        strategy = combinerCls(strategies, dates[-2 * n], dates[-n - 1],
                               transactionCostRate=0.0005, periodsPerYear=periodsPerYear, rebalanceEvery=every)
    engine = _backtest_combiner(
        strategy, ohlcv, n, periodsPerYear,
        f"BacktestEngine — {combinerCls.__name__} 3-1 momentum + pair trading on "
        f"{len(ohlcv.columns.get_level_values(0).unique())} S&P 500 stocks, IBKR 4h bars, Oct-Dec 2025, "
        f"traded every {rebalance}",
        f"backtestEngine_{combinerCls.__name__}_sp500_ibkr4h_every{rebalance}.png",
        rebalanceEvery=every,
    )
    metrics = engine.metrics["value"]
    weights = ", ".join(f"{k} {v:.1%}" for k, v in strategy.weights().items())
    print(f"\nRESULT sp500 {combinerCls.__name__} every {rebalance}: weights {weights}; "
          f"costs {engine.costs.sum():.2%}, total return "
          f"{metrics['totalReturn']:.2%}, Sharpe {metrics['sharpeRatio']:.2f}, "
          f"vol {metrics['annualizedVolatility']:.2%}, max drawdown {metrics['maxDrawdown']:.2%}")
    if isinstance(strategy, CalibratedCombiner):
        print(f"calibration activeDays: {strategy.strategyMetrics.loc['activeDays'].round(3).to_dict()}")
        print(f"calibration totalReturn: {strategy.strategyMetrics.loc['totalReturn'].round(4).to_dict()}")

    if combinerCls is InvVol:
        vol = strategy.strategyMetrics.loc["activeVolatility"]
        traded = vol > 0
        weights = strategy.weights()
        assert np.allclose(weights[traded] * vol[traded], (weights[traded] * vol[traded]).iloc[0])
    if combinerCls is RiskParity:
        shares = strategy.riskContributions[strategy.weights() > 0]
        assert np.allclose(shares, 1 / len(shares), atol=1e-4)


def _backtest_calibrated_combiner(combiner_cls, label, filename):
    # Blend of cross-sectional 12-1 momentum and OU mean reversion. Weights
    # come from backtesting each sub-strategy alone on a calibration window
    # that ends strictly before the evaluated backtest starts, so the
    # combination never sees the returns it is scored on. Both windows are
    # 100 days because MeanReversion recalibrates per step.
    ibkr = IBKRLoader()
    ohlcv = ibkr.getOHLCV("2023-01-01", "2026-01-01", REAL_TICKERS, "1h").dropna()
    dates = ohlcv.index
    strategy = combiner_cls(
        [CrossSectionalMomentumStrategy(skipMonths=1, lookbackMonth=12), MeanReversion(window=120)],
        dates[-200], dates[-101], transactionCostRate=0.0005,
    )
    _backtest_combiner(
        strategy, ohlcv, 100, 252,
        f"BacktestEngine — {label} momentum + mean reversion on {len(REAL_TICKERS)} large-caps",
        filename,
    )
    return strategy


def _backtest_combiner(strategy, ohlcv, n, periodsPerYear, title, filename, **engineKwargs):
    # Backtests a combiner on the last n bars. A CalibratedCombiner is first calibrated on its
    # window, which must end before those n bars: trading inside it is refused.
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index
    warmup = len(dates) - n
    data_source = InMemoryDataSource(ohlcv)

    if isinstance(strategy, CalibratedCombiner):
        strategyMetrics = strategy.calibrate(data_source)
        assert list(strategyMetrics.columns) == strategy.strategyNames()
        assert len(strategy.strategyReturns) == np.searchsorted(dates, strategy.end, side="right") - \
            np.searchsorted(dates, strategy.start)
        assert strategy.end < dates[warmup]
        # trading inside the calibration window is refused
        with pytest.raises(ValueError, match="Look-ahead"):
            BacktestEngine(strategy, data_source).run(strategy.end, strategy.end)
    assert np.isclose(strategy.weights().sum(), 1.0)
    assert (strategy.weights() >= 0).all()

    engine = BacktestEngine(strategy, data_source, transactionCostRate=0.0005, periodsPerYear=periodsPerYear,
                            **engineKwargs)
    results = engine.run(dates[warmup], dates[-1])

    step_dates = dates[warmup:]
    assert len(results) == n
    assert len(engine.costs) == n
    assert len(engine.positions) == n
    assert all(c >= 0 for c in engine.costs)

    # each sub-book has gross <= 1 and the blend is not renormalized, so a
    # flat sub-strategy leaves its share in cash instead of levering the other
    gross = engine.positions.abs().sum(axis=1)
    assert (gross <= 1.0 + 1e-9).all()

    period_returns = close.pct_change()
    for i, date in enumerate(step_dates):
        expected_gross = float((engine.positions.iloc[i] * period_returns.loc[date]).sum())
        assert np.isclose(results.iloc[i], expected_gross - engine.costs.iloc[i])

    _plot_backtest(step_dates, results, engine.costs, engine.metrics, title, filename)
    return engine
