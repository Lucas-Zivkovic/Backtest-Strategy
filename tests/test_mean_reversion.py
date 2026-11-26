"""MeanReversion (Ornstein-Uhlenbeck): real-data runs, interval and window searches."""
import DataLoader
import numpy as np
import pandas as pd
import pytest
from BacktestEngine import BacktestEngine
from DataLoaders.IBKRLoader import IBKRLoader
from Strategies.MeanReversion import MeanReversion

from tests.common import REAL_TICKERS, InMemoryDataSource, _interval_search, _plot_backtest, _plot_window_search


@pytest.mark.realdata
def test_meanReversion_interval_search_ibkr():
    # OU mean reversion on the same IBKR bars, best bar size by Sharpe (see
    # _interval_search). The OU window is the same 120 trading days for every
    # interval (120 times the bars per day), so the max half-life is 60 days
    # for all; only how often the fit is redone and the z-score checked
    # changes. OU calibration is per-step, per-ticker (~0.2 s a step), so
    # only the last 80 trading days are backtested: 2,160 steps in all.
    bars30m = IBKRLoader().getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "30m").dropna()
    days = bars30m.index.normalize().unique()
    _interval_search(
        bars30m, days[200],
        lambda barsPerDay: MeanReversion(window=120 * barsPerDay),
        "OU mean reversion", "meanReversion_intervalSearch_ibkr.png",
    )


@pytest.mark.realdata
def test_backtestEngine_on_real_data_meanReversion():
    # Same real-data setup as test_backtestEngine_on_real_data (reuses the
    # cached download), but with MeanReversion. Its signal() recalibrates an
    # OU process per ticker per step, which is expensive, so we keep the
    # universe and the number of steps small enough to run quickly.
    tickers = REAL_TICKERS
    ohlcv = DataLoader.getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "1d").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index

    window = 120
    warmup = 200  # skip the first 200 days (OU window of 120 + margin); backtests Oct 2015 - 2022

    strategy = MeanReversion(window=window)
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
    results = engine.run(dates[warmup], dates[-1])

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.costs) == n_steps
    assert len(engine.positions) == n_steps
    assert all(c >= 0 for c in engine.costs)

    period_returns = close.pct_change()
    for i, date in enumerate(step_dates):
        expected_gross = float((engine.positions.iloc[i] * period_returns.loc[date]).sum())
        assert np.isclose(results.iloc[i], expected_gross - engine.costs.iloc[i])

    _plot_backtest(
        step_dates, results, engine.costs,engine.metrics,
        f"BacktestEngine — OU mean reversion on {len(tickers)} large-caps",
        "backtestEngine_meanReversion_realData.png",
    )


@pytest.mark.realdata
def test_backtestEngine_on_real_data_meanReversion_ibkr():
    # Same real-data setup as test_backtestEngine_on_real_data (reuses the
    # cached download), but with MeanReversion. Its signal() recalibrates an
    # OU process per ticker per step, which is expensive, so we keep the
    # universe and the number of steps small enough to run quickly.
    tickers = REAL_TICKERS
    ibkr = IBKRLoader()
    ohlcv = ibkr.getOHLCV("2023-01-01", "2026-01-01", REAL_TICKERS, "1h").dropna()
    close = ohlcv.xs("Close", axis=1, level=1)
    dates = ohlcv.index

    window = 120
    warmup = 200  # skip the first 200 bars (OU window of 120 + margin), then backtest the rest of 2023-2025

    strategy = MeanReversion(window=window)
    engine = BacktestEngine(strategy, InMemoryDataSource(ohlcv), transactionCostRate=0.0005)
    results = engine.run(dates[warmup], dates[-1])

    n_steps = len(close) - warmup
    step_dates = dates[warmup:]
    assert len(results) == n_steps
    assert len(engine.costs) == n_steps
    assert len(engine.positions) == n_steps
    assert all(c >= 0 for c in engine.costs)

    period_returns = close.pct_change()
    for i, date in enumerate(step_dates):
        expected_gross = float((engine.positions.iloc[i] * period_returns.loc[date]).sum())
        assert np.isclose(results.iloc[i], expected_gross - engine.costs.iloc[i])

    _plot_backtest(
        step_dates, results, engine.costs,engine.metrics,
        f"BacktestEngine — OU mean reversion on {len(tickers)} large-caps",
        "backtestEngine_meanReversion_realData.png",
    )


@pytest.mark.realdata
def test_meanReversion_window_search():
    # Backtests MeanReversion for several OU calibration windows over the same
    # evaluation period and picks the window with the best Sharpe ratio. The
    # choice is in-sample: the best window is selected on the returns it is
    # scored on. OU calibration is per-step, per-ticker, so the period is kept
    # short; it must start after the largest window has enough history.
    ohlcv = DataLoader.getOHLCV("2015-01-01", "2023-01-01", REAL_TICKERS, "1d").dropna()
    dates = ohlcv.index
    data_source = InMemoryDataSource(ohlcv)

    windows = [30, 60, 90, 120, 180, 252]
    warmup = len(dates) - 200
    assert warmup > max(windows)
    step_dates = dates[warmup:]

    results, metrics = {}, {}
    for window in windows:
        engine = BacktestEngine(MeanReversion(window=window), data_source, transactionCostRate=0.0005)
        results[window] = engine.run(dates[warmup], dates[-1])
        metrics[window] = engine.metrics["value"]
        assert len(results[window]) == len(step_dates)
        assert all(c >= 0 for c in engine.costs)

    metrics = pd.DataFrame(metrics)  # rows: metric, columns: window
    best = metrics.loc["sharpeRatio"].idxmax()
    print(f"\n{metrics.to_string()}\nbest window (Sharpe): {best}")

    _plot_window_search(
        step_dates, results, metrics, best,
        f"MeanReversion window search on {len(REAL_TICKERS)} large-caps (best by Sharpe: {best})",
        "meanReversion_windowSearch.png",
    )
