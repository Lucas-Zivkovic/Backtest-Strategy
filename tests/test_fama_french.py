"""Fama-French factor data and regressions."""
import os

import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import strategies

from tests.common import plotDir


# Date range with Fama-French factors, AAPL and ^GSPC already in the data
# cache, so the Fama-French tests on real data do not need the network.
FF_START, FF_END = "2011-01-01", "2026-08-01"


FF_FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


@pytest.mark.realdata
def test_famaFrenchData_on_real_data():
    # Daily 5 factors + momentum, in percent: complete, sorted, plausible
    # magnitudes, and the market factor is the market (^GSPC daily returns).
    ff = DataLoader.getFamaFrenchData(FF_START, FF_END)

    assert list(ff.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"]
    assert not ff.isna().any().any()
    assert ff.index.is_monotonic_increasing and ff.index.is_unique
    assert ff.index[0] >= pd.Timestamp(FF_START) and ff.index[-1] <= pd.Timestamp(FF_END)

    # percent per day: the market moves about 1% a day, the risk-free rate
    # is a few hundredths of a percent and never negative
    assert 0.5 < ff["Mkt-RF"].std() < 2.0
    assert ((ff["RF"] >= 0) & (ff["RF"] < 0.1)).all()
    assert (ff[FF_FACTORS].abs() < 25).all().all()

    spx = DataLoader.getData(FF_START, "2026-08-02", ["^GSPC"], "1d")["Close"].pct_change() * 100
    market = pd.concat([ff["Mkt-RF"] + ff["RF"], spx], axis=1, join="inner").dropna()
    assert len(market) > 0.95 * len(ff)
    assert market.corr().iloc[0, 1] > 0.95


def test_famaFrenchRegression_recovers_synthetic_loadings(monkeypatch):
    # Synthetic factors and a stock built from known loadings: the regression
    # must give them back. DataLoader is replaced, so no data is downloaded.
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=1500)
    stds = {"Mkt-RF": 1.0, "SMB": 0.6, "HML": 0.7, "RMW": 0.5, "CMA": 0.4, "Mom": 0.9}
    ff = pd.DataFrame({f: rng.normal(0, sd, len(dates)) for f, sd in stds.items()}, index=dates)
    ff["RF"] = 0.01
    loadings = {"const": 0.02, "Mkt-RF": 1.2, "SMB": 0.5, "HML": -0.3, "RMW": 0.2, "CMA": -0.1, "Mom": 0.4}

    # famaFrenchRegression regresses 100 * log returns minus RF on the factors
    excess = loadings["const"] + sum(loadings[f] * ff[f] for f in FF_FACTORS) + rng.normal(0, 0.3, len(dates))
    logReturns = (excess + ff["RF"]) / 100
    logReturns.iloc[0] = 0.0  # first return is dropped by logReturn()
    prices = pd.DataFrame({"Adj Close": 100 * np.exp(logReturns.cumsum())}, index=dates)

    monkeypatch.setattr(DataLoader, "getData", lambda *args, **kwargs: prices.copy())
    monkeypatch.setattr(DataLoader, "getFamaFrenchData", lambda *args, **kwargs: ff)
    model = strategies.famaFrenchRegression(["SYNTH"], "2015-01-01", "2021-01-01")

    assert list(model.params.index) == ["const"] + FF_FACTORS
    assert model.nobs == len(dates) - 1
    for name, value in loadings.items():
        assert abs(model.params[name] - value) < 0.03, name
    assert model.rsquared > 0.9


@pytest.mark.realdata
def test_famaFrenchRegression_on_real_data():
    # AAPL on the 5 factors + momentum, 2011-2026: a large-cap growth stock
    # should load about 1 on the market, negatively on value (HML), and the
    # factors should explain a good part of its daily moves.
    model = strategies.famaFrenchRegression(["AAPL"], FF_START, FF_END)
    ff = DataLoader.getFamaFrenchData(FF_START, FF_END)
    print(f"\n{model.summary()}")

    assert list(model.params.index) == ["const"] + FF_FACTORS
    assert model.nobs > 0.95 * len(ff)
    assert 0.8 < model.params["Mkt-RF"] < 1.6
    assert model.params["HML"] < 0
    assert model.rsquared > 0.3
    assert abs(model.params["const"]) < 0.1  # daily alpha, in percent

    _plot_fama_french(ff, model, "AAPL", "famaFrench_realData.png")


def _plot_fama_french(ff: pd.DataFrame, model, ticker, filename):
    # Left: growth of $1 in each factor portfolio. Right: the ticker's
    # loadings with their 95% confidence intervals, alpha annualized.
    fig, (ax_fac, ax_beta) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.4, 1]})

    for factor in FF_FACTORS:
        ax_fac.plot(ff.index, (1 + ff[factor] / 100).cumprod(), label=factor, linewidth=1)
    ax_fac.set_yscale("log")
    ax_fac.set_title("Fama-French factors: growth of $1 (log scale)")
    ax_fac.legend(loc="upper left", fontsize=9)

    betas = model.params[FF_FACTORS]
    errors = (model.conf_int().loc[FF_FACTORS, 1] - betas).values
    ax_beta.bar(FF_FACTORS, betas.values, yerr=errors, capsize=4,
                color=["tab:blue" if b >= 0 else "tab:red" for b in betas])
    ax_beta.axhline(0, color="black", linewidth=0.6)
    alpha = model.params["const"] * 252
    ax_beta.set_title(f"{ticker} loadings (95% CI), R² {model.rsquared:.2f}, "
                      f"alpha {alpha:.1f}%/yr (t = {model.tvalues['const']:.1f})")

    fig.tight_layout()
    out_path = os.path.join(plotDir(), filename)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    assert os.path.exists(out_path)
