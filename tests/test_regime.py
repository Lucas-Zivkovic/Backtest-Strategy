"""HMM market regimes (strategies.py): state order, causal filtering."""
import numpy as np
import pandas as pd
import pytest

from strategies import changingRegime, filteredRegimeProbabilities, fitHMM


def _two_regimes(n=3000, seed=1):
    # daily returns at 0.5% vol, with two stressed blocks at 2% vol
    rng = np.random.default_rng(seed)
    vol = np.full(n, 0.005)
    vol[1200:1400] = 0.02
    vol[2300:2500] = 0.02
    dates = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(rng.normal(0, 1, n) * vol, index=dates), vol > 0.01


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fitHMM_state0IsTheCalmRegime(seed):
    # whatever order the EM ends in, state 0 has the lowest variance
    returns, stressed = _two_regimes()
    model = fitHMM(returns.values.reshape(-1, 1) * 100, random_state=seed)
    assert model.covars_[0, 0, 0] < model.covars_[1, 0, 0]
    assert np.sqrt(model.covars_[0, 0, 0]) == pytest.approx(0.5, abs=0.1)
    assert np.sqrt(model.covars_[1, 0, 0]) == pytest.approx(2.0, abs=0.4)
    # the transition matrix follows the states: both regimes are persistent
    assert np.diag(model.transmat_).min() > 0.9
    labels = model.predict(returns.values.reshape(-1, 1) * 100)
    assert (labels == stressed).mean() > 0.95


def test_filteredRegimeProbabilities_findsTheStressWithoutLookAhead():
    returns, stressed = _two_regimes()
    features = (returns * 100).to_frame("r")
    prob = filteredRegimeProbabilities(features, minTrain=1000, refitEvery=500)
    assert prob.iloc[:1000].isna().all().all()
    assert np.allclose(prob.dropna().sum(axis=1), 1)
    stress = prob["state1"]
    # the fit at 1000 has only seen calm days, so its two states split the
    # calm regime and the first stressed block is not recognized. Refitted at
    # 1500 and 2000 on data with a stressed block, a few days into the next
    # one the filter is sure of it
    assert stress.iloc[2310:2500].mean() > 0.8
    assert stress[~stressed].iloc[1500:].mean() < 0.1
    # no look-ahead: cutting the data leaves the earlier probabilities unchanged
    partial = filteredRegimeProbabilities(features.iloc[:1350], minTrain=1000, refitEvery=500)
    pd.testing.assert_frame_equal(partial, prob.iloc[:1350])


def test_changingRegime_labelsTheVolatileStateOne():
    # stressed blocks in the training part (first 80%) and in the test part
    n = 2001
    vol = np.full(n, 0.005)
    vol[300:500] = 0.02
    vol[1700:1800] = 0.02
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2010-01-01", periods=n)
    prices = pd.DataFrame({"Adj Close": 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * vol))}, index=dates)
    before = prices.copy()
    test = changingRegime(prices)
    pd.testing.assert_frame_equal(prices, before)  # the input is left alone
    assert test.index[0] == dates[1601]  # 2000 returns: 1600 to train, 400 to test
    stressedDates = dates[1700:1800]
    assert test.loc[stressedDates, "market_regime"].mean() > 0.8
    assert test["market_regime"].drop(stressedDates).mean() < 0.1
