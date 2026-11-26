import pandas as pd
import numpy as np
import statsmodels.api as sm
from hmmlearn.hmm import GaussianHMM

import DataLoader

def momentum(prices:pd.Series,skipMonths:int=1,lookbackMonth:int=12,tradingDayPerMonth:int=21)-> pd.Series:
    skipdays = skipMonths*tradingDayPerMonth
    tradeDays = tradingDayPerMonth*lookbackMonth

    skip = prices.shift(skipdays)
    trade = prices.shift(skipdays+tradeDays)

    result = skip/trade - 1.0
    return result

def logReturn(data:pd.Series)-> pd.Series:
    data['returns'] = np.log(data['Adj Close'])-np.log(data['Adj Close'].shift(1))
    data.dropna(inplace=True)

def trainTestSet(data:pd.Series,pourcentage:float=0.80)-> tuple[pd.Series,pd.Series]:
    n = len(data)
    train = data.iloc[:int(n*pourcentage)]
    test = data.iloc[int(n*pourcentage):]
    return train,test

def changingRegime(data:pd.DataFrame)-> pd.DataFrame:
    """HMM regime of each date of the last 20% of `data`, fitted on the first
    80%. State 0 is the calmest (lowest return variance), the last state the
    most volatile. Viterbi decoding uses the whole test sequence, so the
    labels look ahead: fine to describe the past, not to trade (see
    filteredRegimeProbabilities)."""
    data = data.copy()
    logReturn(data)
    train,test = trainTestSet(data)
    test = test.copy()
    hmm_model = fitHMM(train[['returns']].values)
    test['market_regime'] = hmm_model.predict(test[['returns']].values)
    return test

def marketRegime(data:pd.DataFrame)-> tuple[pd.DataFrame,pd.DataFrame]:
    market = changingRegime(data)
    extreme_regime = market.loc[market['market_regime'] == 1]
    normal_regime = market.loc[market['market_regime'] == 0]
    return extreme_regime,normal_regime

def HMM(n_components:int=2,covariance_type:str='full',random_state:int=0)-> GaussianHMM:
    return GaussianHMM(n_components=n_components,covariance_type=covariance_type,n_iter=1000,
                       random_state=random_state)

def fitHMM(X:np.ndarray,n_components:int=2,random_state:int=0)-> GaussianHMM:
    """Gaussian HMM fitted on X (rows: dates, columns: features), with its
    states sorted by the variance of the first feature: state 0 is the
    calmest. hmmlearn numbers the states in whatever order the EM ends in,
    so without sorting "state 1" is the volatile regime only by chance."""
    model = HMM(n_components=n_components,random_state=random_state)
    model.fit(X)
    order = np.argsort(model.covars_[:,0,0])
    covars = model.covars_[order]
    model.startprob_ = model.startprob_[order]
    model.transmat_ = model.transmat_[order][:,order]
    model.means_ = model.means_[order]
    model.covars_ = covars
    return model

def _logEmission(model:GaussianHMM,X:np.ndarray)-> np.ndarray:
    # log density of each row of X under each state's Gaussian
    from scipy.stats import multivariate_normal
    return np.column_stack([multivariate_normal(model.means_[k],model.covars_[k],allow_singular=True).logpdf(X)
                            .reshape(len(X)) for k in range(model.n_components)])

def filteredRegimeProbabilities(features:pd.DataFrame,minTrain:int=1000,refitEvery:int=252,
                                n_components:int=2,random_state:int=0)-> pd.DataFrame:
    """Probability of each regime on each date, from the data up to that date
    only (forward filter, no smoothing), so it can be traded.

    Every `refitEvery` dates from `minTrain` on, the HMM is refitted on all
    the rows before (expanding window), states sorted calm to volatile. Each
    date then updates P(state | features up to today) with the forward
    recursion p_t ∝ (p_{t-1} T) * density(x_t). NaN before the first fit.
    Columns: state0 (calmest) ... stateK."""
    X = features.values
    n = len(X)
    out = np.full((n,n_components),np.nan)
    model,p = None,None
    for i in range(n):
        if i >= minTrain and (i - minTrain) % refitEvery == 0:
            model = fitHMM(X[:i],n_components,random_state)
            if p is None:
                p = model.startprob_
        if model is None:
            continue
        logb = _logEmission(model,X[i:i+1])[0]
        prior = p @ model.transmat_
        post = prior*np.exp(logb - logb.max())
        p = post/post.sum() if post.sum() > 0 else prior
        out[i] = p
    return pd.DataFrame(out,index=features.index,columns=[f"state{k}" for k in range(n_components)])

def famaFrenchRegression(tickers:list, startDate:str, endDate:str):
    """Regress a ticker's daily excess returns on the Fama-French 5 factors + momentum."""
    prices = DataLoader.getData(startDate, endDate, tickers, "1d")
    logReturn(prices)
    returns = prices['returns'] * 100

    ff = DataLoader.getFamaFrenchData(startDate, endDate)

    merged = pd.concat([returns, ff], axis=1, join='inner')
    excess_return = merged['returns'] - merged['RF']
    factors = sm.add_constant(merged[['Mkt-RF', 'SMB', 'HML','RMW','CMA', 'Mom']])

    model = sm.OLS(excess_return, factors).fit()
    return model