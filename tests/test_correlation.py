"""Correlation of the S&P 500 stocks, sorted by hierarchical clustering."""
import os

import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from DataLoaders.IBKRLoader import IBKRLoader
from matplotlib.colors import TwoSlopeNorm
from scipy.cluster.hierarchy import fcluster, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from tests.common import _liquid_universe, plotDir

PERIOD = ("2015-01-01", "2025-01-01")
N_CLUSTERS = 11  # as many as GICS sectors, to compare them


def correlationClusters(returns: pd.DataFrame, nClusters: int):
    """Correlation matrix, its tickers in dendrogram order (Ward linkage
    on the distance sqrt(2 (1 - rho)), leaves ordered so that neighbours are
    alike), and each ticker's cluster once the tree is cut in `nClusters`."""
    corr = returns.corr()
    distance = np.sqrt(np.clip(2 * (1 - corr.values), 0, None))
    np.fill_diagonal(distance, 0)
    condensed = squareform(distance, checks=False)
    tree = optimal_leaf_ordering(linkage(condensed, method="ward"), condensed)
    labels = pd.Series(fcluster(tree, nClusters, criterion="maxclust"), index=corr.index)
    order = corr.index[_leaves(tree)]
    return corr.loc[order, order], labels.loc[order]


def _leaves(tree) -> list:
    from scipy.cluster.hierarchy import leaves_list
    return list(leaves_list(tree))


def withoutMarket(returns: pd.DataFrame) -> pd.DataFrame:
    """Residuals of each stock on the equal-weight market return (OLS beta)."""
    market = returns.mean(axis=1)
    beta = returns.apply(lambda r: r.cov(market)) / market.var()
    return returns - np.outer(market, beta)


def clusterSummary(corr: pd.DataFrame, clusters: pd.Series, sectors: pd.Series) -> pd.DataFrame:
    rows = []
    for c in pd.unique(clusters):
        members = clusters.index[clusters == c]
        block = corr.loc[members, members].values
        inside = block[~np.eye(len(members), dtype=bool)].mean() if len(members) > 1 else np.nan
        counts = sectors.loc[members].value_counts()
        rows.append({"cluster": c, "size": len(members), "mainSector": counts.index[0],
                     "purity": counts.iloc[0] / len(members), "meanCorrInside": inside,
                     "examples": ", ".join(members[:6])})
    return pd.DataFrame(rows).set_index("cluster")


@pytest.mark.realdata
def test_correlation_clusters_sp500_ibkr():
    # Daily returns 2015-2024 of the S&P 500 stocks traded every day (the
    # universe of the momentum grid). Raw returns are dominated by the
    # market (every pair is positively correlated); without it, the
    # clusters left are the industries.
    constituents = DataLoader.getSP500Constituents().set_index("Symbol")
    ohlcv = IBKRLoader().getOHLCV("2010-01-01", "2025-01-01", list(constituents.index), "1d")
    ohlcv = _liquid_universe(ohlcv, PERIOD[0])
    close = ohlcv.xs("Close", axis=1, level=1)
    returns = close.pct_change()
    returns = returns[(returns.index >= PERIOD[0]) & (returns.index < PERIOD[1])]
    sectors = constituents.loc[returns.columns, "Sector"]

    panels = {"raw returns": returns, "market removed": withoutMarket(returns)}
    results = {}
    for name, data in panels.items():
        corr, clusters = correlationClusters(data, N_CLUSTERS)
        summary = clusterSummary(corr, clusters, sectors)
        ari = adjusted_rand_score(sectors.loc[clusters.index], clusters)
        offDiagonal = corr.values[~np.eye(len(corr), dtype=bool)]
        print(f"\n{name}: mean pairwise correlation {offDiagonal.mean():.2f}, "
              f"agreement clusters vs GICS sectors (adjusted Rand) {ari:.2f}")
        print(summary.sort_values("size", ascending=False).to_string(
            float_format=lambda x: f"{x:.2f}", max_colwidth=50))
        results[name] = (corr, clusters, summary, ari)
        assert np.allclose(np.diag(corr.values), 1)

    folder = plotDir()
    for name, (corr, clusters, summary, _) in results.items():
        slug = name.replace(" ", "_")
        corr.to_csv(os.path.join(folder, f"correlation_{slug}_sp500_ibkr.csv"))
        summary.to_csv(os.path.join(folder, f"correlationClusters_{slug}_sp500_ibkr.csv"))
    _plot(results, len(returns.columns))


def _plot(results: dict, nTickers: int):
    # one heatmap per panel, tickers in dendrogram order; each cluster is
    # outlined and labelled with its main sector and the share of it
    fig, axes = plt.subplots(1, len(results), figsize=(10 * len(results), 10.5), layout="constrained")
    for ax, (name, (corr, clusters, summary, ari)) in zip(axes, results.items()):
        image = ax.imshow(corr.values, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
                          interpolation="nearest")
        # clusters are contiguous in the leaf order: outline each block
        boundaries = np.flatnonzero(clusters.values[1:] != clusters.values[:-1]) + 1
        starts = np.r_[0, boundaries]
        ends = np.r_[boundaries, len(clusters)]
        for start, end in zip(starts, ends):
            size = end - start
            ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), size, size, fill=False,
                                       edgecolor="#111111", linewidth=1.2))
            if size >= 5:
                row = summary.loc[clusters.iloc[start]]
                # right of the block near the top, left of it further down, so
                # labels stay inside the matrix
                right = start < len(clusters) / 2
                ax.annotate(f"{row['mainSector']} {row['purity']:.0%} (n={size})",
                            xy=(end - 0.5 if right else start - 0.5, start + size / 2),
                            xytext=(4 if right else -4, 0), textcoords="offset points",
                            fontsize=8, va="center", ha="left" if right else "right", color="#111111",
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, linewidth=0))
        ax.set_title(f"{name}: {N_CLUSTERS} clusters, agreement with GICS sectors "
                     f"(adjusted Rand) {ari:.2f}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{nTickers} stocks, ordered by hierarchical clustering")
    fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02, label="Correlation of daily returns")
    fig.suptitle(f"S&P 500 correlation matrix, IBKR daily returns {PERIOD[0][:4]}-{int(PERIOD[1][:4]) - 1}",
                 fontsize=14)
    out = os.path.join(plotDir(), "correlationClusters_sp500_ibkr.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    assert os.path.exists(out)
