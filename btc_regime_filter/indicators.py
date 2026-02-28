import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, min_periods=span, adjust=False).mean()


def rolling_max_drawdown(series: pd.Series, window: int) -> pd.Series:
    rolling_max = series.rolling(window=window, min_periods=1).max()
    drawdown = (series - rolling_max) / rolling_max * 100
    return drawdown


def realized_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    return returns.rolling(window=window).std() * np.sqrt(365)


def rolling_return(series: pd.Series, window: int) -> pd.Series:
    return series.pct_change(periods=window)


def roc(series: pd.Series, window: int) -> pd.Series:
    return series.pct_change(periods=window) * 100


def vol_percentile(returns: pd.Series, vol_window: int = 30,
                   rank_window: int = 365) -> pd.Series:
    vol = returns.rolling(vol_window).std() * np.sqrt(365)
    return vol.rolling(rank_window, min_periods=60).apply(
        lambda x: (x[-1] > x[:-1]).mean(), raw=True
    )


def vol_target_scalar(returns: pd.Series, target_vol: float = 0.60,
                      window: int = 30, max_scalar: float = 1.5) -> pd.Series:
    """Position scalar to target a specific portfolio volatility.
    target_vol=0.60 is BTC's long-run median annualized vol.
    Capped at max_scalar to prevent leverage."""
    rv = returns.rolling(window).std() * np.sqrt(365)
    scalar = target_vol / rv
    return scalar.clip(upper=max_scalar).fillna(1.0)


def bayesian_regime_prob(close: pd.Series, ema_slow: pd.Series,
                         ema_fast: pd.Series, momentum: pd.Series,
                         vol_pctl: pd.Series,
                         decay: float = 0.95) -> pd.Series:
    """Bayesian posterior probability of bull regime.

    Instead of binary 0/1 regime switches, outputs a smooth 0-1
    probability that transitions gradually. Uses:
    - Prior: exponentially decayed previous posterior
    - Likelihood: sigmoid of composite score from 4 signals

    decay=0.95 is standard exponential smoothing (~20-day half-life).
    """
    prob = pd.Series(0.5, index=close.index)

    for i in range(1, len(close)):
        if pd.isna(ema_slow.iloc[i]) or pd.isna(ema_fast.iloc[i]):
            prob.iloc[i] = prob.iloc[i - 1]
            continue

        # Composite score: sum of binary signals mapped to [-2, +2]
        score = 0.0
        if close.iloc[i] > ema_slow.iloc[i]:
            score += 1.0
        else:
            score -= 1.0

        if ema_fast.iloc[i] > ema_slow.iloc[i]:
            score += 0.5
        else:
            score -= 0.5

        if not pd.isna(momentum.iloc[i]) and momentum.iloc[i] > 0:
            score += 0.5
        elif not pd.isna(momentum.iloc[i]):
            score -= 0.5

        if not pd.isna(vol_pctl.iloc[i]) and vol_pctl.iloc[i] <= 0.75:
            score += 0.3
        elif not pd.isna(vol_pctl.iloc[i]):
            score -= 0.3

        # Sigmoid likelihood
        likelihood = 1.0 / (1.0 + np.exp(-2.0 * score))

        # Bayesian update
        prior = decay * prob.iloc[i - 1] + (1 - decay) * 0.5
        numerator = likelihood * prior
        denominator = likelihood * prior + (1 - likelihood) * (1 - prior)
        if denominator < 1e-10:
            prob.iloc[i] = prior
        else:
            prob.iloc[i] = numerator / denominator

    return prob


def kelly_lite_fraction(returns: pd.Series, position: pd.Series,
                        window: int = 90, fraction: float = 0.5) -> pd.Series:
    """Half-Kelly position sizing based on rolling signal performance.

    Estimates the strategy's recent edge and sizes accordingly.
    fraction=0.5 (half-Kelly) is the universal conservative default,
    trading ~75% of Kelly's growth rate for ~50% of its variance.

    window=90 gives ~3 months of history, enough for stable estimates
    without being so long that it's stale.
    """
    strat_ret = position.shift(1) * returns
    rolling_mean = strat_ret.rolling(window, min_periods=30).mean() * 365
    rolling_var = strat_ret.rolling(window, min_periods=30).var() * 365

    kelly = rolling_mean / rolling_var
    kelly = kelly.clip(lower=0.0, upper=2.0)  # cap raw Kelly
    half_kelly = kelly * fraction

    return half_kelly.clip(upper=1.0).fillna(0.5)


def vol_regime_state(returns: pd.Series, window: int = 30) -> pd.Series:
    """Classify volatility into regimes.
    Thresholds at 40% and 80% annualized correspond roughly to
    the 25th and 75th percentile of BTC's historical vol distribution.
    Returns: 0=low, 1=medium, 2=high"""
    vol = returns.rolling(window).std() * np.sqrt(365)
    result = pd.Series(1, index=returns.index, dtype=int)  # default medium
    result[vol < 0.40] = 0
    result[vol > 0.80] = 2
    result[vol.isna()] = 1
    return result
