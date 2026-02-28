"""Advanced EMA-based regime strategies.

G1-G8: progressively more sophisticated position sizing using
vol targeting, Bayesian smoothing, Kelly lite, and vol regime persistence.
All use EMA(200) as base trend layer, no position cap.
"""
import numpy as np
import pandas as pd

from indicators import (ema, rolling_max_drawdown, realized_volatility,
                        roc, vol_percentile, vol_target_scalar,
                        bayesian_regime_prob, kelly_lite_fraction,
                        vol_regime_state)


def _rebalance(daily_signal: pd.Series, close: pd.Series,
               panic_dd: float = 15.0, panic_lb: int = 7) -> pd.Series:
    """Monthly entry, daily exit on drop or panic."""
    dd = rolling_max_drawdown(close, panic_lb)
    result = pd.Series(0.0, index=close.index)
    cur = 0.0
    prev_m = None
    for i, dt in enumerate(close.index):
        mk = (dt.year, dt.month)
        ns = daily_signal.iloc[i]
        if dd.iloc[i] <= -panic_dd:
            cur = 0.0
        elif ns < cur - 0.01:
            cur = ns
        elif mk != prev_m:
            cur = ns
        result.iloc[i] = cur
        prev_m = mk
    return result


def _ema_base(close):
    """Shared EMA computations."""
    ema200 = ema(close, 200)
    ema50 = ema(close, 50)
    returns = close.pct_change()
    mom20 = roc(close, 20)
    vpctl = vol_percentile(returns, 30, 365)
    return ema200, ema50, returns, mom20, vpctl


def strategy_g1(close: pd.Series) -> pd.Series:
    """EMA trend + vol targeting (60% target vol)."""
    ema200, ema50, returns, _, _ = _ema_base(close)
    vt = vol_target_scalar(returns, target_vol=0.60, window=30)

    pos = pd.Series(0.0, index=close.index)
    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        pa = close.iloc[i] > ema200.iloc[i]
        cu = ema50.iloc[i] > ema200.iloc[i]
        if pa and cu:
            pos.iloc[i] = min(vt.iloc[i], 1.0)
        elif pa:
            pos.iloc[i] = min(vt.iloc[i] * 0.5, 1.0)

    return _rebalance(pos, close)


def strategy_g2(close: pd.Series) -> pd.Series:
    """EMA + vol targeting + 20d momentum confirmation."""
    ema200, ema50, returns, mom20, _ = _ema_base(close)
    vt = vol_target_scalar(returns, target_vol=0.60, window=30)

    pos = pd.Series(0.0, index=close.index)
    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        pa = close.iloc[i] > ema200.iloc[i]
        cu = ema50.iloc[i] > ema200.iloc[i]
        mp = (not pd.isna(mom20.iloc[i])) and mom20.iloc[i] > 0

        if pa and cu and mp:
            pos.iloc[i] = min(vt.iloc[i], 1.0)
        elif pa and (cu or mp):
            pos.iloc[i] = min(vt.iloc[i] * 0.5, 1.0)

    return _rebalance(pos, close)


def strategy_g3(close: pd.Series) -> pd.Series:
    """Bayesian regime probability as position size."""
    ema200, ema50, returns, mom20, vpctl = _ema_base(close)
    prob = bayesian_regime_prob(close, ema200, ema50, mom20, vpctl)
    pos = prob.clip(lower=0.0, upper=1.0)
    pos[prob < 0.3] = 0.0
    return _rebalance(pos, close)


def strategy_g4(close: pd.Series) -> pd.Series:
    """Bayesian prob * vol target scalar."""
    ema200, ema50, returns, mom20, vpctl = _ema_base(close)
    prob = bayesian_regime_prob(close, ema200, ema50, mom20, vpctl)
    vt = vol_target_scalar(returns, target_vol=0.60, window=30)

    pos = (prob * vt).clip(upper=1.0)
    pos[prob < 0.3] = 0.0
    return _rebalance(pos, close)


def strategy_g5(close: pd.Series) -> pd.Series:
    """EMA trend + half-Kelly sizing based on rolling signal Sharpe."""
    ema200, ema50, returns, _, _ = _ema_base(close)

    raw_sig = pd.Series(0.0, index=close.index)
    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        pa = close.iloc[i] > ema200.iloc[i]
        cu = ema50.iloc[i] > ema200.iloc[i]
        if pa and cu:
            raw_sig.iloc[i] = 1.0
        elif pa:
            raw_sig.iloc[i] = 0.5

    kelly = kelly_lite_fraction(returns, raw_sig, window=90, fraction=0.5)
    pos = raw_sig * kelly
    return _rebalance(pos, close)


def strategy_g6(close: pd.Series) -> pd.Series:
    """Vol regime persistence gates entry strictness.

    Low vol (<40%): EMA alone sufficient for entry
    Medium vol (40-80%): need crossover confirmation
    High vol (>80%): need crossover + positive momentum
    """
    ema200, ema50, returns, mom20, _ = _ema_base(close)
    vr = vol_regime_state(returns, window=30)

    pos = pd.Series(0.0, index=close.index)
    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        pa = close.iloc[i] > ema200.iloc[i]
        cu = ema50.iloc[i] > ema200.iloc[i]
        mp = (not pd.isna(mom20.iloc[i])) and mom20.iloc[i] > 0
        vol_state = vr.iloc[i]

        if not pa:
            continue

        if vol_state == 0:  # low vol
            pos.iloc[i] = 1.0
        elif vol_state == 1:  # medium vol
            pos.iloc[i] = 1.0 if cu else 0.5
        else:  # high vol
            if cu and mp:
                pos.iloc[i] = 0.75
            elif cu or mp:
                pos.iloc[i] = 0.25

    return _rebalance(pos, close)


def strategy_g7(close: pd.Series) -> pd.Series:
    """Bayesian prob feeds Kelly as estimated P(win).

    Kelly fraction = P(win) * (odds+1 - 1) / odds
    Simplified: f = 2*P - 1 (for even-odds bet), scaled by half-Kelly.
    """
    ema200, ema50, returns, mom20, vpctl = _ema_base(close)
    prob = bayesian_regime_prob(close, ema200, ema50, mom20, vpctl)

    raw_kelly = (2 * prob - 1).clip(lower=0.0)
    half_kelly = raw_kelly * 0.5

    pos = half_kelly.clip(upper=1.0)
    pos[prob < 0.5] = 0.0
    return _rebalance(pos, close)


def strategy_g8(close: pd.Series) -> pd.Series:
    """Full stack: Bayesian * vol target * dual momentum + half re-entry + vol governor.

    Core layers (full confirmation):
    1. Bayesian regime probability (0-1 smooth, threshold 0.6)
    2. Vol target scalar (50% target, 25d window)
    3. Momentum gate (ROC20: >0 full, >-5 half)
    4. Fast momentum filter (ROC10: <-5 kills, <0 halves)

    Half re-entry: 30% position when price>EMA200 + ROC30>0 (catches trends early)
    Vol governor: scales down when realized vol > 0.5 annualized (protects in crashes)
    """
    ema200, ema50, returns, mom20, vpctl = _ema_base(close)
    prob = bayesian_regime_prob(close, ema200, ema50, mom20, vpctl)
    vt = vol_target_scalar(returns, target_vol=0.50, window=25)
    mom10 = roc(close, 10)
    mom30 = roc(close, 30)
    rv = returns.rolling(25).std() * np.sqrt(365)

    mom_gate = pd.Series(0.0, index=close.index)
    for i in range(len(close)):
        if not pd.isna(mom20.iloc[i]) and mom20.iloc[i] > 0:
            mom_gate.iloc[i] = 1.0
        elif not pd.isna(mom20.iloc[i]) and mom20.iloc[i] > -5:
            mom_gate.iloc[i] = 0.5

    pos = (prob * vt * mom_gate).clip(upper=1.0)
    pos[prob < 0.6] = 0.0

    for i in range(len(close)):
        if not pd.isna(mom10.iloc[i]) and mom10.iloc[i] < -5:
            pos.iloc[i] = 0.0
        elif not pd.isna(mom10.iloc[i]) and mom10.iloc[i] < 0:
            pos.iloc[i] *= 0.5

    # Half re-entry: when full signal is 0 but price>EMA200 and 30d trend positive
    for i in range(len(close)):
        if pos.iloc[i] > 0.01:
            continue
        if pd.isna(ema200.iloc[i]) or pd.isna(mom30.iloc[i]):
            continue
        if close.iloc[i] > ema200.iloc[i] and mom30.iloc[i] > 0:
            pos.iloc[i] = 0.3 * min(vt.iloc[i], 1.0)

    # Vol governor: scale down when realized vol exceeds 50% annualized
    for i in range(len(close)):
        if pd.isna(rv.iloc[i]):
            continue
        if rv.iloc[i] > 0.9:
            pos.iloc[i] *= 0.5 / rv.iloc[i]
        elif rv.iloc[i] > 0.5:
            pos.iloc[i] *= 1.0 - (rv.iloc[i] - 0.5) / (0.9 - 0.5) * 0.5

    return _rebalance(pos, close)


ALL_ADVANCED = {
    "G1: VolTarget": strategy_g1,
    "G2: VolTarget+Mom": strategy_g2,
    "G3: Bayesian": strategy_g3,
    "G4: Bayes+VolTgt": strategy_g4,
    "G5: Kelly Lite": strategy_g5,
    "G6: VolRegime+Mom": strategy_g6,
    "G7: Bayes+Kelly": strategy_g7,
    "G8: Full Stack": strategy_g8,
}
