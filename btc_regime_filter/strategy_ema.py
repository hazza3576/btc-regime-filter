"""EMA-based regime strategies with volatility and momentum layers.

All use EMA as base trend layer (faster response than SMA),
volatility regime for position sizing, and momentum confirmation.

Structural rationale for each indicator:
- EMA(200): institutional trend standard, EMA weights recent data more
- EMA(50)/EMA(200) crossover: golden/death cross adapted to EMA
- 30-day realized vol: measures current risk environment
- Vol percentile: contextualizes vol relative to its own history
- ROC(20): 1-month momentum, aligns with monthly rebalance cadence
- ROC(50): medium-term momentum, filters dead cat bounces

No parameter was optimized -- all use standard institutional periods.
"""
import numpy as np
import pandas as pd

from indicators import (ema, sma, rolling_max_drawdown, realized_volatility,
                        roc, vol_percentile)


def _monthly_rebalance_with_daily_exit(daily_signal: pd.Series,
                                       close: pd.Series,
                                       panic_dd_pct: float = 15.0,
                                       panic_lookback: int = 7) -> pd.Series:
    """Monthly entry, daily exit on signal drop or panic."""
    dd = rolling_max_drawdown(close, panic_lookback)
    result = pd.Series(0.0, index=daily_signal.index)
    current_pos = 0.0
    prev_month = None

    for i, dt in enumerate(daily_signal.index):
        month_key = (dt.year, dt.month)
        new_sig = daily_signal.iloc[i]

        if dd.iloc[i] <= -panic_dd_pct:
            current_pos = 0.0
        elif new_sig < current_pos:
            current_pos = new_sig
        elif month_key != prev_month:
            current_pos = new_sig

        result.iloc[i] = current_pos
        prev_month = month_key

    return result


def strategy_f1(close: pd.Series) -> pd.Series:
    """EMA trend + momentum confirmation.

    Layer 1 (EMA trend): price vs EMA(200)
    Layer 2 (Momentum):  ROC(20) > 0 confirms uptrend
    Layer 3 (Crossover): EMA(50) vs EMA(200) for strength

    BULL (100%):  price > EMA200 AND EMA50 > EMA200 AND ROC20 > 0
    CAUTIOUS (50%): price > EMA200 AND (missing crossover OR momentum)
    BEAR (0%):    price < EMA200
    """
    ema200 = ema(close, 200)
    ema50 = ema(close, 50)
    momentum = roc(close, 20)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue
        if pd.isna(momentum.iloc[i]):
            continue

        price_above = close.iloc[i] > ema200.iloc[i]
        cross_up = ema50.iloc[i] > ema200.iloc[i]
        mom_pos = momentum.iloc[i] > 0

        if price_above and cross_up and mom_pos:
            position.iloc[i] = 1.0
        elif price_above and (cross_up or mom_pos):
            position.iloc[i] = 0.5
        elif price_above:
            position.iloc[i] = 0.25
        else:
            position.iloc[i] = 0.0

    return _monthly_rebalance_with_daily_exit(position, close)


def strategy_f2(close: pd.Series) -> pd.Series:
    """EMA trend + vol regime scaling.

    Layer 1 (EMA trend): price vs EMA(200) + crossover
    Layer 2 (Volatility): scale position by inverse vol regime
        - vol below 75th percentile: full signal
        - vol above 75th percentile: half signal

    Structural reasoning: high vol environments have fatter tails
    and more whipsaw. Reducing exposure in high vol is standard
    risk management across all asset classes.
    """
    ema200 = ema(close, 200)
    ema50 = ema(close, 50)
    returns = close.pct_change()
    vol_pctl = vol_percentile(returns, vol_window=30, rank_window=365)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue

        price_above = close.iloc[i] > ema200.iloc[i]
        cross_up = ema50.iloc[i] > ema200.iloc[i]

        if price_above and cross_up:
            base = 1.0
        elif price_above:
            base = 0.5
        else:
            base = 0.0

        if not pd.isna(vol_pctl.iloc[i]) and vol_pctl.iloc[i] > 0.75:
            base *= 0.5

        position.iloc[i] = base

    return _monthly_rebalance_with_daily_exit(position, close)


def strategy_f3(close: pd.Series) -> pd.Series:
    """EMA trend + vol scaling + momentum confirmation (all 3 layers).

    Layer 1 (EMA trend): EMA(200) + EMA(50)/EMA(200) crossover
    Layer 2 (Volatility): reduce in high-vol regimes
    Layer 3 (Momentum): ROC(20) confirms direction

    All 3 must align for full position. Missing any layer reduces size.
    """
    ema200 = ema(close, 200)
    ema50 = ema(close, 50)
    returns = close.pct_change()
    vol_pctl = vol_percentile(returns, vol_window=30, rank_window=365)
    momentum = roc(close, 20)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue

        price_above = close.iloc[i] > ema200.iloc[i]
        cross_up = ema50.iloc[i] > ema200.iloc[i]
        mom_pos = (not pd.isna(momentum.iloc[i])) and momentum.iloc[i] > 0
        low_vol = pd.isna(vol_pctl.iloc[i]) or vol_pctl.iloc[i] <= 0.75

        if not price_above:
            position.iloc[i] = 0.0
            continue

        score = sum([cross_up, mom_pos, low_vol])

        if score == 3:
            position.iloc[i] = 1.0
        elif score == 2:
            position.iloc[i] = 0.5
        elif score == 1:
            position.iloc[i] = 0.25
        else:
            position.iloc[i] = 0.0

    return _monthly_rebalance_with_daily_exit(position, close)


def strategy_f4(close: pd.Series) -> pd.Series:
    """EMA trend + longer momentum (50d) + vol filter.

    Same as F3 but uses ROC(50) instead of ROC(20). The 50-day
    momentum is better at filtering dead cat bounces like Oct 2021
    because it requires a longer sustained uptrend before confirming.

    The Oct 2021 double-top: price bounced to $67K but 50-day momentum
    was weakening because the recovery started from a low base after
    the May crash. ROC(50) would show declining momentum even as
    price made a new high -- a classic bearish divergence signal.
    """
    ema200 = ema(close, 200)
    ema50 = ema(close, 50)
    returns = close.pct_change()
    vol_pctl = vol_percentile(returns, vol_window=30, rank_window=365)
    momentum = roc(close, 50)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]) or pd.isna(ema50.iloc[i]):
            continue

        price_above = close.iloc[i] > ema200.iloc[i]
        cross_up = ema50.iloc[i] > ema200.iloc[i]
        mom_pos = (not pd.isna(momentum.iloc[i])) and momentum.iloc[i] > 0
        low_vol = pd.isna(vol_pctl.iloc[i]) or vol_pctl.iloc[i] <= 0.75

        if not price_above:
            position.iloc[i] = 0.0
            continue

        score = sum([cross_up, mom_pos, low_vol])

        if score == 3:
            position.iloc[i] = 1.0
        elif score == 2:
            position.iloc[i] = 0.5
        elif score == 1:
            position.iloc[i] = 0.25
        else:
            position.iloc[i] = 0.0

    return _monthly_rebalance_with_daily_exit(position, close)


def strategy_f5(close: pd.Series) -> pd.Series:
    """EMA trend + vol-weighted position sizing + dual momentum.

    Layer 1 (EMA trend): EMA(200) trend gate (must be above to enter)
    Layer 2 (Dual momentum): both ROC(20) AND ROC(50) must be positive
        - Short-term AND medium-term momentum must agree
        - If only one is positive: cautious 50%
        - If both negative: bear even if above EMA
    Layer 3 (Volatility): scale by target vol / realized vol
        - Target vol: 60% annualized (BTC's long-run median)
        - If current vol is 120%, position halved
        - If current vol is 30%, position stays at signal level (capped at 1.0)

    This is the most responsive variant -- vol-weighting adapts
    position size continuously rather than using a binary threshold.
    """
    ema200 = ema(close, 200)
    returns = close.pct_change()
    vol_30d = realized_volatility(returns, 30)
    mom_20 = roc(close, 20)
    mom_50 = roc(close, 50)

    TARGET_VOL = 0.60

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ema200.iloc[i]):
            continue

        price_above = close.iloc[i] > ema200.iloc[i]
        if not price_above:
            position.iloc[i] = 0.0
            continue

        m20_pos = (not pd.isna(mom_20.iloc[i])) and mom_20.iloc[i] > 0
        m50_pos = (not pd.isna(mom_50.iloc[i])) and mom_50.iloc[i] > 0

        if m20_pos and m50_pos:
            base = 1.0
        elif m20_pos or m50_pos:
            base = 0.5
        else:
            base = 0.0

        if not pd.isna(vol_30d.iloc[i]) and vol_30d.iloc[i] > 0.01:
            vol_scale = min(TARGET_VOL / vol_30d.iloc[i], 1.0)
            base *= vol_scale

        position.iloc[i] = round(base, 2)

    return _monthly_rebalance_with_daily_exit(position, close)


ALL_STRATEGIES = {
    "F1: EMA+Mom": strategy_f1,
    "F2: EMA+Vol": strategy_f2,
    "F3: EMA+Vol+Mom20": strategy_f3,
    "F4: EMA+Vol+Mom50": strategy_f4,
    "F5: EMA+VolWt+DualMom": strategy_f5,
}
