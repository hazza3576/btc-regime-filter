"""Strategy D: Weekly rebalance with SMA slope protection.
Strategy E: Enhanced multi-signal panic system.

Both build on Strategy C's proven regime logic (SMA + slope + trailing stop)
and target the remaining -41% max drawdown.
"""
import numpy as np
import pandas as pd

from indicators import sma, rolling_max_drawdown


def _base_regime_signal(close: pd.Series,
                        sma_slow_len: int = 200,
                        sma_fast_len: int = 50) -> pd.Series:
    """Core regime classification (no rebalance gating, no panic).
    Returns raw target position based on SMA regime + slope."""
    ma_slow = sma(close, sma_slow_len)
    ma_fast = sma(close, sma_fast_len)
    sma_slope = ma_slow.diff(20)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ma_slow.iloc[i]) or pd.isna(ma_fast.iloc[i]):
            continue

        price = close.iloc[i]
        price_above_slow = price > ma_slow.iloc[i]
        fast_above_slow = ma_fast.iloc[i] > ma_slow.iloc[i]
        sma_rising = (not pd.isna(sma_slope.iloc[i])) and sma_slope.iloc[i] > 0

        if price_above_slow and fast_above_slow and sma_rising:
            position.iloc[i] = 1.0
        elif price_above_slow and fast_above_slow:
            position.iloc[i] = 0.5
        elif price_above_slow:
            position.iloc[i] = 0.25
        else:
            position.iloc[i] = 0.0

    return position


def apply_weekly_rebalance(daily_signal: pd.Series,
                           panic_signal: pd.Series) -> pd.Series:
    """Weekly entries (every Monday), exits allowed any day.

    Same asymmetry as monthly: increasing position only at weekly
    boundaries, decreasing position allowed immediately.
    Structurally motivated: weekly is still very manageable for retail
    (check once a week) but lets the strategy exit ~4x faster than monthly.
    """
    result = pd.Series(0.0, index=daily_signal.index)
    current_pos = 0.0

    prev_week = None
    for i, dt in enumerate(daily_signal.index):
        week_key = dt.isocalendar()[:2]
        new_sig = daily_signal.iloc[i]

        if panic_signal.iloc[i] == 0.0:
            current_pos = 0.0
        elif new_sig < current_pos:
            current_pos = new_sig
        elif week_key != prev_week:
            current_pos = new_sig

        result.iloc[i] = current_pos
        prev_week = week_key

    return result


def strategy_d_weekly(close: pd.Series,
                      sma_slow_len: int = 200,
                      sma_fast_len: int = 50,
                      panic_drawdown_pct: float = 15.0,
                      panic_lookback: int = 7,
                      trailing_stop_pct: float = 25.0) -> pd.Series:
    """Strategy C logic with weekly rebalance instead of monthly.

    Same regime filter (SMA + slope + trailing stop), just checks
    for entry opportunities every week instead of every month.
    This means:
    - Faster exits when SMA regime flips (don't wait for month end)
    - Faster re-entries after corrections (catch more upside)
    - ~4x more rebalance points, but still only ~1 trade every few weeks
    """
    raw = _base_regime_signal(close, sma_slow_len, sma_fast_len)
    dd_7d = rolling_max_drawdown(close, panic_lookback)
    panic = (dd_7d > -panic_drawdown_pct).astype(float)

    # Apply trailing stop
    result = pd.Series(0.0, index=close.index)
    peak_price = 0.0
    in_position = False
    stopped_out_until = None

    for i in range(len(close)):
        price = close.iloc[i]
        target = raw.iloc[i]

        if stopped_out_until is not None and close.index[i] < stopped_out_until:
            result.iloc[i] = 0.0
            continue
        else:
            stopped_out_until = None

        if target > 0.01:
            if not in_position:
                peak_price = price
                in_position = True
            else:
                peak_price = max(peak_price, price)

            dd_from_peak = (price - peak_price) / peak_price * 100
            if dd_from_peak <= -trailing_stop_pct:
                result.iloc[i] = 0.0
                in_position = False
                peak_price = 0.0
                stopped_out_until = close.index[i] + pd.DateOffset(days=21)
                continue

            result.iloc[i] = target
        else:
            result.iloc[i] = 0.0
            in_position = False
            peak_price = 0.0

    return apply_weekly_rebalance(result, panic)


def _compute_enhanced_panic(close: pd.Series,
                            panic_lookback: int = 7) -> pd.Series:
    """Multi-signal panic detector. Triggers immediate exit when
    multiple independent danger signals align.

    Signals (all structurally motivated):
    1. 7-day drawdown > 15% (existing flash crash detector)
    2. Price below BOTH 50d and 200d SMA (confirmed bear)
    3. 20-day momentum deeply negative (< -20%)
    4. 30-day realized vol spike above 100% annualized

    Panic triggers when signal #1 fires, OR when 2+ of signals #2-4
    fire simultaneously. This catches BOTH flash crashes (signal 1)
    AND slow deterioration (signals 2-4 converging).

    Why these aren't overfit:
    - Signal 1: extreme by any measure, catches tail events
    - Signal 2: price below both MAs is textbook bear market definition
    - Signal 3: -20% in 20 days is ~2 sigma for BTC
    - Signal 4: 100% annualized vol is crisis-level for any asset
    """
    ma_200 = sma(close, 200)
    ma_50 = sma(close, 50)
    dd_7d = rolling_max_drawdown(close, panic_lookback)

    returns = close.pct_change()
    mom_20d = close.pct_change(20) * 100
    vol_30d = returns.rolling(30).std() * np.sqrt(365) * 100

    panic = pd.Series(1.0, index=close.index)  # 1.0 = no panic, 0.0 = panic

    for i in range(len(close)):
        if dd_7d.iloc[i] <= -15:
            panic.iloc[i] = 0.0
            continue

        danger_count = 0

        if not pd.isna(ma_200.iloc[i]) and not pd.isna(ma_50.iloc[i]):
            if close.iloc[i] < ma_50.iloc[i] and close.iloc[i] < ma_200.iloc[i]:
                danger_count += 1

        if not pd.isna(mom_20d.iloc[i]) and mom_20d.iloc[i] < -20:
            danger_count += 1

        if not pd.isna(vol_30d.iloc[i]) and vol_30d.iloc[i] > 100:
            danger_count += 1

        if danger_count >= 2:
            panic.iloc[i] = 0.0

    return panic


def apply_monthly_rebalance_with_panic(daily_signal: pd.Series,
                                       panic_signal: pd.Series) -> pd.Series:
    """Monthly entries, immediate exits on signal drop or panic."""
    result = pd.Series(0.0, index=daily_signal.index)
    current_pos = 0.0

    prev_month = None
    for i, dt in enumerate(daily_signal.index):
        month_key = (dt.year, dt.month)
        new_sig = daily_signal.iloc[i]

        if panic_signal.iloc[i] == 0.0:
            current_pos = 0.0
        elif new_sig < current_pos:
            current_pos = new_sig
        elif month_key != prev_month:
            current_pos = new_sig

        result.iloc[i] = current_pos
        prev_month = month_key

    return result


def strategy_e_panic(close: pd.Series,
                     sma_slow_len: int = 200,
                     sma_fast_len: int = 50,
                     trailing_stop_pct: float = 25.0) -> pd.Series:
    """Strategy C logic with enhanced multi-signal panic detection.

    Same monthly rebalance, same SMA+slope regime, same trailing stop.
    The only change: the panic system now catches slow deterioration
    too (not just flash crashes), by requiring 2+ of 3 danger signals
    to align before forcing exit.
    """
    raw = _base_regime_signal(close, sma_slow_len, sma_fast_len)
    panic = _compute_enhanced_panic(close)

    result = pd.Series(0.0, index=close.index)
    peak_price = 0.0
    in_position = False
    stopped_out_until = None

    for i in range(len(close)):
        price = close.iloc[i]
        target = raw.iloc[i]

        if stopped_out_until is not None and close.index[i] < stopped_out_until:
            result.iloc[i] = 0.0
            continue
        else:
            stopped_out_until = None

        if target > 0.01:
            if not in_position:
                peak_price = price
                in_position = True
            else:
                peak_price = max(peak_price, price)

            dd_from_peak = (price - peak_price) / peak_price * 100
            if dd_from_peak <= -trailing_stop_pct:
                result.iloc[i] = 0.0
                in_position = False
                peak_price = 0.0
                stopped_out_until = close.index[i] + pd.DateOffset(days=30)
                continue

            result.iloc[i] = target
        else:
            result.iloc[i] = 0.0
            in_position = False
            peak_price = 0.0

    return apply_monthly_rebalance_with_panic(result, panic)
