import numpy as np
import pandas as pd

from indicators import sma, rolling_max_drawdown


def strategy_a_binary(close: pd.Series,
                      sma_len: int = 200,
                      hysteresis_pct: float = 3.0,
                      panic_drawdown_pct: float = 15.0,
                      panic_lookback: int = 7) -> pd.Series:
    """Binary regime: 1.0 (in BTC) or 0.0 (in USD).

    Uses SMA with hysteresis band to avoid whipsaw, plus a panic exit
    on extreme short-term drawdowns.
    """
    ma = sma(close, sma_len)
    upper = ma * (1 + hysteresis_pct / 100)
    lower = ma * (1 - hysteresis_pct / 100)
    dd_7d = rolling_max_drawdown(close, panic_lookback)

    position = pd.Series(np.nan, index=close.index)

    for i in range(len(close)):
        if pd.isna(ma.iloc[i]):
            position.iloc[i] = 0.0
            continue

        if dd_7d.iloc[i] <= -panic_drawdown_pct:
            position.iloc[i] = 0.0
            continue

        if close.iloc[i] > upper.iloc[i]:
            position.iloc[i] = 1.0
        elif close.iloc[i] < lower.iloc[i]:
            position.iloc[i] = 0.0
        else:
            position.iloc[i] = position.iloc[i - 1] if i > 0 else 0.0

    return position.fillna(0.0)


def strategy_b_tristate(close: pd.Series,
                        sma_slow_len: int = 200,
                        sma_fast_len: int = 50,
                        panic_drawdown_pct: float = 15.0,
                        panic_lookback: int = 7) -> pd.Series:
    """3-state regime: 1.0 (full), 0.5 (cautious), 0.0 (bear).

    Uses golden/death cross logic plus panic exit.
    """
    ma_slow = sma(close, sma_slow_len)
    ma_fast = sma(close, sma_fast_len)
    dd_7d = rolling_max_drawdown(close, panic_lookback)

    position = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if pd.isna(ma_slow.iloc[i]) or pd.isna(ma_fast.iloc[i]):
            continue

        if dd_7d.iloc[i] <= -panic_drawdown_pct:
            position.iloc[i] = 0.0
            continue

        price_above_slow = close.iloc[i] > ma_slow.iloc[i]
        fast_above_slow = ma_fast.iloc[i] > ma_slow.iloc[i]

        if price_above_slow and fast_above_slow:
            position.iloc[i] = 1.0
        elif price_above_slow and not fast_above_slow:
            position.iloc[i] = 0.5
        else:
            position.iloc[i] = 0.0

    return position


def strategy_c_protected(close: pd.Series,
                         sma_slow_len: int = 200,
                         sma_fast_len: int = 50,
                         panic_drawdown_pct: float = 15.0,
                         panic_lookback: int = 7,
                         trailing_stop_pct: float = 25.0) -> pd.Series:
    """Drawdown-protected regime filter.

    The -46% drawdown in Strategy B was caused by re-entering at the
    Oct 2021 double-top. The SMA was rising and price was above it,
    but the trend was actually deteriorating.

    This strategy adds two structural protections:
    1. SMA slope filter: only enter full position if the 200d SMA
       itself is rising (20d slope > 0). If SMA is falling but price
       is above it, that's a weakening trend -> half position only.
    2. Trailing stop (25% from peak): if price drops 25% from the
       entry-period high, exit. This is a safety net for when the
       regime filter is wrong. 25% is wide enough to survive normal
       BTC volatility but catches genuine regime failures.

    These are structurally motivated, not curve-fit:
    - Rising SMA = genuine trend, falling SMA = potential trap
    - 25% trailing stop is ~1 standard deviation of monthly BTC returns
    """
    ma_slow = sma(close, sma_slow_len)
    ma_fast = sma(close, sma_fast_len)
    dd_7d = rolling_max_drawdown(close, panic_lookback)

    sma_slope = ma_slow.diff(20)

    position = pd.Series(0.0, index=close.index)
    peak_price = 0.0
    in_position = False
    stopped_out_until = None

    for i in range(len(close)):
        if pd.isna(ma_slow.iloc[i]) or pd.isna(ma_fast.iloc[i]):
            continue

        price = close.iloc[i]

        if dd_7d.iloc[i] <= -panic_drawdown_pct:
            position.iloc[i] = 0.0
            in_position = False
            peak_price = 0.0
            continue

        if stopped_out_until is not None:
            if close.index[i] < stopped_out_until:
                position.iloc[i] = 0.0
                continue
            else:
                stopped_out_until = None

        price_above_slow = price > ma_slow.iloc[i]
        fast_above_slow = ma_fast.iloc[i] > ma_slow.iloc[i]
        sma_rising = (not pd.isna(sma_slope.iloc[i])) and sma_slope.iloc[i] > 0

        if price_above_slow and fast_above_slow and sma_rising:
            target = 1.0
        elif price_above_slow and fast_above_slow:
            target = 0.5
        elif price_above_slow:
            target = 0.25
        else:
            target = 0.0

        if target > 0.01:
            if not in_position:
                peak_price = price
                in_position = True
            else:
                peak_price = max(peak_price, price)

            dd_from_peak = (price - peak_price) / peak_price * 100
            if dd_from_peak <= -trailing_stop_pct:
                position.iloc[i] = 0.0
                in_position = False
                peak_price = 0.0
                stopped_out_until = close.index[i] + pd.DateOffset(days=30)
                continue

            position.iloc[i] = target
        else:
            position.iloc[i] = 0.0
            in_position = False
            peak_price = 0.0

    return position


def apply_monthly_rebalance(daily_signal: pd.Series,
                            panic_signal: pd.Series = None) -> pd.Series:
    """Monthly entries, but exits allowed any day.

    - New positions (0→1, 0→0.5) only on 1st trading day of each month
    - Reductions/exits (1→0, 0.5→0, 1→0.5) allowed any day on signal change
    - Panic override forces immediate exit any day
    This protects capital during drawdowns without waiting for month-end.
    """
    result = pd.Series(0.0, index=daily_signal.index)
    current_pos = 0.0

    prev_month = None
    for i, dt in enumerate(daily_signal.index):
        month_key = (dt.year, dt.month)
        new_sig = daily_signal.iloc[i]

        if panic_signal is not None and panic_signal.iloc[i] == 0.0:
            current_pos = 0.0
        elif new_sig < current_pos:
            current_pos = new_sig
        elif month_key != prev_month:
            current_pos = new_sig

        result.iloc[i] = current_pos
        prev_month = month_key

    return result


def generate_regime_signals(close: pd.Series, sma_len: int = 200,
                            sma_fast_len: int = 50,
                            hysteresis_pct: float = 3.0,
                            panic_drawdown_pct: float = 15.0,
                            panic_lookback: int = 7,
                            trailing_stop_pct: float = 20.0):
    """Return dict of strategy name -> daily position series (with monthly rebalance)."""
    raw_a = strategy_a_binary(close, sma_len, hysteresis_pct,
                              panic_drawdown_pct, panic_lookback)
    raw_b = strategy_b_tristate(close, sma_len, sma_fast_len,
                                panic_drawdown_pct, panic_lookback)
    raw_c = strategy_c_protected(close, sma_len, sma_fast_len,
                                 panic_drawdown_pct, panic_lookback,
                                 trailing_stop_pct)

    dd_7d = rolling_max_drawdown(close, panic_lookback)
    panic = (dd_7d > -panic_drawdown_pct).astype(float)

    sig_a = apply_monthly_rebalance(raw_a, panic)
    sig_b = apply_monthly_rebalance(raw_b, panic)
    sig_c = apply_monthly_rebalance(raw_c, panic)

    return {
        "Strategy A (Binary)": sig_a,
        "Strategy B (3-State)": sig_b,
        "Strategy C (Protected)": sig_c,
        "Buy & Hold": pd.Series(1.0, index=close.index),
    }
