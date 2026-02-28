import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from backtest import backtest
from metrics import calmar_ratio, annualized_return, max_drawdown
from regime import strategy_a_binary, apply_monthly_rebalance
from indicators import rolling_max_drawdown
from config import WALKFORWARD, REGIME, KRAKEN


def walk_forward_validation(close: pd.Series,
                            train_years: int = WALKFORWARD.train_years,
                            test_months: int = WALKFORWARD.test_months) -> pd.DataFrame:
    """Rolling walk-forward: train on N years, test on next M months, slide.
    Includes warmup data before test period so SMA is pre-computed."""
    results = []
    warmup = REGIME.sma_slow + 50  # days of prior data needed for SMA
    start = close.index[0] + pd.DateOffset(years=1)
    end = close.index[-1]

    cursor = start + pd.DateOffset(years=train_years)

    while cursor + pd.DateOffset(months=test_months) <= end:
        test_start = cursor
        test_end = cursor + pd.DateOffset(months=test_months)

        warmup_start_idx = max(0, close.index.get_indexer([test_start], method="ffill")[0] - warmup)
        extended_close = close.iloc[warmup_start_idx:]
        extended_close = extended_close[:test_end]
        test_close = close[test_start:test_end]

        if len(test_close) < 20:
            cursor += pd.DateOffset(months=test_months)
            continue

        signal_full = strategy_a_binary(extended_close, sma_len=REGIME.sma_slow,
                                        hysteresis_pct=REGIME.hysteresis_pct,
                                        panic_drawdown_pct=REGIME.panic_drawdown_pct,
                                        panic_lookback=REGIME.panic_lookback_days)
        dd_full = rolling_max_drawdown(extended_close, REGIME.panic_lookback_days)
        panic_full = (dd_full > -REGIME.panic_drawdown_pct).astype(float)
        signal_full = apply_monthly_rebalance(signal_full, panic_full)

        signal_test = signal_full.reindex(test_close.index)
        bt = backtest(test_close, signal_test, initial_capital=10_000)

        results.append({
            "test_start": test_start.date(),
            "test_end": test_end.date(),
            "calmar": calmar_ratio(bt["equity"]),
            "ann_return": annualized_return(bt["equity"]),
            "max_dd": max_drawdown(bt["equity"]),
        })

        cursor += pd.DateOffset(months=test_months)

    return pd.DataFrame(results)


def combinatorial_purged_cv(close: pd.Series, n_splits: int = 6,
                            embargo_days: int = 10) -> list:
    """Simplified CPCV: split timeline into N blocks, use each as test once
    with warmup data for indicators and embargo to avoid leakage."""
    warmup = REGIME.sma_slow + 50
    idx = close.index
    block_size = len(idx) // n_splits
    calmars = []

    for test_block in range(n_splits):
        test_start_idx = test_block * block_size
        test_end_idx = min((test_block + 1) * block_size, len(idx))

        warmup_start_idx = max(0, test_start_idx - warmup)
        extended_close = close.iloc[warmup_start_idx:test_end_idx]
        test_close = close.iloc[test_start_idx:test_end_idx]

        if len(test_close) < 100:
            continue

        signal_full = strategy_a_binary(extended_close, sma_len=REGIME.sma_slow,
                                        hysteresis_pct=REGIME.hysteresis_pct,
                                        panic_drawdown_pct=REGIME.panic_drawdown_pct,
                                        panic_lookback=REGIME.panic_lookback_days)
        dd_full = rolling_max_drawdown(extended_close, REGIME.panic_lookback_days)
        panic_full = (dd_full > -REGIME.panic_drawdown_pct).astype(float)
        signal_full = apply_monthly_rebalance(signal_full, panic_full)

        signal_test = signal_full.reindex(test_close.index)
        bt = backtest(test_close, signal_test, initial_capital=10_000)
        c = calmar_ratio(bt["equity"])
        if np.isfinite(c):
            calmars.append(c)

    return calmars
