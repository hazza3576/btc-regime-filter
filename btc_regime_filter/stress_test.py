"""Stress testing and walk-forward analysis.

Tests the regime filter under:
1. Historical crisis periods (specific BTC crashes)
2. Synthetic stress scenarios (amplified vol, flash crash, slow bleed)
3. Bootstrap resampling (shuffle returns to create alternate histories)
4. Walk-forward with detailed per-period reporting
"""
import numpy as np
import pandas as pd

from backtest import backtest
from regime import (strategy_a_binary, strategy_b_tristate,
                    strategy_c_protected, apply_monthly_rebalance)
from indicators import rolling_max_drawdown
from metrics import calmar_ratio, annualized_return, max_drawdown, sharpe_ratio
from config import REGIME, BACKTEST


CRISIS_PERIODS = {
    "Mt. Gox collapse (2014)":       ("2014-01-01", "2014-12-31"),
    "China ban crash (2017)":         ("2017-09-01", "2018-02-28"),
    "Crypto winter (2018)":           ("2018-01-01", "2018-12-31"),
    "COVID crash (2020)":             ("2020-02-15", "2020-04-30"),
    "China mining ban (2021)":        ("2021-05-01", "2021-07-31"),
    "LUNA/UST collapse (2022)":       ("2022-04-01", "2022-07-31"),
    "FTX collapse (2022)":            ("2022-10-01", "2022-12-31"),
    "2022 full bear market":          ("2021-11-01", "2022-12-31"),
    "2024 correction":                ("2024-03-01", "2024-09-30"),
}


def _run_strategies_on_slice(close_full: pd.Series,
                             test_start: str, test_end: str,
                             warmup_days: int = 250) -> dict:
    """Run all strategies on a slice with proper warmup."""
    test_start_ts = pd.Timestamp(test_start)
    warmup_start = test_start_ts - pd.DateOffset(days=warmup_days + 30)
    extended = close_full[warmup_start:test_end]
    test = close_full[test_start:test_end]

    if len(test) < 10 or len(extended) < warmup_days:
        return None

    strategies = {
        "Strategy A (Binary)": strategy_a_binary(
            extended, sma_len=REGIME.sma_slow,
            hysteresis_pct=REGIME.hysteresis_pct,
            panic_drawdown_pct=REGIME.panic_drawdown_pct,
            panic_lookback=REGIME.panic_lookback_days),
        "Strategy B (3-State)": strategy_b_tristate(
            extended, sma_slow_len=REGIME.sma_slow,
            sma_fast_len=REGIME.sma_fast,
            panic_drawdown_pct=REGIME.panic_drawdown_pct,
            panic_lookback=REGIME.panic_lookback_days),
        "Strategy C (Protected)": strategy_c_protected(
            extended, sma_slow_len=REGIME.sma_slow,
            sma_fast_len=REGIME.sma_fast,
            panic_drawdown_pct=REGIME.panic_drawdown_pct,
            panic_lookback=REGIME.panic_lookback_days,
            trailing_stop_pct=20.0),
    }

    dd_ext = rolling_max_drawdown(extended, REGIME.panic_lookback_days)
    panic = (dd_ext > -REGIME.panic_drawdown_pct).astype(float)

    results = {}
    for name, raw_sig in strategies.items():
        sig = apply_monthly_rebalance(raw_sig, panic)
        sig_test = sig.reindex(test.index).fillna(0.0)
        bt = backtest(test, sig_test, initial_capital=10_000)
        eq = bt["equity"]
        results[name] = {
            "return": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
            "max_dd": max_drawdown(eq) * 100,
            "avg_pos": sig_test.mean(),
        }

    bh_bt = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
    results["Buy & Hold"] = {
        "return": (bh_bt["equity"].iloc[-1] / bh_bt["equity"].iloc[0] - 1) * 100,
        "max_dd": max_drawdown(bh_bt["equity"]) * 100,
        "avg_pos": 1.0,
    }
    return results


def crisis_period_analysis(close: pd.Series) -> pd.DataFrame:
    """Test each strategy during specific historical crisis periods."""
    rows = []
    for crisis_name, (start, end) in CRISIS_PERIODS.items():
        result = _run_strategies_on_slice(close, start, end)
        if result is None:
            continue
        for strat_name, metrics in result.items():
            rows.append({
                "Crisis": crisis_name,
                "Strategy": strat_name,
                "Return %": metrics["return"],
                "Max DD %": metrics["max_dd"],
                "Avg Position": metrics["avg_pos"],
            })
    return pd.DataFrame(rows)


def synthetic_stress_test(close: pd.Series, n_sims: int = 200) -> pd.DataFrame:
    """Generate synthetic stress scenarios and test regime filter.

    Scenarios:
    1. Amplified volatility: multiply daily returns by 1.5x-2x
    2. Flash crash: inject a -30% single-day drop at random point
    3. Slow bleed: add -0.1% daily drag for 6 months
    4. V-shaped recovery: crash then rapid recovery
    """
    rng = np.random.default_rng(42)
    daily_ret = close.pct_change().dropna()
    results = []

    for sim in range(n_sims):
        scenario = rng.choice(["amplified_vol", "flash_crash", "slow_bleed", "v_recovery"])

        synth_ret = daily_ret.copy()

        if scenario == "amplified_vol":
            factor = rng.uniform(1.3, 2.0)
            synth_ret = synth_ret * factor

        elif scenario == "flash_crash":
            crash_idx = rng.integers(200, len(synth_ret) - 30)
            synth_ret.iloc[crash_idx] = rng.uniform(-0.35, -0.20)

        elif scenario == "slow_bleed":
            bleed_start = rng.integers(200, len(synth_ret) - 180)
            synth_ret.iloc[bleed_start:bleed_start + 180] -= 0.001

        elif scenario == "v_recovery":
            crash_idx = rng.integers(200, len(synth_ret) - 60)
            for d in range(5):
                synth_ret.iloc[crash_idx + d] = rng.uniform(-0.10, -0.05)
            for d in range(5, 30):
                synth_ret.iloc[crash_idx + d] = rng.uniform(0.02, 0.06)

        synth_close = close.iloc[0] * (1 + synth_ret).cumprod()
        synth_close = pd.Series(synth_close.values, index=close.index[1:len(synth_ret) + 1])

        for strat_func, strat_name in [
            (lambda c: strategy_c_protected(c, REGIME.sma_slow, REGIME.sma_fast,
                                            REGIME.panic_drawdown_pct,
                                            REGIME.panic_lookback_days, 20.0),
             "Strategy C (Protected)"),
            (lambda c: pd.Series(1.0, index=c.index), "Buy & Hold"),
        ]:
            raw_sig = strat_func(synth_close)
            dd = rolling_max_drawdown(synth_close, REGIME.panic_lookback_days)
            panic = (dd > -REGIME.panic_drawdown_pct).astype(float)
            sig = apply_monthly_rebalance(raw_sig, panic)
            bt = backtest(synth_close, sig, initial_capital=10_000)
            eq = bt["equity"]

            results.append({
                "sim": sim,
                "scenario": scenario,
                "strategy": strat_name,
                "return_pct": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
                "max_dd_pct": max_drawdown(eq) * 100,
                "calmar": calmar_ratio(eq),
            })

    return pd.DataFrame(results)


def bootstrap_resample_test(close: pd.Series, n_boots: int = 500,
                            block_size: int = 20) -> pd.DataFrame:
    """Block bootstrap: resample return blocks to create alternate histories.
    Uses block_size-day chunks to preserve short-term autocorrelation."""
    rng = np.random.default_rng(123)
    daily_ret = close.pct_change().dropna().values
    n = len(daily_ret)
    n_blocks = n // block_size
    results = []

    for b in range(n_boots):
        chosen_blocks = rng.integers(0, n_blocks, size=n_blocks)
        boot_ret = np.concatenate([
            daily_ret[i * block_size:(i + 1) * block_size]
            for i in chosen_blocks
        ])
        boot_close = close.iloc[0] * np.cumprod(1 + boot_ret)
        boot_close = pd.Series(boot_close, index=close.index[1:len(boot_ret) + 1])

        for strat_func, strat_name in [
            (lambda c: strategy_c_protected(c, REGIME.sma_slow, REGIME.sma_fast,
                                            REGIME.panic_drawdown_pct,
                                            REGIME.panic_lookback_days, 20.0),
             "Strategy C"),
            (lambda c: pd.Series(1.0, index=c.index), "Buy & Hold"),
        ]:
            raw_sig = strat_func(boot_close)
            dd = rolling_max_drawdown(boot_close, REGIME.panic_lookback_days)
            panic = (dd > -REGIME.panic_drawdown_pct).astype(float)
            sig = apply_monthly_rebalance(raw_sig, panic)
            bt = backtest(boot_close, sig, initial_capital=10_000)
            eq = bt["equity"]

            results.append({
                "boot": b,
                "strategy": strat_name,
                "max_dd_pct": max_drawdown(eq) * 100,
                "calmar": calmar_ratio(eq),
            })

    return pd.DataFrame(results)


def detailed_walk_forward(close: pd.Series,
                          test_months: int = 6) -> pd.DataFrame:
    """Walk-forward with warmup, testing all 3 strategies + buy-and-hold."""
    sma_len = REGIME.sma_slow
    warmup_days = sma_len + 50
    results = []

    cursor = close.index[0] + pd.DateOffset(years=2)
    end = close.index[-1]

    while cursor + pd.DateOffset(months=test_months) <= end:
        test_start = cursor
        test_end = cursor + pd.DateOffset(months=test_months)
        start_str = test_start.strftime("%Y-%m-%d")
        end_str = test_end.strftime("%Y-%m-%d")

        result = _run_strategies_on_slice(close, start_str, end_str,
                                          warmup_days=warmup_days)
        if result is not None:
            for strat_name, metrics in result.items():
                results.append({
                    "period_start": test_start.date(),
                    "period_end": test_end.date(),
                    "strategy": strat_name,
                    "return_pct": metrics["return"],
                    "max_dd_pct": metrics["max_dd"],
                    "avg_position": metrics["avg_pos"],
                })

        cursor += pd.DateOffset(months=test_months)

    return pd.DataFrame(results)
