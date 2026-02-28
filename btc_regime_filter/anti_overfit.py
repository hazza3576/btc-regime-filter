import numpy as np
import pandas as pd

from backtest import backtest
from metrics import calmar_ratio
from regime import strategy_a_binary, apply_monthly_rebalance
from indicators import rolling_max_drawdown
from config import WALKFORWARD, REGIME


def parameter_stability_sweep(close: pd.Series,
                              param_range: tuple = WALKFORWARD.param_sweep_range,
                              step: int = WALKFORWARD.param_sweep_step) -> pd.DataFrame:
    """Sweep SMA lookback from param_range[0] to param_range[1].
    Returns DataFrame of lookback → Calmar ratio.
    A flat plateau around 200 means the signal is robust."""
    results = []
    for lookback in range(param_range[0], param_range[1] + 1, step):
        signal = strategy_a_binary(close, sma_len=lookback,
                                   hysteresis_pct=REGIME.hysteresis_pct,
                                   panic_drawdown_pct=REGIME.panic_drawdown_pct,
                                   panic_lookback=REGIME.panic_lookback_days)
        dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
        panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
        signal = apply_monthly_rebalance(signal, panic)

        bt = backtest(close, signal)
        c = calmar_ratio(bt["equity"])

        results.append({"sma_lookback": lookback, "calmar": c})

    return pd.DataFrame(results)


def monte_carlo_permutation(close: pd.Series,
                            real_calmar: float,
                            n_sims: int = WALKFORWARD.n_monte_carlo) -> dict:
    """Randomly shuffle regime signals N times. Compare real Calmar to
    distribution of random Calmars. Returns p-value and stats."""
    daily_ret = close.pct_change().fillna(0.0)

    signal = strategy_a_binary(close, sma_len=REGIME.sma_slow,
                               hysteresis_pct=REGIME.hysteresis_pct,
                               panic_drawdown_pct=REGIME.panic_drawdown_pct,
                               panic_lookback=REGIME.panic_lookback_days)
    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
    signal = apply_monthly_rebalance(signal, panic)

    rng = np.random.default_rng(42)
    random_calmars = []

    for _ in range(n_sims):
        shuffled = signal.copy()
        shuffled_vals = shuffled.values.copy()
        rng.shuffle(shuffled_vals)
        shuffled = pd.Series(shuffled_vals, index=signal.index)

        bt = backtest(close, shuffled)
        c = calmar_ratio(bt["equity"])
        if np.isfinite(c):
            random_calmars.append(c)

    random_calmars = np.array(random_calmars)
    p_value = (random_calmars >= real_calmar).mean()

    return {
        "real_calmar": real_calmar,
        "random_mean": random_calmars.mean(),
        "random_median": np.median(random_calmars),
        "random_std": random_calmars.std(),
        "p_value": p_value,
        "random_95th": np.percentile(random_calmars, 95),
    }


def fee_sensitivity(close: pd.Series,
                    fee_levels: list = [0.10, 0.26, 0.50]) -> pd.DataFrame:
    """Run backtest at different fee levels to check robustness."""
    results = []
    signal = strategy_a_binary(close, sma_len=REGIME.sma_slow,
                               hysteresis_pct=REGIME.hysteresis_pct,
                               panic_drawdown_pct=REGIME.panic_drawdown_pct,
                               panic_lookback=REGIME.panic_lookback_days)
    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
    signal = apply_monthly_rebalance(signal, panic)

    for fee in fee_levels:
        bt = backtest(close, signal, cost_pct=fee)
        c = calmar_ratio(bt["equity"])
        results.append({"fee_pct": fee, "calmar": c})

    return pd.DataFrame(results)
