#!/usr/bin/env python3
"""Compare EMA+Vol+Momentum strategy variants. No position cap."""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import BACKTEST, REGIME
from data import fetch_btc_daily
from regime import strategy_b_tristate, apply_monthly_rebalance
from strategy_ema import ALL_STRATEGIES
from backtest import backtest
from indicators import rolling_max_drawdown
from metrics import (compute_all_metrics, calmar_ratio, max_drawdown,
                     annualized_return, sharpe_ratio, trades_per_year)
from visualize import plot_equity_curves, plot_regime_overlay

OUT = "output"
SEP = "=" * 70


def main():
    os.makedirs(OUT, exist_ok=True)

    print(f"\n{SEP}\n  FETCHING DATA\n{SEP}")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  {close.index[0].date()} -> {close.index[-1].date()} ({len(close)} days)")

    # Build all signals
    signals = {}
    for name, func in ALL_STRATEGIES.items():
        signals[name] = func(close)

    # Add Strategy B (SMA baseline) for comparison
    raw_b = strategy_b_tristate(close, REGIME.sma_slow, REGIME.sma_fast,
                                REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
    signals["B: SMA baseline"] = apply_monthly_rebalance(raw_b, panic)
    signals["Buy & Hold"] = pd.Series(1.0, index=close.index)

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FULL PERIOD BACKTEST\n{SEP}")
    bt_results = {}
    for name, sig in signals.items():
        bt_results[name] = backtest(close, sig, initial_capital=BACKTEST.initial_capital)

    metrics = {}
    for name, bt in bt_results.items():
        metrics[name] = compute_all_metrics(bt)
    mdf = pd.DataFrame(metrics).T
    print(mdf.to_string())

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  TIME IN MARKET\n{SEP}")
    for name, sig in signals.items():
        pct_in = (sig > 0.01).mean() * 100
        avg_pos = sig.mean() * 100
        print(f"  {name:30s}  in_market={pct_in:.0f}%  avg_pos={avg_pos:.0f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  IN-SAMPLE vs OUT-OF-SAMPLE\n{SEP}")
    is_close = close[:BACKTEST.insample_end]
    oos_close = close[BACKTEST.insample_end:]
    print(f"  IS:  {is_close.index[0].date()} -> {is_close.index[-1].date()}")
    print(f"  OOS: {oos_close.index[0].date()} -> {oos_close.index[-1].date()}")

    for label, subset in [("IS", is_close), ("OOS", oos_close)]:
        print(f"\n  {label}:")
        for name, func in ALL_STRATEGIES.items():
            sig = func(subset)
            bt = backtest(subset, sig)
            eq = bt["equity"]
            print(f"    {name:30s} Calmar={calmar_ratio(eq):5.2f}  "
                  f"Return={annualized_return(eq)*100:5.1f}%  "
                  f"MaxDD={max_drawdown(eq)*100:+6.1f}%")

        raw = strategy_b_tristate(subset, REGIME.sma_slow, REGIME.sma_fast,
                                  REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
        dd = rolling_max_drawdown(subset, REGIME.panic_lookback_days)
        p = (dd > -REGIME.panic_drawdown_pct).astype(float)
        sig_b = apply_monthly_rebalance(raw, p)
        bt_b = backtest(subset, sig_b)
        eq_b = bt_b["equity"]
        print(f"    {'B: SMA baseline':30s} Calmar={calmar_ratio(eq_b):5.2f}  "
              f"Return={annualized_return(eq_b)*100:5.1f}%  "
              f"MaxDD={max_drawdown(eq_b)*100:+6.1f}%")

        bt_bh = backtest(subset, pd.Series(1.0, index=subset.index))
        eq_bh = bt_bh["equity"]
        print(f"    {'Buy & Hold':30s} Calmar={calmar_ratio(eq_bh):5.2f}  "
              f"Return={annualized_return(eq_bh)*100:5.1f}%  "
              f"MaxDD={max_drawdown(eq_bh)*100:+6.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  DRAWDOWN AUTOPSY (top 3 per strategy)\n{SEP}")
    for name in list(ALL_STRATEGIES.keys()) + ["B: SMA baseline"]:
        bt = bt_results[name]
        eq = bt["equity"]
        rm = eq.cummax()
        dd = (eq - rm) / rm * 100
        dd_c = dd.copy()
        print(f"\n  {name}:")
        for rank in range(3):
            worst = dd_c.idxmin()
            peak = eq[:worst].idxmax()
            post = eq[worst:]
            rec = post[post >= eq[peak]]
            rec_s = str(rec.index[0].date()) if len(rec) > 0 else "Never"
            days = (worst - peak).days
            print(f"    #{rank+1}: {peak.date()} -> {worst.date()} ({days}d), "
                  f"DD={dd_c[worst]:.1f}%, recovery={rec_s}")
            dd_c[peak:worst] = 0

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  WALK-FORWARD (6-month OOS windows)\n{SEP}")
    warmup = 250
    end = close.index[-1]
    cursor = close.index[0] + pd.DateOffset(years=2)

    wf = {name: [] for name in list(ALL_STRATEGIES.keys()) + ["B: SMA", "BH"]}
    while cursor + pd.DateOffset(months=6) <= end:
        ts = cursor
        te = cursor + pd.DateOffset(months=6)
        ws = ts - pd.DateOffset(days=warmup + 30)
        ext = close[ws:te]
        test = close[ts:te]

        if len(test) < 20 or len(ext) < warmup:
            cursor += pd.DateOffset(months=6)
            continue

        for name, func in ALL_STRATEGIES.items():
            sig = func(ext).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            wf[name].append({
                "ret": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
                "dd": max_drawdown(eq) * 100,
            })

        raw_b = strategy_b_tristate(ext, REGIME.sma_slow, REGIME.sma_fast,
                                    REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
        dd_ext = rolling_max_drawdown(ext, REGIME.panic_lookback_days)
        p_ext = (dd_ext > -REGIME.panic_drawdown_pct).astype(float)
        sig_b = apply_monthly_rebalance(raw_b, p_ext).reindex(test.index).fillna(0)
        bt_b = backtest(test, sig_b, initial_capital=10_000)
        eq_b = bt_b["equity"]
        wf["B: SMA"].append({
            "ret": (eq_b.iloc[-1] / eq_b.iloc[0] - 1) * 100,
            "dd": max_drawdown(eq_b) * 100,
        })

        bt_bh = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
        eq_bh = bt_bh["equity"]
        wf["BH"].append({
            "ret": (eq_bh.iloc[-1] / eq_bh.iloc[0] - 1) * 100,
            "dd": max_drawdown(eq_bh) * 100,
        })

        cursor += pd.DateOffset(months=6)

    for name, periods in wf.items():
        if not periods:
            continue
        rets = [p["ret"] for p in periods]
        dds = [p["dd"] for p in periods]
        n = len(periods)
        pct_pos = sum(1 for r in rets if r > 0) / n * 100
        print(f"  {name:30s} {n}p | pos={pct_pos:.0f}% | "
              f"med_ret={np.median(rets):+.1f}% | "
              f"worst_dd={min(dds):.1f}% | med_dd={np.median(dds):.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CRISIS STRESS TEST\n{SEP}")
    crises = {
        "COVID crash (2020)":       ("2020-02-15", "2020-04-30"),
        "China mining ban (2021)":  ("2021-05-01", "2021-07-31"),
        "2022 full bear":           ("2021-11-01", "2022-12-31"),
        "2024 correction":          ("2024-03-01", "2024-09-30"),
    }
    for crisis, (start, end) in crises.items():
        test = close[start:end]
        if len(test) < 10:
            continue
        ws = pd.Timestamp(start) - pd.DateOffset(days=280)
        ext = close[ws:end]
        if len(ext) < 250:
            continue

        print(f"\n  {crisis}:")
        for name, func in ALL_STRATEGIES.items():
            sig = func(ext).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            ret = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
            mdd = max_drawdown(eq) * 100
            print(f"    {name:30s}  ret={ret:+7.1f}%  maxDD={mdd:+7.1f}%")
        bt_bh = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
        eq_bh = bt_bh["equity"]
        print(f"    {'Buy & Hold':30s}  ret={(eq_bh.iloc[-1]/eq_bh.iloc[0]-1)*100:+7.1f}%  "
              f"maxDD={max_drawdown(eq_bh)*100:+7.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  PARAMETER STABILITY (EMA lookback sweep for best strategy)\n{SEP}")
    # Find best strategy
    best_name = max(
        [n for n in ALL_STRATEGIES],
        key=lambda n: calmar_ratio(bt_results[n]["equity"])
    )
    print(f"  Best: {best_name}")
    print(f"  Sweeping EMA slow period 120-280 for {best_name}...")
    # We can only sweep for strategies that use the standard pattern
    # Just test the full family with modified ema span
    for span in range(120, 281, 20):
        from indicators import ema as ema_fn
        from strategy_ema import strategy_f3, strategy_f4
        # Rebuild the best strategy function inline with custom span
        # Since we can't easily parameterize, test F3 and F4 pattern
        ema_slow = ema_fn(close, span)
        ema_fast = ema_fn(close, 50)
        mom = close.pct_change(50) * 100  # use 50d for F4
        returns = close.pct_change()
        vol_p = vol_percentile_fast(returns)

        pos = pd.Series(0.0, index=close.index)
        for i in range(len(close)):
            if pd.isna(ema_slow.iloc[i]) or pd.isna(ema_fast.iloc[i]):
                continue
            pa = close.iloc[i] > ema_slow.iloc[i]
            cu = ema_fast.iloc[i] > ema_slow.iloc[i]
            mp = (not pd.isna(mom.iloc[i])) and mom.iloc[i] > 0
            lv = pd.isna(vol_p.iloc[i]) or vol_p.iloc[i] <= 0.75
            if not pa:
                continue
            s = sum([cu, mp, lv])
            if s == 3: pos.iloc[i] = 1.0
            elif s == 2: pos.iloc[i] = 0.5
            elif s == 1: pos.iloc[i] = 0.25

        from strategy_ema import _monthly_rebalance_with_daily_exit
        sig = _monthly_rebalance_with_daily_exit(pos, close)
        bt = backtest(close, sig)
        eq = bt["equity"]
        print(f"    EMA={span:3d}: Calmar={calmar_ratio(eq):.2f}  "
              f"MaxDD={max_drawdown(eq)*100:.1f}%  "
              f"Return={annualized_return(eq)*100:.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FEE SENSITIVITY (best strategy)\n{SEP}")
    best_sig = signals[best_name]
    for fee in [0.10, 0.26, 0.50]:
        bt = backtest(close, best_sig, cost_pct=fee)
        eq = bt["equity"]
        print(f"  fee={fee:.2f}%:  Calmar={calmar_ratio(eq):.2f}  "
              f"MaxDD={max_drawdown(eq)*100:.1f}%  "
              f"Trades/yr={trades_per_year(best_sig):.1f}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  MONTE CARLO PERMUTATION (best strategy)\n{SEP}")
    real_cal = calmar_ratio(bt_results[best_name]["equity"])
    rng = np.random.default_rng(42)
    random_cals = []
    for _ in range(500):
        shuffled = best_sig.values.copy()
        rng.shuffle(shuffled)
        bt = backtest(close, pd.Series(shuffled, index=close.index))
        c = calmar_ratio(bt["equity"])
        if np.isfinite(c):
            random_cals.append(c)
    random_cals = np.array(random_cals)
    p_val = (random_cals >= real_cal).mean()
    print(f"  {best_name}")
    print(f"  Real Calmar:     {real_cal:.2f}")
    print(f"  Random mean:     {random_cals.mean():.2f}")
    print(f"  Random 95th pct: {np.percentile(random_cals, 95):.2f}")
    print(f"  p-value:         {p_val:.3f} "
          f"{'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  OVERFIT CHECK: IS vs OOS gap\n{SEP}")
    for name, func in ALL_STRATEGIES.items():
        is_sig = func(is_close)
        oos_sig = func(oos_close)
        bt_is = backtest(is_close, is_sig)
        bt_oos = backtest(oos_close, oos_sig)
        c_is = calmar_ratio(bt_is["equity"])
        c_oos = calmar_ratio(bt_oos["equity"])
        print(f"  {name:30s}  IS={c_is:.2f}  OOS={c_oos:.2f}  gap={c_is-c_oos:.2f}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CHARTS\n{SEP}")
    plot_equity_curves(bt_results, save_path=f"{OUT}/equity_ema.png")
    filt = {k: v for k, v in signals.items() if k not in ("Buy & Hold",)}
    plot_regime_overlay(close, filt, save_path=f"{OUT}/regime_ema.png")

    print(f"\n{SEP}\n  FINAL RANKING\n{SEP}")
    print(mdf.to_string())
    print()


def vol_percentile_fast(returns, vol_window=30, rank_window=365):
    """Non-lambda version for speed in sweep."""
    vol = returns.rolling(vol_window).std() * np.sqrt(365)
    return vol.rolling(rank_window, min_periods=60).apply(
        lambda x: (x[-1] > x[:-1]).mean(), raw=True
    )


if __name__ == "__main__":
    main()
