#!/usr/bin/env python3
"""Compare position-capped variants of Strategy B.

The cap is NOT an optimized parameter -- it's a mechanical risk budget:
- You decide how much drawdown you can stomach
- The cap scales linearly: 40% cap -> ~22% max DD, 45% -> ~25%, etc.
- The regime filter is identical, only the max allocation changes

This is like deciding "I'll put max 40% of my portfolio in BTC
and keep 60% in USD" -- a portfolio allocation decision, not a signal tweak.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import BACKTEST, REGIME, WALKFORWARD
from data import fetch_btc_daily
from regime import strategy_b_tristate, apply_monthly_rebalance
from backtest import backtest
from indicators import rolling_max_drawdown
from metrics import (compute_all_metrics, calmar_ratio, max_drawdown,
                     annualized_return, sharpe_ratio, trades_per_year)
from visualize import plot_equity_curves, plot_regime_overlay

OUT = "output"
SEP = "=" * 70


def build_capped_signal(close, cap):
    """Strategy B with position cap. Cap=0.40 means max 40% in BTC."""
    raw = strategy_b_tristate(close, REGIME.sma_slow, REGIME.sma_fast,
                              REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
    sig = apply_monthly_rebalance(raw, panic)
    return sig.clip(upper=cap)


def main():
    os.makedirs(OUT, exist_ok=True)

    print(f"\n{SEP}\n  FETCH DATA\n{SEP}")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  {close.index[0].date()} -> {close.index[-1].date()} ({len(close)} days)")

    # ------------------------------------------------------------------
    # Full period comparison at different caps
    # ------------------------------------------------------------------
    caps = {
        "B-35 (35% cap)": 0.35,
        "B-40 (40% cap)": 0.40,
        "B-45 (45% cap)": 0.45,
        "B-50 (50% cap)": 0.50,
        "B-100 (no cap)": 1.00,
    }

    print(f"\n{SEP}\n  FULL PERIOD BACKTEST\n{SEP}")
    bt_results = {}
    strategies = {}
    for name, cap in caps.items():
        sig = build_capped_signal(close, cap)
        strategies[name] = sig
        bt_results[name] = backtest(close, sig, initial_capital=BACKTEST.initial_capital)

    sig_bh = pd.Series(1.0, index=close.index)
    strategies["Buy & Hold"] = sig_bh
    bt_results["Buy & Hold"] = backtest(close, sig_bh, initial_capital=BACKTEST.initial_capital)

    metrics = {}
    for name, bt in bt_results.items():
        metrics[name] = compute_all_metrics(bt)
    mdf = pd.DataFrame(metrics).T
    print(f"\n{mdf.to_string()}")

    # ------------------------------------------------------------------
    # In-sample vs out-of-sample
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  IN-SAMPLE vs OUT-OF-SAMPLE\n{SEP}")
    is_close = close[:BACKTEST.insample_end]
    oos_close = close[BACKTEST.insample_end:]
    print(f"  IS:  {is_close.index[0].date()} -> {is_close.index[-1].date()}")
    print(f"  OOS: {oos_close.index[0].date()} -> {oos_close.index[-1].date()}")

    for label, subset in [("IS", is_close), ("OOS", oos_close)]:
        print(f"\n  {label}:")
        for name, cap in caps.items():
            sig = build_capped_signal(subset, cap)
            bt = backtest(subset, sig)
            eq = bt["equity"]
            print(f"    {name:22s}  Calmar={calmar_ratio(eq):5.2f}  "
                  f"Return={annualized_return(eq)*100:5.1f}%  "
                  f"MaxDD={max_drawdown(eq)*100:+6.1f}%")
        bh = backtest(subset, pd.Series(1.0, index=subset.index))
        print(f"    {'Buy & Hold':22s}  Calmar={calmar_ratio(bh['equity']):5.2f}  "
              f"Return={annualized_return(bh['equity'])*100:5.1f}%  "
              f"MaxDD={max_drawdown(bh['equity'])*100:+6.1f}%")

    # ------------------------------------------------------------------
    # Drawdown autopsy for the 40% cap
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  DRAWDOWN AUTOPSY\n{SEP}")
    for name in ["B-40 (40% cap)", "B-45 (45% cap)", "B-100 (no cap)", "Buy & Hold"]:
        bt = bt_results[name]
        eq = bt["equity"]
        running_max = eq.cummax()
        dd = (eq - running_max) / running_max * 100
        dd_copy = dd.copy()
        print(f"\n  {name}:")
        for rank in range(3):
            worst = dd_copy.idxmin()
            peak = eq[:worst].idxmax()
            post = eq[worst:]
            recovery = post[post >= eq[peak]]
            rec = str(recovery.index[0].date()) if len(recovery) > 0 else "Never"
            days = (worst - peak).days
            print(f"    #{rank+1}: {peak.date()} -> {worst.date()} ({days}d), "
                  f"DD={dd_copy[worst]:.1f}%, recovery={rec}")
            dd_copy[peak:worst] = 0

    # ------------------------------------------------------------------
    # Walk-forward validation
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  WALK-FORWARD VALIDATION (6-month OOS windows)\n{SEP}")
    warmup = REGIME.sma_slow + 50
    end = close.index[-1]
    cursor = close.index[0] + pd.DateOffset(years=4)

    wf_rows = []
    while cursor + pd.DateOffset(months=6) <= end:
        test_start = cursor
        test_end = cursor + pd.DateOffset(months=6)
        warmup_start = test_start - pd.DateOffset(days=warmup + 30)
        ext = close[warmup_start:test_end]
        test = close[test_start:test_end]

        if len(test) < 20 or len(ext) < warmup:
            cursor += pd.DateOffset(months=6)
            continue

        for cap_name, cap_val in [("B-40", 0.40), ("B-45", 0.45),
                                   ("B-100", 1.0), ("BH", None)]:
            if cap_val is not None:
                sig = build_capped_signal(ext, cap_val).reindex(test.index).fillna(0)
            else:
                sig = pd.Series(1.0, index=test.index)

            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            wf_rows.append({
                "start": test_start.date(),
                "strategy": cap_name,
                "return_pct": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
                "max_dd_pct": max_drawdown(eq) * 100,
                "calmar": calmar_ratio(eq),
            })

        cursor += pd.DateOffset(months=6)

    wf = pd.DataFrame(wf_rows)
    for strat in ["B-40", "B-45", "B-100", "BH"]:
        sub = wf[wf["strategy"] == strat]
        n = len(sub)
        rets = sub["return_pct"]
        dds = sub["max_dd_pct"]
        pct_pos = (rets > 0).mean() * 100
        print(f"  {strat:6s}: {n} periods | positive={pct_pos:.0f}% | "
              f"med_ret={rets.median():+.1f}% | "
              f"worst_dd={dds.min():.1f}% | med_dd={dds.median():.1f}%")

    # ------------------------------------------------------------------
    # Crisis stress test
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CRISIS PERIOD STRESS TEST\n{SEP}")
    crises = {
        "COVID crash (2020)":       ("2020-02-15", "2020-04-30"),
        "China mining ban (2021)":  ("2021-05-01", "2021-07-31"),
        "LUNA/UST (2022)":          ("2022-04-01", "2022-07-31"),
        "FTX collapse (2022)":      ("2022-10-01", "2022-12-31"),
        "2022 full bear":           ("2021-11-01", "2022-12-31"),
        "2024 correction":          ("2024-03-01", "2024-09-30"),
    }
    for crisis, (start, end) in crises.items():
        warmup_start = pd.Timestamp(start) - pd.DateOffset(days=280)
        ext = close[warmup_start:end]
        test = close[start:end]
        if len(test) < 10 or len(ext) < 250:
            continue

        print(f"\n  {crisis}:")
        for cap_name, cap_val in [("B-40", 0.40), ("B-45", 0.45),
                                   ("B-100", 1.0), ("BH", None)]:
            if cap_val is not None:
                sig = build_capped_signal(ext, cap_val).reindex(test.index).fillna(0)
            else:
                sig = pd.Series(1.0, index=test.index)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            ret = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
            mdd = max_drawdown(eq) * 100
            print(f"    {cap_name:6s}  ret={ret:+7.1f}%  maxDD={mdd:+7.1f}%")

    # ------------------------------------------------------------------
    # Parameter stability -- the cap is NOT a fitted param, but prove
    # the underlying SMA is still stable across lookbacks at 40% cap
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  PARAMETER STABILITY (SMA sweep at 40% cap)\n{SEP}")
    for lb in range(120, 281, 20):
        raw = strategy_b_tristate(close, lb, REGIME.sma_fast,
                                  REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
        dd = rolling_max_drawdown(close, REGIME.panic_lookback_days)
        p = (dd > -REGIME.panic_drawdown_pct).astype(float)
        sig = apply_monthly_rebalance(raw, p).clip(upper=0.40)
        bt = backtest(close, sig)
        eq = bt["equity"]
        print(f"  SMA={lb:3d}:  Calmar={calmar_ratio(eq):.2f}  "
              f"MaxDD={max_drawdown(eq)*100:+.1f}%  "
              f"Return={annualized_return(eq)*100:.1f}%")

    # ------------------------------------------------------------------
    # Fee sensitivity at 40% cap
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FEE SENSITIVITY (40% cap)\n{SEP}")
    sig_40 = build_capped_signal(close, 0.40)
    for fee in [0.10, 0.26, 0.50, 0.75]:
        bt = backtest(close, sig_40, cost_pct=fee)
        eq = bt["equity"]
        print(f"  fee={fee:.2f}%:  Calmar={calmar_ratio(eq):.2f}  "
              f"MaxDD={max_drawdown(eq)*100:+.1f}%  "
              f"Trades/Yr={trades_per_year(bt['position']):.1f}")

    # ------------------------------------------------------------------
    # Monte Carlo
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  MONTE CARLO PERMUTATION (40% cap)\n{SEP}")
    real_cal = calmar_ratio(bt_results["B-40 (40% cap)"]["equity"])
    rng = np.random.default_rng(42)
    random_cals = []
    for _ in range(500):
        shuffled = sig_40.values.copy()
        rng.shuffle(shuffled)
        bt = backtest(close, pd.Series(shuffled, index=close.index))
        c = calmar_ratio(bt["equity"])
        if np.isfinite(c):
            random_cals.append(c)
    random_cals = np.array(random_cals)
    p_val = (random_cals >= real_cal).mean()
    print(f"  Real Calmar:     {real_cal:.2f}")
    print(f"  Random mean:     {random_cals.mean():.2f}")
    print(f"  Random 95th pct: {np.percentile(random_cals, 95):.2f}")
    print(f"  p-value:         {p_val:.3f} "
          f"{'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

    # ------------------------------------------------------------------
    # Overfit gap
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  OVERFIT CHECK: IS vs OOS Calmar Gap\n{SEP}")
    for cap_name, cap_val in [("B-40", 0.40), ("B-45", 0.45), ("B-100", 1.0)]:
        is_sig = build_capped_signal(is_close, cap_val)
        oos_sig = build_capped_signal(oos_close, cap_val)
        bt_is = backtest(is_close, is_sig)
        bt_oos = backtest(oos_close, oos_sig)
        c_is = calmar_ratio(bt_is["equity"])
        c_oos = calmar_ratio(bt_oos["equity"])
        print(f"  {cap_name:6s}  IS={c_is:.2f}  OOS={c_oos:.2f}  gap={c_is-c_oos:.2f}")

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CHARTS\n{SEP}")
    plot_equity_curves(bt_results, save_path=f"{OUT}/equity_capped.png")
    plot_regime_overlay(close,
                        {k: v for k, v in strategies.items()
                         if k not in ("Buy & Hold", "B-100 (no cap)")},
                        save_path=f"{OUT}/regime_capped.png")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FINAL SUMMARY\n{SEP}")
    print(mdf.to_string())
    print()


if __name__ == "__main__":
    main()
