#!/usr/bin/env python3
"""Compare Strategy D (weekly) and E (enhanced panic) against baselines.
Includes anti-overfit validation and stress tests."""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import BACKTEST, REGIME, WALKFORWARD, KRAKEN
from data import fetch_btc_daily
from regime import (strategy_b_tristate, strategy_c_protected,
                    apply_monthly_rebalance, generate_regime_signals)
from strategy_de import strategy_d_weekly, strategy_e_panic
from backtest import backtest
from metrics import (compute_all_metrics, calmar_ratio, max_drawdown,
                     annualized_return, trades_per_year)
from indicators import sma, rolling_max_drawdown
from stress_test import CRISIS_PERIODS
from visualize import plot_equity_curves, plot_regime_overlay

OUT_DIR = "output"
SEP = "=" * 70


def run_strategy(close, name, signal, initial_capital=10_000):
    bt = backtest(close, signal, initial_capital=initial_capital)
    return bt


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{SEP}\n  FETCHING DATA\n{SEP}")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  {close.index[0].date()} -> {close.index[-1].date()} ({len(close)} days)")

    # ------------------------------------------------------------------
    # Generate all signals
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  GENERATING ALL STRATEGY SIGNALS\n{SEP}")

    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic_basic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)

    raw_b = strategy_b_tristate(close, REGIME.sma_slow, REGIME.sma_fast,
                                REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
    sig_b = apply_monthly_rebalance(raw_b, panic_basic)

    raw_c = strategy_c_protected(close, REGIME.sma_slow, REGIME.sma_fast,
                                 REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)
    sig_c = apply_monthly_rebalance(raw_c, panic_basic)

    sig_d = strategy_d_weekly(close, REGIME.sma_slow, REGIME.sma_fast,
                              REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)

    sig_e = strategy_e_panic(close, REGIME.sma_slow, REGIME.sma_fast, 25.0)

    sig_bh = pd.Series(1.0, index=close.index)

    strategies = {
        "B: 3-State (monthly)": sig_b,
        "C: Protected (monthly)": sig_c,
        "D: Protected (weekly)": sig_d,
        "E: Enhanced Panic (monthly)": sig_e,
        "Buy & Hold": sig_bh,
    }

    for name, sig in strategies.items():
        pct = (sig > 0.01).mean() * 100
        print(f"  {name}: {pct:.0f}% time in market")

    # ------------------------------------------------------------------
    # Full period backtest
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FULL PERIOD BACKTEST\n{SEP}")
    bt_results = {}
    for name, sig in strategies.items():
        bt_results[name] = run_strategy(close, name, sig, BACKTEST.initial_capital)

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
        dd = rolling_max_drawdown(subset, REGIME.panic_lookback_days)
        p = (dd > -REGIME.panic_drawdown_pct).astype(float)

        raw_b_sub = strategy_b_tristate(subset, REGIME.sma_slow, REGIME.sma_fast,
                                        REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
        raw_c_sub = strategy_c_protected(subset, REGIME.sma_slow, REGIME.sma_fast,
                                         REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)

        sigs = {
            "B: 3-State": apply_monthly_rebalance(raw_b_sub, p),
            "C: Protected": apply_monthly_rebalance(raw_c_sub, p),
            "D: Weekly": strategy_d_weekly(subset, REGIME.sma_slow, REGIME.sma_fast,
                                           REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0),
            "E: Enhanced Panic": strategy_e_panic(subset, REGIME.sma_slow, REGIME.sma_fast, 25.0),
            "Buy & Hold": pd.Series(1.0, index=subset.index),
        }
        print(f"\n  {label}:")
        for name, sig in sigs.items():
            bt = backtest(subset, sig)
            m = compute_all_metrics(bt)
            print(f"    {name:30s} Calmar={m['Calmar Ratio']:>6s}  "
                  f"Return={m['Annualized Return']:>6s}  MaxDD={m['Max Drawdown']:>7s}  "
                  f"Trades/Yr={m['Trades/Year']}")

    # ------------------------------------------------------------------
    # Drawdown autopsy
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  DRAWDOWN AUTOPSY\n{SEP}")
    for name in ["C: Protected (monthly)", "D: Protected (weekly)",
                  "E: Enhanced Panic (monthly)", "Buy & Hold"]:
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
    # Crisis stress test
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CRISIS PERIOD STRESS TEST\n{SEP}")
    for crisis_name, (start, end) in CRISIS_PERIODS.items():
        test = close[start:end]
        if len(test) < 10:
            continue

        warmup_start = pd.Timestamp(start) - pd.DateOffset(days=280)
        ext = close[warmup_start:end]
        if len(ext) < 250:
            continue

        dd_ext = rolling_max_drawdown(ext, REGIME.panic_lookback_days)
        p_ext = (dd_ext > -REGIME.panic_drawdown_pct).astype(float)

        raw_c_ext = strategy_c_protected(ext, REGIME.sma_slow, REGIME.sma_fast,
                                         REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)
        sigs = {
            "C: Protected": apply_monthly_rebalance(raw_c_ext, p_ext).reindex(test.index).fillna(0),
            "D: Weekly": strategy_d_weekly(ext, REGIME.sma_slow, REGIME.sma_fast,
                                           REGIME.panic_drawdown_pct, REGIME.panic_lookback_days,
                                           25.0).reindex(test.index).fillna(0),
            "E: Enh. Panic": strategy_e_panic(ext, REGIME.sma_slow, REGIME.sma_fast,
                                              25.0).reindex(test.index).fillna(0),
            "Buy & Hold": pd.Series(1.0, index=test.index),
        }
        print(f"\n  {crisis_name}:")
        for sname, sig in sigs.items():
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            ret = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
            mdd = max_drawdown(eq) * 100
            print(f"    {sname:20s}  ret={ret:+7.1f}%  maxDD={mdd:+7.1f}%  "
                  f"avg_pos={sig.mean():.2f}")

    # ------------------------------------------------------------------
    # Walk-forward (all strategies)
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  WALK-FORWARD VALIDATION (6-month periods)\n{SEP}")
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

        dd_ext = rolling_max_drawdown(ext, REGIME.panic_lookback_days)
        p_ext = (dd_ext > -REGIME.panic_drawdown_pct).astype(float)

        raw_c_ext = strategy_c_protected(ext, REGIME.sma_slow, REGIME.sma_fast,
                                         REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)

        sigs = {
            "C": apply_monthly_rebalance(raw_c_ext, p_ext).reindex(test.index).fillna(0),
            "D": strategy_d_weekly(ext, REGIME.sma_slow, REGIME.sma_fast,
                                   REGIME.panic_drawdown_pct, REGIME.panic_lookback_days,
                                   25.0).reindex(test.index).fillna(0),
            "E": strategy_e_panic(ext, REGIME.sma_slow, REGIME.sma_fast,
                                  25.0).reindex(test.index).fillna(0),
            "BH": pd.Series(1.0, index=test.index),
        }

        for sname, sig in sigs.items():
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            wf_rows.append({
                "start": test_start.date(),
                "strategy": sname,
                "return_pct": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
                "max_dd_pct": max_drawdown(eq) * 100,
                "calmar": calmar_ratio(eq),
            })

        cursor += pd.DateOffset(months=6)

    wf = pd.DataFrame(wf_rows)
    for strat in ["C", "D", "E", "BH"]:
        sub = wf[wf["strategy"] == strat]
        n = len(sub)
        pct_pos = (sub["return_pct"] > 0).mean() * 100
        med_ret = sub["return_pct"].median()
        med_dd = sub["max_dd_pct"].median()
        worst_dd = sub["max_dd_pct"].min()
        med_cal = sub["calmar"].clip(-10, 100).median()
        print(f"  {strat:3s}: {n} periods | positive={pct_pos:.0f}% | "
              f"med_ret={med_ret:+.1f}% | med_dd={med_dd:.1f}% | "
              f"worst_dd={worst_dd:.1f}% | med_calmar={med_cal:.2f}")

    # ------------------------------------------------------------------
    # Parameter stability for D and E
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  PARAMETER STABILITY (SMA lookback sweep)\n{SEP}")
    print("  Testing D and E across SMA lookback 120-280...")
    for lookback in range(120, 281, 20):
        sig_d_test = strategy_d_weekly(close, lookback, REGIME.sma_fast,
                                       REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)
        sig_e_test = strategy_e_panic(close, lookback, REGIME.sma_fast, 25.0)
        bt_d = backtest(close, sig_d_test)
        bt_e = backtest(close, sig_e_test)
        cd = calmar_ratio(bt_d["equity"])
        ce = calmar_ratio(bt_e["equity"])
        dd_d = max_drawdown(bt_d["equity"]) * 100
        dd_e = max_drawdown(bt_e["equity"]) * 100
        print(f"  SMA={lookback:3d}:  D calmar={cd:.2f} dd={dd_d:.1f}%  |  "
              f"E calmar={ce:.2f} dd={dd_e:.1f}%")

    # ------------------------------------------------------------------
    # Fee sensitivity
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FEE SENSITIVITY\n{SEP}")
    for fee in [0.10, 0.26, 0.50, 0.75]:
        bt_d = backtest(close, strategies["D: Protected (weekly)"], cost_pct=fee)
        bt_e = backtest(close, strategies["E: Enhanced Panic (monthly)"], cost_pct=fee)
        cd = calmar_ratio(bt_d["equity"])
        ce = calmar_ratio(bt_e["equity"])
        tpy_d = trades_per_year(bt_d["position"])
        tpy_e = trades_per_year(bt_e["position"])
        print(f"  fee={fee:.2f}%:  D calmar={cd:.2f} ({tpy_d:.0f} trades/yr)  |  "
              f"E calmar={ce:.2f} ({tpy_e:.0f} trades/yr)")

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  GENERATING CHARTS\n{SEP}")
    plot_equity_curves(bt_results, save_path=f"{OUT_DIR}/equity_curves_de.png")
    plot_regime_overlay(close,
                        {k: v for k, v in strategies.items() if k != "Buy & Hold"},
                        save_path=f"{OUT_DIR}/regime_overlay_de.png")

    # ------------------------------------------------------------------
    # Overfit check: IS vs OOS Calmar ratio gap
    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  OVERFIT CHECK: IS vs OOS Calmar Ratio Gap\n{SEP}")
    print("  A large gap between IS and OOS calmar = overfitting.")
    print("  We want the gap to be small and OOS to still be positive.\n")

    for label, sig_func in [
        ("D: Weekly", lambda c: strategy_d_weekly(c, REGIME.sma_slow, REGIME.sma_fast,
                                                  REGIME.panic_drawdown_pct, REGIME.panic_lookback_days, 25.0)),
        ("E: Enh. Panic", lambda c: strategy_e_panic(c, REGIME.sma_slow, REGIME.sma_fast, 25.0)),
    ]:
        is_sig = sig_func(is_close)
        oos_sig = sig_func(oos_close)
        bt_is = backtest(is_close, is_sig)
        bt_oos = backtest(oos_close, oos_sig)
        c_is = calmar_ratio(bt_is["equity"])
        c_oos = calmar_ratio(bt_oos["equity"])
        gap = c_is - c_oos
        print(f"  {label:20s}  IS Calmar={c_is:.2f}  OOS Calmar={c_oos:.2f}  gap={gap:.2f}")

    print(f"\n{SEP}\n  DONE\n{SEP}")


if __name__ == "__main__":
    main()
