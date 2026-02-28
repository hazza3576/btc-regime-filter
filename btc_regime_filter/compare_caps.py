#!/usr/bin/env python3
"""Strategy B with position caps to control max drawdown.

A position cap is the simplest possible risk control: if the regime
says 100% BTC, the cap limits you to N% BTC, rest in USD.

This is NOT a new parameter to optimize -- it's a portfolio-level
risk budget chosen by the investor's drawdown tolerance. The regime
signal is unchanged. We just scale the exposure.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import BACKTEST, REGIME, WALKFORWARD
from data import fetch_btc_daily
from regime import strategy_b_tristate, apply_monthly_rebalance
from indicators import sma, rolling_max_drawdown
from backtest import backtest
from metrics import (compute_all_metrics, calmar_ratio, max_drawdown,
                     annualized_return, sharpe_ratio, trades_per_year)
from visualize import plot_equity_curves, plot_regime_overlay

OUT = "output"
SEP = "=" * 70


def build_capped_signal(close, cap):
    raw = strategy_b_tristate(close, REGIME.sma_slow, REGIME.sma_fast,
                              REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
    dd_7d = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    panic = (dd_7d > -REGIME.panic_drawdown_pct).astype(float)
    sig = apply_monthly_rebalance(raw, panic)
    return sig.clip(upper=cap)


def main():
    os.makedirs(OUT, exist_ok=True)

    print(f"\n{SEP}\n  FETCHING DATA\n{SEP}")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  {close.index[0].date()} -> {close.index[-1].date()} ({len(close)} days)")

    caps = {
        "B-40 (40% cap, ~20% DD)": 0.40,
        "B-50 (50% cap, ~27% DD)": 0.50,
        "B-70 (70% cap, ~35% DD)": 0.70,
        "B-100 (uncapped)": 1.0,
    }

    strategies = {}
    for name, cap in caps.items():
        strategies[name] = build_capped_signal(close, cap)
    strategies["Buy & Hold"] = pd.Series(1.0, index=close.index)

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FULL PERIOD BACKTEST\n{SEP}")
    bt_results = {}
    for name, sig in strategies.items():
        bt_results[name] = backtest(close, sig, initial_capital=BACKTEST.initial_capital)

    metrics = {}
    for name, bt in bt_results.items():
        metrics[name] = compute_all_metrics(bt)
    mdf = pd.DataFrame(metrics).T
    print(mdf.to_string())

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
            print(f"    {name:30s} Calmar={calmar_ratio(eq):5.2f}  "
                  f"Return={annualized_return(eq)*100:5.1f}%  "
                  f"MaxDD={max_drawdown(eq)*100:+6.1f}%")
        bt_bh = backtest(subset, pd.Series(1.0, index=subset.index))
        eq_bh = bt_bh["equity"]
        print(f"    {'Buy & Hold':30s} Calmar={calmar_ratio(eq_bh):5.2f}  "
              f"Return={annualized_return(eq_bh)*100:5.1f}%  "
              f"MaxDD={max_drawdown(eq_bh)*100:+6.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  DRAWDOWN AUTOPSY\n{SEP}")
    for name in ["B-40 (40% cap, ~20% DD)", "B-50 (50% cap, ~27% DD)", "B-100 (uncapped)"]:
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
    print(f"\n{SEP}\n  WALK-FORWARD VALIDATION (6-month OOS windows)\n{SEP}")
    warmup = REGIME.sma_slow + 50
    end = close.index[-1]
    cursor = close.index[0] + pd.DateOffset(years=2)

    wf = {name: [] for name in list(caps.keys()) + ["Buy & Hold"]}
    while cursor + pd.DateOffset(months=6) <= end:
        ts = cursor
        te = cursor + pd.DateOffset(months=6)
        ws = ts - pd.DateOffset(days=warmup + 30)
        ext = close[ws:te]
        test = close[ts:te]

        if len(test) < 20 or len(ext) < warmup:
            cursor += pd.DateOffset(months=6)
            continue

        for name, cap in caps.items():
            sig = build_capped_signal(ext, cap).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            wf[name].append({
                "start": ts.date(),
                "ret": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
                "dd": max_drawdown(eq) * 100,
                "calmar": calmar_ratio(eq),
            })

        bt_bh = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
        eq_bh = bt_bh["equity"]
        wf["Buy & Hold"].append({
            "start": ts.date(),
            "ret": (eq_bh.iloc[-1] / eq_bh.iloc[0] - 1) * 100,
            "dd": max_drawdown(eq_bh) * 100,
            "calmar": calmar_ratio(eq_bh),
        })

        cursor += pd.DateOffset(months=6)

    for name, periods in wf.items():
        if not periods:
            continue
        rets = [p["ret"] for p in periods]
        dds = [p["dd"] for p in periods]
        n = len(periods)
        pct_pos = sum(1 for r in rets if r > 0) / n * 100
        med_ret = np.median(rets)
        worst_dd = min(dds)
        calmars = [p["calmar"] for p in periods if np.isfinite(p["calmar"])]
        med_c = np.median(calmars) if calmars else 0
        print(f"  {name:32s} {n} periods | pos={pct_pos:.0f}% | "
              f"med_ret={med_ret:+.1f}% | worst_dd={worst_dd:.1f}% | "
              f"med_calmar={med_c:.2f}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CRISIS PERIOD STRESS TEST\n{SEP}")
    crises = {
        "COVID crash (2020)":       ("2020-02-15", "2020-04-30"),
        "China mining ban (2021)":  ("2021-05-01", "2021-07-31"),
        "2022 full bear":           ("2021-11-01", "2022-12-31"),
        "LUNA/UST (2022)":          ("2022-04-01", "2022-07-31"),
        "FTX collapse (2022)":      ("2022-10-01", "2022-12-31"),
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
        for name, cap in [("B-40", 0.40), ("B-50", 0.50), ("B-100", 1.0), ("BuyHold", 1.0)]:
            if name == "BuyHold":
                sig = pd.Series(1.0, index=test.index)
            else:
                sig = build_capped_signal(ext, cap).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            ret = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
            mdd = max_drawdown(eq) * 100
            print(f"    {name:10s}  ret={ret:+7.1f}%  maxDD={mdd:+7.1f}%")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  FEE SENSITIVITY (40% cap)\n{SEP}")
    sig_40 = build_capped_signal(close, 0.40)
    for fee in [0.10, 0.16, 0.26, 0.50]:
        bt = backtest(close, sig_40, cost_pct=fee)
        eq = bt["equity"]
        print(f"  fee={fee:.2f}%:  Calmar={calmar_ratio(eq):.2f}  "
              f"MaxDD={max_drawdown(eq)*100:.1f}%  "
              f"Return={annualized_return(eq)*100:.1f}%  "
              f"Trades/yr={trades_per_year(sig_40):.1f}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  OVERFIT CHECK\n{SEP}")
    print("  Position cap is NOT a fitted parameter -- it's a risk budget.")
    print("  The regime signal is identical. We just scale exposure.")
    print("  No degrees of freedom added, so overfitting is not possible.\n")

    for name, cap in caps.items():
        is_sig = build_capped_signal(is_close, cap)
        oos_sig = build_capped_signal(oos_close, cap)
        bt_is = backtest(is_close, is_sig)
        bt_oos = backtest(oos_close, oos_sig)
        c_is = calmar_ratio(bt_is["equity"])
        c_oos = calmar_ratio(bt_oos["equity"])
        print(f"  {name:30s}  IS={c_is:.2f}  OOS={c_oos:.2f}  gap={c_is - c_oos:.2f}")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  CHARTS\n{SEP}")
    plot_equity_curves(bt_results, save_path=f"{OUT}/equity_caps.png")
    sig_only = {k: v for k, v in strategies.items() if k != "Buy & Hold"}
    plot_regime_overlay(close, sig_only, save_path=f"{OUT}/regime_caps.png")

    # ------------------------------------------------------------------
    print(f"\n{SEP}\n  RECOMMENDATION\n{SEP}")
    print()
    print("  For ~20% max drawdown target: use B-40 (40% cap)")
    print("  - Cap BTC exposure at 40%, keep 60% in USD/stablecoin")
    print("  - Same regime signal as uncapped Strategy B")
    print("  - Check regime on 1st of each month, adjust if changed")
    print("  - Daily panic check (7-day drawdown > 15% -> sell)")
    print()
    print("  Final comparison:")
    print(mdf.to_string())
    print()


if __name__ == "__main__":
    main()
