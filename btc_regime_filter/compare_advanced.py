#!/usr/bin/env python3
"""Compare all 8 advanced strategies + baselines. Full anti-overfit validation."""
import os, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np

from config import BACKTEST, REGIME
from data import fetch_btc_daily
from regime import strategy_b_tristate, apply_monthly_rebalance
from strategy_ema import strategy_f3
from strategy_advanced import ALL_ADVANCED
from backtest import backtest
from indicators import (ema, rolling_max_drawdown, roc, vol_percentile,
                        vol_target_scalar, bayesian_regime_prob,
                        kelly_lite_fraction, vol_regime_state)
from metrics import (compute_all_metrics, calmar_ratio, max_drawdown,
                     annualized_return, sharpe_ratio, trades_per_year)
from visualize import plot_equity_curves, plot_regime_overlay

OUT = "output"
SEP = "=" * 70


def _baseline_b(close):
    raw = strategy_b_tristate(close, REGIME.sma_slow, REGIME.sma_fast,
                              REGIME.panic_drawdown_pct, REGIME.panic_lookback_days)
    dd = rolling_max_drawdown(close, REGIME.panic_lookback_days)
    p = (dd > -REGIME.panic_drawdown_pct).astype(float)
    return apply_monthly_rebalance(raw, p)


def main():
    os.makedirs(OUT, exist_ok=True)

    print(f"\n{SEP}\n  FETCHING DATA\n{SEP}")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  {close.index[0].date()} -> {close.index[-1].date()} ({len(close)} days)")

    # Build all signals
    print(f"\n{SEP}\n  BUILDING SIGNALS\n{SEP}")
    signals = {}
    for name, func in ALL_ADVANCED.items():
        print(f"  Building {name}...")
        signals[name] = func(close)
    signals["F3: EMA+Vol+Mom20"] = strategy_f3(close)
    signals["B: SMA baseline"] = _baseline_b(close)
    signals["Buy & Hold"] = pd.Series(1.0, index=close.index)

    # Full period
    print(f"\n{SEP}\n  FULL PERIOD BACKTEST\n{SEP}")
    bt_all = {}
    for name, sig in signals.items():
        bt_all[name] = backtest(close, sig, initial_capital=BACKTEST.initial_capital)

    metrics = {}
    for name, bt in bt_all.items():
        metrics[name] = compute_all_metrics(bt)
    mdf = pd.DataFrame(metrics).T
    print(mdf.to_string())

    # Time in market
    print(f"\n{SEP}\n  TIME IN MARKET\n{SEP}")
    for name, sig in signals.items():
        print(f"  {name:25s}  in={((sig > 0.01).mean()*100):.0f}%  avg_pos={sig.mean()*100:.0f}%")

    # IS vs OOS
    print(f"\n{SEP}\n  IN-SAMPLE vs OUT-OF-SAMPLE\n{SEP}")
    is_c = close[:BACKTEST.insample_end]
    oos_c = close[BACKTEST.insample_end:]
    print(f"  IS:  {is_c.index[0].date()} -> {is_c.index[-1].date()}")
    print(f"  OOS: {oos_c.index[0].date()} -> {oos_c.index[-1].date()}")

    for label, sub in [("IS", is_c), ("OOS", oos_c)]:
        print(f"\n  {label}:")
        for name, func in ALL_ADVANCED.items():
            sig = func(sub)
            bt = backtest(sub, sig)
            eq = bt["equity"]
            print(f"    {name:25s} Calmar={calmar_ratio(eq):5.2f}  "
                  f"Return={annualized_return(eq)*100:5.1f}%  "
                  f"MaxDD={max_drawdown(eq)*100:+6.1f}%")
        for extra_name, extra_func in [("F3", lambda c: strategy_f3(c)),
                                        ("B-SMA", lambda c: _baseline_b(c))]:
            sig = extra_func(sub)
            bt = backtest(sub, sig)
            eq = bt["equity"]
            print(f"    {extra_name:25s} Calmar={calmar_ratio(eq):5.2f}  "
                  f"Return={annualized_return(eq)*100:5.1f}%  "
                  f"MaxDD={max_drawdown(eq)*100:+6.1f}%")
        bt_bh = backtest(sub, pd.Series(1.0, index=sub.index))
        eq_bh = bt_bh["equity"]
        print(f"    {'Buy & Hold':25s} Calmar={calmar_ratio(eq_bh):5.2f}  "
              f"Return={annualized_return(eq_bh)*100:5.1f}%  "
              f"MaxDD={max_drawdown(eq_bh)*100:+6.1f}%")

    # Drawdown autopsy
    print(f"\n{SEP}\n  DRAWDOWN AUTOPSY\n{SEP}")
    top_strats = sorted(ALL_ADVANCED.keys(),
                        key=lambda n: calmar_ratio(bt_all[n]["equity"]),
                        reverse=True)[:4]
    for name in top_strats + ["B: SMA baseline"]:
        bt = bt_all[name]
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
            print(f"    #{rank+1}: {peak.date()} -> {worst.date()} "
                  f"({(worst-peak).days}d), DD={dd_c[worst]:.1f}%, rec={rec_s}")
            dd_c[peak:worst] = 0

    # Walk-forward
    print(f"\n{SEP}\n  WALK-FORWARD (6-month OOS windows)\n{SEP}")
    warmup = 250
    end = close.index[-1]
    cursor = close.index[0] + pd.DateOffset(years=2)
    wf = {name: [] for name in list(ALL_ADVANCED.keys()) + ["F3", "B-SMA", "BH"]}

    while cursor + pd.DateOffset(months=6) <= end:
        ts, te = cursor, cursor + pd.DateOffset(months=6)
        ext = close[ts - pd.DateOffset(days=warmup + 30):te]
        test = close[ts:te]
        if len(test) < 20 or len(ext) < warmup:
            cursor += pd.DateOffset(months=6)
            continue

        for name, func in ALL_ADVANCED.items():
            sig = func(ext).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            wf[name].append({"r": (eq.iloc[-1]/eq.iloc[0]-1)*100, "d": max_drawdown(eq)*100})

        sig_f3 = strategy_f3(ext).reindex(test.index).fillna(0)
        bt_f3 = backtest(test, sig_f3, initial_capital=10_000)
        wf["F3"].append({"r": (bt_f3["equity"].iloc[-1]/bt_f3["equity"].iloc[0]-1)*100,
                         "d": max_drawdown(bt_f3["equity"])*100})

        sig_b = _baseline_b(ext).reindex(test.index).fillna(0)
        bt_b = backtest(test, sig_b, initial_capital=10_000)
        wf["B-SMA"].append({"r": (bt_b["equity"].iloc[-1]/bt_b["equity"].iloc[0]-1)*100,
                            "d": max_drawdown(bt_b["equity"])*100})

        bt_bh = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
        wf["BH"].append({"r": (bt_bh["equity"].iloc[-1]/bt_bh["equity"].iloc[0]-1)*100,
                         "d": max_drawdown(bt_bh["equity"])*100})

        cursor += pd.DateOffset(months=6)

    for name, periods in wf.items():
        if not periods:
            continue
        rets = [p["r"] for p in periods]
        dds = [p["d"] for p in periods]
        n = len(periods)
        pp = sum(1 for r in rets if r > 0) / n * 100
        print(f"  {name:25s} {n}p | pos={pp:.0f}% | "
              f"med_ret={np.median(rets):+.1f}% | worst_dd={min(dds):.1f}% | "
              f"med_dd={np.median(dds):.1f}%")

    # Crisis stress
    print(f"\n{SEP}\n  CRISIS STRESS TEST\n{SEP}")
    crises = {
        "COVID crash (2020)":       ("2020-02-15", "2020-04-30"),
        "2022 full bear":           ("2021-11-01", "2022-12-31"),
        "FTX collapse (2022)":      ("2022-10-01", "2022-12-31"),
        "2024 correction":          ("2024-03-01", "2024-09-30"),
    }
    for crisis, (s, e) in crises.items():
        test = close[s:e]
        ext = close[pd.Timestamp(s)-pd.DateOffset(days=280):e]
        if len(test) < 10 or len(ext) < 250:
            continue
        print(f"\n  {crisis}:")
        for name in top_strats[:3]:
            func = ALL_ADVANCED[name]
            sig = func(ext).reindex(test.index).fillna(0)
            bt = backtest(test, sig, initial_capital=10_000)
            eq = bt["equity"]
            print(f"    {name:25s}  ret={(eq.iloc[-1]/eq.iloc[0]-1)*100:+7.1f}%  "
                  f"maxDD={max_drawdown(eq)*100:+7.1f}%")
        bt_bh = backtest(test, pd.Series(1.0, index=test.index), initial_capital=10_000)
        eq_bh = bt_bh["equity"]
        print(f"    {'Buy & Hold':25s}  ret={(eq_bh.iloc[-1]/eq_bh.iloc[0]-1)*100:+7.1f}%  "
              f"maxDD={max_drawdown(eq_bh)*100:+7.1f}%")

    # Fee sensitivity for top 3
    print(f"\n{SEP}\n  FEE SENSITIVITY (top 3)\n{SEP}")
    for name in top_strats[:3]:
        sig = signals[name]
        print(f"  {name}:")
        for fee in [0.10, 0.26, 0.50]:
            bt = backtest(close, sig, cost_pct=fee)
            eq = bt["equity"]
            print(f"    fee={fee:.2f}%: Calmar={calmar_ratio(eq):.2f}  "
                  f"MaxDD={max_drawdown(eq)*100:.1f}%  "
                  f"Trades/yr={trades_per_year(sig):.1f}")

    # Monte Carlo for #1
    print(f"\n{SEP}\n  MONTE CARLO PERMUTATION (best strategy)\n{SEP}")
    best = top_strats[0]
    real_cal = calmar_ratio(bt_all[best]["equity"])
    rng = np.random.default_rng(42)
    rcals = []
    best_sig = signals[best]
    for _ in range(500):
        sv = best_sig.values.copy()
        rng.shuffle(sv)
        bt = backtest(close, pd.Series(sv, index=close.index))
        c = calmar_ratio(bt["equity"])
        if np.isfinite(c):
            rcals.append(c)
    rcals = np.array(rcals)
    pv = (rcals >= real_cal).mean()
    print(f"  {best}")
    print(f"  Real Calmar:     {real_cal:.2f}")
    print(f"  Random mean:     {rcals.mean():.2f}")
    print(f"  Random 95th pct: {np.percentile(rcals, 95):.2f}")
    print(f"  p-value:         {pv:.3f} {'SIGNIFICANT' if pv < 0.05 else 'NOT SIG'}")

    # Overfit gap
    print(f"\n{SEP}\n  OVERFIT CHECK: IS vs OOS Calmar gap\n{SEP}")
    for name, func in ALL_ADVANCED.items():
        is_sig = func(is_c)
        oos_sig = func(oos_c)
        ci = calmar_ratio(backtest(is_c, is_sig)["equity"])
        co = calmar_ratio(backtest(oos_c, oos_sig)["equity"])
        marker = " <-- BEST OOS" if co == max(
            calmar_ratio(backtest(oos_c, f(oos_c))["equity"])
            for f in ALL_ADVANCED.values()
        ) else ""
        print(f"  {name:25s}  IS={ci:.2f}  OOS={co:.2f}  gap={ci-co:.2f}{marker}")

    # Charts
    print(f"\n{SEP}\n  CHARTS\n{SEP}")
    plot_equity_curves(bt_all, save_path=f"{OUT}/equity_advanced.png")

    print(f"\n{SEP}\n  FINAL RANKING\n{SEP}")
    print(mdf.to_string())
    print()


if __name__ == "__main__":
    main()
