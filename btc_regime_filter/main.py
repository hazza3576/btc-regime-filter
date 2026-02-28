#!/usr/bin/env python3
"""Bitcoin Regime Filter -- Main Runner

Downloads BTC data, runs Strategy A/B/C backtests, performs anti-overfit
validation, stress testing, and generates charts.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from config import BACKTEST, REGIME, WALKFORWARD
from data import fetch_btc_daily
from regime import generate_regime_signals
from backtest import backtest
from metrics import compute_all_metrics, calmar_ratio
from walk_forward import walk_forward_validation, combinatorial_purged_cv
from anti_overfit import parameter_stability_sweep, monte_carlo_permutation, fee_sensitivity
from stress_test import (crisis_period_analysis, synthetic_stress_test,
                         bootstrap_resample_test, detailed_walk_forward,
                         CRISIS_PERIODS)
from visualize import (plot_equity_curves, plot_regime_overlay,
                       plot_parameter_stability, plot_monte_carlo,
                       plot_walk_forward)

OUT_DIR = "output"


def separator(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    separator("1. FETCHING DATA")
    df = fetch_btc_daily()
    close = df["Close"]
    print(f"  BTC-USD daily: {close.index[0].date()} -> {close.index[-1].date()} "
          f"({len(close)} days)")

    separator("2. GENERATING REGIME SIGNALS")
    signals = generate_regime_signals(
        close,
        sma_len=REGIME.sma_slow,
        sma_fast_len=REGIME.sma_fast,
        hysteresis_pct=REGIME.hysteresis_pct,
        panic_drawdown_pct=REGIME.panic_drawdown_pct,
        panic_lookback=REGIME.panic_lookback_days,
        trailing_stop_pct=20.0,
    )
    for name, sig in signals.items():
        pct_in = (sig > 0.01).mean() * 100
        print(f"  {name}: {pct_in:.0f}% time in market")

    separator("3. FULL-PERIOD BACKTEST")
    bt_results = {}
    for name, sig in signals.items():
        bt = backtest(close, sig, initial_capital=BACKTEST.initial_capital)
        bt_results[name] = bt

    metrics_table = {}
    for name, bt in bt_results.items():
        metrics_table[name] = compute_all_metrics(bt)

    metrics_df = pd.DataFrame(metrics_table).T
    print(f"\n  Full Period ({close.index[0].date()} -> {close.index[-1].date()}):\n")
    print(metrics_df.to_string())

    separator("4. IN-SAMPLE vs OUT-OF-SAMPLE SPLIT")
    insample = close[:BACKTEST.insample_end]
    oosample = close[BACKTEST.insample_end:]

    if len(oosample) > 50:
        print(f"  In-sample:     {insample.index[0].date()} -> {insample.index[-1].date()}")
        print(f"  Out-of-sample: {oosample.index[0].date()} -> {oosample.index[-1].date()}")

        for label, subset in [("In-Sample", insample), ("Out-of-Sample", oosample)]:
            sigs = generate_regime_signals(
                subset, sma_len=REGIME.sma_slow, sma_fast_len=REGIME.sma_fast,
                hysteresis_pct=REGIME.hysteresis_pct,
                panic_drawdown_pct=REGIME.panic_drawdown_pct,
                panic_lookback=REGIME.panic_lookback_days,
                trailing_stop_pct=20.0,
            )
            print(f"\n  {label}:")
            for name, sig in sigs.items():
                bt = backtest(subset, sig)
                m = compute_all_metrics(bt)
                print(f"    {name}: Calmar={m['Calmar Ratio']}, "
                      f"Return={m['Annualized Return']}, MaxDD={m['Max Drawdown']}")
    else:
        print("  Insufficient out-of-sample data.")

    separator("5. DRAWDOWN AUTOPSY -- WORST EVENTS")
    for name in ["Strategy B (3-State)", "Strategy C (Protected)", "Buy & Hold"]:
        bt = bt_results[name]
        eq = bt["equity"]
        sig = bt["position"]
        running_max = eq.cummax()
        dd = (eq - running_max) / running_max * 100
        print(f"\n  {name} -- Top 3 drawdowns:")
        dd_copy = dd.copy()
        for rank in range(3):
            worst = dd_copy.idxmin()
            peak = eq[:worst].idxmax()
            post = eq[worst:]
            recovery = post[post >= eq[peak]]
            rec_str = str(recovery.index[0].date()) if len(recovery) > 0 else "Never"
            print(f"    #{rank+1}: {peak.date()} -> {worst.date()}, "
                  f"DD={dd_copy[worst]:.1f}%, recovery={rec_str}")
            dd_copy[peak:worst] = 0

    # ================================================================
    # STRESS TESTS
    # ================================================================

    separator("6. CRISIS PERIOD STRESS TEST")
    print("  Testing each strategy during specific BTC crises...")
    crisis_df = crisis_period_analysis(close)
    if len(crisis_df) > 0:
        pivot = crisis_df.pivot_table(
            index="Crisis", columns="Strategy",
            values=["Return %", "Max DD %"], aggfunc="first"
        )
        for crisis_name in CRISIS_PERIODS:
            rows = crisis_df[crisis_df["Crisis"] == crisis_name]
            if len(rows) == 0:
                continue
            print(f"\n  {crisis_name}:")
            for _, row in rows.iterrows():
                print(f"    {row['Strategy']:30s}  ret={row['Return %']:+6.1f}%  "
                      f"maxDD={row['Max DD %']:+6.1f}%  avg_pos={row['Avg Position']:.2f}")

    separator("7. DETAILED WALK-FORWARD (ALL STRATEGIES)")
    wf_detailed = detailed_walk_forward(close, test_months=6)
    if len(wf_detailed) > 0:
        for strat in wf_detailed["strategy"].unique():
            sub = wf_detailed[wf_detailed["strategy"] == strat]
            n_periods = len(sub)
            median_ret = sub["return_pct"].median()
            median_dd = sub["max_dd_pct"].median()
            pct_positive = (sub["return_pct"] > 0).mean() * 100
            worst_dd = sub["max_dd_pct"].min()
            print(f"\n  {strat}:")
            print(f"    {n_periods} periods | median return: {median_ret:+.1f}% | "
                  f"positive: {pct_positive:.0f}%")
            print(f"    median DD: {median_dd:.1f}% | worst period DD: {worst_dd:.1f}%")

    separator("8. SYNTHETIC STRESS SCENARIOS")
    print("  Running 200 synthetic scenarios (amplified vol, flash crash,")
    print("  slow bleed, V-recovery)...")
    synth_df = synthetic_stress_test(close, n_sims=200)

    for strat in synth_df["strategy"].unique():
        sub = synth_df[synth_df["strategy"] == strat]
        print(f"\n  {strat}:")
        print(f"    Median MaxDD: {sub['max_dd_pct'].median():.1f}%")
        print(f"    95th pctl MaxDD: {sub['max_dd_pct'].quantile(0.05):.1f}%")
        print(f"    Median Calmar: {sub['calmar'].median():.2f}")
        for scenario in sub["scenario"].unique():
            s = sub[sub["scenario"] == scenario]
            print(f"    [{scenario}] med_ret={s['return_pct'].median():+.0f}% "
                  f"med_dd={s['max_dd_pct'].median():.1f}%")

    separator("9. BOOTSTRAP RESAMPLE (500 alternate histories)")
    print("  Block-bootstrap with 20-day blocks...")
    boot_df = bootstrap_resample_test(close, n_boots=500, block_size=20)

    for strat in boot_df["strategy"].unique():
        sub = boot_df[boot_df["strategy"] == strat]
        print(f"\n  {strat}:")
        print(f"    Median MaxDD: {sub['max_dd_pct'].median():.1f}%")
        print(f"    5th pctl MaxDD (worst case): {sub['max_dd_pct'].quantile(0.05):.1f}%")
        print(f"    Median Calmar: {sub['calmar'].median():.2f}")
        print(f"    5th pctl Calmar: {sub['calmar'].quantile(0.05):.2f}")
        dd_better = (sub["max_dd_pct"] > -35).mean() * 100
        print(f"    % histories where DD > -35%: {dd_better:.0f}%")

    # ================================================================
    # ANTI-OVERFIT VALIDATION
    # ================================================================

    separator("10. PARAMETER STABILITY SWEEP")
    stability = parameter_stability_sweep(close)
    print(stability.to_string(index=False))
    calmar_at_200 = stability.loc[stability["sma_lookback"] == 200, "calmar"].values
    if len(calmar_at_200) > 0:
        neighbors = stability[
            (stability["sma_lookback"] >= 180) & (stability["sma_lookback"] <= 220)
        ]["calmar"]
        print(f"\n  Calmar at 200d SMA: {calmar_at_200[0]:.2f}")
        print(f"  Calmar range [180-220]: {neighbors.min():.2f} - {neighbors.max():.2f}")
        spread = neighbors.max() - neighbors.min()
        print(f"  Stability: {'GOOD (flat plateau)' if spread < 0.5 else 'MODERATE' if spread < 1.0 else 'FRAGILE'}")
    plot_parameter_stability(stability, save_path=f"{OUT_DIR}/param_stability.png")

    separator("11. MONTE CARLO PERMUTATION TEST")
    target_strat = "Strategy C (Protected)"
    real_calmar = calmar_ratio(bt_results[target_strat]["equity"])
    mc = monte_carlo_permutation(close, real_calmar, n_sims=WALKFORWARD.n_monte_carlo)
    print(f"  Strategy: {target_strat}")
    print(f"  Real Calmar:     {mc['real_calmar']:.2f}")
    print(f"  Random Mean:     {mc['random_mean']:.2f}")
    print(f"  Random 95th pct: {mc['random_95th']:.2f}")
    print(f"  p-value:         {mc['p_value']:.3f}")
    print(f"  Conclusion:      {'SIGNIFICANT' if mc['p_value'] < 0.05 else 'NOT significant'}")
    plot_monte_carlo(mc, save_path=f"{OUT_DIR}/monte_carlo.png")

    separator("12. TRANSACTION COST SENSITIVITY")
    fee_df = fee_sensitivity(close)
    print(fee_df.to_string(index=False))
    fee_spread = fee_df["calmar"].max() - fee_df["calmar"].min()
    print(f"  Spread: {fee_spread:.2f} -- {'Robust to fees' if fee_spread < 0.3 else 'Sensitive to fees'}")

    separator("13. GENERATING CHARTS")
    plot_equity_curves(bt_results, save_path=f"{OUT_DIR}/equity_curves.png")
    filtered_signals = {k: v for k, v in signals.items() if k != "Buy & Hold"}
    plot_regime_overlay(close, filtered_signals,
                        save_path=f"{OUT_DIR}/regime_overlay.png")

    separator("FINAL SUMMARY")
    print("\n  Strategy comparison (full period):")
    print(metrics_df.to_string())
    print(f"\n  Charts saved to: {OUT_DIR}/")
    print()


if __name__ == "__main__":
    main()
