import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np


def plot_equity_curves(bt_results: dict, save_path: str = "equity_curves.png"):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    for name, bt in bt_results.items():
        axes[0].plot(bt["equity"], label=name, linewidth=1.2)
    axes[0].set_ylabel("Equity ($)")
    axes[0].set_title("Bitcoin Regime Filter — Equity Curves")
    axes[0].legend(loc="upper left")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)

    for name, bt in bt_results.items():
        axes[1].fill_between(bt.index, bt["drawdown_pct"], 0, alpha=0.3, label=name)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_regime_overlay(close: pd.Series, signals: dict,
                        save_path: str = "regime_overlay.png"):
    fig, axes = plt.subplots(len(signals), 1, figsize=(14, 4 * len(signals)),
                             sharex=True)
    if len(signals) == 1:
        axes = [axes]

    for ax, (name, sig) in zip(axes, signals.items()):
        ax.plot(close, color="black", linewidth=0.8, label="BTC Price")
        bull = sig >= 0.99
        cautious = (sig > 0.01) & (sig < 0.99)
        bear = sig <= 0.01
        ax.fill_between(close.index, close.min(), close.max(),
                        where=bull, alpha=0.15, color="green", label="Bull")
        ax.fill_between(close.index, close.min(), close.max(),
                        where=cautious, alpha=0.15, color="orange", label="Cautious")
        ax.fill_between(close.index, close.min(), close.max(),
                        where=bear, alpha=0.10, color="red", label="Bear")
        ax.set_yscale("log")
        ax.set_title(f"Regime: {name}")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_parameter_stability(stability_df: pd.DataFrame,
                             save_path: str = "param_stability.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(stability_df["sma_lookback"], stability_df["calmar"],
           width=8, color="steelblue", alpha=0.8)
    ax.axvline(x=200, color="red", linestyle="--", label="Default (200d)")
    ax.set_xlabel("SMA Lookback (days)")
    ax.set_ylabel("Calmar Ratio")
    ax.set_title("Parameter Stability — SMA Lookback Sweep")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_monte_carlo(mc_result: dict, save_path: str = "monte_carlo.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axvline(x=mc_result["real_calmar"], color="red", linewidth=2,
               label=f"Real Calmar = {mc_result['real_calmar']:.2f}")
    ax.axvline(x=mc_result["random_mean"], color="blue", linestyle="--",
               label=f"Random Mean = {mc_result['random_mean']:.2f}")
    ax.axvline(x=mc_result["random_95th"], color="orange", linestyle="--",
               label=f"Random 95th = {mc_result['random_95th']:.2f}")
    ax.set_xlabel("Calmar Ratio")
    ax.set_title(f"Monte Carlo Permutation Test (p = {mc_result['p_value']:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_walk_forward(wf_df: pd.DataFrame, save_path: str = "walk_forward.png"):
    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(wf_df))
    colors = ["green" if c > 0 else "red" for c in wf_df["calmar"]]
    ax.bar(x, wf_df["calmar"], color=colors, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in wf_df["test_start"]],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Calmar Ratio")
    ax.set_title("Walk-Forward Out-of-Sample Calmar per Period")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")
