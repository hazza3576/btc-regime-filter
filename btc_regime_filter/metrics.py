import numpy as np
import pandas as pd


def annualized_return(equity: pd.Series) -> float:
    total_days = (equity.index[-1] - equity.index[0]).days
    if total_days <= 0:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0]
    return (total_return ** (365.25 / total_days)) - 1


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    return dd.min()


def calmar_ratio(equity: pd.Series) -> float:
    ann_ret = annualized_return(equity)
    mdd = abs(max_drawdown(equity))
    if mdd < 1e-10:
        return np.inf if ann_ret > 0 else 0.0
    return ann_ret / mdd


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.04) -> float:
    daily_rf = (1 + risk_free_annual) ** (1 / 365.25) - 1
    excess = returns - daily_rf
    if excess.std() < 1e-10:
        return 0.0
    return excess.mean() / excess.std() * np.sqrt(365.25)


def trade_count(position: pd.Series) -> int:
    changes = position.diff().abs()
    return int((changes > 0.01).sum())


def trades_per_year(position: pd.Series) -> float:
    n_trades = trade_count(position)
    days = (position.index[-1] - position.index[0]).days
    if days <= 0:
        return 0.0
    return n_trades / (days / 365.25)


def time_in_market_pct(position: pd.Series) -> float:
    return (position > 0.01).mean() * 100


def compute_all_metrics(bt_result: pd.DataFrame) -> dict:
    eq = bt_result["equity"]
    ret = bt_result["returns"]
    pos = bt_result["position"]
    return {
        "Annualized Return": f"{annualized_return(eq) * 100:.1f}%",
        "Max Drawdown": f"{max_drawdown(eq) * 100:.1f}%",
        "Calmar Ratio": f"{calmar_ratio(eq):.2f}",
        "Sharpe Ratio": f"{sharpe_ratio(ret):.2f}",
        "Trades/Year": f"{trades_per_year(pos):.1f}",
        "Time in Market": f"{time_in_market_pct(pos):.0f}%",
        "Final Equity": f"${eq.iloc[-1]:,.0f}",
    }
