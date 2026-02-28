import numpy as np
import pandas as pd

from config import KRAKEN


def backtest(close: pd.Series,
             position: pd.Series,
             initial_capital: float = 10_000.0,
             cost_pct: float = KRAKEN.total_cost_pct) -> pd.DataFrame:
    """Vectorized backtest with transaction costs.

    Returns DataFrame with columns: equity, returns, drawdown, position.
    """
    daily_ret = close.pct_change().fillna(0.0)
    pos_change = position.diff().abs().fillna(0.0)
    trade_cost = pos_change * (cost_pct / 100)

    strategy_ret = position.shift(1).fillna(0.0) * daily_ret - trade_cost
    equity = initial_capital * (1 + strategy_ret).cumprod()

    running_max = equity.cummax()
    drawdown_pct = (equity - running_max) / running_max * 100

    result = pd.DataFrame({
        "equity": equity,
        "returns": strategy_ret,
        "drawdown_pct": drawdown_pct,
        "position": position,
    }, index=close.index)

    return result
