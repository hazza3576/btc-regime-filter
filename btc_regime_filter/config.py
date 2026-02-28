from dataclasses import dataclass


@dataclass(frozen=True)
class KrakenConfig:
    pair: str = "XBT/USD"
    taker_fee_pct: float = 0.26
    slippage_pct: float = 0.10
    total_cost_pct: float = 0.36  # fee + slippage per trade


@dataclass(frozen=True)
class RegimeConfig:
    sma_slow: int = 200
    sma_fast: int = 50
    hysteresis_pct: float = 3.0
    panic_drawdown_pct: float = 15.0
    panic_lookback_days: int = 7


@dataclass(frozen=True)
class BacktestConfig:
    start_date: str = "2014-01-01"
    insample_end: str = "2022-12-31"
    end_date: str = "2025-12-31"
    initial_capital: float = 10_000.0
    rebalance_frequency: str = "monthly"


@dataclass(frozen=True)
class WalkForwardConfig:
    train_years: int = 3
    test_months: int = 6
    n_monte_carlo: int = 1000
    param_sweep_range: tuple = (100, 300)
    param_sweep_step: int = 10


KRAKEN = KrakenConfig()
REGIME = RegimeConfig()
BACKTEST = BacktestConfig()
WALKFORWARD = WalkForwardConfig()
