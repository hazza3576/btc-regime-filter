import yfinance as yf
import pandas as pd

from config import BACKTEST


def fetch_btc_daily(start: str = BACKTEST.start_date,
                    end: str = BACKTEST.end_date) -> pd.DataFrame:
    ticker = yf.Ticker("BTC-USD")
    df = ticker.history(start=start, end=end, auto_adjust=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = df.index.tz_localize(None)
    df.dropna(subset=["Close"], inplace=True)
    return df


if __name__ == "__main__":
    df = fetch_btc_daily()
    print(f"Fetched {len(df)} days: {df.index[0].date()} → {df.index[-1].date()}")
    print(df.tail())
