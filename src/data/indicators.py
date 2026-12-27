"""
Technical Indicator Engineering Module
Calculates Momentum, Trend, Volatility, Volume, and Seasonality features
for ML/DL model feature vectors.

Generates 28 engineered columns supporting both schema versions:
  - v1_raw (21 features): EMA7, EMA21, EMA50, EMA200, MACD_line, MACD_signal,
      MACD_diff, RSI, OBV, BBH, BBL, BB_width, RealizedVol, ATR_norm,
      Return, LogReturn, DistEMA200, DayOfWeek_sin, DayOfWeek_cos,
      Month_sin, Month_cos.
  - v2_stationary (20 features): EMA7_21_ratio, EMA21_50_ratio, EMA50_200_ratio,
      DistEMA200, MACD_line_norm, MACD_signal_norm, MACD_diff_norm, RSI,
      OBV_zscore, BBH, BBL, BB_width, RealizedVol, ATR_norm, Return,
      LogReturn, DayOfWeek_sin, DayOfWeek_cos, Month_sin, Month_cos.
"""

import logging

import numpy as np
import pandas as pd
import ta

from src.config import INDICATOR_PARAMS, get_annualization_factor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TechnicalIndicators")

# Minimum bars required for EMA200 warm-up
MIN_ROWS_REQUIRED = INDICATOR_PARAMS["ema_trend"]


class TechnicalIndicatorEngine:
    """
    Transforms raw OHLCV market data into rich feature vectors for model inference.
    """

    @staticmethod
    def add_all_indicators(
        df: pd.DataFrame,
        interval: str = "1d",
        ticker: str = "",
    ) -> pd.DataFrame:
        """
        Computes all 28 engineered quantitative columns (supporting both the
        21-feature ``v1_raw`` and 20-feature ``v2_stationary`` schemas) and returns
        a cleaned DataFrame with warm-up NaN rows removed while **preserving**
        the original DatetimeIndex (or integer index if no DatetimeIndex exists).

        Raises ``ValueError`` if required OHLC columns (``High``, ``Low``, ``Close``)
        are missing from a non-empty input DataFrame. Returns an empty DataFrame if
        input is empty or has too few bars to compute indicators.
        """
        if df is None or df.empty:
            logger.warning("DataFrame is empty — cannot calculate technical indicators.")
            return pd.DataFrame()

        required_ohlc = {"High", "Low", "Close"}
        missing_ohlc = sorted(required_ohlc - set(df.columns))
        if missing_ohlc:
            raise ValueError(
                f"Missing required OHLC column(s) for technical indicators: {missing_ohlc}"
            )

        if len(df) < 50:
            logger.warning(
                f"DataFrame is too small ({len(df)} rows) "
                "to calculate technical indicators."
            )
            return pd.DataFrame()

        data = df.copy()
        if not data.index.is_monotonic_increasing:
            logger.warning(
                "Input DataFrame index is not monotonically increasing; sorting ascending."
            )
            data = data.sort_index()

        if "Adj Close" not in data.columns:
            data["Adj Close"] = data["Close"]

        try:
            # ── 1. Exponential Moving Averages ───────────────────────────────
            data["EMA7"] = ta.trend.EMAIndicator(
                close=data["Adj Close"], window=INDICATOR_PARAMS["ema_fast"], fillna=False
            ).ema_indicator()
            data["EMA21"] = ta.trend.EMAIndicator(
                close=data["Adj Close"], window=INDICATOR_PARAMS["ema_slow"], fillna=False
            ).ema_indicator()
            data["EMA50"] = ta.trend.EMAIndicator(
                close=data["Adj Close"], window=50, fillna=False
            ).ema_indicator()
            data["EMA200"] = ta.trend.EMAIndicator(
                close=data["Adj Close"], window=INDICATOR_PARAMS["ema_trend"], fillna=False
            ).ema_indicator()

            # ── 2. MACD ──────────────────────────────────────────────────────
            macd = ta.trend.MACD(
                close=data["Adj Close"],
                window_slow=INDICATOR_PARAMS["macd_slow"],
                window_fast=INDICATOR_PARAMS["macd_fast"],
                window_sign=INDICATOR_PARAMS["macd_signal"],
                fillna=False,
            )
            data["MACD_line"] = macd.macd()
            data["MACD_signal"] = macd.macd_signal()
            data["MACD_diff"] = macd.macd_diff()

            # ── 3. RSI ───────────────────────────────────────────────────────
            data["RSI"] = ta.momentum.RSIIndicator(
                close=data["Adj Close"],
                window=INDICATOR_PARAMS["rsi_period"],
                fillna=False,
            ).rsi()

            # ── 4. On-Balance Volume ─────────────────────────────────────────
            if "Volume" in data.columns:
                volume = data["Volume"].fillna(0.0)
            else:
                logger.info("No 'Volume' column found — defaulting volume to 0.0.")
                volume = pd.Series(0.0, index=data.index, dtype=float)
            if (volume == 0).all():
                logger.info(
                    "All Volume values are zero (common on CFD feeds) — OBV will be flat 0."
                )
            data["OBV"] = ta.volume.OnBalanceVolumeIndicator(
                close=data["Adj Close"], volume=volume, fillna=False
            ).on_balance_volume()

            # ── 5. Bollinger Bands ───────────────────────────────────────────
            bb = ta.volatility.BollingerBands(
                close=data["Adj Close"],
                window=INDICATOR_PARAMS["bollinger_window"],
                window_dev=INDICATOR_PARAMS["bollinger_std"],
                fillna=False,
            )
            data["BBH"] = bb.bollinger_hband_indicator()
            data["BBL"] = bb.bollinger_lband_indicator()
            data["BB_width"] = bb.bollinger_wband()

            # ── 6. Simple Percentage Return ──────────────────────────────────
            data["Return"] = data["Adj Close"].pct_change()

            # ── 7. Log Return ────────────────────────────────────────────────
            safe_price = data["Adj Close"].where(data["Adj Close"] > 0)
            data["LogReturn"] = np.log(safe_price / safe_price.shift(1))

            # ── 8. Historical Realized Volatility (annualised) ───────────────
            bars_per_year = get_annualization_factor(interval=interval, ticker=ticker)
            data["RealizedVol"] = (
                data["LogReturn"].rolling(window=20).std() * np.sqrt(bars_per_year)
            )

            # ── 9. Distance from EMA200 (regime indicator) ───────────────────
            safe_ema200 = data["EMA200"].replace(0, np.nan)
            data["DistEMA200"] = (data["Adj Close"] - safe_ema200) / safe_ema200

            # ── 9b. Scale-invariant v2_stationary ratio & normalized features ─
            safe_ema21 = data["EMA21"].replace(0, np.nan)
            safe_ema50 = data["EMA50"].replace(0, np.nan)
            safe_adj = data["Adj Close"].replace(0, np.nan)
            data["EMA7_21_ratio"] = (data["EMA7"] - safe_ema21) / safe_ema21
            data["EMA21_50_ratio"] = (data["EMA21"] - safe_ema50) / safe_ema50
            data["EMA50_200_ratio"] = (data["EMA50"] - safe_ema200) / safe_ema200
            data["MACD_line_norm"] = data["MACD_line"] / safe_adj
            data["MACD_signal_norm"] = data["MACD_signal"] / safe_adj
            data["MACD_diff_norm"] = data["MACD_diff"] / safe_adj
            obv_roll_mean = data["OBV"].rolling(window=20).mean()
            obv_roll_std = data["OBV"].rolling(window=20).std()
            data["OBV_zscore"] = np.where(
                obv_roll_std > 0,
                (data["OBV"] - obv_roll_mean) / obv_roll_std,
                0.0,
            )

            # ── 10. Normalised Average True Range ────────────────────────────
            atr = ta.volatility.AverageTrueRange(
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                window=14,
                fillna=False,
            ).average_true_range()
            safe_close = data["Close"].replace(0, np.nan)
            data["ATR_norm"] = atr / safe_close

            # ── 11. Cyclical Date Features ───────────────────────────────────
            if isinstance(data.index, pd.DatetimeIndex):
                dow = data.index.dayofweek.astype(float)
                month = data.index.month.astype(float)
                data["DayOfWeek_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
                data["DayOfWeek_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
                data["Month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
                data["Month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
            elif "Date" in data.columns:
                dt = pd.to_datetime(data["Date"])
                dow = dt.dt.dayofweek.astype(float)
                month = dt.dt.month.astype(float)
                data["DayOfWeek_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
                data["DayOfWeek_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
                data["Month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
                data["Month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
            else:
                logger.warning(
                    "No DatetimeIndex or Date column found — "
                    "cyclical date features set to 0."
                )
                for col in ["DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos"]:
                    data[col] = 0.0

            # ── 12. Clean warm-up NaN rows while PRESERVING index ────────────
            clean_data = data.replace([np.inf, -np.inf], np.nan).dropna()

            if clean_data.empty:
                logger.warning(
                    f"No complete rows remained after indicator warm-up "
                    f"(input had {len(df)} rows; EMA200 requires ≥ {MIN_ROWS_REQUIRED})."
                )
                return pd.DataFrame()

            logger.info(
                f"Feature Engineering Complete. Shape after cleaning: {clean_data.shape}"
            )
            return clean_data

        except Exception as exc:
            logger.error(f"Error computing technical indicators: {exc}")
            return pd.DataFrame()


# ── Standalone Verification Block ────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetcher import MarketDataFetcher

    raw_df = MarketDataFetcher.fetch_data(ticker="BTC-USD", period="2y", interval="1d")
    processed_df = TechnicalIndicatorEngine.add_all_indicators(
        raw_df, interval="1d", ticker="BTC-USD"
    )

    NEW_COLS = [
        "LogReturn", "RealizedVol", "DistEMA200",
        "ATR_norm",
        "DayOfWeek_sin", "DayOfWeek_cos",
        "Month_sin", "Month_cos",
    ]

    print("\n--- Technical Indicator Engine Verification ---")
    print(f"Total columns     : {len(processed_df.columns)}")
    print(f"Total rows        : {len(processed_df)}")
    print(f"Index type        : {type(processed_df.index).__name__}")
    print(f"New feature cols  : {NEW_COLS}")
    print()
    print(processed_df[["Adj Close", "LogReturn", "RealizedVol", "DistEMA200", "ATR_norm"]].tail(3))
    print()
    print(processed_df[["DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos"]].tail(3))

    for col in NEW_COLS:
        assert col in processed_df.columns, f"MISSING: {col}"
        assert not pd.isna(processed_df[col].iloc[-1]), f"NaN in last row: {col}"
    print("\nAll new feature sanity checks PASSED.")
