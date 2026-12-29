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
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import ta

from src.config import (
    INDICATOR_PARAMS,
    INTRADAY_MAX_PERIOD,
    get_annualization_factor,
    get_exchange_close_cutoff_utc,
)
from src.data.anomaly_detector import compute_causal_shock_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TechnicalIndicators")

# Minimum bars required for EMA200 warm-up
MIN_ROWS_REQUIRED = INDICATOR_PARAMS["ema_trend"]


class TechnicalIndicatorEngine:
    """
    Transforms raw OHLCV market data into rich feature vectors for model inference.
    """

    @staticmethod
    def _align_causal_news_features(
        index: pd.Index,
        interval: str,
        ticker: str,
        news_df: Optional[pd.DataFrame],
        live_as_of: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aligns archived/live news sentiment to each bar strictly causally
        (published_at <= bar_close_utc) within a trailing 7-day exponentially
        decayed window (half-life ~48h). Returns (News_Sentiment_Score, News_Coverage_Count).
        """
        n_bars = len(index)
        sent_out = np.zeros(n_bars, dtype=float)
        cov_out = np.zeros(n_bars, dtype=float)

        if (
            n_bars == 0
            or news_df is None
            or news_df.empty
            or not isinstance(index, pd.DatetimeIndex)
            or not {"published_at", "sentiment_score"}.issubset(news_df.columns)
        ):
            return sent_out, cov_out

        news_work = news_df[["published_at", "sentiment_score"]].copy()
        news_work["published_at"] = pd.to_datetime(
            news_work["published_at"], utc=True, errors="coerce"
        )
        news_work["sentiment_score"] = pd.to_numeric(
            news_work["sentiment_score"], errors="coerce"
        )
        news_work = news_work.dropna(subset=["published_at", "sentiment_score"])
        if news_work.empty:
            return sent_out, cov_out

        epoch_utc = pd.Timestamp("1970-01-01", tz="UTC")

        news_work = news_work.sort_values("published_at", ascending=True)
        pub_sec = (
            (news_work["published_at"] - epoch_utc)
            .dt.total_seconds()
            .to_numpy(dtype=np.float64)
        )
        scores = np.clip(news_work["sentiment_score"].to_numpy(dtype=float), -1.0, 1.0)

        clean_interval = str(interval).strip().lower()
        is_intraday = clean_interval in INTRADAY_MAX_PERIOD

        if is_intraday:
            idx_utc = (
                index.tz_localize("UTC")
                if index.tz is None
                else index.tz_convert("UTC")
            )
            cutoff_secs = (
                (idx_utc - epoch_utc)
                .total_seconds()
                .to_numpy(dtype=np.float64, copy=True)
            )
        else:
            cutoff_hms = get_exchange_close_cutoff_utc(ticker)
            hh, mm, ss = (int(part) for part in cutoff_hms.split(":"))
            offset_sec = hh * 3600.0 + mm * 60.0 + ss
            naive_dates = index.tz_localize(None) if index.tz is not None else index
            midnight_utc = naive_dates.normalize().tz_localize("UTC")
            cutoff_secs = (
                (midnight_utc - epoch_utc)
                .total_seconds()
                .to_numpy(dtype=np.float64, copy=True)
                + offset_sec
            )

        if live_as_of is not None:
            live_ts = pd.to_datetime(live_as_of, utc=True, errors="coerce")
            if pd.notna(live_ts):
                cutoff_secs[-1] = float(live_ts.timestamp())

        window_sec = 7.0 * 86400.0
        for i in range(n_bars):
            c_sec = float(cutoff_secs[i])
            left = int(np.searchsorted(pub_sec, c_sec - window_sec, side="left"))
            right = int(np.searchsorted(pub_sec, c_sec, side="right"))
            count = right - left
            if count <= 0:
                continue
            age_hours = np.maximum(0.0, (c_sec - pub_sec[left:right]) / 3600.0)
            weights = np.exp(-age_hours / 48.0)
            w_sum = float(weights.sum())
            if w_sum > 0.0:
                weighted_sent = float(np.dot(scores[left:right], weights) / w_sum)
                sent_out[i] = float(np.clip(weighted_sent, -1.0, 1.0))
            cov_out[i] = float(np.log1p(count))

        return sent_out, cov_out

    @staticmethod
    def add_all_indicators(
        df: pd.DataFrame,
        interval: str = "1d",
        ticker: str = "",
        adaptive_warmup: bool = False,
        news_df: Optional[pd.DataFrame] = None,
        live_as_of: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Computes all engineered quantitative columns (supporting v1_raw [21],
        v2_stationary [20], v3_regime [28], and v4_context [35] schemas) and returns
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

        min_bars = 60 if adaptive_warmup else 50
        if len(df) < min_bars:
            logger.warning(
                f"DataFrame is too small ({len(df)} rows) "
                "to calculate technical indicators."
            )
            return pd.DataFrame()

        if adaptive_warmup and len(df) < MIN_ROWS_REQUIRED:
            ema_trend_window = min(MIN_ROWS_REQUIRED, max(35, len(df) // 3))
            ema50_window = min(50, max(28, ema_trend_window - 7))
            warmup_mode = f"adaptive_{ema_trend_window}"
        else:
            ema_trend_window = MIN_ROWS_REQUIRED
            ema50_window = 50
            warmup_mode = f"standard_{MIN_ROWS_REQUIRED}"

        orig_attrs = dict(getattr(df, "attrs", {}) or {})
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
                close=data["Adj Close"], window=ema50_window, fillna=False
            ).ema_indicator()
            data["EMA200"] = ta.trend.EMAIndicator(
                close=data["Adj Close"], window=ema_trend_window, fillna=False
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

            # ── 10b. Orthogonal v3_regime features (zero lookahead) ──────────
            adx_ind = ta.trend.ADXIndicator(
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                window=14,
                fillna=False,
            )
            data["ADX"] = adx_ind.adx().fillna(0.0)
            data["ADX_diff"] = data["ADX"].diff(5).fillna(0.0)
            data["DI_diff"] = (adx_ind.adx_pos() - adx_ind.adx_neg()).fillna(0.0)

            # Volatility-of-volatility highlights sudden regime transitions
            data["Vol_of_Vol"] = data["RealizedVol"].rolling(window=20).std().fillna(0.0)

            # Variance ratio (> 1 trending, < 1 mean-reverting) on log returns
            var_1 = data["LogReturn"].rolling(window=20).var()
            lr_5 = data["LogReturn"].rolling(window=5).sum()
            var_5 = lr_5.rolling(window=20).var()
            data["Variance_Ratio_20"] = np.where(
                var_1 > 1e-12,
                (var_5 / (5.0 * var_1)).clip(0.0, 5.0),
                1.0,
            )

            # Relative volume ratio (1.0 neutral fallback on zero-volume CFDs)
            vol_ma20 = volume.rolling(window=20).mean()
            data["Vol_Ratio_20"] = np.where(
                vol_ma20 > 0,
                (volume / vol_ma20).clip(0.0, 10.0),
                1.0,
            )

            # Candle structure: body conviction and upper/lower wick imbalance
            candle_range = (data["High"] - data["Low"]).replace(0, np.nan)
            if "Open" in data.columns:
                open_px = data["Open"]
            else:
                open_px = data["Close"].shift(1).fillna(data["Close"])
            body = data["Close"] - open_px
            upper_wick = data["High"] - np.maximum(data["Close"], open_px)
            lower_wick = np.minimum(data["Close"], open_px) - data["Low"]
            data["Candle_Body_Ratio"] = (body / candle_range).fillna(0.0).clip(-1.0, 1.0)
            data["Wick_Imbalance"] = (
                ((lower_wick - upper_wick) / candle_range).fillna(0.0).clip(-1.0, 1.0)
            )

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

            # ── 11b. Causal v4_context Shock & News Features ─────────────────
            shock_df = compute_causal_shock_features(data)
            for col in shock_df.columns:
                data[col] = shock_df[col]

            news_sent, news_cov = TechnicalIndicatorEngine._align_causal_news_features(
                index=data.index,
                interval=interval,
                ticker=ticker,
                news_df=news_df,
                live_as_of=live_as_of,
            )
            data["News_Sentiment_Score"] = news_sent
            data["News_Coverage_Count"] = news_cov

            # ── 12. Clean warm-up NaN rows while PRESERVING index ────────────
            clean_data = data.replace([np.inf, -np.inf], np.nan).dropna()

            if clean_data.empty:
                logger.warning(
                    f"No complete rows remained after indicator warm-up "
                    f"(input had {len(df)} rows; EMA200 requires ≥ {MIN_ROWS_REQUIRED})."
                )
                return pd.DataFrame()

            clean_data.attrs.update(orig_attrs)
            clean_data.attrs["warmup_mode"] = warmup_mode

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
