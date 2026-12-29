"""
Global Configuration for Stock Vision Predictor
Centralized settings for Data, Indicators, Models, and Backtesting.
"""

import os
from pathlib import Path
from typing import Dict, List

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_CHARTS_DIR = DATA_DIR / "sample_charts"
SQLITE_DB_PATH = os.path.join(DATA_DIR, "stockpred.db")

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Ticker & Market Defaults
DEFAULT_TICKER = "BTC-USD"
FALLBACK_TICKERS: List[str] = [
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "AAPL",
    "NVDA",
    "TSLA",
    "IBM",
    "MSFT",
    "^GSPC",
    "EURUSD=X",
    "GC=F",
    "CL=F",
]
DEFAULT_TIMEFRAME = "1d"  # Valid yfinance intervals: 1m, 5m, 15m, 30m, 1h, 1d, 1wk, 1mo
SUPPORTED_TIMEFRAMES: List[str] = ["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]

# Maximum supported lookback period per yfinance intraday interval
INTRADAY_MAX_PERIOD: Dict[str, str] = {
    "1m": "7d",
    "2m": "60d",
    "5m": "60d",
    "15m": "60d",
    "30m": "60d",
    "60m": "730d",
    "90m": "60d",
    "1h": "730d",
}

# Recommended minimum lookback period per interval so EMA200 warm-up (>=200 bars) succeeds
INTERVAL_RECOMMENDED_PERIOD: Dict[str, str] = {
    "1m": "7d",
    "2m": "60d",
    "5m": "60d",
    "15m": "60d",
    "30m": "60d",
    "60m": "730d",
    "90m": "60d",
    "1h": "730d",
    "1d": "2y",
    "1wk": "10y",
    "1mo": "max",
}


FULL_HISTORY_PERIOD = "max"

INTERNATIONAL_EXCHANGE_SUFFIXES: tuple = (
    ".NS",
    ".BO",
    ".L",
    ".T",
    ".DE",
    ".PA",
    ".HK",
    ".TO",
    ".AX",
    ".SS",
    ".SZ",
    ".SW",
    ".KS",
    ".SI",
)

EXCHANGE_CLOSE_CUTOFF_UTC: Dict[str, str] = {
    ".T": "06:00:00",
    ".KS": "06:00:00",
    ".AX": "06:00:00",
    ".HK": "08:00:00",
    ".SS": "08:00:00",
    ".SZ": "08:00:00",
    ".SI": "08:00:00",
    ".NS": "10:00:00",
    ".BO": "10:00:00",
    ".L": "16:30:00",
    ".DE": "16:30:00",
    ".PA": "16:30:00",
    ".SW": "16:30:00",
    ".TO": "21:00:00",
    "DEFAULT": "21:00:00",
    "CRYPTO": "23:59:59",
}


def get_recommended_period(interval: str, default_period: str = "2y") -> str:
    """Returns an interval-aware lookback period that satisfies EMA200 warm-up where possible."""
    return INTERVAL_RECOMMENDED_PERIOD.get(str(interval).strip().lower(), default_period)


def get_full_history_period(interval: str) -> str:
    """Returns 'max' for daily+ intervals and respects yfinance intraday limits."""
    norm = str(interval).strip().lower()
    if norm in INTRADAY_MAX_PERIOD:
        return INTRADAY_MAX_PERIOD[norm]
    return FULL_HISTORY_PERIOD


def get_exchange_close_cutoff_utc(ticker: str = "") -> str:
    """Returns the UTC bar-close cutoff timestamp (HH:MM:SS) for leak-free alignment."""
    sym = str(ticker or "").strip().upper()
    if sym and is_crypto_ticker(sym):
        return EXCHANGE_CLOSE_CUTOFF_UTC["CRYPTO"]
    for suffix in INTERNATIONAL_EXCHANGE_SUFFIXES:
        if sym.endswith(suffix):
            return EXCHANGE_CLOSE_CUTOFF_UTC[suffix]
    return EXCHANGE_CLOSE_CUTOFF_UTC["DEFAULT"]

# Approximate bars per year for volatility / Sharpe annualization
INTERVAL_BARS_PER_YEAR_EQUITY: Dict[str, float] = {
    "1m": 252 * 390,
    "5m": 252 * 78,
    "15m": 252 * 26,
    "30m": 252 * 13,
    "1h": 252 * 6.5,
    "1d": 252.0,
    "1wk": 52.0,
    "1mo": 12.0,
}

INTERVAL_BARS_PER_YEAR_CRYPTO: Dict[str, float] = {
    "1m": 365 * 1440,
    "5m": 365 * 288,
    "15m": 365 * 96,
    "30m": 365 * 48,
    "1h": 365 * 24,
    "1d": 365.0,
    "1wk": 52.0,
    "1mo": 12.0,
}


def is_crypto_ticker(ticker: str) -> bool:
    """Returns True for common 24/7 crypto tickers in yfinance format."""
    upper = ticker.strip().upper()
    return upper.endswith(("-USD", "-EUR", "-GBP", "-USDT", "-USDC", "-BTC", "-ETH"))


def get_annualization_factor(interval: str = "1d", ticker: str = "") -> float:
    """Returns bars-per-year scaling factor appropriate for asset class and timeframe."""
    table = INTERVAL_BARS_PER_YEAR_CRYPTO if is_crypto_ticker(ticker) else INTERVAL_BARS_PER_YEAR_EQUITY
    return table.get(interval.strip().lower(), 252.0)


# Indicator Configuration
INDICATOR_PARAMS = {
    "ema_fast": 7,
    "ema_slow": 21,
    "ema_trend": 200,
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bollinger_window": 20,
    "bollinger_std": 2,
}

# Feature Schema Versions
FEATURE_SCHEMA_V1 = "v1_raw"
FEATURE_SCHEMA_V2 = "v2_stationary"
FEATURE_SCHEMA_V3 = "v3_regime"
FEATURE_SCHEMA_V4 = "v4_context"
FEATURE_SCHEMA_VERSION = FEATURE_SCHEMA_V2

# Legacy v1 feature set (21 features — preserved for backward compatibility with older checkpoints)
FEATURE_COLS: List[str] = [
    # Trend
    "EMA7", "EMA21", "EMA50", "EMA200",
    # Momentum
    "MACD_line", "MACD_signal", "MACD_diff", "RSI",
    # Volume
    "OBV",
    # Volatility
    "BBH", "BBL", "BB_width", "RealizedVol", "ATR_norm",
    # Return
    "Return", "LogReturn",
    # Regime
    "DistEMA200",
    # Seasonality (cyclical sine/cosine encoding)
    "DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos",
]

# Scale-invariant v2 feature set (20 features — generalizes across tickers & price regimes)
STATIONARY_FEATURE_COLS: List[str] = [
    # Relative Trend Ratios
    "EMA7_21_ratio", "EMA21_50_ratio", "EMA50_200_ratio", "DistEMA200",
    # Price-Normalized Momentum
    "MACD_line_norm", "MACD_signal_norm", "MACD_diff_norm", "RSI",
    # Relative Volume Flow (20-bar rolling z-score; 0 on zero-volume CFDs)
    "OBV_zscore",
    # Volatility
    "BBH", "BBL", "BB_width", "RealizedVol", "ATR_norm",
    # Returns
    "Return", "LogReturn",
    # Seasonality
    "DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos",
]

# Regime-aware orthogonal v3 feature set (28 features — adds ADX, DI, vol-of-vol, volume ratio, candle structure, variance ratio)
REGIME_FEATURE_COLS: List[str] = list(STATIONARY_FEATURE_COLS) + [
    # Trend Strength & Direction
    "ADX", "ADX_diff", "DI_diff",
    # Regime & Volatility Shift
    "Vol_of_Vol", "Variance_Ratio_20",
    # Relative Volume & Price Action Structure
    "Vol_Ratio_20", "Candle_Body_Ratio", "Wick_Imbalance",
]

# Context-aware v4 feature set (35 features — adds causal shock/anomaly & news alignment context)
CONTEXT_FEATURE_COLS: List[str] = list(REGIME_FEATURE_COLS) + [
    "Return_ZScore_20",
    "Volume_Shock_ZScore_20",
    "Gap_Shock",
    "Event_Shock_Score",
    "Days_Since_Shock",
    "News_Sentiment_Score",
    "News_Coverage_Count",
]


def get_feature_cols(schema: str = FEATURE_SCHEMA_V1) -> List[str]:
    """Returns the feature column list for the requested schema version."""
    if schema == FEATURE_SCHEMA_V4:
        return list(CONTEXT_FEATURE_COLS)
    if schema == FEATURE_SCHEMA_V3:
        return list(REGIME_FEATURE_COLS)
    if schema == FEATURE_SCHEMA_V2:
        return list(STATIONARY_FEATURE_COLS)
    return list(FEATURE_COLS)

# Model Signal Classes
SIGNAL_LABELS = {
    0: "STRONG SELL",
    1: "SELL",
    2: "NEUTRAL / HOLD",
    3: "BUY",
    4: "STRONG BUY",
}

# Backtesting Defaults
INITIAL_CAPITAL = 10000.0
TRANSACTION_FEE = 0.001  # 0.1% per trade
