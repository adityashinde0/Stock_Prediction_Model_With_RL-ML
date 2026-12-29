"""
Vision & OCR Subsystem for Trading Chart Screenshots
Extracts Ticker Symbol, Timeframe Interval, and Current Price from TradingView UI headers.
Includes an Adaptive Backend to gracefully handle missing EasyOCR/OS-level restrictions
without fabricating fake extracted values.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import DEFAULT_TICKER, DEFAULT_TIMEFRAME, FALLBACK_TICKERS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ChartOCREngine")

MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB safety limit for uploaded/file chart images

_VOL_PREFIXED_RE = re.compile(
    r"\bVOL(?:UME)?\s*[:=]?\s*\d+(?:,\d{3})*(?:\.\d+)?\s*[KMBT]?\b",
    flags=re.IGNORECASE,
)
_VOL_DECIMAL_OR_COMMA_RE = re.compile(
    r"\b(?:\d{1,3}(?:,\d{3})+|\d+\.\d+)\s*[KMBT]\b",
    flags=re.IGNORECASE,
)
_VOL_NON_MONTH_UNIT_RE = re.compile(r"\b\d+\s*[KBT]\b", flags=re.IGNORECASE)

EASYOCR_AVAILABLE = False
try:
    import easyocr

    EASYOCR_AVAILABLE = True
except (ImportError, OSError) as e:
    logger.warning(
        f"EasyOCR/PyTorch could not be loaded ({e}). OCR fallback mode will be used."
    )

# Common TradingView UI / exchange / toolbar words that must not be parsed as tickers
_IGNORE_WORDS = {
    "BITSTAMP", "BINANCE", "FXCM", "COINBASE", "KRAKEN", "BYBIT", "OKX", "OANDA",
    "NASDAQ", "NYSE", "ARCA", "BATS", "TVC", "CBOE", "AMEX", "FOREX", "CRYPTO",
    "VOL", "VOLUME", "BUY", "SELL", "USD", "USDT", "USDC", "EUR", "GBP", "JPY",
    "CHG", "OPEN", "HIGH", "LOW", "CLOSE", "ALERT", "REPLAY", "SAVE", "TRADE",
    "PUBLISH", "INDICATORS", "INDICATOR", "WATCHLIST", "SYMBOL", "LAST", "DATE",
    "TIME", "UTC", "ADJ", "LOG", "AUTO", "CFDS", "CFD", "CORP", "INC", "LTD",
    "WTI", "CRUDE", "OIL", "INDEX", "INDICES", "STOCKS", "FUTURES", "EMA", "SMA",
    "RSI", "MACD", "BOLL", "ATR", "OBV", "AVG", "STD", "SPX", "NDQ", "DJI", "VIX",
    "DXY", "MIN", "MAX", "NEWS", "KEY", "STATS", "MARKET", "APPLE", "NVIDIA",
    "TESLA", "INTERNATIONAL", "BUSINESS", "MACHINES", "CORPORATION", "ON", "THE",
    "AND", "FOR", "WITH", "FROM", "US", "OZ", "PER", "DAY", "WEEK", "MONTH",
    "YEAR", "YTD", "ALL", "EDT", "EST", "PST", "GMT",
    "NSE", "BSE", "LSE", "TSE", "XETR", "HKEX", "TSX", "ASX",
}

_EXCHANGE_PREFIX_TO_SUFFIX: Dict[str, str] = {
    "NSE": ".NS",
    "BSE": ".BO",
    "LSE": ".L",
    "TSE": ".T",
    "XETR": ".DE",
    "HKEX": ".HK",
    "TSX": ".TO",
    "ASX": ".AX",
}

_INTL_SUFFIX_RE = re.compile(
    r"\b([A-Z0-9]{1,12}\.(?:NS|BO|L|T|DE|PA|HK|TO|AX|SS|SZ|SW|KS|SI))\b"
)
_EXCHANGE_PREFIX_RE = re.compile(
    r"\b(NSE|BSE|LSE|TSE|XETR|HKEX|TSX|ASX)\s*:\s*([A-Z0-9]{1,12})\b"
)


class ChartOCREngine:
    """
    OCR Engine optimized for reading financial chart screenshots (TradingView, MetaTrader).
    Extracts Ticker, Interval, and Price information with honest fallback behavior.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: bool = True,
        auto_init: bool = True,
        model_storage_directory: Optional[str] = None,
        download_enabled: bool = True,
    ):
        self.languages = list(languages) if languages is not None else ["en"]
        self.gpu = gpu
        self.model_storage_directory = model_storage_directory
        self.download_enabled = download_enabled
        self.use_easyocr = EASYOCR_AVAILABLE
        self.reader = None
        self._initialized = False

        # Common Ticker Normalization to yfinance format (keys without '/' or '-')
        self.ticker_map = {
            "BTCUSD": "BTC-USD",
            "BTCUSDT": "BTC-USD",
            "ETHUSD": "ETH-USD",
            "ETHUSDT": "ETH-USD",
            "SOLUSD": "SOL-USD",
            "SOLUSDT": "SOL-USD",
            "EURUSD": "EURUSD=X",
            "GBPUSD": "GBPUSD=X",
            "USDJPY": "JPY=X",
            "XAUUSD": "GC=F",
            "GOLD": "GC=F",
            "USOIL": "CL=F",
            "WTICOUSD": "CL=F",
        }

        # Timeframe mapping (uppercase keys for non-ambiguous intervals)
        self.timeframe_map = {
            "1M": "1mo",   # Monthly on TradingView (lowercase '1m' handled separately)
            "5M": "5m",
            "15M": "15m",
            "30M": "30m",
            "1H": "1h",
            "4H": "1h",    # yfinance closest hourly equivalent
            "1D": "1d",
            "1W": "1wk",
            "1MO": "1mo",
            "D": "1d",
            "W": "1wk",
        }

        if auto_init and self.use_easyocr:
            self._init_reader()

    def _init_reader(self) -> None:
        """Initializes EasyOCR lazily or at construction, falling back GPU -> CPU -> disabled."""
        if self._initialized:
            return
        self._initialized = True

        if not EASYOCR_AVAILABLE:
            self.use_easyocr = False
            return

        logger.info(f"Initializing EasyOCR Reader (GPU Enabled: {self.gpu})...")
        reader_kwargs: Dict[str, Any] = {"gpu": self.gpu}
        if self.model_storage_directory is not None:
            reader_kwargs["model_storage_directory"] = str(self.model_storage_directory)
        if not self.download_enabled:
            reader_kwargs["download_enabled"] = False

        try:
            self.reader = easyocr.Reader(self.languages, **reader_kwargs)
            self.use_easyocr = True
        except Exception as e:
            if self.gpu:
                logger.warning(f"GPU EasyOCR failed ({e}). Falling back to EasyOCR CPU.")
                try:
                    cpu_kwargs = dict(reader_kwargs, gpu=False)
                    self.reader = easyocr.Reader(self.languages, **cpu_kwargs)
                    self.use_easyocr = True
                except Exception as cpu_e:
                    logger.warning(
                        f"EasyOCR CPU initialization failed: {cpu_e}. OCR fallback active."
                    )
                    self.use_easyocr = False
                    self.reader = None
            else:
                logger.warning(
                    f"EasyOCR CPU initialization failed: {e}. OCR fallback active."
                )
                self.use_easyocr = False
                self.reader = None

    @staticmethod
    def _normalize_image_uint8(img: np.ndarray) -> np.ndarray:
        """Normalizes float ([0..1] or [0..255]) and uint16/non-uint8 arrays to uint8."""
        if img.dtype == np.uint8:
            return img
        if np.issubdtype(img.dtype, np.floating):
            finite = np.nan_to_num(img, nan=0.0, posinf=255.0, neginf=0.0)
            if finite.size > 0 and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
                return np.clip(np.rint(finite * 255.0), 0.0, 255.0).astype(np.uint8)
            return np.clip(np.rint(finite), 0.0, 255.0).astype(np.uint8)
        if img.dtype == np.uint16:
            return (img >> 8).astype(np.uint8)
        if img.dtype == np.bool_:
            return img.astype(np.uint8) * 255
        return np.clip(img, 0, 255).astype(np.uint8)

    def preprocess_image(
        self,
        image_input: Union[str, Path, bytes, bytearray, np.ndarray],
        input_is_rgb: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads image and crops the top-left header region where TradingView metadata resides,
        deliberately excluding the right-hand Watchlist sidebar (SPX/NDQ/DJI/VIX/DXY).
        """
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Could not load image at path: {path}")
            file_size = path.stat().st_size
            if file_size == 0:
                raise ValueError(f"Image file is empty (0 bytes): {path}")
            if file_size > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image file exceeds MAX_IMAGE_BYTES ({file_size} > {MAX_IMAGE_BYTES}): {path}"
                )
            raw = path.read_bytes()
            if len(raw) == 0:
                raise ValueError(f"Image file is empty (0 bytes): {path}")
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image file exceeds MAX_IMAGE_BYTES ({len(raw)} > {MAX_IMAGE_BYTES}): {path}"
                )
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                raise ValueError(f"Could not decode image file: {path}")
        elif isinstance(image_input, (bytes, bytearray)):
            raw_bytes = bytes(image_input)
            if len(raw_bytes) == 0:
                raise ValueError("Image byte payload is empty (0 bytes).")
            if len(raw_bytes) > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image byte payload exceeds MAX_IMAGE_BYTES ({len(raw_bytes)} > {MAX_IMAGE_BYTES})."
                )
            img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                raise ValueError("Could not decode image byte payload.")
        elif isinstance(image_input, np.ndarray):
            img = image_input.copy()
            if img.size == 0 or img.ndim < 2:
                raise ValueError(
                    "Invalid numpy array image: array is empty or has fewer than 2 dimensions."
                )
            img = self._normalize_image_uint8(img)
            if input_is_rgb and img.ndim == 3:
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            raise ValueError(
                "Unsupported image input format. Use file path, bytes, or numpy array."
            )

        height, width = img.shape[:2]

        # Crop top-left chart header (excludes right-side watchlist on desktop TradingView shots)
        crop_h = max(1, int(height * 0.18))
        crop_w = max(1, int(width * 0.72)) if width >= 800 else width
        header_crop = img[0:crop_h, 0:crop_w]

        return img, header_crop

    def parse_ticker(self, text_list: List[str]) -> Tuple[str, float]:
        """
        Extracts and normalizes ticker symbol from OCR text strings using
        word-boundary matching and TradingView stop-word filtering.
        """
        combined_text = " ".join(text_list).upper()

        # 1. Explicit alias / normalized pairs (match both 'XAU/USD', 'XAU-USD', 'XAUUSD', 'GOLD')
        for key, val in self.ticker_map.items():
            pattern = rf"\b{re.escape(key)}\b"
            if re.search(pattern, combined_text):
                return val, 0.95

        # 1b. TradingView international exchange prefixes (e.g. NSE:RELIANCE, TSE:7203, XETR:SAP)
        for exch, sym in _EXCHANGE_PREFIX_RE.findall(combined_text):
            if sym not in _IGNORE_WORDS:
                return f"{sym}{_EXCHANGE_PREFIX_TO_SUFFIX[exch]}", 0.90

        # 1c. Explicit alphanumeric suffixed international symbols (e.g. 7203.T, 0700.HK, RELIANCE.NS)
        intl_matches = _INTL_SUFFIX_RE.findall(combined_text)
        if intl_matches:
            return intl_matches[0], 0.90

        # Normalize slashed/hyphenated pairs for alias lookup (e.g. XAU/USD -> XAUUSD)
        pair_matches = re.findall(r"\b([A-Z]{2,6})\s*[/\-]\s*([A-Z]{2,5})\b", combined_text)
        for base, quote in pair_matches:
            joined = f"{base}{quote}"
            if joined in self.ticker_map:
                return self.ticker_map[joined], 0.95
            if base in _IGNORE_WORDS or quote in _IGNORE_WORDS:
                continue
            return f"{base}-{quote}", 0.80

        # 2. Known fallback tickers using strict word boundaries (avoids ETH in METHOD)
        for ticker in FALLBACK_TICKERS:
            clean_t = (
                ticker.replace("-USD", "")
                .replace("=X", "")
                .replace("=F", "")
                .replace("^", "")
            )
            if clean_t and re.search(rf"\b{re.escape(clean_t)}\b", combined_text):
                return ticker, 0.90

        # 3. Generic stock/crypto symbol candidate (1-5 letters, skipping noise words)
        candidates = re.findall(r"\b[A-Z]{2,5}\b", combined_text)
        valid_matches = [m for m in candidates if m not in _IGNORE_WORDS]
        if valid_matches:
            found_ticker = valid_matches[0]
            if found_ticker in self.ticker_map:
                return self.ticker_map[found_ticker], 0.85
            return found_ticker, 0.75

        logger.warning(f"Ticker detection inconclusive. Defaulting to: {DEFAULT_TICKER}")
        return DEFAULT_TICKER, 0.0

    def parse_timeframe(self, text_list: List[str]) -> Tuple[str, float]:
        """
        Extracts and normalizes chart timeframe/interval.
        Distinguishes lowercase '1m' (1 minute) from uppercase '1M' (1 month)
        when casing is preserved in OCR tokens, while ignoring volume tokens
        such as 'Vol 1M', '51.08M', or '100K'.
        """
        raw_combined = " ".join(text_list)
        cleaned_raw = _VOL_PREFIXED_RE.sub(" ", raw_combined)
        cleaned_raw = _VOL_DECIMAL_OR_COMMA_RE.sub(" ", cleaned_raw)
        cleaned_raw = _VOL_NON_MONTH_UNIT_RE.sub(" ", cleaned_raw)

        # Case-sensitive check for minute vs month ambiguity
        if re.search(r"\b1m\b", cleaned_raw):
            return "1m", 0.90
        if re.search(r"\b1M\b", cleaned_raw):
            return "1mo", 0.90

        combined_upper = cleaned_raw.upper()

        for key, val in self.timeframe_map.items():
            if key == "1M":
                continue
            if re.search(rf"\b{re.escape(key)}\b", combined_upper):
                return val, 0.90

        match = re.search(r"\b(\d{1,2}[MHDW])\b", combined_upper)
        if match:
            tf = match.group(1)
            if tf in self.timeframe_map:
                return self.timeframe_map[tf], 0.85

        return DEFAULT_TIMEFRAME, 0.50

    def parse_price(self, text_list: List[str]) -> Tuple[Optional[float], float]:
        """
        Extracts the asset price from TradingView header OCR tokens.

        Priority:
          1. Attached OHLC Close value (e.g. 'C218.11', 'C:218.11', 'C=218.11', 'C$218.11').
          2. Decimal price candidates after removing dates, times, percentages, and volume values.
          3. Remaining positive numeric candidates (excluding bare years 2000-2035).
        """
        combined_text = " ".join(text_list)

        # 1. Highest confidence: TradingView OHLC Close marker
        close_matches = re.findall(
            r"(?<![A-Za-z])C\s*(?:[:=$]\s*)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)",
            combined_text,
        )
        if close_matches:
            try:
                val = float(close_matches[-1].replace(",", ""))
                if val > 0:
                    return val, 0.95
            except ValueError:
                pass

        # Strip noisy patterns before generic extraction
        cleaned = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", combined_text)  # dates
        cleaned = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", cleaned)             # timestamps
        cleaned = re.sub(r"[+\-]?\d+(?:\.\d+)?%", " ", cleaned)                     # percentages
        # Remove volume values with magnitude suffixes (e.g. 51.08M, 100K, 1.2B)
        cleaned = re.sub(r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*[KMBT]\b", " ", cleaned, flags=re.I)
        # Remove integer/decimal immediately following 'Vol' / 'Volume'
        cleaned = re.sub(
            r"\bVOL(?:UME)?\s*[:=]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\b",
            " ",
            cleaned,
            flags=re.I,
        )
        # Detach glued O/H/L/C prefixes so numbers can be matched
        cleaned = re.sub(r"(?:^|\s)[OHLC](?=\d)", " ", cleaned)

        # 2. Prefer decimal prices (far less likely to be years, bar counts, or volume integers)
        decimal_matches = re.findall(
            r"\b\d{1,3}(?:,\d{3})+\.\d+\b|\b\d+\.\d+\b", cleaned
        )
        decimal_prices: List[float] = []
        for p in decimal_matches:
            try:
                val = float(p.replace(",", ""))
                if val > 0:
                    decimal_prices.append(val)
            except ValueError:
                continue
        if decimal_prices:
            # First decimal price in the left-cropped header avoids watchlist/spread outliers
            return decimal_prices[0], 0.80

        # 3. Fallback to integer prices (filtering out likely calendar years)
        int_matches = re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", cleaned)
        int_prices: List[float] = []
        for p in int_matches:
            try:
                val = float(p.replace(",", ""))
                if val <= 0 or (2000 <= val <= 2035 and "," not in p):
                    continue
                int_prices.append(val)
            except ValueError:
                continue
        if int_prices:
            return int_prices[0], 0.60

        return None, 0.0

    def _fallback_extract(self, header_crop: np.ndarray) -> List[str]:
        """
        Honest fallback when EasyOCR is unavailable or blocked.
        Returns an empty token list rather than fabricating fake ticker/price values.
        """
        _ = header_crop
        logger.warning(
            "EasyOCR unavailable — returning empty tokens; please use Manual Overrides."
        )
        return []

    def extract_metadata(
        self,
        image_input: Union[str, Path, np.ndarray],
        input_is_rgb: bool = False,
    ) -> Dict[str, Any]:
        """
        Main pipeline: loads image, crops top-left header, runs OCR, and parses metadata.
        """
        _, header_crop = self.preprocess_image(image_input, input_is_rgb=input_is_rgb)

        if not self._initialized and self.use_easyocr:
            self._init_reader()

        fallback_used = False
        if self.use_easyocr and self.reader is not None:
            try:
                results = self.reader.readtext(header_crop)
                extracted_strings = [res[1] for res in results]
            except Exception as exc:
                logger.warning(
                    f"EasyOCR readtext failed ({exc}); falling back to empty tokens."
                )
                extracted_strings = self._fallback_extract(header_crop)
                fallback_used = True
        else:
            extracted_strings = self._fallback_extract(header_crop)
            fallback_used = True

        logger.info(f"OCR Raw Strings Detected: {extracted_strings}")

        if not extracted_strings:
            return {
                "ticker": DEFAULT_TICKER,
                "timeframe": DEFAULT_TIMEFRAME,
                "observed_price": None,
                "confidence_score": 0.0,
                "raw_text": [],
                "fallback_used": fallback_used,
            }

        ticker, ticker_conf = self.parse_ticker(extracted_strings)
        timeframe, tf_conf = self.parse_timeframe(extracted_strings)
        price, price_conf = self.parse_price(extracted_strings)

        overall_confidence = round(
            (ticker_conf * 0.5) + (tf_conf * 0.3) + (price_conf * 0.2), 2
        )

        output = {
            "ticker": ticker,
            "timeframe": timeframe,
            "observed_price": price,
            "confidence_score": overall_confidence,
            "raw_text": extracted_strings,
            "fallback_used": fallback_used,
        }

        logger.info(
            f"Extraction Complete -> Ticker: {ticker} | Timeframe: {timeframe} | "
            f"Price: {price} | Conf: {overall_confidence}"
        )
        return output


# --- Standalone Quick Test Block ---
if __name__ == "__main__":
    engine = ChartOCREngine(gpu=True)

    mock_header = np.ones((100, 600, 3), dtype=np.uint8) * 255
    cv2.putText(
        mock_header,
        "BTCUSD 1D Bitstamp 64491.00",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    res = engine.extract_metadata(mock_header)
    print("\n--- OCR Module Standalone Verification Result ---")
    print(res)
