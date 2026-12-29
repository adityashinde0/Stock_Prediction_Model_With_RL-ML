"""
Free Multi-Source Financial News Engine & Lightweight Lexicon Scorer
Ingests headlines from yfinance, Google News RSS, and Yahoo Finance RSS
with zero paid API keys, exchange-aware / UTC ISO8601 normalization,
future-skew filtering, SHA-256 deduplication, and domain-aware sentiment scoring.
"""

from __future__ import annotations

import email.utils
import hashlib
import logging
import math
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

from src.storage.memory_store import MemoryStore, normalize_utc_iso, utc_now_iso

logger = logging.getLogger("NewsEngine")

_DEFAULT_TIMEOUT = 5.0
_FUTURE_SKEW_TOLERANCE = timedelta(minutes=5)
_USER_AGENT = "Mozilla/5.0 (compatible; StockPred/1.0; +https://github.com/StockPred)"

_INTERNATIONAL_SUFFIXES = (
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

# Bounded thread-safe cache for ticker -> shortName resolution
_SHORT_NAME_CACHE: Dict[str, str] = {}
_SHORT_NAME_LOCK = threading.RLock()
_MAX_SHORT_NAME_CACHE = 256

# Domain-aware financial sentiment lexicon
_FINANCIAL_LEXICON: Dict[str, float] = {
    # Strong bullish
    "surge": 2.6,
    "surges": 2.6,
    "surged": 2.6,
    "surging": 2.6,
    "soar": 2.7,
    "soars": 2.7,
    "soared": 2.7,
    "soaring": 2.7,
    "skyrocket": 2.9,
    "skyrocketed": 2.9,
    "outperform": 2.3,
    "outperforms": 2.3,
    "outperformed": 2.3,
    "upgrade": 2.3,
    "upgrades": 2.3,
    "upgraded": 2.3,
    "beat": 2.2,
    "beats": 2.2,
    "beating": 2.2,
    "breakout": 2.2,
    "bullish": 2.5,
    "rally": 2.2,
    "rallies": 2.2,
    "rallied": 2.2,
    "boom": 2.2,
    "booming": 2.2,
    "blockbuster": 2.4,
    "blowout": 2.5,
    "approval": 2.1,
    "approved": 2.1,
    "buyback": 2.0,
    "accelerate": 1.8,
    "accelerates": 1.8,
    "accelerated": 1.8,
    "record": 1.7,
    "dividend": 1.4,
    # Moderate bullish
    "gain": 1.6,
    "gains": 1.6,
    "gained": 1.6,
    "rise": 1.5,
    "rises": 1.5,
    "rose": 1.5,
    "rising": 1.5,
    "profit": 1.7,
    "profits": 1.7,
    "profitable": 1.8,
    "growth": 1.7,
    "grow": 1.4,
    "growing": 1.5,
    "strong": 1.6,
    "stronger": 1.7,
    "strength": 1.6,
    "positive": 1.5,
    "optimistic": 1.6,
    "optimism": 1.6,
    "recover": 1.5,
    "recovery": 1.6,
    "rebound": 1.7,
    "rebounds": 1.7,
    "rebounded": 1.7,
    "expand": 1.4,
    "expansion": 1.5,
    "upbeat": 1.7,
    "raise": 1.4,
    "raises": 1.5,
    "raised": 1.5,
    "buy": 1.4,
    "overweight": 1.6,
    "accumulate": 1.5,
    "adoption": 1.5,
    "partnership": 1.5,
    "acquisition": 1.2,
    "launch": 1.2,
    "launches": 1.2,
    "innovation": 1.3,
    "tailwind": 1.6,
    "tailwinds": 1.6,
    "exceed": 1.8,
    "exceeds": 1.8,
    "exceeded": 1.8,
    "upside": 1.7,
    "boost": 1.7,
    "boosts": 1.7,
    "boosted": 1.7,
    "improve": 1.4,
    "improves": 1.4,
    "improved": 1.4,
    "win": 1.5,
    "wins": 1.5,
    "won": 1.5,
    "resilient": 1.5,
    "steady": 1.0,
    "momentum": 1.1,
    # Strong bearish
    "crash": -2.8,
    "crashes": -2.8,
    "crashed": -2.8,
    "plunge": -2.7,
    "plunges": -2.7,
    "plunged": -2.7,
    "plunging": -2.7,
    "collapse": -2.8,
    "collapses": -2.8,
    "collapsed": -2.8,
    "bankrupt": -3.0,
    "bankruptcy": -3.0,
    "default": -2.7,
    "defaults": -2.7,
    "defaulted": -2.7,
    "fraud": -3.0,
    "indicted": -2.8,
    "subpoena": -2.4,
    "downgrade": -2.3,
    "downgrades": -2.3,
    "downgraded": -2.3,
    "miss": -2.1,
    "misses": -2.1,
    "missed": -2.1,
    "missing": -1.8,
    "bearish": -2.5,
    "selloff": -2.5,
    "sell-off": -2.5,
    "slump": -2.3,
    "slumps": -2.3,
    "slumped": -2.3,
    "tumble": -2.4,
    "tumbles": -2.4,
    "tumbled": -2.4,
    "plummet": -2.7,
    "plummets": -2.7,
    "plummeted": -2.7,
    "halt": -2.1,
    "halted": -2.1,
    "recall": -2.0,
    "recalls": -2.0,
    "recalled": -2.0,
    "lawsuit": -2.0,
    "fine": -1.9,
    "fined": -2.0,
    "sanction": -2.2,
    "sanctions": -2.2,
    "crisis": -2.4,
    "layoff": -2.0,
    "layoffs": -2.0,
    "slash": -2.1,
    "slashes": -2.1,
    "slashed": -2.1,
    "writedown": -2.3,
    "write-down": -2.3,
    "impairment": -2.2,
    "delist": -2.7,
    "delisted": -2.7,
    "insolvency": -2.9,
    "hack": -2.5,
    "hacked": -2.6,
    "exploit": -2.4,
    "exploited": -2.5,
    # Moderate bearish
    "drop": -1.7,
    "drops": -1.7,
    "dropped": -1.7,
    "fall": -1.6,
    "falls": -1.6,
    "fell": -1.6,
    "falling": -1.6,
    "decline": -1.6,
    "declines": -1.6,
    "declined": -1.6,
    "declining": -1.6,
    "loss": -1.8,
    "losses": -1.8,
    "lose": -1.5,
    "losing": -1.6,
    "weak": -1.6,
    "weaker": -1.7,
    "weakness": -1.7,
    "negative": -1.5,
    "pessimistic": -1.7,
    "warn": -1.7,
    "warns": -1.7,
    "warned": -1.7,
    "warning": -1.8,
    "cut": -1.6,
    "cuts": -1.6,
    "cutting": -1.5,
    "reduce": -1.3,
    "reduces": -1.3,
    "reduced": -1.3,
    "underperform": -2.1,
    "underweight": -1.8,
    "sell": -1.4,
    "headwind": -1.6,
    "headwinds": -1.6,
    "risk": -1.1,
    "risks": -1.1,
    "volatile": -1.2,
    "volatility": -1.0,
    "probe": -1.8,
    "investigation": -1.9,
    "antitrust": -1.9,
    "tariff": -1.6,
    "tariffs": -1.6,
    "inflation": -1.1,
    "recession": -2.1,
    "slowdown": -1.8,
    "shortfall": -1.9,
    "disappoint": -1.8,
    "disappoints": -1.8,
    "disappointed": -1.9,
    "disappointing": -1.9,
    "downside": -1.7,
    "concern": -1.3,
    "concerns": -1.3,
    "pressure": -1.2,
    "debt": -1.0,
    "deficit": -1.2,
    "delay": -1.4,
    "delayed": -1.5,
    "delays": -1.4,
}

_PHRASE_LEXICON: List[Tuple[str, float]] = [
    ("beats expectations", 2.6),
    ("beat expectations", 2.6),
    ("beats estimates", 2.6),
    ("beat estimates", 2.6),
    ("tops estimates", 2.4),
    ("misses estimates", -2.6),
    ("missed estimates", -2.6),
    ("misses expectations", -2.6),
    ("missed expectations", -2.6),
    ("raises guidance", 2.5),
    ("raised guidance", 2.5),
    ("hikes guidance", 2.4),
    ("cuts guidance", -2.5),
    ("cut guidance", -2.5),
    ("lowers guidance", -2.4),
    ("lowered guidance", -2.4),
    ("price target raised", 2.0),
    ("price target cut", -2.0),
    ("profit warning", -2.6),
    ("share buyback", 2.1),
    ("rate cut", 1.5),
    ("rate hike", -1.4),
    ("sec investigation", -2.5),
    ("all-time high", 2.2),
    ("record high", 2.2),
    ("record low", -2.2),
    ("52-week high", 1.9),
    ("52-week low", -1.9),
]

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "without",
        "hardly",
        "barely",
        "scarcely",
        "fail",
        "fails",
        "failed",
        "failing",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "can't",
        "cant",
        "cannot",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
    }
)

_BOOSTERS = frozenset(
    {
        "sharply",
        "strongly",
        "significantly",
        "massively",
        "heavily",
        "dramatically",
        "substantially",
        "very",
        "extremely",
        "huge",
        "major",
        "steep",
        "steeply",
        "unexpectedly",
        "widely",
    }
)

_DAMPENERS = frozenset(
    {
        "slightly",
        "marginally",
        "modestly",
        "somewhat",
        "mildly",
        "partially",
        "little",
        "barely",
    }
)

_CONTRAST_WORDS = frozenset({"but", "however", "despite", "although", "yet"})

_EVENT_TAG_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "EARNINGS": (
        "earnings",
        "eps",
        "revenue",
        "quarterly",
        "q1",
        "q2",
        "q3",
        "q4",
        "guidance",
        "profit",
        "margin",
        "fiscal",
        "results",
        "outlook",
        "forecast",
    ),
    "REGULATORY": (
        "sec",
        "fda",
        "ftc",
        "doj",
        "antitrust",
        "regulator",
        "regulatory",
        "regulation",
        "compliance",
        "lawsuit",
        "sued",
        "fine",
        "fined",
        "penalty",
        "approval",
        "approved",
        "ban",
        "tariff",
        "tariffs",
        "sanction",
        "sanctions",
        "investigation",
        "probe",
        "subpoena",
    ),
    "MACRO": (
        "fed",
        "fomc",
        "ecb",
        "boj",
        "rbi",
        "boe",
        "interest rate",
        "rate hike",
        "rate cut",
        "inflation",
        "cpi",
        "ppi",
        "gdp",
        "payroll",
        "payrolls",
        "unemployment",
        "recession",
        "treasury",
        "yield",
        "central bank",
        "macro",
    ),
    "M&A": (
        "merger",
        "acquire",
        "acquires",
        "acquired",
        "acquisition",
        "buyout",
        "takeover",
        "spin-off",
        "spinoff",
        "stake",
        "joint venture",
        "deal",
    ),
    "CRYPTO_PROTOCOL": (
        "bitcoin",
        "btc",
        "ethereum",
        "eth",
        "solana",
        "crypto",
        "blockchain",
        "halving",
        "staking",
        "defi",
        "mainnet",
        "fork",
        "token",
        "stablecoin",
        "wallet",
        "on-chain",
        "protocol",
    ),
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[.,;!?]")


class FinancialLexiconScorer:
    """
    Zero-dependency domain-aware financial sentiment scorer with negation,
    intensifiers, multi-word financial phrases, and event tag classification.
    Optionally supports ``backend="vader"`` (when ``vaderSentiment`` is installed)
    or lazy ``backend="finbert"`` (when explicitly requested).
    """

    def __init__(self, backend: str = "lexicon") -> None:
        self.backend = str(backend or "lexicon").strip().lower()
        self._vader_analyzer: Any = None
        self._finbert_pipeline: Any = None
        self._init_lock = threading.RLock()

        if self.backend == "vader":
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

                self._vader_analyzer = SentimentIntensityAnalyzer()
                self._vader_analyzer.lexicon.update(_FINANCIAL_LEXICON)
            except ImportError:
                logger.info("vaderSentiment not installed; falling back to built-in financial lexicon.")

    def _get_finbert(self) -> Any:
        with self._init_lock:
            if self._finbert_pipeline is not None:
                return self._finbert_pipeline
            from transformers import pipeline  # type: ignore

            self._finbert_pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                truncation=True,
                max_length=256,
            )
            return self._finbert_pipeline

    @staticmethod
    def extract_event_tags(text: str) -> List[str]:
        lowered = text.lower()
        tokens = set(re.findall(r"[a-z0-9&\-]+", lowered))
        tags: List[str] = []
        for tag, keywords in _EVENT_TAG_KEYWORDS.items():
            for kw in keywords:
                if " " in kw or "-" in kw:
                    if kw in lowered:
                        tags.append(tag)
                        break
                elif kw in tokens:
                    tags.append(tag)
                    break
        return tags

    @staticmethod
    def _label_from_score(score: float) -> str:
        if score >= 0.15:
            return "BULLISH"
        if score <= -0.15:
            return "BEARISH"
        return "NEUTRAL"

    def _score_lexicon(self, text: str) -> float:
        lowered = text.lower()
        raw_val = 0.0
        masked = lowered

        for phrase, weight in _PHRASE_LEXICON:
            if phrase in masked:
                raw_val += weight
                masked = masked.replace(phrase, " ")

        tokens = _TOKEN_PATTERN.findall(masked)
        negate_ttl = 0
        scale_mod = 1.0
        post_contrast_mult = 1.0

        for tok in tokens:
            if tok in (".", ",", ";", "!", "?"):
                negate_ttl = 0
                scale_mod = 1.0
                continue
            if tok in _CONTRAST_WORDS:
                negate_ttl = 0
                scale_mod = 1.0
                post_contrast_mult = 1.2
                continue
            if tok in _NEGATION_WORDS:
                negate_ttl = 3
                continue
            if tok in _BOOSTERS:
                scale_mod = 1.4
                continue
            if tok in _DAMPENERS:
                scale_mod = 0.6
                continue

            if tok in _FINANCIAL_LEXICON:
                w = _FINANCIAL_LEXICON[tok] * scale_mod * post_contrast_mult
                if negate_ttl > 0:
                    w = -0.75 * w
                    negate_ttl = 0
                raw_val += w
                scale_mod = 1.0
            else:
                if negate_ttl > 0:
                    negate_ttl -= 1
                scale_mod = 1.0

        if raw_val == 0.0:
            return 0.0
        normalized = raw_val / math.sqrt(raw_val * raw_val + 15.0)
        return max(-1.0, min(1.0, float(normalized)))

    def score_text(self, title: str, summary: str = "") -> Dict[str, Any]:
        combined = f"{title or ''}. {summary or ''}".strip(" .")
        if not combined:
            return {
                "sentiment_score": 0.0,
                "sentiment_label": "NEUTRAL",
                "event_tags": [],
            }

        event_tags = self.extract_event_tags(combined)

        if self.backend == "finbert":
            try:
                pipe = self._get_finbert()
                res = pipe(combined[:512])[0]
                lbl = str(res.get("label", "")).lower()
                conf = float(res.get("score", 0.0))
                if lbl == "positive":
                    score = conf
                elif lbl == "negative":
                    score = -conf
                else:
                    score = 0.0
                score = max(-1.0, min(1.0, score))
                return {
                    "sentiment_score": score,
                    "sentiment_label": self._label_from_score(score),
                    "event_tags": event_tags,
                }
            except Exception as exc:
                logger.warning(f"FinBERT scoring failed ({exc}); falling back to lexicon.")

        if self.backend == "vader" and self._vader_analyzer is not None:
            vader_scores = self._vader_analyzer.polarity_scores(combined)
            lex_score = self._score_lexicon(combined)
            score = 0.5 * float(vader_scores.get("compound", 0.0)) + 0.5 * lex_score
        else:
            score = self._score_lexicon(combined)

        score = max(-1.0, min(1.0, float(score)))
        return {
            "sentiment_score": score,
            "sentiment_label": self._label_from_score(score),
            "event_tags": event_tags,
        }


def _normalize_title_for_hash(title: str, source_name: str = "") -> str:
    clean = str(title or "").strip()
    if source_name:
        suffix = f" - {source_name.strip()}"
        if clean.lower().endswith(suffix.lower()):
            clean = clean[: -len(suffix)].strip()
    clean = clean.lower()
    clean = re.sub(r"[^\w\s]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def _parse_any_timestamp_utc(raw_ts: Any) -> Optional[datetime]:
    """Parses Unix epoch, RFC 2822, or ISO8601 dates to UTC datetime; returns None on failure."""
    if raw_ts is None or raw_ts == "":
        return None
    try:
        if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
            return datetime.fromtimestamp(float(raw_ts), tz=timezone.utc)
        if isinstance(raw_ts, datetime):
            return (
                raw_ts.replace(tzinfo=timezone.utc)
                if raw_ts.tzinfo is None
                else raw_ts.astimezone(timezone.utc)
            )
        if isinstance(raw_ts, str):
            text = raw_ts.strip()
            if not text:
                return None
            if text.isdigit():
                return datetime.fromtimestamp(float(text), tz=timezone.utc)
            # Try ISO8601 first
            try:
                iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
                dt = datetime.fromisoformat(iso)
                return (
                    dt.replace(tzinfo=timezone.utc)
                    if dt.tzinfo is None
                    else dt.astimezone(timezone.utc)
                )
            except ValueError:
                pass
            # Try RFC 2822 (RSS pubDate)
            dt_rfc = email.utils.parsedate_to_datetime(text)
            if dt_rfc is not None:
                return (
                    dt_rfc.replace(tzinfo=timezone.utc)
                    if dt_rfc.tzinfo is None
                    else dt_rfc.astimezone(timezone.utc)
                )
    except Exception:
        return None
    return None


class NewsEngine:
    """
    Free multi-source financial news engine combining:
      1. ``yfinance.Ticker(ticker).news`` (legacy flat & nested ``content`` schemas)
      2. Google News RSS (with cached international/numeric ``shortName`` query resolution)
      3. Yahoo Finance Headline RSS
    """

    def __init__(
        self,
        store: Optional[MemoryStore] = None,
        backend: str = "lexicon",
        timeout: float = _DEFAULT_TIMEOUT,
        scorer: Optional[FinancialLexiconScorer] = None,
    ) -> None:
        self.store = store
        self.timeout = float(timeout)
        self.scorer = scorer if scorer is not None else FinancialLexiconScorer(backend=backend)

    @staticmethod
    def clear_short_name_cache() -> None:
        with _SHORT_NAME_LOCK:
            _SHORT_NAME_CACHE.clear()

    @staticmethod
    def _resolve_google_query(ticker: str) -> str:
        clean = str(ticker).strip().upper()
        stem = clean.split(".")[0].split("-")[0]
        needs_resolution = clean.endswith(_INTERNATIONAL_SUFFIXES) or stem.isdigit()

        if not needs_resolution:
            if "-" in clean:
                return f"{stem} crypto"
            return f"{clean} stock"

        with _SHORT_NAME_LOCK:
            if clean in _SHORT_NAME_CACHE:
                cached = _SHORT_NAME_CACHE[clean]
                return f"{cached} stock" if cached else f"{stem} stock"

        short_name = ""
        try:
            info = yf.Ticker(clean).info or {}
            if isinstance(info, dict):
                short_name = str(info.get("shortName") or info.get("longName") or "").strip()
        except Exception:
            short_name = ""

        with _SHORT_NAME_LOCK:
            if len(_SHORT_NAME_CACHE) >= _MAX_SHORT_NAME_CACHE:
                _SHORT_NAME_CACHE.pop(next(iter(_SHORT_NAME_CACHE)))
            _SHORT_NAME_CACHE[clean] = short_name

        if short_name:
            return f"{short_name} stock"
        return f"{stem} stock"

    def _fetch_yfinance_news(self, ticker: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        items: List[Dict[str, Any]] = []
        try:
            raw_news = yf.Ticker(ticker).news
            if not raw_news:
                return items, None
            if not isinstance(raw_news, list):
                return items, "yfinance returned non-list news payload"

            for entry in raw_news:
                if not isinstance(entry, dict):
                    continue
                content = entry.get("content")
                if isinstance(content, dict):
                    title = str(content.get("title") or "").strip()
                    summary = str(content.get("summary") or content.get("description") or "").strip()
                    pub_raw = content.get("pubDate") or content.get("displayTime")
                    provider = content.get("provider")
                    source = (
                        str(provider.get("displayName") or "").strip()
                        if isinstance(provider, dict)
                        else "Yahoo Finance"
                    )
                    canon = content.get("canonicalUrl")
                    click = content.get("clickThroughUrl")
                    url = ""
                    if isinstance(canon, dict) and canon.get("url"):
                        url = str(canon["url"]).strip()
                    elif isinstance(click, dict) and click.get("url"):
                        url = str(click["url"]).strip()
                else:
                    title = str(entry.get("title") or "").strip()
                    summary = str(entry.get("summary") or "").strip()
                    pub_raw = (
                        entry.get("providerPublishTime")
                        or entry.get("pubDate")
                        or entry.get("published_at")
                    )
                    source = str(entry.get("publisher") or entry.get("source") or "Yahoo Finance").strip()
                    url = str(entry.get("link") or entry.get("url") or "").strip()

                if not title:
                    continue
                pub_dt = _parse_any_timestamp_utc(pub_raw)
                if pub_dt is None:
                    continue
                items.append(
                    {
                        "title": title,
                        "summary": summary,
                        "source": source or "Yahoo Finance",
                        "url": url,
                        "published_dt": pub_dt,
                        "feed": "yfinance",
                    }
                )
            return items, None
        except Exception as exc:
            return [], f"yfinance_error: {exc}"

    def _fetch_rss_feed(
        self, url: str, feed_name: str, default_source: str
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        items: List[Dict[str, Any]] = []
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read()
        except Exception as exc:
            return [], f"{feed_name}_http_error: {exc}"

        try:
            root = ET.fromstring(raw_bytes)
        except ET.ParseError as exc:
            return [], f"{feed_name}_xml_error: {exc}"

        channel = root.find("channel")
        xml_items = channel.findall("item") if channel is not None else root.findall(".//item")

        for node in xml_items:
            title_el = node.find("title")
            title = str(title_el.text or "").strip() if title_el is not None else ""
            if not title:
                continue

            link_el = node.find("link")
            link = str(link_el.text or "").strip() if link_el is not None else ""

            pub_el = node.find("pubDate")
            pub_raw = str(pub_el.text or "").strip() if pub_el is not None else ""
            pub_dt = _parse_any_timestamp_utc(pub_raw)
            if pub_dt is None:
                continue

            src_el = node.find("source")
            source = (
                str(src_el.text or "").strip()
                if src_el is not None and src_el.text
                else default_source
            )
            desc_el = node.find("description")
            summary = str(desc_el.text or "").strip() if desc_el is not None else ""
            # Strip simple HTML tags from RSS descriptions
            if "<" in summary:
                summary = re.sub(r"<[^>]+>", " ", summary)
                summary = re.sub(r"\s+", " ", summary).strip()

            items.append(
                {
                    "title": title,
                    "summary": summary,
                    "source": source,
                    "url": link,
                    "published_dt": pub_dt,
                    "feed": feed_name,
                }
            )
        return items, None

    def fetch_and_score(
        self,
        ticker: str,
        max_items: int = 20,
        as_of: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Fetches headlines across yfinance, Google News RSS, and Yahoo Finance RSS,
        filters malformed/future-skewed timestamps, deduplicates, scores sentiment,
        optionally persists to ``MemoryStore``, and returns time-decayed context.
        """
        clean_ticker = str(ticker or "").strip().upper()
        if not clean_ticker or any(ch.isspace() for ch in clean_ticker):
            empty_df = pd.DataFrame(
                {
                    "published_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "sentiment_score": pd.Series(dtype="float64"),
                }
            )
            return {
                "ticker": clean_ticker,
                "articles": [],
                "news_df": empty_df,
                "sentiment_score": 0.0,
                "sentiment_label": "NEUTRAL",
                "coverage_count": 0,
                "sources_used": [],
                "errors": ["invalid_ticker"],
            }

        now_utc = datetime.now(timezone.utc)
        max_allowed_dt = now_utc + _FUTURE_SKEW_TOLERANCE
        as_of_iso = normalize_utc_iso(as_of) if as_of is not None else None
        as_of_dt = (
            datetime.fromisoformat(as_of_iso.replace("Z", "+00:00"))
            if as_of_iso is not None
            else now_utc
        )

        raw_items: List[Dict[str, Any]] = []
        sources_used: List[str] = []
        errors: List[str] = []

        # Source 1: yfinance
        yf_items, yf_err = self._fetch_yfinance_news(clean_ticker)
        if yf_err:
            errors.append(yf_err)
        if yf_items:
            sources_used.append("yfinance")
            raw_items.extend(yf_items)

        # Source 2: Google News RSS
        google_query = urllib.parse.quote_plus(self._resolve_google_query(clean_ticker))
        google_url = (
            f"https://news.google.com/rss/search?q={google_query}&hl=en-US&gl=US&ceid=US:en"
        )
        g_items, g_err = self._fetch_rss_feed(google_url, "google_news_rss", "Google News")
        if g_err:
            errors.append(g_err)
        if g_items:
            sources_used.append("google_news_rss")
            raw_items.extend(g_items)

        # Source 3: Yahoo Finance Headline RSS
        yahoo_url = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline"
            f"?s={urllib.parse.quote(clean_ticker)}&region=US&lang=en-US"
        )
        y_items, y_err = self._fetch_rss_feed(yahoo_url, "yahoo_rss", "Yahoo Finance RSS")
        if y_err:
            errors.append(y_err)
        if y_items:
            sources_used.append("yahoo_rss")
            raw_items.extend(y_items)

        # Filter future-skewed timestamps, deduplicate, and score
        seen_title_hashes = set()
        seen_urls = set()
        scored_articles: List[Dict[str, Any]] = []
        fetched_at_iso = utc_now_iso()

        for item in raw_items:
            pub_dt: datetime = item["published_dt"]
            if pub_dt > max_allowed_dt:
                continue

            norm_title = _normalize_title_for_hash(item["title"], item.get("source", ""))
            if not norm_title:
                continue
            title_hash = hashlib.sha256(norm_title.encode("utf-8")).hexdigest()
            norm_url = str(item.get("url") or "").strip()

            if title_hash in seen_title_hashes:
                continue
            if norm_url and norm_url in seen_urls:
                continue

            seen_title_hashes.add(title_hash)
            if norm_url:
                seen_urls.add(norm_url)

            scored = self.scorer.score_text(item["title"], item.get("summary", ""))
            article_id = hashlib.sha256(
                f"{clean_ticker}|{title_hash}".encode("utf-8")
            ).hexdigest()

            scored_articles.append(
                {
                    "article_id": article_id,
                    "ticker": clean_ticker,
                    "title": item["title"],
                    "source": item.get("source") or item.get("feed") or "unknown",
                    "url": norm_url,
                    "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "fetched_at": fetched_at_iso,
                    "sentiment_score": scored["sentiment_score"],
                    "sentiment_label": scored["sentiment_label"],
                    "event_tags": scored["event_tags"],
                }
            )

        # Sort newest first
        scored_articles.sort(key=lambda a: a["published_at"], reverse=True)

        # Persist valid articles to SQLite if store provided
        if self.store is not None and scored_articles:
            self.store.upsert_news_articles(scored_articles)

        safe_max = max(1, int(max_items))
        if self.store is not None:
            query_as_of = as_of_iso or fetched_at_iso
            ctx = self.store.get_news_context_as_of(
                clean_ticker, as_of=query_as_of, window_days=7
            )
            articles_out = ctx["articles"][:safe_max]
            news_df = ctx["news_df"].iloc[:safe_max].copy()
            if len(ctx["articles"]) > safe_max:
                ref_dt = datetime.fromisoformat(query_as_of.replace("Z", "+00:00"))
                w_sum = 0.0
                w_tot = 0.0
                for art in articles_out:
                    pub_dt = datetime.fromisoformat(
                        art["published_at"].replace("Z", "+00:00")
                    )
                    age_h = max(0.0, (ref_dt - pub_dt).total_seconds() / 3600.0)
                    w = math.exp(-age_h / 48.0)
                    w_sum += w * float(art["sentiment_score"])
                    w_tot += w
                s_score = max(-1.0, min(1.0, w_sum / w_tot)) if w_tot > 0.0 else 0.0
                s_label = FinancialLexiconScorer._label_from_score(s_score)
            else:
                s_score = ctx["sentiment_score"]
                s_label = ctx["sentiment_label"]
            return {
                "ticker": clean_ticker,
                "articles": articles_out,
                "news_df": news_df,
                "sentiment_score": s_score,
                "sentiment_label": s_label,
                "coverage_count": len(articles_out),
                "sources_used": sources_used,
                "errors": errors,
            }

        if as_of_iso is not None:
            filtered = [a for a in scored_articles if a["published_at"] <= as_of_iso]
        else:
            filtered = scored_articles

        articles_out = filtered[:safe_max]
        weighted_sum = 0.0
        weight_total = 0.0
        for art in articles_out:
            pub_dt = datetime.fromisoformat(art["published_at"].replace("Z", "+00:00"))
            age_hours = max(0.0, (as_of_dt - pub_dt).total_seconds() / 3600.0)
            w = math.exp(-age_hours / 48.0)
            art["decay_weight"] = w
            weighted_sum += w * float(art["sentiment_score"])
            weight_total += w

        sentiment_score = (
            max(-1.0, min(1.0, weighted_sum / weight_total)) if weight_total > 0.0 else 0.0
        )
        sentiment_label = FinancialLexiconScorer._label_from_score(sentiment_score)

        if articles_out:
            news_df = pd.DataFrame(
                {
                    "published_at": pd.to_datetime(
                        [a["published_at"] for a in articles_out], utc=True
                    ),
                    "sentiment_score": [float(a["sentiment_score"]) for a in articles_out],
                }
            )
        else:
            news_df = pd.DataFrame(
                {
                    "published_at": pd.Series(dtype="datetime64[ns, UTC]"),
                    "sentiment_score": pd.Series(dtype="float64"),
                }
            )

        return {
            "ticker": clean_ticker,
            "articles": articles_out,
            "news_df": news_df,
            "sentiment_score": float(sentiment_score),
            "sentiment_label": sentiment_label,
            "coverage_count": len(articles_out),
            "sources_used": sources_used,
            "errors": errors,
        }
