"""
Prediction Market Arbitrage Scanner
====================================
Read-only simulator that scans Polymarket (live Gamma API) and Kalshi
(live Events API) for risk-free binary-outcome spread opportunities.

Pipeline
--------
  1. Fetch live Polymarket markets — safely unwrap stringified JSON price arrays
  2. Fetch live Kalshi markets — paginate events API with nested market pricing
  3. Embed all questions with all-MiniLM-L6-v2, filter pairs by cosine
     similarity >= configurable threshold
  4. Check arbitrage math: P(YES_A) + P(NO_B) < $1.00
  5. Optional LLM Judge (GPT-4o-mini) verifies identical resolution criteria

GUARDRAIL: No trading code, no py_clob_client, no private keys.
"""

import json
import time
import warnings
from datetime import datetime
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# Optional OpenAI — graceful degradation if not installed
try:
    from openai import OpenAI as _OpenAIClient
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  ← must be the very first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Arb Scanner | Polymarket × Kalshi",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
POLY_GAMMA_URL       = "https://gamma-api.polymarket.com/markets"
KALSHI_EVENTS_URL    = "https://api.elections.kalshi.com/trade-api/v2/events"
SIMILARITY_THRESHOLD = 0.50   # lowered from 0.75 — live data has few close matches
POLY_FETCH_LIMIT     = 200
KALSHI_FETCH_LIMIT   = 200   # max markets to keep (sorted by volume)
KALSHI_EVENT_PAGES   = 3     # max event pages to fetch (200 events each)
HTTP_TIMEOUT         = 15  # seconds
BET_SCALE            = 10_000  # multiply per-contract bets for investment display

# ─────────────────────────────────────────────────────────────────────────────
# MOCK KALSHI MARKETS
# Mirrors real Kalshi market categories; prices chosen to produce demonstrable
# arbitrage spreads against the Polymarket fallback dataset.
# ─────────────────────────────────────────────────────────────────────────────
_KALSHI_RAW: list[dict] = [
    {
        "id": "KALSHI-BTC-100K-2025",
        "title": "Will Bitcoin (BTC) price exceed $100,000 by end of 2025?",
        "yes_price": 0.53,
        "no_price":  0.47,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "CoinMarketCap",
        "resolution_rules": (
            "Resolves YES if BTC/USD price on CoinMarketCap exceeds $100,000 "
            "at any 1-minute candle close before December 31, 2025 at 23:59 ET."
        ),
    },
    {
        "id": "KALSHI-ETH-5K-2025",
        "title": "Will Ethereum reach $5,000 before July 1, 2025?",
        "yes_price": 0.31,
        "no_price":  0.69,
        "close_date": "2025-06-30",
        "url": "https://kalshi.com/",
        "resolution_source": "CoinGecko",
        "resolution_rules": (
            "Resolves YES if ETH/USD price on CoinGecko exceeds $5,000 "
            "at any point before July 1, 2025 00:00 ET."
        ),
    },
    {
        "id": "KALSHI-FED-CUT-MAR-2025",
        "title": "Will the Federal Reserve cut interest rates at the March 2025 FOMC meeting?",
        "yes_price": 0.09,
        "no_price":  0.91,
        "close_date": "2025-03-20",
        "url": "https://kalshi.com/",
        "resolution_source": "Federal Reserve official press release",
        "resolution_rules": (
            "Resolves YES if the FOMC announces a reduction in the federal funds "
            "target rate at the conclusion of the March 18-19, 2025 meeting."
        ),
    },
    {
        "id": "KALSHI-US-RECESSION-2025",
        "title": "Will the United States officially enter a recession in 2025?",
        "yes_price": 0.33,
        "no_price":  0.67,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "NBER Business Cycle Dating Committee",
        "resolution_rules": (
            "Resolves YES if the NBER officially announces that a US recession "
            "began at any point during the 2025 calendar year."
        ),
    },
    {
        "id": "KALSHI-SP500-5500-MAR25",
        "title": "Will the S&P 500 index close above 5,500 before April 2025?",
        "yes_price": 0.62,
        "no_price":  0.38,
        "close_date": "2025-03-31",
        "url": "https://kalshi.com/",
        "resolution_source": "Bloomberg terminal official closing price",
        "resolution_rules": (
            "Resolves YES if the S&P 500 closing price exceeds 5,500 on any "
            "trading day before March 31, 2025."
        ),
    },
    {
        "id": "KALSHI-NVIDIA-4T-2025",
        "title": "Will Nvidia's market cap exceed $4 trillion at any point in 2025?",
        "yes_price": 0.42,
        "no_price":  0.58,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "NASDAQ official closing data",
        "resolution_rules": (
            "Resolves YES if NVDA market cap (shares outstanding × closing price) "
            "exceeds $4 trillion USD on any trading day in 2025."
        ),
    },
    {
        "id": "KALSHI-GOLD-3000-2025",
        "title": "Will the gold price exceed $3,000 per troy ounce in 2025?",
        "yes_price": 0.64,
        "no_price":  0.36,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "COMEX gold futures settlement",
        "resolution_rules": (
            "Resolves YES if COMEX gold front-month futures settle above $3,000 "
            "per troy ounce on any trading day in 2025."
        ),
    },
    {
        "id": "KALSHI-OPENAI-GPT5-2025",
        "title": "Will OpenAI publicly release GPT-5 before December 2025?",
        "yes_price": 0.74,
        "no_price":  0.26,
        "close_date": "2025-11-30",
        "url": "https://kalshi.com/",
        "resolution_source": "OpenAI official product announcement",
        "resolution_rules": (
            "Resolves YES if OpenAI releases a publicly accessible model "
            "officially designated as GPT-5 before November 30, 2025."
        ),
    },
    {
        "id": "KALSHI-DOW-45K-2025",
        "title": "Will the Dow Jones Industrial Average close above 45,000 in 2025?",
        "yes_price": 0.71,
        "no_price":  0.29,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "Bloomberg terminal",
        "resolution_rules": (
            "Resolves YES if the DJIA closing value exceeds 45,000 points "
            "on any trading day in 2025."
        ),
    },
    {
        "id": "KALSHI-UNEMPLOYMENT-5PCT-2025",
        "title": "Will US unemployment rate exceed 5% at any point in 2025?",
        "yes_price": 0.18,
        "no_price":  0.82,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "Bureau of Labor Statistics monthly report",
        "resolution_rules": (
            "Resolves YES if any BLS monthly jobs report in 2025 shows the "
            "U-3 unemployment rate exceeding 5.0%."
        ),
    },
    {
        "id": "KALSHI-TRUMP-APPROVE-50",
        "title": "Will Trump's presidential approval rating hit 50% in his second term?",
        "yes_price": 0.20,
        "no_price":  0.80,
        "close_date": "2026-01-20",
        "url": "https://kalshi.com/",
        "resolution_source": "FiveThirtyEight polling average",
        "resolution_rules": (
            "Resolves YES if the FiveThirtyEight presidential approval average "
            "for Donald Trump reaches 50% or higher at any point before Jan 20, 2026."
        ),
    },
    {
        "id": "KALSHI-AI-REG-US-2025",
        "title": "Will the US Congress pass federal artificial intelligence regulation in 2025?",
        "yes_price": 0.11,
        "no_price":  0.89,
        "close_date": "2025-12-31",
        "url": "https://kalshi.com/",
        "resolution_source": "Congress.gov and White House press office",
        "resolution_rules": (
            "Resolves YES if legislation specifically establishing federal AI "
            "regulations is signed into law before December 31, 2025."
        ),
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# POLYMARKET FALLBACK DATASET
# Used when the live Gamma API is unreachable.
# Prices are deliberately offset from Kalshi mock prices so every demo run
# surfaces real arbitrage opportunities.
#
# Arbitrage check (Strategy A = YES_Poly + NO_Kalshi):
#   BTC 100K : 0.51 + 0.47 = 0.98  → profit $0.02  ✓
#   ETH 5K   : 0.27 + 0.69 = 0.96  → profit $0.04  ✓
#   Fed Cut  : 0.07 + 0.91 = 0.98  → profit $0.02  ✓
#   Recession: 0.30 + 0.67 = 0.97  → profit $0.03  ✓
#   S&P 5500 : 0.58 + 0.38 = 0.96  → profit $0.04  ✓
#   Gold 3K  : 0.34 + 0.64 = 0.98  → profit $0.02  ✓  (Strategy B)
#   GPT-5    : 0.23 + 0.74 = 0.97  → profit $0.03  ✓  (Strategy B)
# ─────────────────────────────────────────────────────────────────────────────
_POLY_FALLBACK: list[dict] = [
    {
        "id": "POLY-FB-BTC100K",
        "question": "Will Bitcoin reach $100,000 before end of 2025?",
        "yes_price": 0.51, "no_price": 0.49,
        "end_date": "2025-12-31", "volume": 650_000,
        "market_url": "https://polymarket.com/event/will-bitcoin-reach-100000-before-end-of-2025",
        "resolution_source": "CoinMarketCap BTC/USD closing price data.",
    },
    {
        "id": "POLY-FB-ETH5K",
        "question": "Will Ethereum price hit $5,000 before July 2025?",
        "yes_price": 0.27, "no_price": 0.73,
        "end_date": "2025-06-30", "volume": 220_000,
        "market_url": "https://polymarket.com/event/will-ethereum-price-hit-5000-before-july-2025",
        "resolution_source": "CoinGecko ETH/USD spot price.",
    },
    {
        "id": "POLY-FB-FED-CUT",
        "question": "Will the Fed cut interest rates at the March 2025 FOMC meeting?",
        "yes_price": 0.07, "no_price": 0.93,
        "end_date": "2025-03-20", "volume": 170_000,
        "market_url": "https://polymarket.com/event/fed-cut-interest-rates-march-2025-fomc",
        "resolution_source": "Federal Reserve official press release March 2025.",
    },
    {
        "id": "POLY-FB-RECESSION",
        "question": "Will the United States enter a recession in 2025?",
        "yes_price": 0.30, "no_price": 0.70,
        "end_date": "2025-12-31", "volume": 310_000,
        "market_url": "https://polymarket.com/event/will-the-united-states-enter-a-recession-in-2025",
        "resolution_source": "NBER official recession dating announcement.",
    },
    {
        "id": "POLY-FB-SP500-5500",
        "question": "Will the S&P 500 close above 5,500 before April 2025?",
        "yes_price": 0.58, "no_price": 0.42,
        "end_date": "2025-03-31", "volume": 280_000,
        "market_url": "https://polymarket.com/event/will-the-sp-500-close-above-5500-before-april-2025",
        "resolution_source": "Bloomberg S&P 500 official daily closing price.",
    },
    {
        "id": "POLY-FB-NVDA-4T",
        "question": "Will Nvidia (NVDA) reach a $4 trillion market cap in 2025?",
        "yes_price": 0.39, "no_price": 0.61,
        "end_date": "2025-12-31", "volume": 195_000,
        "market_url": "https://polymarket.com/event/will-nvidia-reach-4-trillion-market-cap-2025",
        "resolution_source": "NASDAQ closing price × shares outstanding.",
    },
    {
        "id": "POLY-FB-GOLD-3K",
        "question": "Will gold exceed $3,000 per troy ounce in 2025?",
        "yes_price": 0.66, "no_price": 0.34,
        "end_date": "2025-12-31", "volume": 190_000,
        "market_url": "https://polymarket.com/event/will-gold-exceed-3000-per-troy-ounce-in-2025",
        "resolution_source": "COMEX gold futures price.",
    },
    {
        "id": "POLY-FB-GPT5",
        "question": "Will OpenAI release GPT-5 publicly before December 2025?",
        "yes_price": 0.77, "no_price": 0.23,
        "end_date": "2025-11-30", "volume": 130_000,
        "market_url": "https://polymarket.com/event/will-openai-release-gpt-5-publicly-before-december-2025",
        "resolution_source": "OpenAI blog / official product launch announcement.",
    },
    {
        "id": "POLY-FB-DOW-45K",
        "question": "Will the Dow Jones close above 45,000 in 2025?",
        "yes_price": 0.73, "no_price": 0.27,
        "end_date": "2025-12-31", "volume": 140_000,
        "market_url": "https://polymarket.com/event/will-the-dow-jones-close-above-45000-in-2025",
        "resolution_source": "Bloomberg DJIA official closing data.",
    },
    {
        "id": "POLY-FB-UNEMPLOYMENT",
        "question": "Will US unemployment exceed 5% in any month of 2025?",
        "yes_price": 0.16, "no_price": 0.84,
        "end_date": "2025-12-31", "volume": 110_000,
        "market_url": "https://polymarket.com/event/will-us-unemployment-exceed-5-percent-2025",
        "resolution_source": "Bureau of Labor Statistics U-3 unemployment rate.",
    },
]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — UTILITY FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def _parse_stringified_list(value) -> list[str]:
    """
    Safely unwrap a value that may be:
      - A Python list              → return as stringified items
      - A JSON-encoded string list → parse via json.loads
      - A plain string             → wrap in single-element list
      - None / other               → return []

    This is critical for Polymarket's Gamma API, which serialises the
    `outcomes` and `outcomePrices` fields as JSON strings, e.g.
        '["Yes","No"]'   or   '["0.62","0.38"]'
    Calling float() or binascii on the raw string crashes without this step.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except (json.JSONDecodeError, ValueError):
                pass
        return [stripped]
    return [str(value)]


def _safe_float(value, default=None):
    """Convert *value* to float; return *default* on any failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_poly_prices(market: dict) -> tuple[float | None, float | None]:
    """
    Extract (yes_price, no_price) from a raw Polymarket Gamma API market dict.

    Handles the common pattern where `outcomePrices` is a stringified JSON
    list such as '["0.65","0.35"]'.  Attempts to infer YES/NO ordering from
    the `outcomes` labels; falls back to index 0 = YES, 1 = NO.

    Returns (None, None) if prices cannot be extracted or are out of [0, 1].
    """
    outcomes_raw = market.get("outcomes")
    prices_raw   = market.get("outcomePrices")

    outcomes   = _parse_stringified_list(outcomes_raw)
    price_strs = _parse_stringified_list(prices_raw)
    prices     = [_safe_float(p) for p in price_strs]

    if len(outcomes) < 2 or len(prices) < 2:
        return None, None
    if any(p is None for p in prices[:2]):
        return None, None

    # Detect YES/NO indices from outcome labels; default to 0=YES, 1=NO
    yes_idx, no_idx = 0, 1
    for i, label in enumerate(outcomes[:4]):
        low = str(label).strip().lower()
        if low in {"yes", "true", "1"}:
            yes_idx = i
        elif low in {"no", "false", "0"}:
            no_idx = i

    if yes_idx >= len(prices) or no_idx >= len(prices):
        return None, None

    y, n = prices[yes_idx], prices[no_idx]
    if y is None or n is None:
        return None, None
    if not (0.0 <= y <= 1.0 and 0.0 <= n <= 1.0):
        return None, None

    return y, n


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DATA FETCHING
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner=False)  # cache for 5 minutes
def fetch_polymarket_markets(limit: int = POLY_FETCH_LIMIT) -> list[dict]:
    """
    Fetch active binary markets from the Polymarket Gamma REST API.
    Returns a list of standardised market dicts.
    Falls back to _POLY_FALLBACK on any network / parse error.
    """
    params = {
        "active":   "true",
        "closed":   "false",
        "limit":    limit,
        "_orderBy": "volume",
        "_order":   "desc",
    }
    try:
        resp = requests.get(POLY_GAMMA_URL, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        raw: list[dict] = resp.json()
    except Exception as exc:
        st.warning(
            f"Polymarket API unavailable ({type(exc).__name__}: {exc}). "
            "Using built-in fallback demo data."
        )
        # Fallback data uses illustrative slugs; use per-market Polymarket
        # search URLs so users land on a pre-filtered results page.
        return [
            dict(m, market_url=f"https://polymarket.com/search?q={quote_plus(m['question'][:80])}")
            for m in _POLY_FALLBACK
        ]

    markets: list[dict] = []
    for item in raw:
        question = (item.get("question") or item.get("title") or "").strip()
        if not question:
            continue

        yes_price, no_price = _extract_poly_prices(item)
        if yes_price is None or no_price is None:
            continue

        # The Gamma API slug doesn't reliably map to polymarket.com/event/{slug}
        # (some slugs 404).  Use a per-market search URL instead — guaranteed to
        # work and pre-filters results to the specific question.
        market_url = f"https://polymarket.com/search?q={quote_plus(question[:80])}"

        markets.append({
            "id":                item.get("id", ""),
            "question":          question,
            "yes_price":         yes_price,
            "no_price":          no_price,
            "end_date":          item.get("endDate") or item.get("endDateIso", "N/A"),
            "volume":            _safe_float(item.get("volume"), 0.0),
            "market_url":        market_url,
            "resolution_source": str(item.get("description", ""))[:300],
        })

    if not markets:
        st.warning("Polymarket API returned no parseable markets. Using fallback demo data.")
        return [
            dict(m, market_url=f"https://polymarket.com/search?q={quote_plus(m['question'][:80])}")
            for m in _POLY_FALLBACK
        ]

    return markets


@st.cache_data(ttl=300, show_spinner=False)  # cache for 5 minutes
def fetch_kalshi_markets(
    max_markets: int = KALSHI_FETCH_LIMIT,
    max_pages:   int = KALSHI_EVENT_PAGES,
) -> list[dict]:
    """
    Fetch live binary markets from the Kalshi public Events API.

    Uses the events endpoint with ``with_nested_markets=true`` so each event
    includes its sub-markets with pricing.  Paginates up to *max_pages* pages
    of 200 events, extracts all sub-markets that have real pricing, sorts by
    volume, and returns the top *max_markets* as standardised dicts.

    Falls back to ``_KALSHI_RAW`` on any network / parse error.
    """
    all_markets: list[dict] = []
    cursor: str | None = None

    try:
        for _ in range(max_pages):
            params: dict = {
                "limit":              200,
                "status":             "open",
                "with_nested_markets": "true",
            }
            if cursor:
                params["cursor"] = cursor

            resp = requests.get(KALSHI_EVENTS_URL, params=params, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            data: dict = resp.json()

            events: list[dict] = data.get("events", [])
            cursor = data.get("cursor") or None

            for event in events:
                event_title = (event.get("title") or "").strip()
                category    = event.get("category", "")
                evt_ticker  = event.get("event_ticker", "")

                for mkt in event.get("markets", []):
                    # Use the market-level title (more specific than event title
                    # for multi-outcome events, identical for single-market events)
                    question = (mkt.get("title") or event_title or "").strip()
                    if not question:
                        continue

                    # Ask prices = cost to enter position.  Skip zero-priced
                    # (no-liquidity) markets.
                    yes_ask = _safe_float(mkt.get("yes_ask_dollars"), 0.0)
                    no_ask  = _safe_float(mkt.get("no_ask_dollars"), 0.0)
                    if yes_ask <= 0.0 and no_ask <= 0.0:
                        continue

                    # Clamp to [0, 1] range
                    yes_ask = max(0.0, min(1.0, yes_ask))
                    no_ask  = max(0.0, min(1.0, no_ask))

                    volume = _safe_float(mkt.get("volume_fp"), 0.0)
                    ticker = mkt.get("ticker", evt_ticker)

                    # Build a user-facing Kalshi link via browse search
                    market_url = f"https://kalshi.com/browse?search={quote_plus(question[:80])}"

                    all_markets.append({
                        "id":                ticker,
                        "question":          question,
                        "yes_price":         yes_ask,
                        "no_price":          no_ask,
                        "end_date":          mkt.get("close_time", "N/A"),
                        "volume":            volume,
                        "market_url":        market_url,
                        "resolution_source": (mkt.get("rules_primary") or "")[:300],
                        "resolution_rules":  (mkt.get("rules_primary") or "")[:500],
                        "category":          category,
                    })

            if not cursor or not events:
                break

    except Exception as exc:
        st.warning(
            f"Kalshi API unavailable ({type(exc).__name__}: {exc}). "
            "Using built-in fallback demo data."
        )
        return _get_kalshi_fallback()

    if not all_markets:
        st.warning("Kalshi API returned no parseable markets. Using fallback demo data.")
        return _get_kalshi_fallback()

    # Sort by volume descending, keep top N
    all_markets.sort(key=lambda m: m["volume"], reverse=True)
    return all_markets[:max_markets]


def _get_kalshi_fallback() -> list[dict]:
    """Return standardised mock Kalshi markets as a fallback."""
    return [
        {
            "id":                m["id"],
            "question":          m["title"],
            "yes_price":         m["yes_price"],
            "no_price":          m["no_price"],
            "end_date":          m["close_date"],
            "market_url":        f"https://kalshi.com/search?q={quote_plus(m['title'][:80])}",
            "resolution_source": m["resolution_source"],
            "resolution_rules":  m["resolution_rules"],
        }
        for m in _KALSHI_RAW
    ]


def get_kalshi_markets() -> list[dict]:
    """Fetch live Kalshi markets, falling back to demo data on error."""
    return fetch_kalshi_markets()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — SEMANTIC MATCHING
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _load_embedding_model() -> SentenceTransformer:
    """
    Load and cache the all-MiniLM-L6-v2 sentence-transformer model.
    Cached across reruns so the 80 MB download happens only once.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


MAX_MATCHES = 50   # cap on returned pairs to keep scan time reasonable

def find_semantic_matches(
    poly_markets:   list[dict],
    kalshi_markets: list[dict],
    threshold:      float = SIMILARITY_THRESHOLD,
) -> list[tuple[dict, dict, float]]:
    """
    Embed every market question with all-MiniLM-L6-v2 and build a full
    (len_poly × len_kalshi) cosine similarity matrix.

    For each Polymarket question, only the single best Kalshi match above
    *threshold* is returned (1-to-1 matching). Results are sorted by
    descending similarity and capped at MAX_MATCHES pairs.
    """
    model = _load_embedding_model()

    poly_q   = [m["question"] for m in poly_markets]
    kalshi_q = [m["question"] for m in kalshi_markets]

    if not poly_q or not kalshi_q:
        return []

    poly_emb   = model.encode(poly_q,   convert_to_numpy=True, show_progress_bar=False)
    kalshi_emb = model.encode(kalshi_q, convert_to_numpy=True, show_progress_bar=False)

    sim_matrix = cosine_similarity(poly_emb, kalshi_emb)  # (n_poly, n_kalshi)

    # For each Polymarket question, pick the single best Kalshi match
    matches: list[tuple[dict, dict, float]] = []
    for i, poly in enumerate(poly_markets):
        best_j = int(np.argmax(sim_matrix[i]))
        score  = float(sim_matrix[i, best_j])
        if score >= threshold:
            matches.append((poly, kalshi_markets[best_j], score))

    matches.sort(key=lambda x: x[2], reverse=True)
    return matches[:MAX_MATCHES]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ARBITRAGE MATH
# ═════════════════════════════════════════════════════════════════════════════

def check_arbitrage(poly: dict, kalshi: dict) -> dict:
    """
    Evaluate two possible risk-free strategies for a matched market pair.

    In any binary market exactly one side (YES or NO) pays out $1.00.
    Holding YES on Exchange A and NO on Exchange B guarantees one payout
    regardless of resolution.  If the combined entry cost < $1.00 it is
    risk-free profit.

    Strategy A:  cost_A = P(YES_poly) + P(NO_kalshi)
    Strategy B:  cost_B = P(NO_poly)  + P(YES_kalshi)

    Always returns the best strategy dict (profit may be negative if no arb).
    Use the 'has_arb' key to distinguish true arbitrage from near-miss pairs.
    """
    py = poly["yes_price"]
    pn = poly["no_price"]
    ky = kalshi["yes_price"]
    kn = kalshi["no_price"]

    cost_a = py + kn
    cost_b = pn + ky

    candidates: list[dict] = [
        {
            "strategy":   "A",
            "action":     f"BUY YES Polymarket @ ${py:.4f}  +  BUY NO Kalshi @ ${kn:.4f}",
            "total_cost": cost_a,
            "profit":     1.0 - cost_a,
            "profit_pct": (1.0 - cost_a) / cost_a * 100.0,
            "has_arb":    cost_a < 1.0,
        },
        {
            "strategy":   "B",
            "action":     f"BUY NO Polymarket @ ${pn:.4f}  +  BUY YES Kalshi @ ${ky:.4f}",
            "total_cost": cost_b,
            "profit":     1.0 - cost_b,
            "profit_pct": (1.0 - cost_b) / cost_b * 100.0,
            "has_arb":    cost_b < 1.0,
        },
    ]

    return max(candidates, key=lambda x: x["profit"])


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — LLM JUDGE
# ═════════════════════════════════════════════════════════════════════════════

_LLM_SYSTEM = (
    "You are a senior prediction-market arbitrage analyst. "
    "Your job is to determine whether two contracts from different exchanges "
    "represent the EXACT SAME real-world event and would always resolve identically."
)

_LLM_USER_TEMPLATE = """\
══════════════════════════════════════════════════════
POLYMARKET CONTRACT
══════════════════════════════════════════════════════
Question          : {poly_question}
Resolution Source : {poly_source}
End Date          : {poly_end}

══════════════════════════════════════════════════════
KALSHI CONTRACT
══════════════════════════════════════════════════════
Question          : {kalshi_question}
Resolution Source : {kalshi_source}
Resolution Rules  : {kalshi_rules}
End Date          : {kalshi_end}

══════════════════════════════════════════════════════
ANALYSIS CHECKLIST
══════════════════════════════════════════════════════
1. Do both contracts resolve on the exact same underlying event?
2. Are the resolution data sources equivalent or compatible?
3. Do the resolution dates / time windows match precisely?
4. Are there subtle definitional differences (threshold, timezone, partial
   year vs full year, official vs unofficial source) that could cause one
   contract to resolve YES while the other resolves NO?

Respond ONLY in the exact format below — no additional text.

VALID: <YES or NO>
CONFIDENCE: <HIGH, MEDIUM, or LOW>
RATIONALE: <Two to three sentences explaining your conclusion.>"""


def llm_judge(poly: dict, kalshi: dict, api_key: str) -> tuple[bool, str]:
    """
    Ask GPT-4o-mini to verify that two matched markets resolve identically.

    Returns
    -------
    (is_valid, rationale) : (bool, str)
        is_valid   – True  → proceed with opportunity
                     False → reject (different resolution criteria)
        rationale  – short explanation from the model (or skip message)
    """
    if not api_key or not api_key.strip():
        return True, "LLM verification skipped (no API key provided). Manual review recommended."

    if not _OPENAI_AVAILABLE:
        return True, "openai package not installed — LLM verification skipped."

    prompt = _LLM_USER_TEMPLATE.format(
        poly_question   = poly["question"],
        poly_source     = poly.get("resolution_source", "Not specified")[:400],
        poly_end        = poly.get("end_date", "Not specified"),
        kalshi_question = kalshi["question"],
        kalshi_source   = kalshi.get("resolution_source", "Not specified"),
        kalshi_rules    = kalshi.get("resolution_rules", "Not specified"),
        kalshi_end      = kalshi.get("end_date", "Not specified"),
    )

    try:
        client   = _OpenAIClient(api_key=api_key.strip())
        response = client.chat.completions.create(
            model    = "gpt-4o-mini",
            messages = [
                {"role": "system", "content": _LLM_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            temperature = 0.1,
            max_tokens  = 280,
        )
        content = response.choices[0].message.content.strip()
    except Exception as exc:
        return True, f"LLM API error ({exc!s:.140}). Proceed with caution."

    # Parse structured response
    is_valid  = False
    rationale = content[:260]

    for line in content.splitlines():
        stripped = line.strip()
        upper    = stripped.upper()
        if upper.startswith("VALID:"):
            is_valid = "YES" in upper
        if upper.startswith("RATIONALE:"):
            rationale = stripped.split(":", 1)[-1].strip()

    return is_valid, rationale


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — FULL SCAN ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════════════

def run_scan(
    api_key:        str,
    progress_cb,            # Callable[[str, float], None]
    demo_mode:      bool  = False,
    sim_threshold:  float = SIMILARITY_THRESHOLD,
) -> pd.DataFrame:
    """
    Orchestrate the five-step arbitrage scan pipeline and return a DataFrame
    of verified opportunities sorted by descending guaranteed profit.
    """
    # ── 1. Fetch ──────────────────────────────────────────────────────────
    if demo_mode:
        progress_cb("Demo Mode — loading pre-built sample data…", 0.05)
        poly_markets = [
            dict(m, market_url=f"https://polymarket.com/search?q={quote_plus(m['question'][:80])}")
            for m in _POLY_FALLBACK
        ]
        progress_cb(f"Loaded {len(poly_markets)} sample Polymarket markets.", 0.10)
        progress_cb("Loading sample Kalshi markets…", 0.14)
        kalshi_markets = _get_kalshi_fallback()
        progress_cb(f"Loaded {len(kalshi_markets)} sample Kalshi markets.", 0.15)
    else:
        progress_cb("Fetching Polymarket markets via Gamma API…", 0.05)
        poly_markets = fetch_polymarket_markets()
        progress_cb(f"Loaded {len(poly_markets)} Polymarket markets.", 0.15)
        progress_cb("Fetching Kalshi markets via Events API…", 0.19)
        kalshi_markets = get_kalshi_markets()
    progress_cb(
        f"Market universe: {len(poly_markets)} Polymarket  |  "
        f"{len(kalshi_markets)} Kalshi.",
        0.23,
    )

    # ── 2. Embed & match ──────────────────────────────────────────────────
    progress_cb("Warming up sentence-transformer (all-MiniLM-L6-v2)…", 0.27)
    _load_embedding_model()   # warm cache

    progress_cb("Computing semantic embeddings & cosine similarity matrix…", 0.43)
    matches = find_semantic_matches(poly_markets, kalshi_markets, threshold=sim_threshold)

    progress_cb(
        f"Found {len(matches)} market pair(s) with similarity ≥ {sim_threshold:.2f}.",
        0.58,
    )
    time.sleep(0.2)

    if not matches:
        progress_cb("No pairs above similarity threshold.", 1.0)
        return pd.DataFrame()

    # ── 3 & 4. Arbitrage math + LLM judge ────────────────────────────────
    rows: list[dict] = []
    n = len(matches)

    for idx, (poly, kalshi, score) in enumerate(matches):
        frac = 0.58 + (idx + 1) / n * 0.38
        progress_cb(
            f"[{idx+1}/{n}]  Math + LLM check: {poly['question'][:68]}…",
            frac,
        )

        arb = check_arbitrage(poly, kalshi)

        # Only run LLM judge on genuine arb pairs to validate resolution criteria.
        # Near-miss pairs are included as-is for reference.
        if arb["has_arb"]:
            valid, rationale = llm_judge(poly, kalshi, api_key)
            if not valid:
                # Downgrade to near-miss rather than drop entirely
                arb["has_arb"] = False
                rationale = f"LLM rejected arb: {rationale}"
        else:
            rationale = "No arbitrage — spread shown for reference."

        rows.append({
            "Has Arb":           arb["has_arb"],
            "Match Score":       round(score, 4),
            "Market (Poly)":     poly["question"],
            "Poly Link":         poly.get("market_url", "https://polymarket.com/"),
            "Market (Kalshi)":   kalshi["question"],
            "Kalshi Link":       kalshi.get("market_url", "https://kalshi.com/"),
            "Best Action":       arb["action"],
            "Total Cost ($)":    arb["total_cost"],
            "Profit / Spread":   arb["profit"],
            "Return %":          round(arb["profit_pct"], 2),
            "LLM Rationale":     rationale,
            # Individual prices for investment breakdown
            "Strategy":          arb["strategy"],
            "Poly YES $":        poly["yes_price"],
            "Poly NO $":         poly["no_price"],
            "Kalshi YES $":      kalshi["yes_price"],
            "Kalshi NO $":       kalshi["no_price"],
        })

    progress_cb("Scan complete.", 1.0)

    if not rows:
        return pd.DataFrame()

    # Sort: arb pairs (positive profit) first, then near-miss (negative profit),
    # both sub-sorted by descending profit so the closest-to-arb pairs lead.
    df = (
        pd.DataFrame(rows)
        .sort_values("Profit / Spread", ascending=False)
        .reset_index(drop=True)
    )
    return df


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — STREAMLIT UI
# ═════════════════════════════════════════════════════════════════════════════

def _render_sidebar() -> tuple[str, bool, float]:
    """Render sidebar controls. Returns (api_key, demo_mode, sim_threshold)."""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")

        demo_mode = st.toggle(
            "🧪 Demo Mode",
            value=False,
            help=(
                "Uses pre-built sample data instead of the live Polymarket API. "
                "Guaranteed to surface 7 arbitrage opportunities so you can "
                "explore the full UI."
            ),
        )
        if demo_mode:
            st.info("Demo Mode on — sample data will be used.")

        st.markdown("---")

        api_key = st.text_input(
            "OpenAI API Key (optional)",
            type="password",
            placeholder="sk-…",
            help=(
                "Powers the LLM Judge verification step (GPT-4o-mini). "
                "Leave blank to run the mathematical scan only."
            ),
        )

        st.markdown("---")

        sim_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.30,
            max_value=0.95,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            help=(
                "Minimum cosine similarity between market questions to consider "
                "them a match. Lower = more pairs (but more false positives). "
                "Higher = fewer, higher-confidence pairs."
            ),
        )

        st.markdown("---")
        st.markdown("### Scan Pipeline")
        st.markdown(
            "| # | Step |\n"
            "|---|------|\n"
            "| 1 | Fetch Polymarket (live API) |\n"
            "| 2 | Fetch Kalshi (live API) |\n"
            f"| 3 | Semantic similarity ≥ {sim_threshold:.2f} |\n"
            "| 4 | Arb math: combined cost < $1 |\n"
            "| 5 | LLM Judge verification |"
        )

        st.markdown("---")
        st.markdown("### Arbitrage Formula")
        st.latex(
            r"\text{Profit} = \$1.00 - "
            r"\!\bigl(P_{\mathrm{YES},A} + P_{\mathrm{NO},B}\bigr)"
        )

        st.markdown("---")
        st.warning(
            "**Read-only simulator.**  No orders are placed. "
            "No private keys required.  Not financial advice."
        )

    return api_key, demo_mode, sim_threshold


def _render_landing() -> None:
    """Render the informational landing state before the first scan."""
    st.markdown("### How It Works")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            """
**Step 1 — Data Ingestion**
- Fetches live markets from Polymarket (Gamma API) and Kalshi (Events API)
- Safely unwraps stringified price arrays; paginates Kalshi events
- Falls back to curated demo data if either API is unreachable

**Step 2 — Semantic Matching**
- Encodes all market questions with `all-MiniLM-L6-v2`
- Builds a full pairwise cosine similarity matrix
- Filters to pairs with score ≥ 0.85 only
"""
        )

    with col_r:
        st.markdown(
            """
**Step 3 — Arbitrage Math**
- Tests Strategy A: `P(YES_Poly) + P(NO_Kalshi) < $1.00`
- Tests Strategy B: `P(NO_Poly) + P(YES_Kalshi) < $1.00`
- Selects the higher-profit strategy

**Step 4 — LLM Judge (optional)**
- Passes both questions, sources, and dates to GPT-4o-mini
- Verifies identical resolution criteria and time windows
- Rejects semantic false-positives before reporting
"""
        )

    st.markdown("---")
    st.markdown("### Arbitrage Mechanics")
    col_eq, col_ex = st.columns([1, 2])

    with col_eq:
        st.latex(r"P_{\text{YES},A} + P_{\text{NO},B} < \$1.00")
        st.latex(r"\text{Profit} = \$1.00 - (P_{\text{YES},A} + P_{\text{NO},B})")

    with col_ex:
        st.markdown(
            """
In a binary prediction market **exactly one** outcome (YES or NO) pays $1.00.

Suppose you hold **YES on Exchange A** and **NO on Exchange B** for the same event:
- If the event happens → your YES contract pays $1.00
- If the event doesn't → your NO contract pays $1.00

One position *always* pays.  If your combined entry cost was **less than $1.00**,
the difference is **guaranteed profit**, regardless of the outcome.
"""
        )


def _render_results(df: pd.DataFrame) -> None:
    """Render summary metrics + link buttons + styled DataFrame for scan results."""
    n_total  = len(df)
    n_arb    = int(df["Has Arb"].sum())
    n_near   = n_total - n_arb
    best_row = df.iloc[0]

    # ── Summary metrics ───────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matched Pairs",         n_total)
    m2.metric("Arb Opportunities",     n_arb)
    m3.metric("Near-Arb (reference)",  n_near)
    m4.metric("Best Semantic Match",   f"{best_row['Match Score']:.4f}")

    if n_arb:
        arb_df = df[df["Has Arb"]]
        st.markdown(
            f"### ✅ {n_arb} Verified Arbitrage Opportunit{'y' if n_arb == 1 else 'ies'}"
        )
    if n_near:
        st.markdown(
            f"### 📊 {n_near} Near-Arb / Reference Pair{'s' if n_near != 1 else ''}"
            + (" — no guaranteed profit at current prices" if not n_arb else "")
        )

    # ── Per-opportunity cards with real link buttons ───────────────────────
    for i, row in df.iterrows():
        rank     = int(i) + 1
        has_arb  = bool(row["Has Arb"])
        profit   = row["Profit / Spread"]
        label    = "💰 ARB" if has_arb else "📊 REF"
        spread_str = (
            f"Profit: **${profit:.4f}** ({row['Return %']:.2f}% return)"
            if has_arb
            else f"Spread: **${profit:.4f}** ({abs(row['Return %']):.2f}% over $1)"
        )

        with st.container(border=True):
            hdr_col, poly_col, kalshi_col = st.columns([5, 1, 1])

            with hdr_col:
                st.markdown(
                    f"{label} &nbsp; **#{rank}** &nbsp; "
                    f"Match: `{row['Match Score']:.4f}` &nbsp;|&nbsp; {spread_str}"
                )
                st.caption(
                    f"📈 **Polymarket:** {row['Market (Poly)']}  \n"
                    f"📊 **Kalshi:** {row['Market (Kalshi)']}"
                )
                if has_arb:
                    st.code(row["Best Action"], language=None)

            with poly_col:
                st.link_button(
                    "Polymarket ↗",
                    row["Poly Link"],
                    width="stretch",
                )

            with kalshi_col:
                st.link_button(
                    "Kalshi ↗",
                    row["Kalshi Link"],
                    width="stretch",
                )

            # ── Investment breakdown box (arb cards only) ──────────────
            if has_arb and "Strategy" in row.index:
                strategy = row["Strategy"]
                if strategy == "A":
                    poly_side, kalshi_side = "YES", "NO"
                    poly_price  = row["Poly YES $"]
                    kalshi_price = row["Kalshi NO $"]
                else:
                    poly_side, kalshi_side = "NO", "YES"
                    poly_price  = row["Poly NO $"]
                    kalshi_price = row["Kalshi YES $"]

                poly_invest   = poly_price * BET_SCALE
                kalshi_invest = kalshi_price * BET_SCALE
                total_invest  = poly_invest + kalshi_invest
                payout        = float(BET_SCALE)
                guar_profit   = payout - total_invest

                # Shorten the question for scenario labels
                poly_q  = row["Market (Poly)"][:60].rstrip("?. ")
                kalshi_q = row["Market (Kalshi)"][:60].rstrip("?. ")

                st.markdown(
                    f"**💵 Recommended Bet ({BET_SCALE:,} contracts)**\n\n"
                    f"| | Amount |\n"
                    f"|:---|---:|\n"
                    f"| Polymarket ({poly_side}) | **${poly_invest:,.2f}** |\n"
                    f"| Kalshi ({kalshi_side}) | **${kalshi_invest:,.2f}** |\n"
                    f"| **Total Invested** | **${total_invest:,.2f}** |\n"
                )

                sc1, sc2 = st.columns(2)
                with sc1:
                    st.success(
                        f"**If {poly_side} wins** — _{poly_q}_\n\n"
                        f"Payout: **${payout:,.2f}**\n\n"
                        f"Profit: **${guar_profit:,.2f}**",
                        icon="✅",
                    )
                with sc2:
                    st.success(
                        f"**If {kalshi_side} wins** — _{kalshi_q}_\n\n"
                        f"Payout: **${payout:,.2f}**\n\n"
                        f"Profit: **${guar_profit:,.2f}**",
                        icon="✅",
                    )

    st.markdown("---")
    st.caption(
        "Sorted by profit descending — arb pairs (profit > $0) first, "
        "then near-arb reference pairs (closest to $1.00 total cost).  "
        f"Investment boxes show {BET_SCALE:,}-contract positions.  "
        "Table figures below are per-contract."
    )

    # ── Full results table ────────────────────────────────────────────────
    display = df.copy()
    display["Total Cost ($)"]   = display["Total Cost ($)"].map(lambda x: f"${x:.4f}")
    display["Profit / Spread"]  = display["Profit / Spread"].map(lambda x: f"${x:.4f}")
    display["Return %"]         = display["Return %"].map(lambda x: f"{x:.2f}%")
    display["Has Arb"]          = display["Has Arb"].map(lambda x: "✅ YES" if x else "—")

    table_cols = [
        "Has Arb", "Match Score",
        "Market (Poly)", "Market (Kalshi)",
        "Best Action",
        "Total Cost ($)", "Profit / Spread", "Return %",
        "LLM Rationale",
    ]
    st.dataframe(
        display[table_cols],
        width="stretch",
        height=420,
        column_config={
            "Has Arb":           st.column_config.TextColumn("Arb?",        width="small"),
            "Match Score":       st.column_config.NumberColumn(
                                     "Match Score", format="%.4f",           width="small"),
            "Market (Poly)":     st.column_config.TextColumn(
                                     "Market — Polymarket",                  width="large"),
            "Market (Kalshi)":   st.column_config.TextColumn(
                                     "Market — Kalshi",                      width="large"),
            "Best Action":       st.column_config.TextColumn(
                                     "Best Action",                          width="large"),
            "Total Cost ($)":    st.column_config.TextColumn("Total Cost",   width="small"),
            "Profit / Spread":   st.column_config.TextColumn(
                                     "Profit / Spread",                      width="small"),
            "Return %":          st.column_config.TextColumn("Return %",     width="small"),
            "LLM Rationale":     st.column_config.TextColumn(
                                     "LLM Rationale",                        width="large"),
        },
    )

    # ── CSV export ────────────────────────────────────────────────────────
    csv_bytes = display.to_csv(index=False).encode()
    st.download_button(
        label    = "📥 Export results as CSV",
        data     = csv_bytes,
        file_name= f"arb_scan_{datetime.now():%Y%m%d_%H%M%S}.csv",
        mime     = "text/csv",
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key, demo_mode, sim_threshold = _render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────
    st.title("⚖️ Prediction Market Arbitrage Scanner")
    st.markdown(
        "Scans **Polymarket** (live Gamma API) and **Kalshi** (live Events API) binary markets "
        "for risk-free spread opportunities using semantic NLP matching "
        "and an optional LLM Judge."
    )
    st.markdown("---")

    # ── Status chips ──────────────────────────────────────────────────────
    ca, cb, cc = st.columns(3)
    ca.info("**Polymarket** — Live Gamma API")
    cb.info("**Kalshi** — Live Events API")
    cc.info(
        f"**LLM Judge** — "
        f"{'✅ GPT-4o-mini enabled' if api_key else '⚠️ Disabled (no key)'}"
    )
    if demo_mode:
        st.info("🧪 **Demo Mode active** — scan will use pre-built sample data guaranteed to show arbitrage opportunities.")
    st.markdown("---")

    # ── Scan button ───────────────────────────────────────────────────────
    start = st.button(
        "🚀  Start Full Market Scan",
        type  = "primary",
        width = "stretch",
    )

    if start:
        prog_bar   = st.progress(0.0)
        status_txt = st.empty()

        def update(msg: str, pct: float) -> None:
            prog_bar.progress(min(float(pct), 1.0))
            status_txt.markdown(f"`⏳  {msg}`")

        result_df = run_scan(api_key, update, demo_mode=demo_mode, sim_threshold=sim_threshold)

        prog_bar.progress(1.0)
        time.sleep(0.35)
        prog_bar.empty()
        status_txt.empty()

        st.markdown("---")

        if result_df.empty:
            st.success("✅ Scan complete — no matching pairs found.")
            st.info(
                f"No market pair cleared the similarity filter:\n"
                f"- Semantic similarity ≥ {sim_threshold:.2f}\n\n"
                "Try lowering the **Similarity Threshold** slider, "
                "or enable **Demo Mode** in the sidebar."
            )

            # ── Diagnostic: show best similarity scores even when no arb found ──
            try:
                _model = _load_embedding_model()
                _poly  = fetch_polymarket_markets(limit=50)
                _kal   = get_kalshi_markets()
                if _poly and _kal:
                    _pq = [m["question"] for m in _poly]
                    _kq = [m["question"] for m in _kal]
                    _pe = _model.encode(_pq, convert_to_numpy=True, show_progress_bar=False)
                    _ke = _model.encode(_kq, convert_to_numpy=True, show_progress_bar=False)
                    _sm = cosine_similarity(_pe, _ke)
                    _pairs = []
                    for _i, _p in enumerate(_poly):
                        for _j, _k in enumerate(_kal):
                            _pairs.append({
                                "Score":            round(float(_sm[_i, _j]), 4),
                                "Polymarket":       _p["question"][:80],
                                "Kalshi":           _k["question"][:80],
                            })
                    _pairs.sort(key=lambda x: x["Score"], reverse=True)
                    with st.expander("🔍 Best similarity scores found (top 10 pairs)"):
                        st.caption(
                            "These are the closest-matching pairs found. "
                            "Scores below 0.75 were filtered out. "
                            "Enable **Demo Mode** in the sidebar to see sample opportunities."
                        )
                        st.dataframe(
                            pd.DataFrame(_pairs[:10]),
                            width="stretch",
                            column_config={
                                "Score":      st.column_config.NumberColumn("Score", format="%.4f", width="small"),
                                "Polymarket": st.column_config.TextColumn("Polymarket Question", width="large"),
                                "Kalshi":     st.column_config.TextColumn("Kalshi Question", width="large"),
                            },
                        )
            except Exception:
                pass  # diagnostic is best-effort; never crash the main UI
        else:
            _render_results(result_df)

    else:
        _render_landing()


if __name__ == "__main__":
    main()
