"""
Dark-pool scanner, trade collection stage.

For every ticker on a watchlist, pull the day's regular-session trades and add
up how much traded off-exchange and how much of that came in large single
trades (blocks).

Trimmed from the private source. The second stage, which decides whether each
block was a buy or a sell and then labels the ticker, is not in this file.
The threshold values are not in this repo either. This copy reads them from a
local file.

Called by the scan runner: run_scan(watchlist_path) -> dict
Run on its own:            python darkpool_scanner.py [watchlist.txt] [YYYY-MM-DD]
"""

import sys
import json
import time
import requests
from requests.adapters import HTTPAdapter

# Parsing JSON is the CPU bottleneck here. A full day of trades is over a
# gigabyte of text and the GIL keeps parsing on one core. orjson (Rust) is 5 to
# 10 times faster. Without it we fall back to the standard library, which
# parses to exactly the same result.
try:
    import orjson

    def _loads(resp):
        return orjson.loads(resp.content)   # orjson.JSONDecodeError subclasses ValueError
except ImportError:
    def _loads(resp):
        return resp.json()
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# ============ Paths ============
PROJECT_ROOT = Path(__file__).parent
SOURCE_DIR   = PROJECT_ROOT / "source"

API_KEY_FILE = SOURCE_DIR / "Polygon_api_key.txt"
SETTINGS_FILE = SOURCE_DIR / "scanner_settings.json"   # private thresholds, not in this repo


# ============ What counts as a dark-pool print ============
FINRA_EXCHANGE_ID = 4
TRF_VENUES = {
    201: "NYSE TRF",
    202: "Nasdaq TRF Carteret",
    203: "Nasdaq TRF Chicago",
}


# ============ Thresholds ============
def _load_settings() -> dict:
    if not SETTINGS_FILE.exists():
        sys.exit(f"Settings file not found: {SETTINGS_FILE}")
    return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))


_SETTINGS = _load_settings()
BLOCK_TRADE_NOTIONAL = _SETTINGS["block_trade_notional"]         # a block is a single trade of at least this many dollars
MIN_BLOCK_COUNT_TRIGGER = _SETTINGS["min_block_count_trigger"]   # a ticker needs this many blocks to go on to the second stage.
                                                                 # Lowering it sends more tickers on, at the cost of more API calls.


# ============ Performance ============
MAX_WORKERS_STAGE1 = 48    # one shared pool for every (ticker, time window) task; Polygon Pro has no rate limit
SESSION_WINDOWS = 13       # 9:30 to 16:00 is cut into 13 half-hour windows fetched in parallel.
                           # A ticker the size of SPY goes from dozens of pages in a row to
                           # 13 parallel fetches of 2 to 4 pages each. On a bad network day a
                           # retry repeats one small window, never the whole ticker.
REQUEST_TIMEOUT = 60       # seconds per page. A page of trades for a big ticker holds 50k rows
                           # and Polygon can take 30s or more to build it.
TRADES_LIMIT = 50000       # Polygon's page size limit
MAX_PAGES_PER_TICKER_TRADES = 200

# How many times to try one page before giving up
MAX_RETRIES_PER_PAGE = 4

# urllib3 keeps 10 connections per host by default. A long scan uses them up
# and then stale connections fail one after another. 128 is well above the
# worker count, so connections get reused.
HTTP_POOL_SIZE = 128

# One Session shared by every worker, so a get() does not open a new connection each time
_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(
    pool_connections=HTTP_POOL_SIZE,
    pool_maxsize=HTTP_POOL_SIZE,
    pool_block=False,   # when the pool is full, open a new connection instead of blocking (avoids a deadlock)
)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://",  _ADAPTER)

ET = ZoneInfo("America/New_York")


# ============ Helpers ============
def _load_api_key() -> str:
    if not API_KEY_FILE.exists():
        sys.exit(f"API key file not found: {API_KEY_FILE}")
    for line in API_KEY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    sys.exit(f"{API_KEY_FILE} is empty")


def _load_watchlist(watchlist_path) -> list[str]:
    # Parsed the same way as the other scanners: commas or spaces between
    # tickers, each ticker validated, duplicates dropped. This used to take a
    # whole line as one ticker and kept duplicates, so a ticker listed twice
    # was scanned twice, showed up as two signal rows and was counted twice in
    # the report's net-inflow total.
    path = Path(watchlist_path)
    if not path.exists():
        sys.exit(f"Watchlist not found: {path}")
    tickers = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for tk in line.replace(",", " ").split():
            tk = tk.strip('"\'')
            if tk and 1 <= len(tk) <= 6 and all(c.isalpha() or c == "-" for c in tk):
                tickers.append(tk.upper())
    seen, unique = set(), []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def _scan_target_date() -> str:
    """Which day to scan.

    Monday to Friday: today, whether the market is yet to open, open or closed.
    Weekend: the previous weekday.
    US market holidays get no special handling here. Pass date_str to override.
    """
    d = datetime.now(ET)
    while d.weekday() >= 5:   # 5 = Saturday, 6 = Sunday
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _prev_trading_day(date_str: str) -> str:
    """The weekday before date_str (skips weekends)."""
    d = datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _session_bounds(date_str: str):
    """(start_iso, end_iso) of the regular session, 9:30 to 16:00 ET."""
    base = datetime.strptime(date_str, "%Y-%m-%d")
    start = base.replace(hour=9, minute=30, tzinfo=ET)
    end = base.replace(hour=16, minute=0, tzinfo=ET)
    return start.isoformat(), end.isoformat()


def _session_windows(date_str: str, n: int = SESSION_WINDOWS):
    """Cut the regular session into n back-to-back windows [(start_iso, end_iso), ...].

    Each window is fetched with gte on its start and lt on its end, and each
    window starts where the last one ended. No trade is counted twice or
    missed, so adding up the parallel windows gives the same totals as one
    serial fetch of the whole session."""
    base = datetime.strptime(date_str, "%Y-%m-%d")
    start = base.replace(hour=9, minute=30, tzinfo=ET)
    end = base.replace(hour=16, minute=0, tzinfo=ET)
    total = (end - start).total_seconds()
    edges = [start + timedelta(seconds=total * i / n) for i in range(n + 1)]
    return [(edges[i].isoformat(), edges[i + 1].isoformat()) for i in range(n)]


def _ticker_has_trades(ticker: str, date_str: str, api_key: str) -> bool:
    """Cheap probe: did this ticker trade at all in the regular session on date_str? Fetches one row."""
    start_iso, end_iso = _session_bounds(date_str)
    url = f"https://api.polygon.io/v3/trades/{ticker}"
    params = {
        "timestamp.gte": start_iso,
        "timestamp.lt":  end_iso,
        "limit": 1,
        "apiKey": api_key,
    }
    try:
        data = _fetch_page(url, params, None, api_key, ticker)
    except (requests.RequestException, ValueError):
        return False   # a failed query counts as no data, so the probe keeps stepping back
    return bool(data.get("results"))


def _resolve_scan_date(date_str: str, watchlist: list[str], api_key: str,
                       max_lookback: int = 5) -> str:
    """Probe the first two watchlist tickers for trades on date_str.

    If neither traded, step back one trading day and probe again. That gets
    past weekends and holidays. If either one traded, use date_str.
    Steps back at most max_lookback times so a fault cannot loop forever.
    """
    probe = watchlist[:2]
    if not probe:
        return date_str
    for _ in range(max_lookback):
        if any(_ticker_has_trades(t, date_str, api_key) for t in probe):
            return date_str
        prev = _prev_trading_day(date_str)
        print(f"  warning: no trades on {date_str} for {', '.join(probe)}, stepping back to {prev}")
        date_str = prev
    return date_str


def _fetch_page(url: str, params: dict | None, next_url: str | None,
                api_key: str, ticker: str) -> dict:
    """One paged Polygon request, retried with backoff.

    Transient errors (connection timeout or reset, 5xx, 429) are retried. Any
    other 4xx raises at once. If all MAX_RETRIES_PER_PAGE tries fail, the last
    error is raised.
    """
    if next_url:
        sep = "&" if "?" in next_url else "?"
        full_url = f"{next_url}{sep}apiKey={api_key}"
        kwargs = {"timeout": REQUEST_TIMEOUT}
    else:
        full_url = url
        kwargs = {"params": params, "timeout": REQUEST_TIMEOUT}

    last_exc = None
    for attempt in range(MAX_RETRIES_PER_PAGE):
        try:
            resp = _SESSION.get(full_url, **kwargs)
            # give up at once on 4xx other than 429; retry 5xx and 429
            if resp.status_code == 429 or resp.status_code >= 500:
                last_exc = requests.HTTPError(
                    f"HTTP {resp.status_code}", response=resp
                )
            elif resp.status_code >= 400:
                resp.raise_for_status()  # raises for the 4xx
                return _loads(resp)
            else:
                return _loads(resp)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_exc = e
        except ValueError as e:
            # the JSON did not parse; the response is broken, so no retry
            raise

        # retry, unless that was the last try
        if attempt < MAX_RETRIES_PER_PAGE - 1:
            # Wait 2s, 6s, then 15s. That has to outlast the ~30s after wake-up
            # when DNS and WiFi are not ready. The old 0.5 to 4s waits all
            # failed in outages like the one on 2026-07-06.
            sleep_s = (2.0, 6.0, 15.0)[min(attempt, 2)]
            # a 429 may carry a Retry-After header; honour it
            if isinstance(last_exc, requests.HTTPError) and last_exc.response is not None:
                retry_after = last_exc.response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    sleep_s = max(sleep_s, float(retry_after))
            print(f"    retry {ticker}: try {attempt+1} failed, waiting {sleep_s:.1f}s: "
                  f"{type(last_exc).__name__}", flush=True)
            time.sleep(sleep_s)

    raise last_exc


def _fmt_money(amount: float) -> str:
    """Format dollars in billions (B), millions (M) or thousands (K)."""
    if abs(amount) >= 1e9:
        return f"${amount/1e9:.2f}B"
    elif abs(amount) >= 1e6:
        return f"${amount/1e6:.1f}M"
    else:
        return f"${amount/1e3:.0f}K"


# ============ Stage 1: trades for the whole watchlist, in parallel time windows ============
def _new_stats(ticker: str) -> dict:
    return {
        "ticker": ticker,
        "total_volume": 0,
        "total_notional": 0.0,
        "total_trade_count": 0,
        "dark_volume": 0,
        "dark_notional": 0.0,
        "dark_trade_count": 0,
        "dark_block_count": 0,        # number of blocks
        "dark_block_notional": 0.0,   # dollar total of the blocks
        "block_trades": [],           # (ts, size, price) of each block, for the second stage
        "pages": 0,
    }


def _fetch_trades_window(ticker: str, start_iso: str, end_iso: str, api_key: str) -> dict:
    """Fetch and add up the trades of one time window.

    A failure is raised to run_scan, which marks the whole ticker as an error.
    One bad window never produces a partial day."""
    url = f"https://api.polygon.io/v3/trades/{ticker}"
    params = {
        "timestamp.gte": start_iso,
        "timestamp.lt":  end_iso,
        "limit": TRADES_LIMIT,
        "order": "asc",
        "apiKey": api_key,
    }
    stats = _new_stats(ticker)
    next_url = None
    while True:
        data = _fetch_page(url, params, next_url, api_key, ticker)

        for t in data.get("results", []):
            size  = t.get("size", 0)
            price = t.get("price", 0.0)
            exch  = t.get("exchange")
            trf_id = t.get("trf_id")
            notional = size * price

            stats["total_volume"]      += size
            stats["total_notional"]    += notional
            stats["total_trade_count"] += 1

            if (exch == FINRA_EXCHANGE_ID) and (trf_id is not None):
                stats["dark_volume"]      += size
                stats["dark_notional"]    += notional
                stats["dark_trade_count"] += 1
                if notional >= BLOCK_TRADE_NOTIONAL:
                    # (the private source filters some prints out here)
                    stats["dark_block_count"]    += 1
                    stats["dark_block_notional"] += notional
                    # participant_timestamp is closer to when the trade
                    # happened. A TRF may report up to 10s late, and the SIP
                    # timestamp comes at the very end of that chain.
                    ts = t.get("participant_timestamp") or t.get("sip_timestamp")
                    if ts is not None:
                        stats["block_trades"].append((ts, size, price))

        next_url = data.get("next_url")
        stats["pages"] += 1
        if not next_url or stats["pages"] >= MAX_PAGES_PER_TICKER_TRADES:
            break
    return stats


def _merge_stats(dst: dict, src: dict) -> None:
    """Window totals only ever add, so merging them equals one serial fetch."""
    for k in ("total_volume", "total_notional", "total_trade_count",
              "dark_volume", "dark_notional", "dark_trade_count",
              "dark_block_count", "dark_block_notional", "pages"):
        dst[k] += src[k]
    dst["block_trades"].extend(src["block_trades"])


def _finalize_stats(stats: dict) -> dict:
    """Once every window is merged, work out the ratio fields."""
    tv  = stats["total_volume"]
    tn  = stats["total_notional"]
    dv  = stats["dark_volume"]
    dn  = stats["dark_notional"]
    stats["dark_ratio"]         = dv / tv if tv else 0.0
    stats["dark_pct_dollar"]    = dn / tn if tn else 0.0   # dark-pool dollars as a share of all dollars traded
    stats["block_count"]        = stats["dark_block_count"]
    stats["block_notional"]     = stats["dark_block_notional"]
    stats["block_notional_pct"] = stats["dark_block_notional"] / dn if dn else 0.0
    return stats


# ============ Entry point ============
def run_scan(watchlist_path, date_str: str | None = None, progress=None) -> dict:
    api_key = _load_api_key()
    watchlist = _load_watchlist(watchlist_path)
    if date_str is None:
        date_str = _scan_target_date()
        # check the first two tickers traded that day, otherwise step back a trading day
        date_str = _resolve_scan_date(date_str, watchlist, api_key)

    print(f"  scan date {date_str}  |  tickers {len(watchlist)}  |  block = ${BLOCK_TRADE_NOTIONAL/1e6:.1f}M or more")

    windows = _session_windows(date_str)
    print(f"\n  -- stage 1: trades ({MAX_WORKERS_STAGE1} workers, "
          f"{len(windows)} parallel time windows per ticker) --")
    all_stats = []
    errors = []
    t1_start = time.time()

    merged_stats = {t: _new_stats(t) for t in watchlist}
    failed = {}                                  # ticker -> first error
    done_windows = {t: 0 for t in watchlist}
    done_tickers = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_STAGE1) as pool:
        futures = {
            pool.submit(_fetch_trades_window, t, s, e, api_key): t
            for t in watchlist for (s, e) in windows
        }
        for fut in as_completed(futures):
            ticker = futures[fut]
            try:
                _merge_stats(merged_stats[ticker], fut.result())
            except requests.RequestException as e:
                failed.setdefault(ticker, f"HTTP: {e}")
            except ValueError as e:
                failed.setdefault(ticker, f"JSON: {e}")
            done_windows[ticker] += 1
            if done_windows[ticker] < len(windows):
                continue
            # every window of this ticker is in: print its one summary line
            done_tickers += 1
            if progress:
                progress(done_tickers, len(watchlist), ticker)   # per-ticker progress for the dashboard
            if ticker in failed:
                print(f"    [{done_tickers:>3}/{len(watchlist)}] {ticker:<6} FAILED {failed[ticker][:150]}")
                errors.append((ticker, failed[ticker]))
                continue
            r = _finalize_stats(merged_stats[ticker])
            bc = r.get("block_count", 0)
            bn = r.get("block_notional", 0)
            dn = r.get("dark_notional", 0)
            tn = r.get("total_notional", 0)
            dark_pct = r.get("dark_pct_dollar", 0) * 100
            flag = f"  -> stage 2 ({bc} blocks, {_fmt_money(bn)})" if bc >= MIN_BLOCK_COUNT_TRIGGER else ""
            print(
                f"    [{done_tickers:>3}/{len(watchlist)}] {ticker:<6} ok "
                f"traded {_fmt_money(tn):<8s} "
                f"dark {_fmt_money(dn):<8s} ({dark_pct:>2.0f}%) "
                f"blocks {bc:>3}/{_fmt_money(bn):<7s}{flag}"
            )
            all_stats.append(r)

    t1_elapsed = time.time() - t1_start
    signal_tickers = [
        s["ticker"] for s in all_stats
        if s.get("block_count", 0) >= MIN_BLOCK_COUNT_TRIGGER
    ]
    print(
        f"\n  stage 1 done in {t1_elapsed:.1f}s  |  "
        f"scanned {len(all_stats)}  |  failed {len(errors)}  |  "
        f"{len(signal_tickers)} tickers with {MIN_BLOCK_COUNT_TRIGGER}+ blocks"
    )
    if signal_tickers:
        print(f"  -> {', '.join(signal_tickers)}")

    # The private source carries on from here into the second stage and returns
    # labelled signals. This copy stops and returns what stage 1 collected.
    return {
        "scanner_name": "DARK",
        # The trading day actually scanned. On a weekend or holiday that is an
        # earlier day than the one the scan ran on, and the net-inflow timeline
        # files the result under this date.
        "date": date_str,
        "stats": all_stats,
        "signal_tickers": signal_tickers,
        "ticker_count": len(watchlist),
        # Tickers whose fetch failed in stage 1. A backfill uses this to tell
        # "the scan failed" apart from "there were no blocks".
        "failed_tickers": sorted(failed),
    }


# ============ Run on its own ============
if __name__ == "__main__":
    wl_arg   = sys.argv[1] if len(sys.argv) > 1 else SOURCE_DIR / "watchlist.txt"
    date_arg = sys.argv[2] if len(sys.argv) > 2 else None
    run_scan(wl_arg, date_arg)
