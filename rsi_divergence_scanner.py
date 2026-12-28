"""
RSI Divergence Scanner (Daily) - Polygon API
============================================

Reproduces the RSI divergence logic of a TradingView Pine Script:
  - RSI with Wilder smoothing
  - Pivot lows on RSI, with a lookback on each side (lbL, lbR)
  - Distance filter: the two pivots are rangeLower to rangeUpper bars apart
  - Bullish divergence: price[curr] < price[prev]  AND  rsi[curr] > rsi[prev]
  - A signal is confirmed lbR bars after the pivot (pass 1)
  - A new pivot today that is not confirmed yet (pass 2) is also reported,
    marked "unconfirmed today"

Bearish divergence is the mirror image on pivot highs.

The setting values are not in this repo. This copy reads them from a local
file.

Runs on its own, or the main scan calls it through run_scan(watchlist_path).
Field names and messages are translated from the Chinese in the private
source.
"""

import os
import sys
import json
import time
import csv
from datetime import date, datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import numpy as np

os.chdir(Path(__file__).parent)
sys.path.insert(0, str(Path(__file__).parent))
import fetch_util  # noqa: E402


# ============================================================================
# ====== Paths ===============================================================
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
SOURCE_DIR   = PROJECT_ROOT / "source"

API_KEY_PATH = SOURCE_DIR / "Polygon_api_key.txt"
DEFAULT_WATCHLIST_PATH = SOURCE_DIR / "watchlist.txt"
SETTINGS_PATH = SOURCE_DIR / "scanner_settings.json"   # private settings, not in this repo

OUTPUT_DIR = Path(__file__).parent / "divergence_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# ====== Settings ============================================================
# ============================================================================

def load_settings(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        sys.exit(f"Error: settings file not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


_SETTINGS = load_settings(SETTINGS_PATH)

SIGNAL_WITHIN_BARS = _SETTINGS["signal_within_bars"]   # only show signals confirmed within the last N days

RSI_LEN     = _SETTINGS["rsi_len"]
LB_L        = _SETTINGS["lb_l"]
LB_R        = _SETTINGS["lb_r"]
RANGE_LOWER = _SETTINGS["range_lower"]
RANGE_UPPER = _SETTINGS["range_upper"]

LOOKBACK_DAYS = 400
TIMEFRAME     = "day"
MAX_WORKERS   = 30
REQUEST_TIMEOUT = 15


# ============================================================================
# ====== Key / Watchlist =====================================================
# ============================================================================

def load_api_key(path: str) -> str:
    p = Path(path)
    if not p.exists():
        sys.exit(f"Error: API key file not found: {path}")
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    sys.exit(f"Error: no key found in {path}.")


POLYGON_API_KEY = load_api_key(API_KEY_PATH)


def read_watchlist(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        sys.exit(f"Error: watchlist file does not exist: {path}")
    tickers = []
    for line in p.read_text(encoding="utf-8").splitlines():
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


# ============================================================================
# ====== Fetching data =======================================================
# ============================================================================

def _as_of_date(as_of):
    """as_of -> date | None. Used to backfill history.

    None means now. A 'YYYY-MM-DD' string, a date or a datetime cuts the daily
    bars off at that day. Every indicator here is causal, so the result on the
    cut-off series is what a scan run that evening would have seen."""
    if as_of is None:
        return None
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    return datetime.strptime(str(as_of)[:10], "%Y-%m-%d").date()


def fetch_polygon_daily(ticker: str, days: int = LOOKBACK_DAYS, as_of=None) -> pd.DataFrame | None:
    """Fetch daily bars.

    A network or HTTP failure is retried with backoff. When the retries run
    out the error is raised, so run_scan counts it as an error and does not
    quietly treat it as "no signal". None is returned only when the data
    really does not exist."""
    end = _as_of_date(as_of) or datetime.now().date()
    start = end - timedelta(days=int(days * 1.6))

    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/{TIMEFRAME}/"
        f"{start.isoformat()}/{end.isoformat()}"
    )
    params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": POLYGON_API_KEY}

    def _pull():
        r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()

    data = fetch_util.with_retry(_pull, ticker)   # a failure is raised to the caller
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        return None

    df = pd.DataFrame(data["results"])
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    df = df.rename(columns={"o": "open", "h": "high", "l": "low",
                            "c": "close", "v": "volume"})
    df = df[["date", "open", "high", "low", "close", "volume"]]
    return df.sort_values("date").reset_index(drop=True)


# ============================================================================
# ====== RSI, pivots and divergence detection (as in the Pine Script) ========
# ============================================================================

def rsi_wilder(close: pd.Series, length: int = RSI_LEN) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def is_pivot_low(series: np.ndarray, idx: int, lbL: int, lbR: int) -> bool:
    if idx - lbL < 0 or idx + lbR >= len(series):
        return False
    val = series[idx]
    if np.isnan(val):
        return False
    for k in range(1, lbL + 1):
        if not (val < series[idx - k]):
            return False
    for k in range(1, lbR + 1):
        if not (val < series[idx + k]):
            return False
    return True


def is_pivot_high(series: np.ndarray, idx: int, lbL: int, lbR: int) -> bool:
    if idx - lbL < 0 or idx + lbR >= len(series):
        return False
    val = series[idx]
    if np.isnan(val):
        return False
    for k in range(1, lbL + 1):
        if not (val > series[idx - k]):
            return False
    for k in range(1, lbR + 1):
        if not (val > series[idx + k]):
            return False
    return True


def find_bullish_divergences(df: pd.DataFrame, lb_r: int = LB_R) -> list[dict]:
    if df is None or len(df) < RSI_LEN + LB_L + lb_r + 5:
        return []

    df = df.copy()
    df["rsi"] = rsi_wilder(df["close"], RSI_LEN)
    rsi = df["rsi"].to_numpy()
    low = df["low"].to_numpy()

    signals = []
    last_pl_rsi = None
    last_pl_price = None
    last_pl_idx = None

    for i in range(LB_L, len(df) - lb_r):
        if not is_pivot_low(rsi, i, LB_L, lb_r):
            continue

        curr_rsi = rsi[i]
        curr_price = low[i]
        curr_idx = i

        if last_pl_idx is not None:
            dist = curr_idx - last_pl_idx
            if RANGE_LOWER <= dist <= RANGE_UPPER:
                if curr_price < last_pl_price and curr_rsi > last_pl_rsi:
                    confirm_idx = curr_idx + lb_r
                    signals.append({
                        "pivot_idx":     curr_idx,
                        "confirm_idx":   confirm_idx,
                        "prev_pivot_date": df["date"].iloc[last_pl_idx],
                        "pivot_date":    df["date"].iloc[curr_idx],
                        "confirm_date":  df["date"].iloc[confirm_idx],
                        "prev_low":      last_pl_price,
                        "curr_low":      curr_price,
                        "prev_rsi":      last_pl_rsi,
                        "curr_rsi":      curr_rsi,
                    })

        last_pl_rsi = curr_rsi
        last_pl_price = curr_price
        last_pl_idx = curr_idx

    return signals


def find_bearish_divergences(df: pd.DataFrame, lb_r: int = LB_R) -> list[dict]:
    """Bearish divergence: on RSI pivot highs, price[curr] > price[prev] AND
    rsi[curr] < rsi[prev]. The mirror image of find_bullish_divergences, using
    the high and pivot highs."""
    if df is None or len(df) < RSI_LEN + LB_L + lb_r + 5:
        return []

    df = df.copy()
    df["rsi"] = rsi_wilder(df["close"], RSI_LEN)
    rsi = df["rsi"].to_numpy()
    high = df["high"].to_numpy()

    signals = []
    last_ph_rsi = None
    last_ph_price = None
    last_ph_idx = None

    for i in range(LB_L, len(df) - lb_r):
        if not is_pivot_high(rsi, i, LB_L, lb_r):
            continue

        curr_rsi = rsi[i]
        curr_price = high[i]
        curr_idx = i

        if last_ph_idx is not None:
            dist = curr_idx - last_ph_idx
            if RANGE_LOWER <= dist <= RANGE_UPPER:
                if curr_price > last_ph_price and curr_rsi < last_ph_rsi:
                    confirm_idx = curr_idx + lb_r
                    signals.append({
                        "pivot_idx":     curr_idx,
                        "confirm_idx":   confirm_idx,
                        "prev_pivot_date": df["date"].iloc[last_ph_idx],
                        "pivot_date":    df["date"].iloc[curr_idx],
                        "confirm_date":  df["date"].iloc[confirm_idx],
                        "prev_high":     last_ph_price,
                        "curr_high":     curr_price,
                        "prev_rsi":      last_ph_rsi,
                        "curr_rsi":      curr_rsi,
                    })

        last_ph_rsi = curr_rsi
        last_ph_price = curr_price
        last_ph_idx = curr_idx

    return signals


def find_unconfirmed_today(df: pd.DataFrame, bearish: bool = False) -> dict | None:
    """Divergence check for today's provisional pivot, which meets the
    left-side condition and has no bar on its right yet to confirm it.

    The reference point has to be the most recent confirmed pivot (full lbR).
    That is the pivot Pine would compare against if tomorrow confirms today.
    An earlier version rescanned the whole history with lb_r=0. That put a
    string of false pivots, which only met the left-side condition, into the
    comparison chain, so today's signal was compared with the wrong reference
    point and signals were missed or mismatched.
    """
    if df is None or len(df) < RSI_LEN + LB_L + LB_R + 5:
        return None

    df = df.copy()
    df["rsi"] = rsi_wilder(df["close"], RSI_LEN)
    rsi = df["rsi"].to_numpy()
    price = (df["high"] if bearish else df["low"]).to_numpy()
    last = len(df) - 1
    is_piv = is_pivot_high if bearish else is_pivot_low

    # today is a provisional pivot (lbR=0: only the left side is checked)
    if not is_piv(rsi, last, LB_L, 0):
        return None
    # the most recent confirmed pivot is the reference
    ref = None
    for j in range(last - 1, LB_L - 1, -1):
        if is_piv(rsi, j, LB_L, LB_R):
            ref = j
            break
    if ref is None:
        return None
    if not (RANGE_LOWER <= (last - ref) <= RANGE_UPPER):
        return None
    if bearish:
        diverges = price[last] > price[ref] and rsi[last] < rsi[ref]
    else:
        diverges = price[last] < price[ref] and rsi[last] > rsi[ref]
    if not diverges:
        return None
    return {
        "pivot_idx":       last,
        "prev_pivot_date": df["date"].iloc[ref],
        "pivot_date":      df["date"].iloc[last],
        "prev_rsi":        rsi[ref],
        "curr_rsi":        rsi[last],
    }


# ============================================================================
# ====== Scanning one ticker =================================================
# ============================================================================

def scan_ticker(ticker: str, as_of=None) -> list[dict]:
    df = fetch_polygon_daily(ticker, as_of=as_of)
    if df is None or len(df) < 50:
        return []

    last_bar = len(df) - 1
    out = []

    # Scan for both bullish and bearish divergence with the same two passes
    # and the same window.
    for finder, direction in ((find_bullish_divergences, "bullish"),
                              (find_bearish_divergences, "bearish")):
        seen_dates = set()

        # Pass 1: confirmed divergences whose confirmation day falls within
        # the last SIGNAL_WITHIN_BARS trading days
        for s in finder(df, lb_r=LB_R):
            bars_ago = last_bar - s["confirm_idx"]
            if SIGNAL_WITHIN_BARS is not None and bars_ago > SIGNAL_WITHIN_BARS:
                continue
            seen_dates.add(s["pivot_date"])
            out.append({
                "ticker":          ticker,
                "direction":       direction,
                "rsi_change":      f"{s['prev_rsi']:.2f} -> {s['curr_rsi']:.2f}",
                "start_date":      s["prev_pivot_date"].strftime("%Y-%m-%d"),
                "divergence_date": s["pivot_date"].strftime("%Y-%m-%d"),
                "status":          "confirmed",
            })

        # Pass 2: today's provisional pivot (unconfirmed), compared with the
        # most recent confirmed pivot
        s = find_unconfirmed_today(df, bearish=(direction == "bearish"))
        if s and s["pivot_date"] not in seen_dates:
            out.append({
                "ticker":          ticker,
                "direction":       direction,
                "rsi_change":      f"{s['prev_rsi']:.2f} -> {s['curr_rsi']:.2f}",
                "start_date":      s["prev_pivot_date"].strftime("%Y-%m-%d"),
                "divergence_date": s["pivot_date"].strftime("%Y-%m-%d"),
                "status":          "unconfirmed today",
            })

    return out


# ============================================================================
# ====== Public interface ====================================================
# ============================================================================

def run_scan(watchlist_path: str | Path, save: bool = True, progress=None,
             as_of=None) -> dict:
    """
    Returns:
        {
            "scanner_name": "RSI",
            "ticker_count": int,
            "signals": [{"ticker", "direction" (bullish/bearish), "rsi_change",
                         "start_date", "divergence_date", "status"}, ...],
            "csv_path": path of the saved CSV
        }
    """
    tickers = read_watchlist(watchlist_path)
    print(f"\n{'-' * 70}")
    print(f"RSI divergence scan started | watchlist: {Path(watchlist_path).name} | {len(tickers)} tickers")
    print(f"   settings: RSI={RSI_LEN}, lbL={LB_L}, distance=[{RANGE_LOWER},{RANGE_UPPER}], "
          f"confirmed in the last {SIGNAL_WITHIN_BARS} days + unconfirmed today")
    print(f"{'-' * 70}")

    hits = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(scan_ticker, t, as_of): t for t in tickers}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            if progress:
                progress(i, len(tickers), t)   # per-ticker progress for the dashboard (optional)
            try:
                results = fut.result()
                for res in results:
                    hits.append(res)
                    print(f"  [hit] {res['ticker']:6s}  {res['direction']}  RSI {res['rsi_change']}  "
                          f"({res['start_date']} -> {res['divergence_date']})  [{res['status']}]")
            except Exception as e:
                print(f"  [error] {t}: {e}")
            if i % 50 == 0:
                print(f"  ...progress {i}/{len(tickers)}")

    elapsed = round(time.time() - t0, 1)
    print(f"\nRSI scan finished in {elapsed} seconds, {len(hits)} signals found")

    csv_path = None
    if hits and save:
        hits.sort(key=lambda x: x["ticker"])
        hits.sort(key=lambda x: x["divergence_date"], reverse=True)

        today_str = datetime.now().strftime("%Y-%m-%d")
        csv_path = str(OUTPUT_DIR / f"{today_str}_rsi_divergence_scan.csv")
        fieldnames = ["ticker", "direction", "rsi_change", "start_date", "divergence_date", "status"]

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for h in hits:
                writer.writerow(h)

        print(f"RSI CSV saved: {csv_path}")

    return {
        "scanner_name": "RSI",
        "ticker_count": len(tickers),
        "signals": hits,
        "csv_path": csv_path,
    }


# ============================================================================
# ====== Run on its own ======================================================
# ============================================================================

def main():
    result = run_scan(DEFAULT_WATCHLIST_PATH)
    if not result["signals"]:
        print("No divergence signals found in the recent window")


if __name__ == "__main__":
    main()
