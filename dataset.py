"""dataset.py: a daily record of everything the dashboard sees, kept as a
labelled dataset (started 2026-07-21).

Each day's data goes into one SQLite database (dataset.db, not in git) so that
backtests, threshold tuning and model training can read it later. The main
table:

  ticker_days  one row per ticker per day with every feature: adjusted OHLCV,
               indicator values computed here (distance to the 20, 50, 100
               and 200-day EMA, RSI14, MACD with signal line and histogram),
               the scanners' signal text, dark-pool numbers, portfolio weight,
               and forward-return labels (fwd 1, 3, 5 and 10 days)

When a day is recorded: on a manual scan, or automatically on the first full
scan after 13:05 PT (the close plus 5 minutes of grace, the cutoff the whole
site uses). Once per trading day. A later scan the same day does not overwrite
it. First wins here, on purpose, where the scan archive is last wins. A scan
the next morning that covers the previous trading day also counts, and fills
that day's gap.

The indicators are computed here from adjusted daily bars, because the
scanners only output signals that fired and never the raw values for tickers
that did not. EMA uses standard smoothing, RSI14 is Wilder's, MACD is 12/26/9.
They may differ slightly from the scanners' formulas. For a training set,
being consistent with itself matters more than matching the scanners.

Standard library and sqlite3 only. It runs in the web process: a hook in
scanner.py starts record_scan in a daemon thread. Best effort: a failure in
one part loses that part and nothing is raised to the caller.

Trimmed from the private source. The other tables (market context, journal,
trades) and the code that writes the signal columns are not in this file.
"""
from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import config

DB = config.BASE_DIR / "dataset.db"
_lock = threading.Lock()      # within the one process, stops the scheduled hook and a manual run from writing at once
_ET = ZoneInfo("America/New_York")

# Fixed start date for daily bars (changed in review, 2026-07-22). The old
# rolling 620-day window had two faults. First, EMA200 did not have enough
# warm-up, and rows at the edge were still about 90% the SMA seed. Second, the
# same date was recomputed every night from a shorter and shorter history, so
# its values could not be reproduced. With a fixed start, the indicators for
# any date are always computed from the same stretch of history. They are
# reproducible and fully converged: starting in 2023, a row from 2025-09 has
# about 680 bars of warm-up.
_BARS_FROM = "2023-01-01"
_WARMUP = 500                 # indicator warm-up: the first N bars are not stored (relaxed for newly listed tickers)


# ---------- schema ----------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ticker_days (
  date TEXT NOT NULL, ticker TEXT NOT NULL,
  o REAL, h REAL, l REAL, c REAL, v REAL, prev_c REAL, ret1 REAL,
  ema20 REAL, ema50 REAL, ema100 REAL, ema200 REAL,
  dist20 REAL, dist50 REAL, dist100 REAL, dist200 REAL,
  rsi14 REAL, macd REAL, macd_sig REAL, macd_hist REAL,
  ema_signal TEXT, rsi_signal TEXT, macd_signal TEXT, vam_signal TEXT,
  dark_type TEXT, dark_net REAL, dark_buy REAL, dark_sell REAL,
  dark_buy_ratio REAL, dark_blocks INTEGER,
  dark_notional REAL, dark_ratio REAL, dark_hard_pct REAL,
  vam_pressure REAL, held INTEGER, weight_pct REAL,
  fwd1 REAL, fwd3 REAL, fwd5 REAL, fwd10 REAL,
  scan_json TEXT,
  PRIMARY KEY (date, ticker)
);
CREATE TABLE IF NOT EXISTS market_days (
  date TEXT PRIMARY KEY,
  scan_started TEXT, scan_generated TEXT, recorded_at TEXT
);
"""


def _conn():
    cx = sqlite3.connect(DB, timeout=30)
    cx.executescript(_SCHEMA)
    return cx


# ---------- Indicators (standard formulas, standard library) ----------

def _ema_series(vals, n):
    if len(vals) < n:
        return [None] * len(vals)
    out = [None] * (n - 1)
    seed = sum(vals[:n]) / n
    out.append(seed)
    k = 2 / (n + 1)
    e = seed
    for v in vals[n:]:
        e = v * k + e * (1 - k)
        out.append(e)
    return out


def _rsi_series(closes, n=14):
    """Wilder RSI."""
    if len(closes) <= n:
        return [None] * len(closes)
    out = [None] * n
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    ag, al = gains / n, losses / n
    out.append(100 - 100 / (1 + ag / al) if al else 100.0)
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (n - 1) + max(d, 0)) / n
        al = (al * (n - 1) + max(-d, 0)) / n
        out.append(100 - 100 / (1 + ag / al) if al else 100.0)
    return out


def _macd_series(closes):
    e12 = _ema_series(closes, 12)
    e26 = _ema_series(closes, 26)
    macd = [a - b if a is not None and b is not None else None
            for a, b in zip(e12, e26)]
    valid = [m for m in macd if m is not None]
    sig_valid = _ema_series(valid, 9)
    sig = [None] * (len(macd) - len(sig_valid)) + sig_valid
    hist = [m - s if m is not None and s is not None else None
            for m, s in zip(macd, sig)]
    return macd, sig, hist


# ---------- Watchlist and bars ----------

def _watchlist():
    """The watchlist the full scan uses. Returns [] if it cannot be read."""
    try:
        p = config.SCANNER_DIR / "source" / "watchlist.txt"
        tks = []
        for line in p.read_text(encoding="utf-8").splitlines():
            t = line.split("#")[0].strip().upper()
            if t and t not in tks:
                tks.append(t)
        if tks:
            return tks
    except OSError:
        pass
    return []


def _session_complete(date_str):
    """Has that day's regular session closed (16:05 ET, with the grace period)?

    An intraday half bar must not be stored. Today's "close" would be a
    morning price, and the forward labels computed from it would stay wrong
    for good (rated critical in review)."""
    try:
        base = datetime.strptime(date_str, "%Y-%m-%d")
        return datetime.now(_ET) >= base.replace(hour=16, minute=5, tzinfo=_ET)
    except ValueError:
        return False


def _fetch_bars(ticker):
    import market
    to = datetime.now().strftime("%Y-%m-%d")
    bars = market._fetch_daily_bars(ticker, _BARS_FROM, to)
    # keep closed bars only (only the last one can be an intraday half bar)
    while bars and not _session_complete(bars[-1]["date"]):
        bars.pop()
    # Splice guard (added in review, 2026-07-28). When a ticker symbol is
    # reused, Polygon joins two different securities into one series. SPCX
    # went straight from a $22 ETF (last bar 04-06) to a $161 new listing
    # (from 06-12). That produced a fake +632% forward label and corrupted the
    # EMAs for months. A jump of more than 3x between consecutive closes is
    # treated as a break, and only the series after the last break is kept. A
    # real stock rarely triples in a day, and a wrong cut only shortens the
    # indicator warm-up. The labels are not affected.
    cut = 0
    for i in range(1, len(bars)):
        p, c = bars[i - 1]["c"], bars[i]["c"]
        if p and c and (c / p > 3 or c / p < 1 / 3):
            cut = i
    return bars[cut:] if cut else bars


def _upsert_indicator_rows(cx, ticker, bars):
    """Adjusted OHLCV and indicator values -> ticker_days. Only the price and
    indicator columns are written. The signal and label columns are left alone."""
    closes = [b["c"] for b in bars]
    e20 = _ema_series(closes, 20)
    e50 = _ema_series(closes, 50)
    e100 = _ema_series(closes, 100)
    e200 = _ema_series(closes, 200)
    rsi = _rsi_series(closes)
    macd, msig, mhist = _macd_series(closes)
    # A newly listed ticker, or one with a short history, gets a shorter
    # warm-up: keep at least the last ~250 bars (a year) and use whatever
    # history there is.
    skip_n = min(_WARMUP, max(0, len(bars) - 250))
    rows = []
    for i, b in enumerate(bars):
        if i < skip_n:
            continue
        prev_c = closes[i - 1] if i else None
        d = lambda e: (b["c"] / e[i] - 1) if e[i] else None
        rows.append((
            b["date"], ticker, b["o"], b["h"], b["l"], b["c"], b["v"],
            prev_c, (b["c"] / prev_c - 1) if prev_c else None,
            e20[i], e50[i], e100[i], e200[i],
            d(e20), d(e50), d(e100), d(e200),
            rsi[i], macd[i], msig[i], mhist[i],
        ))
    cx.executemany("""
        INSERT INTO ticker_days (date, ticker, o, h, l, c, v, prev_c, ret1,
            ema20, ema50, ema100, ema200, dist20, dist50, dist100, dist200,
            rsi14, macd, macd_sig, macd_hist)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(date, ticker) DO UPDATE SET
            o=excluded.o, h=excluded.h, l=excluded.l, c=excluded.c, v=excluded.v,
            prev_c=excluded.prev_c, ret1=excluded.ret1,
            ema20=excluded.ema20, ema50=excluded.ema50,
            ema100=excluded.ema100, ema200=excluded.ema200,
            dist20=excluded.dist20, dist50=excluded.dist50,
            dist100=excluded.dist100, dist200=excluded.dist200,
            rsi14=excluded.rsi14, macd=excluded.macd,
            macd_sig=excluded.macd_sig, macd_hist=excluded.macd_hist
    """, rows)


def _refresh_indicators(cx, tickers, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fetched = list(ex.map(_fetch_bars, tickers))
    n = 0
    for tk, bars in zip(tickers, fetched):
        if bars:
            _upsert_indicator_rows(cx, tk, bars)
            n += 1
    return n


# ---------- Signal columns ----------

def _apply_scan_signals(cx, data, trade_date):
    """Not included in this repo.

    In the private source this writes each scanner's signal for the day into
    the signal columns of ticker_days and returns how many tickers it wrote."""
    raise NotImplementedError


def _apply_market_day(cx, trade_date, data, started_iso):
    """Not included in this repo.

    In the private source this writes the day's row in market_days. Passing
    started_iso=None leaves scan_started as NULL, which keeps the day's slot
    open."""
    raise NotImplementedError


# ---------- Forward-return labels ----------

def _backfill_labels(cx):
    """Returns over the next 1, 3, 5 and 10 trading days (adjusted close).
    Every recording run fills in whichever labels can now be computed.

    Row order is trading-day order, but a ticker can have a gap: row i+k may
    be months later if the ticker left the watchlist and came back. When the
    calendar span is more than k*4+6 days, the label is left empty."""
    n = 0
    for (tk,) in cx.execute("SELECT DISTINCT ticker FROM ticker_days").fetchall():
        rows = cx.execute("SELECT date, c FROM ticker_days WHERE ticker=? "
                          "AND c IS NOT NULL ORDER BY date", (tk,)).fetchall()
        need = cx.execute("SELECT date FROM ticker_days WHERE ticker=? AND c IS NOT NULL "
                          "AND fwd10 IS NULL ORDER BY date", (tk,)).fetchall()
        idx = {r[0]: i for i, r in enumerate(rows)}
        for (d,) in need:
            i = idx.get(d)
            if i is None:
                continue
            c0 = rows[i][1]
            d0 = datetime.strptime(d, "%Y-%m-%d")
            upd = {}
            for k, col in ((1, "fwd1"), (3, "fwd3"), (5, "fwd5"), (10, "fwd10")):
                j = i + k
                if j < len(rows) and c0:
                    span = (datetime.strptime(rows[j][0], "%Y-%m-%d") - d0).days
                    if span <= k * 4 + 6:
                        upd[col] = rows[j][1] / c0 - 1
            if upd:
                sets = ", ".join(f"{c}=?" for c in upd)
                cx.execute(f"UPDATE ticker_days SET {sets} WHERE date=? AND ticker=?",
                           (*upd.values(), d, tk))
                n += 1
    return n


# ---------- Entry points ----------

def _log(msg):
    try:
        import activity
        activity.log("dataset", msg)
    except Exception:
        pass


def record_scan(data, started_local, manual=False):
    """Entry point for the hook in scanner.py (runs in a daemon thread).

    It decides for itself whether the scan qualifies: the first one after
    13:05, or a next-day catch-up. manual=True skips the 13:05 rule, because
    an explicit manual record is the owner's own call. The first-wins check
    still applies."""
    try:
        with _lock:
            _record_scan(data, started_local, manual=manual)
    except Exception as e:
        _log(f"dataset record failed: {e}")


def _record_scan(data, started_local, manual=False):
    dark = next((r for r in data.get("scanner_results") or []
                 if isinstance(r, dict) and r.get("scanner_name") == "DARK"), {})
    trade_date = (dark.get("date") or str(data.get("generated_at") or ""))[:10]
    if not trade_date:
        return
    if isinstance(started_local, datetime):
        started_iso = started_local.isoformat(timespec="seconds")
        started_dt = started_local
    else:
        started_iso = str(started_local)
        try:
            started_dt = datetime.fromisoformat(started_iso)
        except ValueError:
            started_dt = datetime.now()

    prior_session = trade_date < started_dt.strftime("%Y-%m-%d")
    after_close = (started_dt.hour, started_dt.minute) >= (13, 5)
    if not (after_close or prior_session or manual):
        return                      # intraday scans stay out of the training set
    if manual and not _session_complete(trade_date):
        _log("manual record refused: that trading day has not closed, and "
             "first-wins would keep the half day of data for good")
        return
    cx = _conn()
    try:
        cur = cx.execute("SELECT scan_started FROM market_days WHERE date=?",
                         (trade_date,)).fetchone()
        if cur and cur[0]:
            return                  # the day already has a record: keep the first one after 13:05
        tks = _watchlist() or sorted({str(s.get("ticker") or "").upper()
                                      for r in data.get("scanner_results") or []
                                      for s in (r.get("signals") or [])
                                      if isinstance(s, dict)} - {""})
        # A held ticker may not be on the watchlist. Refresh those too, or
        # their rows would have no price or indicator features.
        try:
            import broker as st
            user = config.load_user()
            if user:
                h = st.get_holdings(user["userId"], user["userSecret"])
                held = [str(p.get("symbol") or "").upper()
                        for p in h.get("positions") or []]
                tks = list(dict.fromkeys(tks + [t for t in held if t]))
        except Exception:
            pass
        got = _refresh_indicators(cx, tks)
        nsig = _apply_scan_signals(cx, data, trade_date)
        # An empty record must not take the first-wins slot. On a transient
        # Polygon or scanner failure, got or nsig is 0. If scan_started were
        # stamped anyway, the check above would turn away every rescan and
        # every manual record for that day. scan_started stays NULL, the slot
        # counts as free, and a later complete record can still be stored.
        complete = got > 0 and nsig > 0
        if not complete:
            _log(f"dataset {trade_date} record incomplete (indicators for {got} tickers, "
                 f"signals for {nsig}): the day's slot stays open for a rescan or a manual record")
        _apply_market_day(cx, trade_date, data, started_iso if complete else None)
        # (the private source also syncs the journal and trade tables here)
        nl = _backfill_labels(cx)
        cx.commit()
        _log(f"dataset recorded {trade_date}: indicators for {got} tickers, "
             f"signals for {nsig}, labels filled on {nl} rows")
    finally:
        cx.close()


def status():
    cx = _conn()
    try:
        out = {}
        for t in ("ticker_days", "market_days"):
            out[t] = cx.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        r = cx.execute("SELECT MIN(date), MAX(date) FROM ticker_days").fetchone()
        out["date_range"] = list(r)
        r = cx.execute("SELECT COUNT(*) FROM market_days WHERE scan_started IS NOT NULL").fetchone()
        out["scan_days"] = r[0]
        r = cx.execute("SELECT COUNT(*) FROM ticker_days WHERE fwd10 IS NOT NULL").fetchone()
        out["labeled_rows"] = r[0]
        out["db_mb"] = round(DB.stat().st_size / 1e6, 1) if DB.exists() else 0
        return out
    finally:
        cx.close()
