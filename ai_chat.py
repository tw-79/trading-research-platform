"""Portfolio chat on the Claude API. The model gets read-only tools and cannot trade.

Trimmed from the private source. The system prompt is not included, some
tools are left out and the tool descriptions are shortened.
"""
import json
from datetime import datetime, timedelta

import anthropic

import config
import earnings
import broker as st
import market
import risk
import scanner

SYSTEM = "(system prompt not included in this repo)"

# Read-only tools exposed to the model.
TOOLS = [
    {
        "name": "get_current_holdings",
        "description": "Get the user's current positions with cost basis, price, "
                       "market value, unrealized gain/loss and cash, plus today's "
                       "per-position gain, portfolio weight %, allocation "
                       "(positions/cash %), value-weighted beta, concentration "
                       "(top-3 weight, effective N), theme exposure and "
                       "manually-set earnings dates.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_portfolio_history",
        "description": "Daily account-value series for the last N days, flow-"
                       "adjusted: history is re-anchored to the current flow "
                       "level (points before a deposit/withdrawal are shifted "
                       "by it), so day-over-day moves reflect performance and "
                       "recent values match the broker. cumulative_pnl in "
                       "get_current_holdings follows the same rule: value minus "
                       "the inception anchor minus net deposits/withdrawals "
                       "since inception (flows auto-detected from broker "
                       "activities); its % is Modified Dietz. "
                       "Deposits/withdrawals are never P&L.",
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "How many days back."}
            },
        },
    },
    {
        "name": "get_risk_metrics",
        "description": "Portfolio risk & performance: current and max drawdown "
                       "(with peak/trough dates), annualized volatility, Sharpe "
                       "(rf from config, default 4%), total return vs QQQ over the "
                       "same window + simple alpha, plus beta, concentration and "
                       "theme exposure. Use for any risk / drawdown / performance "
                       "/ diversification question.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_scan_signals",
        "description": "Get the latest technical-scan signals (EMA / RSI / MACD "
                       "divergence / dark-pool flow) per ticker. scope='holdings' "
                       "returns signals on the user's held tickers; scope='full' "
                       "returns the full watchlist scan plus a written market "
                       "report. Optionally filter to one ticker. See the system "
                       "prompt for the signal field schema. If it returns an error, "
                       "the relevant scan has not been run yet.",
        "input_schema": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["holdings", "full"],
                    "description": "'holdings' for held tickers, 'full' for the watchlist scan.",
                },
                "ticker": {
                    "type": "string",
                    "description": "Optional: only return this ticker's signals.",
                },
            },
        },
    },
    {
        "name": "get_macro_news",
        "description": "Latest macro / international news: rates & the Fed, "
                       "inflation, the US dollar, gold, oil & energy, China & "
                       "tariffs, emerging markets, broad-market risk, sourced "
                       "from macro proxy ETFs (SPY/QQQ/TLT/UUP/GLD/USO/FXI/EEM). "
                       "Each item has title, macro_labels, sentiment, publisher "
                       "and published. Use for any question about the macro "
                       "backdrop or how it tilts risk for the portfolio.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


def _user():
    u = config.load_user()
    if not u:
        raise RuntimeError("Not connected yet. Run: python connect.py")
    return u["userId"], u["userSecret"]


def _merge_signals(*payloads):
    """Merge per-ticker signal dicts from multiple scan-cache files."""
    out = {}
    for p in payloads:
        for ticker, sig in (p.get("merged") or {}).items():
            out.setdefault(ticker, {}).update(sig)
    # Each cache's indicator_count only counts its own scanners (the dark-only
    # scan always says 1). The merged value has to be recomputed over the
    # union, or the model is told fewer indicators agree than really do.
    for sig in out.values():
        sig["indicator_count"] = sum(
            1 for k in ("ema", "rsi", "macd", "dark", "vam") if k in sig
        )
    return out


def _dark_stale(sig_at, dark_at):
    """If the dark-pool cache is more than 1 trading day older than the
    technical-signal cache, return a warning string. Otherwise None.

    The dark-pool scan is slow and can be cancelled or fail on its own, and a
    failed scan does not overwrite the old cache. With a single timestamp,
    last week's dark-pool data would pass as today's. Trading days here only
    skip weekends, like the project's other date estimates. If a timestamp
    cannot be parsed, no warning is given: a missing warning is better than a
    false one."""
    try:
        da = datetime.fromisoformat(sig_at).date()
        db = datetime.fromisoformat(dark_at).date()
    except (TypeError, ValueError):
        return None
    gap, d = 0, db
    while d < da:
        d += timedelta(days=1)
        if d.weekday() < 5:
            gap += 1
    if gap <= 1:
        return None
    return (f"Dark-pool cache was generated on {db.isoformat()}, {gap} trading days "
            "behind the technical signals. The dark fields are old data and do "
            "not describe current activity.")


def _scan_signals(scope, ticker=None):
    """Read the latest cached scan(s) and return per-ticker signals.

    'holdings' merges the EMA/RSI/MACD scan with the dark-pool scan. 'full'
    reads the single watchlist-scan file and its written market report."""
    if scope == "holdings":
        a = scanner.latest("holdings") or {}
        b = scanner.latest("holdings_dark") or {}
        if not a and not b:
            return {"error": "No holdings scan yet. Ask the user to run the "
                             "holdings scan (the refresh button on the dashboard)."}
        payload = {
            "scope": "holdings",
            "generated_at": a.get("generated_at") or b.get("generated_at"),
            # The two caches refresh independently, so each reports its own
            # timestamp. One timestamp at the top would hide a stale dark cache.
            "signals_generated_at": a.get("generated_at"),
            "dark_generated_at": b.get("generated_at"),
            "signals": _merge_signals(a, b),
        }
        stale = _dark_stale(a.get("generated_at"), b.get("generated_at"))
        if stale:
            payload["dark_stale"] = stale
    else:
        f = scanner.latest("full")
        if not f:
            return {"error": "No full scan yet. Ask the user to run the full "
                             "scan from the sidebar."}
        payload = {
            "scope": "full",
            "generated_at": f.get("generated_at"),
            "signals": f.get("merged") or {},
        }
        # The written market report is large. Include it only for the overview
        # (no ticker filter), where it is most useful.
        if not ticker and f.get("ai_report"):
            payload["market_report"] = f["ai_report"]

    if ticker:
        t = ticker.upper()
        sigs = payload.get("signals", {})
        payload["signals"] = {t: sigs[t]} if t in sigs else {}
        if t not in sigs:
            payload["note"] = (f"{t} has no scan signals (it didn't trigger any, "
                               f"or isn't in this scan's ticker list).")
    return payload


def _run_tool(name, args):
    if name == "get_scan_signals":
        return json.dumps(
            _scan_signals(args.get("scope", "full"), args.get("ticker")),
            ensure_ascii=False,
        )
    uid, secret = _user()
    if name == "get_current_holdings":
        # Same enrichment as the web holdings endpoint (today's gain, beta,
        # weights, themes). It is cached per day, so usually free after the
        # first load.
        d = market.enrich_holdings(st.get_holdings(uid, secret))
        try:
            d["earnings"] = earnings.upcoming()
        except Exception:
            pass
        return json.dumps(d, ensure_ascii=False)
    if name == "get_portfolio_history":
        # The real flow-adjusted broker series. The zero prefix is the days
        # before the account existed.
        series = [
            {"date": p["date"], "total_value": round(p["total_value"], 2)}
            for p in risk.adjusted_series(uid, secret)
            if (p.get("raw_value") or 0) > 0
        ]
        # days: the schema means "the last N days", default 90. Missing,
        # invalid, 0 and negative all take the default. A 0 must not slide
        # through [-0:] and return the whole series. Falsy does not mean
        # "everything", so it is pinned down here.
        try:
            days = int(args.get("days") or 0)
        except (TypeError, ValueError):
            days = 0
        return json.dumps(series[-(days if days > 0 else 90):])
    if name == "get_risk_metrics":
        payload = risk.snapshot(uid, secret)
        try:  # concentration, themes and beta come from the enriched holdings
            h = market.enrich_holdings(st.get_holdings(uid, secret))
            payload["beta"] = h.get("beta")
            payload["positions_pct"] = h.get("positions_pct")
            payload["cash_pct"] = h.get("cash_pct")
            payload["concentration"] = h.get("concentration")
            payload["themes"] = h.get("themes")
        except Exception:
            pass
        return json.dumps(payload, ensure_ascii=False)
    if name == "get_macro_news":
        feed = market.get_macro_news()
        # Trim the payload the model sees: drop long descriptions, cap the count.
        slim = [{k: n.get(k) for k in
                 ("title", "macro_labels", "sentiment",
                  "sentiment_reasoning", "publisher", "published")}
                for n in feed[:35]]
        return json.dumps(slim, ensure_ascii=False)
    return f"Unknown tool: {name}"


def chat(messages, focus=None):
    """messages: list of {role, content} (content is plain text). Returns the reply text.

    focus: optional ticker the user is currently viewing on the stock detail
    page. It goes in as a separate system block so the main block stays
    cacheable."""
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY,
                                 timeout=180.0, max_retries=1)
    convo = list(messages)
    system = [{"type": "text", "text": SYSTEM,
               "cache_control": {"type": "ephemeral"}}]
    if focus:
        system.append({"type": "text", "text":
                       f"CURRENT CONTEXT: the user is on the stock detail page for "
                       f"{str(focus).upper()}. Unless they clearly ask about something "
                       f"else, interpret questions as being about this ticker and pull "
                       f"its signals/plan/holdings data proactively."})

    # Hard cap on tool-use rounds, so a misbehaving model cannot loop the API
    # (and the cost) forever. Normal conversations finish in 1 to 3 rounds.
    for _ in range(10):
        resp = client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=16000,  # includes thinking tokens; keep headroom so replies are not cut off
            thinking={"type": "adaptive"},
            system=system,
            tools=TOOLS,
            messages=convo,
        )

        if resp.stop_reason == "tool_use":
            # Keep the assistant turn, including its thinking and tool_use blocks.
            convo.append({"role": "assistant", "content": resp.content})
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    # One failed tool must not turn the whole round into a
                    # 500. The failure goes back to the model as an is_error
                    # tool result. The model explains it or tries another
                    # route, and the loop carries on under the same 10-round
                    # cap.
                    try:
                        content = _run_tool(block.name, block.input)
                        results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": content,
                        })
                    except Exception as e:
                        results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": f"tool_failed: {type(e).__name__}: {config.redact(e)[:200]}",
                            "is_error": True,
                        })
            convo.append({"role": "user", "content": results})
            continue

        text = "".join(b.text for b in resp.content if b.type == "text")
        # If max_tokens runs out inside thinking, there is no reply text at
        # all. The front end would show an empty string as an error, so return
        # a short message.
        return text.strip() or "(No reply text was generated this time. Please ask again.)"

    # The round cap was reached without a final answer.
    return "(Stopped: the tool-call round limit was reached. Try again or rephrase.)"
