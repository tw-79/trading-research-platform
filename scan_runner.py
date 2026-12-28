"""
Scan runner: connects the scanners to the dashboard web app.

The dashboard starts this file as a subprocess, with this folder as the working
directory and a Python that has pandas, numpy and requests installed. It scans
a ticker list or a watchlist, runs the scanners one after another and writes a
single JSON file that the dashboard reads. The heavy dependencies stay in this
process, so the web server never imports them.

Trimmed from the private source. This copy starts the two scanners that are in
this repo. The step that combines the scanners' signals per ticker and the AI
analysis step are not included.

Usage:
    python3 scan_runner.py --tickers NVDA,MU,AVGO --out /tmp/scan.json
    python3 scan_runner.py --watchlist source/watchlist.txt --out /tmp/scan.json
"""

import os
import sys
import json
import argparse
import tempfile
import threading
import traceback
from pathlib import Path
from datetime import datetime

os.chdir(Path(__file__).parent)

# Progress is streamed to stdout so the dashboard can show what is being
# scanned right now. Each line is "@@PROGRESS@@" followed by a JSON object.
PROGRESS_MARK = "@@PROGRESS@@"
PHASE_LABELS = {
    "RSI":  "RSI divergence scan",
    "DARK": "Dark-pool scan",
}


# A progress line can come from a scanner's worker thread, through the
# per-ticker callback. The lock stops two threads' prints from interleaving and
# tearing a @@PROGRESS@@ line. The reader drops a broken line without an error,
# so a torn line would mean lost progress.
_progress_lock = threading.Lock()


def _progress(phase, detail="", i=None, n=None, steps=None):
    rec = {"phase": phase, "detail": detail}
    if i is not None:
        rec["i"] = i
    if n is not None:
        rec["n"] = n
    if steps is not None:
        rec["steps"] = steps
    with _progress_lock:
        print(PROGRESS_MARK + json.dumps(rec, ensure_ascii=False), flush=True)


import rsi_divergence_scanner as rsi_scanner   # noqa: E402
import darkpool_scanner as dark_scanner        # noqa: E402


def _build_watchlist(tickers_arg, watchlist_arg):
    """Return a watchlist file path. An explicit ticker list goes into a temp file."""
    if tickers_arg:
        tickers = [t.strip().upper() for t in tickers_arg.replace(",", " ").split() if t.strip()]
        fd, path = tempfile.mkstemp(suffix=".txt", prefix="dash_wl_")
        os.close(fd)
        Path(path).write_text("\n".join(tickers), encoding="utf-8")
        return Path(path), True
    return Path(watchlist_arg), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", help="comma/space separated ticker list")
    ap.add_argument("--watchlist", help="path to a watchlist .txt")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--scanners", default="RSI,DARK")
    # Backfilling a missed day: each scanner's data is cut off at that trading
    # day's close. The RSI scanner only looks at past bars and the dark-pool
    # scanner already works one day at a time, so the result on the cut-off
    # data is what a scan run that evening would have seen. Without this
    # argument the runner scans today.
    ap.add_argument("--as-of", dest="as_of",
                    help="YYYY-MM-DD, a past trading day that has already closed")
    args = ap.parse_args()

    as_of = None
    if args.as_of:
        try:
            as_of = datetime.strptime(args.as_of, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            sys.exit(f"--as-of has the wrong format: {args.as_of!r} (expected YYYY-MM-DD)")
        if as_of >= datetime.now().strftime("%Y-%m-%d"):
            sys.exit(f"--as-of {as_of} is not a past date (only a closed trading day can be backfilled)")

    if not args.tickers and not args.watchlist:
        sys.exit("need --tickers or --watchlist")

    wl_path, is_temp = _build_watchlist(args.tickers, args.watchlist)
    want = {s.strip().upper() for s in args.scanners.split(",") if s.strip()}

    try:
        n_tickers = len([
            ln for ln in wl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ])
    except Exception:
        n_tickers = 0

    results = []
    errors = {}

    def _run(name, fn):
        # One scanner failing is recorded and the others still run.
        try:
            results.append(fn())
        except Exception as e:
            errors[name] = str(e)
            traceback.print_exc()

    # Each scanner takes a per-ticker callback, progress(i, n, ticker). A
    # scanner run on its own gets no callback and behaves exactly as before.
    # save=False: a dashboard scan writes no CSV, only the JSON file below.
    scanner_fns = {
        "RSI":  lambda cb: rsi_scanner.run_scan(wl_path, save=False, progress=cb, as_of=as_of),
        "DARK": lambda cb: dark_scanner.run_scan(wl_path, date_str=as_of, progress=cb),
    }
    ordered = [s for s in ("RSI", "DARK") if s in want]
    total_steps = len(ordered)

    # Every progress line carries a full snapshot of the steps, so the sidebar
    # can show which ticker each step has reached.
    # state: pend (not started) / run / done / err.  ti/tn = tickers done / total.
    steps = [{"k": s, "label": PHASE_LABELS[s], "ti": 0, "tn": n_tickers,
              "stage": None, "state": "pend"} for s in ordered]

    def _snap():
        return [dict(s) for s in steps]

    _progress("start", f"preparing to scan {n_tickers} tickers" + (f" (backfill {as_of})" if as_of else ""),
              0, total_steps, steps=_snap())
    for idx, name in enumerate(ordered, 1):
        step = steps[idx - 1]
        step["state"] = "run"
        _progress(name, f"{PHASE_LABELS[name]}: {n_tickers} tickers", idx, total_steps, steps=_snap())

        def cb(ti, tn, ticker=None, stage=None, _step=step, _name=name, _idx=idx):
            _step["ti"], _step["tn"], _step["stage"] = ti, tn, stage
            d = f"{PHASE_LABELS[_name]}: " + (f"{stage} " if stage else "") + f"{ti}/{tn}"
            _progress(_name, d, _idx, total_steps, steps=_snap())

        _run(name, lambda _f=scanner_fns[name], _cb=cb: _f(_cb))
        step["state"] = "err" if name in errors else "done"
        step["stage"] = None

    # The private runner combines the scanners' signals per ticker here and
    # then runs the AI analysis. Neither step is included in this repo.

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scanners_run": [r["scanner_name"] for r in results],
        "scanner_results": results,
        "errors": errors,
        # Backfill marker. as_of is the trading day the data stops at; None is a
        # normal scan. generated_at stays the real run time, so the file is
        # honest about when it was made.
        "as_of": as_of,
        "backfill": bool(as_of),
    }
    # Atomic write: dump to a temp file in the same directory, then os.replace()
    # it into place. The dashboard reads this file while scans run, and a scan
    # can be cancelled partway through. A half-written JSON would make the
    # report page return a 500 error. os.replace is atomic on the same
    # filesystem.
    out_path = Path(args.out)
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".tmp", prefix=out_path.name + ".",
                                        dir=str(out_path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, default=str)
        os.replace(tmp_name, out_path)
    except BaseException:
        # This also catches the KeyboardInterrupt that a cancel sends. Do not
        # leave the temp file behind, and never overwrite the last good file.
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    if is_temp:
        try:
            wl_path.unlink()
        except OSError:
            pass

    _progress("done", "scan finished", total_steps, total_steps, steps=_snap())
    print(f"\nwrote {args.out} | scanners run: {len(results)} | errors: {errors or 'none'}")


if __name__ == "__main__":
    main()
