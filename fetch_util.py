"""Per-ticker retry for network calls, with real waits between attempts.

Scans often start just after the machine wakes up: a scheduled job catching up,
or someone opening the lid and clicking scan straight away. For the first 30 to
60 seconds DNS and WiFi are not ready. The Polygon client's own retries fire
back to back with no wait, so they run out within seconds and the ticker gets
logged as "no data, skipped". The scan on 2026-07-06 lost its first 11 tickers
that way, every one a NameResolutionError. The waits here are long enough to
last until the network is back.
"""
import time

WAITS = (3, 10, 30)   # seconds to wait before each retry; 43s in total, enough for a typical wake-up


def with_retry(fn, label="", waits=WAITS, log=print):
    """Run fn(). On failure wait and retry per `waits`, then raise the last exception."""
    last = None
    for i, wait in enumerate((0,) + tuple(waits)):
        if wait:
            log(f"  retry {label}: request failed ({type(last).__name__}), "
                f"waiting {wait}s, attempt {i}/{len(waits)}",
                flush=True)
            time.sleep(wait)
        try:
            return fn()
        except Exception as e:   # noqa: BLE001 (the network layer can raise anything, so catch it all here)
            last = e
    raise last
