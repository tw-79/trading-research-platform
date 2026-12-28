# Market Intelligence Platform: code examples

A small portion of the code from my Market Intelligence Platform, posted as an example. It is not the full project and it does not run on its own.

## Data engineering

`dataset.py` builds a labelled daily dataset in SQLite. It computes EMA, RSI and MACD from adjusted daily bars and adds forward-return labels for 1, 3, 5 and 10 trading days. It keeps half-day bars and spliced price series out of the data.

`darkpool_scanner.py` pulls a day of trades from Polygon for every ticker on a watchlist, in parallel time windows. It adds up the off-exchange volume and the large single trades.

`fetch_util.py` retries a failed network call with real waits between attempts.

`scan_runner.py` is how the dashboard runs a scan. It starts the scanners in a separate process, streams progress lines back to the dashboard and writes the result as one JSON file.

## Market signals

`rsi_divergence_scanner.py` finds bullish and bearish RSI divergences on daily bars. It marks pivots on a Wilder RSI and compares each pivot with the one before it.

## AI engineering

`ai_chat.py` is a portfolio chat on the Claude API. The model answers by calling read-only tools in a loop that stops after 10 rounds. When a tool fails, the error goes back to the model and the conversation carries on.

Some files are trimmed, and each one says where. The Polygon API key and the scanners' thresholds and settings are read from local files that are not in this repo. I translated the comments from Chinese.
