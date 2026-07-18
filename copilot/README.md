# Forex Copilot — `copilot/`

Single-trader forex trading copilot. This package currently covers **M0
(scaffold + config)**, **M1 (Tiingo FX data layer)**, **M2 (indicator engine)**
and **M3 (rule engine)** of the [build plan](../docs/BUILD_PLAN.md). Alerts,
backtesting, paper trading and the AI layer are later milestones.

The data layer is **poll-based** (no WebSockets): the monitor loop wakes on
each candle close and pulls fresh OHLC from the **Tiingo FX REST API** —
cross-platform, email-only signup, no broker account.

## Layout

```
copilot/
  config/
    settings.yaml    # non-secret config (watchlist, timeframes) — placeholders
    loader.py        # reads settings.yaml + merges the Tiingo token from .env
  data/
    tiingo_client.py # get_ohlc / get_last_tick (Tiingo FX)
    resample.py      # aggregate a low timeframe into higher ones (call-saving)
    candles.py       # candle-close detection + last-N-closed helper
  indicators/
    engine.py        # config-driven indicator engine (registry dispatch)
  tools/
    parity_check.py  # compare computed indicators to a charting platform
  tests/
```

## Data layer (M1 — Tiingo FX)

`data/tiingo_client.py` provides the interface the rest of the system depends
on (unchanged from the previous data layer, so indicators/rules are untouched):

```python
from copilot.data import tiingo_client

df = tiingo_client.get_ohlc("EURUSD", "M5", 500)   # or "EUR_USD" / "eurusd"
tick = tiingo_client.get_last_tick("EURUSD")
```

- `get_ohlc(symbol, timeframe, count)` → DataFrame with columns
  `[time, open, high, low, close, tick_volume]`, `time` tz-aware UTC, oldest
  first. Timeframes: `M1 M5 M15 M30 H1 H4 D`.
- Symbols normalize from any common form (`EURUSD` / `EUR_USD` / `eurusd`) to
  Tiingo's lowercase ticker.
- The still-forming candle is dropped (no lookahead).
- **No volume:** Tiingo FX returns no volume, so `tick_volume` is always `NA`
  (never fabricated). **VWAP is therefore not computable** from this source —
  the VWAP indicator raises a clear error rather than emit garbage; disable it
  in config when using Tiingo.
- **Rate limiting:** the free tier has hourly/daily caps. The client throttles
  requests, caches results per `(symbol, timeframe, count)` for a short TTL,
  and surfaces HTTP 429 as `TiingoRateLimitError`.

### Fewer API calls via local resampling

`data/resample.py` aggregates a low timeframe into higher ones locally instead
of one API call per timeframe:

```python
from copilot.data import tiingo_client, resample

m5 = tiingo_client.get_ohlc("EURUSD", "M5", 500)
m15 = resample.resample_ohlc(m5, "M15")   # open=first, high=max, low=min, close=last
h4  = resample.resample_ohlc(m5, "H4")
```

Fetch only the lowest timeframe and derive M15/H1/H4 locally — roughly 3x fewer
requests, keeping you inside the free tier. Incomplete trailing buckets are
dropped (no lookahead).

## Indicator engine (M2)

`indicators/engine.py` computes indicators from config-driven *specs* and
appends them to a copy of an OHLC DataFrame (input never mutated):

```python
from copilot.indicators import engine

specs = [
    {"name": "rsi",  "params": {"length": 14}, "column": "rsi_14"},
    {"name": "ema",  "params": {"length": 50}},
    {"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
]
df = engine.compute(ohlc_df, specs)   # ohlc_df from tiingo_client.get_ohlc(...)
```

- **Supported:** `rsi`, `ema`, `sma`, `macd` (line/signal/hist), `atr`, `vwap`.
- **Dispatch is a registry** — adding an indicator is one `@register("name")`
  function.
- Unknown indicator name → `ValueError`; duplicate output columns → `ValueError`;
  insufficient lookback → leading `NaN`s.
- **VWAP** needs volume; with the Tiingo FX source (no volume) it raises a clear
  error. Leave it disabled unless your source provides volume.
- **Backend:** implemented directly on pandas/numpy with standard formulas
  (Wilder's RSI/ATR, canonical EMA/MACD). See `requirements.txt` for why
  `pandas-ta` is optional rather than a hard dependency.

## Rule engine (M3)

`rules/` evaluates config-driven **setups** against per-timeframe indicator
DataFrames (from M2). A **Setup** is a named strategy: an ordered list of
**Conditions** that must all pass (AND), plus an optional `any_of` group (OR).
Multi-timeframe is first-class — a setup can require RSI on M5 *and* structure
on H4.

```python
from copilot.rules import load_setups, evaluate

setups = load_setups("copilot/tests/fixtures/sample_setup.yaml")
market_state = {"M5": m5_df, "H4": h4_df}   # M2 indicator frames per timeframe
result = evaluate(setups[0], market_state)
result.matched            # bool
result.passed, result.failed   # human-readable per-condition detail
```

- **Operators** (registry — adding one is a single `@operator("name")` entry):
  `>`, `<`, `>=`, `<=`, `==` (float-tolerant), `crosses_above`,
  `crosses_below`, `break_of_structure` (breaks the prior N-candle swing
  high/low — simple, documented, refinable).
- A condition's `right` target is a constant **or** a `Reference` to another
  value (same or different timeframe), with optional `lookback`.
- Evaluation uses the **latest closed candle** per timeframe (no lookahead).
- **Edge cases:** a referenced column/timeframe missing from `market_state`
  raises a clear `ValueError` naming the setup and column; insufficient candles
  for a cross/lookback/BOS degrades that condition to `False` (noted in
  `failed`) rather than crashing; an empty `conditions` list is rejected at load.
- `MatchResult` carries per-condition pass/fail detail (feeds alert
  explanations in a later milestone).

See `tests/fixtures/sample_setup.yaml` for an illustrative multi-timeframe
setup with an `any_of` group.

## Indicator validation (calibration)

Indicators are validated in two layers, because Tiingo's FX feed is **not** a
TradingView data source (TradingView uses OANDA/FXCM/etc.) — so comparing raw
numbers to a TradingView chart would mix *formula errors* with *feed
differences* and isolate nothing.

**Layer 1 (authoritative) — formula correctness on fixed data.**
`tests/test_indicator_validation.py` checks every M2 indicator against an
*independently written* naive implementation
(`tests/fixtures/naive_indicators.py`) on a fixed, hardcoded OHLC series
(`tests/fixtures/reference_series.py`) — agreement to `1e-9` across all bars,
including the warmup window. It explicitly pins the known traps:
- **RSI/ATR use Wilder's smoothing** (α = 1/length), not standard EMA
  (α = 2/(length+1)) — asserted by showing the EMA-smoothed variant diverges.
- **ATR True Range includes the previous close** (`max(H−L, |H−prevC|,
  |L−prevC|)`).
- **EMA is first-value-seeded** (`adjust=False`), not SMA-seeded — the first
  `length` bars are tested explicitly.
- **MACD signal is seeded off the MACD line**, not price.

Fully deterministic and offline — runs in CI with **no API token**.

**Layer 2 (sanity only) — live-chart spot check.**
`tools/sanity_check.py` prints the latest indicator values for a pair/timeframe
to eyeball against any FX chart (RSI in 0–100, ATR positive, EMA near price).
Small differences vs. TradingView are **expected** (feeds differ) — this only
catches gross errors; Layer 1 is authoritative.

```bash
python -m copilot.tools.sanity_check --symbol EURUSD --timeframe M5   # needs a token
```

**VWAP** is not validated: Tiingo FX has no volume, so it is unavailable —
requesting it raises a clear error (see the VWAP note above). A volume-bearing
data source would be required to enable it.

> `tools/parity_check.py` also remains as an optional manual cross-feed check
> (fill a YAML fixture from any chart and diff), but Layer 1 above is the real
> validation.

## Install

```bash
cd copilot
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Everything here is cross-platform (Windows/macOS/Linux) — no broker terminal.

## Configure the Tiingo token

1. Sign up free (email only) at <https://www.tiingo.com>.
2. Copy your API token from the account API page.
3. Provide it via `.env`:

```bash
cp .env.example .env
# edit .env: TIINGO_API_TOKEN=your_token_here
```

`.env` is gitignored and must never be committed. Non-secret settings
(watchlist, timeframes) live in `config/settings.yaml`. **Free-tier limits:**
Tiingo caps requests per hour/day — the client throttles and caches, and local
resampling avoids per-timeframe calls to stay within them.

## Run tests

From the **repository root** (so `copilot` imports as a package):

```bash
pytest copilot/tests -v
```

Tests mock all HTTP — **no network and no token required** to run the suite.

## Quick smoke test (needs a token)

```python
from copilot.data import tiingo_client

df = tiingo_client.get_ohlc("EURUSD", "M5", 500)
print(df.tail())
print(tiingo_client.get_last_tick("EURUSD"))
```
