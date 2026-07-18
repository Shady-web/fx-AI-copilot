# Forex Copilot — `copilot/`

Single-trader forex trading copilot. This package currently covers **M0
(scaffold + config)**, **M1 (MT5 data layer)** and **M2 (indicator engine)**
of the [build plan](../docs/BUILD_PLAN.md). Rules, alerts, backtesting, paper
trading and the AI layer are later milestones.

The data layer is **poll-based** (no WebSockets): the monitor loop wakes on
each candle close and pulls fresh OHLC from a running MetaTrader5 terminal.

## Layout

```
copilot/
  config/
    settings.yaml   # non-secret config (watchlist, timeframes) — placeholders
    loader.py       # reads settings.yaml + merges secrets from .env
  data/
    mt5_client.py   # connect / get_ohlc / get_last_tick
    candles.py      # candle-close detection + last-N-closed helper
  indicators/
    engine.py       # config-driven indicator engine (registry dispatch)
  tests/
```

## Indicator engine (M2)

`indicators/engine.py` computes indicators from a list of config-driven
*specs* and appends them to a copy of an OHLC DataFrame (input never mutated):

```python
from copilot.indicators import engine

specs = [
    {"name": "rsi",  "params": {"length": 14}, "column": "rsi_14"},
    {"name": "ema",  "params": {"length": 50}},
    {"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
    {"name": "vwap"},
]
df = engine.compute(ohlc_df, specs)   # ohlc_df from mt5_client.get_ohlc(...)
```

- **Supported:** `rsi`, `ema`, `sma`, `macd` (line/signal/hist), `atr`, `vwap`.
- **Dispatch is a registry** — adding an indicator is one `@register("name")`
  function, not edits scattered through `compute`.
- Unknown indicator name → `ValueError` listing the supported set.
- Duplicate output column names across specs → `ValueError`.
- Insufficient lookback (e.g. RSI length 14 on 10 rows) → leading `NaN`s, no
  crash.
- **VWAP** is session-anchored to the **UTC calendar day** (typical price
  `(H+L+C)/3` weighted by `tick_volume`).
- **Backend:** implemented directly on pandas/numpy with standard formulas
  (Wilder's RSI/ATR, canonical EMA/MACD). See `requirements.txt` for why
  `pandas-ta` is optional rather than a hard dependency.

## Indicator parity check (M2.5)

`tools/parity_check.py` confirms the copilot's computed indicators match what
MT5 actually shows on the same candles — catching wrong smoothing, seeding, or
VWAP-anchor bugs before rules are built on top.

**Why a manual fixture:** the `MetaTrader5` Python package does **not** expose
indicator buffers (`iRSI`/`iMA`/`iATR` are MQL5, terminal-side only). Reference
values are read by hand off MT5's **Data Window** and stored in a YAML fixture
keyed by candle timestamp.

**Two-step workflow** (both need a live MT5 terminal):

**1. Scaffold a fixture** — pulls real candles, computes the copilot's values,
and writes a fill-in fixture with correct UTC timestamps and column names
(reference fields left blank; copilot values shown in comments as a guide):
```bash
python -m copilot.tools.parity_check scaffold \
    --symbol EURUSD --timeframe M5 --rows 5 \
    --out copilot/tools/parity_fixtures/EURUSD_M5.yaml
```

**2. Fill in the blanks from MT5**, then run the check:
- Open the EURUSD M5 chart, attach the indicators with the params in the
  fixture's `specs`, open the Data Window (**Ctrl+D**), and for each candle read
  the indicator value and type it into the matching blank field.
- The Data Window shows *server* time (usually not UTC); the fixture timestamps
  are UTC — line candles up by instant using your broker's offset.
- Set `session_offset_hours` in the VWAP spec to your broker's UTC offset so the
  daily anchor matches the chart.

```bash
python -m copilot.tools.parity_check check \
    --fixture copilot/tools/parity_fixtures/EURUSD_M5.yaml
```
Prints a per-indicator diff table (max/mean abs diff, worst candle) and exits
non-zero if any indicator exceeds tolerance or is still unfilled. Warmup candles
(first `length` per indicator) are excluded. The comparison and scaffold logic
are unit-tested without MT5. `tools/parity_fixtures/EURUSD_M5.yaml` ships as a
format example (placeholder values — overwrite with a real scaffold + reads).

**Convention caveats to verify against the trader's chart:**
- RSI/ATR use Wilder's smoothing (α = 1/length) — matches MT5.
- VWAP anchors at broker 00:00 via `session_offset_hours` (MT5 server time is
  usually not UTC).
- MT5's built-in **MACD** uses an *SMA* signal line; this engine uses an EMA
  signal line — expect signal/histogram divergence there by design.

## Install

```bash
cd copilot
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

> **Note:** `MetaTrader5` is Windows-only. On Linux/macOS (e.g. CI) it will
> not install and is not needed to run the tests — the data-layer tests mock
> the terminal. Install the other requirements
> (`pandas pyyaml python-dotenv pytest`) to run the suite anywhere.

## Configure secrets

Copy the template and fill in your terminal credentials:

```bash
cp .env.example .env
# edit .env: MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_PATH
```

`.env` is gitignored and must never be committed. Non-secret settings
(watchlist, timeframes) live in `config/settings.yaml`.

## Run tests

From the **repository root** (so `copilot` imports as a package):

```bash
pytest copilot/tests -v
```

The tests mock MetaTrader5, so no live terminal is required.

## Quick smoke test (needs a running MT5 terminal)

```python
from copilot.data import mt5_client

with mt5_client.session():
    df = mt5_client.get_ohlc("EURUSD", "M5", 500)
    print(df.tail())
    print(mt5_client.get_last_tick("EURUSD"))
```
