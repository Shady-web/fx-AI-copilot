# Forex Copilot — `copilot/`

Single-trader forex trading copilot. This package currently covers **M0
(scaffold + config)** and **M1 (MT5 data layer)** of the
[build plan](../docs/BUILD_PLAN.md). Indicators, rules, alerts, paper trading
and the AI layer are later milestones.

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
  tests/
```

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
