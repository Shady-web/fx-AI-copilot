# AI Trading Copilot — Build Plan (for Claude Code)

**Purpose:** A step-by-step implementation spec to build the single-trader forex copilot *while we wait for the trader's questionnaire answers*. Written so Claude Code can follow it directly, before we draft task-specific prompts.

**Core principle:** Build the engine **generic and config-driven**. Everything trader-specific lives in one config file (`trader_profile.yaml`). The trader's answers become config at the very end — nothing else is blocked on them.

**Stack:** Python 3.11+ · MetaTrader5 (data + execution) · pandas / pandas-ta (indicators) · python-telegram-bot (alerts) · SQLite (logging/feedback) · Anthropic API (on-demand AI layer only).

> **Correction from v2 plan:** No WebSockets. The MT5 Python API is poll-based — the monitor loop wakes on each candle close, pulls OHLC, and evaluates. No TradingView data dependency.

---

## What can be built NOW vs. what waits on the trader

**Build now (not blocked):** repo scaffold, MT5 data layer, indicator engine, rule engine *framework*, backtest harness, Telegram alerts, paper-trading loop, feedback logging, AI prompt scaffolding.

**Waits on answers (config only):** the actual rule/setup definitions, pairs & timeframes, indicator settings, risk parameters, alert preferences. All of these are *values in a config file*, not code.

---

## Repository structure

```
copilot/
  config/
    settings.yaml          # broker login, telegram tokens, model choices (secrets via .env)
    trader_profile.yaml    # THE trader's DNA — placeholder now, filled from questionnaire
  data/
    mt5_client.py          # connect, fetch OHLC, fetch ticks
    candles.py             # candle-close detection, resampling helpers
  indicators/
    engine.py              # compute indicators from OHLC (config-driven)
  rules/
    schema.py              # dataclasses/pydantic for setups + conditions
    engine.py              # evaluate conditions against indicator/price state
  backtest/
    runner.py              # replay historical OHLC through the rule engine
    metrics.py             # win rate, realized R:R, drawdown, false-positive rate
  alerts/
    telegram.py            # send messages
    formatter.py           # turn a rule match into a readable alert
  paper/
    simulator.py           # simulated fills + equity curve (no real orders)
  ai/
    copilot.py             # on-demand: explain alert, daily briefing, score setup
    prompts/               # prompt templates
  feedback/
    store.py               # SQLite schema + read/write
    logger.py              # log every alert with an ID; record taken/skipped + outcome
  monitor.py               # main loop: data -> indicators -> rules -> alerts -> log
  tests/
  .env.example
  requirements.txt
  README.md
```

---

## Build sequence (dependency-ordered milestones)

Each milestone is independently testable. Build and verify in order.

### M0 — Scaffold & environment
- Create the repo structure above, `requirements.txt`, `.env.example`, README.
- `settings.yaml` loader + `.env` for secrets (MT5 login, Telegram token, Anthropic key).
- **Done when:** project imports cleanly, config loads, secrets read from env.

### M1 — MT5 data layer
- `mt5_client.py`: connect to a running MT5 terminal, pull historical OHLC (`copy_rates_from_pos`), pull latest tick.
- `candles.py`: detect new candle close per timeframe; helper to return the last N closed candles as a DataFrame.
- **Done when:** can fetch, e.g., last 500 M5 candles for EURUSD into a clean DataFrame; smoke test passes.

### M2 — Indicator engine
- `indicators/engine.py`: given OHLC + a list of indicator specs from config (name, settings), return computed columns. Use pandas-ta. Start with RSI, EMA, MACD, ATR, VWAP — extend as config demands.
- **Done when:** unit tests confirm known indicator values on a fixed sample; adding an indicator = a config line, not code.

### M3 — Rule engine (generic, config-driven)
- `rules/schema.py`: a **Setup** = name + ordered list of **Conditions**. A Condition references an indicator/price value, an operator (`>`, `<`, `crosses`, `break_of_structure`, etc.), a value/reference, and a timeframe.
- `rules/engine.py`: given current multi-timeframe indicator state, evaluate each setup → match / no-match, with which conditions passed.
- Keep the vocabulary of condition types small at first; grow it as the trader's real setups arrive.
- **Done when:** a hand-written sample setup in YAML evaluates correctly against crafted candle data (tests for both match and no-match).

### M4 — Backtest harness
- `backtest/runner.py`: replay historical OHLC candle-by-candle through the **same** rule engine (no lookahead). Log hypothetical entries/exits using the profile's exit rules.
- `backtest/metrics.py`: win rate, average realized R:R, max drawdown, alert false-positive rate.
- **Done when:** running a sample setup over historical EURUSD produces a metrics report. *This is the validation gate before anything goes live.*

### M5 — Alerts (Telegram)
- `alerts/formatter.py`: turn a rule match into a concise message (pair, timeframe, setup name, which conditions fired, price).
- `alerts/telegram.py`: send it. Include the alert ID from the feedback logger.
- **Done when:** a simulated match delivers a formatted Telegram message.

### M6 — Monitor loop (paper mode first)
- `monitor.py`: on each candle close → fetch candles → compute indicators → evaluate rules → on match, log + alert. **Paper mode only**: no real orders.
- `paper/simulator.py`: record simulated fills, track an equity curve using profile risk settings.
- **Done when:** loop runs continuously against live MT5 data in paper mode and alerts on matches.

### M7 — Feedback loop & logging
- `feedback/store.py`: SQLite tables — `alerts` (id, time, setup, context), `outcomes` (alert_id, taken/skipped, result, notes).
- `feedback/logger.py`: every alert logged with an ID; simple path for the trader to mark taken/skipped + result (reply to Telegram or a small command).
- **Done when:** alerts persist and outcomes can be attached. This feeds confidence scoring later.

### M8 — AI copilot layer (on-demand only)
- `ai/copilot.py`: functions called *only* on trigger, never in the continuous loop —
  - explain why an alert fired (cheap model),
  - daily market briefing (cheap model),
  - score setup quality / compare to past winning trades (premium model).
- Prompts pull context from the rule match + recent candles + feedback history.
- **Done when:** each function returns a sensible response from real alert context. Cost stays near zero when idle.

### M9 — End-to-end integration
- Run the full chain on historical data: data → indicators → rules → backtest metrics → sample alerts → AI explanation. Confirm the pieces connect.
- **Done when:** one command produces a validated dry run over historical data.

---

## The trader-config plug-in (final step, after answers arrive)

When the questionnaire comes back, translate it into `trader_profile.yaml`:

- **pairs & timeframes** → data layer watchlist + M2/M3 timeframe params
- **indicators & settings** → M2 indicator specs
- **entry conditions & setups** → M3 setup definitions
- **exit rules, risk, R:R, no-trade windows** → M4 backtest exits + M6 paper sizing
- **alert prefs** → M5 channel + frequency filter
- **AI assistance ranking** → which M8 functions to enable first
- **psychology (aggressive/conservative, miss vs. bad trade)** → alert strictness thresholds

Then: backtest the real setups (M4) → review → run paper mode (M6) → go live only after the paper period.

---

## Guardrails (carry through every milestone)
- AI is **advisory only** — never auto-executes. Trader makes the final call.
- MT5 credentials via `.env`, never committed. Consider a trade-disabled login for the monitoring phase.
- Backtest and paper stages are **gates**, not optional steps, before real capital.

---

## Suggested first prompts to Claude Code (once we start)
Build one milestone per session to keep context small and cheap:
1. "Scaffold the repo per the build plan (M0) + MT5 data layer (M1) with a smoke test."
2. "Implement the indicator engine (M2) with tests."
3. "Implement the config-driven rule engine (M3) with match/no-match tests."
… continue milestone by milestone. Each is self-contained, so sessions stay short and token cost stays low.
