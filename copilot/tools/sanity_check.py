"""Layer 2 — live-chart sanity check (gross errors only, NOT fine agreement).

Prints the copilot's latest indicator values for a pair/timeframe so you can
eyeball them against any FX chart. This catches gross bugs — RSI outside
0–100, ATR negative, EMA far from price — not small differences.

**Small differences vs. TradingView (or any chart) are expected and
acceptable.** Tiingo's FX feed is not a TradingView data source; TradingView
uses other feeds (OANDA, FXCM, …), so the underlying candles differ. This
script cannot isolate formula bugs — that is what **Layer 1**
(``tests/test_indicator_validation.py``) does, and Layer 1 is the
authoritative test.

Run (needs TIINGO_API_TOKEN and network)::

    python -m copilot.tools.sanity_check --symbol EURUSD --timeframe M5
"""

from __future__ import annotations

import argparse

import pandas as pd

from copilot.indicators import engine

# Indicators to spot-check. VWAP is excluded — Tiingo FX has no volume.
_SPECS = [
    {"name": "sma", "params": {"length": 20}},
    {"name": "ema", "params": {"length": 21}},
    {"name": "rsi", "params": {"length": 14}},
    {"name": "atr", "params": {"length": 14}},
    {"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
]


def run(symbol: str, timeframe: str, count: int) -> pd.Series:
    """Fetch candles, compute indicators, and return the latest row."""
    from copilot.data import tiingo_client  # lazy: needs token + network

    df = tiingo_client.get_ohlc(symbol, timeframe, count)
    out = engine.compute(df, _SPECS)
    return out.iloc[-1]


def _format(symbol: str, timeframe: str, row: pd.Series) -> str:
    """Render the latest indicator values with eyeball guidance."""
    lines = [
        f"Latest {symbol} {timeframe} @ {row['time']} (UTC)",
        "-" * 52,
        f"  close        {row['close']:.5f}",
        f"  sma_20       {row['sma_20']:.5f}",
        f"  ema_21       {row['ema_21']:.5f}",
        f"  rsi_14       {row['rsi_14']:.2f}",
        f"  atr_14       {row['atr_14']:.5f}",
        f"  macd line    {row['macd_12_26_9']:.6f}",
        f"  macd signal  {row['macd_12_26_9_signal']:.6f}",
        f"  macd hist    {row['macd_12_26_9_hist']:.6f}",
        "-" * 52,
        "Eyeball checks (gross errors only):",
        "  * rsi_14 within 0-100",
        "  * atr_14 positive and small (a few pips to tens of pips)",
        "  * sma_20 / ema_21 close to the current price",
        "",
        "NOTE: small differences vs. a TradingView/OANDA chart are EXPECTED —",
        "the feeds differ. Formula correctness is proven by Layer 1",
        "(tests/test_indicator_validation.py), which is the authoritative test.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Live-chart indicator sanity check")
    parser.add_argument("--symbol", default="EURUSD", help="e.g. EURUSD")
    parser.add_argument("--timeframe", default="M5", help="e.g. M5")
    parser.add_argument(
        "--count", type=int, default=300,
        help="Closed candles to pull (default 300; covers indicator warmup).",
    )
    args = parser.parse_args(argv)

    row = run(args.symbol, args.timeframe, args.count)
    print(_format(args.symbol, args.timeframe, row))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
