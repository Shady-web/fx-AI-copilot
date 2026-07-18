"""M2.5 — Indicator parity check (calibration, not a feature).

Confirms the copilot's natively computed indicator values match what MT5
actually shows on the *same* candles, catching systematic formula errors
(wrong smoothing, wrong seeding, wrong VWAP anchor) before the rule engine is
built on top of them.

Why a manual fixture
--------------------
The ``MetaTrader5`` Python package does **not** expose indicator buffers.
``iRSI`` / ``iMA`` / ``iATR`` are MQL5 (terminal-side) and are not callable
from Python, so reference values cannot be pulled through the Python API.
Instead, reference values are read by hand off MT5's **Data Window** and stored
in a YAML fixture keyed by candle timestamp.

    (Optional, not built here: a small MQL5 exporter script could dump
    indicator buffers to CSV for automated fixtures. Ask if you want it.)

How to populate a fixture (manual step)
---------------------------------------
1. In the MT5 terminal, open the chart for the symbol + timeframe.
2. Attach the indicator(s) with the same parameters as the fixture ``specs``.
3. Open the Data Window (Ctrl+D).
4. Hover each candle you want to record; read the indicator value and the
   candle time from the Data Window.
5. Write each candle into the fixture YAML under ``candles:`` keyed by the
   candle's time. **Timezone note:** the Data Window shows *server* time,
   which is usually not UTC. The M1 data layer returns UTC timestamps, so
   record each fixture ``time`` as the UTC instant of that candle (convert
   from server time using the broker's offset) so timestamps line up.

Known convention caveats (verify against the trader's chart)
------------------------------------------------------------
* RSI / ATR use **Wilder's** smoothing (alpha = 1/length) — matches MT5.
* EMA uses a recursive ``adjust=False`` EMA; after the warmup window it
  converges to MT5's EMA regardless of the exact seed, which is why warmup
  candles are excluded from the comparison.
* VWAP anchors at **broker 00:00** via ``session_offset_hours`` — set it to
  the broker's server-time UTC offset (MT5 server time is usually not UTC).
* MACD: MT5's built-in MACD uses an **SMA** signal line, whereas this engine
  uses an EMA signal line. If you compare MACD signal/histogram against MT5's
  default MACD, expect divergence there by design — compare the MACD *line*,
  or switch the trader's chart to an EMA-signal MACD.

Run::

    python -m copilot.tools.parity_check \\
        --fixture copilot/tools/parity_fixtures/EURUSD_M5.yaml

Exits non-zero if any indicator exceeds its tolerance.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from copilot.indicators import engine

# --------------------------------------------------------------------------- #
# Tolerances — per indicator *type*. Tight for price-scale linear indicators;
# looser for Wilder-smoothed ones to absorb residual seeding differences. The
# goal is catching systematic divergence, not rounding. Warmup candles (the
# first ``length`` per indicator) are excluded from the comparison entirely.
# --------------------------------------------------------------------------- #
TOLERANCES: dict[str, float] = {
    "sma": 1e-4,   # price scale
    "ema": 1e-4,   # price scale
    "vwap": 1e-4,  # price scale
    "atr": 5e-4,   # price scale, Wilder — a touch looser
    "rsi": 0.5,    # 0..100 scale, Wilder — half a point
    "macd": 1e-4,  # price scale (MACD line)
}
# Fallback tolerance for any indicator type not listed above.
DEFAULT_TOLERANCE = 1e-4


@dataclass(frozen=True)
class IndicatorDiff:
    """Per-indicator comparison result."""

    column: str
    tolerance: float
    n_compared: int
    max_abs: float
    mean_abs: float
    worst_time: pd.Timestamp | None
    worst_abs: float
    passed: bool


@dataclass(frozen=True)
class Fixture:
    """A parsed parity fixture."""

    symbol: str
    timeframe: str
    specs: list[dict[str, Any]]
    reference: pd.DataFrame  # index = candle time (UTC), columns = indicators


def tolerance_for(indicator_name: str) -> float:
    """Return the abs-diff tolerance for an indicator *type*."""
    return TOLERANCES.get(indicator_name.lower(), DEFAULT_TOLERANCE)


def _spec_column(spec: dict[str, Any]) -> str:
    """Resolve the output column a spec will produce (mirrors the engine)."""
    if spec.get("column"):
        return str(spec["column"])
    name = str(spec["name"]).lower()
    params = spec.get("params") or {}
    if name in {"rsi", "ema", "sma", "atr"}:
        return f"{name}_{int(params.get('length', 14))}"
    if name == "macd":
        fast = int(params.get("fast", 12))
        slow = int(params.get("slow", 26))
        signal = int(params.get("signal", 9))
        return f"macd_{fast}_{slow}_{signal}"
    if name == "vwap":
        return "vwap"
    return name


def load_fixture(path: str | Path) -> Fixture:
    """Load a parity fixture YAML into a :class:`Fixture`.

    The YAML has ``symbol``, ``timeframe``, a list of indicator ``specs`` (same
    shape the M2 engine consumes), and a ``candles`` list where each entry has
    a ``time`` plus one value per reference indicator column.

    Args:
        path: Path to the fixture YAML.

    Returns:
        A parsed :class:`Fixture` with the reference values indexed by UTC time.

    Raises:
        ValueError: If required keys are missing or times are unparseable.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    for key in ("symbol", "timeframe", "specs", "candles"):
        if key not in raw:
            raise ValueError(f"Fixture {path} missing required key: {key!r}")

    rows = raw["candles"]
    if not rows:
        raise ValueError(f"Fixture {path} has no candles")

    frame = pd.DataFrame(rows)
    if "time" not in frame.columns:
        raise ValueError(f"Fixture {path} candles must each have a 'time'")
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.set_index("time").sort_index()

    return Fixture(
        symbol=str(raw["symbol"]),
        timeframe=str(raw["timeframe"]),
        specs=list(raw["specs"]),
        reference=frame,
    )


def compare(
    computed: pd.DataFrame,
    reference: pd.DataFrame,
    tolerances: dict[str, float],
    warmups: dict[str, int],
) -> list[IndicatorDiff]:
    """Compare computed indicator columns against reference values.

    Pure and MT5-free so it can be unit-tested. Both frames are indexed by
    candle time; only columns present in ``reference`` are compared, and only
    on their shared timestamps. The first ``warmups[column]`` candles (by time)
    are dropped to avoid penalizing warmup-window seeding differences.

    Args:
        computed: Engine output, indexed by candle time.
        reference: MT5 reference values, indexed by candle time.
        tolerances: Max abs diff per column.
        warmups: Number of leading candles to skip per column.

    Returns:
        One :class:`IndicatorDiff` per reference column, in fixture order.
    """
    results: list[IndicatorDiff] = []

    for column in reference.columns:
        tol = tolerances.get(column, DEFAULT_TOLERANCE)

        if column not in computed.columns:
            results.append(
                IndicatorDiff(column, tol, 0, float("nan"), float("nan"),
                              None, float("nan"), False)
            )
            continue

        shared = reference.index.intersection(computed.index).sort_values()
        skip = warmups.get(column, 0)
        kept = shared[skip:]

        ref = pd.to_numeric(reference.loc[kept, column], errors="coerce")
        comp = pd.to_numeric(computed.loc[kept, column], errors="coerce")
        mask = ref.notna() & comp.notna()
        ref, comp = ref[mask], comp[mask]

        if len(ref) == 0:
            results.append(
                IndicatorDiff(column, tol, 0, float("nan"), float("nan"),
                              None, float("nan"), False)
            )
            continue

        diff = (comp - ref).abs()
        worst_time = diff.idxmax()
        results.append(
            IndicatorDiff(
                column=column,
                tolerance=tol,
                n_compared=int(len(diff)),
                max_abs=float(diff.max()),
                mean_abs=float(diff.mean()),
                worst_time=worst_time,
                worst_abs=float(diff.loc[worst_time]),
                passed=bool(diff.max() <= tol),
            )
        )

    return results


def format_table(results: list[IndicatorDiff]) -> str:
    """Render comparison results as a fixed-width pass/fail table."""
    header = (
        f"{'indicator':<18}{'n':>4}{'max_abs':>14}{'mean_abs':>14}"
        f"{'tol':>10}  {'worst candle (UTC)':<22}{'result':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        worst = "" if r.worst_time is None else str(r.worst_time)
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.column:<18}{r.n_compared:>4}{r.max_abs:>14.6g}"
            f"{r.mean_abs:>14.6g}{r.tolerance:>10.6g}  {worst:<22}{status:>8}"
        )
    return "\n".join(lines)


def run_parity(fixture: Fixture, count: int) -> list[IndicatorDiff]:
    """Fetch candles from MT5, compute indicators, and compare to the fixture.

    Args:
        fixture: The loaded reference fixture.
        count: Number of closed candles to pull (should comfortably cover the
            fixture's candles plus indicator warmup).

    Returns:
        The comparison results.
    """
    # Imported lazily so the comparison logic (and its unit test) never needs
    # the Windows-only MetaTrader5 package.
    from copilot.data import mt5_client

    with mt5_client.session():
        df = mt5_client.get_ohlc(fixture.symbol, fixture.timeframe, count)

    computed = engine.compute(df, fixture.specs)
    computed = computed.set_index("time")

    tolerances: dict[str, float] = {}
    warmups: dict[str, int] = {}
    for spec in fixture.specs:
        column = _spec_column(spec)
        tolerances[column] = tolerance_for(str(spec["name"]))
        params = spec.get("params") or {}
        warmups[column] = int(params.get("length", 0))

    return compare(computed, fixture.reference, tolerances, warmups)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code (0 pass, 1 fail)."""
    parser = argparse.ArgumentParser(description="MT5 indicator parity check")
    parser.add_argument(
        "--fixture",
        required=True,
        help="Path to a parity fixture YAML.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=500,
        help="Closed candles to pull from MT5 (default 500).",
    )
    args = parser.parse_args(argv)

    fixture = load_fixture(args.fixture)
    print(f"Parity check: {fixture.symbol} {fixture.timeframe}")
    results = run_parity(fixture, args.count)
    print(format_table(results))

    failed = [r.column for r in results if not r.passed]
    if failed:
        print(f"\nFAIL — diverging indicators: {', '.join(failed)}")
        return 1
    print("\nPASS — all indicators within tolerance.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
