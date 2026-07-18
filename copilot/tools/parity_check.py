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

Run (two steps, both need a live terminal)::

    # 1. Scaffold a fill-in fixture from live candles:
    python -m copilot.tools.parity_check scaffold \\
        --symbol EURUSD --timeframe M5 --rows 5 \\
        --out copilot/tools/parity_fixtures/EURUSD_M5.yaml

    # 2. Fill the blank fields from the Data Window, then compare:
    python -m copilot.tools.parity_check check \\
        --fixture copilot/tools/parity_fixtures/EURUSD_M5.yaml

The ``check`` command exits non-zero if any indicator exceeds its tolerance.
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

# Default indicator set for scaffolding a fixture — the six M2 indicators.
# ``session_offset_hours`` starts at 0 (UTC); set it to the broker offset when
# filling the fixture so VWAP anchors at broker 00:00.
DEFAULT_SPECS: list[dict[str, Any]] = [
    {"name": "sma", "params": {"length": 14}},
    {"name": "ema", "params": {"length": 14}},
    {"name": "rsi", "params": {"length": 14}},
    {"name": "atr", "params": {"length": 14}},
    {"name": "vwap", "params": {"session_offset_hours": 0}},
    {"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
]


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


def _fmt_value(value: Any) -> str:
    """Format a computed value for a scaffold comment (compact, readable)."""
    if value is None or (isinstance(value, float) and value != value):
        return "nan"
    return f"{float(value):.6g}"


def build_scaffold(
    symbol: str,
    timeframe: str,
    specs: list[dict[str, Any]],
    computed: pd.DataFrame,
    n_rows: int = 5,
) -> str:
    """Build a fill-in fixture YAML from computed candles.

    Emits a fixture skeleton for the last ``n_rows`` candles: correct UTC
    timestamps and indicator column names, with the reference fields left
    **blank** for the user to fill from the MT5 Data Window. The copilot's own
    computed value is shown in a comment next to each field as a sanity guide
    (and so a gross mismatch is obvious while typing).

    Left blank on purpose: a blank field parses to null → NaN → excluded from
    the comparison (``n_compared == 0`` → reported as needing values), so an
    unfilled fixture can't accidentally "pass" by comparing the copilot to
    itself.

    Args:
        symbol: Instrument symbol.
        timeframe: Timeframe code.
        specs: Indicator specs used to compute ``computed``.
        computed: Engine output including a ``time`` column.
        n_rows: Number of trailing candles to include (default 5).

    Returns:
        The fixture YAML as a string.
    """
    columns = [_spec_column(spec) for spec in specs]
    tail = computed.tail(n_rows)

    header = yaml.safe_dump(
        {"symbol": symbol, "timeframe": timeframe, "specs": specs},
        sort_keys=False,
        default_flow_style=False,
    )

    lines = [
        "# Parity fixture scaffold — FILL IN the blank reference fields below.",
        "# Each blank value must be replaced with the number read off the MT5",
        "# Data Window (Ctrl+D) for that candle. The `# copilot:` comment shows",
        "# what this engine computed, as a sanity guide — do NOT just copy it,",
        "# that would compare the engine to itself. Blank fields are treated as",
        "# missing and will be reported until you fill them.",
        "#",
        "# Timezone: the Data Window shows SERVER time (usually not UTC). These",
        "# timestamps are UTC (from the M1 layer) — line candles up by instant,",
        "# converting from server time using your broker's offset.",
        "# For VWAP, set session_offset_hours (in specs) to your broker offset.",
        "#",
        "# Note: MT5's built-in MACD uses an SMA signal line; this engine uses an",
        "# EMA signal line — expect macd_*_signal / _hist to diverge by design.",
        "",
        header.strip(),
        "",
        "candles:",
    ]

    for time_value, row in zip(tail["time"], tail.itertuples(index=False)):
        row_map = dict(zip(computed.columns, row))
        iso = pd.Timestamp(time_value).tz_convert("UTC").isoformat()
        guide = "  ".join(f"{c}={_fmt_value(row_map.get(c))}" for c in columns)
        lines.append(f'  - time: "{iso}"')
        lines.append(f"    # copilot: {guide}")
        for column in columns:
            lines.append(f"    {column}:")  # blank -> fill from Data Window

    return "\n".join(lines) + "\n"


def scaffold_from_terminal(
    symbol: str,
    timeframe: str,
    specs: list[dict[str, Any]],
    count: int,
    n_rows: int,
) -> str:
    """Pull candles from MT5, compute indicators, and build a fixture scaffold.

    Args:
        symbol: Instrument symbol.
        timeframe: Timeframe code.
        specs: Indicator specs to compute.
        count: Closed candles to pull (cover warmup + the scaffold rows).
        n_rows: Trailing candles to include in the scaffold.

    Returns:
        The fixture YAML as a string.
    """
    from copilot.data import mt5_client  # lazy: Windows-only package

    with mt5_client.session():
        df = mt5_client.get_ohlc(symbol, timeframe, count)
    computed = engine.compute(df, specs)
    return build_scaffold(symbol, timeframe, specs, computed, n_rows)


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


def _run_check(args: argparse.Namespace) -> int:
    """Handle the ``check`` subcommand."""
    fixture = load_fixture(args.fixture)
    print(f"Parity check: {fixture.symbol} {fixture.timeframe}")
    results = run_parity(fixture, args.count)
    print(format_table(results))

    failed = [r.column for r in results if not r.passed]
    if failed:
        print(f"\nFAIL — diverging (or unfilled) indicators: {', '.join(failed)}")
        return 1
    print("\nPASS — all indicators within tolerance.")
    return 0


def _run_scaffold(args: argparse.Namespace) -> int:
    """Handle the ``scaffold`` subcommand."""
    specs = load_fixture(args.specs_from).specs if args.specs_from else DEFAULT_SPECS
    yaml_text = scaffold_from_terminal(
        args.symbol, args.timeframe, specs, args.count, args.rows
    )
    if args.out:
        Path(args.out).write_text(yaml_text, encoding="utf-8")
        print(f"Wrote scaffold to {args.out} — fill in the blank fields.")
    else:
        print(yaml_text)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code (0 pass, 1 fail)."""
    parser = argparse.ArgumentParser(description="MT5 indicator parity check")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Compare engine values to a fixture.")
    check.add_argument("--fixture", required=True, help="Parity fixture YAML.")
    check.add_argument(
        "--count", type=int, default=500,
        help="Closed candles to pull from MT5 (default 500).",
    )
    check.set_defaults(func=_run_check)

    scaffold = sub.add_parser(
        "scaffold", help="Generate a fill-in fixture from live candles."
    )
    scaffold.add_argument("--symbol", required=True, help="e.g. EURUSD")
    scaffold.add_argument("--timeframe", required=True, help="e.g. M5")
    scaffold.add_argument(
        "--count", type=int, default=500,
        help="Closed candles to pull from MT5 (default 500).",
    )
    scaffold.add_argument(
        "--rows", type=int, default=5,
        help="Trailing candles to include in the scaffold (default 5).",
    )
    scaffold.add_argument(
        "--specs-from", default=None,
        help="Reuse the specs from an existing fixture (default: the six).",
    )
    scaffold.add_argument("--out", default=None, help="Write YAML here.")
    scaffold.set_defaults(func=_run_scaffold)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
