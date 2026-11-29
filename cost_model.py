"""Cost declaration → engine config keys. ONE enumeration, two callers.

Why this is its own module rather than a helper inside the research runner:
The runner's run-config builder (not included) grew the four-key routing when a spec that declared
0.001 was found paying it on ONE sleeve of four (BTC 0.000500, MGC
0.000300, GBPUSD ~0.000072 — each sub-engine reads its own key). That fix
landed in the research runner and `xm backtest`, which is the entry point that
actually reaches cross-market runs, never got the equivalent — it had no
cost flag at all, so every xm run fell through to those same hardcoded
defaults. Two builders, one of which was fixed: the enumeration has to
live somewhere neither owns, or the next engine added drifts them apart
again the same way.

The keys are NOT interchangeable and the list is not obviously complete,
which is the whole reason it is written down once:

  slippage      one shared key read by FIVE engines — crypto,
                global_futures, china_futures, china_a, india_equity
  slippage_us   global_equity, US branch
  slippage_hk   global_equity, HK branch (set by the composite, not the
                caller — omit it and an HK sleeve silently defaults)
  slippage_fx   forex, and ONLY under the engine patch set (not included), which
                adds `price * (1 + direction * slippage_fx)`

Every key takes the SAME per-side fraction. In particular `slippage_fx`
is a fraction, not pips: the patched forex engine applies it
proportionally and recomputes per bar. Converting bps to a pip figure
here would hand the fx sleeve the fixed absolute offset the patch exists
to bypass — the drift bug, reintroduced one layer up at config-build
time. Absent the key entirely, forex reverts to that pip model, so a
wiped the engine patch set (not included) silently un-costs one sleeve of four (see
`runner_audit.audit_declarations`).
"""

from __future__ import annotations

COST_KEYS: tuple[str, ...] = (
    "slippage", "slippage_us", "slippage_hk", "slippage_fx",
)


def route_cost_bps(cost_bps_per_side: float) -> dict[str, float]:
    """Every engine key a declared per-side cost must reach, as fractions.

    `0` is allowed and means a declared, deliberate zero — which is not
    the same thing as an undeclared run, where each engine picks its own
    default and nothing says so. Gate G-B refuses zero at the spec layer;
    this function's job is only that whatever was declared arrives
    everywhere.
    """
    bps = float(cost_bps_per_side)
    if bps < 0 or bps != bps or bps in (float("inf"), float("-inf")):
        raise ValueError(
            f"cost_bps_per_side must be a finite non-negative number, got "
            f"{cost_bps_per_side!r} — a negative or NaN cost would be paid "
            f"as a rebate by every sleeve"
        )
    rate = bps / 10000.0
    return {k: rate for k in COST_KEYS}
