#!/usr/bin/env python3
"""M-A: the path-resampling probe.

First member of probe class M (Monte Carlo / path resampling) — a different
letter space from both the G-gates and P: G findings block verdicts (constraint 7); P findings annotate them (implementation sensitivity — same
market history, different code); M findings annotate them for *path* risk —
same implementation, a different draw of the return stream's ordering and
composition. M-A can never block or flip a verdict.

What gap this fills: nothing else in the stack characterises the path
a strategy lived through. G-A bootstraps trade/event returns for a CI on the
*mean* — resampling for a mean discards order entirely, so it cannot speak to
drawdown, time under water, or ruin. G-D tests the mean across folds. Criterion
5 / LOO tests concentration in a name. P-A tests implementation sensitivity.
None produces a distribution of equity curves.

Mechanism:

  · Source of truth is `artifacts/equity.csv`, column `ret` — the daily return
    stream, which has ALREADY aggregated concurrent positions into one number
    per bar. This is the correction a design review forced. The superseded design
    resampled per-trade returns from trades.csv; those are *per-position*
    returns from a book holding ~22 positions at once (test #18), so permuting
    them treats contemporaneous, market-correlated outcomes as independent
    sequential draws, and recompounding them at full book weight overshot
    test #18's recorded terminal equity by a factor of ~215,000.
  · Moving-block bootstrap WITH REPLACEMENT: draw ceil(N/L) blocks of length L
    uniformly with replacement from the N-L+1 start offsets, concatenate,
    truncate to N, recompound multiplicatively from recorded start equity.
  · Engine-agnostic: needs nothing from any engine's internals, so it reaches
    the research runner, xm and trading_terminal uniformly — the reach argument
    that chose contract-level replay over P-A-style sizing-aware replay is
    untouched by the rewrite.

WITH REPLACEMENT IS LOAD-BEARING. A strict permutation of the return set —
even one partitioned into blocks — leaves terminal equity exactly invariant,
because prod(1+r) commutes just as surely as sum(pnl) does. That invariance is
what killed the trade-space design one level down. Replacement is the only
reason terminal-equity dispersion is a real quantity here. `selftest` carries
a control that runs both modes and requires them to DIFFER — a
permutation bug is otherwise indistinguishable from a genuinely path-insensitive
strategy.

Preconditions, each a fail-safe decline (visible, never silent, never a block):
  1. artifacts/equity.csv present with `ret` and `equity` columns;
  2. enough bars to form blocks (N >= 4*L_max);
  3. all returns finite;
  4. fidelity — the original-order, unresampled replay reproduces the run's
     recorded final equity to the cent and its max drawdown, else the
     distribution would be built around something other than the graded path.

Scope caveats, pinned so a quiet M-A is never over-read:
  · Measures path-dependence of the REALIZED return stream, holding the
    strategy's own sizing behaviour fixed as it actually occurred. It does not
    re-run admission logic — nothing here speaks to how the strategy would
    have sized differently down a counterfactual path (P-A's territory).
  · Block bootstrap preserves clustering only within a block; L is swept and
    reported precisely because no single value is right.
  · Event-study engines are out of scope — and structurally so: their
    run dirs carry no equity.csv at all.
  · A quiet M-A is a property of THIS return stream's path-sensitivity, not a
    claim the strategy is safe going forward (the oracle gap).

Thresholds are deliberately unset — they need calibration against real
graded runs, the way earlier probe thresholds were, and their lesson is that a threshold
with no discriminating power between anchors is worse than none at all.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# m-a/2 (2026-08-26): the time-under-water diagnostic swap. Bumped
# rather than declared additive, deliberately — `censored_share` was RENAMED
# (to `ends_under_water_share`) and its headline role taken by a different
# quantity, so a reader of an m-a/1 file and an m-a/2 file would get different
# answers from the same key name. Additive changes would not need this; a
# rename of a field that was being cited as evidence does.
SCHEMA = "m-a/2"
DEFAULT_PATHS = 2000
SWEEP = (5, 10, 21, 63)          # L=1 is M-B's question, deliberately absent
FIDELITY_EQ_TOL = 0.01           # one cent
FIDELITY_DD_TOL = 1e-9

# --- PROVISIONAL threshold --------------------------
# Two-sided, on P(resampled path worse than realized). NOT fitted to the
# archived anchors: a boundary derived from the only handful of points
# available cannot be checked against those same points without circularity.
# This is the ordinary tail-extremity convention (top/bottom decile) instead,
# which is defensible without reference to the anchor set — and is why the
# 2026-08-27 anchor correction below leaves the boundary untouched.
#
# ANCHOR COUNT CORRECTED 2026-08-27: six cached readings, but FIVE distinct
# constructions. `xm4` and `xm4v2` are the same spec — identical codes,
# window and signal_engine.py, verified byte-for-byte — differing only in
# that xm4 declared its capital under `initial_capital`, a key nothing
# reads, so it ran at the engine's BaseEngine 1,000,000 default. At 10x the declared
# book it could afford 2 GC.COMEX contracts (~371k of notional); xm4v2 at
# 100,000 never filled that sleeve at all. So xm4's return stream is a
# FOUR-sleeve book that the declared capital could not have produced, and
# it is not an independent anchor. The low-side anchor is xm4v2 at 19.9%,
# not xm4 at 14.3%, and the honest span is 19.9%->79.2% over five
# constructions. xm4 is kept as a cached reading and as t_ma_fidelity's
# replay fixture — a valid self-consistency check whatever capital it ran
# at — but must not be counted as a sixth construction or cited as the
# low-side extreme.
#
#   >= FLAG_HIGH  the realized path sits in the best decile of what could
#                 have happened — the run's own drawdown record probably
#                 understates the risk this construction carries.
#   <= FLAG_LOW   the realized path sits in the worst decile — the live
#                 record probably overstates typical risk.
#
# Deliberately loose. M-A is advisory-only, so under-flagging costs a missed
# annotation for one cycle, while over-flagging on ordinary variance trains
# readers to skip the advisory entirely — the standard failure of a
# too-sensitive alert. Tighten as anchors accumulate, not before. None of the
# five current constructions crosses it (test #18 at 79.2% is nearest, 10.8pp
# short; xm4v2 at 19.9% nearest on the low side), which is why `selftest`
# carries fixtures built to trip each side: a threshold never observed to
# fire has not been shown capable of firing.
FLAG_HIGH = 0.90
FLAG_LOW = 0.10
THRESHOLD_STATUS = "provisional"
Z_95 = 1.959963985


class Decline(Exception):
    """A visible refusal to run. Never cached, never a block."""


# ---------------------------------------------------------------- loading


def load_stream(run_dir: Path) -> dict:
    """Read the daily return stream off the contract. Declines are loud."""
    path = run_dir / "artifacts" / "equity.csv"
    if not path.exists():
        # Say the true reason, not a plausible one. A run dir that is simply
        # absent is a different fact from one that exists without an equity
        # path, and only the second is the event-study case.
        if not run_dir.exists():
            raise Decline(f"run dir does not exist: {run_dir}")
        raise Decline(
            f"no equity.csv at {path} — the run dir exists but carries no "
            "equity path; event-study run dirs carry none by construction")
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise Decline("equity.csv is empty")
    for col in ("ret", "equity"):
        if col not in rows[0]:
            raise Decline(f"equity.csv has no '{col}' column "
                          f"(found: {', '.join(rows[0])})")

    rets = np.array([float(r["ret"]) for r in rows], dtype=float)
    eq = np.array([float(r["equity"]) for r in rows], dtype=float)
    if not np.all(np.isfinite(rets)):
        raise Decline(f"{int((~np.isfinite(rets)).sum())} non-finite values in `ret`")
    if eq[0] <= 0:
        raise Decline(f"non-positive starting equity {eq[0]}")

    return {
        "rets": rets,
        "start_equity": float(eq[0]),
        "recorded_final": float(eq[-1]),
        "recorded_mdd": float(max_drawdown(eq)),
        "n_bars": len(rets),
    }


# ---------------------------------------------------------------- path stats


def max_drawdown(curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def recompound(rets: np.ndarray, start: float) -> np.ndarray:
    return start * np.concatenate([[1.0], np.cumprod(1.0 + rets)])


def _curve_stats(curves: np.ndarray) -> dict:
    """Vectorised max-DD / longest-time-under-water over a (paths, bars) block."""
    peak = np.maximum.accumulate(curves, axis=1)
    mdd = np.min(curves / peak - 1.0, axis=1)

    underwater = curves < peak
    n_paths, n_cols = underwater.shape
    run = np.zeros(n_paths, dtype=np.int64)
    best = np.zeros(n_paths, dtype=np.int64)
    for j in range(n_cols):
        col = underwater[:, j]
        run = np.where(col, run + 1, 0)
        best = np.maximum(best, run)

    # `run` now holds the still-open run at the final bar. A path's longest
    # run is genuinely truncated by the window only when that open run IS the
    # longest — which is a far smaller set than "ends underwater" (measured
    # 21.5% vs 91.5% on test #18). Both are reported, neither mislabelled.
    ends_uw = underwater[:, -1]
    longest_censored = (run == best) & ends_uw

    # Share of bars below the running peak. Uncensored by construction — it
    # needs no recovery event. NOTE the N+1 convention: `curves` carries the
    # starting point, which is never underwater, so the attainable maximum is
    # n_cols-1 / n_cols, not 1.0. Fixtures pin against that, not against ~100%.
    return {
        "mdd": mdd,
        "tuw": best,
        "suw": underwater.mean(axis=1),
        "ends_under_water": ends_uw,
        "longest_censored": longest_censored,
        "final": curves[:, -1],
        "n_cols": n_cols,
    }


# ---------------------------------------------------------------- resampling


def block_indices(n: int, block: int, n_paths: int, rng: np.random.Generator,
                  mode: str = "replacement") -> np.ndarray:
    """Index matrix of shape (n_paths, n).

    mode="replacement"  CIRCULAR block bootstrap — blocks drawn WITH
                        replacement from every start offset, wrapping past the
                        end of the series. Some periods repeat, others drop
                        out. This is M-A.

                        Circular, not plain moving-block, and that is a
                        measured correction rather than a preference: the
                        moving-block version restricts starts to [0, n-L] so
                        an observation at index j is reachable only from
                        starts in [j-L+1, j], which collapses to a single
                        start at each endpoint. Measured on a 250-bar series
                        at L=10, that under-sampled the first and last bars by
                        10.9x relative to the interior (0.10 vs 1.04). For a
                        backtest that means the earliest and most recent
                        periods are quietly down-weighted, understating the
                        tail whenever the worst stretch sits near either end.
                        Wrapping gives every observation exactly equal
                        probability; `selftest` asserts the uniformity rather
                        than trusting this comment.
    mode="permutation"  contiguous partition, block order shuffled, no
                        replacement. Every return appears exactly once, so
                        terminal equity is invariant. This is the
                        CONTROL — never a production mode.
    """
    n_blocks = math.ceil(n / block)

    if mode == "replacement":
        starts = rng.integers(0, n, size=(n_paths, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
        return idx.reshape(n_paths, -1)[:, :n]

    if mode == "permutation":
        parts = [np.arange(i, min(i + block, n)) for i in range(0, n, block)]
        out = np.empty((n_paths, n), dtype=np.int64)
        for p in range(n_paths):
            order = rng.permutation(len(parts))
            out[p] = np.concatenate([parts[i] for i in order])
        return out

    raise Decline(f"unknown resampling mode {mode!r}")


def bootstrap(rets: np.ndarray, start: float, block: int, n_paths: int,
              rng: np.random.Generator, mode: str = "replacement") -> dict:
    n = len(rets)
    idx = block_indices(n, block, n_paths, rng, mode=mode)
    drawn = rets[idx]
    curves = start * np.concatenate(
        [np.ones((n_paths, 1)), np.cumprod(1.0 + drawn, axis=1)], axis=1)
    return _curve_stats(curves)


# ---------------------------------------------------------------- the probe


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    P(worse) is a binomial proportion over n_paths draws, so it carries
    sampling noise of its own — at n=2000 and p~0.8 that is roughly +/-1.8pp.
    Reported beside the point estimate so an anchor landing near a flag
    boundary is visibly near it rather than apparently exactly at it.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def classify(p_worse: float, lo: float, hi: float) -> dict:
    """Apply the provisional two-sided flag.

    Flags on the point estimate; reports separately whether the confidence
    band straddles the boundary, which is the honest reading for an anchor
    sitting close to it.
    """
    if p_worse >= FLAG_HIGH:
        flag, note = "path-flattered", (
            "realized drawdown sits in the best decile of resampled paths — "
            "this run's own record likely understates the drawdown this "
            "construction can produce")
    elif p_worse <= FLAG_LOW:
        flag, note = "path-punished", (
            "realized drawdown sits in the worst decile of resampled paths — "
            "this run's own record likely overstates its typical drawdown")
    else:
        flag, note = "bounded", (
            "realized drawdown sits inside the central 80% of resampled "
            "paths — no path-extremity annotation from this run")

    borderline = (flag == "bounded" and (hi >= FLAG_HIGH or lo <= FLAG_LOW)) \
        or (flag != "bounded" and lo < FLAG_HIGH <= hi) \
        or (flag != "bounded" and lo <= FLAG_LOW < hi)
    return {
        "flag": flag,
        "note": note,
        "borderline": bool(borderline),
        "threshold_status": THRESHOLD_STATUS,
    }


def probe(run_dir: Path, n_paths: int = DEFAULT_PATHS, seed: int = 20260826,
          sweep: tuple[int, ...] = SWEEP, cache: bool = True) -> dict:
    t0 = time.time()
    stream = load_stream(run_dir)
    rets, start = stream["rets"], stream["start_equity"]
    n = stream["n_bars"]

    if n < 4 * max(sweep):
        raise Decline(f"{n} bars is too few for a block sweep up to L="
                      f"{max(sweep)} (need >= {4 * max(sweep)})")

    # -- 14f-3 fidelity: the base case must reproduce the graded numbers ----
    base = recompound(rets, start)
    base_final, base_mdd = float(base[-1]), max_drawdown(base)
    eq_err = base_final - stream["recorded_final"]
    dd_err = base_mdd - stream["recorded_mdd"]
    if abs(eq_err) > FIDELITY_EQ_TOL or abs(dd_err) > FIDELITY_DD_TOL:
        raise Decline(
            "fidelity check failed — original-order replay does not reproduce "
            f"the recorded path (equity {base_final:,.2f} vs "
            f"{stream['recorded_final']:,.2f}, err {eq_err:+.4f}; "
            f"max DD {base_mdd:+.6f} vs {stream['recorded_mdd']:+.6f}, "
            f"err {dd_err:+.2e})")

    rng = np.random.default_rng(seed)
    l_primary = max(2, round(n ** (1 / 3)))

    by_block = {}
    for block in sorted(set(sweep) | {l_primary}):
        s = bootstrap(rets, start, block, n_paths, rng)
        k_worse = int((s["mdd"] < stream["recorded_mdd"]).sum())
        ci = wilson(k_worse, n_paths)
        by_block[block] = {
            "block_length": block,
            "max_dd": {
                "median": _pct(s["mdd"], 50),
                "p95": _pct(s["mdd"], 5),      # p95 WORST = 5th pct of a negative
                "p99": _pct(s["mdd"], 1),
                "best": float(s["mdd"].max()),
            },
            # Primary since 2026-08-26: uncensored, no recovery event
            # required. High-baseline by construction — a running peak is only
            # touched at new highs, so a volatile curve sits below it most of
            # the time. The SPREAD is the signal, not the level; reported as a
            # percentile range for that reason.
            "share_under_water": {
                "p5": _pct(s["suw"], 5),
                "p50": _pct(s["suw"], 50),
                "p95": _pct(s["suw"], 95),
                "attainable_max": (s["n_cols"] - 1) / s["n_cols"],
            },
            # Retained as secondary context, with both quantities named for
            # what they are. `longest_run_censored_share` is the honest
            # censoring rate OF THIS STATISTIC; `ends_under_water_share` is a
            # different fact and no longer stands in for it.
            "longest_under_water_run_bars": {
                "median": _pct(s["tuw"], 50),
                "p95": _pct(s["tuw"], 95),
                "longest_run_censored_share": float(s["longest_censored"].mean()),
                "ends_under_water_share": float(s["ends_under_water"].mean()),
            },
            "terminal_equity": {
                "p5": _pct(s["final"], 5),
                "p50": _pct(s["final"], 50),
                "p95": _pct(s["final"], 95),
                "dispersion_ratio": float(
                    (_pct(s["final"], 95) - _pct(s["final"], 5))
                    / _pct(s["final"], 50)),
            },
            "p_worse_than_realized": float(k_worse / n_paths),
            "p_worse_ci95": {"lo": ci[0], "hi": ci[1]},
            **classify(k_worse / n_paths, *ci),
        }

    result = {
        "schema": SCHEMA,
        "status": "ok",
        "run_dir": str(run_dir),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_bars": n,
        "n_paths": n_paths,
        "seed": seed,
        "block_length_primary": l_primary,
        "block_length_note": (
            f"L={l_primary} is round(N**(1/3)), a convention pending "
            "calibration, not a measured optimum — read the sweep"),
        "recorded": {
            "start_equity": start,
            "final_equity": stream["recorded_final"],
            "max_dd": stream["recorded_mdd"],
        },
        "fidelity": {
            "equity_err": eq_err,
            "max_dd_err": dd_err,
            "reproduced": True,
        },
        "by_block": {str(k): v for k, v in by_block.items()},
        "flag": by_block[l_primary]["flag"],
        "flag_note": by_block[l_primary]["note"],
        "borderline": by_block[l_primary]["borderline"],
        "threshold": {
            "status": THRESHOLD_STATUS,
            "high": FLAG_HIGH,
            "low": FLAG_LOW,
            "basis": (
                "tail-extremity convention (top/bottom decile), NOT fitted to "
                "the archived anchor set — a boundary derived from those five "
                "points could not be checked against them without "
                "circularity. Revisit as more equity-curve runs add anchors."),
            "flag_agreement_across_sweep": sorted(
                {v["flag"] for v in by_block.values()}),
        },
        "caveats": [
            "Measures path-dependence of the realized return stream; sizing "
            "behaviour is held as it actually occurred (no admission replay).",
            "Block bootstrap preserves clustering only within a block.",
            "Thresholds are unset — this run reports, it does not judge.",
            "A quiet result is a property of this return stream, not a claim "
            "about forward risk.",
        ],
        "elapsed_s": round(time.time() - t0, 2),
        "message": _message(l_primary, by_block[l_primary], stream, n_paths),
    }
    # Cache from the LIBRARY function, not only from the CLI. Until
    # 2026-09-07 the write lived in main() alone, so a run driven through
    # annotate_for_journal — which is how the research runner calls this — left no
    # artifact at all: M-A's reading survived only as prose in the journal
    # block. P-A has always cached inside probe() (path_sensitivity.py:527);
    # this makes M-A match. Declines never reach here, so they stay uncached.
    # `cache=False` is the CLI's --no-cache: until 2026-09-25 that flag only
    # guarded main()'s duplicate write, so it silently cached anyway.
    if cache:
        try:
            (Path(run_dir) / "monte_carlo.json").write_text(
                json.dumps(result, indent=2, default=str))
        except OSError:
            pass  # an unwritable run dir must never break the annotation
    return result


def _message(block: int, b: dict, stream: dict, n_paths: int) -> str:
    """One line for the journal block. Says what was measured and
    carries the flag; never claims a forward risk envelope."""
    ci = b["p_worse_ci95"]
    head = (f"M-A: {b['flag']} — {b['p_worse_than_realized']*100:.1f}% of "
            f"{n_paths} resampled paths drew a worse max drawdown than the "
            f"realized {stream['recorded_mdd']*100:.2f}% "
            f"(95% CI {ci['lo']*100:.1f}–{ci['hi']*100:.1f}%; "
            f"resampled median {b['max_dd']['median']*100:.2f}%, "
            f"p99 {b['max_dd']['p99']*100:.2f}%)")
    tail = (f"; circular block bootstrap L={block}, threshold "
            f"{THRESHOLD_STATUS} at <={FLAG_LOW*100:.0f}%/"
            f">={FLAG_HIGH*100:.0f}%")
    if b["borderline"]:
        tail += "; BORDERLINE — CI straddles the boundary"
    tail += (". Path-dependence of the realized return stream only; sizing "
             "held as it occurred, and this is not a forward risk claim.")
    return head + tail


def annotate_for_journal(run_dir: str | Path) -> str:
    """The research runner's hook entry point: one line for the journal block.

    Runs (or reads the cached) probe; a decline is a line too — an
    unannotated verdict must say why it is unannotated. Mirrors P-A's
    contract exactly, including that it never raises.
    """
    try:
        return probe(Path(run_dir))["message"]
    except Decline as exc:
        return f"M-A: could not run ({exc})"


# ---------------------------------------------------------------- rendering


def render(res: dict) -> str:
    L = res["block_length_primary"]
    b = res["by_block"][str(L)]
    rec = res["recorded"]
    out = [
        f"M-A path-resampling probe — {Path(res['run_dir']).name}",
        f"  {res['n_bars']} bars · {res['n_paths']} paths/block · "
        f"primary L={L} · {res['elapsed_s']}s",
        f"  fidelity: original-order replay reproduces "
        f"{rec['final_equity']:,.2f} and max DD {rec['max_dd']*100:+.2f}% "
        f"(err {res['fidelity']['equity_err']:+.4f})",
        "",
        f"  realized max DD        {rec['max_dd']*100:+7.2f}%",
        f"  resampled max DD       median {b['max_dd']['median']*100:+7.2f}%"
        f"   p95 {b['max_dd']['p95']*100:+7.2f}%"
        f"   p99 {b['max_dd']['p99']*100:+7.2f}%",
        f"  P(path worse than realized)  {b['p_worse_than_realized']*100:5.1f}%"
        f"  [95% CI {b['p_worse_ci95']['lo']*100:.1f}–"
        f"{b['p_worse_ci95']['hi']*100:.1f}]",
        f"  flag: {b['flag'].upper()}"
        + ("  (borderline — CI straddles the boundary)" if b["borderline"] else "")
        + f"  [threshold {THRESHOLD_STATUS}: "
          f"<={FLAG_LOW*100:.0f}% / >={FLAG_HIGH*100:.0f}%]",
        f"    {b['note']}",
        f"  share of bars underwater  p5 {b['share_under_water']['p5']*100:.1f}%"
        f"   p50 {b['share_under_water']['p50']*100:.1f}%"
        f"   p95 {b['share_under_water']['p95']*100:.1f}%"
        f"   (max attainable {b['share_under_water']['attainable_max']*100:.1f}%"
        f" — spread is the signal, not the level)",
        f"  longest underwater run    median {b['longest_under_water_run_bars']['median']:.0f} bars"
        f"   p95 {b['longest_under_water_run_bars']['p95']:.0f} bars"
        f"   truncated on {b['longest_under_water_run_bars']['longest_run_censored_share']*100:.1f}%"
        f" (paths merely ending underwater: "
        f"{b['longest_under_water_run_bars']['ends_under_water_share']*100:.1f}%)",
        f"  terminal equity        p5 {b['terminal_equity']['p5']:,.0f}"
        f"   p50 {b['terminal_equity']['p50']:,.0f}"
        f"   p95 {b['terminal_equity']['p95']:,.0f}"
        f"   (dispersion {b['terminal_equity']['dispersion_ratio']*100:.1f}%)",
        "",
        "  block-length sensitivity:",
    ]
    for k in sorted(res["by_block"], key=int):
        v = res["by_block"][k]
        out.append(
            f"    L={int(k):3d}  median DD {v['max_dd']['median']*100:+6.2f}%"
            f"   p99 {v['max_dd']['p99']*100:+7.2f}%"
            f"   dispersion {v['terminal_equity']['dispersion_ratio']*100:5.1f}%")
    return "\n".join(out)


# ---------------------------------------------------------------- selftest


def _synthetic(rets: list[float], start: float = 100_000.0) -> dict:
    a = np.array(rets, dtype=float)
    return {"rets": a, "start_equity": start}


def selftest() -> int:
    """Not built until it catches a planted case."""
    rng_seed = 7
    fails = []

    def say(ok: bool, label: str, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}"
              + (f"  — {detail}" if detail else ""))
        if not ok:
            fails.append(label)

    print("M-A selftest")

    # -- 14f-1 planted-fragile book ---------------------------------------
    fragile = [0.003] * 249 + [-0.25]
    f = _synthetic(fragile)
    s = bootstrap(f["rets"], f["start_equity"], 10, 1500,
                  np.random.default_rng(rng_seed))
    med, p99 = _pct(s["mdd"], 50), _pct(s["mdd"], 1)
    say(p99 < med - 0.10, "planted-fragile: tail separates from median",
        f"median {med*100:+.1f}% vs p99 {p99*100:+.1f}%")

    # -- 14f-2 robust book -------------------------------------------------
    robust = [0.0005] * 250
    r = _synthetic(robust)
    s2 = bootstrap(r["rets"], r["start_equity"], 10, 1500,
                   np.random.default_rng(rng_seed))
    say(abs(_pct(s2["mdd"], 1)) < 1e-9, "robust: no drawdown at any percentile",
        f"p99 {_pct(s2['mdd'], 1)*100:+.4f}%")

    # -- 14f-3 fidelity ----------------------------------------------------
    mixed = [0.01, -0.02, 0.015, -0.005, 0.02] * 50
    m = _synthetic(mixed)
    curve = recompound(m["rets"], m["start_equity"])
    want = 100_000.0
    for x in mixed:
        want *= (1.0 + x)
    say(abs(float(curve[-1]) - want) < 1e-6,
        "fidelity: original-order replay reproduces the base case",
        f"{curve[-1]:,.4f} vs {want:,.4f}")

    # -- 14f-4 permutation control (must DIFFER, not merely pass) ---------
    # A permutation of the return set leaves terminal equity invariant, so a
    # permutation bug looks exactly like a path-insensitive strategy. The
    # control proves the production mode is genuinely resampling.
    pf = _synthetic(fragile)
    perm = bootstrap(pf["rets"], pf["start_equity"], 10, 600,
                     np.random.default_rng(rng_seed), mode="permutation")
    repl = bootstrap(pf["rets"], pf["start_equity"], 10, 600,
                     np.random.default_rng(rng_seed), mode="replacement")
    perm_disp = float(perm["final"].std() / perm["final"].mean())
    repl_disp = float(repl["final"].std() / repl["final"].mean())
    say(perm_disp < 1e-12,
        "control: permutation leaves terminal equity invariant",
        f"dispersion {perm_disp:.2e}")
    say(repl_disp > 1e-3,
        "control: replacement produces real terminal dispersion",
        f"dispersion {repl_disp:.4f}")
    say(repl_disp > perm_disp * 1e6,
        "control: the two modes differ by orders of magnitude",
        f"{repl_disp:.4f} vs {perm_disp:.2e}")

    # -- 14f-5 sampling uniformity (added after a measured defect) ---------
    # The first cut used a plain moving-block scheme, whose starts are capped
    # at n-L. That made each endpoint reachable from exactly one start and
    # under-sampled the first/last bars by 10.9x on this fixture — a quiet
    # down-weighting of a backtest's earliest and most recent periods. The
    # circular scheme is the fix; this check is what keeps it fixed.
    n_u, l_u = 250, 10
    idx_u = block_indices(n_u, l_u, 4000, np.random.default_rng(rng_seed))
    freq = np.bincount(idx_u.ravel(), minlength=n_u)
    freq = freq / freq.sum() * n_u
    spread = float(freq.max() / freq.min())
    say(spread < 1.2, "sampling is uniform across positions (circular)",
        f"max/min {spread:.2f}x, endpoints {freq[0]:.2f}/{freq[-1]:.2f}")

    # A plain moving-block control must FAIL that bar — proving the check has
    # power rather than passing because the fixture is easy.
    starts_mb = np.random.default_rng(rng_seed).integers(
        0, n_u - l_u + 1, size=(4000, math.ceil(n_u / l_u)))
    idx_mb = (starts_mb[:, :, None] + np.arange(l_u)[None, None, :]
              ).reshape(4000, -1)[:, :n_u]
    f_mb = np.bincount(idx_mb.ravel(), minlength=n_u)
    f_mb = f_mb / f_mb.sum() * n_u
    say(float(f_mb.max() / f_mb.min()) > 5.0,
        "control: non-circular scheme fails that bar (check has power)",
        f"max/min {f_mb.max() / f_mb.min():.1f}x")

    # -- 14f-6 the threshold must be shown capable of firing, both sides ---
    # None of the five archived constructions crosses 90/10 (test #18 at 79.2%
    # is nearest). A threshold never observed to fire has not been shown capable
    # of firing, so each side gets a fixture built to trip it, plus an
    # ordinary book that must stay bounded — otherwise "nothing fired" is
    # indistinguishable from "nothing can fire".
    def _p_worse(rets: list[float], block: int = 10, n: int = 3000) -> float:
        a = np.array(rets, dtype=float)
        realized = max_drawdown(recompound(a, 100_000.0))
        s = bootstrap(a, 100_000.0, block, n, np.random.default_rng(rng_seed))
        return float((s["mdd"] < realized).mean())

    # Losses maximally spread and each fully recovered before the next, so
    # the realized ordering is close to the kindest available.
    flattered = [(-0.15 if i % 50 == 20 else 0.0035) for i in range(250)]
    p_hi = _p_worse(flattered)
    say(classify(p_hi, *wilson(int(p_hi * 3000), 3000))["flag"] == "path-flattered",
        "threshold fires high: flattered book flagged", f"P(worse) {p_hi*100:.1f}%")

    # The same losses stacked consecutively — the realized path is close to
    # the harshest available, and resampling scatters them.
    punished = [(-0.012 if 60 <= i < 120 else 0.006) for i in range(250)]
    p_lo = _p_worse(punished)
    say(classify(p_lo, *wilson(int(p_lo * 3000), 3000))["flag"] == "path-punished",
        "threshold fires low: punished book flagged", f"P(worse) {p_lo*100:.1f}%")

    # An ordinary book must NOT trip either side — the check that keeps the
    # threshold from being satisfied by everything.
    ordinary = np.random.default_rng(3).normal(0.0004, 0.012, 400).tolist()
    p_mid = _p_worse(ordinary)
    say(classify(p_mid, *wilson(int(p_mid * 3000), 3000))["flag"] == "bounded",
        "control: ordinary book stays bounded", f"P(worse) {p_mid*100:.1f}%")

    # -- 14f-7 share-of-bars-underwater: exact values, then a ranking control
    # Expectations are pinned to the N+1 curve convention (the starting point
    # is carried and is never underwater), NOT to a loose "~100%". A tolerance
    # wide enough to accept 100% would be wide enough to swallow the
    # off-by-one this fixture exists to catch.
    def _suw(rets: list[float]) -> tuple[float, float]:
        a = np.array(rets, dtype=float)
        curve = recompound(a, 100_000.0)
        peak = np.maximum.accumulate(curve)
        uw = curve < peak
        return float(uw.mean()), float((len(curve) - 1) / len(curve))

    # never underwater: monotone non-decreasing
    v, _ = _suw([0.001] * 100)
    say(v == 0.0, "share-underwater: monotone path reads exactly 0", f"{v:.6f}")

    # always underwater after bar 1: one drop, then flat below the peak
    v, cap = _suw([-0.10] + [0.0] * 99)
    say(abs(v - cap) < 1e-12,
        "share-underwater: always-underwater reads the attainable max",
        f"{v:.6f} == {cap:.6f} (N/(N+1), not 1.0)")

    # exactly half: 50 bars climbing to new highs, then 50 bars below peak
    v, _ = _suw([0.01] * 50 + [-0.01] + [0.0] * 49)
    say(abs(v - 50 / 101) < 1e-12,
        "share-underwater: half-and-half reads exactly 50/101",
        f"{v:.6f} == {50/101:.6f}")

    # RANKING CONTROL: the two metrics must rank a constructed pair OPPOSITELY,
    # which is what shows the swap buys information rather than re-parameterising
    # the same quantity. Measured correlation on real data is +0.665 — related,
    # with headroom for exactly this disagreement.
    def _both(rets: list[float]) -> tuple[float, int]:
        a = np.array(rets, dtype=float)
        curve = recompound(a, 100_000.0)
        peak = np.maximum.accumulate(curve)
        uw = curve < peak
        best = run = 0
        for flag in uw:
            run = run + 1 if flag else 0
            best = max(best, run)
        return float(uw.mean()), best

    # (a) frequent shallow dips: underwater often, never for long
    dips = []
    for _ in range(25):
        dips += [0.02, -0.01, 0.005]        # new high, dip, partial recovery
    shallow_share, shallow_run = _both(dips)
    # (b) one long stretch: mostly making new highs, then a single long spell
    # below the peak. First draft of this fixture put both paths at 66% share
    # by coincidence and the control caught it — the pair has to differ on
    # BOTH axes for the ranking to mean anything.
    long_one = [0.01] * 60 + [-0.20] + [0.0] * 14
    long_share, long_run = _both(long_one)

    say(shallow_share > long_share and shallow_run < long_run,
        "control: the two metrics rank a constructed pair oppositely",
        f"shallow share {shallow_share*100:.0f}% / run {shallow_run}  vs  "
        f"long share {long_share*100:.0f}% / run {long_run}")

    # -- decline paths must be visible ------------------------------------
    # Two distinct declines that must not be confused for one another: an
    # absent run dir is a different fact from a run dir with no equity path,
    # and only the second is the event-study case.
    try:
        load_stream(Path("/nonexistent-run-dir"))
        say(False, "decline: absent run dir is visible")
    except Decline as exc:
        say("does not exist" in str(exc), "decline: absent run dir names that",
            str(exc)[:58])

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "artifacts").mkdir()
        try:
            load_stream(Path(td))
            say(False, "decline: run dir without equity.csv is visible")
        except Decline as exc:
            say("no equity.csv" in str(exc) and "event-study" in str(exc),
                "decline: missing equity path names the event-study case", str(exc)[:58])

    print(f"\n{len(fails)} failed" if fails else "\nall selftest checks passed")
    return 1 if fails else 0


# ---------------------------------------------------------------- cli


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip().split("\n\n")[0])
        print("\nusage: monte_carlo_probe.py <run_dir> [--paths N] [--json] "
              "[--no-cache]\n       monte_carlo_probe.py selftest")
        return 2

    if argv[1] == "selftest":
        return selftest()

    run_dir = Path(argv[1]).expanduser()
    n_paths = DEFAULT_PATHS
    if "--paths" in argv:
        n_paths = int(argv[argv.index("--paths") + 1])

    try:
        res = probe(run_dir, n_paths=n_paths, cache="--no-cache" not in argv)
    except Decline as exc:
        # Declines are never cached — a transient state must retry cleanly.
        print(f"M-A: could not run ({exc})")
        return 1

    if "--json" in argv:
        print(json.dumps(res, indent=2))
    else:
        print(render(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
