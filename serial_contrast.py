#!/usr/bin/env python3
"""M-B: the serial-structure contrast.

Second member of advisory class M. M-A resamples contiguous blocks, which
PRESERVES the realized serial structure of the return stream. M-B runs the
same machinery at L=1 — i.i.d. single-observation resampling, which DESTROYS
it — and reports the signed difference.

The question, stated sign-agnostically:

    how much, and in which direction, does the realized serial structure
    move the tail?

NOT "how much of the tail comes from clustering", which was the original
wording and presupposes a positive contribution the anchors do not support.

RECOUNTED 2026-08-27 against the test this file actually implements
(`ac1_abs` vs `power_floor`), because "the four archived anchors that
actually carry volatility clustering" could not be reproduced from the
cached results and nobody could say which four were meant. Measured fresh
on every archived return stream, ALL SIX clear their 2/√n floor:

    test #12 +0.4024 (7.1x)   test #8/test #11 +0.3634 (6.5x)
    test #18 +0.2937 (5.2x)   test #19       +0.1978 (3.5x)
    xm4v2 +0.0658 (1.7x)   xm4         +0.0446 (1.2x)

So the count was six, not four. The likeliest source of the four is the
gap in that column — the four ap_ runs clear by 3.5-7.1x while the two xm
runs only just clear — but that is a reading of the numbers, not the test,
and the test is what the code declines on.

Direction splits evenly rather than two-thirds. Destroying the structure
moves the p99 drawdown DEEPER on three (test #18 -6.48pp, test #8 -4.53pp,
test #12 -1.01pp) and SHALLOWER on three (xm4v2 +4.20pp, xm4 +1.80pp,
test #19 +0.89pp); after CI that is two `shallows_tail`, one `deepens_tail`
and three `negligible`. A probe named for a "contribution" would report a
negative headline half the time, not two-thirds — and no direction rule is
claimed in either direction, which is the whole point of the sign-agnostic
wording. (xm4's reading is retained here as a measurement of its own
return stream; it is not a valid anchor at its declared capital — see
monte_carlo_probe's anchor-count correction.)

Sign convention, stated once and used everywhere:

    delta = statistic(L=1) - statistic(L=primary)

    delta < 0  i.i.d. is DEEPER  -> the serial structure was SHALLOWING the
                                    tail (protective; consistent with blocks
                                    preserving short-horizon mean reversion)
    delta > 0  i.i.d. is SHALLOWER -> the serial structure was DEEPENING the
                                    tail (the QRM premise)

`serial_structure_effect` names what the SERIAL STRUCTURE does, not what L=1
does, because that is the quantity a reader cares about.

Two design decisions taken deliberately against fitted constants (human
call 2026-08-26), both for the same reason an earlier guessed threshold had to be
demoted — a magnitude picked from a handful of anchors is a coin flip with
extra steps:

  · POWER FLOOR is tied to sample size, not to a fixed |ac1|. Under the null
    of no serial dependence the lag-1 autocorrelation of a length-n series has
    standard error ~1/sqrt(n), so ~2/sqrt(n) is the conventional 95% band. A
    run whose source series does not clear that bar has NO POWERED CONTRAST —
    there is no serial structure to destroy — and M-B declines with a power
    statement rather than reporting a difference as if it meant something.
    Same discipline as G-C/G-F reporting detection power beside pass/fail
.

  · NEGLIGIBLE is not a guessed magnitude band. It is defined as "the delta's
    own confidence interval includes zero", with the CI built by resampling
    the two max-drawdown distributions. Sample-size aware and unfitted, the
    same shape as M-A's Wilson interval on P(worse).

Advisory-class M throughout: M-B cannot block or flip a verdict. The design's
`cannot reach _grade` control covers it unmodified — that control asserts no
M-token reaches the grading path at all, not specifically M-A's.

Own artifact (`serial_contrast.json`), NOT an extension of M-A's
`monte_carlo.json`: separate advisory tools get separate
artifacts, following P-A's precedent. M-B can decline independently of
whether M-A succeeded on the same run, which is cleaner as its own file than
as null-field handling inside a shared one; and bumping M-A's schema for an
unrelated tool's fields would couple two version lifecycles for no benefit.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from monte_carlo_probe import (
    Decline,
    bootstrap,
    load_stream,
    max_drawdown,
    recompound,
)

SCHEMA = "m-b/1"
DEFAULT_PATHS = 3000
DEFAULT_BOOT = 2000       # replicates for the delta's CI
SEED = 20260826


# ---------------------------------------------------------------- measures


def ac1_abs(rets: np.ndarray) -> float:
    """Lag-1 autocorrelation of |demeaned returns| — the volatility-clustering
    measure. Uses |r| rather than r because that is the structure block
    resampling actually preserves; signed autocorrelation is reported
    separately as context, not as the power test."""
    a = np.abs(rets - rets.mean())
    if len(a) < 3 or a.std() == 0:
        return 0.0
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])


def ac1_signed(rets: np.ndarray) -> float:
    if len(rets) < 3 or rets.std() == 0:
        return 0.0
    return float(np.corrcoef(rets[:-1], rets[1:])[0, 1])


def power_floor(n: int) -> float:
    """~95% band for a lag-1 autocorrelation under the null of no serial
    dependence. Tied to n deliberately: a fixed cutoff is right for some run
    lengths and wrong for others."""
    return 2.0 / math.sqrt(n)


def ac1_of_paths(drawn: np.ndarray) -> float:
    """Mean lag-1 |r| autocorrelation across resampled paths — used to show
    the contrast's own precondition holds (blocks preserve, L=1 destroys)."""
    a = np.abs(drawn - drawn.mean(axis=1, keepdims=True))
    # Demean the |·| series too. Without this the expression below is a cosine
    # similarity between two NON-NEGATIVE vectors, which is strongly positive
    # by construction — it read +0.58 on a pure i.i.d. row against a true
    # Pearson of -0.06, and would have reported clustering that is not there.
    a = a - a.mean(axis=1, keepdims=True)
    num = (a[:, :-1] * a[:, 1:]).sum(axis=1)
    den = np.sqrt((a[:, :-1] ** 2).sum(axis=1) * (a[:, 1:] ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / np.where(den == 0, np.nan, den)
    return float(np.nanmean(r))


# ---------------------------------------------------------------- the CI


def delta_ci(a: np.ndarray, b: np.ndarray, q: float, n_boot: int,
             rng: np.random.Generator) -> tuple[float, float, float]:
    """Percentile CI for percentile-q(b) - percentile-q(a), by resampling
    both distributions. Returns (point, lo, hi)."""
    point = float(np.percentile(b, q) - np.percentile(a, q))
    na, nb = len(a), len(b)
    ia = rng.integers(0, na, size=(n_boot, na))
    ib = rng.integers(0, nb, size=(n_boot, nb))
    da = np.percentile(a[ia], q, axis=1)
    db = np.percentile(b[ib], q, axis=1)
    d = db - da
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def classify(point: float, lo: float, hi: float) -> str:
    """What the SERIAL STRUCTURE does. Negligible == CI includes zero."""
    if lo <= 0.0 <= hi:
        return "negligible"
    return "shallows_tail" if point < 0 else "deepens_tail"


# ---------------------------------------------------------------- contrast


def contrast(run_dir: Path, n_paths: int = DEFAULT_PATHS,
             n_boot: int = DEFAULT_BOOT, seed: int = SEED) -> dict:
    t0 = time.time()
    stream = load_stream(run_dir)
    rets, start = stream["rets"], stream["start_equity"]
    n = stream["n_bars"]

    # -- power precondition: is there serial structure to destroy at all? --
    ac_src = ac1_abs(rets)
    floor = power_floor(n)
    if abs(ac_src) < floor:
        raise Decline(
            f"no powered contrast — source |r| lag-1 autocorrelation "
            f"{ac_src:+.4f} does not clear the {floor:+.4f} band "
            f"(2/sqrt(n), n={n}). There is no serial structure for L=1 to "
            f"destroy, so any measured difference would be resampling noise")

    l_primary = max(2, round(n ** (1 / 3)))
    rng = np.random.default_rng(seed)

    from monte_carlo_probe import block_indices
    idx_p = block_indices(n, l_primary, n_paths, rng)
    idx_i = block_indices(n, 1, n_paths, rng)
    drawn_p, drawn_i = rets[idx_p], rets[idx_i]

    def _mdd(drawn):
        curves = start * np.concatenate(
            [np.ones((n_paths, 1)), np.cumprod(1.0 + drawn, axis=1)], axis=1)
        peak = np.maximum.accumulate(curves, axis=1)
        return np.min(curves / peak - 1.0, axis=1)

    mdd_p, mdd_i = _mdd(drawn_p), _mdd(drawn_i)

    d99, lo99, hi99 = delta_ci(mdd_p, mdd_i, 1, n_boot, rng)
    d95, lo95, hi95 = delta_ci(mdd_p, mdd_i, 5, n_boot, rng)

    rec = stream["recorded_mdd"]
    pw_p = float((mdd_p < rec).mean())
    pw_i = float((mdd_i < rec).mean())

    effect = classify(d99, lo99, hi99)
    result = {
        "schema": SCHEMA,
        "status": "ok",
        "run_dir": str(run_dir),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_bars": n,
        "n_paths": n_paths,
        "block_length_primary": l_primary,
        "sign_convention": "delta = stat(L=1) - stat(L=primary); "
                           "negative means i.i.d. is deeper, i.e. the serial "
                           "structure was shallowing the tail",
        "power": {
            "ac1_abs_source": ac_src,
            "ac1_signed_source": ac1_signed(rets),
            "floor_2_over_sqrt_n": floor,
            "powered": True,
            "ac1_abs_paths_primary": ac1_of_paths(drawn_p),
            "ac1_abs_paths_iid": ac1_of_paths(drawn_i),
        },
        "tail_delta_p99": {"point": d99, "ci_lo": lo99, "ci_hi": hi99},
        "tail_delta_p95": {"point": d95, "ci_lo": lo95, "ci_hi": hi95},
        "p_worse_delta": pw_i - pw_p,
        "p_worse": {"primary": pw_p, "iid": pw_i},
        "serial_structure_effect": effect,
        "caveats": [
            "Advisory only — M-B cannot block or flip a verdict.",
            "`negligible` means the delta's CI includes zero, not that the "
            "effect is small by some fitted magnitude.",
            "The sign is a property of THIS return stream. Across the five "
            "archived constructions it is confounded with engine, so no rule "
            "about when the sign flips is claimed. Six run dirs "
            "carry readings, but xm4/xm4v2 are one spec at two capital "
            "levels — see monte_carlo_probe's anchor-count correction.",
        ],
        "message": _message(effect, d99, lo99, hi99, ac_src, floor, l_primary),
        "elapsed_s": round(time.time() - t0, 2),
    }
    # Cache from contrast() rather than from main() only — same reason as
    # M-A above: the research runner reaches this through annotate_for_journal, which
    # never touched the CLI cache, so no M-B artifact was ever written for
    # a graded run.
    try:
        (Path(run_dir) / "serial_contrast.json").write_text(
            json.dumps(result, indent=2, default=str))
    except OSError:
        pass
    return result


def _message(effect: str, d: float, lo: float, hi: float,
             ac: float, floor: float, block: int) -> str:
    if effect == "negligible":
        head = ("M-B: negligible — the serial structure's effect on the p99 "
                f"drawdown is {d*100:+.2f}pp with a 95% CI of "
                f"[{lo*100:+.2f}, {hi*100:+.2f}]pp, which includes zero")
    else:
        verb = "shallowing" if effect == "shallows_tail" else "deepening"
        head = (f"M-B: {effect} — destroying the realized serial structure "
                f"moves the p99 drawdown {d*100:+.2f}pp "
                f"(95% CI [{lo*100:+.2f}, {hi*100:+.2f}]pp), i.e. that "
                f"structure was {verb} the tail")
    return (head + f"; L={block} vs L=1, source |r| autocorrelation "
            f"{ac:+.3f} against a {floor:+.3f} power floor. Advisory only.")


def annotate_for_journal(run_dir: str | Path) -> str:
    """Hook entry point. Never raises; a decline is a line."""
    try:
        return contrast(Path(run_dir))["message"]
    except Decline as exc:
        return f"M-B: could not run ({exc})"


# ---------------------------------------------------------------- selftest


def _synth_trending(reps: int = 12) -> list[float]:
    """Serial structure that DEEPENS the tail: runs of consecutive losses
    (signed momentum) separated by quiet recovery — blocks keep the runs
    intact, i.i.d. breaks them up. |r| clusters, so it clears the floor."""
    out: list[float] = []
    for _ in range(reps):
        out += [-0.030] * 8          # a contiguous losing streak
        out += [0.008] * 22          # quiet recovery
    return out


def _synth_reverting(reps: int = 12) -> list[float]:
    """Serial structure that SHALLOWS the tail: alternating large moves
    (mean reversion) inside volatile stretches, then quiet stretches. Blocks
    keep each loss next to its bounce; i.i.d. can stack losses. |r| clusters
    via the loud/quiet alternation, so it clears the floor."""
    out: list[float] = []
    for _ in range(reps):
        for _ in range(8):
            out += [-0.045, 0.047]   # loud, mean-reverting
        out += [0.001] * 14          # quiet
    return out


def selftest() -> int:
    fails: list[str] = []

    def say(ok: bool, label: str, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {detail}" if detail else ""))
        if not ok:
            fails.append(label)

    print("M-B selftest")
    rng = np.random.default_rng(3)

    # -- 1. autocorrelation control: preserved vs destroyed, must DIFFER ----
    clustered = np.array(_synth_trending(), dtype=float)
    n = len(clustered)
    L = max(2, round(n ** (1 / 3)))
    from monte_carlo_probe import block_indices
    dp = clustered[block_indices(n, L, 400, np.random.default_rng(1))]
    di = clustered[block_indices(n, 1, 400, np.random.default_rng(1))]
    ap, ai = ac1_of_paths(dp), ac1_of_paths(di)
    say(ap > 0.10 and abs(ai) < 0.05,
        "control: blocks preserve |r| autocorrelation, L=1 destroys it",
        f"source {ac1_abs(clustered):+.3f} -> L={L} {ap:+.3f}, L=1 {ai:+.3f}")

    iid = rng.normal(0.0005, 0.012, 400)
    say(abs(ac1_abs(iid)) < power_floor(len(iid)),
        "control: an i.i.d. series carries no structure to preserve",
        f"|ac1| {abs(ac1_abs(iid)):.4f} < floor {power_floor(len(iid)):.4f}")

    # -- 2. SIGN FIDELITY, BOTH DIRECTIONS ---------------------------------
    # Without both, a sign-agnostic probe has only ever been seen reporting
    # one sign — the gap 14f-6 exists to close for M-A's threshold.
    def _effect(series: list[float]) -> tuple[str, float]:
        a = np.array(series, dtype=float)
        nn = len(a)
        ll = max(2, round(nn ** (1 / 3)))
        r2 = np.random.default_rng(7)
        ip = block_indices(nn, ll, 2500, r2)
        ii = block_indices(nn, 1, 2500, r2)

        def m(drawn):
            c = 100_000.0 * np.concatenate(
                [np.ones((2500, 1)), np.cumprod(1.0 + a[drawn], axis=1)], axis=1)
            pk = np.maximum.accumulate(c, axis=1)
            return np.min(c / pk - 1.0, axis=1)
        d, lo, hi = delta_ci(m(ip), m(ii), 1, 800, r2)
        return classify(d, lo, hi), d

    e_tr, d_tr = _effect(_synth_trending())
    e_rv, d_rv = _effect(_synth_reverting())
    say(e_tr == "deepens_tail", "sign fidelity: trending book reads deepens_tail",
        f"delta {d_tr*100:+.2f}pp -> {e_tr}")
    say(e_rv == "shallows_tail", "sign fidelity: reverting book reads shallows_tail",
        f"delta {d_rv*100:+.2f}pp -> {e_rv}")
    say(e_tr != e_rv and (d_tr > 0) != (d_rv > 0),
        "sign fidelity: the two fixtures report OPPOSITE signs",
        f"{d_tr*100:+.2f}pp vs {d_rv*100:+.2f}pp")

    # -- 3. zero-power decline ---------------------------------------------
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); (d / "artifacts").mkdir()
        flat = rng.normal(0.0004, 0.01, 600)
        eq = recompound(flat, 100_000.0)
        rows = ["timestamp,ret,equity,drawdown,benchmark_equity,active_ret"]
        rows.append(f"2020-01-01,0.0,{eq[0]},0.0,100000.0,0.0")
        for i, r in enumerate(flat):
            rows.append(f"2020-01-{i+2:02d},{r},{eq[i+1]},0.0,100000.0,0.0")
        (d / "artifacts" / "equity.csv").write_text("\n".join(rows))
        try:
            contrast(d, n_paths=300, n_boot=100)
            say(False, "zero-power source declines with a power statement")
        except Decline as exc:
            say("no powered contrast" in str(exc),
                "zero-power source declines with a power statement",
                str(exc)[:64])

    # -- 4. negligible is CI-defined, not magnitude-defined -----------------
    say(classify(-0.004, -0.02, 0.01) == "negligible"
        and classify(-0.004, -0.02, -0.001) == "shallows_tail",
        "negligible is defined by the CI including zero, not by size",
        "same point estimate, different CI, different label")

    print(f"\n{len(fails)} failed" if fails else "\nall selftest checks passed")
    return 1 if fails else 0


# ---------------------------------------------------------------- cli


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip().split("\n\n")[0])
        print("\nusage: serial_contrast.py <run_dir> [--json] [--no-cache]"
              "\n       serial_contrast.py selftest")
        return 2
    if argv[1] == "selftest":
        return selftest()

    run_dir = Path(argv[1]).expanduser()
    try:
        res = contrast(run_dir)
    except Decline as exc:
        print(f"M-B: could not run ({exc})")
        return 1
    if "--json" in argv:
        print(json.dumps(res, indent=2))
    else:
        print(res["message"])
        p = res["power"]
        print(f"  power: source |r| ac1 {p['ac1_abs_source']:+.3f} vs floor "
              f"{p['floor_2_over_sqrt_n']:+.3f}; paths L=prim "
              f"{p['ac1_abs_paths_primary']:+.3f}, L=1 "
              f"{p['ac1_abs_paths_iid']:+.3f}")
        print(f"  p99 delta {res['tail_delta_p99']['point']*100:+.2f}pp "
              f"[{res['tail_delta_p99']['ci_lo']*100:+.2f}, "
              f"{res['tail_delta_p99']['ci_hi']*100:+.2f}]  |  "
              f"p95 delta {res['tail_delta_p95']['point']*100:+.2f}pp")
    if "--no-cache" not in argv:
        (run_dir / "serial_contrast.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
