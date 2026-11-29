"""Graduation gates: grade a backtest result only when its method is sound.

G-A  bootstrap CI required and present        G-B  costs declared
G-D  >= 3 effective walk-forward folds        G-E  baskets benchmarked on their own
                                                   equal-weight buy-and-hold
`_grade` returns (verdict, reasons); a gate failure is `Blocked`, with text that
says how to fix the spec. `_grade_event_study` is the event-study counterpart.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
from pathlib import Path

AP_DIR = Path.home() / ".vibe-trading" / "autopilot"


QUEUE = AP_DIR / "queue.yaml"


def _criteria_hash(h: dict) -> str:
    return hashlib.sha256(json.dumps(
        {"spec": h.get("spec"), "criteria": h.get("criteria")},
        sort_keys=True, default=str).encode()).hexdigest()[:12]


SUNSET_DAYS = 90  # a Cleared verdict expires; status must be re-earned


# The extremity gate. This is a
# DOMAIN-KNOWLEDGE claim, not a boundary fitted to the archive: nothing
# legitimate loses 75+ percentage points to its own benchmark, whatever future
# data shows. That register is what makes the hedged / market-neutral objection
# moot — a defensible hedge trails its benchmark by SOME amount, not by 75pp —
# and it is why this could be adopted ahead of the review trigger, which
# protects the different, still-open question of where a MODERATE threshold
# belongs. The replay's sweep still shows no plateau and its flip lists are one
# registration family's worth of evidence; none of that is settled here.
#
# Deliberately NOT moved to sit in the distribution's natural 15.9pp gap
# (-99.38 .. -83.46). The nearest non-firing row is test #22b at -73.24, just
# 2.76pp away, so 75 splits test #22's own treatment/control pair — a known
# property, accepted, because relocating the line to a gap in the data is
# exactly the distribution-fitting this decision refuses.
BENCHMARK_EXTREMITY_PP = 75.0


def _basket_bh_return(run_dir: str | None, codes: list[str]) -> float | None:
    """Equal-weight buy-and-hold return of the spec's own codes, computed
    from the run's already-downloaded ohlcv artifacts — the honest benchmark
    for a basket strategy. No new data dependency: if the run
    happened, the artifacts exist. Returns None only when they don't."""
    if not run_dir:
        return None
    rets = []
    for code in codes:
        p = Path(run_dir) / "artifacts" / f"ohlcv_{code}.csv"
        if not p.exists():
            continue
        try:
            with open(p, newline="") as f:
                closes = [float(r["close"]) for r in csv.DictReader(f)
                          if r.get("close")]
        except (ValueError, KeyError, OSError):
            continue
        if len(closes) >= 2 and closes[0] > 0:
            rets.append(closes[-1] / closes[0] - 1.0)
    return sum(rets) / len(rets) if rets else None


def _wf_effective(wf: dict) -> tuple[int, float | None, int]:
    """Effective walk-forward folds: a window with
    zero attributed trades AND flat equity is structurally untradeable
    (lookback warmup) — uninformative, so it leaves BOTH the numerator and
    the denominator; it never counts against the strategy and never for it.
    Zero trades alone NEVER excludes: window trades are attributed by
    entry_time, so a window that only holds a position entered earlier
    shows trades=0 with a real return (test #11 window 1: -9.45%, 0 trades —
    genuinely tested, must count). Returns (n_effective, consistency over
    the effective denominator, n_excluded). Falls back to the reported
    aggregates when per-window detail is absent (fabricated evidence in
    the registration-time warning path)."""
    windows = wf.get("windows") or []
    if not windows:
        return wf.get("n_windows") or 0, wf.get("consistency_rate"), 0
    eff = [w for w in windows
           if not (w.get("trades", 0) == 0 and abs(w.get("return") or 0.0) < 1e-9)]
    if not eff:
        return 0, None, len(windows)
    profitable = sum(1 for w in eff if (w.get("return") or 0.0) > 0)
    return len(eff), round(profitable / len(eff), 4), len(windows) - len(eff)


# --- criteria-key integrity ------------------------------------------------
# The graders read a FIXED set of criteria keys. Nothing validated the rest, so
# a spec could declare `drop_largest_contributor: true` (or any typo, or pure
# nonsense) and register, run, grade and return a verdict having never applied
# it — claiming a pre-registered guard it never ran. That is the same silent-
# fallthrough shape already closed in the engine's market-suffix default and its
# strategy dispatch (vibe-trading-ai, not included), but it lands on the one part of this
# harness that is supposed to be tamper-evident: the frozen criteria block.
#
# Concentration survival is deliberately NOT here. _grade_event_study applies it
# automatically for event studies and the standard grader has no such check —
# so declaring it in `criteria` would be a request the grader cannot honour, and
# that request must be refused rather than absorbed.
KNOWN_CRITERIA = frozenset({
    "min_trades",                  # both graders
    "sharpe_gt",                   # standard grader
    "wf_consistency_gte",          # both graders
    "bootstrap_ci_excludes_zero",  # both graders (G-A requires it)
})


def _criteria_problems(h: dict) -> list[str]:
    """Unknown criteria keys, with near-miss suggestions. Empty == clean."""
    import difflib
    unknown = sorted(set(h.get("criteria") or {}) - KNOWN_CRITERIA)
    out = []
    for k in unknown:
        near = difflib.get_close_matches(k, sorted(KNOWN_CRITERIA), n=1, cutoff=0.6)
        hint = f" Did you mean {near[0]!r}?" if near else ""
        out.append(
            f"criteria integrity: {k!r} is not read by any grader, so declaring "
            f"it would produce a verdict claiming a check that never ran.{hint} "
            f"Known keys: {sorted(KNOWN_CRITERIA)}. If the check genuinely does "
            f"not exist yet, BUILD it before freezing a spec that depends on it "
            f"— a frozen criterion the grader ignores is worse than an absent "
            f"one, because the Journal will record it as applied."
        )
    return out


def _gate_check(h: dict, ev: dict) -> list[str]:
    """Graduation gates. A non-empty return blocks ANY
    verdict — including Rejected — because a method failure means the test
    says nothing either way. Error text teaches the fix."""
    errors: list[str] = list(_criteria_problems(h))
    if float(h["spec"].get("cost_bps_per_side", 0)) <= 0:
        errors.append(
            "G-B: cost_bps_per_side=0. No cost-free result graduates — "
            "BRK-20's edge was ≈0 net of 0.2%/roundtrip. "
            "Register a new ID with costs set and re-run."
        )
    if not h["criteria"].get("bootstrap_ci_excludes_zero"):
        errors.append(
            "G-A: criteria do not require bootstrap_ci_excludes_zero. "
            "test #8 was falsely marked up for exactly this reason (re-graded to "
            "Watch as test #11). Register a new ID with the CI "
            "required and re-run."
        )
    elif (ev.get("validation") or {}).get("bootstrap", {}).get("ci_lower") is None:
        errors.append(
            "G-A: validation produced no bootstrap CI (ci_lower missing) — "
            "a verdict without the CI is the test #8 failure mode. "
            "Fix the validation run before grading."
        )
    if "wf_consistency_gte" not in h["criteria"]:
        errors.append(
            "G-D: criteria do not require walk-forward consistency "
            "(wf_consistency_gte missing) — a single split is a point "
            "estimate with sign-flipping variance; the pooled multi-fold "
            "re-run overturned RSI-MR's single-A/B verdict. "
            "Register a new ID with the bar set and re-run."
        )
    else:
        wf = (ev.get("validation") or {}).get("walk_forward") or {}
        n_folds, _, n_warmup = _wf_effective(wf)
        if n_folds < 3:
            errors.append(
                f"G-D: walk-forward produced {n_folds} EFFECTIVE folds (<3"
                + (f"; {n_warmup} zero-trade flat-equity warmup window(s) "
                   f"excluded" if n_warmup else "")
                + ") — a persistence verdict needs >=3 genuinely-tested "
                "folds pooled, not one split; a configured "
                "window count is not evidence. Fix the validation run "
                "(more windows or a span that outlives the lookback warmup) "
                "before grading."
            )
    codes = h["spec"].get("codes", [])
    if len(codes) >= 3:
        declared = h["spec"].get("benchmark")
        if not declared:
            errors.append(
                f"G-E: {len(codes)}-code basket spec with no honest "
                "benchmark — the financials satellite looked good vs SPY "
                "and lost 131pp to holding its own basket. "
                "Register a new ID with benchmark: basket in the spec "
                "(equal-weight B&H of the spec's own codes) or an explicit "
                "honest ticker, and re-run."
            )
        elif declared == "basket" and ev.get("run_dir") and \
                _basket_bh_return(ev["run_dir"], codes) is None:
            errors.append(
                "G-E: benchmark: basket is declared but the run left no "
                "ohlcv artifacts to compute the basket buy-and-hold from — "
                "fix the run before grading."
            )
    # runner-on-the-contract audit: the runner (not included) attaches
    # the findings to every real run; a non-empty list means the fill layer
    # or the installed engine failed its canaries — no verdict either way.
    # Absent key = no run happened (registration-time warning path), skip.
    for finding in (ev.get("runner_audit") or [])[:5]:
        errors.append(f"G-C: runner audit — {finding}")
    return errors


def _grade_event_study(h: dict, ev: dict) -> tuple[str, list[str]]:
    """Verdict for an event-study hypothesis vs its frozen criteria — gates
    already passed in _grade. Labels are event-study-correct (mean abnormal
    return, CAR-series Sharpe, temporal persistence, concentration survival),
    and the abnormal-return claim is kept DISTINCT from the mechanical G-E
    basket figure — they are different comparisons."""
    c, m = h["criteria"], ev["metrics"]
    val = ev["validation"]
    bs, wf, con = val["bootstrap"], val["walk_forward"], val["concentration"]
    n = m["trade_count"]
    mean_car, sharpe = m["mean_car"], m["sharpe"]
    ci_name = bs.get("ci_method", "event-level bootstrap")
    reasons: list[str] = []

    # (1) the abnormal-return claim — frozen honest benchmark IS the vs-universe
    # construction; this is the edge, net of costs.
    reasons.append(
        f"mean abnormal return (net, vs universe) {mean_car:+.2%} over {n} events "
        f"@ {ev['metrics'].get('gc_powered','?')} G-C-powered fills; 95% CI on the "
        f"mean [{bs['ci_lower']:+.2%}, {bs['ci_upper']:+.2%}] ({ci_name}), "
        f"prob>0 {bs['prob_positive']}")
    if bs.get("ci_shortfall"):
        reasons.append(f"CI declared: {bs['ci_shortfall']}")
    gap = ev.get("price_gap") or {}
    if gap.get("unpriced_n"):
        shown = ", ".join(gap["unpriced"][:8]) + (" …" if gap["unpriced_n"] > 8 else "")
        reasons.append(f"graded on {gap['codes_priced']} of {gap['codes_declared']} declared codes: "
                       f"{gap['unpriced_n']} unpriced ({shown}) — not a gate; run_card.price_gap "
                       f"lists them")
    # (2) the G-E basket figure — a DIFFERENT, mechanical honest-benchmark
    # presence check, NOT the abnormal comparison above.
    basket = _basket_bh_return(ev.get("run_dir"), h["spec"].get("codes", []))
    if basket is not None:
        reasons.append(
            f"[separate G-E check] universe equal-weight B&H {basket:+.1%} over the "
            f"window — the mechanical basket-benchmark presence test, not the "
            f"abnormal-return comparison above (an event study's benchmark is the "
            f"universe it already nets out, not this raw hold)")

    if n < c.get("min_trades", 5):
        reasons.append(f"events {n} < {c['min_trades']} — insufficient sample")
        return "Rejected", reasons
    reasons.append(f"events {n} ≥ {c.get('min_trades', 5)} ✓"
                   + (" (small — thin evidence)" if n < 15 else ""))

    checks = []
    if "sharpe_gt" in c:
        ok = sharpe > c["sharpe_gt"]
        checks.append(ok)
        reasons.append(f"CAR-series Sharpe {sharpe:.2f} {'>' if ok else '≤'} "
                       f"{c['sharpe_gt']} {'✓' if ok else '✗'}")
    if "wf_consistency_gte" in c:
        n_eff, cons, n_warm = _wf_effective(wf)
        ok = cons is not None and cons >= c["wf_consistency_gte"]
        checks.append(ok)
        sizes = ",".join(str(w["trades"]) for w in wf.get("windows", []))
        reasons.append(f"temporal persistence {cons} over {n_eff} equal-frequency "
                       f"chronological folds (event sizes {sizes}) "
                       f"{'≥' if ok else '<'} {c['wf_consistency_gte']} {'✓' if ok else '✗'}")
    if c.get("bootstrap_ci_excludes_zero"):
        lo = bs.get("ci_lower")
        ok = lo is not None and lo > 0
        checks.append(ok)
        reasons.append(f"{ci_name} CI on mean abnormal return lower {lo:+.4f} "
                       f"{'> 0 ✓' if ok else '≤ 0 ✗'}")
    # criterion 5 — concentration survival (per-name LOO worst-case drop)
    surv = con.get("survives")
    checks.append(bool(surv))
    reasons.append(f"survives dropping largest contributor "
                   f"({con.get('worst_name')}): worst-case mean "
                   f"{(con.get('min_mean') or 0):+.2%} {'> 0 ✓' if surv else '≤ 0 ✗'}")

    if all(checks):
        reasons.append("cleared the graduation bar (frozen criteria: event count, "
                       "CAR-series Sharpe, temporal persistence, bootstrap CI on mean "
                       "abnormal return, concentration survival) — a fact about this "
                       f"window, not a claim the edge is real; expires after {SUNSET_DAYS}d")
        return "Cleared", reasons
    if mean_car > 0:
        return "Watch", reasons
    return "Rejected", reasons


def _stamp_benchmark(h: dict, strat: float, bench: float, label: str,
                     *, native: bool) -> None:
    """Record the honest-benchmark gap as a NUMBER on the hypothesis.

    `native` says whether this comparator is the one the hypothesis's own
    grading actually tested against. For an equity-curve spec it is. For an
    event study it is NOT: `_grade_event_study` judges an abnormal-return
    claim against its frozen vs-universe benchmark, while this basket B&H is
    the separate mechanical G-E figure — a real number, but not comparable
    with the equity-curve gaps it would otherwise sit beside.

    Stamped on BOTH paths on purpose. Omitting it for event studies would
    make an absent field mean three different things — not applicable, the
    backfill choked, or a pre-2026-09-07 row nobody touched — which is the
    ambiguity this whole change removed from the probe fields. A value with
    a flag beside it beats a hole every time."""
    h["benchmark_gap_pp"] = round((strat - bench) * 100, 2)
    h["benchmark_basis"] = label
    h["benchmark_native"] = native


def _grade(h: dict, ev: dict) -> tuple[str, list[str]]:
    """Mechanical verdict vs the FROZEN criteria. Returns (verdict, reasons).
    Verdicts: Cleared / Watch / Rejected / Blocked — never 'Validated';
    'Cleared' is a fact about this test window, not a claim the edge is real."""
    gate_errors = _gate_check(h, ev)
    if gate_errors:
        return "Blocked", [f"verdict blocked at gate — {e}" for e in gate_errors]

    if h["spec"].get("engine") == "event_study":
        # stamp the mechanical G-E basket figure here too, flagged non-native
        # — see _stamp_benchmark: an absent field would be ambiguous.
        _m = ev["metrics"]
        _basket = _basket_bh_return(ev.get("run_dir"), h["spec"].get("codes", []))
        if _m.get("total_return") is not None and _basket is not None:
            _stamp_benchmark(h, _m["total_return"], _basket,
                             "equal-weight basket buy-and-hold", native=False)
        return _grade_event_study(h, ev)

    c, m = h["criteria"], ev["metrics"]
    wf = (ev["validation"] or {}).get("walk_forward", {})
    bs = (ev["validation"] or {}).get("bootstrap", {})
    reasons: list[str] = []

    trades = m.get("trade_count", 0)
    sharpe = m.get("sharpe", float("nan"))
    strat, bench = m.get("total_return", 0.0), m.get("benchmark_return", 0.0)
    # The runner's benchmark_return is a COST-FREE DAILY-REBALANCED equal-weight
    # line (`ret_df.mean(axis=1)` compounded), not buy-and-hold — on a 1-code
    # spec the two coincide, on multi-code specs they can differ by tens of pp
    # (test #5: +226.7% vs honest +193.1%; test #11: +18.7% vs +42.7%). The honest
    # per-symbol B&H is the comparison line for EVERY multi-code spec, not just
    # the ≥3-code ones G-E gates on; the runner's line is still shown, labelled
    # for what it is.
    bench_label = "buy-and-hold"
    rebal_note = ""
    if len(h["spec"].get("codes", [])) >= 2:
        # gate G-E guarantees this computes for ≥3-code specs; for 2-code
        # specs the same artifacts exist whenever the run happened
        basket = _basket_bh_return(ev.get("run_dir"), h["spec"].get("codes", []))
        if basket is not None:
            rebal_note = (f"; runner's cost-free daily-rebalanced EW line "
                          f"{bench:+.1%} — not a B&H figure")
            bench, bench_label = basket, "equal-weight basket buy-and-hold"
    reasons.append(f"strategy {strat:+.1%} vs {bench_label} {bench:+.1%} "
                   f"({'beats' if strat > bench else 'LOSES TO'} holding"
                   f"{rebal_note})")

    # Stamp the gap as a NUMBER on the hypothesis, not only as prose in the
    # reason string. It was computed here and then discarded at every level
    # above: test #23 lost 46pp to holding its own basket and test #19 53pp, and both
    # read as an unremarkable `Watch` because the label is what the eye reaches
    # first. Recording it is what makes the distribution reviewable and a
    # future benchmark criterion designable from evidence rather than picked.
    #
    # This deliberately changes NO verdict. `_grade`'s control flow is
    # untouched and `KNOWN_CRITERIA` is unchanged — see the plan's revision 1:
    # stored verdicts are never re-graded (cmd_run grades only `queued`), so
    # the risk of changing the rule now is corpus-level meaning-drift, not a
    # pre-registration breach. The number lands first; the rule waits for it.
    _stamp_benchmark(h, strat, bench, bench_label, native=True)

    if trades < c.get("min_trades", 5):
        reasons.append(f"trades {trades} < {c['min_trades']} — insufficient sample")
        return "Rejected", reasons
    reasons.append(f"trades {trades} ≥ {c.get('min_trades', 5)} ✓"
                   + (" (small — treat as thin evidence)" if trades < 15 else ""))

    checks = []
    if "sharpe_gt" in c:
        ok = sharpe > c["sharpe_gt"]
        checks.append(ok)
        reasons.append(f"sharpe {sharpe:.2f} {'>' if ok else '≤'} {c['sharpe_gt']} "
                       f"{'✓' if ok else '✗'}")
    if "wf_consistency_gte" in c:
        n_eff, cons, n_warmup = _wf_effective(wf)
        ok = cons is not None and cons >= c["wf_consistency_gte"]
        checks.append(ok)
        detail = (f" ({n_eff} effective folds; {n_warmup} warmup window(s) "
                  f"excluded)" if n_warmup else "")
        reasons.append(f"walk-forward consistency {cons}{detail} "
                       f"{'≥' if ok else '<'} {c['wf_consistency_gte']} {'✓' if ok else '✗'}")
    if c.get("bootstrap_ci_excludes_zero"):
        lo = bs.get("ci_lower")
        ok = lo is not None and lo > 0
        checks.append(ok)
        reasons.append(f"bootstrap Sharpe CI lower {lo} {'> 0 ✓' if ok else '≤ 0 ✗'}")

    # EXTREMITY GATE — placed after the criteria loop so the full evidence
    # trail is already built and the override is explicit IN the reasons,
    # rather than short-circuiting the record. Two conditions, both required:
    #
    #   * native comparator only. An event study's gap is measured against a
    #     comparator its own grading never used (test #20 reads -124.40pp against
    #     a basket it was not judged on), so gating it would reject a
    #     hypothesis on a number that is not about it.
    #   * blocked runs never reach here — _gate_check returns above, which is
    #     the same exclusion the runner's report renderer (not included)
    #     makes at render time.
    gap_pp = h.get("benchmark_gap_pp")
    if (gap_pp is not None and h.get("benchmark_native")
            and gap_pp < -BENCHMARK_EXTREMITY_PP):
        reasons.append(
            f"benchmark extremity gate: lost {abs(gap_pp):.2f}pp to "
            f"{h.get('benchmark_basis') or 'the benchmark'}, beyond the "
            f"{BENCHMARK_EXTREMITY_PP:.0f}pp limit — rejected on the benchmark, "
            f"not on the frozen criteria"
        )
        return "Rejected", reasons

    if all(checks):
        reasons.append(
            "cleared the graduation bar (frozen criteria: trade count, "
            "cost-net Sharpe, walk-forward consistency, bootstrap CI) — a "
            f"fact about this test window, not a claim the edge is real; "
            f"status expires after {SUNSET_DAYS}d unless re-earned"
        )
        return "Cleared", reasons
    if sharpe > 0:
        return "Watch", reasons
    return "Rejected", reasons
