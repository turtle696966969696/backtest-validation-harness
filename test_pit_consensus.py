#!/usr/bin/env python3
"""Planted-lookahead + mutation tests for the point-in-time consensus check.

Same test-of-the-test discipline as the G-C/G-F canaries and
test_pit_shares_lookahead: plant the bug the guard exists to catch and prove it
catches it, then prove the guard is actually load-bearing with a negative
control. Deterministic, no network — the vendor probe's network legs are
exercised by `pit_consensus.py probe`; what is tested here is the boundary
logic, the drift detector's power, and the gate that stops a stale or
foreign-key verdict being trusted.

Extending this file: keep whatever a test OBSERVES separate from whatever drives
a planted fault. A fixture that fails for its own reasons is indistinguishable
from the subject failing — see the FIXTURE NOTE on
`test_checkpoint_resumes_a_partial_day_without_refetching`, which is the worked
example of that going wrong here.

    ~/vibe-trading/.venv/bin/python test_pit_consensus.py
"""
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pit_consensus as pc


def _est(records):
    return pd.DataFrame([{"asof": pd.Timestamp(a), "eps": float(e)}
                         for a, e in records])


def test_join_excludes_future_estimate():
    decision = pd.Timestamp("2025-03-14")
    clean = _est([("2025-01-10", 1.90), ("2025-03-01", 2.05)])
    assert pc.consensus_asof(clean, decision) == 2.05           # latest < decision

    # PLANT: a revision published the day AFTER the decision, wildly different.
    planted = _est([("2025-01-10", 1.90), ("2025-03-01", 2.05),
                    ("2025-03-15", 99.0)])
    assert pc.consensus_asof(planted, decision) == 2.05, \
        "post-decision consensus revision leaked across the boundary"

    # PLANT: the announcement-day restatement — same timestamp as the decision.
    # Strictly-before means this is NOT knowable at decision time.
    sameday = _est([("2025-03-01", 2.05), ("2025-03-14", 99.0)])
    assert pc.consensus_asof(sameday, decision) == 2.05, \
        "estimate stamped at the decision instant was treated as knowable"

    # fail-safe: nothing provably prior -> DECLINE, never a guess
    assert np.isnan(pc.consensus_asof(_est([("2025-06-01", 2.0)]), decision))
    assert np.isnan(pc.consensus_asof(_est([]), decision))
    print("  [x] join: post-decision + same-instant revisions excluded; "
          "empty/all-future decline to NaN")


def test_join_requires_provable_vintage():
    decision = pd.Timestamp("2025-03-14")
    # A frame with no `asof` column at all is the realistic vendor shape (FMP's
    # analyst-estimates carries no timestamp). It must decline, not fall back to
    # "use the newest row" — that fallback IS the leak.
    no_vintage = pd.DataFrame({"eps": [1.9, 2.05, 99.0]})
    assert np.isnan(pc.consensus_asof(no_vintage, decision)), \
        "undated estimates were used — vintage requirement is not enforced"
    # unparseable timestamps decline too
    assert np.isnan(pc.consensus_asof(
        pd.DataFrame({"asof": ["not-a-date"], "eps": [2.0]}), decision))

    # negative control: the SAME frame with vintages supplied is usable, so the
    # decline above is the vintage rule biting, not a broken function.
    assert pc.consensus_asof(
        pd.DataFrame({"asof": ["2025-01-10", "2025-03-01"], "eps": [1.9, 2.05]}),
        decision) == 2.05
    print("  [x] vintage: undated/unparseable decline; dated control resolves")


def test_vintage_leg_catches_post_event_rewrite():
    ev = date(2025, 1, 30)
    assert pc.vintage_ok({"lastUpdated": "2025-01-28"}, ev)         # written before
    assert not pc.vintage_ok({"lastUpdated": "2026-06-04"}, ev)     # rewritten after
    assert not pc.vintage_ok({"lastUpdated": "2025-01-30"}, ev)     # same day
    assert not pc.vintage_ok({}, ev)                                # absent

    rows = {"T": [{"date": "2025-01-30", "epsActual": 2.4, "epsEstimated": 2.36,
                   "lastUpdated": "2026-06-04"}]}
    leg = pc.leg_vintage(rows)
    assert leg["powered"] == 1 and leg["proven_pre_event"] == 0 and not leg["pass"]
    # negative control: an honest vendor row must PASS the same leg
    ok = {"T": [{"date": "2025-01-30", "epsActual": 2.4, "epsEstimated": 2.36,
                 "lastUpdated": "2025-01-28"}]}
    assert pc.leg_vintage(ok)["pass"]
    print("  [x] L1: post-event rewrite fails, pre-event row passes")


def test_backfill_leg_catches_planted_backfill():
    # PLANT: estimates set equal to actuals (the naive restatement)
    backfilled = {"T": [{"date": f"2022-{m:02d}-15", "epsActual": 1.0 + m,
                         "epsEstimated": 1.0 + m} for m in range(1, 13)]}
    assert not pc.leg_backfill(backfilled)["pass"], "planted backfill not caught"

    # negative control: a real-looking surprise distribution passes
    rng = np.random.default_rng(0)
    honest = {"T": [{"date": f"2022-{m:02d}-15", "epsActual": 2.0 + rng.normal(0, .2),
                     "epsEstimated": 2.0} for m in range(1, 13)]}
    leg = pc.leg_backfill(honest)
    assert leg["pass"] and leg["powered"] == 12
    # power statement: the leg is inert below its own threshold
    assert not pc.leg_backfill({"T": honest["T"][:3]})["pass"]
    print("  [x] L2: planted backfill caught; honest dispersion passes; "
          "under-powered input does not pass silently")


def test_drift_pin_has_power_only_on_rerun():
    settled = {"T": [{"date": "2023-04-15", "epsActual": 1.5, "epsEstimated": 1.42},
                     {"date": "2023-07-15", "epsActual": 1.7, "epsEstimated": 1.61}]}
    with tempfile.TemporaryDirectory() as td:
        pin = Path(td) / "pin.json"
        first = pc.leg_drift(settled, pin)
        # The first run establishes the baseline and MUST advertise zero power —
        # a "pass" here that read as evidence is exactly the failure this guards against.
        assert first["baseline_established"] and first["powered"] == 0
        assert "NO power" in first["note"]

        # re-run, unchanged vendor -> powered and clean
        second = pc.leg_drift(settled, pin)
        assert second["powered"] == 2 and second["pass"] and not second["moved"]

        # MUTATE: the vendor silently revises a quarter settled years ago
        mutated = json.loads(json.dumps(settled))
        mutated["T"][0]["epsEstimated"] = 1.49          # nudged toward the actual
        third = pc.leg_drift(mutated, pin)
        assert not third["pass"] and third["moved_count"] == 1, \
            "silent revision of a settled quarter went undetected"
        assert third["moved"] == ["T:2023-04-15"]
    print("  [x] L3: baseline declares zero power; re-run powered; "
          "planted silent revision caught")


def test_card_gate_fails_closed():
    with tempfile.TemporaryDirectory() as td:
        card = Path(td) / "card.json"
        assert not pc.card_gate(card, key="k")[0]                # missing card

        def write(verdict, run, key="k"):
            card.write_text(json.dumps({
                "verdict": verdict, "why": "test", "run": run.isoformat(),
                "provenance": {"key_fingerprint": pc.key_fingerprint(key)}}))

        today = date(2026, 8, 25)
        write("CLEARED", today)
        assert pc.card_gate(card, key="k", today=today)[0]       # the control

        write("DECLINE", today)
        assert not pc.card_gate(card, key="k", today=today)[0]   # not cleared

        # stale: a verdict about a live third party decays like any other
        write("CLEARED", today - timedelta(days=pc.CARD_SUNSET_DAYS + 1))
        ok, why = pc.card_gate(card, key="k", today=today)
        assert not ok and "old" in why
        # boundary: exactly at the sunset still passes
        write("CLEARED", today - timedelta(days=pc.CARD_SUNSET_DAYS))
        assert pc.card_gate(card, key="k", today=today)[0]

        # a different key re-opens the question — a plan change is a new vendor
        write("CLEARED", today, key="k")
        ok, why = pc.card_gate(card, key="different-key", today=today)
        assert not ok and "key" in why
    print("  [x] gate: missing/non-cleared/stale/foreign-key all fail closed; "
          "sunset boundary inclusive")


def test_forward_collect_builds_a_real_vintage():
    """The collector's whole claim: an as-of series the vendor cannot restate."""
    from datetime import datetime

    vendor = {"eps": 2.00}                     # mutable stand-in for the API

    def fake_fetch(symbol, key, limit=8, **kw):
        return [{"date": "2026-10-29", "epsActual": None,
                 "epsEstimated": vendor["eps"], "revenueEstimated": 1e11,
                 "lastUpdated": "2026-08-25"},
                # already reported: must NOT be collected — it is history, and
                # history is the part the vendor rewrites
                {"date": "2026-01-30", "epsActual": 2.4, "epsEstimated": 2.36,
                 "lastUpdated": "2026-06-04"}]

    orig = pc.fetch_earnings
    pc.fetch_earnings = fake_fetch
    try:
        with tempfile.TemporaryDirectory() as td:
            store, runlog = Path(td) / "fwd", Path(td) / "runs.jsonl"
            cpp = Path(td) / "cp.json"
            d1 = datetime(2026, 8, 25, 1, 0, tzinfo=pc.ET)
            pc.collect_forward(["T"], key="k", store=store, runlog=runlog, now=d1, checkpoint=cpp)

            # day 2, unchanged -> no new row, but the run IS logged (coverage
            # must distinguish "stable" from "collector never ran")
            d2 = datetime(2026, 8, 26, 1, 0, tzinfo=pc.ET)
            r2 = pc.collect_forward(["T"], key="k", store=store, runlog=runlog, now=d2, checkpoint=cpp)
            assert r2["rows_written"] == 0 and r2["n_covered"] == 1

            # day 3, analysts revise -> a new row with OUR timestamp
            vendor["eps"] = 2.15
            d3 = datetime(2026, 8, 27, 1, 0, tzinfo=pc.ET)
            r3 = pc.collect_forward(["T"], key="k", store=store, runlog=runlog, now=d3, checkpoint=cpp)
            assert r3["rows_written"] == 1

            ser = pc.forward_series("T", store)
            assert len(ser) == 2, "revision log should hold exactly the 2 values"
            assert set(ser["period"]) == {"2026-10-29"}, "reported quarter collected"

            # the payoff: as-of queries now answer honestly from our own vintage
            assert pc.consensus_asof(ser, pd.Timestamp("2026-08-26")) == 2.00
            assert pc.consensus_asof(ser, pd.Timestamp("2026-08-28")) == 2.15
            # and a decision BEFORE collection began declines rather than
            # back-projecting today's number onto an uncovered past
            assert np.isnan(pc.consensus_asof(ser, pd.Timestamp("2026-08-01"))), \
                "pre-collection decision got a value — retroactive leak"

            cov = pc.forward_coverage(runlog)
            assert cov["runs"] == 3 and cov["distinct_days"] == 3
            assert cov["max_gap_days"] == 1 and cov["first"] == "2026-08-25"

        # a failing symbol is recorded loudly, not swallowed
        def boom(symbol, key, limit=8, **kw):
            raise ConnectionError("reset")
        pc.fetch_earnings = boom
        with tempfile.TemporaryDirectory() as td:
            r = pc.collect_forward(["T"], key="k", store=Path(td) / "f",
                                   runlog=Path(td) / "r.jsonl",
                                   checkpoint=Path(td) / "cp.json",
                                   now=datetime(2026, 8, 28, 1, 0, tzinfo=pc.ET))
            assert r["n_covered"] == 0 and r["n_failed"] == 1
            assert "ConnectionError" in r["failed"][0]["error"]
    finally:
        pc.fetch_earnings = orig
    print("  [x] collect: append-on-change, reported quarters skipped, "
          "pre-collection decisions decline, failures recorded")




def test_et_window_refuses_outside_and_the_refusal_is_recorded():
    """The gate the schedule was standing in for.

    UTC+7 `Hour 6` reads as 19:00 ET the previous day — inside the post-close
    announcement window. Every real run landed correctly only because the
    machine was asleep at 06:00 and launchd fired on wake, which is a habit, not
    a control. This asserts the collector decides for itself.
    """
    from datetime import datetime

    def fake_fetch(symbol, key, limit=8, **kw):
        return [{"date": "2026-10-29", "epsActual": None, "epsEstimated": 2.0,
                 "lastUpdated": "2026-08-25"}]

    orig = pc.fetch_earnings
    pc.fetch_earnings = fake_fetch
    try:
        # the exact failure mode: 06:00 Etc/GMT-7
        z7 = ZoneInfo("Etc/GMT-7")
        ok, et, why = pc.et_window_check(datetime(2026, 8, 28, 6, 0, tzinfo=z7))
        assert not ok, "06:00 UTC+7 must be refused"
        assert et.hour == 19 and et.date().isoformat() == "2026-08-27", \
            f"06:00 UTC+7 is 19:00 ET the previous day, got {et}"
        assert "OUTSIDE" in why

        # ... and the time it actually ran at, which was fine by luck
        ok2, et2, _ = pc.et_window_check(datetime(2026, 8, 28, 12, 0, tzinfo=z7))
        assert ok2 and et2.hour == 1, f"12:00 UTC+7 should be 01:00 ET, got {et2}"

        with tempfile.TemporaryDirectory() as td:
            store, runlog = Path(td) / "fwd", Path(td) / "runs.jsonl"
            cpp = Path(td) / "cp.json"
            bad = datetime(2026, 8, 28, 19, 0, tzinfo=pc.ET)
            r = pc.collect_forward(["T"], key="k", store=store, runlog=runlog,
                                   checkpoint=cpp, now=bad)
            assert r["status"] == "refused" and r["n_covered"] == 0
            assert not (store / "T.jsonl").exists(), \
                "a refused run must write NO forward rows"
            # the refusal is a first-class record: "no rows" must not be
            # ambiguous between stable / never-ran / declined
            logged = [json.loads(l) for l in runlog.read_text().splitlines() if l.strip()]
            assert logged and logged[-1]["status"] == "refused"
            assert logged[-1]["window_ok"] is False
            # and a refusal must NOT be counted as a day of coverage: a store
            # claiming a span it does not have is the exact failure this module
            # exists to refuse, one level up in its own reporting
            cov = pc.forward_coverage(runlog)
            assert cov["distinct_days"] == 0, \
                f"a refused run counted as coverage: {cov}"
            assert cov["refused_days"] == ["2026-08-28"], cov

            # CONTROL that must differ: same everything, in-window instant
            good = datetime(2026, 8, 28, 1, 0, tzinfo=pc.ET)
            r2 = pc.collect_forward(["T"], key="k", store=store, runlog=runlog,
                                    checkpoint=cpp, now=good)
            assert r2["status"] == "collected" and r2["rows_written"] == 1, \
                "the in-window control must collect — otherwise the refusal " \
                "above proves nothing about the window and everything about " \
                "some other breakage"

            # the FINISH instant (11-23 shape): same in-window start, but the
            # run ends at 04:03 ET -> window_ok false, et_finished recorded;
            # the in-window finish control must stay true
            late = lambda: datetime(2026, 8, 28, 4, 3, tzinfo=pc.ET)
            r4 = pc.collect_forward(["U"], key="k", store=store, runlog=runlog,
                                    checkpoint=Path(td) / "cp4.json", now=good, clock=late)
            assert r4["window_ok"] is False and r4["et_finished"].startswith("2026-08-28T04:03"), r4
            assert "FINISHED" in r4["why"], r4["why"]
            ontime = lambda: datetime(2026, 8, 28, 1, 4, tzinfo=pc.ET)
            r5 = pc.collect_forward(["V"], key="k", store=store, runlog=runlog,
                                    checkpoint=Path(td) / "cp5.json", now=good, clock=ontime)
            assert r5["window_ok"] is True and r5["et_finished"].startswith("2026-08-28T01:04"), r5

            # explicit override stays available, and self-declares
            r3 = pc.collect_forward(["S"], key="k", store=store, runlog=runlog,
                                    checkpoint=Path(td) / "cp2.json", now=bad,
                                    force=True)
            assert r3["status"] == "collected" and r3["forced"] is True
    finally:
        pc.fetch_earnings = orig
    print("  [x] ET window: 06:00 UTC+7 refused as 19:00 ET, in-window control "
          "collects, refusal logged, late finish -> window_ok false, --force declares itself")


def test_bounded_retry_absorbs_the_fault_that_lost_five_names():
    """2026-08-28 lost CAML.L/BATS.L/MSFT/MRO.L/SPG to ReadTimeout. Replayed."""
    import requests

    class FlakySess:
        """Times out `n` times, then answers."""
        def __init__(self, n):
            self.n, self.calls = n, 0

        def get(self, url, timeout=None):
            self.calls += 1
            if self.calls <= self.n:
                raise requests.exceptions.ReadTimeout("Read timed out.")
            class R:
                status_code = 200
                def raise_for_status(self): pass
                def json(self): return [{"date": "2026-10-29", "epsActual": None,
                                         "epsEstimated": 2.0}]
            return R()

    from edgar_cache import RetryPolicy, RetryStats
    fast = RetryPolicy(attempts=4, base=0.0, cap=0.0, jitter=0.0)
    stats = RetryStats()
    rows = pc.fetch_earnings("MSFT", "k", sess=FlakySess(2), policy=fast,
                             stats=stats, sleep=lambda _s: None)
    assert len(rows) == 1, "two transient timeouts must be absorbed"
    assert stats.retries == 2 and stats.recovered == 1, \
        f"absorbed retries must be COUNTABLE, got {stats}"
    assert "ReadTimeout" in stats.by_reason

    # MUTATION CONTROL: with the retry budget removed the name is lost, which
    # is precisely what happened on 08-28. If this does not raise, the test
    # above proves nothing — it would pass on a fetch that never needed retry.
    one = RetryPolicy(attempts=1)
    try:
        pc.fetch_earnings("MSFT", "k", sess=FlakySess(2), policy=one,
                          stats=RetryStats(), sleep=lambda _s: None)
        raise AssertionError("attempts=1 must lose the name — the plant is dead")
    except Exception as exc:
        assert type(exc).__name__ == "FetchFailed", \
            f"budget exhaustion must raise FetchFailed, loud, got {exc!r}"

    # and a NON-transient fault must not be retried at all: retrying a 404 or a
    # schema surprise hides a real finding behind another attempt
    class Hard:
        calls = 0
        def get(self, url, timeout=None):
            Hard.calls += 1
            raise ValueError("malformed body")
    try:
        pc.fetch_earnings("X", "k", sess=Hard(), policy=fast,
                          stats=RetryStats(), sleep=lambda _s: None)
    except ValueError:
        pass
    assert Hard.calls == 1, f"non-transient fault retried {Hard.calls}x — it must not be"
    print("  [x] retry: 2 ReadTimeouts absorbed and counted; attempts=1 loses "
          "the name (mutation); non-transient faults not retried")


def test_checkpoint_resumes_a_partial_day_without_refetching():
    """A partial day is a permanent hole unless it can be finished TODAY.

    FIXTURE NOTE, kept because it cost a real debugging detour on 2026-08-28 and
    the next person extending this file will not have that context. `seen` and
    the flake counter (`calls`) must stay DECOUPLED. The test clears `seen`
    midway to observe that the resume fetches only the missing name; the first
    version keyed B's planted timeout off `seen.count("B") == 1`, so clearing
    the list re-armed the fault, B failed again on the resume, and the
    assertion tripped on `n_covered`. That reads exactly like a broken resume
    and was a broken fixture.

    This is the same problem in miniature — a power problem rather
    than a correctness one. A test that fails for a reason other than the one it
    is testing carries no information about its subject, in the same way a
    canary that could not have fired carries none about lookahead: in both cases
    the result is indistinguishable from the informative version until the two
    causes are separated. So separate anything that observes (cleared, reset,
    inspected) from anything that drives a planted fault, and if a plant and an
    observation must share state, assert on the plant's own counter rather than
    on the observer's.
    """
    from datetime import datetime
    import requests

    seen = []
    calls = {"B": 0}          # planted-fault counter — never cleared, see docstring

    def flaky_fetch(symbol, key, limit=8, **kw):
        seen.append(symbol)
        calls[symbol] = calls.get(symbol, 0) + 1
        if symbol == "B" and calls["B"] == 1:
            raise requests.exceptions.ReadTimeout("Read timed out.")
        return [{"date": "2026-10-29", "epsActual": None,
                 "epsEstimated": 2.0 if symbol == "A" else 3.0,
                 "lastUpdated": "2026-08-25"}]

    orig = pc.fetch_earnings
    pc.fetch_earnings = flaky_fetch
    try:
        with tempfile.TemporaryDirectory() as td:
            store, runlog = Path(td) / "fwd", Path(td) / "runs.jsonl"
            cpp = Path(td) / "cp.json"
            t = datetime(2026, 8, 28, 1, 0, tzinfo=pc.ET)
            r1 = pc.collect_forward(["A", "B"], key="k", store=store,
                                    runlog=runlog, checkpoint=cpp, now=t)
            assert r1["n_covered"] == 1 and r1["n_failed"] == 1

            # re-run the SAME ET day: A is already captured and must not be
            # re-fetched (a second capture would be a second observation of a
            # different instant, silently rewriting today's vintage)
            seen.clear()
            t2 = datetime(2026, 8, 28, 2, 0, tzinfo=pc.ET)
            r2 = pc.collect_forward(["A", "B"], key="k", store=store,
                                    runlog=runlog, checkpoint=cpp, now=t2)
            assert seen == ["B"], f"resume must fetch only the missing name, got {seen}"
            assert r2["n_covered"] == 2 and r2["n_failed"] == 0
            assert r2["resumed"] == 1
            assert len(pc.forward_series("A", store)) == 1, "A must not be duplicated"
            assert len(pc.forward_series("B", store)) == 1

            # CONTROL that must differ: a checkpoint from another ET day is not
            # honoured, or a stale file would silently skip a whole day
            seen.clear()
            t3 = datetime(2026, 8, 29, 1, 0, tzinfo=pc.ET)
            pc.collect_forward(["A", "B"], key="k", store=store,
                               runlog=runlog, checkpoint=cpp, now=t3)
            assert seen == ["A", "B"], \
                f"a new ET day must re-fetch everything, got {seen}"
    finally:
        pc.fetch_earnings = orig
    print("  [x] checkpoint: partial day resumes only the missing name, no "
          "duplicate rows, and yesterday's checkpoint does not skip today")


def test_exit_code_distinguishes_full_from_partial():
    """`0 if n_covered` could not tell 188/188 from 1/188 — so 08-28 exited clean."""
    from datetime import datetime
    import requests

    def half_fetch(symbol, key, limit=8, **kw):
        if symbol == "BAD":
            raise requests.exceptions.ReadTimeout("Read timed out.")
        return [{"date": "2026-10-29", "epsActual": None, "epsEstimated": 2.0,
                 "lastUpdated": "2026-08-25"}]

    orig_fetch, orig_collect = pc.fetch_earnings, pc.collect_forward
    pc.fetch_earnings = half_fetch
    try:
        with tempfile.TemporaryDirectory() as td:
            t = datetime(2026, 8, 28, 1, 0, tzinfo=pc.ET)
            def collect(syms, **kw):
                kw.pop("force", None); kw.pop("resume", None)
                return orig_collect(syms, key="k", store=Path(td) / "fwd",
                                    runlog=Path(td) / "r.jsonl",
                                    checkpoint=Path(td) / f"cp{len(syms)}.json",
                                    now=t, **kw)
            pc.collect_forward = collect
            argv = sys.argv
            try:
                sys.argv = ["pit_consensus.py", "collect", "--symbols", "GOOD"]
                assert pc.main() == 0, "a complete day must exit 0"
                sys.argv = ["pit_consensus.py", "collect", "--symbols", "GOOD,BAD"]
                rc = pc.main()
                assert rc == 2, f"a partial day must exit 2, not {rc} — the old " \
                                f"`0 if n_covered` reported 183/188 as success"
            finally:
                sys.argv = argv
    finally:
        pc.fetch_earnings, pc.collect_forward = orig_fetch, orig_collect
    print("  [x] exit codes: 0 complete, 2 partial — a lost name is visible to "
          "anything watching the status, not just to a log reader")


def _run_until_killed(names, kill_after, **kw):
    """Drive collect_forward, dying (a BaseException, like a kill -- NOT an
    Exception, which the collector records as a per-name failure) after
    `kill_after` successful fetches. Returns the names fetched, in order."""
    from datetime import datetime
    fetched = []

    def fetch(symbol, key, limit=8, **_):
        if kill_after is not None and len(fetched) == kill_after:
            raise KeyboardInterrupt("awake time ran out")
        fetched.append(symbol)
        return [{"date": "2026-10-29", "epsActual": None, "epsEstimated": 1.0,
                 "lastUpdated": "2026-09-25"}]

    orig = pc.fetch_earnings
    pc.fetch_earnings = fetch
    try:
        pc.collect_forward(names, key="k", window=(0, 24), **kw)
    except KeyboardInterrupt:
        pass
    finally:
        pc.fetch_earnings = orig
    return fetched


def test_rotating_pass_resumes_across_days():
    """The wide store's hard prerequisite (2026-09-25): a pass that runs out of
    awake time must continue TOMORROW where it stopped. The per-ET-day `done`
    list alone restarts at the top every day and starves the tail forever."""
    from datetime import datetime
    names = ["N1", "N2", "N3", "N4", "N5"]
    d1 = datetime(2026, 9, 25, 10, 0, tzinfo=pc.ET)
    d2 = datetime(2026, 9, 26, 10, 0, tzinfo=pc.ET)
    for rotate, want in ((True, ["N4", "N5"]), (False, ["N1", "N2"])):
        with tempfile.TemporaryDirectory() as td:
            kw = dict(store=Path(td) / "fwd", runlog=Path(td) / "runs.jsonl",
                      checkpoint=Path(td) / "cp.json", rotate=rotate)
            day1 = _run_until_killed(names, 3, now=d1, **kw)
            assert day1 == ["N1", "N2", "N3"], day1
            day2 = _run_until_killed(names, 2, now=d2, **kw)
            # rotate: starts at the cursor. CONTROL (rotate=False, the 188's
            # behaviour): restarts at the top -- the starvation this prevents
            assert day2 == want, (rotate, day2)
    print("  [x] rotating pass: day 2 resumes at N4 after a day-1 kill at N3; "
          "control without rotation restarts at N1 (the starvation)")


def test_rotating_rows_carry_their_own_fetch_stamp():
    """Lookahead guard for the any-hour store: each row's `captured` is its own
    fetch instant, not the run's start. Control: the 188 path keeps the run
    stamp (safe there only because its window closes before any open)."""
    from datetime import datetime, timedelta
    names = ["A", "B", "C"]
    start = datetime(2026, 9, 25, 9, 0)
    ticks = iter(start + timedelta(minutes=30 * (k + 1)) for k in range(10))
    for rotate in (True, False):
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "fwd"
            _run_until_killed(names, None, now=start, store=store,
                              runlog=Path(td) / "runs.jsonl",
                              checkpoint=Path(td) / "cp.json",
                              rotate=rotate, clock=lambda: next(ticks))
            rows = [json.loads((store / f"{n}.jsonl").read_text()) for n in names]
            stamps = [r["captured"] for r in rows]
            if rotate:
                assert len(set(stamps)) == 3 and all(s > start.isoformat() for s in stamps), stamps
                # captured_et: aware, in ET, and the SAME instant as the naive local stamp
                for r in rows:
                    et = datetime.fromisoformat(r["captured_et"])
                    assert et.utcoffset() is not None and et.tzinfo is not None, r
                    assert et == datetime.fromisoformat(r["captured"]).astimezone(), r
                    assert et.utcoffset() == et.astimezone(pc.ET).utcoffset(), r
            else:
                assert set(stamps) == {start.isoformat(timespec="seconds")}, stamps
                assert all("captured_et" not in r for r in rows), rows   # 188 rows unchanged
    print("  [x] rotating rows: each stamped at its own fetch (3 distinct, all after "
          "the run start) + aware captured_et = the same instant in ET; control 188 "
          "path keeps the single run stamp and no captured_et")


def test_188_checkpoint_shape_unchanged():
    """rotate=False must write exactly the pre-2026-09-25 checkpoint shape."""
    from datetime import datetime
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "cp.json"
        _run_until_killed(["A", "B"], None, now=datetime(2026, 9, 25, 1, 0, tzinfo=pc.ET),
                          store=Path(td) / "fwd", runlog=Path(td) / "runs.jsonl",
                          checkpoint=cpp)
        assert set(json.loads(cpp.read_text())) == {"et_day", "done", "failed"}
    print("  [x] 188 checkpoint: keys exactly {et_day, done, failed} -- no cursor")


def test_wide_collect_never_touches_the_188_store():
    """`collect --wide` (the real CLI path) writes only under the WIDE paths:
    the 188's forward store, run log and checkpoint hash identically before and
    after, while the wide temp store gains rows with a cursor."""
    import hashlib
    def digest():
        h = hashlib.sha256()
        for p in sorted([*pc.FORWARD.glob("*.jsonl"), pc.RUNLOG, pc.CHECKPOINT]):
            if p.exists():
                h.update(p.name.encode() + p.read_bytes())
        return h.hexdigest()

    def fetch(symbol, key, limit=8, **_):
        return [{"date": "2026-10-29", "epsActual": None, "epsEstimated": 1.5,
                 "lastUpdated": "2026-09-25"}]

    saved = {k: getattr(pc, k) for k in ("WIDE_FORWARD", "WIDE_RUNLOG", "WIDE_CHECKPOINT",
                                         "WIDE_UNIVERSE", "fetch_earnings")}
    argv, before = sys.argv, digest()
    try:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            pc.WIDE_FORWARD, pc.WIDE_RUNLOG = t / "fwd", t / "runs.jsonl"
            pc.WIDE_CHECKPOINT, pc.WIDE_UNIVERSE = t / "cp.json", t / "u.json"
            syms = ["WA", "WB"]
            pc.WIDE_UNIVERSE.write_text(json.dumps({"symbols": syms, "sha256": hashlib.sha256(
                "\n".join(syms).encode()).hexdigest()}))
            pc.fetch_earnings = fetch
            import os
            os.environ.setdefault("FMP_API_KEY", "test-key")
            sys.argv = ["pit_consensus.py", "collect", "--wide"]
            rc = pc.main()
            assert rc == 0, rc
            assert (t / "fwd" / "WA.jsonl").exists() and "cursor" in json.loads((t / "cp.json").read_text())
    finally:
        sys.argv = argv
        for k, v in saved.items():
            setattr(pc, k, v)
    assert digest() == before, "collect --wide changed the 188 store"
    print("  [x] collect --wide: wide temp store written with a cursor; 188 store hash unchanged")


if __name__ == "__main__":
    test_wide_collect_never_touches_the_188_store()
    test_rotating_pass_resumes_across_days()
    test_rotating_rows_carry_their_own_fetch_stamp()
    test_188_checkpoint_shape_unchanged()
    test_join_excludes_future_estimate()
    test_join_requires_provable_vintage()
    test_vintage_leg_catches_post_event_rewrite()
    test_backfill_leg_catches_planted_backfill()
    test_drift_pin_has_power_only_on_rerun()
    test_card_gate_fails_closed()
    test_forward_collect_builds_a_real_vintage()
    test_et_window_refuses_outside_and_the_refusal_is_recorded()
    test_bounded_retry_absorbs_the_fault_that_lost_five_names()
    test_checkpoint_resumes_a_partial_day_without_refetching()
    test_exit_code_distinguishes_full_from_partial()
    print("PASS — PIT consensus: planted bugs all caught, gate fails closed")
