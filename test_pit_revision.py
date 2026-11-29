#!/usr/bin/env python3
"""pit_revision (2026-09-27): the real-data gate, the event builder, signed
CARs over complete holds, and the grade reading the cluster-robust t-interval.
Offline, fixtures only; each test drives the behaviour and carries a control
that must come out differently.

    ~/vibe-trading/.venv/bin/python ~/vibe-trading/test_pit_revision.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates  # noqa: E402
import insider_event_study as ies  # noqa: E402
import pit_consensus as pc  # noqa: E402
import pit_revision as pr  # noqa: E402

SESSIONS = pd.bdate_range("2026-09-28", periods=60)


def _queue(td: Path, *, source="pit_revision", tamper=False, need=90) -> Path:
    h = {"id": "H-T", "title": "fixture", "status": "blocked",
         "spec": {"engine": "event_study", "source": source, "read_min_days": need,
                  "codes": ["AAA.US", "BBB.US"], "start": "2026-09-08", "end": "2026-12-31"},
         "criteria": {"min_trades": 5, "bootstrap_ci_excludes_zero": True}}
    h["criteria_hash"] = gates._criteria_hash(h)
    if tamper:
        h["criteria"]["min_trades"] = 1          # edited after the hash froze it
    p = td / "queue.yaml"
    p.write_text(yaml.safe_dump([h], sort_keys=False))
    return p


def _runlog(td: Path, n_days: int, extra: list[dict] = ()) -> Path:
    p = td / "runs.jsonl"
    days = pd.date_range("2026-09-08", periods=n_days, freq="D")
    rows = [{"et_day": d.date().isoformat(), "status": "collected", "window_ok": True,
             "forced": False, "n_covered": 188, "n_requested": 188, "n_failed": 0,
             "et_finished": f"{d.date()}T00:05:00-05:00"} for d in days]
    p.write_text("".join(json.dumps(r) + "\n" for r in [*rows, *extra]))
    return p


def test_gate_refuses_until_registered_intact_and_due():
    """Four legs, and the store is never touched on a refusal: `_read_store`
    is replaced by a tripwire, so a refusal raises NotReadable and ONLY the
    pass leg reaches the tripwire."""
    saved = pr._read_store

    def tripwire(*_a, **_k):
        raise AssertionError("store read")
    pr._read_store = tripwire
    try:
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            # each leg in its OWN dir, all other conditions passing, and the
            # refusal must name that leg's rule -- a shared file let three legs
            # refuse on the day count alone (caught by a plant, 2026-09-27)
            legs = {  # name: (hid, queue kwargs, days, text the refusal must carry)
                "unregistered": ("H-NOPE", {}, 90, "not registered"),
                "wrong source": ("H-T", {"source": "insider"}, 90, "spec.source"),
                "tampered hash": ("H-T", {"tamper": True}, 90, "criteria hash"),
                "89 < 90 days": ("H-T", {}, 89, "89 collected ET days < the frozen 90"),
            }
            for name, (hid, qkw, n, why) in legs.items():
                d = td / name.replace(" ", "_").replace("<", "lt")
                d.mkdir()
                try:
                    pr.load_real_rows(hid, queue=_queue(d, **qkw), runlog=_runlog(d, n))
                except pr.NotReadable as exc:
                    assert why in str(exc), (name, str(exc))
                    continue
                raise AssertionError(f"gate let '{name}' through")
            # pass leg: registered, intact, 90 days -> the gate opens and the
            # store read (the tripwire) is what happens next
            try:
                pr.load_real_rows("H-T", queue=_queue(td), runlog=_runlog(td, 90))
            except AssertionError as exc:
                assert str(exc) == "store read", exc
            else:
                raise AssertionError("pass leg never reached the store")
            # what counts as a collected day: forced, outside-window, refused
            # and still-partial days do not
            ok = {"status": "collected", "window_ok": True, "forced": False,
                  "n_covered": 188, "n_requested": 188, "n_failed": 0}
            junk = [ok | {"et_day": "2027-03-01", "forced": True,
                          "et_finished": "2027-03-01T00:05:00-05:00"},
                    ok | {"et_day": "2027-03-02", "window_ok": False,
                          "et_finished": "2027-03-02T00:05:00-05:00"},
                    {"et_day": "2027-03-03", "status": "refused", "window_ok": False},
                    ok | {"et_day": "2027-03-04", "n_covered": 186, "n_failed": 2,
                          "et_finished": "2027-03-04T00:05:00-05:00"},
                    # ET 11-23 shape: started 03:58 in, FINISHED 04:03 out; the
                    # row's own window_ok is left true to drive the counter's check
                    ok | {"et_day": "2027-03-05", "et_finished": "2027-03-05T04:03:21-05:00"},
                    # finished inside the hours but on the next ET day
                    ok | {"et_day": "2027-03-06", "et_finished": "2027-03-07T01:00:00-05:00"},
                    # full cover yet a failed name on the same row (11-20 first pass)
                    ok | {"et_day": "2027-03-08", "n_failed": 3,
                          "et_finished": "2027-03-08T00:05:00-05:00"}]
            assert len(pr.collected_days(_runlog(td, 89, junk))) == 89
            resumed = junk[3] | {"n_covered": 188, "n_failed": 0}  # in-window resume completes it
            assert len(pr.collected_days(_runlog(td, 89, [*junk, resumed]))) == 90
            # a post-legacy row with no finish instant refuses, never counts
            try:
                pr.collected_days(_runlog(td, 89, [ok | {"et_day": "2027-03-09"}]))
            except ValueError as exc:
                assert "no et_finished" in str(exc), exc
            else:
                raise AssertionError("a row with no finish instant was counted")
            # legacy rows (no et_finished, et_day <= LEGACY_LAST_DAY) go by the
            # replayed exit lines: a late-exit day out, its neighbour in
            leg = [ok | {"et_day": "2026-11-23"}, ok | {"et_day": "2026-11-22"}]
            assert pr.collected_days(_runlog(td, 0, leg)) == {"2026-11-22"}
    finally:
        pr._read_store = saved
    print("  [x] gate: unregistered / wrong source / tampered hash / 89 days all refuse "
          "before any store read; registered+intact+90 opens; forced/out-of-window/"
          "refused/partial/finished-late/next-day/n_failed days not counted, a completed "
          "resume is; no finish instant post-legacy refuses; legacy by exit lines")


def _et(period, eps, stamp):
    return {"captured": "-", "captured_et": stamp, "period": period, "eps_estimated": eps}


def _legacy(period, eps, local):
    return {"captured": local, "period": period, "eps_estimated": eps}


P1, P2 = "2026-10-20", "2027-01-20"


def test_event_builder():
    rows = {
        "N": [_et(P1, 1.00, "2026-10-05T01:00:00-04:00"), _et(P2, 2.00, "2026-10-05T01:00:00-04:00"),
              _et(P2, 2.10, "2026-10-06T01:00:00-04:00"),                       # far-only
              _et(P1, 1.05, "2026-10-07T01:00:00-04:00"), _et(P2, 2.20, "2026-10-07T01:00:00-04:00"),
              _et(P1, 1.02, "2026-10-07T10:00:00-04:00"),                       # after the open
              _et(P1, 1.10, "2026-10-09T01:00:00-04:00"),                       # Friday
              _et(P1, 1.20, "2026-10-10T01:00:00-04:00"),                       # Sat up ...
              _et(P1, 1.10, "2026-10-11T01:00:00-04:00")],                      # ... Sun back
        "M": [_et(P1, 1.00, "2026-10-05T01:00:00-04:00"),
              _et(P1, 1.10, "2026-10-10T01:00:00-04:00"),
              _et(P1, 1.20, "2026-10-11T01:00:00-04:00")],                      # weekend, net up
        "L": [_legacy(P1, 1.00, "2026-10-05T12:00:00"),                          # +0700 = 01:00 ET
              _legacy(P1, 1.30, "2026-10-06T21:00:00"),                          # +0700 = 10:00 ET
              _legacy(P1, 1.25, "2026-10-08T20:00:00")],                         # +0700 = 09:00 ET
    }
    days = {d.date().isoformat() for d in pd.date_range("2026-10-05", "2026-10-11")} - {"2026-10-06"}
    ev, sg, info = pr.build_events(rows, SESSIONS, days)
    got = [(e.ticker, e.decision_date.date().isoformat(), s) for e, s in zip(ev, sg)]
    want = [("L", "2026-10-07", 1),        # legacy 10:00 ET capture -> NEXT open
            ("L", "2026-10-08", -1),       # 20:00 local = 09:00 ET, pre-open -> SAME day
                                           # (read on the local wall clock: 10-09)
            ("M", "2026-10-12", 1),        # Sat+Sun -> ONE Monday event, net sign
            ("N", "2026-10-07", 1),        # multi-period change -> one event, nearest's sign
            ("N", "2026-10-08", -1),       # 10:00 ET capture is after 09:30 -> next open
            ("N", "2026-10-09", 1)]        # Friday survives the net-zero weekend pair
    assert got == want, got
    assert info["baselines"] == 4 and info["far_only"] == 1, info
    assert info["gap_dated"] == 2, info    # both N 10-07 captures follow the missing 10-06
    # the same instant, legacy +0700 vs aware ET, is ONE instant
    assert pr.capture_instant(_legacy(P1, 0, "2026-10-06T21:00:00")) == \
        pr.capture_instant(_et(P1, 0, "2026-10-06T10:00:00-04:00"))
    # control: read as UTC instead of +0700, the legacy 21:00 lands at 17:00 ET
    # -> the 10-07 open is still next, but 12:00 local would be 08:00 ET (pre-open)
    utc = pd.Timestamp("2026-10-05T12:00:00", tz="UTC").tz_convert("America/New_York")
    assert utc.hour == 8 and pr.capture_instant(_legacy(P1, 0, "2026-10-05T12:00:00")).astimezone(
        pr.LEGACY_TZ).hour == 12
    print("  [x] events: baseline and far-only changes are not events; multi-period = one; "
          "after-open capture -> next open; weekend pair -> one Monday trade (net-zero pair "
          "none); legacy +0700 == captured_et; gap-dated counted")


def test_signed_cars_complete_holds_and_cost():
    idx = pd.bdate_range("2026-01-05", periods=40)
    fall = pd.Series(100 * 0.99 ** np.arange(40), index=idx)
    flat = pd.Series(100.0, index=idx)
    prices = {"A": pd.DataFrame({"open": fall, "close": fall}),
              "B": pd.DataFrame({"open": flat, "close": flat})}
    uni = ies.universe_return(prices, list(prices))
    ev = [ies.TradeableEvent("A", idx[5], "a"), ies.TradeableEvent("A", idx[6], "b"),
          ies.TradeableEvent("A", idx[30], "late")]
    cars, kept, dropped = pr.signed_cars(ev, [-1, 1, -1], prices, uni, hold=21)
    assert dropped == 1 and [e.cluster_id for e in kept] == ["a", "b"], (dropped, kept)
    assert cars["car"].iloc[0] > 0 > cars["car"].iloc[1], cars   # short a faller earns
    g, lo, sh = ies.event_cars(ev[:1], prices, uni, hold=21)["car"].iloc[0] + 2 * ies.COST, *(pr.signed_cars(ev[:1], [s], prices, uni, hold=21)[0]["car"].iloc[0] for s in (1, -1))
    assert abs(g) > 0.05 and np.allclose([g - lo, -g - sh], 2 * ies.COST), (g, lo, sh)  # same event, non-zero gross: 2*COST each way (a sum check would pass 4*COST/0)
    # control: ies.event_cars alone keeps the incomplete hold (clipped silently)
    assert len(ies.event_cars([ev[2]], prices, uni, hold=21)) == 1
    # cost on both sides: flat world, long and short both lose exactly 2*COST
    fp = {"A": prices["B"], "B": prices["B"]}
    fu = ies.universe_return(fp, list(fp))
    fl = [ies.TradeableEvent("A", idx[5], "l"), ies.TradeableEvent("A", idx[6], "s")]
    c2, _, _ = pr.signed_cars(fl, [1, -1], fp, fu, hold=21)
    assert np.allclose(c2["car"], -2 * ies.COST), c2
    print("  [x] signed CARs: short on a faller > 0, long < 0; incomplete hold dropped "
          "(control: event_cars keeps it); cost 2*COST each way at non-zero gross and in a flat world")


def _ev_from(cars, ci):
    carv = cars["car"].to_numpy()
    return {"run_dir": None,
            "metrics": {"trade_count": len(carv), "mean_car": float(carv.mean()),
                        "sharpe": float(carv.mean() / carv.std(ddof=1)), "gc_powered": "n/a"},
            "validation": {"bootstrap": {"prob_positive": 1.0, **ci},
                           "walk_forward": ies.walk_forward_folds(cars),
                           "concentration": ies.leave_one_out_by_name(cars)}}


def test_grade_reads_the_t_interval():
    """Twenty events on TWO decision days, all positive. Treated as 20
    independent events (the event-level bootstrap) the CI clears zero; as two
    day clusters (G = 2, t with 1 df) it cannot. The grade must follow the
    t-interval; the control on the same CARs through car_summary clears."""
    rng = np.random.default_rng(7)
    d1, d2 = pd.Timestamp("2026-10-07"), pd.Timestamp("2026-10-08")
    cars = pd.DataFrame({"ticker": [f"T{i}" for i in range(20)],
                         "decision_date": [d1] * 10 + [d2] * 10,
                         "car": np.r_[0.05 + rng.normal(0, 1e-3, 10), 0.002 + rng.normal(0, 1e-3, 10)]})
    h = {"id": "H-T", "spec": {"codes": []},
         "criteria": {"min_trades": 5, "bootstrap_ci_excludes_zero": True}}
    t_ci = pr.day_t_interval(cars)
    ev_t = _ev_from(cars, t_ci)
    v_t, why_t = gates._grade_event_study(h, ev_t)
    s = ies.car_summary(cars)
    v_c, _ = gates._grade_event_study(h, _ev_from(cars, {"ci_lower": s["ci_lower"],
                                                             "ci_upper": s["ci_upper"]}))
    assert s["ci_lower"] > 0 and t_ci["ci_lower"] <= 0, (s, t_ci)
    assert v_c == "Cleared" and v_t == "Watch", (v_c, v_t)
    assert any("day_cluster_t" in r for r in why_t) and any("shortfall" in r for r in why_t), why_t
    print(f"  [x] grade: day-cluster t lower {t_ci['ci_lower']:+.3f} -> {v_t}; control "
          f"event bootstrap lower {s['ci_lower']:+.3f} -> {v_c}; method + shortfall named")


def test_188_rows_dated_from_the_run_log():
    """A 188 row (naive `captured`, no `captured_et`) takes its run's exact ET
    instant through `load_real_rows`, not LEGACY_TZ -- the move-home case."""
    z0 = "2026-12-21T05:30:00"                 # GMT wall clock = 00:30 ET Mon 12-21
    z7 = "2026-08-26T12:00:06"                # pre-`et_captured` run, UTC+7
    runs = [{"captured": z0, "et_captured": "2026-12-21T00:30:00-05:00", "status": "x"},
            {"captured": z7, "status": "x"}]
    saved = pc.FORWARD
    try:
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            pc.FORWARD = td / "f"
            pc.FORWARD.mkdir()
            (pc.FORWARD / "AAA.jsonl").write_text(
                json.dumps(_legacy(P2, 1.0, z7)) + "\n" + json.dumps(_legacy(P2, 1.1, z0)) + "\n")
            runlog = _runlog(td, 90, runs)
            _, r188, _ = pr.load_real_rows("H-T", queue=_queue(td), runlog=runlog)
            got = [to_day(pr.capture_instant(r)) for r in r188["AAA"]]
            assert got == ["2026-08-26", "2026-12-21"], got
            # control: the same UTC+0 row read as LEGACY_TZ lands on the previous ET day
            assert to_day(pr.capture_instant(_legacy(P2, 1.1, z0))) == "2026-12-20"
            # a row with no run record refuses instead of guessing a zone
            (pc.FORWARD / "AAA.jsonl").write_text(json.dumps(_legacy(P2, 1.0, "2026-12-22T05:30:00")) + "\n")
            try:
                pr.load_real_rows("H-T", queue=_queue(td), runlog=runlog)
                raise AssertionError("orphan 188 row was not refused")
            except ValueError:
                pass
    finally:
        pc.FORWARD = saved
    print("  [x] 188 rows: run-log et_captured wins over LEGACY_TZ (UTC+0 00:30 ET stays on its "
          "day; legacy read = previous day); pre-et run keeps UTC+7; orphan row refuses")


def to_day(instant):
    return pr.to_et(instant).date().isoformat()


def test_grade_run_end_to_end_on_fixtures():
    """gate -> stores -> prices -> events -> signed CARs -> shared run_dir ->
    the gate's grade: the seams walked once, on fixture stores and prices."""
    idx = pd.bdate_range("2026-09-01", periods=45)
    rng = np.random.default_rng(11)

    def px():
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx)))
        return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(idx))), "close": c}, index=idx)
    prices = {"AAA": px(), "BBB": px()}
    saved = {k: getattr(pc, k) for k in ("FORWARD", "WIDE_FORWARD", "WIDE_RUNLOG")}
    try:
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            pc.FORWARD, pc.WIDE_FORWARD, pc.WIDE_RUNLOG = td / "f", td / "w", td / "wr.jsonl"
            pc.FORWARD.mkdir(), pc.WIDE_FORWARD.mkdir()
            for name, store in (("AAA", pc.FORWARD), ("BBB", pc.WIDE_FORWARD)):
                eps, lines = 1.0, []
                for k, d in enumerate(pd.date_range("2026-09-10", periods=20, freq="2D")):
                    eps += 0.01 * (1 if k % 3 else -1)
                    lines.append(json.dumps(_et(P2, round(eps, 4), f"{d.date()}T01:00:00-04:00")))
                (store / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
            out = td / "run"
            ev = pr.grade_run({"id": "H-T"}, str(out), price_loader=lambda *a: prices,
                              queue=_queue(td), runlog=_runlog(td, 90))
            bs = json.loads((out / "artifacts" / "validation.json").read_text())["bootstrap"]
            card = json.loads((out / "run_card.json").read_text())
            assert bs["ci_method"] == "day_cluster_t" and card["engine"] == "pit_revision", (bs, card)
            assert card["provenance"]["events_built"] > card["n_events"] > 5, card["provenance"]
            assert card["provenance"]["incomplete_hold_dropped"] > 0, card["provenance"]
            assert card["provenance"]["price_path"] == pr.price_path_versions() \
                and all(card["provenance"]["price_path"].values()), card["provenance"]
            assert not ev["runner_audit"], ev["runner_audit"]            # G-C clean
            h = yaml.safe_load(_queue(td).read_text())[0]
            v, _ = gates._grade_event_study(h, ev)
            assert v in ("Cleared", "Watch", "Rejected"), v
    finally:
        for k, val in saved.items():
            setattr(pc, k, val)
    print(f"  [x] end to end on fixtures: {card['n_events']} complete-hold events of "
          f"{card['provenance']['events_built']} built, G-C clean, CI {bs['ci_method']}, "
          f"graded {v}")


def test_read_is_fixed_to_the_read_day():
    """R-day = the ET day the collected count first reached read_min_days
    (40 here -> 2026-10-17). Rows captured after it and prices on/after it are
    ignored, so a late run scores what an on-time run would. Control: the same
    rows uncapped build more events."""
    idx = pd.bdate_range("2026-08-03", periods=120)                 # runs well past the R-day
    rng = np.random.default_rng(3)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx)))
    prices = {"AAA": pd.DataFrame({"open": c, "close": c}, index=idx),
              "BBB": pd.DataFrame({"open": c[::-1].copy(), "close": c[::-1].copy()}, index=idx)}
    saved = {k: getattr(pc, k) for k in ("FORWARD", "WIDE_FORWARD", "WIDE_RUNLOG")}
    try:
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            pc.FORWARD, pc.WIDE_FORWARD, pc.WIDE_RUNLOG = td / "f", td / "w", td / "wr.jsonl"
            pc.FORWARD.mkdir(), pc.WIDE_FORWARD.mkdir()
            rows, eps = [], 1.0
            for k, d in enumerate(pd.date_range("2026-08-10", "2026-11-20", freq="3D")):
                eps += 0.01 * (1 if k % 3 else -1)
                rows.append(_et(P2, round(eps, 4), f"{d.date()}T01:00:00-04:00"))
            (pc.FORWARD / "AAA.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            q, rl = _queue(td, need=40), _runlog(td, 90)
            rd = pr.read_day(rl, 40)
            assert rd == "2026-10-17", rd
            out = td / "run"
            ev = pr.grade_run({"id": "H-T"}, str(out), price_loader=lambda *a: prices,
                              queue=q, runlog=rl)
            card = json.loads((out / "run_card.json").read_text())
            last_px = (out / "artifacts" / "ohlcv_AAA.US.csv").read_text().strip().splitlines()[-1][:10]
            assert last_px < rd and json.loads((out / "config.json").read_text())["end_date"] == rd
            capped, _, ci = pr.build_events({"AAA": [r for r in rows if r["captured_et"][:10] <= rd]},
                                            idx, pr.collected_days(rl))
            uncapped, _, _ = pr.build_events({"AAA": rows}, idx)
            assert card["provenance"]["events_built"] == len(capped) < len(uncapped), \
                (card["provenance"]["events_built"], len(capped), len(uncapped))
            # with prices clipped, later rows could not SCORE anyway (no session
            # after the R-day); the row cutoff is what keeps the run card's
            # counts run-date independent: no post-R-day row is even counted
            assert card["provenance"]["store_188"] == {"names": 1, **ci}, card["provenance"]
            assert ci["no_session"] == 0, ci
            assert ev["metrics"]["trade_count"] > 0
    finally:
        for k, val in saved.items():
            setattr(pc, k, val)
    print(f"  [x] read fixed to R-day {rd}: prices end {last_px} (< R-day), "
          f"{len(capped)} events from rows <= R-day (control uncapped: {len(uncapped)}), "
          f"{ev['metrics']['trade_count']} complete holds scored")


def test_price_gap_named_in_the_grade():
    """PIT path: an unpriced declared code reaches run_card.price_gap and the
    verdict reasons ("graded on N of M"); with nothing unpriced, no such line."""
    idx = pd.bdate_range("2026-09-01", periods=45)
    rng = np.random.default_rng(11)

    def px():
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx)))
        return pd.DataFrame({"open": c, "close": c}, index=idx)
    prices = {"AAA": px(), "BBB": px()}
    saved = {k: getattr(pc, k) for k in ("FORWARD", "WIDE_FORWARD", "WIDE_RUNLOG")}
    out_lines = {}
    try:
        for label, loader in (("drop", lambda t, s, e: {"AAA": prices["AAA"]}),
                              ("full", lambda t, s, e: prices)):
            with tempfile.TemporaryDirectory() as t:
                td = Path(t)
                pc.FORWARD, pc.WIDE_FORWARD, pc.WIDE_RUNLOG = td / "f", td / "w", td / "wr.jsonl"
                pc.FORWARD.mkdir(), pc.WIDE_FORWARD.mkdir()
                eps, lines = 1.0, []
                for k, d in enumerate(pd.date_range("2026-09-10", periods=20, freq="2D")):
                    eps += 0.01 * (1 if k % 3 else -1)
                    lines.append(json.dumps(_et(P2, round(eps, 4), f"{d.date()}T01:00:00-04:00")))
                (pc.FORWARD / "AAA.jsonl").write_text("\n".join(lines) + "\n")
                ev = pr.grade_run({"id": "H-T"}, str(td / "run"), price_loader=loader,
                                  queue=_queue(td), runlog=_runlog(td, 90))
                card = json.loads((td / "run" / "run_card.json").read_text())
                h = yaml.safe_load(_queue(td).read_text())[0]
                _, why = gates._grade_event_study(h, ev)
                out_lines[label] = (card["price_gap"], [r for r in why if "declared codes" in r])
    finally:
        for k, val in saved.items():
            setattr(pc, k, val)
    gap, line = out_lines["drop"]
    assert gap["unpriced"] == ["BBB"] and line and "graded on 1 of 2" in line[0], out_lines["drop"]
    gap, line = out_lines["full"]
    assert gap["unpriced_n"] == 0 and not line, out_lines["full"]
    print("  [x] price gap: unpriced BBB in run_card.price_gap and 'graded on 1 of 2' in the "
          "verdict reasons; fully priced run -> no line")


if __name__ == "__main__":
    test_gate_refuses_until_registered_intact_and_due()
    test_event_builder()
    test_188_rows_dated_from_the_run_log()
    test_signed_cars_complete_holds_and_cost()
    test_grade_reads_the_t_interval()
    test_grade_run_end_to_end_on_fixtures()
    test_read_is_fixed_to_the_read_day()
    test_price_gap_named_in_the_grade()
    print("PASS — pit_revision: gate, events, signed CARs, t-interval grade")
