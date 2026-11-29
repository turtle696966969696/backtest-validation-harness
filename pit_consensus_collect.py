#!/usr/bin/env python3
"""Hourly tick that takes the daily PIT-consensus forward capture.

WHY THIS REPLACED THE 2026-08-25 SHELL JOB (rewritten 2026-09-08)
-----------------------------------------------------------------
The forward collector records the one vintage FMP is not custodian of: when WE
saw a consensus number. A capture cannot be re-taken, because its content IS the
instant it was taken. So a missed day is a permanent hole.

Eleven consecutive days were lost — 2026-08-28 .. 2026-09-07 — and the cause was
NOT the one first recorded. The collector's own ET gate worked perfectly:
it refused all eleven times and logged every refusal. What was wrong was the
schedule, and the reason the schedule was wrong is worth writing down, because
it was misread twice:

    launchd on this machine evaluates StartCalendarInterval in a stale cached zone (UTC+1),
    not in the machine's Etc/GMT-7 clock. Every calendar job therefore fires
    at its plist Hour PLUS SIX HOURS in local terms. `Hour 6` fired at 12:00 and
    `Hour 12` fires at 18:00 — 07:00 ET, outside the 00:00-04:00 ET window.

    That was MEASURED, not inferred, because the two diagnoses before it were
    both inferences that fitted the same offset. Two inert agents were
    bootstrapped 2026-09-08: `Hour 4 Minute 45` (04:45 in the cached zone) and `Hour 10
    Minute 45` (10:45 UTC+7, the machine's own clock). The cached-zone one fired
    at 10:45:05 local; the UTC+7 control stayed silent. The observational
    evidence had already said the same from six jobs and thirteen runs. The
    zone is the one this machine ran until ~2026-07-16 — the launchd logs print
    UTC+1 through then and +07 from 08-26 — and launchd has not restarted since,
    so it still holds it.

That also explains the Monday chain: on 2026-09-07 all four agents fired, in
order, each exactly +6h from its plist time. They were never "late, wake-
dependent and silent"; they were punctual on a clock nobody was reading. The
earlier diagnoses — a sleeping machine, then a bootstrap flushing overdue
triggers — were both fitted to a subset of that offset.

The remedy is not a corrected Hour. A corrected Hour encodes a zone this
machine does not use, breaks by itself at the 2026-10-25 DST change (the cached zone
goes to UTC+0 and the offset becomes +7h), and silently becomes wrong again the
next time launchd restarts and picks up the local zone. So: StartInterval (launchd's
own timer, zone-free) hourly, and the DECISION about whether a capture is due
moves here, into code that computes ET itself and can be driven by a test with
an injected clock. Same reasoning, same shape, as weekly_chain.py.

TIMING: 00:00-04:00 ET. After 00:00 the prior session's post-close announcements
(16:00-17:00 ET) have had ~7h to land in the vendor's `epsActual`; before 04:00
no pre-market announcement has been made. A capture between a company reporting
and FMP filling in `epsActual` would store a post-announcement revision as if it
were the pre-announcement consensus — the exact leak this apparatus exists to
prevent. The window is imported from pit_consensus, not restated here.

Usage:  pit_consensus_collect.py [--force] [--selftest] [--notify-test]
"""
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

HOME = Path.home()
TT = HOME / "trading_terminal"
VT = HOME / "vibe-trading"
VPY = str(VT / ".venv" / "bin" / "python")
sys.path.insert(0, str(VT))

from pit_consensus import (COLLECT_WINDOW_ET, RUNLOG,  # noqa: E402
                           WIDE_RUNLOG, WIDE_UNIVERSE, et_window_check,
                           forward_coverage)

sys.path.insert(0, str(HOME))
from market_clock import to_et  # noqa: E402


def captured_days(runlog: Path = RUNLOG) -> set[str]:
    """ET days that already hold a real capture.

    Keyed on `et_day`, never on the local date: the two disagree by design here
    — 01:00 ET is the same instant as 12:00 local — and keying on the local one
    would let a capture and its own idempotence check land on different days.
    """
    days = set()
    try:
        for line in Path(runlog).read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status", "collected") != "refused" and r.get("n_covered", 1):
                # records written before `et_day` existed were all in-window
                # captures at ~01:00 ET, so their local date IS their ET day
                days.add(r.get("et_day") or r["captured"][:10])
    except OSError:
        pass
    return days


def due(now: datetime | None = None, force: bool = False,
        runlog: Path = RUNLOG) -> tuple[bool, str]:
    """Is a capture due on this tick? Pure — run_tests drives it with a clock."""
    ok, et, why = et_window_check(now)
    day = et.date().isoformat()
    if force:
        return True, f"--force ({et:%H:%M} ET, {day})"
    if not ok:
        return False, why
    if day in captured_days(runlog):
        return False, f"{day} already captured — nothing due ({et:%H:%M} ET)"
    return True, f"{et:%H:%M} ET on {day}, inside the window and not yet captured"


STALE_AFTER_DAYS = 2
STALE_STAMP = TT / "reports" / "pit_stale_notified.txt"


def _notify(msg: str, today: date | None = None, stamp: Path = STALE_STAMP,
            run=subprocess.run) -> bool:
    """Put a STALE warning on screen, at most once per local day.

    The log line alone was not enough: in maintenance mode nobody reads the log
    daily, and with zero PIT slack before R90 every missed day moves both reads
    and can never be re-taken (2026-09-29). Once a day, not every tick: a banner
    every 5 awake-minutes gets muted, and a muted alarm is no alarm.
    Best-effort BY DESIGN: nothing here may fail the tick it rides on. A failed
    post is not stamped, so the next tick retries. The job is a LaunchAgent in
    gui/501, so osascript reaches the logged-in session; in a dark wake the
    banner is not seen live but stays in Notification Center.
    Returns True only if a notification was posted by this call."""
    day = (today or date.today()).isoformat()
    try:
        if stamp.read_text().strip() == day:
            return False
    except OSError:
        pass
    try:
        script = (f"display notification {json.dumps(msg, ensure_ascii=False)} "
                  'with title "PIT collector STALE"')
        if run(["osascript", "-e", script], capture_output=True, timeout=10).returncode != 0:
            return False
        stamp.write_text(day)
        return True
    except Exception:
        return False


def _warn_if_stale(now, log, runlog: Path = RUNLOG, notify=None) -> int:
    """Say so, on EVERY tick, when the store has stopped being fed.

    The eleven-day gap was not invisible for want of a record — every refusal
    was logged. It was invisible because nothing ever compared the last capture
    to today and said the number out loud, so noticing required someone to run
    `status` and know to. This runs hourly whether or not a capture is due, and
    it is the half that does not need a human standing by.

    The threshold is 2 days, not 1: the collector legitimately has no capture
    for today until its window comes round, so warning at 1 would cry wolf for
    most of every day. Returns the staleness so a caller can test it.
    """
    cov = forward_coverage(runlog, today=_local_day(now))
    stale = cov.get("stale_days")
    if stale is None:
        log("STALE — the forward store has NO collected day at all")
        return -1
    if stale >= STALE_AFTER_DAYS:
        msg = (f"STALE — last capture {cov['last']}, {stale}d ago; "
               f"{cov.get('trailing_refusals', 0)} refusal(s) since. Every missed day "
               f"is a vintage that cannot be re-taken. Is the machine awake during "
               f"the window? `pmset -g sched` should show a repeating wake.")
        log(msg)
        (notify or _notify)(msg, today=_local_day(now))
    return stale


def _local_day(now):
    """The local calendar date, which is what `forward_coverage` keys on."""
    if now is None:
        return date.today()
    return (now.astimezone() if now.tzinfo else now).date()


def tick(now=None, force=False, log=print, execute=None,
         runlog: Path = RUNLOG, notify=None) -> int:
    """0 = nothing due or capture complete; 1 = the day is still uncovered.

    The post-condition is a CAPTURE RECORD for this ET day, not an exit code.
    Exit 0 with nothing collected is the failure mode this whole file exists to
    stop being invisible, so it is checked rather than trusted.
    """
    execute = execute or (lambda argv: subprocess.run(argv).returncode)
    _warn_if_stale(now, log, runlog, notify)
    ok, why = due(now, force, runlog)
    if not ok:
        log(f"tick — {why}")
        return 0
    _, et, _ = et_window_check(now)
    day = et.date().isoformat()
    log(f"=== collect {day} — {why} ===")
    argv = [VPY, str(VT / "pit_consensus.py"), "collect"] + (["--force"] if force else [])
    rc = execute(argv)
    log(f"  collect exit {rc}")
    # rc=2 is a PARTIAL day. The vintage of the missing names is lost at the end
    # of this ET day and not before, so the one recovery available is finishing
    # the day now, resuming from the per-name checkpoint.
    if rc == 2:
        log("  PARTIAL — one resume pass from the checkpoint")
        rc = execute(argv)
        log(f"  resume exit {rc}")
    if day not in captured_days(runlog):
        log(f"  NO CAPTURE RECORD for {day} — the day is a permanent GAP")
        return 1
    log(f"  captured {day}" + ("  (PARTIAL — some names lost for good)" if rc else ""))
    return 0


def wide_due(now=None, runlog: Path = RUNLOG, wide_runlog: Path = WIDE_RUNLOG,
             n_universe: int | None = None) -> tuple[bool, str]:
    """Is a WIDE pass due? Pure -- selftest drives it with a clock.

    Any hour, but only AFTER the 188 has landed for this ET day: the wide store
    must never compete with the core capture. Then due until the day's wide
    runs cover the whole frozen universe (the run record's `covered` includes
    names done earlier the same day, via the per-day checkpoint)."""
    _, et, _ = et_window_check(now)
    day = et.date().isoformat()
    if day not in captured_days(runlog):
        return False, f"waiting for the 188 capture of {day} ({et:%H:%M} ET)"
    if n_universe is None:
        n_universe = len(json.loads(WIDE_UNIVERSE.read_text())["symbols"])
    best = 0
    try:
        for line in Path(wide_runlog).read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("et_day") == day and r.get("status") == "collected":
                best = max(best, r.get("n_covered", 0))
    except OSError:
        pass
    if best >= n_universe:
        return False, f"{day} wide pass complete ({best}/{n_universe})"
    return True, f"{day}: 188 landed, wide {best}/{n_universe} -- continue"


def wide_tick(now=None, log=print, execute=None, runlog: Path = RUNLOG,
              wide_runlog: Path = WIDE_RUNLOG, n_universe: int | None = None) -> int:
    """One wide pass per due tick. A partial pass is NORMAL here (the Mac
    sleeps); the next tick resumes from the cursor, so rc 2 is not an alarm."""
    execute = execute or (lambda argv: subprocess.run(argv).returncode)
    ok, why = wide_due(now, runlog, wide_runlog, n_universe)
    if not ok:
        log(f"tick — {why}")
        return 0
    log(f"=== wide collect — {why} ===")
    rc = execute([VPY, str(VT / "pit_consensus.py"), "collect", "--wide"])
    log(f"  wide collect exit {rc}" + ("  (partial; the cursor resumes next tick)" if rc == 2 else ""))
    return 0 if rc in (0, 2) else 1


def make_logger(logf: Path):
    """One line in, ONE line on disk.

    The `print` this used to carry wrote the same text a second time: the plist
    names this very file as BOTH `StandardOutPath` and `StandardErrorPath`, so
    stdout was already landing here. Every tick was recorded twice from
    2026-09-08, which doubles any count a human reads off the log -- and this
    log is exactly what the runbook says to read when the
    collector looks wrong. The JSON run log was never affected, so
    `trailing_refusals` and `status` were always right; only the human-facing
    record lied, which is the harder kind to notice.

    Writing explicitly rather than relying on the plist redirect: the redirect
    is a property of how the job happens to be launched, and this file is also
    run by hand.
    """
    def log(msg):
        # BOTH clocks on every line. The local one is the clock that misled
        # three separate diagnoses of this job; the ET one is the clock the
        # decision is actually made on, and a reader comparing them can see the
        # offset that cost eleven captures without knowing to look for it.
        local = datetime.now().astimezone()
        with open(logf, "a") as f:
            f.write(f"[{local:%F %T %z} = {to_et(local):%H:%M} ET] {msg}\n")
    return log


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        return selftest()
    if "--notify-test" in argv:
        # Proves the unattended path, not the terminal's: run it FROM a launchd
        # agent in gui/<uid> and look at the screen. rc 0 = posted, which is
        # not "seen"; only the human confirming the banner closes that gap.
        import tempfile
        stamp = Path(tempfile.mkdtemp(prefix="pit_notify_probe_")) / "stamp.txt"
        return 0 if _notify("PROBE — notification path check, not an outage",
                            stamp=stamp) else 1
    if "--wide" in argv:
        logf = TT / "reports" / "launchd_pit_consensus_wide.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        return wide_tick(log=make_logger(logf))
    logf = TT / "reports" / "launchd_pit_consensus_collect.log"
    logf.parent.mkdir(parents=True, exist_ok=True)

    return tick(force="--force" in argv, log=make_logger(logf))


def selftest() -> int:
    import tempfile
    from zoneinfo import ZoneInfo
    fails = []

    def say(ok, label, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {detail}" if detail else ""))
        if not ok:
            fails.append(label)

    Z7 = ZoneInfo("Etc/GMT-7")
    with tempfile.TemporaryDirectory() as td:
        rl = Path(td) / "runs.jsonl"
        rl.write_text("")

        # the live defect: what the plist's `Hour 12` actually fired at
        d, why = due(datetime(2026, 9, 7, 18, 0, tzinfo=Z7), runlog=rl)
        say(not d and "OUTSIDE" in why, "18:00 local (07:00 ET) — not due")
        # and the control that must differ, or the line above proves only that
        # something refuses rather than that the window is what refuses
        d, why = due(datetime(2026, 9, 7, 12, 0, tzinfo=Z7), runlog=rl)
        say(d and "01:00 ET" in why, "12:00 local (01:00 ET) — due", why)
        say(due(datetime(2026, 9, 7, 18, 0, tzinfo=Z7), force=True,
                runlog=rl)[0], "--force overrides the window")

        # idempotence is keyed on the ET DAY. 2026-09-08 01:00 ET is
        # 2026-09-08 12:00 local, but 2026-09-07 20:00 ET is ALSO 09-08 local —
        # a local-date key would call the second one already captured.
        rl.write_text(json.dumps({"captured": "2026-09-08T12:00:00",
                                  "et_day": "2026-09-08", "status": "collected",
                                  "n_covered": 188}) + "\n")
        d, why = due(datetime(2026, 9, 8, 12, 30, tzinfo=Z7), runlog=rl)
        say(not d and "already captured" in why, "same ET day — not due twice")
        d, _ = due(datetime(2026, 9, 9, 12, 0, tzinfo=Z7), runlog=rl)
        say(d, "next ET day — due again")

        # exit 0 with no capture record is a FAILURE, not a success
        rl.write_text("")
        seen = []
        posted = []                  # every call below gets this stub: no real banner from a test
        rc = tick(datetime(2026, 9, 9, 12, 0, tzinfo=Z7), runlog=rl,
                  execute=lambda a: (seen.append(a), 0)[1], log=lambda m: None,
                  notify=lambda m, today=None: posted.append(m))
        say(rc == 1 and seen, "collect exited 0 but wrote nothing — reported as a gap")

        # STALENESS ALARM. The eleven-day gap was logged all along and still
        # invisible, because nothing compared the last capture to today. This
        # must fire on a dead store and stay QUIET on a live one — a warning
        # that always fires teaches a reader to skip it.
        rl.write_text(json.dumps({"captured": "2026-08-28T12:00:00",
                                  "et_day": "2026-08-28", "status": "collected",
                                  "n_covered": 188}) + "\n"
                      + "\n".join(json.dumps(
                          {"captured": f"2026-09-{d:02d}T18:00:00",
                           "et_day": f"2026-09-{d:02d}", "status": "refused",
                           "n_covered": 0}) for d in range(1, 8)) + "\n")
        seen = []
        posted.clear()
        _warn_if_stale(datetime(2026, 9, 8, 18, 0, tzinfo=Z7), seen.append, rl,
                       lambda m, today=None: posted.append(m))
        say(any("STALE" in m and "11d ago" in m and "7 refusal" in m for m in seen),
            "dead store: the tick says STALE, with the age and the refusal count",
            seen[0][:70] if seen else "NOTHING LOGGED")
        say(posted == seen, "dead store: the same STALE text goes to the screen", f"{len(posted)} posted")

        # control that must differ, or the line above proves only that the
        # function can print
        rl.write_text(json.dumps({"captured": "2026-09-08T12:00:00",
                                  "et_day": "2026-09-08", "status": "collected",
                                  "n_covered": 188}) + "\n")
        quiet = []
        posted.clear()
        _warn_if_stale(datetime(2026, 9, 8, 18, 0, tzinfo=Z7), quiet.append, rl,
                       lambda m, today=None: posted.append(m))
        say(not quiet and not posted, "live store: silent, no banner", f"logged {quiet}, posted {posted}")

        # and the boundary: 1 day is NOT stale (today's window may not have
        # come round yet), 2 days is
        rl.write_text(json.dumps({"captured": "2026-09-07T12:00:00",
                                  "et_day": "2026-09-07", "status": "collected",
                                  "n_covered": 188}) + "\n")
        d1 = []
        posted.clear()
        _warn_if_stale(datetime(2026, 9, 8, 18, 0, tzinfo=Z7), d1.append, rl,
                       lambda m, today=None: posted.append(m))
        say(not d1 and not posted, "1 day behind: silent, no banner (the window may not have come round)")
        d2 = []
        _warn_if_stale(datetime(2026, 9, 9, 18, 0, tzinfo=Z7), d2.append, rl,
                       lambda m, today=None: posted.append(m))
        say(bool(d2) and len(posted) == 1, "2 days behind: warns, one banner requested")

        # ... and the control: the same tick when the run DOES record a capture
        def writing(argv):
            rl.write_text(json.dumps({"captured": "2026-09-09T12:00:00",
                                      "et_day": "2026-09-09", "status": "collected",
                                      "n_covered": 188}) + "\n")
            return 0
        rc = tick(datetime(2026, 9, 9, 12, 0, tzinfo=Z7), runlog=rl,
                  execute=writing, log=lambda m: None,
                  notify=lambda m, today=None: posted.append(m))
        say(rc == 0, "a real capture is reported as covered")

        # _notify itself: once per LOCAL day; a failed or raising post is not
        # stamped (the next tick retries) and never escapes into the tick.
        from types import SimpleNamespace as NS
        calls, st = [], Path(td) / "stamp.txt"
        ok_run = lambda argv, **k: (calls.append(argv), NS(returncode=0))[1]
        a = _notify("m", today=date(2026, 9, 9), stamp=st, run=ok_run)
        b = _notify("m", today=date(2026, 9, 9), stamp=st, run=ok_run)
        c = _notify("m", today=date(2026, 9, 10), stamp=st, run=ok_run)
        say((a, b, c) == (True, False, True) and len(calls) == 2,
            "notify: once per local day, again the next day", f"{(a, b, c)}, {len(calls)} posts")
        st2 = Path(td) / "stamp2.txt"
        failed = _notify("m", today=date(2026, 9, 9), stamp=st2, run=lambda argv, **k: NS(returncode=1))
        say(not failed and not st2.exists(), "notify: a failed post is not stamped, so the next tick retries")
        def boom(argv, **k):
            raise OSError("no osascript")
        say(_notify("m", today=date(2026, 9, 9), stamp=st2, run=boom) is False,
            "notify: an exception never escapes into the tick")

        # ONE call to log() -> ONE line on disk. Until 2026-09-09 this wrote
        # two: an explicit append plus a `print` that the plist redirected into
        # the same file. Asserted on the file rather than on the source text,
        # because a substring check would pin where the write lives instead of
        # how many times it happens. [[assert-behaviour-not-source-text]]
        lf = Path(td) / "tick.log"
        make_logger(lf)("one message")
        n = len([x for x in lf.read_text().splitlines() if x.strip()])
        say(n == 1, "one log() call writes exactly one line", f"wrote {n}")
        # control: the counter must be able to see more than one, or the
        # assertion above passes on any logger that writes at most once.
        make_logger(lf)("second message")
        n2 = len([x for x in lf.read_text().splitlines() if x.strip()])
        say(n2 == 2, "control: a second call appends, so the count is live",
            f"wrote {n2}")

    # WIDE: waits for the 188, then runs until the universe is covered.
    with tempfile.TemporaryDirectory() as td:
        rl, wl = Path(td) / "runs.jsonl", Path(td) / "wide.jsonl"
        rl.write_text(""); wl.write_text("")
        t = datetime(2026, 9, 25, 18, 0, tzinfo=Z7)          # 07:00 ET: any hour
        d, why = wide_due(t, rl, wl, n_universe=3)
        say(not d and "waiting for the 188" in why, "wide: not due before the 188 lands", why)
        rl.write_text(json.dumps({"captured": "2026-09-25T11:30:00", "et_day": "2026-09-25",
                                  "status": "collected", "n_covered": 188}) + "\n")
        d, why = wide_due(t, rl, wl, n_universe=3)
        say(d, "wide: due once the 188 has landed (outside the 188 window)", why)
        wl.write_text(json.dumps({"et_day": "2026-09-25", "status": "collected",
                                  "n_covered": 2}) + "\n")
        say(wide_due(t, rl, wl, n_universe=3)[0], "wide: partial day (2/3) still due")
        wl.write_text(wl.read_text() + json.dumps({"et_day": "2026-09-25", "status": "collected",
                                                   "n_covered": 3}) + "\n")
        d, why = wide_due(t, rl, wl, n_universe=3)
        say(not d and "complete" in why, "wide: complete day (3/3) not due", why)
        seen = []
        rc = wide_tick(datetime(2026, 9, 26, 18, 0, tzinfo=Z7), log=lambda m: None,
                       execute=lambda a: (seen.append(a), 2)[1], runlog=rl,
                       wide_runlog=wl, n_universe=3)
        say(rc == 0 and not seen, "wide: next ET day waits for that day's 188 again")
    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}"
          f"  (window {COLLECT_WINDOW_ET[0]:02d}:00-{COLLECT_WINDOW_ET[1]:02d}:00 ET)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
