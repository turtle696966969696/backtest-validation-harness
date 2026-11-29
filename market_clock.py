#!/usr/bin/env python3
"""Market clock — local-time→ET conversion as ONE implementation.

A shared invariant module in the `machine_language.py` mould: it lives in `~`
and both sides import it, so a fix lands once rather than in whichever copy
the next person happens to open.

WHY THIS EXISTS. Local-time-to-ET arithmetic is where this machine's
scheduling bugs live, three times over ([[Lessons Learned]] #16): the PIT
collector's plist said `Hour 6` while the clock is Etc/GMT-7, where 06:00
is 19:00 ET the previous day — inside the post-close window the job exists to
avoid; the weekly chain's `Mon 09:30` resolved to Sun 22:30 ET, before the US
Monday session existed; and the TTM one-shot's `01:20` local was 18:20 UTC the
day before, on the exhausted end of the quota day it was written to follow.
None failed loudly. `pit_consensus.py` answered this properly for its own
window and that answer was about to be reimplemented, more weakly, for the
weekly chain — so the arithmetic moves here and the two callers keep only
their own policy.

The split is deliberate: this module owns the CONVERSION and the BOUNDS TEST;
each caller owns its window and the prose explaining why it cares. A shared
"why" would have to be vague enough to fit both, and a vague refusal message
is how a refusal gets misread as a failure.

Naive datetimes are read as local time — which is what `datetime.now()` hands
you, and reading them as UTC is the exact mistake this module exists to stop.

Selftest: `python3 ~/market_clock.py`
"""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def to_et(now: datetime | None = None) -> datetime:
    """`now` in ET. Naive input is read as LOCAL time, never as UTC."""
    now = now or datetime.now()
    if now.tzinfo is None:
        now = now.astimezone()
    return now.astimezone(ET)


def artifact_day(now: datetime | None = None) -> str:
    """The day a chain step should NAME its artifact for.

    `CHAIN_DAY` when the weekly chain set it, else the LOCAL date for a manual
    run. The chain keys every post-condition on its ET day; the steps used to
    name their files from the local date, and on 2026-09-14 a `--force`
    catch-up at 10:32 local wrote `weekly_2026-09-15.txt` against an ET key of
    09-14 — exit 0, "no artifact", and the three downstream steps skipped. The
    two dates agree only in the later part of the local day, so the bug is
    invisible exactly when the chain is on time and fires on every catch-up.

    The fallback stays LOCAL on purpose: a tool run by hand should date itself
    the way the person running it reads the calendar. Only the chain has an ET
    key to match.

    A malformed `CHAIN_DAY` RAISES rather than falling back — a silent fallback
    here would name every artifact after the wrong day and report itself as a
    missing file, which is the shape of defect this whole fix is about.
    """
    day = os.environ.get("CHAIN_DAY", "").strip()
    if not day:
        return (now or datetime.now()).strftime("%F")
    datetime.strptime(day, "%Y-%m-%d")   # refuse, don't guess
    return day


def in_et_window(now: datetime | None = None,
                 window: tuple[int, int] = (0, 4)) -> tuple[bool, datetime]:
    """Is `now` inside [lo, hi) ET hours? Returns (ok, et_now).

    No explanation string on purpose — see the module docstring. The bounds are
    half-open so adjacent windows cannot both claim the same hour.
    """
    et = to_et(now)
    lo, hi = window
    return lo <= et.hour < hi, et


def selftest() -> int:
    fails = []

    def say(ok, label, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {detail}" if detail else ""))
        if not ok:
            fails.append(label)

    z7 = ZoneInfo("Etc/GMT-7")
    # the original defect, preserved as a test: 06:00 UTC+7 is the PREVIOUS
    # day in ET, and it is 19:00 — the post-close window, not 01:00.
    _, et = in_et_window(datetime(2026, 8, 28, 6, 0, tzinfo=z7))
    say(et.hour == 19 and et.day == 27, "06:00 UTC+7 is 19:00 ET the previous day",
        f"{et:%Y-%m-%d %H:%M}")
    ok, et = in_et_window(datetime(2026, 8, 28, 12, 0, tzinfo=z7), (0, 4))
    say(ok and et.hour == 1, "12:00 UTC+7 is 01:00 ET, inside 00:00-04:00", f"{et:%H:%M}")

    # both sides of US DST: 12:00 UTC+7 must stay in-window year round
    ok_edt, et_edt = in_et_window(datetime(2026, 7, 1, 12, 0, tzinfo=z7), (0, 4))
    ok_est, et_est = in_et_window(datetime(2026, 1, 8, 12, 0, tzinfo=z7), (0, 4))
    say(ok_edt and ok_est, "12:00 UTC+7 is in 00:00-04:00 ET under BOTH EDT and EST",
        f"EDT {et_edt:%H:%M} / EST {et_est:%H:%M}")
    # ...and 11:00 is NOT, under EST — the reason the window's safe span is
    # 12:00-15:00 local rather than the 11:00-15:00 an EDT-only reading gives.
    ok11_edt, _ = in_et_window(datetime(2026, 7, 1, 11, 0, tzinfo=z7), (0, 4))
    ok11_est, e11 = in_et_window(datetime(2026, 1, 8, 11, 0, tzinfo=z7), (0, 4))
    say(ok11_edt and not ok11_est,
        "11:00 UTC+7 is in-window under EDT but NOT under EST", f"EST {e11:%H:%M}")

    # artifact_day: the CHAIN_DAY contract (2026-09-16)
    env = os.environ.pop("CHAIN_DAY", None)
    try:
        local = datetime(2026, 9, 14, 10, 32)      # the real catch-up time
        say(artifact_day(local) == "2026-09-14",
            "artifact_day with CHAIN_DAY unset falls back to the LOCAL date",
            artifact_day(local))
        os.environ["CHAIN_DAY"] = "2026-09-13"
        say(artifact_day(local) == "2026-09-13",
            "artifact_day prefers CHAIN_DAY over a DIFFERENT local date",
            artifact_day(local))
        os.environ["CHAIN_DAY"] = "not-a-date"
        try:
            artifact_day(local); bad = False
        except ValueError:
            bad = True
        say(bad, "a malformed CHAIN_DAY raises instead of silently falling back")
    finally:
        os.environ.pop("CHAIN_DAY", None)
        if env is not None:
            os.environ["CHAIN_DAY"] = env

    # half-open bounds
    a, _ = in_et_window(datetime(2026, 7, 1, 0, 0, tzinfo=ET), (0, 4))
    b, _ = in_et_window(datetime(2026, 7, 1, 4, 0, tzinfo=ET), (0, 4))
    say(a and not b, "bounds are half-open: lo included, hi excluded")

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(selftest())
