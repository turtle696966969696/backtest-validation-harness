#!/usr/bin/env python3
"""Point-in-time consensus: the as-of join, and the vendor probe that certifies it.

The fundamental-data lookahead invariant covers
a class G-C/G-F cannot see: a *fundamental* input that is point-in-time-**today**
applied to a historical decision. test #14 (PEAD-SUE) needs analyst consensus as it
stood **before** each historical announcement. A vendor returning 200 for an
estimates endpoint is not evidence of that — a restated present-day snapshot has
the same shape as a genuine as-of series, and silently leaks the answer into the
signal.

Two halves, deliberately:

  consensus_asof()  the join every SUE build must go through. It refuses to
                    return a number for a record that cannot prove its own
                    vintage — no as-of timestamp, no value. Structural, not
                    documented: there is no code path that reads an estimate
                    without passing the boundary test.

  probe_vendor()    the characterization the join's trust rests on. Asks whether
                    THIS vendor on THIS plan can serve as-of-then consensus at
                    all, writes a dated verdict card, and pins a baseline of
                    already-settled quarters so the question is re-asked on
                    every later run instead of answered once and trusted forever.

Legs (each reports its own power — a clean leg on zero powered observations is
no evidence):

  L1 vintage field   does the payload carry a timestamp saying when the estimate
                     was made? Without one, as-of-then is unprovable by
                     construction and the verdict is DECLINE regardless of L2/L3.
  L2 backfill        are settled quarters' estimates distinguishable from their
                     actuals? All-equal is the naive-backfill tell. Includes a
                     convergence sub-leg: if estimates are quietly restated
                     toward actuals, |surprise| shrinks with time since the
                     event.
  L3 drift pin       hash-pinned estimates for quarters that settled long ago.
                     Those numbers can never legitimately change again. If a
                     later run sees them move, the series is mutable and
                     therefore not point-in-time — caught on the re-run, which
                     is the whole point of pinning rather than probing once.

    ~/vibe-trading/.venv/bin/python pit_consensus.py probe    # network
    ~/vibe-trading/.venv/bin/python pit_consensus.py status   # offline; exit 0 only if gate OPEN (1 while CLOSED/DECLINE)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
STATE = HOME / ".vibe-trading" / "pit_consensus"
CARD = STATE / "vendor_card.json"
PIN = STATE / "pin_baseline.json"

FMP_BASE = "https://financialmodelingprep.com/stable"
# Quarters settled before this are never legitimately revised again: their
# estimate row is a fixed historical fact, so any movement is vendor mutation.
PIN_SETTLED_BEFORE = date(2024, 1, 1)
# Matches the `Cleared`-not-"Validated" 90-day sunset: a vendor characterization
# is a claim about a live third party and decays exactly like any other verdict.
CARD_SUNSET_DAYS = 90


# ------------------------------------------------------------------ join ----

def consensus_asof(est: pd.DataFrame, decision: pd.Timestamp) -> float:
    """Consensus EPS knowable strictly BEFORE `decision`, or NaN if unprovable.

    `est` needs columns `asof` (when the estimate was published//last known to
    hold) and `eps`. Rows without a usable `asof` are not "probably fine" — they
    are unusable, and this declines rather than guessing, the same fail-safe
    `shares_asof_disclosure` takes for PIT shares.
    """
    if est is None or len(est) == 0 or "asof" not in est or "eps" not in est:
        return float("nan")
    d = pd.DataFrame({"asof": pd.to_datetime(est["asof"], errors="coerce"),
                      "eps": pd.to_numeric(est["eps"], errors="coerce")}).dropna()
    if d.empty:
        return float("nan")
    # STRICTLY before: a figure stamped at the decision instant is not proven to
    # have been knowable when the decision was taken.
    usable = d[d["asof"] < pd.Timestamp(decision)]
    if usable.empty:
        return float("nan")
    return float(usable.sort_values("asof")["eps"].iloc[-1])


def vintage_ok(row: dict, event: date) -> bool:
    """True iff a vendor row proves its estimate predates its own event."""
    lu = row.get("lastUpdated")
    if not lu:
        return False
    try:
        return date.fromisoformat(str(lu)[:10]) < event
    except ValueError:
        return False


# ----------------------------------------------------------------- probe ----

def fmp_key() -> str | None:
    """The FMP key comes from the environment only."""
    return os.environ.get("FMP_API_KEY") or None


def key_fingerprint(key: str | None) -> str:
    """Identify the key without ever storing it. A new key = a new probe."""
    return hashlib.sha256(key.encode()).hexdigest()[:12] if key else "none"


def fetch_earnings(symbol: str, key: str, limit: int = 40, *,
                   sess=None, policy=None, stats=None, sleep=None) -> list[dict]:
    """One name's earnings rows, through the bounded-retry layer.

    Retry is NOT optional decoration here, and the asymmetry with EDGAR is the
    reason: an EDGAR document re-fetched tomorrow is the same document, so a
    lost fetch costs time. A forward-collection capture re-taken tomorrow is a
    DIFFERENT observation — the artifact's entire content is *when we saw the
    number* — so a lost fetch is unrecoverable by construction. The layer that
    matters least on the re-runnable path matters most here.

    `requests.Timeout` (which `ReadTimeout` subclasses) is already in
    `edgar_cache.RETRYABLE_EXC`; that is the exact fault that silently dropped
    five names on 2026-08-28, so this reuses that set rather than restating it.
    """
    import requests
    from edgar_cache import DEFAULT_RETRY, get_with_retry
    sess = sess or requests.Session()
    policy = policy or DEFAULT_RETRY
    url = f"{FMP_BASE}/earnings?" + urllib.parse.urlencode(
        {"symbol": symbol, "limit": limit, "apikey": key})
    kw = {"policy": policy, "timeout": 30, "stats": stats}
    if sleep is not None:
        kw["sleep"] = sleep
    r = get_with_retry(sess, url, **kw)
    r.raise_for_status()
    d = r.json()
    return d if isinstance(d, list) else []


def leg_vintage(rows_by_sym: dict[str, list[dict]]) -> dict:
    """L1: can any settled row prove it was written before its own event?"""
    total = pre = missing = 0
    lags: list[int] = []
    for rows in rows_by_sym.values():
        for r in rows:
            if r.get("epsActual") is None or r.get("epsEstimated") is None:
                continue
            total += 1
            ev = date.fromisoformat(r["date"][:10])
            lu = r.get("lastUpdated")
            if not lu:
                missing += 1
                continue
            lag = (date.fromisoformat(str(lu)[:10]) - ev).days
            lags.append(lag)
            if lag < 0:
                pre += 1
    return {"leg": "L1-vintage", "powered": total, "with_timestamp": len(lags),
            "no_timestamp": missing, "proven_pre_event": pre,
            "median_lag_days": int(np.median(lags)) if lags else None,
            "min_lag_days": min(lags) if lags else None,
            # A timestamp that is ALWAYS post-event proves the row was rewritten
            # after the answer was known. It does not prove the value changed —
            # it proves the value is not protected from changing.
            "pass": bool(total and pre == total),
            "note": ("no settled row carries a timestamp predating its own event"
                     if total and pre == 0 else
                     "some rows prove pre-event vintage")}


def leg_backfill(rows_by_sym: dict[str, list[dict]]) -> dict:
    """L2: are settled estimates distinguishable from the actuals they predict?"""
    exact = 0
    surprises: list[float] = []
    aged: list[tuple[int, float]] = []
    for rows in rows_by_sym.values():
        for r in rows:
            a, e = r.get("epsActual"), r.get("epsEstimated")
            if a is None or e is None:
                continue
            if a == e:
                exact += 1
            if e:
                s = abs(float(a) - float(e)) / abs(float(e))
                if s < 10:                      # drop near-zero-estimate blowups
                    surprises.append(s)
                    ev = date.fromisoformat(r["date"][:10])
                    aged.append(((date.today() - ev).days, s))
    n = len(surprises)
    # Convergence sub-leg: quiet restatement toward the actual would make older
    # events look MORE accurate than recent ones. Correlation near zero is the
    # honest-data expectation.
    rho = None
    if n >= 12:
        x = np.array([a for a, _ in aged], float)
        y = np.array([s for _, s in aged], float)
        if x.std() > 0 and y.std() > 0:
            rho = float(np.corrcoef(x, y)[0, 1])
    return {"leg": "L2-backfill", "powered": n, "exact_matches": exact,
            "median_abs_surprise_pct": round(float(np.median(surprises)) * 100, 2) if n else None,
            "age_vs_surprise_corr": round(rho, 3) if rho is not None else None,
            "pass": bool(n >= 12 and exact / max(n, 1) < 0.25
                         and (rho is None or rho > -0.5)),
            "note": "estimates differ from actuals like a real surprise distribution"
                    if n and exact / max(n, 1) < 0.25 else
                    "estimates collapse onto actuals — backfill tell"}


def _pin_rows(rows_by_sym: dict[str, list[dict]]) -> dict[str, float]:
    """Estimates for quarters settled long enough that revision is illegitimate."""
    out: dict[str, float] = {}
    for sym, rows in rows_by_sym.items():
        for r in rows:
            if r.get("epsEstimated") is None or r.get("epsActual") is None:
                continue
            ev = date.fromisoformat(r["date"][:10])
            if ev < PIN_SETTLED_BEFORE:
                out[f"{sym}:{r['date'][:10]}"] = float(r["epsEstimated"])
    return dict(sorted(out.items()))


def leg_drift(rows_by_sym: dict[str, list[dict]], pin_path: Path = PIN) -> dict:
    """L3: pin settled quarters; on any later run, movement = mutable series."""
    now = _pin_rows(rows_by_sym)
    if not pin_path.exists():
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(pin_path, {"created": date.today().isoformat(),
                                 "settled_before": PIN_SETTLED_BEFORE.isoformat(),
                                 "values": now})
        return {"leg": "L3-drift", "powered": 0, "pinned": len(now),
                "baseline_established": True, "pass": True,
                "note": f"baseline pinned for {len(now)} settled quarters — "
                        "this leg has NO power until a later run compares"}
    base = json.load(open(pin_path))
    old = base.get("values", {})
    shared = sorted(set(old) & set(now))
    moved = [k for k in shared if abs(old[k] - now[k]) > 1e-9]
    return {"leg": "L3-drift", "powered": len(shared), "pinned": len(now),
            "baseline_established": False, "moved": moved[:10],
            "moved_count": len(moved),
            "baseline_date": base.get("created"),
            "pass": bool(shared and not moved),
            "note": (f"{len(moved)} settled estimate(s) changed since "
                     f"{base.get('created')} — series is mutable, not PIT"
                     if moved else
                     f"{len(shared)} settled estimates unchanged since "
                     f"{base.get('created')}")}


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


def probe_vendor(symbols: list[str], key: str | None = None,
                 card_path: Path = CARD, pin_path: Path = PIN) -> dict:
    key = key or fmp_key()
    if not key:
        raise SystemExit("no FMP key resolvable (set env FMP_API_KEY)")
    rows = {s: fetch_earnings(s, key) for s in symbols}
    legs = [leg_vintage(rows), leg_backfill(rows), leg_drift(rows, pin_path)]

    # L1 is dispositive: without a vintage field, no amount of L2/L3 evidence
    # turns the series into an as-of-then one. Best case there is DECLINE, never
    # CLEARED — "we can't disprove it" is not "we proved it".
    l1, l3 = legs[0], legs[2]
    if not l1["pass"]:
        verdict = "DECLINE"
        why = ("vendor exposes no per-row timestamp predating the event, so "
               "as-of-then consensus cannot be established from the payload")
    elif not all(x["pass"] for x in legs):
        verdict = "FAIL"
        why = "; ".join(x["note"] for x in legs if not x["pass"])
    elif l3.get("baseline_established"):
        verdict = "DECLINE"
        why = "drift pin has no power yet — re-run after the baseline ages"
    else:
        verdict = "CLEARED"
        why = "vintage proven pre-event, no backfill tell, no drift since pin"

    card = {"probe": "pit-consensus", "verdict": verdict, "why": why,
            "run": date.today().isoformat(),
            "sunset": (date.today() + timedelta(days=CARD_SUNSET_DAYS)).isoformat(),
            "provenance": {"endpoint": f"{FMP_BASE}/earnings",
                           "symbols": symbols,
                           "key_fingerprint": key_fingerprint(key),
                           "rows_fetched": {s: len(r) for s, r in rows.items()}},
            "legs": legs}
    _atomic_write(card_path, card)
    return card


# ------------------------------------------------------- forward-collect ----
#
# The vendor cannot tell us when an estimate was made. We can, for every
# estimate from today onward, by recording when WE saw it — a vintage the
# vendor is not the custodian of and cannot restate. That builds the as-of
# series FMP declines to serve, prospectively.
#
# Append-on-change: a stored row means "this value took effect no later than
# `captured`, and held until the next row for that period". Unchanged days
# write nothing, so the store is a revision log rather than a daily transcript.
# Coverage is recorded separately in the run log — without it, "no row" is
# ambiguous between "consensus was stable" and "the collector never ran", and
# that ambiguity is itself a lookahead hazard.

FORWARD = STATE / "forward"
RUNLOG = STATE / "collect_runs.jsonl"


def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:                      # O_APPEND: atomic per line
        fh.write(json.dumps(rec, default=str) + "\n")


def _last_seen(path: Path) -> dict[str, float]:
    """Latest captured estimate per fiscal period, for change detection."""
    out: dict[str, float] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                out[r["period"]] = r["eps_estimated"]
            except (json.JSONDecodeError, KeyError):
                continue                             # a torn line must not stop us
    return out


# Local→ET arithmetic is shared with the weekly chain via ~/market_clock.py
# (the machine_language.py pattern): ONE implementation of the conversion that
# has produced three separate scheduling defects here. This module keeps its
# own window and its own refusal prose — a message vague enough to serve both
# callers is how a refusal gets misread as a failure.
sys.path.insert(0, str(Path.home()))
from market_clock import ET, in_et_window, to_et  # noqa: E402
# The capture window, in ET, enforced by the collector itself (see
# `et_window_check`). 00:00-04:00 ET brackets the 01:00 ET the schedule always
# intended, with the bounds chosen for what is on each side of them rather than
# for tidiness: after 00:00 the prior session's post-close announcements
# (16:00-17:00 ET) have had ~7h to land in the vendor's `epsActual`, and before
# 04:00 no pre-market announcement has been made.
COLLECT_WINDOW_ET = (0, 4)
CHECKPOINT = STATE / "collect_checkpoint.json"

# The WIDE store (2026-09-25): S&P 500 names outside the screener universe,
# collected any hour after the 188 lands, rotating, per-row fetch stamps.
# REVISION-ONLY: its captures are not inside the 00:00-04:00 ET window, so it
# must never feed `consensus_asof` (SUE/PEAD). Separate paths, so nothing that
# reads FORWARD/RUNLOG/CHECKPOINT can see it by accident.
WIDE_STATE = HOME / ".vibe-trading" / "pit_consensus_wide"
WIDE_FORWARD = WIDE_STATE / "forward"
WIDE_RUNLOG = WIDE_STATE / "collect_runs.jsonl"
WIDE_CHECKPOINT = WIDE_STATE / "collect_checkpoint.json"
WIDE_UNIVERSE = WIDE_STATE / "universe_2026-09-25.json"
WIDE_CARD = """# pit_consensus_wide -- REVISION-ONLY store (created 2026-09-25)

- Universe: FMP /stable/sp500-constituent minus the 129 US screener names,
  frozen once in universe_2026-09-25.json (sha256 inside).
- Collected ANY HOUR, only after the 188-name capture has landed that ET day
  (pit_consensus_collect.py --wide), rotating with a persistent cursor.
- Each row's `captured` is its own fetch instant (naive local), not a run start.
  From 2026-09-27 each row also carries `captured_et` (tz-aware ET, the same
  instant). Rows without it were written at +0700 (Etc/GMT-7) local time.
- NEVER use for consensus_asof / SUE: captures are outside the 00:00-04:00 ET
  window that protects consensus-as-of integrity. A revision dated at its
  capture, traded at the next open after it, is lookahead-safe at any hour.
"""


def freeze_wide_universe(key: str | None = None, path: Path = WIDE_UNIVERSE) -> dict:
    """Fetch the S&P 500 list once, subtract the screener's US names, freeze it.
    Refuses to overwrite: the universe is part of the store's definition."""
    import requests
    if path.exists():
        raise SystemExit(f"{path} exists -- the wide universe is frozen; not overwriting")
    key = key or fmp_key()
    r = requests.get(f"{FMP_BASE}/sp500-constituent", params={"apikey": key}, timeout=30)
    r.raise_for_status()
    sys.path.insert(0, str(HOME))
    from screener import TICKERS
    us = {t for t in TICKERS if not t.endswith(".L")}
    syms = sorted({row["symbol"] for row in r.json()} - us)
    body = {"source": "FMP /stable/sp500-constituent minus screener US names",
            "fetched": datetime.now().isoformat(timespec="seconds"),
            "n": len(syms), "symbols": syms,
            "sha256": hashlib.sha256("\n".join(syms).encode()).hexdigest()}
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, body)
    (path.parent / "STORE_CARD.md").write_text(WIDE_CARD)
    return body


def load_wide_universe(path: Path = WIDE_UNIVERSE) -> list[str]:
    body = json.loads(Path(path).read_text())
    syms = body["symbols"]
    if hashlib.sha256("\n".join(syms).encode()).hexdigest() != body["sha256"]:
        raise SystemExit(f"{path}: sha256 mismatch -- the frozen universe was edited")
    return syms


def et_window_check(now: datetime | None = None,
                    window: tuple[int, int] = COLLECT_WINDOW_ET) -> tuple[bool, datetime, str]:
    """Is it safe, in ET, to take a capture right now?

    The collector computes this itself instead of trusting its schedule, because
    the schedule was wrong for three days and nobody could see it: the plist
    says `Hour 6`, the machine's clock is Etc/GMT-7, and 06:00 there is 19:00
    ET the PREVIOUS day — inside the post-close announcement window this whole
    apparatus exists to stay out of. Every run that did land correctly landed at
    ~12:00 local because the machine was asleep at 06:00 and launchd fired on
    wake. A sleeping laptop is not a control; this function is.

    Returns (ok, et_now, why). Naive datetimes are read as local time, which is
    what `datetime.now()` hands us.
    """
    ok, et = in_et_window(now, window)
    lo, hi = window
    why = (f"{et:%H:%M} ET is inside the {lo:02d}:00-{hi:02d}:00 ET capture window"
           if ok else
           f"{et:%H:%M} ET is OUTSIDE the {lo:02d}:00-{hi:02d}:00 ET capture "
           f"window — a capture here can store a post-announcement revision as "
           f"pre-announcement consensus")
    return ok, et, why


def _load_checkpoint(path: Path, et_day: str) -> dict:
    """Today's partial progress, or a fresh slate.

    Keyed on the ET DAY, not the local day: a checkpoint that rolled over at a
    different midnight than the capture window would resume into the wrong
    session. A checkpoint from any other day is ignored rather than deleted —
    it is evidence of what that day managed.
    """
    try:
        cp = json.loads(Path(path).read_text())
        if cp.get("et_day") == et_day:
            return {"et_day": et_day, "done": list(cp.get("done", [])),
                    "failed": list(cp.get("failed", []))}
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        pass
    return {"et_day": et_day, "done": [], "failed": []}


def _load_cursor(path: Path) -> str | None:
    """The rotating collector's next name, from ANY day. Unlike `done`, which
    resets each ET day, the cursor must survive the rollover: a pass that ran
    out of awake time stopped somewhere, and tomorrow starts THERE, not at the
    top -- or the same tail names are starved every day."""
    try:
        return json.loads(Path(path).read_text()).get("cursor")
    except (FileNotFoundError, json.JSONDecodeError, TypeError, AttributeError):
        return None


def collect_forward(symbols: list[str], key: str | None = None,
                    store: Path = FORWARD, runlog: Path = RUNLOG,
                    now: datetime | None = None, *,
                    force: bool = False, resume: bool = True,
                    checkpoint: Path = CHECKPOINT,
                    window: tuple[int, int] = COLLECT_WINDOW_ET,
                    policy=None, sleep=None,
                    rotate: bool = False, clock=None) -> dict:
    """Snapshot today's consensus for every not-yet-reported quarter.

    Refuses outside the ET capture window unless `force`. A refusal is written
    to the run log as a first-class record: "no rows today" must never be
    ambiguous between *consensus was stable*, *the collector never ran*, and
    *the collector declined* — the same reason the run log exists at all.

    `rotate=True` is the wide, any-hour store (2026-09-25). Two differences,
    both absent from the 188 path, which stays byte-unchanged:
      * a persistent cursor: the pass starts where the last one stopped, on
        any day (`_load_cursor`);
      * per-row stamps: each row's `captured` is ITS OWN fetch instant
        (`clock`, default `datetime.now`), not the run's start. A run that
        starts before the open, sleeps, and fetches after it would otherwise
        stamp a number earlier than it was seen -- lookahead. The 188 path is
        safe only because its window ends at 04:00 ET, before any open.
    """
    from edgar_cache import RetryStats
    key = key or fmp_key()
    if not key:
        raise SystemExit("no FMP key resolvable (set env FMP_API_KEY)")
    now = now or datetime.now()
    ok, et, why = et_window_check(now, window)
    et_day = et.date().isoformat()
    # `captured` stays a NAIVE local wall-clock string, byte-compatible with the
    # 185 rows already in the store. Mixing naive and tz-aware stamps in one
    # jsonl makes `consensus_asof` raise on comparison rather than decline —
    # caught by the existing collector test the moment an aware `now` was passed.
    # The authoritative instant lives in `et_captured` on the run record; the
    # store's own column is deliberately left on its existing convention rather
    # than re-based under 185 rows that cannot be re-derived.
    cap_iso = (now.replace(tzinfo=None) if now.tzinfo else now).isoformat(timespec="seconds")
    if not ok and not force:
        run = {"captured": cap_iso,
               "et_captured": et.isoformat(timespec="seconds"), "et_day": et_day,
               "status": "refused", "window_ok": False, "why": why,
               "covered": [], "failed": [], "n_covered": 0, "n_failed": 0,
               "n_requested": len(symbols), "rows_written": 0,
               "key_fingerprint": key_fingerprint(key)}
        _append_jsonl(runlog, run)
        return run

    cp = _load_checkpoint(checkpoint, et_day) if resume else {"et_day": et_day,
                                                              "done": [], "failed": []}
    already = set(cp["done"])
    stats = RetryStats()
    covered, failed, written = list(cp["done"]), [], 0
    order = list(symbols)
    if rotate:
        cur = _load_cursor(checkpoint)
        if cur in order:
            i = order.index(cur)
            order = order[i:] + order[:i]
        cp["cursor"] = cur

    def _advance(i):
        if rotate:                                   # next unprocessed name
            cp["cursor"] = order[(i + 1) % len(order)]

    for i, sym in enumerate(order):
        if sym in already:
            continue                                 # captured earlier today
        try:
            rows = fetch_earnings(sym, key, limit=8, policy=policy,
                                  stats=stats, sleep=sleep)
        except Exception as exc:                     # loud per name, never silent
            failed.append({"symbol": sym, "error": f"{type(exc).__name__}: {exc}"})
            cp["failed"] = [f["symbol"] for f in failed]
            _advance(i)
            _atomic_write(checkpoint, cp)
            continue
        if rotate:
            t = (clock or datetime.now)()
            stamp = (t.replace(tzinfo=None) if t.tzinfo else t).isoformat(timespec="seconds")
            # The naive `captured` is readable only while the machine's zone is
            # known (+0700 until the next zone change); `captured_et` is the same
            # instant, unambiguous after any zone change.
            extra = {"captured_et": to_et(t).isoformat(timespec="seconds")}
        else:
            stamp, extra = cap_iso, {}
        path = store / f"{sym}.jsonl"
        seen = _last_seen(path)
        for r in rows:
            # Unreported quarters only: once actuals land the number is history,
            # and history is what we already know the vendor rewrites.
            if r.get("epsActual") is not None or r.get("epsEstimated") is None:
                continue
            period, eps = r["date"][:10], float(r["epsEstimated"])
            if period in seen and abs(seen[period] - eps) < 1e-12:
                continue                             # unchanged: run log covers it
            _append_jsonl(path, {
                "captured": stamp, **extra,
                "symbol": sym, "period": period, "eps_estimated": eps,
                "revenue_estimated": r.get("revenueEstimated"),
                "vendor_last_updated": r.get("lastUpdated"),
            })
            written += 1
        covered.append(sym)
        cp["done"] = covered
        _advance(i)
        _atomic_write(checkpoint, cp)                # per-name, so a kill resumes
    # The FINISH instant (silent-fallback #18, 2026-10-13/11-23): the window was
    # checked only at the start, so a run started at 03:58 ET that sleeps and
    # finishes at 04:03 ET logged `window_ok true`. `window_ok` now means the
    # run started AND finished inside the window, on the same ET day.
    fin_ok, fin_et, fin_why = et_window_check((clock or datetime.now)(), window)
    fin_ok = fin_ok and fin_et.date().isoformat() == et_day
    run = {"captured": cap_iso,
           "et_captured": et.isoformat(timespec="seconds"), "et_day": et_day,
           "et_finished": fin_et.isoformat(timespec="seconds"),
           "status": "collected", "window_ok": ok and fin_ok,
           "why": why if fin_ok else f"{why}; FINISHED {fin_et:%Y-%m-%d} {fin_why}",
           "forced": bool(force and not ok),
           "resumed": len(already),
           "covered": covered, "failed": failed,
           "n_covered": len(covered), "n_failed": len(failed),
           "n_requested": len(symbols),
           "rows_written": written,
           "retry": {"retries": stats.retries, "recovered": stats.recovered,
                     "failed": stats.failed, "by_reason": dict(stats.by_reason),
                     "summary": stats.summary()},
           "key_fingerprint": key_fingerprint(key)}
    _append_jsonl(runlog, run)
    return run


# Run records written before `et_finished` existed carry only the START check.
# Their finish is the wrapper's last exit line for the ET day in
# the collector's log, replayed over every collected day 2026-09-08..11-28.
# Every other legacy day's last exit line is before 04:00 ET. A day counts only
# if n_failed is 0 AND its last exit line is inside the window.
LEGACY_LAST_DAY = "2026-11-28"
LEGACY_LATE_EXIT = {  # et_day: the day's last exit line, ET
    "2026-10-06": "05:50", "2026-10-07": "07:12", "2026-10-08": "12:19",
    "2026-10-09": "04:08", "2026-10-13": "05:57", "2026-10-14": "05:11",
    "2026-11-21": "06:32", "2026-11-23": "04:03", "2026-11-24": "10:51",
    "2026-11-28": "04:18",
}


def counted_days(runlog: Path = RUNLOG, since: str = "") -> set[str]:
    """ET days the 188 captured in full INSIDE the window: a `collected`,
    unforced row with every requested name, `n_failed 0`, started and FINISHED
    in the window (a resumed day counts once its resume does). One definition
    for every reader. A post-legacy row without `et_finished` raises: its
    finish is unknown, and counting it is the defect this replaces."""
    days: set[str] = set()
    try:
        lines = Path(runlog).read_text().splitlines()
    except FileNotFoundError:
        return days
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        d = r.get("et_day", "")
        if (r.get("status") != "collected" or r.get("forced") or d < since
                or not r.get("window_ok") or r.get("n_failed") != 0
                or not r.get("n_requested") or r.get("n_covered", 0) < r["n_requested"]):
            continue
        if "et_finished" in r:
            ok, fin = in_et_window(datetime.fromisoformat(r["et_finished"]), COLLECT_WINDOW_ET)
            ok = ok and fin.date().isoformat() == d
        elif d <= LEGACY_LAST_DAY:
            ok = d not in LEGACY_LATE_EXIT
        else:
            raise ValueError(f"run log: collected row for {d} has no et_finished "
                             f"(legacy ends {LEGACY_LAST_DAY}) -- finish unknown, not counted")
        if ok:
            days.add(d)
    return days


def forward_series(symbol: str, store: Path = FORWARD) -> pd.DataFrame:
    """Collected revisions as a frame `consensus_asof` can consume directly.

    `asof` is OUR capture time, which is the whole point: this column is the
    vintage the vendor could not supply.
    """
    path = Path(store) / f"{symbol}.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=["asof", "eps", "period"])
    recs = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                recs.append({"asof": pd.Timestamp(r["captured"]),
                             "eps": float(r["eps_estimated"]),
                             "period": r["period"]})
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return pd.DataFrame(recs, columns=["asof", "eps", "period"])


def forward_coverage(runlog: Path = RUNLOG, today: date | None = None) -> dict:
    """What the forward store can honestly claim: span, runs, gaps.

    `max_gap_days` is the largest hole BETWEEN collected days — it is silent
    about the hole between the last collected day and now, which is the only
    gap that is still growing. That distinction is not academic: on 2026-09-08
    this returned `2026-08-25 .. 2026-08-28, max gap 1d` while the collector
    had refused eleven days running, and the status note written from it said
    four. `stale_days` and `trailing_refusals` are the trailing hole, reported
    beside the interior one so a dead collector cannot read as a healthy store.
    """
    if not Path(runlog).exists():
        return {"runs": 0, "first": None, "last": None, "distinct_days": 0, "max_gap_days": None,
                "stale_days": None, "trailing_refusals": 0}
    runs = []
    for line in Path(runlog).read_text().splitlines():
        if line.strip():
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not runs:
        return {"runs": 0, "first": None, "last": None, "distinct_days": 0, "max_gap_days": None,
                "stale_days": None, "trailing_refusals": 0}
    # A run that REFUSED (outside the ET capture window) or covered nothing is
    # not a day of coverage — counting it would make the store claim exactly the
    # span it does not have, which is the failure this whole module exists to
    # refuse. Records written before `status` existed were all real collections,
    # so their absent key reads as "collected" rather than as unknown.
    collected = [r for r in runs
                 if r.get("status", "collected") != "refused" and r.get("n_covered", 1)]
    refused = [r for r in runs if r.get("status") == "refused"]
    partial = [r for r in collected if r.get("n_failed", 0)]
    # How many runs since the last collection were refusals — the trailing
    # hole, counted from the END of the log rather than derived from the day
    # set, so a day carrying both a refusal and a collection is not miscounted.
    trailing = 0
    for r in reversed(runs):
        if r.get("status") == "refused":
            trailing += 1
        else:
            break
    today = today or date.today()
    if not collected:
        return {"runs": len(runs), "first": None, "last": None,
                "distinct_days": 0, "max_gap_days": None, "last_failures": 0,
                "refused_days": sorted({r["captured"][:10] for r in refused}),
                "partial_days": [], "stale_days": None,
                "trailing_refusals": trailing}
    days = sorted({r["captured"][:10] for r in collected})
    gaps = [(date.fromisoformat(b) - date.fromisoformat(a)).days
            for a, b in zip(days, days[1:])]
    return {"runs": len(runs), "first": days[0], "last": days[-1],
            "distinct_days": len(days),
            "max_gap_days": max(gaps) if gaps else 0,
            "stale_days": (today - date.fromisoformat(days[-1])).days,
            "trailing_refusals": trailing,
            "last_failures": collected[-1].get("n_failed", 0),
            "refused_days": sorted({r["captured"][:10] for r in refused}),
            "partial_days": sorted({r["captured"][:10] for r in partial})}


# ------------------------------------------------------------------ gate ----

def card_gate(card_path: Path = CARD, key: str | None = None,
              today: date | None = None) -> tuple[bool, str]:
    """Offline gate: may a SUE/PEAD build read vendor consensus right now?

    Fails closed on a missing, stale, non-CLEARED, or wrong-key card. Staleness
    and fingerprint are what stop this being a once-and-forever answer: a new
    key or a 90-day-old verdict re-opens the question by itself.
    """
    today = today or date.today()
    if not Path(card_path).exists():
        return False, "no vendor card — run `pit_consensus.py probe`"
    card = json.load(open(card_path))
    fp = card.get("provenance", {}).get("key_fingerprint")
    want = key_fingerprint(key if key is not None else fmp_key())
    if fp != want:
        return False, f"card was produced under key {fp}, current key is {want}"
    run = date.fromisoformat(card["run"])
    age = (today - run).days
    if age > CARD_SUNSET_DAYS:
        return False, f"card is {age}d old (sunset {CARD_SUNSET_DAYS}d) — re-probe"
    if card.get("verdict") != "CLEARED":
        return False, f"vendor verdict {card.get('verdict')}: {card.get('why')}"
    return True, f"CLEARED {age}d ago, key {fp}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["probe", "collect", "status", "wide-universe"])
    ap.add_argument("--wide", action="store_true",
                    help="collect the revision-only WIDE store (any hour, rotating)")
    ap.add_argument("--force", action="store_true",
                    help="collect outside the ET capture window (declares the "
                         "announcement risk rather than hiding it)")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore today's checkpoint and re-fetch every symbol")
    ap.add_argument("--symbols", default=None,
                    help="comma list; probe defaults to AAPL,MSFT,XOM, "
                         "collect to the screener universe")
    args = ap.parse_args()

    if args.cmd == "wide-universe":
        body = freeze_wide_universe()
        print(f"  wide universe frozen: {body['n']} names -> {WIDE_UNIVERSE}  "
              f"(sha256 {body['sha256'][:12]})")
        return 0

    if args.cmd == "collect" and args.wide:
        if not WIDE_UNIVERSE.exists():
            raise SystemExit(f"no frozen wide universe at {WIDE_UNIVERSE}; run `wide-universe` first")
        syms = load_wide_universe(WIDE_UNIVERSE)       # explicit: read at call time
        run = collect_forward(syms, store=WIDE_FORWARD, runlog=WIDE_RUNLOG,
                              checkpoint=WIDE_CHECKPOINT, window=(0, 24), rotate=True)
        print(f"  WIDE forward-collect {run['captured']}  ·  et_day {run['et_day']}  ·  "
              f"covered {run['n_covered']}/{len(syms)}  ·  failed {run['n_failed']}  ·  "
              f"new revision rows {run['rows_written']}  ·  resumed {run['resumed']}")
        print(f"  retry: {run['retry']['summary']}")
        if not run["n_covered"]:
            return 1
        return 2 if run["n_failed"] else 0

    if args.cmd == "collect":
        if args.symbols:
            syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        else:
            sys.path.insert(0, str(HOME))
            from screener import TICKERS          # the universe test #14 would use
            syms = list(TICKERS)
        run = collect_forward(syms, force=args.force, resume=not args.no_resume)
        if run["status"] == "refused":
            print(f"  forward-collect REFUSED — {run['why']}")
            print(f"    et now {run['et_captured']}  ·  no rows written, no "
                  f"partial state; run log carries the refusal so this day is "
                  f"a declared gap, not a silent one.")
            print("    override with --force only if you can say why the "
                  "announcement risk does not apply to this run.\n")
            return 1
        cov = forward_coverage()
        print(f"  forward-collect {run['captured']}  ·  key {run['key_fingerprint']}")
        print(f"  window: {run['why']}" + ("  [FORCED]" if run["forced"] else ""))
        print(f"  covered {run['n_covered']}/{len(syms)}  ·  failed "
              f"{run['n_failed']}  ·  new revision rows {run['rows_written']}"
              + (f"  ·  resumed {run['resumed']} from checkpoint"
                 if run["resumed"] else ""))
        print(f"  retry: {run['retry']['summary']}")
        for f in run["failed"][:5]:
            print(f"    ! {f['symbol']}: {f['error'][:90]}")
        print(f"  store span: {cov['first']} .. {cov['last']}  "
              f"({cov['distinct_days']} days, max gap {cov['max_gap_days']}d)")
        # Honest about what this is worth today: nothing, for years.
        print("  NOTE: usable for SUE only once a collected quarter has since "
              "reported; no historical claim is available from this store.\n")
        # Three outcomes, three codes — `0 if n_covered` could not tell 188/188
        # from 1/188, so a day that lost five names exited clean and nothing
        # watching the exit status could have known. A partial day is a
        # permanent hole in a forward series; it gets its own code.
        if not run["n_covered"]:
            return 1
        if run["n_failed"]:
            print(f"  PARTIAL: {run['n_failed']} name(s) missing for {run['et_day']} "
                  f"— re-run today to resume from the checkpoint; a day not "
                  f"completed today cannot be recovered later.\n")
            return 2
        return 0

    if args.cmd == "probe":
        card = probe_vendor([s.strip() for s in
                             (args.symbols or "AAPL,MSFT,XOM").split(",") if s.strip()])
        print(f"\n  PIT consensus probe — {card['provenance']['endpoint']}")
        print(f"  Key {card['provenance']['key_fingerprint']}  ·  run {card['run']}\n")
        for leg in card["legs"]:
            mark = "[x]" if leg["pass"] else "[!]"
            print(f"  {mark} {leg['leg']:<13} powered={leg['powered']:<4} {leg['note']}")
            if leg["leg"] == "L1-vintage" and leg["median_lag_days"] is not None:
                print(f"      lastUpdated − event: median {leg['median_lag_days']}d, "
                      f"min {leg['min_lag_days']}d; proven pre-event "
                      f"{leg['proven_pre_event']}/{leg['powered']}")
            if leg["leg"] == "L2-backfill" and leg["powered"]:
                print(f"      exact matches {leg['exact_matches']}/{leg['powered']}, "
                      f"median |surprise| {leg['median_abs_surprise_pct']}%, "
                      f"age~surprise corr {leg['age_vs_surprise_corr']}")
        print(f"\n  VERDICT: {card['verdict']} — {card['why']}")
        print(f"  Card: {CARD}\n")
        return 0 if card["verdict"] == "CLEARED" else 1

    ok, why = card_gate()
    cov = forward_coverage()
    print(f"  pit-consensus gate: {'OPEN' if ok else 'CLOSED'} — {why}")
    print(f"  forward store: {cov['runs']} runs, {cov['first']} .. {cov['last']}, "
          f"max interior gap {cov['max_gap_days']}d")
    # The trailing hole, always printed — including when it is zero. A health
    # line that appears only when something is wrong teaches a reader that its
    # absence means nothing was checked.
    stale, trailing = cov.get("stale_days"), cov.get("trailing_refusals", 0)
    if stale is None:
        print("  collection: NEVER — the store has no collected day at all")
    elif stale <= 1:
        print(f"  collection: current — last capture {cov['last']} ({stale}d ago)")
    else:
        print(f"  collection: STALE — last capture {cov['last']}, {stale}d ago; "
              f"{trailing} refusal(s) since. Those vintages are unrecoverable.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
