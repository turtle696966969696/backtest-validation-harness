#!/usr/bin/env python3
"""PIT estimate-revision event study (built 2026-09-27 on fixtures, to a spec
written 2026-09-25 before any real data was read).

    event     a change in the NEAREST unreported period's eps_estimated,
              observed in the forward stores (the 188's US names + the WIDE
              store). The first row of a (name, period) is a baseline.
    decision  the first session open strictly AFTER the capture instant.
    position  long an up-revision, short a down-revision; H = 21 sessions;
              an event whose hold is incomplete at the read is not scored.
    CI        cluster-robust t-interval, day clusters, CR1, t with G-1 df --
              USED with its shortfall declared (~2.6-2.7% false positives at
              R90), NOT adopted: it did not pass the pre-stated rule.

THE GATE. Until the read, no revision event may be joined to a real price
(CLAUDE.md, build-forward rule). `real_data_gate` is the only road to the real
stores: it refuses unless the hypothesis is registered in the queue with its
criteria hash intact AND the 188 run log holds >= the frozen `read_min_days`
collected ET days. "Today >= the R90 date" IS "collected days today >= 90":
the spec defines R90 by the count, so the gate reads the count rather than a
calendar date guessed at registration, which a missed day would make early.

Selftest (gate on the REAL queue + run log, no store read, no price):
    ~/vibe-trading/.venv/bin/python ~/vibe-trading/pit_revision.py --selftest
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home()))
import insider_event_study as ies  # noqa: E402
import pit_consensus as pc  # noqa: E402
from market_clock import to_et  # noqa: E402

SOURCE = "pit_revision"
HOLD = 21
FIRST_DAY = "2026-09-08"               # first collected ET day of the 188
# WIDE rows written before `captured_et` existed carry a naive local `captured`.
# The machine's zone was Etc/GMT-7 for all of them (STORE_CARD 2026-09-27;
# all 27 run records of the 188 checked +0700 the same day). Fixed, never the
# zone at READ time -- after a zone change that would shift every legacy row.
# 188 rows never carry `captured_et`; `stamp_188` joins them to the run log.
LEGACY_TZ = ZoneInfo("Etc/GMT-7")
CI_METHOD = "day_cluster_t"
CI_SHORTFALL = ("cluster-robust t-interval USED with its shortfall declared: "
                "~2.6-2.7% false positives at R90 against a nominal 2.5%; not "
                "adopted (spec, 2026-09-25)")


class NotReadable(PermissionError):
    """The real PIT stores are closed to this caller (see `real_data_gate`)."""


# ── timing ──────────────────────────────────────────────────────────────────
def capture_instant(row: dict) -> datetime:
    """The aware instant a row was captured: `captured_et` when present, else
    the naive `captured` read as LEGACY_TZ."""
    if row.get("captured_et"):
        return datetime.fromisoformat(row["captured_et"])
    t = datetime.fromisoformat(row["captured"])
    return t if t.tzinfo else t.replace(tzinfo=LEGACY_TZ)


def _decision(instant: datetime, sessions: pd.DatetimeIndex):
    """First session open strictly after `instant` (ies compares ET wall clock)."""
    return ies.to_decision_date(pd.Timestamp(to_et(instant).replace(tzinfo=None)),
                                sessions)


# ── events ──────────────────────────────────────────────────────────────────
def build_events(rows_by_name: dict[str, list[dict]], sessions: pd.DatetimeIndex,
                 collected_days: set[str] | None = None):
    """Revision events, one per name per decision open.

    Returns (events, signs, info): `events` are ies.TradeableEvent, `signs`
    +1/-1 aligned with them, `info` counts baselines, far-period-only changes
    and gap-dated events (reported, never excluded: a gap dates an event LATE,
    which is lookahead-safe)."""
    events, signs = [], []
    info = {"baselines": 0, "far_only": 0, "gap_dated": 0, "no_session": 0}
    for name in sorted(rows_by_name):
        seen: dict[str, float] = {}
        by_instant: dict[datetime, list[dict]] = {}
        for r in rows_by_name[name]:
            by_instant.setdefault(capture_instant(r), []).append(r)
        last = None      # (decision_date, period, eps before it, appended, gap)
        for instant in sorted(by_instant):
            et_day = to_et(instant).date().isoformat()
            before = dict(seen)
            changed = set()
            for r in by_instant[instant]:
                per, eps = r["period"], float(r["eps_estimated"])
                if per not in seen:
                    info["baselines"] += 1
                elif eps != seen[per]:
                    changed.add(per)
                seen[per] = eps
            live = [p for p in seen if p >= et_day]
            if not changed:
                continue
            nearest = min(live) if live else None
            if nearest not in changed:
                info["far_only"] += 1
                continue
            dd = _decision(instant, sessions)
            if dd is None:
                info["no_session"] += 1
                continue
            if last is not None and last[0] == dd and last[1] == nearest:
                # A second capture before the SAME open (a weekend pair): one
                # trade, signed by the net revision since before the first.
                base, gap = last[2], last[4]
                if last[3]:
                    events.pop(), signs.pop()
                    info["gap_dated"] -= gap
            else:
                base = before[nearest]
                prev_day = (pd.Timestamp(et_day) - pd.Timedelta(days=1)).date().isoformat()
                gap = int(collected_days is not None and prev_day not in collected_days)
            net = np.sign(seen[nearest] - base)
            last = (dd, nearest, base, net != 0, gap)
            if net == 0:
                continue               # revised and reverted before the open
            info["gap_dated"] += gap
            events.append(ies.TradeableEvent(name, dd, f"{name}@{dd.date()}"))
            signs.append(int(net))
    return events, signs, info


def signed_cars(events, signs, prices, uni_ret, *, hold=HOLD):
    """Net signed CARs over COMPLETE holds only.

    `ies.event_cars` clips a hold at the end of the price series without
    saying so; an event whose H sessions have not elapsed is dropped here
    (spec truncation rule), never scored on a partial hold. Cost is charged on
    both sides: signed = sign * (car + 2*COST) - 2*COST."""
    keep, ks = [], []
    for e, s in zip(events, signs):
        idx = prices[e.ticker].index
        if e.decision_date in idx and idx.get_loc(e.decision_date) + hold <= len(idx) - 1:
            keep.append(e), ks.append(s)
    cars = ies.event_cars(keep, prices, uni_ret, hold=hold)
    if len(cars):
        sg = np.array(ks, dtype=float)
        cars["sign"] = sg
        cars["car"] = sg * (cars["car"] + 2 * ies.COST) - 2 * ies.COST
    return cars, keep, len(events) - len(keep)


# ── the CI the grade reads ──────────────────────────────────────────────────
def day_t(cars: pd.DataFrame):
    """Cluster-robust mean and SE, clusters = decision days, CR1 scaling:
    V = G/(G-1) * sum_g (sum_{i in g} (car_i - mu))^2 / N^2."""
    mu = float(cars["car"].mean())
    r = (cars["car"] - mu).groupby(cars["decision_date"]).sum().to_numpy()
    g, n = len(r), len(cars)
    return mu, float(np.sqrt(g / (g - 1) * (r ** 2).sum() / n ** 2)), g


def day_t_interval(cars: pd.DataFrame) -> dict:
    """Two-sided 95% cluster-robust t-interval (t with G-1 df), in the shape
    validation.bootstrap carries. Fewer than 2 day clusters -> no interval."""
    from scipy.stats import t
    if cars["decision_date"].nunique() < 2:
        return {"ci_lower": None, "ci_upper": None, "ci_method": CI_METHOD,
                "ci_shortfall": CI_SHORTFALL, "n_clusters": int(cars["decision_date"].nunique())}
    mu, se, g = day_t(cars)
    half = float(t.ppf(0.975, g - 1)) * se
    return {"ci_lower": round(mu - half, 4), "ci_upper": round(mu + half, 4),
            "ci_method": CI_METHOD, "ci_shortfall": CI_SHORTFALL, "n_clusters": g}


# ── the gate ────────────────────────────────────────────────────────────────
def collected_days(runlog: Path = pc.RUNLOG, since: str = FIRST_DAY) -> set[str]:
    """ET days the 188 captured in full, started and finished in the window
    (`pit_consensus.counted_days`, the one definition)."""
    return pc.counted_days(runlog, since)


def read_day(runlog: Path = pc.RUNLOG, need: int = 90) -> str | None:
    """The read day: the ET day on which the collected count first reached
    `need` (the spec defines R90/R180 as DAYS). None until it has. Fixing the
    read to this day, not to whenever the run starts, makes the graded set
    independent of the run date: a read run a week late scores the same
    events as one run on time."""
    days = sorted(collected_days(runlog))
    return days[need - 1] if len(days) >= need else None


def real_data_gate(hid: str, *, queue: Path | None = None,
                   runlog: Path = pc.RUNLOG) -> dict:
    """The registered, hash-intact hypothesis, or NotReadable. Reads only the
    queue and the 188 run log -- never a store row, never a price."""
    import yaml
    import gates
    qpath = Path(queue or gates.QUEUE)
    q = yaml.safe_load(qpath.read_text()) if qpath.exists() else []
    h = next((x for x in (q or []) if x.get("id") == hid), None)
    if h is None:
        raise NotReadable(f"{hid}: not registered in {qpath} -- no revision event "
                          f"is joined to a real price before registration")
    spec = h.get("spec") or {}
    if spec.get("source") != SOURCE:
        raise NotReadable(f"{hid}: spec.source is {spec.get('source')!r}, not {SOURCE!r}")
    if not h.get("criteria_hash") or h["criteria_hash"] != gates._criteria_hash(h):
        raise NotReadable(f"{hid}: criteria hash missing or changed since registration "
                          f"-- the frozen record is not the one being read")
    need = spec.get("read_min_days")
    if not isinstance(need, int) or need < 1:
        raise NotReadable(f"{hid}: spec.read_min_days must be a frozen positive int, got {need!r}")
    have = len(collected_days(runlog))
    if have < need:
        raise NotReadable(f"{hid}: {have} collected ET days < the frozen {need} -- "
                          f"the read is not due")
    return h


def _read_store(store: Path, names: set[str]) -> dict[str, list[dict]]:
    out = {}
    for n in sorted(names):
        p = Path(store) / f"{n}.jsonl"
        if p.exists():
            out[n] = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return out


def stamp_188(rows_by_name: dict[str, list[dict]], runlog: Path = pc.RUNLOG):
    """Give each 188 row its run's `et_captured` as `captured_et`.

    The 188 path never wrote `captured_et`: every row carries only the run's
    naive local `captured`, and LEGACY_TZ read the ones from 10-06 on (+0800,
    then +0900 Etc/GMT-9) 1-2h late. Harmless east of +0700 (same ET day,
    pre-open), wrong west of it: in the UK every 00:00-04:00 ET capture would
    land on the PREVIOUS ET day (found 2026-10-10). The run record holds the
    exact instant for the same `captured` string, so join on it. Runs older
    than `et_captured` (08-25..08-28, UTC+7) keep LEGACY_TZ; a row with no
    run record at all refuses -- its zone is unknowable."""
    ets = {}
    for line in Path(runlog).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            ets.setdefault(r.get("captured"), r.get("et_captured"))
    for name, rows in rows_by_name.items():
        for r in rows:
            if r.get("captured_et"):
                continue
            if r["captured"] not in ets:
                raise ValueError(f"{name}: 188 row captured {r['captured']} has no run "
                                 f"record in {runlog} -- its zone cannot be proven")
            if ets[r["captured"]]:
                r["captured_et"] = ets[r["captured"]]
    return rows_by_name


def load_real_rows(hid: str, **gate_kw):
    """Gate FIRST, then the stores: the 188's rows for the spec's names, and
    the WIDE store's. Returns (h, rows_188, rows_wide)."""
    h = real_data_gate(hid, **gate_kw)
    names = set(ies.strip_market_suffix(h["spec"]["codes"]).values())
    return (h, stamp_188(_read_store(pc.FORWARD, names), gate_kw.get("runlog", pc.RUNLOG)),
            _read_store(pc.WIDE_FORWARD, names))


# ── the run ─────────────────────────────────────────────────────────────────
def grade_run(h: dict, out_dir: str, *, price_loader=None, **gate_kw) -> dict:
    """The research runner's event_study dispatch for `spec.source: pit_revision`.
    Re-reads the hypothesis from the queue through the gate (the frozen record,
    not the dict handed in), then writes the shared event-study run_dir.

    The read is fixed to `read_day`: store rows captured after it are ignored,
    and prices end at the last session strictly BEFORE it (no partial intraday
    bar), so every scored hold completed before the read day."""
    h, r188, rwide = load_real_rows(h["id"], **gate_kw)
    spec = h["spec"]
    hold = int(spec.get("hold", HOLD))
    codes = spec["codes"]
    bare = ies.strip_market_suffix(codes)
    end = read_day(gate_kw.get("runlog", pc.RUNLOG), spec["read_min_days"])
    cut = pd.Timestamp(end)
    r188, rwide = ({k: [r for r in v if to_et(capture_instant(r)).date().isoformat() <= end]
                    for k, v in rows.items()} for rows in (r188, rwide))
    start = (pd.Timestamp(FIRST_DAY) - pd.Timedelta(days=10)).date().isoformat()
    prices, price_gap = ies.load_prices_complete(sorted(set(bare.values())), start, end,
                                                 loader=price_loader)
    prices = {t: df[df.index < cut] for t, df in prices.items()}   # yfinance end is
    prices = {t: df for t, df in prices.items() if len(df)}        # exclusive; a fixture's is not
    if not prices:
        raise RuntimeError("no priceable codes in the universe")
    sessions = max((df.index for df in prices.values()), key=len)
    wide_days = {json.loads(x)["et_day"] for x in
                 (pc.WIDE_RUNLOG.read_text().splitlines() if pc.WIDE_RUNLOG.exists() else [])
                 if x.strip()}
    e1, s1, i1 = build_events({k: v for k, v in r188.items() if k in prices}, sessions,
                              collected_days(gate_kw.get("runlog", pc.RUNLOG)))
    e2, s2, i2 = build_events({k: v for k, v in rwide.items() if k in prices}, sessions,
                              wide_days)
    uni = ies.universe_return(prices, list(prices))
    cars, kept, n_incomplete = signed_cars(e1 + e2, s1 + s2, prices, uni, hold=hold)
    out = Path(out_dir)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    n_ev = len(e1) + len(e2)
    return ies._write_event_run(
        codes, bare, prices, kept, cars, out, start=start, end=end, hold=hold,
        gc_tol=ies.GC_TOL, engine=SOURCE, label="event-study/pit-revision",
        data_sources={"estimates": "FMP /stable/earnings, forward-collected (PIT)",
                      "prices": "yfinance (auto_adjust: total-return caliber)"},
        provenance={"price_path": price_path_versions(),
                    "store_188": {"names": len(r188), **i1},
                    "store_wide": {"names": len(rwide), **i2},
                    "events_built": n_ev, "incomplete_hold_dropped": n_incomplete,
                    "gap_dated_share": round((i1["gap_dated"] + i2["gap_dated"]) / n_ev, 4)
                    if n_ev else None,
                    "collected_days": len(collected_days(gate_kw.get("runlog", pc.RUNLOG)))},
        ci=day_t_interval(cars) if len(cars) else None, price_gap=price_gap)


PRICE_PATH_PKGS = ("yfinance", "pandas", "numpy", "scipy")


def price_path_versions() -> dict:
    """Installed versions on test #27's price path, for the run card.

    DIAGNOSTIC, never a gate: a read refused on R-day is the worst false FAIL
    this study could have. test #27 prices straight from yfinance, not the engine,
    so the card's `engine_version` says nothing about them (2026-09-29). The
    guard that FAILs on drift is the suite's, against constraints_h027.txt.
    """
    from importlib.metadata import version
    out = {}
    for p in PRICE_PATH_PKGS:
        try:
            out[p] = version(p)
        except Exception:                   # noqa: BLE001 — unreadable is reported as None
            out[p] = None
    return out


def selftest() -> int:
    """The gate against the REAL queue and run log: it must refuse today. The
    stores are pointed at a path that cannot exist, so a gate that let the
    call through would fail loudly instead of reading data."""
    pc.FORWARD = pc.WIDE_FORWARD = Path("/nonexistent/pit-store-must-not-be-read")
    try:
        load_real_rows("H-PIT-SELFTEST")
    except NotReadable as exc:
        print(f"gate refuses (expected): {exc}")
    else:
        print("FAIL: the gate let an unregistered id through")
        return 1
    print(f"collected ET days (188, strict): {len(collected_days())}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
