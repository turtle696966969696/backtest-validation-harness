#!/usr/bin/env python3
"""Can a PIT estimate-revision event study see anything at the 90/180-day reads?
Answered before the spec is registered, and before breadth is widened (2026-09-25).

SHAPE ONLY. The forward store is read for WHEN revisions happen, to WHOM, and
in which direction -- never a price. Abnormal returns are synthetic:

    car = effect + sign * (shared_day_shock + idio) - 2*COST
    (the stock drifts sign*effect; long-up/short-down earns +effect)

and each draw is graded by the SAME stat layer the real run will use
(insider_event_study.car_summary / walk_forward_folds / leave_one_out_by_name),
so "detected" here means what it will mean on gate day: bootstrap CI > 0, >=3
chronological folds with consistency >= 0.6, and leave-one-name-out survival.

Truncation is the test #15 -> test #20 rule: an event is scored only if its full
hold ends on or before the read date. At the 90-day read with a 63-session
hold that is almost nothing, which is why the horizon is a spec decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import insider_event_study as ies  # noqa: E402
from pit_consensus import FORWARD, RUNLOG  # noqa: E402

FIRST_DAY = "2026-09-08"            # first collected ET day (CLAUDE.md)


def load_days(store=FORWARD, runlog=RUNLOG, since=FIRST_DAY) -> list[list[tuple[str, int]]]:
    """One list per collected ET day: (ticker, +1 up / -1 down) name-day events,
    nearest revised period only. No price, no magnitude beyond the sign."""
    cap2et = {r["captured"]: r.get("et_day") for r in map(json.loads, open(runlog))
              if r.get("status") == "collected"}
    days = defaultdict(dict)
    for f in Path(store).glob("*.jsonl"):
        seen = {}
        for r in map(json.loads, open(f)):
            d, p = cap2et.get(r["captured"]), r["period"]
            if p in seen and d and d >= since and r["eps_estimated"] != seen[p]:
                cur = days[d].get(r["symbol"])
                if cur is None or p < cur[0]:        # nearest period wins
                    days[d][r["symbol"]] = (p, 1 if r["eps_estimated"] > seen[p] else -1)
            seen[p] = r["eps_estimated"]
    collected = sorted({d for d in cap2et.values() if d and d >= since})
    return [[(t, s) for t, (_, s) in days.get(d, {}).items()] for d in collected]


def simulate(days, *, n_days, hold, effect, breadth=1.0, us_only=True,
             sigma_d=0.018, rho=0.10, rng):
    """One synthetic event-study draw at the read after `n_days` collected days.
    ponytail: observed days are resampled i.i.d. -- the Q3 season will make
    density lumpier than this; clustering is modelled only via `rho`."""
    start = pd.Timestamp(FIRST_DAY)
    cal = pd.date_range(start, periods=n_days, freq="D")
    sess = pd.bdate_range(start, cal[-1] + pd.Timedelta(days=1))
    read = len(sess) - 1
    sh = sigma_d * np.sqrt(hold)
    rows = []
    for c in cal:
        i0 = int(sess.searchsorted(c + pd.Timedelta(days=1)))  # next session open
        if i0 + hold > read:
            continue                                   # truncated: not scored
        shock = rng.normal(0, np.sqrt(rho) * sh)
        for t, s in days[rng.integers(len(days))]:
            if us_only and t.endswith(".L"):
                continue
            reps = int(breadth) + (rng.random() < breadth % 1)
            for k in range(reps):
                idio = rng.normal(0, np.sqrt(1 - rho) * sh)
                # stock drifts s*effect; the signed position (long up, short
                # down) earns +effect and carries s*(noise)
                rows.append({"ticker": f"{t}#{k}", "decision_date": sess[i0],
                             "car": effect + s * (shock + idio) - 2 * ies.COST})
    return pd.DataFrame(rows, columns=["ticker", "decision_date", "car"])


def day_ci_lower(cars, n_boot=200, seed=42) -> float:
    """2.5th percentile of the mean CAR, resampling whole DECISION DAYS with
    replacement (all of a day's events travel together), so a shock shared by
    one day's events is not counted as independent evidence. The event-level
    `car_summary` bootstrap treats them as independent.
    ponytail: day blocks only -- overlapping holds also correlate ADJACENT
    days in real data, which this sim does not model; a moving block of ~H
    sessions is the upgrade if real residuals show it."""
    g = cars.groupby("decision_date")["car"].agg(["sum", "count"])
    sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    return float(np.percentile(sums[idx].sum(1) / cnts[idx].sum(1), 2.5))


from pit_revision import day_t as _day_t  # noqa: E402  (one implementation; moved 2026-09-27)


def day_t_lower(cars) -> float:
    """Lower end of a two-sided 95% cluster-robust t-interval, t with G-1 df:
    analytic, so no resampling noise; the few-cluster correction is the df."""
    from scipy.stats import t
    mu, se, g = _day_t(cars)
    return mu - float(t.ppf(0.975, g - 1)) * se


def detected(cars, n_boot=200, cluster="event") -> bool:
    if len(cars) < 5:
        return False
    lo = (day_ci_lower(cars, n_boot) if cluster == "day"
          else ies.car_summary(cars, n_boot=n_boot)["ci_lower"])
    wf = ies.walk_forward_folds(cars)
    loo = ies.leave_one_out_by_name(cars)
    return (lo > 0 and wf["n_windows"] >= 3
            and wf["consistency_rate"] >= 0.6 and bool(loo["survives"]))


def power(days, n_sims, cluster="event", **kw) -> tuple[float, int]:
    rng = np.random.default_rng(kw.pop("seed", 7))
    hits, n = 0, 0
    for _ in range(n_sims):
        cars = simulate(days, rng=rng, **kw)
        n += len(cars)
        hits += detected(cars, cluster=cluster)
    return hits / n_sims, n // max(n_sims, 1)


def selftest() -> int:
    rng = np.random.default_rng(0)
    toy = [[("AAA", 1), ("BBB", -1), ("CCC.L", 1)], [("DDD", -1)]]
    c = simulate(toy, n_days=40, hold=21, effect=0.0, rng=rng)
    last = pd.bdate_range(FIRST_DAY, pd.Timestamp(FIRST_DAY) + pd.Timedelta(days=40))
    assert not c.empty and (c["decision_date"] <= last[-1 - 21]).all(), "truncation"
    assert not c["ticker"].str.contains(r"\.L#").any(), "us_only filter"
    assert simulate(toy, n_days=20, hold=63, effect=0.0, rng=rng).empty, "63d hold at 20d"
    # the control that must differ: null ~never detects, a huge effect ~always does
    p0, _ = power(toy, 30, n_days=120, hold=5, effect=0.0, breadth=20)
    p1, _ = power(toy, 30, n_days=120, hold=5, effect=0.05, breadth=20)
    assert p0 <= 0.1 and p1 >= 0.9, (p0, p1)
    # must differ: under strong day clustering at net-zero effect, the day-block
    # CI must fire LESS often than the event-level one (else it isn't wired)
    kw = dict(n_days=120, hold=5, effect=2 * ies.COST, breadth=20, rho=0.9)
    fe, _ = power(toy, 60, cluster="event", **kw)
    fd, _ = power(toy, 60, cluster="day", **kw)
    assert fd < fe, ("day-block FP not below event-level FP", fd, fe)
    # must differ: the later-half rule rejects a one-period shape more often
    # than a persistent one of the same total size (else the shape builder or
    # the rule is not wired)
    r1 = r2 = 0
    rg = np.random.default_rng(5)
    for _ in range(40):
        c = simulate(toy, n_days=120, hold=5, effect=2 * ies.COST, breadth=20, rng=rg)
        sh = 4 * c["car"].std() / np.sqrt(len(c))
        r1 += gd_verdicts(shape(c, "one_period", sh))["R2 later-half CI"]
        r2 += gd_verdicts(shape(c, "persistent", sh))["R2 later-half CI"]
    assert r1 > r2 + 10, ("later-half rule does not separate the shapes", r1, r2)
    # t-interval, known answer: every event its own day -> SE = sample sd / sqrt(N)
    kn = pd.DataFrame({"ticker": list("abcdefgh"), "decision_date": pd.bdate_range("2026-01-01", periods=8),
                       "car": [0.3, -0.1, 0.2, 0.5, -0.4, 0.1, 0.0, 0.6]})
    _, se_k, g_k = _day_t(kn)
    assert g_k == 8 and abs(se_k - kn["car"].std(ddof=1) / np.sqrt(8)) < 1e-12, ("CR1 known answer", se_k)
    # must differ: under strong day clustering the cluster interval is WIDER
    # than the naive i.i.d. t-interval on the same draw
    from scipy.stats import t as _t
    cl = simulate(toy, n_days=120, hold=5, effect=0.0, breadth=20, rho=0.9,
                  rng=np.random.default_rng(3))
    mu_c = cl["car"].mean()
    naive = float(_t.ppf(0.975, len(cl) - 1)) * cl["car"].std(ddof=1) / np.sqrt(len(cl))
    assert mu_c - day_t_lower(cl) > 1.5 * naive, ("clustered t not wider than naive", mu_c - day_t_lower(cl), naive)
    print(f"selftest ok (null {p0:.2f}, huge effect {p1:.2f}; "
          f"rho=0.9 null FP event {fe:.2f} vs day {fd:.2f})")
    return 0


def wilson(k, n, z=1.96):
    """95% binomial CI for k hits in n draws."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def null_fp(days, sims, n_boot=1000) -> int:
    """False-positive rate at a net-zero effect, R90/H21/1x: CI-only (the ~2.5%
    one-sided bar) and full criteria (folds + leave-one-name-out can only lower
    it), event-level vs day-block, each with a Wilson 95% CI."""
    print(f"null draws: R90, H=21, 1x, net effect 0; {sims} sims, n_boot {n_boot}\n")
    print(f"{'rho':>4} {'bootstrap':>9}  {'CI-only FP [95% CI]':>24}  {'full-criteria FP [95% CI]':>26}")
    for rho in (0.0, 0.1, 0.9):
        rng = np.random.default_rng(11)
        hit = {k: 0 for k in ("event", "day", "event_full", "day_full")}
        for _ in range(sims):
            cars = simulate(days, n_days=90, hold=21, effect=2 * ies.COST, rho=rho, rng=rng)
            wf, loo = ies.walk_forward_folds(cars), ies.leave_one_out_by_name(cars)
            rest = wf["n_windows"] >= 3 and wf["consistency_rate"] >= 0.6 and bool(loo["survives"])
            lo = {"event": ies.car_summary(cars, n_boot=n_boot)["ci_lower"],
                  "day": day_ci_lower(cars, n_boot)}
            for k in ("event", "day"):
                hit[k] += lo[k] > 0
                hit[k + "_full"] += lo[k] > 0 and rest
        for k in ("event", "day"):
            a, b = hit[k], hit[k + "_full"]
            ca, cb = wilson(a, sims), wilson(b, sims)
            print(f"{rho:>4.1f} {k:>9}  {a / sims:>6.1%} [{ca[0]:.1%}, {ca[1]:.1%}]"
                  f"     {b / sims:>6.1%} [{cb[0]:.1%}, {cb[1]:.1%}]")
    print("\nbar: 2.5% (one-sided 95%). Rule (stated before the run, 2026-09-25): adopt day-block "
          "only if its CI-only FP interval contains 2.5% at rho=0.1 AND rho=0.9.")
    return 0


def plant(days, sims, shift_se=3.0) -> int:
    """Do the fold (G-D) and leave-one-name-out (criterion 5) checks bite the
    shapes they exist for? The null draws in --null-fp contain neither shape,
    so zero rejections there says nothing about power. Two plants, each a mean
    shift of `shift_se` event-level SEs on top of a net-zero null:
      concentration   -- the whole shift carried by ONE name (the lucky ride)
      non-persistence -- the whole shift in the chronologically first 20% of
                         events (an effect that stopped)
    Reported: P(day-block CI > 0), and among those, how often each check
    rejects -- its own shape and the other's."""
    print(f"plants on R90/H21/1x null (rho 0.1), shift {shift_se} event-SE; {sims} sims\n")
    print(f"{'plant':>16} {'CI>0':>6}  {'LOO rejects | CI>0':>26}  {'folds reject | CI>0':>26}")
    for kind in ("concentration", "non-persistence"):
        rng = np.random.default_rng(23)
        n_ci = loo_rej = fold_rej = 0
        for _ in range(sims):
            c = simulate(days, n_days=90, hold=21, effect=2 * ies.COST, rho=0.1, rng=rng)
            shift = shift_se * c["car"].std() / np.sqrt(len(c))
            if kind == "concentration":
                top = c["ticker"].value_counts().index[0]
                m = c["ticker"] == top
            else:
                m = c["decision_date"] <= c["decision_date"].quantile(0.2)
            c.loc[m, "car"] += shift * len(c) / m.sum()
            if day_ci_lower(c) <= 0:
                continue
            n_ci += 1
            loo_rej += not ies.leave_one_out_by_name(c)["survives"]
            wf = ies.walk_forward_folds(c)
            fold_rej += not (wf["n_windows"] >= 3 and wf["consistency_rate"] >= 0.6)
        fmt = lambda k: (f"{k / n_ci:6.1%} [{wilson(k, n_ci)[0]:.1%}, {wilson(k, n_ci)[1]:.1%}]"
                         if n_ci else "   n/a")
        print(f"{kind:>16} {n_ci / sims:6.1%}  {fmt(loo_rej):>26}  {fmt(fold_rej):>26}")
    print("\nEach check should reject its OWN plant; a check that rejects neither is dead at this breadth.")
    return 0


def shape(c, kind, shift):
    """Add a total mean shift of `shift` to net-zero CARs in a given TIME shape:
    one_period -- all of it in the chronologically first 20% of events
    persistent -- spread evenly over every event
    decaying   -- linear in time, 2x at the start to 0 at the end (mean 1x)"""
    c = c.copy()
    if kind == "one_period":
        m = c["decision_date"] <= c["decision_date"].quantile(0.2)
        c.loc[m, "car"] += shift * len(c) / m.sum()
    elif kind == "persistent":
        c["car"] += shift
    else:
        r = c["decision_date"].rank(method="average", pct=True).to_numpy()
        c["car"] += shift * 2 * (1 - r) * len(c) / (2 * (1 - r)).sum()
    return c


def gd_verdicts(c) -> dict:
    """True = the rule REJECTS (says: not persistent). Applied only after the
    day-block CI on all events has cleared."""
    wf = ies.walk_forward_folds(c)
    means = np.array([w["return"] for w in wf["windows"]])
    later = c.sort_values("decision_date").iloc[len(c) // 2:]
    x = np.arange(len(means)); xc = x - x.mean()
    slope = (xc * means).sum() / (xc ** 2).sum()
    resid = means - means.mean() - slope * xc
    se = np.sqrt((resid ** 2).sum() / max(len(means) - 2, 1) / (xc ** 2).sum())
    return {"R0 >=3/5": not (wf["n_windows"] >= 3 and wf["consistency_rate"] >= 0.6),
            "R1 >=4/5": not (wf["n_windows"] >= 3 and wf["consistency_rate"] >= 0.8),
            "R2 later-half CI": day_ci_lower(later) <= 0,
            "R3 fold trend": bool(se > 0 and slope / se < -1.645)}


def gd_rules(days, sims, shift_se=3.0) -> int:
    """Candidate G-D rules for event studies, sized before any is proposed.
    Recommendation rule (stated 2026-09-25, before the run): the rule with the
    highest one_period rejection whose persistent rejection is <= 10%; if none,
    keep R0 and declare the one-period blindness in the spec."""
    print(f"G-D rules: R90/H21/1x, rho 0.1, total shift {shift_se} event-SE; {sims} draws per shape;"
          f" rates are among draws whose day-block CI clears\n")
    rules = list(gd_verdicts(pd.DataFrame({"ticker": ["a"] * 8, "decision_date": pd.bdate_range(
        "2026-01-01", periods=8), "car": np.linspace(-1, 1, 8)})).keys())
    table = {}
    for kind in ("one_period", "persistent", "decaying"):
        rng = np.random.default_rng(31)
        n = 0; rej = {r: 0 for r in rules}
        for _ in range(sims):
            c = simulate(days, n_days=90, hold=21, effect=2 * ies.COST, rho=0.1, rng=rng)
            c = shape(c, kind, shift_se * c["car"].std() / np.sqrt(len(c)))
            if day_ci_lower(c) <= 0:
                continue
            n += 1
            for r, v in gd_verdicts(c).items():
                rej[r] += v
        table[kind] = (n, rej)
    print(f"{'rule':>18}  " + "  ".join(f"{k + ' (n=' + str(table[k][0]) + ')':>26}" for k in table))
    for r in rules:
        cells = []
        for k in table:
            n, rej = table[k]
            lo, hi = wilson(rej[r], n) if n else (0, 0)
            cells.append(f"{rej[r] / n if n else 0:6.1%} [{lo:.1%}, {hi:.1%}]")
        print(f"{r:>18}  " + "  ".join(f"{c:>26}" for c in cells))
    ok = [r for r in rules if table["persistent"][0] and
          table["persistent"][1][r] / table["persistent"][0] <= 0.10]
    best = max(ok, key=lambda r: table["one_period"][1][r]) if ok else None
    print(f"\nrule (stated before the run): max one_period rejection s.t. persistent rejection <= 10%"
          f"\n  eligible: {ok}\n  -> {best or 'NONE: keep R0 and declare the one-period blindness'}")
    return 0


def null_fp_t(days, sims, n_boot=1000, power_sims=500) -> int:
    """The cluster-robust t-interval held to the SAME test as the day-block
    bootstrap (rule stated 2026-09-25, before the run): adopt only if its
    CI-only FP Wilson interval contains 2.5% at rho=0.1 AND rho=0.9. Same
    scenario and seeds as --null-fp, so the event/day columns must reproduce
    that run (a control). Full-criteria FP uses folds at 0.8."""
    print(f"null draws: R90, H=21, 1x, net effect 0; {sims} sims, n_boot {n_boot} (seed 11 per rho)\n")
    print(f"{'rho':>4} {'interval':>9}  {'CI-only FP [95% CI]':>24}  {'full criteria, folds 0.8':>26}")
    verdict = {}
    for rho in (0.0, 0.1, 0.9):
        rng = np.random.default_rng(11)
        hit = {k: 0 for k in ("event", "day", "t", "event_full", "day_full", "t_full")}
        for _ in range(sims):
            cars = simulate(days, n_days=90, hold=21, effect=2 * ies.COST, rho=rho, rng=rng)
            wf, loo = ies.walk_forward_folds(cars), ies.leave_one_out_by_name(cars)
            rest = wf["n_windows"] >= 3 and wf["consistency_rate"] >= 0.8 and bool(loo["survives"])
            lo = {"event": ies.car_summary(cars, n_boot=n_boot)["ci_lower"],
                  "day": day_ci_lower(cars, n_boot), "t": day_t_lower(cars)}
            for k in ("event", "day", "t"):
                hit[k] += lo[k] > 0
                hit[k + "_full"] += lo[k] > 0 and rest
        for k in ("event", "day", "t"):
            a, b = hit[k], hit[k + "_full"]
            ca, cb = wilson(a, sims), wilson(b, sims)
            if k == "t":
                verdict[rho] = ca[0] <= 0.025 <= ca[1]
            print(f"{rho:>4.1f} {k:>9}  {a / sims:>6.1%} [{ca[0]:.1%}, {ca[1]:.1%}]"
                  f"     {b / sims:>6.1%} [{cb[0]:.1%}, {cb[1]:.1%}]")
    adopt = verdict[0.1] and verdict[0.9]
    print("\nRULE (stated before the run): adopt the t-interval only if its CI-only FP interval "
          "contains 2.5% at rho=0.1 AND rho=0.9.")
    print(f"  rho=0.1 contains 2.5%: {verdict[0.1]}   rho=0.9 contains 2.5%: {verdict[0.9]}"
          f"   ->  {'MEETS the rule' if adopt else 'does NOT meet the rule'}")
    print(f"\nINFORMATION ONLY (not part of the rule): CI-only detection, {power_sims} draws, rho 0.1")
    for eff in (0.0025, 0.005):
        rng = np.random.default_rng(13)
        dd = tt = 0
        for _ in range(power_sims):
            c = simulate(days, n_days=90, hold=21, effect=eff + 2 * ies.COST, rho=0.1, rng=rng)
            dd += day_ci_lower(c, n_boot) > 0
            tt += day_t_lower(c) > 0
        print(f"  net {eff:.2%}: day-block {dd / power_sims:.1%}   t-interval {tt / power_sims:.1%}")
    return 0


def fp_sharp(days, sims, seed=20260925, n_boot=1000) -> int:
    """The sharpened run pre-stated before it ran (2026-09-25): CI-only
    null FP of the day-block bootstrap and the cluster t-interval on the SAME
    fresh draws, n large enough that the Wilson half-width (~0.24pp at 3%) is
    under half the gap to 2.5%. Rule unchanged: adopt only if the interval
    contains 2.5% at rho=0.1 AND rho=0.9."""
    print(f"null draws: R90, H=21, 1x, net 0; {sims} per rho, fresh seed {seed}, n_boot {n_boot}\n")
    print(f"{'rho':>4} {'interval':>9}  {'CI-only FP [95% CI]':>24}  {'half-width':>10}  contains 2.5%")
    res = {}
    for rho in (0.1, 0.9, 0.0):
        rng = np.random.default_rng(seed)
        hit = {"day": 0, "t": 0}
        for _ in range(sims):
            cars = simulate(days, n_days=90, hold=21, effect=2 * ies.COST, rho=rho, rng=rng)
            hit["day"] += day_ci_lower(cars, n_boot) > 0
            hit["t"] += day_t_lower(cars) > 0
        for k in ("day", "t"):
            lo, hi = wilson(hit[k], sims)
            res[(rho, k)] = lo <= 0.025 <= hi
            print(f"{rho:>4.1f} {k:>9}  {hit[k] / sims:>6.2%} [{lo:.2%}, {hi:.2%}]  {(hi - lo) / 2:>9.2%}   {res[(rho, k)]}")
    print("\nRULE (pre-stated): adopt only if the interval contains 2.5% at rho=0.1 AND rho=0.9.")
    for k in ("day", "t"):
        ok = res[(0.1, k)] and res[(0.9, k)]
        print(f"  {k:>4}: {'MEETS the rule' if ok else 'does NOT meet the rule'}")
    return 0


def compare_cluster(days, sims) -> int:
    effects = (0.0, 0.0025, 0.005, 0.01)
    print(f"{'read':>5} {'hold':>4} {'breadth':>7} {'rho':>4} {'bootstrap':>9}  " +
          "  ".join(f"{e:>6.2%}" for e in effects))
    for n_days, breadth, rho, effs in ((90, 1.0, 0.10, effects), (90, 2.7, 0.10, effects),
                                        (180, 1.0, 0.10, effects),
                                        (90, 1.0, 0.0, (0.0,)), (90, 1.0, 0.9, (0.0,))):
        for cl in ("event", "day"):
            cells = [power(days, sims, cluster=cl, n_days=n_days, hold=21,
                           effect=e + 2 * ies.COST, breadth=breadth, rho=rho)[0]
                     for e in effs]
            print(f"{n_days:>5} {21:>4} {breadth:>6.1f}x {rho:>4.1f} {cl:>9}  " +
                  "  ".join(f"{p:>6.0%}" for p in cells))
    print("\ncolumns = NET mean CAR per event; 0.00% = false-positive control (nominal ~2.5%)")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=60)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compare-cluster", action="store_true",
                    help="event-level vs day-block bootstrap on the key rows")
    ap.add_argument("--null-fp", action="store_true",
                    help="false-positive rate at net-zero effect, with binomial CIs")
    ap.add_argument("--plant", action="store_true",
                    help="do folds / leave-one-name-out reject the shapes they guard?")
    ap.add_argument("--gd-rules", action="store_true",
                    help="size candidate G-D fold rules for event studies")
    ap.add_argument("--null-fp-t", action="store_true",
                    help="cluster-robust t-interval vs the same FP rule as the day-block bootstrap")
    ap.add_argument("--fp-sharp", action="store_true",
                    help="pre-stated sharpened FP run: day-block vs t-interval, fresh seed")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    days = load_days()
    if a.compare_cluster:
        return compare_cluster(days, a.sims)
    if a.null_fp:
        return null_fp(days, a.sims)
    if a.plant:
        return plant(days, a.sims)
    if a.gd_rules:
        return gd_rules(days, a.sims)
    if a.null_fp_t:
        return null_fp_t(days, a.sims)
    if a.fp_sharp:
        return fp_sharp(days, a.sims)
    per_day = [len(d) for d in days]
    print(f"store: {len(days)} collected ET days, {sum(per_day)} name-day revision "
          f"events ({np.mean(per_day):.0f}/day), "
          f"{len({t for d in days for t, _ in d})} names; SHAPE ONLY, no prices read")
    print(f"assumed: residual vol 1.8%/day, day-shared share rho=0.10, cost 20bps RT; "
          f"{a.sims} sims/cell\n")
    effects = (0.0, 0.001, 0.0025, 0.005, 0.01)
    print(f"{'read':>5} {'hold':>4} {'breadth':>12} {'n scored':>9}  " +
          "  ".join(f"{e:>6.2%}" for e in effects))
    for n_days, hold, breadth, us, rho in (
            (90, 21, 1.0, True, 0.10), (90, 21, 1.0, True, 0.30), (90, 21, 2.7, True, 0.10),
            (90, 10, 1.0, True, 0.10), (90, 63, 1.0, True, 0.10),
            (180, 21, 1.0, True, 0.10), (180, 63, 1.0, True, 0.10)):
        cells = [power(days, a.sims, n_days=n_days, hold=hold, effect=e + 2 * ies.COST,
                       breadth=breadth, us_only=us, rho=rho) for e in effects]
        tag = f"{breadth:.1f}x" + ("" if us else "+.L") + ("" if rho == 0.10 else f" r{rho:.1f}")
        print(f"{n_days:>5} {hold:>4} {tag:>12} {cells[0][1]:>9}  " +
              "  ".join(f"{p:>6.0%}" for p, _ in cells))
    print("\ncolumns = NET mean CAR per event over the hold; cells = share of draws the "
          "grade calls detected.\nThe 0.00% column is the false-positive control "
          "(net-zero effect; nominal ~2.5%, one-sided).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
