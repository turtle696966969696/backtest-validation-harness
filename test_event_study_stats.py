#!/usr/bin/env python3
"""Test-of-the-test for the test #15 event-study stat layer (same discipline as
the G-C/G-F/P-A selftests): plant the bug each check is meant to catch and
assert it fires. Deterministic, no network.

    ~/vibe-trading/.venv/bin/python test_event_study_stats.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home()))
import equity_contract as ec
import insider_event_study as ies


def _cars(rows):
    return pd.DataFrame([{"ticker": t, "decision_date": pd.Timestamp(d), "car": c}
                         for t, d, c in rows])


def test_conservative_drop_largest():
    # a dominant FAVOURABLE event (+0.50) and a large NEGATIVE outlier (-0.30):
    # the old argmax(|car-mean|) would remove whichever is more extreme; the
    # conservative rule must remove the FAVOURABLE one and LOWER the mean.
    cars = _cars([("A", "2024-01-01", 0.50), ("B", "2024-02-01", -0.30),
                  ("C", "2024-03-01", 0.02), ("D", "2024-04-01", 0.01)])
    s = ies.car_summary(cars)
    full = float(cars["car"].mean())
    assert s["drop_largest_event"] < full, \
        "drop-largest must remove the favourable event and lower the mean"
    assert s["drop_largest_name"][0] == "A", "name-level drop must target the top signed name"
    print(f"  [x] conservative drop-largest: full {full:+.3f} -> "
          f"drop-favourable {s['drop_largest_event']:+.3f} (lower, correct)")


def test_walk_forward_chronological():
    rows = [(f"N{i}", f"2024-{i+1:02d}-01", 0.01 * (1 if i % 2 else -1)) for i in range(12)]
    wf = ies.walk_forward_folds(_cars(rows), min_events_per_fold=3, max_folds=5)
    starts = [w["start"] for w in wf["windows"]]
    assert starts == sorted(starts), "folds are not in chronological order"
    assert wf["n_windows"] == 4 and all(w["trades"] >= 1 for w in wf["windows"])
    print(f"  [x] walk-forward folds chronological & non-empty "
          f"(k={wf['n_windows']}, sizes {[w['trades'] for w in wf['windows']]})")


def test_loo_concentration():
    # one name (HOG) carries the whole positive mean; dropping it flips negative
    # => survives must be False (criterion-5 concentration guard fires).
    rows = [("HOG", "2024-01-01", 0.4), ("HOG", "2024-02-01", 0.4),
            ("HOG", "2024-03-01", 0.4), ("X", "2024-04-01", -0.1),
            ("Y", "2024-05-01", -0.1)]
    con = ies.leave_one_out_by_name(_cars(rows))
    assert con["worst_name"] == "HOG" and con["survives"] is False
    print(f"  [x] LOO concentration: dropping {con['worst_name']} -> "
          f"{con['min_mean']:+.3f} (survives={con['survives']})")


def test_gc_same_bar_plant_at_gctol():
    # material +1% overnight gap on the entry day; the same-bar clock credits it,
    # the correct next_bar_open clock does not -> G-C must catch the plant at the
    # engine's own 0.5% tol and stay clean on the correct contract.
    idx = pd.bdate_range("2024-01-01", periods=80)
    close = pd.Series(100.0, index=idx)
    open_ = pd.Series(100.0, index=idx)
    ei = 40
    open_.iloc[ei], close.iloc[ei] = 101.0, 101.5     # 1% gap, then +0.5% intraday
    prices = {"T": pd.DataFrame({"open": open_, "close": close})}
    events = [ies.TradeableEvent("T", idx[ei], "T-0")]
    correct = ies.run_backtest(events, prices, hold=5, buggy_same_bar=False)
    buggy = ies.run_backtest(events, prices, hold=5, buggy_same_bar=True)
    assert not ec.audit_lookahead(correct, tol=ies.GC_TOL), "correct contract false-fired"
    assert ec.audit_lookahead(buggy, tol=ies.GC_TOL), \
        "planted same-bar bug NOT caught at 0.5% tol"
    pw = ec.lookahead_power(correct, tol=ies.GC_TOL)
    assert pw["n_powered"] >= 1, "no G-C detection power on the plant"
    print(f"  [x] G-C @ {ies.GC_TOL:.1%}: same-bar plant caught, correct clean, "
          f"powered {pw['n_powered']}/{pw['n_trades']}")


def test_grade_run_reports_unpriced_codes():
    """The insider path, through its real grade_run with ingest stubbed: a
    code yfinance never prices must appear in run_card.price_gap and in the
    returned ev -- not vanish (2026-09-27; test #21's class, which the per-bar
    path's ingest-gap record, in the runner, never covered here). A code that fails once and
    comes back on the retry is recovered, not reported unpriced. Control: the
    bare loader's output alone hides the drop (a code missing from the dict
    and an all-NaN frame both look like a smaller universe)."""
    import json
    import tempfile
    idx = pd.bdate_range("2024-01-02", periods=120)

    def px(seed):
        r = np.random.default_rng(seed)
        c = 100 * np.cumprod(1 + r.normal(0, 0.01, len(idx)))
        return pd.DataFrame({"open": c, "close": c}, index=idx)
    full = {"AAA": px(1), "BBB": px(2), "CCC": px(3)}
    calls = []

    def flaky(tickers, start, end):             # CCC never; BBB only on the retry
        calls.append(list(tickers))
        out = {t: full[t] for t in tickers if t in full and t != "CCC"}
        if len(calls) == 1:
            out.pop("BBB", None)
        out["CCC"] = pd.DataFrame({"open": np.nan, "close": np.nan}, index=idx)   # all-NaN
        return {t: v for t, v in out.items() if t in tickers}
    saved = {k: getattr(ies, k) for k in ("_sec", "ticker_to_cik", "fetch_form4_purchases",
                                          "pit_shares_series", "load_prices", "build_events")}
    try:
        ies._sec = lambda: None
        ies.ticker_to_cik = lambda t, s, **k: {x: x for x in t}
        ies.fetch_form4_purchases = lambda *a, **k: []
        ies.pit_shares_series = lambda *a, **k: None
        ies.load_prices = flaky
        ies.build_events = lambda raw, sessions, pit: [ies.TradeableEvent("AAA", idx[10], "c1"),
                                                       ies.TradeableEvent("BBB", idx[20], "c2")]
        with tempfile.TemporaryDirectory() as td:
            ev = ies.grade_run(["AAA", "BBB", "CCC"], "2024-01-02", "2024-07-01", td,
                               cache=False, progress=False)
            card = json.loads((Path(td) / "run_card.json").read_text())
    finally:
        for k, v in saved.items():
            setattr(ies, k, v)
    gap = card["price_gap"]
    assert gap == ev["price_gap"], (gap, ev["price_gap"])
    assert gap["unpriced"] == ["CCC"] and gap["retry_recovered"] == ["BBB"] \
        and (gap["codes_declared"], gap["codes_priced"]) == (3, 2), gap
    assert calls[1] == ["BBB", "CCC"], calls                    # the retry asks only for the missing
    # control: the bare loader's first answer carries CCC as a frame and lacks BBB
    # -- nothing in it says one name is empty and one failed
    calls.clear()
    first = flaky(["AAA", "BBB", "CCC"], "", "")
    assert sorted(first) == ["AAA", "CCC"] and first["CCC"].dropna().empty
    print("  [x] insider grade_run: unpriced CCC (all-NaN) reported in run_card.price_gap; "
          "BBB recovered on the one retry; control: the bare loader hides both")


if __name__ == "__main__":
    test_grade_run_reports_unpriced_codes()
    test_conservative_drop_largest()
    test_walk_forward_chronological()
    test_loo_concentration()
    test_gc_same_bar_plant_at_gctol()
    print("PASS — event-study stat layer: planted bugs all caught")
