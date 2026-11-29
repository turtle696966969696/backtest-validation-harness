#!/usr/bin/env python3
"""Planted-lookahead test for the test #15 disclosure-anchored PIT shares join.

Gates the hash-freeze: the same test-of-the-test discipline every timing
guarantee in this stack earned its trust from (G-C/G-F canaries). Inject a
shares-outstanding record dated AFTER the disclosure date and prove the join
excludes it — at the lookup level AND end-to-end through build_events' single-
buy >0.1% branch, the actual decision boundary. Deterministic, no network.

    ~/vibe-trading/.venv/bin/python test_pit_shares_lookahead.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import insider_event_study as ies


def _df(records):
    if not records:                       # mirror pit_shares_series' empty frame
        return pd.DataFrame(columns=["filed", "val"])
    return (pd.DataFrame([{"filed": pd.Timestamp(f).normalize(), "val": float(v)}
                          for f, v in records])
            .sort_values("filed").reset_index(drop=True))


def test_join_excludes_future_record():
    disc = pd.Timestamp("2025-03-14")
    clean = _df([("2024-11-01", 1000.0), ("2025-02-10", 1200.0)])
    assert ies.shares_asof_disclosure(clean, disc) == 1200.0            # latest <= disc

    # PLANT: a record filed one day AFTER disclosure, wildly different value
    planted = _df([("2024-11-01", 1000.0), ("2025-02-10", 1200.0),
                   ("2025-03-15", 9_999_999.0)])
    assert ies.shares_asof_disclosure(planted, disc) == 1200.0, \
        "future shares record leaked across the disclosure boundary"

    # boundary: filed == disclosure IS included (on-or-before)
    onday = _df([("2025-02-10", 1200.0), ("2025-03-14", 1500.0)])
    assert ies.shares_asof_disclosure(onday, disc) == 1500.0

    # fail-safe: only a record staler than ~4 quarters -> DECLINE (NaN)
    stale = _df([("2023-01-01", 1000.0)])
    assert np.isnan(ies.shares_asof_disclosure(stale, disc))
    # ...and empty history -> DECLINE
    assert np.isnan(ies.shares_asof_disclosure(
        pd.DataFrame(columns=["filed", "val"]), disc))
    print("  [x] join: future record excluded; boundary on-or-before; "
          "stale/empty decline to NaN")


def test_build_events_end_to_end_plant():
    # one insider, one purchase => the >=2-insider branch cannot fire, so the
    # event exists IFF the single-buy >0.1% branch fires. 2 shares / 1200 =
    # 0.167% > 0.1% => fires on the clean (pre-disclosure) figure.
    sessions = pd.bdate_range("2025-01-01", "2025-07-01")
    acc = pd.Timestamp("2025-03-14 21:00")   # after close Fri -> decision Mon 03-17
    r = ies.RawForm4("0000000000", "TEST", pd.Timestamp("2025-03-05"),
                     acc, "P", 2.0, "OWNER-1")
    clean = _df([("2025-02-10", 1200.0)])
    planted = _df([("2025-02-10", 1200.0), ("2025-03-15", 9_999_999.0)])

    ev_clean = ies.build_events([r], sessions, {"TEST": clean})
    assert len(ev_clean) == 1, "single-buy branch should fire on the clean figure"

    # PLANT the future record: 2 / 9,999,999 = 0.00002% < 0.1% — IF it leaked,
    # the single-buy branch would be suppressed and the event would vanish.
    ev_planted = ies.build_events([r], sessions, {"TEST": planted})
    assert len(ev_planted) == 1, \
        "future shares record leaked into build_events — single-buy flag flipped"

    # negative control: the branch really does depend on shares — a genuinely
    # huge pre-disclosure count (2 / 5e6 < 0.1%) yields NO event.
    big = _df([("2025-02-10", 5_000_000.0)])
    assert len(ies.build_events([r], sessions, {"TEST": big})) == 0

    # fail-safe control: no resolvable shares (empty history) => decline, so the
    # single-buy branch cannot fire and (one insider) no event is produced.
    assert len(ies.build_events([r], sessions, {"TEST": _df([])})) == 0
    print("  [x] build_events: planted future record excluded; branch is "
          "shares-dependent (neg control); unresolvable shares decline")


if __name__ == "__main__":
    test_join_excludes_future_record()
    test_build_events_end_to_end_plant()
    print("PASS — disclosure-date anchoring proven, not just intended")
