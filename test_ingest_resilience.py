#!/usr/bin/env python3
"""Plant-verification for the EDGAR ingestion resilience layer (2026-08-24).

A cache and a retry loop that have never been SHOWN to catch the thing they
exist for are not evidence — the same rule every canary in this stack lives
under. test #20's two dead grade attempts produced exactly two
distinct hazards, so both are planted here, against the REAL ingestion path
(`insider_event_study.fetch_form4_purchases`) driven by a fake SEC that speaks
actual submissions JSON and Form 4 XML — not against mocks of the functions
under test.

Four required plants, each with the negative control that proves the check has
power rather than passing vacuously:

  1. mid-fetch connection reset  -> bounded retry RECOVERS
     control: past the budget it fails LOUD (FetchFailed), bounded attempts;
              a non-transient fault is not retried at all.
  2. mid-run kill                -> restart RESUMES FROM CACHE, no re-fetch
     control: the resumed result is identical to an uninterrupted ingest, and
              the already-done names are provably never requested again.
  3. mismatched-window cache hit -> REJECTED
     control: a forged record sitting at the requested path is still rejected,
              because the window is re-verified from inside the record.
  4. staleness-bound violation   -> RE-FETCH triggered (Form 4/A amendments)
     control: inside the bound the same call is served from cache.

Deterministic, no network.

    ~/vibe-trading/.venv/bin/python test_ingest_resilience.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edgar_cache as eca            # noqa: E402
import insider_event_study as ies    # noqa: E402

ies.SEC_DELAY = 0.0                  # the fair-access pause is not under test
FAST = eca.RetryPolicy(attempts=4, base=0.001, cap=0.01, jitter=0.0)
TICKERS = [f"T{i}" for i in range(6)]
CIKS = {t: str(1000 + i).zfill(10) for i, t in enumerate(TICKERS)}
WINDOW_A = ("2022-10-01", "2026-03-27")
# Deliberately OVERLAPPING: window B must also contain the fake's filing, or a
# ticker-only key would look correct here for the wrong reason (an empty window
# fetches no documents whether it hits the cache or not).
WINDOW_B = ("2024-01-01", "2026-01-01")

XML = """<?xml version="1.0"?>
<ownershipDocument>
  <reportingOwner><reportingOwnerId><rptOwnerCik>{owner}</rptOwnerCik></reportingOwnerId></reportingOwner>
  <nonDerivativeTable><nonDerivativeTransaction>
    <transactionDate><value>2025-03-05</value></transactionDate>
    <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
    <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
    <transactionAmounts><transactionShares><value>{shares}</value></transactionShares></transactionAmounts>
  </nonDerivativeTransaction></nonDerivativeTable>
</ownershipDocument>"""


class _Killed(Exception):
    """Stands in for the harness lifetime kill — NOT a retryable network fault."""


class _Resp:
    def __init__(self, text="", payload=None, status=200):
        self.text, self._payload, self.status_code = text, payload, status

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeSEC:
    """Serves one in-window Form 4 purchase per ticker. Faults are planted by
    URL substring: `resets` fails N times then serves, `kill_on` raises the
    non-retryable kill, `forbid` asserts a URL is never requested at all."""

    def __init__(self, *, resets=None, kill_on=None, forbid=(), status_faults=None):
        self.resets = dict(resets or {})
        self.status_faults = dict(status_faults or {})
        self.kill_on = kill_on
        self.forbid = tuple(forbid)
        self.calls: list[str] = []

    def get(self, url, timeout=None):
        for f in self.forbid:
            assert f not in url, f"re-fetched a cached resource: {url}"
        if self.kill_on and self.kill_on in url:
            raise _Killed("background task lifetime limit")
        for frag, n in list(self.status_faults.items()):
            if frag in url and n > 0:            # SEC fair-access throttle / 5xx
                self.status_faults[frag] = n - 1
                self.calls.append(f"HTTP503 {url}")
                return _Resp(status=503)
        for frag, n in list(self.resets.items()):
            if frag in url and n > 0:
                self.resets[frag] = n - 1
                self.calls.append(f"RESET {url}")
                raise requests.ConnectionError(
                    "('Connection aborted.', "
                    "ConnectionResetError(54, 'Connection reset by peer'))")
        self.calls.append(url)
        if "company_tickers.json" in url:
            return _Resp(payload={str(i): {"ticker": t, "cik_str": int(CIKS[t])}
                                  for i, t in enumerate(TICKERS)})
        if "/submissions/CIK" in url:
            cik = url.split("CIK")[1].split(".json")[0]
            return _Resp(payload={"filings": {"recent": {
                "form": ["4"], "filingDate": ["2025-03-10"],
                "acceptanceDateTime": ["2025-03-10T18:00:00.000Z"],
                "accessionNumber": [f"{cik}-25-000001"],
                "primaryDocument": ["xslF345X03/doc.xml"]}}})
        if "/Archives/edgar/data/" in url:
            cik = int(url.split("/data/")[1].split("/")[0])
            return _Resp(text=XML.format(owner=f"OWN{cik}", shares=1000 + cik))
        if "companyconcept" in url:
            return _Resp(payload={"units": {"shares": [
                {"filed": "2025-02-10", "val": 5_000_000.0}]}})
        return _Resp(status=404)

    def hits(self, frag):
        return sum(1 for c in self.calls if frag in c and not c.startswith("RESET"))


def _ingest(sess, cache, tickers=TICKERS, window=WINDOW_A, rstats=None):
    cik = ies.ticker_to_cik(list(tickers), sess, cache=cache, retry=FAST,
                            rstats=rstats)
    out = []
    for t in tickers:
        out += ies.fetch_form4_purchases(cik[t], t, window[0], window[1], sess,
                                         cache=cache, retry=FAST, rstats=rstats)
    return out


# ── 0. serialization fidelity: the cache must not quietly change the data ────
def test_roundtrip_is_lossless():
    with tempfile.TemporaryDirectory() as d:
        fresh = _ingest(FakeSEC(), eca.FetchCache(d, enabled=False))
        c = eca.FetchCache(d)
        _ingest(FakeSEC(), c)                       # populate
        cached = _ingest(FakeSEC(forbid=("/Archives/", "/submissions/")), c)
    assert fresh == cached and len(fresh) == len(TICKERS), \
        "cached ingest differs from a cold ingest"
    assert ies._raw_from_json(ies._raw_to_json(fresh)) == fresh, \
        "RawForm4 round trip is lossy (timestamps/floats)"
    print(f"  [x] fidelity: cached ingest == cold ingest ({len(fresh)} purchases), "
          "RawForm4 round trip lossless")


# ── 1. PLANT: mid-fetch connection reset -> retry recovers ───────────────────
def test_plant_connection_reset_recovers():
    with tempfile.TemporaryDirectory() as d:
        ref = _ingest(FakeSEC(), eca.FetchCache(d, enabled=False))
        # PLANT: two resets on T3's document fetch — exactly attempt 2's fault,
        # which killed a ~2h ingest outright.
        s = FakeSEC(resets={f"/data/{int(CIKS['T3'])}/": 2})
        got = _ingest(s, eca.FetchCache(d, enabled=False))
    assert got == ref, "reset recovery changed the ingested set"
    assert sum(1 for c in s.calls if c.startswith("RESET")) == 2
    print("  [x] plant 1: mid-fetch reset (x2) recovered, ingest unchanged")

    # CONTROL A — bounded: a permanently dead endpoint fails LOUD, not silently
    # and not forever. Without this the plant above would pass on an unbounded
    # loop just as happily.
    s = FakeSEC(resets={f"/data/{int(CIKS['T0'])}/": 99})
    try:
        _ingest(s, eca.FetchCache(tempfile.mkdtemp(), enabled=False))
        raise AssertionError("dead endpoint did not raise — retry is unbounded "
                             "or failure is being swallowed")
    except eca.FetchFailed as exc:
        assert exc.attempts == FAST.attempts
        assert sum(1 for c in s.calls if c.startswith("RESET")) == FAST.attempts
    print(f"  [x] control 1a: dead endpoint -> FetchFailed after exactly "
          f"{FAST.attempts} attempts (bounded, loud)")

    # CONTROL B — a non-transient fault is NOT retried: one attempt, straight up.
    s = FakeSEC(kill_on=f"/data/{int(CIKS['T0'])}/")
    try:
        _ingest(s, eca.FetchCache(tempfile.mkdtemp(), enabled=False))
        raise AssertionError("non-transient fault was swallowed")
    except _Killed:
        pass
    print("  [x] control 1b: non-transient fault propagates unretried "
          "(retry is targeted, not a blanket except)")


# ── 2. PLANT: mid-run kill -> restart resumes from cache, does not re-fetch ──
def test_plant_kill_resumes_from_cache():
    with tempfile.TemporaryDirectory() as d:
        ref = _ingest(FakeSEC(), eca.FetchCache(d, enabled=False))
        cache = eca.FetchCache(d)

        # PLANT: the harness lifetime kill, mid-ingest at T3 — attempt 1's fault.
        killer = FakeSEC(kill_on=f"/data/{int(CIKS['T3'])}/")
        done = []
        try:
            for t in TICKERS:
                cik = ies.ticker_to_cik(TICKERS, killer, cache=cache, retry=FAST)
                done += ies.fetch_form4_purchases(cik[t], t, *WINDOW_A, killer,
                                                  cache=cache, retry=FAST)
            raise AssertionError("plant did not kill the ingest")
        except _Killed:
            pass
        assert len(done) == 3, f"expected 3 names before the kill, got {len(done)}"

        # RESTART. Every already-fetched name — and the CIK map — is forbidden
        # at the network: if resume re-fetched anything, this asserts.
        survivor = FakeSEC(forbid=[f"/data/{int(CIKS[t])}/" for t in TICKERS[:3]]
                           + [f"/submissions/CIK{CIKS[t]}" for t in TICKERS[:3]]
                           + ["company_tickers.json"])
        resumed = _ingest(survivor, cache)
        assert resumed == ref, "resumed ingest != uninterrupted ingest"
        assert survivor.hits("/Archives/") == 3, \
            f"re-fetched too much: {survivor.hits('/Archives/')} docs, expected 3"
        assert cache.stats.hits >= 3
    print("  [x] plant 2: kill at name 4/6 -> restart resumed from cache "
          "(3 docs re-fetched, 0 redundant), result identical")

    # CONTROL — with the cache disabled the same restart re-fetches everything,
    # so the assertion above is measuring the cache, not the fake's bookkeeping.
    with tempfile.TemporaryDirectory() as d:
        s = FakeSEC()
        _ingest(s, eca.FetchCache(d, enabled=False))
        _ingest(s, eca.FetchCache(d, enabled=False))
        assert s.hits("/Archives/") == 2 * len(TICKERS)
    print(f"  [x] control 2: cache off -> all {len(TICKERS)} docs re-fetched on "
          "the second pass (the check has power)")


# ── 3. PLANT: mismatched-window cache hit -> rejected ────────────────────────
def test_plant_window_mismatch_rejected():
    with tempfile.TemporaryDirectory() as d:
        cache = eca.FetchCache(d)
        s = FakeSEC()
        a = ies.fetch_form4_purchases(CIKS["T0"], "T0", *WINDOW_A, s,
                                      cache=cache, retry=FAST)
        assert s.hits("/Archives/") == 1
        # PLANT: same ticker, DIFFERENT window. A ticker-only key would serve
        # window A's filings here — silent cross-hypothesis contamination.
        b = ies.fetch_form4_purchases(CIKS["T0"], "T0", *WINDOW_B, s,
                                      cache=cache, retry=FAST)
        assert s.hits("/Archives/") == 2 and s.hits("/submissions/") == 2, \
            "different window served from cache — key is not window-scoped"
        assert a == b                      # the fake serves the same doc; the
        # point is that it was RE-FETCHED, not that the bytes differ.
        assert cache.get("form4", "T0", WINDOW_A) is not None   # A still valid
        print("  [x] plant 3: same ticker + different window -> cache miss, "
              "re-fetched (no cross-window contamination)")

        # CONTROL — the rejection survives forgery: put a record for window A
        # at the path the request for window B computes. The filename now says
        # B; the record says A. Trusting the path would serve it.
        pa = cache.path("form4", "T0", WINDOW_A)
        pb = cache.path("form4", "T0", WINDOW_B)
        pb.write_text(pa.read_text())
        before = cache.stats.window_reject
        assert cache.get("form4", "T0", WINDOW_B) is None, \
            "forged record served — the stored window is not being verified"
        assert cache.stats.window_reject == before + 1
        rec = json.loads(pb.read_text())
        assert list(rec["window"]) == list(WINDOW_A)      # forgery really is there
    print("  [x] control 3: forged record at the requested path REJECTED "
          "(window re-verified from inside the record, not from the filename)")


# ── 4. PLANT: staleness bound -> re-fetch (the Form 4/A amendment hazard) ────
def test_plant_staleness_forces_refetch():
    with tempfile.TemporaryDirectory() as d:
        clock = [datetime(2026, 8, 24, tzinfo=timezone.utc)]
        cache = eca.FetchCache(d, max_age=timedelta(days=7), now=lambda: clock[0])
        s = FakeSEC()
        ies.fetch_form4_purchases(CIKS["T0"], "T0", *WINDOW_A, s,
                                  cache=cache, retry=FAST)
        assert s.hits("/Archives/") == 1

        # CONTROL first — inside the bound the cache genuinely serves, so the
        # re-fetch below is attributable to staleness and nothing else.
        clock[0] += timedelta(days=6)
        ies.fetch_form4_purchases(CIKS["T0"], "T0", *WINDOW_A, s,
                                  cache=cache, retry=FAST)
        assert s.hits("/Archives/") == 1, "served from network inside max_age"
        print("  [x] control 4: inside the bound (6d < 7d) -> served from cache")

        # PLANT: age the entry past the bound. An amendment filed in the gap
        # would arrive under a NEW accession number, so a never-expiring cache
        # would miss it permanently.
        clock[0] += timedelta(days=2)                      # now 8d old
        ies.fetch_form4_purchases(CIKS["T0"], "T0", *WINDOW_A, s,
                                  cache=cache, retry=FAST)
        assert s.hits("/Archives/") == 2, \
            "stale entry served — the staleness bound never fires"
        assert cache.stats.stale == 1
    print("  [x] plant 4: entry aged past max_age (8d > 7d) -> re-fetched, "
          "stale counted")


# ── 4b. retry counter: a recovered fault must not look like a clean run ──────
def test_retry_counter_distinguishes_degraded_from_clean():
    """The gap found by USING the layer on test #20: a retry that fired and
    recovered left no trace, so "EDGAR never faltered" and "EDGAR faltered and
    we absorbed it" produced identical provenance. That is the same silent-
    degradation shape the layer exists to remove, one level up in its own
    reporting."""
    with tempfile.TemporaryDirectory() as d:
        off = eca.FetchCache(d, enabled=False)
        ref = _ingest(FakeSEC(), off)

        # CONTROL FIRST — a clean run must read exactly 0. Without this, "N
        # retries" carries no information: a counter that never reads zero
        # cannot distinguish anything.
        clean = eca.RetryStats()
        assert _ingest(FakeSEC(), off, rstats=clean) == ref
        assert clean.retries == 0 and clean.recovered == 0 and clean.clean
        assert "0 retries" in clean.summary()
        print(f"  [x] control 4b: clean run -> {clean.summary()}")

        # PLANT: two 503s then success on one document — a throttle/5xx, the
        # retryable-STATUS path (the reset plants cover the exception path).
        deg = eca.RetryStats()
        s = FakeSEC(status_faults={f"/data/{int(CIKS['T2'])}/": 2})
        assert _ingest(s, off, rstats=deg) == ref, "recovery changed the data"
        assert deg.retries == 2, f"absorbed retries uncounted: {deg.retries}"
        assert deg.recovered == 1, "call that succeeded after retrying not counted"
        assert deg.by_reason == {"HTTP 503": 2}, deg.by_reason
        assert not deg.clean and "recovered (absorbed)" in deg.summary()
        # the two runs produced identical DATA and must now be distinguishable
        assert deg.as_dict() != clean.as_dict(), \
            "degraded run is indistinguishable from a clean one — the gap is back"
        print(f"  [x] plant 4b: {deg.summary()}")

        # exhausted budget is counted too, not just absorbed ones
        dead = eca.RetryStats()
        try:
            _ingest(FakeSEC(status_faults={f"/data/{int(CIKS['T0'])}/": 99}),
                    off, rstats=dead)
            raise AssertionError("dead endpoint did not raise")
        except eca.FetchFailed:
            pass
        assert dead.failed == 1 and dead.retries == FAST.attempts - 1
        print(f"  [x] plant 4b: budget exhaustion counted too — {dead.summary()}")


# ── 5. provenance: the hit rate must be reportable, not just internal ────────
def test_stats_are_reportable():
    with tempfile.TemporaryDirectory() as d:
        cache = eca.FetchCache(d)
        _ingest(FakeSEC(), cache)
        _ingest(FakeSEC(forbid=("/Archives/",)), cache)
        st = cache.stats.as_dict()
        assert st["lookups"] == 2 * (len(TICKERS) + 1)     # +1 cikmap per pass
        assert 0.4 < st["hit_rate"] < 0.6 and st["writes"] == len(TICKERS) + 1
        assert set(st) >= {"hits", "misses", "stale", "window_reject", "corrupt",
                           "writes", "lookups", "hit_rate"}
    print(f"  [x] provenance: hit rate {st['hit_rate']:.0%} over {st['lookups']} "
          "lookups, every rejection reason counted separately")


if __name__ == "__main__":
    test_roundtrip_is_lossless()
    test_plant_connection_reset_recovers()
    test_plant_kill_resumes_from_cache()
    test_plant_window_mismatch_rejected()
    test_plant_staleness_forces_refetch()
    test_retry_counter_distinguishes_degraded_from_clean()
    test_stats_are_reportable()
    print("PASS — ingestion resilience: planted bugs all caught")
