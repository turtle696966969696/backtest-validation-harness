#!/usr/bin/env python3
"""Ingestion resilience layer: bounded retry + per-name on-disk checkpoint.

Built 2026-08-24 after test #20's grade attempts died twice for two INDEPENDENT
reasons over a ~2.5h serial EDGAR ingest — a harness lifetime kill (attempt 1)
and a mid-fetch `ConnectionResetError` (attempt 2) — both total losses because
`grade_run` buffered everything in memory and nothing was written until the
whole ingest finished. Either fix alone would have saved only one of them:

  · retry-with-backoff survives a reset, and does nothing against a kill;
  · a checkpoint survives a kill, and does nothing against a mid-fetch reset.

So both live here, together, and neither is trusted until PLANTED (see
`test_ingest_resilience.py`): a planted reset must be recovered, a planted kill
must resume from cache instead of re-fetching, a mismatched-window cache hit
must be rejected, and a staleness-bound violation must force a re-fetch. Same
test-of-the-test rule every canary in this stack earns its trust from
.

Two design hazards are built in from the start rather than discovered later:

  (a) THE CACHE KEY SCOPES ON IDENTITY *AND* WINDOW. A ticker-only key (what
      the scratchpad helper used: `raw_{ticker}.json` with the window as module
      constants) silently cross-contaminates the moment a second hypothesis
      asks for a different window. The window is part of the key AND is
      re-verified from inside the stored record on read, so a collision or a
      hand-edited file is rejected rather than served.
  (b) FORM 4/A AMENDMENTS ARE THE STALENESS HAZARD. Original filings never
      change, but an amendment to an already-fetched filing appears later under
      a NEW accession number — a cache that never re-checks a name would miss
      it permanently. Every record carries its fetch date and expires past
      `max_age`, so a stale entry re-fetches instead of being served.

Retry is BOUNDED — capped attempts, exponential backoff with jitter, then
`FetchFailed` raised loud with the attempt count and the underlying error. It
is never an unbounded loop spinning against a genuinely dead connection, and
it never degrades into returning None on failure. Same "fail visibly, never
silently" posture as the rest of the harness.

Provenance is not optional: `FetchCache.stats` counts hits, misses and each
distinct rejection reason so the run card can log the cache-hit rate, the same
convention the yfinance fallback rate already follows.

    ~/vibe-trading/.venv/bin/python edgar_cache.py selftest
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import socket
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

SCHEMA_VERSION = "edgar-cache-1"
DEFAULT_DIR = Path.home() / ".vibe-trading" / "cache" / "edgar"
# Form 4/A amendment bound (hazard (b)). A week is short enough that an
# amendment to a recent filing is picked up on any realistic re-run cadence,
# and long enough that a multi-restart ingest of the SAME run resumes fully
# from cache — which is the failure this layer exists for.
DEFAULT_MAX_AGE = timedelta(days=7)

# Transient network faults worth retrying. Deliberately NOT a bare `Exception`:
# a parse error, a 404, or a schema surprise is a real finding, not something
# to paper over with another attempt.
RETRYABLE_EXC = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    ConnectionResetError,
    http.client.RemoteDisconnected,
    socket.timeout,
)
# 429 = SEC fair-access throttle; 5xx = their side, not ours.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


_SECRET_QS = re.compile(r"((?:api_?key|token|secret)=)[^&\s'\")]+", re.I)


def redact(text: str) -> str:
    """Mask secret query parameters: this message lands in run logs."""
    return _SECRET_QS.sub(r"\1REDACTED", str(text))


class FetchFailed(RuntimeError):
    """Raised loud when a fetch exhausts its bounded retry budget."""

    def __init__(self, url: str, attempts: int, last: BaseException | str):
        self.url, self.attempts, self.last = redact(url), attempts, last
        kind = type(last).__name__ if isinstance(last, BaseException) else "HTTP"
        super().__init__(redact(f"{url}: failed after {attempts} attempt(s) — {kind}: {last}"))


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff with jitter. `attempts` is the TOTAL number
    of tries (1 = no retry), so the budget is finite by construction — there is
    no configuration of this object that produces an unbounded loop."""
    attempts: int = 4
    base: float = 1.0        # first backoff, seconds
    cap: float = 30.0        # per-sleep ceiling
    jitter: float = 0.25     # +/- fraction, decorrelates concurrent clients

    def __post_init__(self):
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")

    def delay(self, attempt: int, rand=random.random) -> float:
        """Backoff before retry number `attempt` (1-based: the wait AFTER the
        first failure is delay(1))."""
        raw = min(self.base * (2 ** (attempt - 1)), self.cap)
        return max(0.0, raw * (1.0 + self.jitter * (2.0 * rand() - 1.0)))


DEFAULT_RETRY = RetryPolicy()


@dataclass
class RetryStats:
    """Counts absorbed retries so a degraded-but-recovered run is DISTINGUISHABLE
    from a clean one.

    Without this, "EDGAR never faltered" and "EDGAR faltered and the layer
    quietly absorbed it" produce byte-identical output — the same silent-
    degradation shape this module exists to remove, reproduced one level up in
    its own reporting. `retries` counts individual absorbed attempts;
    `recovered` counts CALLS that succeeded after at least one retry (the hook
    alone cannot see that, since it never fires on the final success).

    Per-run instance, never a module global, and not hung off RetryPolicy —
    DEFAULT_RETRY is a shared singleton. Note the hazard is asymmetric and the
    frozen dataclass only half-covers it: a scalar counter assigned on the
    policy raises FrozenInstanceError (loud, harmless), but `frozen` blocks
    REBINDING, not mutation, so a dict field like by_reason would silently
    accumulate across every run in the process. Per-run state removes the
    question rather than relying on frozen-ness to catch half of it."""
    retries: int = 0
    recovered: int = 0
    failed: int = 0
    by_reason: dict = field(default_factory=dict)

    def on_retry(self, url, attempt, reason, wait) -> None:
        """Valid `on_retry` hook — this is the wiring: every absorbed retry
        lands here and is counted by reason."""
        self.retries += 1
        key = type(reason).__name__ if isinstance(reason, BaseException) else str(reason)
        self.by_reason[key] = self.by_reason.get(key, 0) + 1

    @property
    def clean(self) -> bool:
        return self.retries == 0 and self.failed == 0

    def summary(self) -> str:
        if self.clean:
            return "0 retries (clean run — no transient fault occurred)"
        parts = [f"{self.retries} retr{'y' if self.retries == 1 else 'ies'}"]
        if self.recovered:
            parts.append(f"{self.recovered} call(s) recovered (absorbed)")
        if self.failed:
            parts.append(f"{self.failed} call(s) exhausted the budget and failed loud")
        if self.by_reason:
            parts.append("by reason: " + ", ".join(
                f"{k}×{v}" for k, v in sorted(self.by_reason.items())))
        return "; ".join(parts)

    def as_dict(self) -> dict:
        return {"retries": self.retries, "recovered_calls": self.recovered,
                "failed_calls": self.failed, "by_reason": dict(self.by_reason),
                "clean": self.clean, "summary": self.summary()}


def get_with_retry(sess, url: str, *, policy: RetryPolicy = DEFAULT_RETRY,
                   timeout: int = 30, sleep=time.sleep, rand=random.random,
                   on_retry=None, stats: RetryStats | None = None):
    """GET with bounded retry on transient faults. Returns the response.

    Retries `RETRYABLE_EXC` and `RETRYABLE_STATUS`; anything else (404, a
    malformed body, a programming error) is returned or raised immediately —
    retrying it would only hide it. Past the budget: `FetchFailed`, never a
    None the caller might mistake for an empty result.

    Pass `stats` to make absorbed retries countable; without it a recovered
    fault is invisible to everything downstream."""
    last: BaseException | str = "no attempt made"
    used = 0
    for attempt in range(1, policy.attempts + 1):
        try:
            resp = sess.get(url, timeout=timeout)
            status = getattr(resp, "status_code", 200)
            if status in RETRYABLE_STATUS:
                last = f"HTTP {status}"
            else:
                if used and stats is not None:
                    stats.recovered += 1        # succeeded, but not on the first try
                return resp
        except RETRYABLE_EXC as exc:
            last = exc
        if attempt < policy.attempts:
            wait = policy.delay(attempt, rand=rand)
            if stats is not None:
                stats.on_retry(url, attempt, last, wait)
            if on_retry:
                on_retry(url, attempt, last, wait)
            used += 1
            sleep(wait)
    if stats is not None:
        stats.failed += 1
    raise FetchFailed(url, policy.attempts, last)


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0            # nothing on disk at all
    stale: int = 0             # present but past max_age -> re-fetch (hazard b)
    window_reject: int = 0     # present but identity/window mismatch (hazard a)
    corrupt: int = 0           # present but unreadable (e.g. killed mid-write)
    writes: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses + self.stale + self.window_reject + self.corrupt

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups else 0.0

    def as_dict(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "stale": self.stale,
                "window_reject": self.window_reject, "corrupt": self.corrupt,
                "writes": self.writes, "lookups": self.lookups,
                "hit_rate": round(self.hit_rate, 4)}


class FetchCache:
    """Per-name on-disk checkpoint, keyed on (kind, identity, window).

    One file per entry, written atomically (tmp + `os.replace`) so a kill
    mid-write leaves either the old entry or the new one — never a half-file
    that a later run would read as truth. A file that IS somehow corrupt reads
    as a miss and re-fetches, counted separately so it stays visible."""

    def __init__(self, directory: Path | str = DEFAULT_DIR, *,
                 max_age: timedelta = DEFAULT_MAX_AGE, enabled: bool = True,
                 now=None):
        self.dir = Path(directory)
        self.max_age = max_age
        self.enabled = enabled
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.stats = CacheStats()
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    # -- key ---------------------------------------------------------------
    @staticmethod
    def _window(window) -> list[str]:
        if window is None:
            return ["", ""]
        return [str(w) for w in window]

    def key(self, kind: str, ident: str, window=None) -> str:
        w = self._window(window)
        raw = "|".join([SCHEMA_VERSION, kind, ident, *w])
        return hashlib.sha1(raw.encode()).hexdigest()

    def path(self, kind: str, ident: str, window=None) -> Path:
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in ident)[:32]
        return self.dir / f"{kind}_{safe}_{self.key(kind, ident, window)[:12]}.json"

    # -- read/write --------------------------------------------------------
    def get(self, kind: str, ident: str, window=None):
        """Payload, or None on any miss. Every rejection reason is counted.

        The stored record is re-validated against the REQUEST — the filename is
        never taken as proof of what a file contains (hazard (a)): a forged,
        hand-edited or hash-collided file whose window disagrees is rejected."""
        if not self.enabled:
            self.stats.misses += 1
            return None
        p = self.path(kind, ident, window)
        if not p.exists():
            self.stats.misses += 1
            return None
        try:
            rec = json.loads(p.read_text())
            fetched_at = datetime.fromisoformat(rec["fetched_at"])
            stored = (rec["schema"], rec["kind"], rec["ident"], list(rec["window"]))
        except (OSError, ValueError, KeyError, TypeError):
            self.stats.corrupt += 1
            return None
        if stored != (SCHEMA_VERSION, kind, ident, self._window(window)):
            self.stats.window_reject += 1
            return None
        if self._now() - fetched_at > self.max_age:
            self.stats.stale += 1
            return None
        self.stats.hits += 1
        return rec["payload"]

    def put(self, kind: str, ident: str, payload, window=None) -> None:
        if not self.enabled:
            return
        rec = {"schema": SCHEMA_VERSION, "kind": kind, "ident": ident,
               "window": self._window(window),
               "fetched_at": self._now().isoformat(), "payload": payload}
        p = self.path(kind, ident, window)
        tmp = p.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(rec, default=str))
        os.replace(tmp, p)                       # atomic: no half-written entry
        self.stats.writes += 1

    def cached(self, kind: str, ident: str, window=None) -> bool:
        """Peek without counting a lookup — for reporting, not for control flow."""
        p = self.path(kind, ident, window)
        return p.exists()


# ── selftest ────────────────────────────────────────────────────────────────
def _selftest() -> int:
    import tempfile

    class _Boom:
        """Fails `n` times with a real reset, then serves."""

        def __init__(self, n):
            self.n, self.calls = n, 0

        def get(self, url, timeout=None):
            self.calls += 1
            if self.calls <= self.n:
                raise requests.ConnectionError(
                    "('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))")
            return type("R", (), {"status_code": 200, "text": "ok"})()

    slept: list[float] = []
    s = _Boom(2)
    r = get_with_retry(s, "http://x", policy=RetryPolicy(attempts=4, base=0.01),
                       sleep=slept.append)
    assert r.text == "ok" and s.calls == 3 and len(slept) == 2
    print("  [x] retry: recovers from a planted mid-fetch reset "
          f"({s.calls} attempts, {len(slept)} backoffs)")

    s = _Boom(99)
    slept.clear()
    try:
        get_with_retry(s, "http://x", policy=RetryPolicy(attempts=3, base=0.01),
                       sleep=slept.append)
        raise AssertionError("unbounded: exhausted budget did not raise")
    except FetchFailed as exc:
        assert exc.attempts == 3 and s.calls == 3 and len(slept) == 2
    print(f"  [x] retry: BOUNDED — {s.calls} attempts then FetchFailed, raised loud")

    clean, deg = RetryStats(), RetryStats()
    get_with_retry(_Boom(0), "http://x", policy=RetryPolicy(attempts=3, base=0.01),
                   sleep=slept.append, stats=clean)
    get_with_retry(_Boom(1), "http://x", policy=RetryPolicy(attempts=3, base=0.01),
                   sleep=slept.append, stats=deg)
    assert clean.clean and clean.retries == 0
    assert deg.retries == 1 and deg.recovered == 1 and not deg.clean
    assert clean.as_dict() != deg.as_dict()
    print(f"  [x] retry: counted — clean '{clean.summary()}' vs "
          f"degraded '{deg.summary()}' (distinguishable, not identical)")

    with tempfile.TemporaryDirectory() as d:
        c = FetchCache(d)
        c.put("form4", "AAPL", [1, 2, 3], window=("2022-10-01", "2026-03-27"))
        assert c.get("form4", "AAPL", ("2022-10-01", "2026-03-27")) == [1, 2, 3]
        assert c.get("form4", "AAPL", ("2020-01-01", "2021-01-01")) is None
        assert c.stats.hits == 1 and c.stats.misses == 1
        print("  [x] cache: window is part of the key — mismatched window misses")

        clock = [datetime(2026, 8, 24, tzinfo=timezone.utc)]
        c2 = FetchCache(d, max_age=timedelta(days=7), now=lambda: clock[0])
        c2.put("pit", "0000320193", {"v": 1})
        assert c2.get("pit", "0000320193") == {"v": 1}
        clock[0] += timedelta(days=8)
        assert c2.get("pit", "0000320193") is None and c2.stats.stale == 1
        print("  [x] cache: staleness bound expires an entry past max_age")
    # a key in the URL (and echoed in the exception text) never reaches the message
    e = FetchFailed("https://x/api?symbol=A&apikey=SEKRET123", 4,
                    ConnectionError("Max retries exceeded with url: /api?apikey=SEKRET123&limit=8"))
    assert "SEKRET123" not in str(e) and "SEKRET123" not in e.url, str(e)
    assert str(e).count("apikey=REDACTED") == 2 and "symbol=A" in str(e), str(e)
    print("  [x] FetchFailed: apikey redacted in url and in the wrapped error")
    print("PASS — retry bounded and recovering, cache window-scoped and expiring")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(_selftest())
    print(__doc__)
