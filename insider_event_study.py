#!/usr/bin/env python3
"""test #15 event-study engine — consolidated core + EDGAR ingestion + stat layer.

Step-1 canary-safe engine (schema boundary, decision-clock, native contract)
plus the free SEC EDGAR Form-4 ingestion and the event-study statistics
(mean CAR, drop-largest, event bootstrap). No paid tier, no API key.

Fill accounting is next_bar_open; per-asset daily_strategy_returns carry the
RAW held return (fill timing), the universe abnormal adjustment lives in the
stat layer — orthogonal to the G-C/G-F lookahead audit.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home()))
import edgar_cache as eca  # noqa: E402
import equity_contract as ec  # noqa: E402

UA = os.environ.get("SEC_USER_AGENT", "research-script admin@example.com")          # SEC fair-access requires a UA
SEC_DELAY = 0.15                               # ~7 req/s, under the 10/s ceiling
HOLD = 63
COST = 10 / 1e4
SINGLE_PCT = 0.001                             # single-buy branch: >0.1% of shares
# G-C tolerance for THIS engine's self-audit. The 2% ec.DEFAULT_TOL is
# calibrated for breakout/RSI entries that move multiple-% by construction;
# insider-disclosure fills are ordinary-gap-sized (sub-2%), so at the default
# G-C carries zero detection power. 0.5% = 5x the
# 10 bps cost-leg floor below which the entry-bar cost debit masquerades as gap
# capture (the sweep's inversion point) — restores 4-5/6 power with a clean,
# correctly-discriminating window. Deferred canary-level fix: cost-aware G-C.
GC_TOL = 0.005
# Fail-safe staleness bound for the disclosure-anchored PIT shares lookup:
# no dei figure within a trailing ~4 quarters of the disclosure date => the
# single-buy branch DECLINES that transaction (never defaults to today's or the
# nearest figure). "Decline, never silently pass" — the P-A / runner-audit
# posture applied to the fundamental-data boundary.
SHARES_STALENESS = pd.Timedelta(days=400)


# ── object model: the one-way boundary (Must-nail #1) ────────────────────────
@dataclass(frozen=True)
class RawForm4:
    cik: str
    ticker: str
    transaction_date: pd.Timestamp
    filing_acceptance_ts: pd.Timestamp
    txn_code: str
    shares: float
    owner_cik: str
    # NB: no pct_shares here — the single-buy >0.1% test is computed at DISCLOSURE
    # time from PIT shares (shares_asof_disclosure), never carried pre-resolved.


@dataclass(frozen=True)
class TradeableEvent:
    ticker: str
    decision_date: pd.Timestamp
    cluster_id: str
    # NO transaction_date — the wrong date is unrepresentable here.


class UnsupportedTickerSuffix(ValueError):
    """A universe code carries a market suffix this engine cannot resolve.

    Raised instead of stripping. This engine resolves identity through SEC
    EDGAR Form 4, so a non-US listing has no CIK here — and bare-stripping it
    silently lands on whatever US registrant shares the root. Demonstrated
    2026-08-24: BA.L -> CIK 0000012927 (BOEING CO), AAL.L -> 0000006201
    (American Airlines Group), with no exception and no warning.

    Refusing is correct rather than a limitation to route around: an LSE
    company files no Form 4, so there is no valid non-US event study for this
    module to run. Two further reasons the check has to be structural rather
    than a review step:

      * SHEL.L resolves to CIK 0001306965, titled "Shell plc" — the right
        name on the wrong listing (US ADR line, USD, different price series).
        Eyeballing resolved company names passes it.
      * `sorted(set(bare.values()))` DEDUPLICATES, so a mixed universe of
        ["BA", "BA.L", "AAL", "AAL.L"] emerges as 2 tickers, not 4 — two
        companies' events merged onto one price series, universe silently
        halved.
    """


# Bare codes and the documented `.US` convention (see run_event_study's
# docstring) are the only forms this module can resolve. test #20's 129 input
# codes were all bare, so this guard is a verified no-op on it.
ALLOWED_MARKET_SUFFIX = frozenset({"US"})


def strip_market_suffix(codes) -> dict[str, str]:
    """code -> bare root, refusing any suffix this engine cannot resolve.

    Raises UnsupportedTickerSuffix on a non-US suffix, or on a root collision
    between two distinct codes (which stripping would otherwise silently
    merge). Pure and side-effect-free so it can be tested without ingestion.
    """
    bare, bad = {}, []
    for c in codes:
        root, _, suffix = c.partition(".")
        if suffix and suffix.upper() not in ALLOWED_MARKET_SUFFIX:
            bad.append(c)
        bare[c] = root
    if bad:
        raise UnsupportedTickerSuffix(
            f"cannot resolve market suffix for {sorted(bad)}: this engine "
            f"resolves identity via SEC EDGAR Form 4, and a non-US listing "
            f"is not an SEC registrant. Stripping would silently resolve to "
            f"a same-root US company (BA.L -> Boeing, AAL.L -> American "
            f"Airlines). Allowed: bare codes or "
            f"{sorted(ALLOWED_MARKET_SUFFIX)}.")
    seen: dict[str, str] = {}
    for code, root in bare.items():
        if root in seen:
            raise UnsupportedTickerSuffix(
                f"root collision: {seen[root]!r} and {code!r} both strip to "
                f"{root!r}, which would merge two codes onto one CIK and one "
                f"price series.")
        seen[root] = code
    return bare


# ── SEC EDGAR ingestion (free) ───────────────────────────────────────────────
def _sec() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
    return s


def _raw_to_json(rs: list[RawForm4]) -> list[dict]:
    return [{"cik": r.cik, "ticker": r.ticker,
             "transaction_date": r.transaction_date.isoformat(),
             "filing_acceptance_ts": r.filing_acceptance_ts.isoformat(),
             "txn_code": r.txn_code, "shares": r.shares, "owner_cik": r.owner_cik}
            for r in rs]


def _raw_from_json(rows: list[dict]) -> list[RawForm4]:
    return [RawForm4(d["cik"], d["ticker"], pd.Timestamp(d["transaction_date"]),
                     pd.Timestamp(d["filing_acceptance_ts"]), d["txn_code"],
                     float(d["shares"]), d["owner_cik"]) for d in rows]


def ticker_to_cik(tickers: list[str], sess: requests.Session, *,
                  cache: "eca.FetchCache | None" = None,
                  retry: eca.RetryPolicy = eca.DEFAULT_RETRY,
                  rstats: "eca.RetryStats | None" = None) -> dict[str, str]:
    ident = hashlib.sha1("|".join(sorted(tickers)).encode()).hexdigest()[:16]
    if cache is not None:
        hit = cache.get("cikmap", ident)
        if hit is not None:
            return dict(hit)
    d = eca.get_with_retry(sess, "https://www.sec.gov/files/company_tickers.json",
                           policy=retry, stats=rstats).json()
    m = {v["ticker"]: str(v["cik_str"]).zfill(10) for v in d.values()}
    out = {t: m[t] for t in tickers if t in m}
    if cache is not None:
        cache.put("cikmap", ident, out)
    return out


def fetch_form4_purchases(cik: str, ticker: str, start: str, end: str,
                          sess: requests.Session, *, cap: int = 400,
                          cache: "eca.FetchCache | None" = None,
                          retry: eca.RetryPolicy = eca.DEFAULT_RETRY,
                          skipped: list | None = None,
                          rstats: "eca.RetryStats | None" = None) -> list[RawForm4]:
    """Open-market purchases (code P, acquired) from a name's Form 4 filings
    with filingDate in [start, end]. Pre-filters on the submissions JSON so
    only in-window filings' XML is fetched.

    Checkpointed per NAME AND WINDOW: the completed result is written to
    `cache` before returning, so a kill (harness lifetime limit, sleep, Ctrl-C)
    costs at most the name in flight, not the whole ingest. Every HTTP call
    goes through the bounded retry, so a transient reset costs a backoff rather
    than the run. A document that fails to PARSE is still skipped — but it is
    now counted into `skipped` instead of vanishing, because a silently dropped
    filing is a silently altered graded set."""
    if cache is not None:
        hit = cache.get("form4", ticker, (start, end))
        if hit is not None:
            return _raw_from_json(hit)

    j = eca.get_with_retry(sess, f"https://data.sec.gov/submissions/CIK{cik}.json",
                           policy=retry, stats=rstats).json()
    rec = j["filings"]["recent"]
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    idx = [i for i, f in enumerate(rec["form"])
           if f == "4" and lo <= pd.Timestamp(rec["filingDate"][i]) <= hi][:cap]
    out: list[RawForm4] = []
    for i in idx:
        raw_name = rec["primaryDocument"][i].split("/")[-1]     # strip xsl render dir
        accnodash = rec["accessionNumber"][i].replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accnodash}/{raw_name}"
        time.sleep(SEC_DELAY)
        txt = eca.get_with_retry(sess, url, policy=retry, stats=rstats).text
        if "<ownershipDocument" not in txt:
            continue
        try:
            root = ET.fromstring(txt)
        except ET.ParseError:
            if skipped is not None:
                skipped.append({"ticker": ticker, "url": url, "reason": "parse_error"})
            continue
        owner = root.findtext(".//reportingOwner/reportingOwnerId/rptOwnerCik") or "?"
        accepted = pd.Timestamp(rec["acceptanceDateTime"][i]).tz_localize(None)
        for tx in root.findall(".//nonDerivativeTransaction"):
            if tx.findtext(".//transactionCoding/transactionCode") != "P":
                continue
            if tx.findtext(".//transactionAcquiredDisposedCode/value") != "A":
                continue
            sh = tx.findtext(".//transactionAmounts/transactionShares/value")
            dt = tx.findtext(".//transactionDate/value")
            if not (sh and dt):
                continue
            out.append(RawForm4(cik, ticker, pd.Timestamp(dt), accepted, "P",
                                float(sh), owner))
    if cache is not None:
        cache.put("form4", ticker, _raw_to_json(out), (start, end))
    return out


def load_prices(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="ticker")
    idx = None
    frames = {}
    for t in tickers:
        try:
            df = raw[t][["Open", "Close"]].dropna()
        except KeyError:
            continue
        df.columns = ["open", "close"]
        frames[t] = df
        idx = df.index if idx is None else idx.union(df.index)
    return {t: df.reindex(idx).ffill() for t, df in frames.items()}


def load_prices_complete(tickers, start, end, *, loader=None):
    """`load_prices`, with the names it failed on retried ONCE and the rest
    REPORTED: returns (prices, gap).

    `load_prices` drops any ticker yfinance did not return (`except KeyError:
    continue`), and a name that came back empty survives as an all-NaN frame.
    Either way the universe shrank and nothing said so -- test #21's class (128
    of 129 codes, 2026-09-01), which the runner's ingest-gap record (not included)
    closed on the per-bar path only; the event-study path never got it (found
    2026-09-27, checking the path test #27 will read on). Shared by both event
    studies, so it is fixed once. Not a gate: a refusal would make a frozen
    read unrunnable. The run card carries `gap` and the grade names it."""
    loader = loader or load_prices          # looked up at call time (fixtures patch it)
    tickers = sorted(set(tickers))
    has_bars = lambda df: df is not None and len(df.dropna()) > 0
    prices = {t: df for t, df in loader(tickers, start, end).items() if has_bars(df)}
    missing = [t for t in tickers if t not in prices]
    recovered = []
    if missing:
        idx = None
        for df in prices.values():
            idx = df.index if idx is None else idx.union(df.index)
        for t, df in loader(missing, start, end).items():
            if has_bars(df):
                prices[t] = df if idx is None else df.reindex(idx).ffill()
                recovered.append(t)
    unpriced = [t for t in tickers if t not in prices]
    gap = {"codes_declared": len(tickers), "codes_priced": len(prices),
           "unpriced_n": len(unpriced), "unpriced": unpriced[:50],
           "retry_recovered": sorted(recovered)[:50]}
    return prices, gap


def pit_shares_series(cik: str, sess: requests.Session, *,
                      cache: "eca.FetchCache | None" = None,
                      retry: eca.RetryPolicy = eca.DEFAULT_RETRY,
                      rstats: "eca.RetryStats | None" = None) -> pd.DataFrame:
    """Point-in-time shares-outstanding history from the free EDGAR XBRL
    companyconcept fact dei:EntityCommonStockSharesOutstanding — one row per
    report (10-Q/10-K cover), each public on its `filed` date. Empty frame if
    the company never reported the fact. This REPLACES the step-2 dry-run's
    today's-value proxy: on HBAN the as-of-disclosure count differed from
    today's by ~39% (a real fundamental-data lookahead)."""
    def _frame(rows):
        if not rows:
            return pd.DataFrame(columns=["filed", "val"])
        df = (pd.DataFrame([{"filed": pd.Timestamp(r["filed"]).normalize(),
                             "val": float(r["val"])} for r in rows])
              .sort_values("filed").reset_index(drop=True))
        return df.drop_duplicates(subset="filed", keep="last")

    if cache is not None:
        hit = cache.get("pitshares", cik)
        if hit is not None:
            return _frame(hit)
    url = (f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}"
           f"/dei/EntityCommonStockSharesOutstanding.json")
    try:
        # A name that never reported the fact 404s — a real answer ("no PIT
        # history"), not a fault, so it is cached like any other. Transient
        # faults never reach here: get_with_retry retries them, then raises.
        j = eca.get_with_retry(sess, url, policy=retry, stats=rstats).json()
        units = j["units"]["shares"]
    except (KeyError, ValueError):
        units = []
    rows = [{"filed": str(pd.Timestamp(u["filed"]).normalize().date()),
             "val": float(u["val"])}
            for u in units if u.get("filed") and u.get("val") is not None]
    if cache is not None:
        cache.put("pitshares", cik, rows)
    return _frame(rows)


def shares_asof_disclosure(df: pd.DataFrame, disclosure_date: pd.Timestamp,
                           *, max_staleness: pd.Timedelta = SHARES_STALENESS) -> float:
    """Shares outstanding that were PUBLIC as of the disclosure date — the only
    point the engine's decision boundary is allowed to see from (the schema-
    boundary rule, applied to the fundamental side). The latest dei record with
    filed <= disclosure_date, but only if within max_staleness. Returns NaN —
    the caller must DECLINE, never default — when none qualifies. Anchored to
    DISCLOSURE, not transaction: a transaction-date lookup could read a figure
    not yet public when the cluster would actually be evaluated."""
    if df is None or df.empty:
        return float("nan")
    prior = df[df["filed"] <= disclosure_date]
    if prior.empty:
        return float("nan")
    rec = prior.iloc[-1]
    if disclosure_date - rec["filed"] > max_staleness:
        return float("nan")            # stale beyond ~4 quarters -> decline
    return float(rec["val"])


# ── event construction (disclosure-time, Must-nail #1 corollary) ─────────────
def to_decision_date(acceptance_ts, sessions):
    opens = (sessions + pd.Timedelta(hours=9.5)).values.astype("datetime64[ns]")
    pos = int(np.searchsorted(opens, np.datetime64(acceptance_ts), side="right"))
    return sessions[pos] if pos < len(sessions) else None


def build_events(raw, sessions, pit_shares, *, min_insiders=2, window_days=30,
                 single_pct=SINGLE_PCT, max_staleness=SHARES_STALENESS):
    """Cluster raw purchases into tradeable events at DISCLOSURE time.

    Two independent branches (Seyhun-grounded, frozen 2026-07-15):
      · >=2 distinct insiders within a 30-day window — needs NO shares data,
        untouched by the PIT work.
      · a single buy > single_pct of shares outstanding — evaluated against
        DISCLOSURE-anchored PIT shares (shares_asof_disclosure). Fail-safe: a
        purchase whose shares figure can't be resolved cleanly (NaN) is simply
        NOT eligible via this branch — never flagged on a defaulted/dirty
        figure ("decline, never silently pass").
    `pit_shares` maps ticker -> pit_shares_series(cik) frame."""
    purchases = [r for r in raw if r.txn_code == "P"]
    events, by_t = [], {}
    for r in purchases:
        by_t.setdefault(r.ticker, []).append(r)
    for ticker, rs in by_t.items():
        rs = sorted(rs, key=lambda r: r.filing_acceptance_ts)
        disc = [to_decision_date(r.filing_acceptance_ts, sessions) for r in rs]
        sh_df = pit_shares.get(ticker)
        for i, r in enumerate(rs):
            if disc[i] is None:
                continue
            # single-buy >0.1% branch — anchored to THIS purchase's disclosure
            # (filing acceptance) date; fail-safe NaN => not single.
            so = shares_asof_disclosure(sh_df, r.filing_acceptance_ts.normalize(),
                                        max_staleness=max_staleness)
            pct = (r.shares / so) if (so == so and so and so > 0) else float("nan")
            single = (pct == pct) and pct > single_pct
            # >=2-insiders/30d branch — no shares data needed
            lo = disc[i] - pd.Timedelta(days=window_days)
            filers = {rs[j].owner_cik for j in range(i + 1)
                      if disc[j] is not None and lo <= disc[j] <= disc[i]}
            if single or len(filers) >= min_insiders:
                events.append(TradeableEvent(ticker, disc[i], f"{ticker}-{i}"))
    seen, out = set(), []
    for e in sorted(events, key=lambda e: (e.ticker, e.decision_date)):
        if (e.ticker, e.decision_date) not in seen:
            seen.add((e.ticker, e.decision_date))
            out.append(e)
    return out


# ── backtest (decision layer only) + contract emission ───────────────────────
def _held_asset(close, open_, entries, *, hold, buggy_same_bar=False):
    strat = pd.Series(0.0, index=close.index)
    cc = close.pct_change()
    trades, idx = [], close.index
    for d in entries:
        i0 = idx.get_loc(d)
        i1 = min(i0 + hold, len(idx) - 1)
        for k in range(i0, i1):
            r = (cc.iloc[k] if (buggy_same_bar or k > i0)
                 else close.iloc[k] / open_.iloc[k] - 1.0)
            strat.iloc[k] = r - (COST if k in (i0, i1 - 1) else 0.0)
        trades.append({"entry_date": d, "entry_price": float(open_.loc[d]),
                       "exit_date": idx[i1], "exit_price": float(close.iloc[i1])})
    return strat, trades


def run_backtest(events, prices, *, hold=HOLD, buggy_same_bar=False,
                 label="event-study/insider-P"):
    assets, by_t = {}, {}
    for e in events:
        by_t.setdefault(e.ticker, []).append(e.decision_date)
    for ticker, entries in by_t.items():
        df = prices[ticker]
        strat, trades = _held_asset(df["close"], df["open"], sorted(entries),
                                    hold=hold, buggy_same_bar=buggy_same_bar)
        assets[ticker] = {"close": df["close"], "open": df["open"],
                          "daily_strategy_returns": strat, "trades": trades}
    return ec.make_contract(label, "next_bar_open", assets)


# ── stat layer: mean CAR, drop-largest, event bootstrap ──────────────────────
def universe_return(prices, universe):
    cc = pd.DataFrame({t: prices[t]["close"].pct_change() for t in universe})
    return cc.mean(axis=1)


def event_cars(events, prices, uni_ret, *, hold=HOLD):
    """Per-event 63-session abnormal return, NET OF COSTS: compounded
    (stock − universe) from the fill (decision_date open) forward, less the
    2×COST round trip (20 bps) charged on the traded name — criteria 2–4 are
    'net of costs', and the cost belongs on the position, not the universe
    benchmark. One row per event."""
    rows = []
    for e in events:
        df = prices[e.ticker]
        idx = df.index
        i0 = idx.get_loc(e.decision_date)
        i1 = min(i0 + hold, len(idx) - 1)
        stock = [df["close"].iloc[i0] / df["open"].iloc[i0] - 1.0]
        stock += list(df["close"].pct_change().iloc[i0 + 1:i1])
        uni = list(uni_ret.iloc[i0:i1])
        abn = np.array(stock) - np.array(uni[:len(stock)])
        car = float(np.prod(1 + abn) - 1) - 2 * COST      # net of round-trip cost
        rows.append({"ticker": e.ticker, "decision_date": e.decision_date,
                     "car": car})
    return pd.DataFrame(rows)


def car_summary(cars: pd.DataFrame, *, n_boot=1000, seed=42):
    """Event-LEVEL bootstrap (resample the per-event CAR vector with
    replacement, recompute the mean per draw) — never daily returns inside
    overlapping holds, which would reintroduce the test #17 serial-correlation
    problem, worse when insiders cluster. drop-largest is the CONSERVATIVE
    'one lucky ride' guard: remove the single most FAVOURABLE
    contributor (max CAR / max signed name-mean) and require the remainder to
    still clear zero — not max-|deviation|, which could delete a negative
    outlier and flatter the result."""
    v = cars["car"].values
    if len(v) < 2:
        return {"n": int(len(v)), "mean_car": float(v.mean()) if len(v) else None}
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(v, size=len(v), replace=True).mean()
                     for _ in range(n_boot)])
    imax = int(np.argmax(v))                     # most favourable single EVENT
    drop_ev = float(np.delete(v, imax).mean())
    by_name = cars.groupby("ticker")["car"].mean()
    top_name = by_name.idxmax()                  # most favourable single NAME
    drop_nm = float(cars[cars["ticker"] != top_name]["car"].mean())
    return {
        "n": int(len(v)), "mean_car": round(float(v.mean()), 4),
        "ci_lower": round(float(np.percentile(boot, 2.5)), 4),
        "ci_upper": round(float(np.percentile(boot, 97.5)), 4),
        "prob_positive": round(float((boot > 0).mean()), 4),
        "drop_largest_event": round(drop_ev, 4),
        "drop_largest_name": (top_name, round(drop_nm, 4)),
    }


def walk_forward_folds(cars: pd.DataFrame, *, min_events_per_fold=3, max_folds=5) -> dict:
    """G-D for an event study = temporal persistence across equal-frequency
    CHRONOLOGICAL folds. Sort by decision_date, split into
    k = min(max_folds, n // min_events_per_fold) CONTIGUOUS, order-preserving
    cohorts (fold 1 = earliest ~n/k events, fold 2 = next chunk, ...). Count-
    bucketed not date-bucketed — kills the sparse 1-2-event folds calendar
    splitting yields on a lumpy sample — but order is preserved, so it stays a
    genuine walk-forward, NOT a shuffled cross-validation. Emitted in the
    walk_forward.windows schema _wf_effective consumes -> _gate_check inherited
    unchanged; every fold is non-empty by construction, so the effective-fold warmup
    exclusion is a no-op safety net. <3 folds => G-D blocks honestly (too few
    events to test persistence). Concentration is a SEPARATE risk — criterion 5
    / leave_one_out_by_name — and is deliberately not measured here."""
    c = cars.sort_values("decision_date").reset_index(drop=True)
    n = len(c)
    k = min(max_folds, n // min_events_per_fold)
    if k < 1:
        return {"windows": [], "n_windows": 0, "consistency_rate": None}
    bounds = np.linspace(0, n, k + 1).astype(int)
    windows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        fold = c.iloc[a:b]
        windows.append({"trades": int(b - a), "return": float(fold["car"].mean()),
                        "start": str(fold["decision_date"].iloc[0].date()),
                        "end": str(fold["decision_date"].iloc[-1].date())})
    prof = sum(1 for w in windows if w["return"] > 0)
    return {"windows": windows, "n_windows": k, "consistency_rate": round(prof / k, 4)}


def leave_one_out_by_name(cars: pd.DataFrame) -> dict:
    """CRITERION 5 (concentration) — the richer distributional version of the
    frozen drop-largest-contributor check. For each
    contributing company, recompute mean CAR with that company excluded; the
    MINIMUM of the distribution (drop the most favourable name) must clear zero
    (survival). NOT G-D and deliberately NOT fed through _wf_effective — LOO is
    not temporal, so reading it as walk-forward consistency would conflate
    concentration with persistence (a known design error). `windows` is
    a plain per-name report here, not a walk_forward payload."""
    names = sorted(cars["ticker"].unique())
    per_name = []
    for t in names:
        kept = cars[cars["ticker"] != t]
        if kept.empty:
            continue
        per_name.append({"left_out": t, "mean_without": float(kept["car"].mean()),
                         "retained": int(len(kept))})
    if not per_name:
        return {"n_contributors": 0, "min_mean": None, "worst_name": None,
                "survives": None, "per_name": []}
    # the largest contributor = the name whose removal reduces the mean most;
    # survival (criterion 5) = even that worst-case drop still clears zero.
    worst = min(per_name, key=lambda r: r["mean_without"])
    return {
        "n_contributors": len(per_name),
        "min_mean": round(worst["mean_without"], 4),
        "worst_name": worst["left_out"],
        "survives": bool(worst["mean_without"] > 0),
        "per_name": per_name,
    }


def early_late_split(cars: pd.DataFrame) -> dict:
    """Report-only (never gated): median-date early/late halves for a cheap
    read on time-stability. Regime-persistence isn't this signal's gating
    risk, so it informs but carries no pass/fail weight."""
    if len(cars) < 2:
        return {"n": int(len(cars))}
    c = cars.sort_values("decision_date").reset_index(drop=True)
    mid = len(c) // 2
    return {
        "split_date": str(c["decision_date"].iloc[mid].date()),
        "early_n": mid, "late_n": len(c) - mid,
        "early_mean_car": round(float(c["car"].iloc[:mid].mean()), 4),
        "late_mean_car": round(float(c["car"].iloc[mid:].mean()), 4),
    }


# ── run_dir emitter: event-study stats -> the gate schema ───────────
def grade_run(codes, start, end, out_dir, *, filing_start=None, filing_end=None,
              hold=HOLD, gc_tol=GC_TOL, cache=True, cache_dir=None,
              cache_max_age=eca.DEFAULT_MAX_AGE, retry=eca.DEFAULT_RETRY,
              progress=True):
    """Ingest -> disclosure-anchored PIT -> events -> net CARs -> event bootstrap
    + equal-frequency chronological G-D folds + per-name concentration -> a
    run_dir in the schema gates._gate_check / _grade_event_study consume.
    Codes may carry the `.US` market suffix (AAPL.US); it is stripped for
    EDGAR/yfinance and kept for the ohlcv artifact name. Any other suffix
    raises UnsupportedTickerSuffix rather than being stripped — see that
    class for why refusing is correct here. Returns the `ev` dict.

    Ingestion is checkpointed per name and window and retried under a bounded
    backoff (`edgar_cache`), so an interrupted run resumes instead of starting
    from zero and a transient reset costs a pause rather than the run. The
    cache-hit rate and any skipped documents are recorded in the run card's
    `provenance` block — same visibility convention as the yfinance fallback
    rate. `cache=False` forces a cold ingest."""
    out = Path(out_dir)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    bare = strip_market_suffix(codes)
    tickers = sorted(set(bare.values()))

    fc = eca.FetchCache(cache_dir or eca.DEFAULT_DIR, max_age=cache_max_age,
                        enabled=bool(cache))
    rs = eca.RetryStats()                      # per run — never a module global
    skipped: list[dict] = []
    sess = _sec()
    cik = ticker_to_cik(tickers, sess, cache=fc, retry=retry, rstats=rs)
    fstart, fend = filing_start or start, filing_end or end
    raw = []
    for n, t in enumerate(tickers, 1):
        if t not in cik:
            continue
        raw += fetch_form4_purchases(cik[t], t, fstart, fend, sess, cap=400,
                                     cache=fc, retry=retry, skipped=skipped,
                                     rstats=rs)
        if progress:
            print(f"  [{n}/{len(tickers)}] {t}: {len(raw)} purchases "
                  f"(cache {fc.stats.hits}/{fc.stats.lookups})",
                  file=sys.stderr, flush=True)
    pit = {t: pit_shares_series(cik[t], sess, cache=fc, retry=retry, rstats=rs)
           for t in tickers if t in cik}
    prices, price_gap = load_prices_complete(tickers, start, end)
    if not prices:
        raise RuntimeError("no priceable codes in the universe")
    sessions = next(iter(prices.values())).index
    events = build_events(raw, sessions, pit)
    uni = universe_return(prices, list(prices))   # priced names only (a failed
    cars = event_cars(events, prices, uni, hold=hold)  # download must not crash)
    provenance = {                                 # cache-hit rate, same convention
        "cache_enabled": bool(cache),              # as the yfinance fallback-rate log
        "cache_dir": str(fc.dir),
        "cache_max_age_days": cache_max_age.days,
        "cache": fc.stats.as_dict(),
        "retry": {"attempts": retry.attempts, "base_s": retry.base,
                  "cap_s": retry.cap, **rs.as_dict()},
        "form4_docs_skipped": len(skipped),
        "form4_skipped_detail": skipped[:20],
    }
    return _write_event_run(
        codes, bare, prices, events, cars, out, start=start, end=end, hold=hold,
        gc_tol=gc_tol, engine="insider_event_study",
        data_sources={"form4": "SEC EDGAR (free)", "prices": "yfinance",
                      "shares": "SEC XBRL dei EntityCommonStockSharesOutstanding (PIT)"},
        provenance=provenance, price_gap=price_gap)


def _write_event_run(codes, bare, prices, events, cars, out, *, start, end, hold,
                     gc_tol, engine, data_sources, provenance,
                     label="event-study/insider-P", ci=None, price_gap=None):
    """The shared tail of an event-study run: ohlcv artifacts, the G-C contract
    audit, the stat layer and the run_dir schema gates._gate_check /
    _grade_event_study consume. Extracted 2026-09-27 from `grade_run` so the
    PIT revision study (`pit_revision.py`) writes the SAME schema instead of a
    copy of it. `ci` replaces the event-level bootstrap interval in
    validation.bootstrap when the caller grades with a different CI (it must
    carry ci_lower/ci_upper and names its method); None = unchanged."""
    import csv as _csv
    import json as _json
    # ohlcv for EVERY code (universe B&H = the G-E basket benchmark)
    for c in codes:
        t = bare[c]
        if t not in prices:
            continue
        with open(out / "artifacts" / f"ohlcv_{c}.csv", "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["date", "open", "close"])
            for dt, row in prices[t].iterrows():
                w.writerow([dt.date(), row["open"], row["close"]])

    contract = run_backtest(events, prices, hold=hold, label=label)
    gc = ec.audit_lookahead(contract, tol=gc_tol)          # runner_audit (G-C @ 0.5%)
    pw = ec.lookahead_power(contract, tol=gc_tol)

    summ = car_summary(cars)
    wf = walk_forward_folds(cars)
    con = leave_one_out_by_name(cars)
    el = early_late_split(cars)

    carv = cars["car"].values
    n = len(carv)
    sd = float(np.std(carv, ddof=1)) if n > 1 else 0.0
    car_sharpe = float(np.mean(carv) / sd) if sd > 0 else float("nan")
    mean_car = float(np.mean(carv)) if n else float("nan")
    win = float((carv > 0).mean()) if n else float("nan")

    metrics = {
        "trade_count": n,
        "sharpe": round(car_sharpe, 4),            # CAR-series Sharpe (criterion 3)
        "mean_car": round(mean_car, 6),            # mean abnormal return (net)
        "total_return": round(mean_car, 6),        # event-study "edge" = mean abnormal
        "benchmark_return": 0.0,                   # abnormal is net-of-universe already
        "win_rate": round(win, 4) if n else None,
        "gc_powered": f"{pw['n_powered']}/{pw['n_trades']}",
    }
    validation = {
        "bootstrap": {                             # CI on the MEAN ABNORMAL RETURN
            "observed": round(mean_car, 6), "measure": "mean_abnormal_return",
            "ci_lower": summ.get("ci_lower"), "ci_upper": summ.get("ci_upper"),
            "prob_positive": summ.get("prob_positive"), "n_bootstrap": 1000,
        },
        "walk_forward": wf,                        # equal-freq chronological folds (G-D)
        "concentration": con,                      # per-name LOO (criterion 5) — NOT wf
        "early_late": el,                          # report-only
        "drop_largest": {"event": summ.get("drop_largest_event"),
                         "name": summ.get("drop_largest_name")},
    }
    if ci is not None:                             # caller's CI replaces the
        validation["bootstrap"].update(ci)         # event-level interval, named
    run_card = {
        "schema_version": "event-study-1", "engine": engine,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "metrics": metrics,
        "data_sources": data_sources,
        "provenance": provenance,
        "gc_tol": gc_tol, "hold": hold, "n_events": n, "run_dir": str(out),
        "price_gap": price_gap,                    # codes declared vs priced (load_prices_complete)
    }
    (out / "run_card.json").write_text(_json.dumps(run_card, indent=2, default=str))
    (out / "artifacts" / "validation.json").write_text(
        _json.dumps(validation, indent=2, default=str))
    (out / "config.json").write_text(_json.dumps(
        {"codes": list(codes), "start_date": start, "end_date": end,
         "engine": "event_study", "hold": hold}, indent=2))
    return {"run_dir": str(out), "metrics": metrics, "validation": validation,
            "runner_audit": gc, "price_gap": price_gap}
