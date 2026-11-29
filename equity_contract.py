#!/usr/bin/env python3
"""Standard equity-series contract + the G-C and G-F lookahead canaries.

A hard rule of the harness (2026-07-15): no engine graduates into the shared lookahead test battery
until it emits this contract. The point is that a shared invariant catches
entry-day lookahead in EVERY engine that adopts the contract — including
ones that don't exist yet — instead of each engine needing its own bespoke
check that someone has to think to write (the BRK-20 ×10 inflation went
undetected in-window for exactly that reason).

The contract (one dict per engine run):

    {
      "engine":     "screener/BRK-20",          # free-text engine id
      "accounting": "next_bar" | "next_bar_open" | "same_bar",  # EXPLICIT
      "assets": {
        "<ticker>": {
          "close":  pd.Series,                  # the prices the engine traded
          "open":   pd.Series,                  # required for next_bar_open
          "daily_strategy_returns": pd.Series,  # same index, net of costs
          "trades": [ {"entry_date", "entry_price",
                       "exit_date",  "exit_price"}, ... ],
        }, ...
      }
    }

Accounting modes and their violation signatures:
  · next_bar — decide on bar t's close, clock starts t+1 (close-to-close
    accounting, all toolkit engines). Violation: any material entry-day
    move in the strategy's own day-return.
  · next_bar_open — decide on bar t's close, FILL at bar t+1's OPEN (the
    research runner). There the fill day's open→close return legitimately
    belongs to the trade, so the signature moves to the overnight gap: a
    strategy day-return matching the full close-to-close move on a
    material-gap fill day captured the gap from the signal bar's close —
    i.e. the fill actually happened at the prior close.
  · same_bar — honest declaration, ineligible for a graded verdicts.

The canary (`audit_lookahead`) checks one invariant against the contract,
never against engine internals: for a `next_bar` contract, no trade's
entry-day price move may appear in the daily strategy returns (a trader
entering at the signal close never earns the signal day's own move — which
for breakout/RSI entries is large BY CONSTRUCTION, so crediting it is a
structural bias, not noise). For a declared `same_bar` contract the audit
reports it as such: honest, but ineligible to feed a a graded verdict
(constraint 7).

The G-F canary (`audit_signal_timing`, , added 2026-07-17)
covers the THIRD lookahead class — signal-computation timing, which G-C
cannot see (G-C validates when the equity clock starts, not what data the
signal itself consumed). The invariant, stated as a contract: for a signal
function producing a decision value at bar t, corrupting any data at bars
beyond t's allowed window must leave every value up to t bitwise unchanged.
This is the manual lag audit that found the HMM gate-lag bug (label at t
keyed on t's own close, gating t — 2026-07-16), mechanized so it recurs.

Scope caveats — pinned here so a green audit is never over-read:
  · G-C covers PRICE/EQUITY lookahead only. The fundamental-data lookahead
    class (yfinance `.info` today applied to historical signals — the
    2026-07-14 GE/AAPL FY2021 flips) needs its own invariant and is NOT
    checked here.
  · Trades enter at the signal-day close in every toolkit engine; per-trade
    returns (close→close) were never the bug and are not re-derived here.
  · G-F catches data-WINDOW leakage, not parameter leakage: a signal tuned
    on the full sample then applied in-sample passes clean (it reads no
    future rows) — that class is the walk-forward's job.
  · G-F coverage is migration-bound: only signal functions handed to the
    canary are checked. Every current engine is now on the contract — the
    trading_terminal regime backtester emits it inline and self-audits
    (~/trading_terminal/regime_engine_audit.py drives the engine's OWN
    arithmetic; G-C+G-F clean, both planted bugs caught) and xm/
    CompositeEngine (vibe-trading-ai engine) migrated 2026-07-20 (via runner_audit.py, incl. the
    crypto midnight-vs-close fill-matching fix). New engines emit the
    contract as part of being built. The regime audit found a G-C
    sensitivity limit that generalizes: fractional position sizing mutes the
    same-bar signature (weight 0.5 needs |move|>4% to fire; weight 0.25 can
    never fire) — G-F is the binding canary for fractionally-sized engines.

Selftest (`python3 equity_contract.py selftest`) proves both canaries catch
their planted bugs: G-C — a deliberately same-bar engine that CLAIMS
next_bar must FAIL, a correct next-bar engine must PASS; G-F — a correct
rolling signal must PASS, and the planted HMM-style gate-lag bug and a
full-sample z-score leak must each FAIL.
"""

from __future__ import annotations

import sys

import pandas as pd

ACCOUNTING_MODES = ("next_bar", "next_bar_open", "same_bar")

# Materiality: entry-day moves smaller than this can't be distinguished from
# cost postings on the first counted bar (max toolkit cost = 0.2% + 0.5%
# stamp = 0.7%); the moves the bug matters for (breakout days ~+3-5%) clear
# it easily.
DEFAULT_TOL = 0.02

LOOKAHEAD_FIX = ("entry-day lookahead (the BRK-20 artifact). "
                 "Start the equity clock at entry_date+1.")

GAP_CAPTURE_FIX = ("overnight-gap lookahead (the open-fill class, Harness "
                   "design). An open-fill engine earns open→close on "
                   "the fill day only; fill at the bar's open it claims — "
                   "never the signal bar's close.")


def make_contract(engine: str, accounting: str, assets: dict) -> dict:
    c = {"engine": engine, "accounting": accounting, "assets": assets}
    validate_contract(c)
    return c


def validate_contract(c: dict) -> None:
    """Schema check. Error text says what's missing and why it matters."""
    if c.get("accounting") not in ACCOUNTING_MODES:
        raise ValueError(
            f"contract accounting={c.get('accounting')!r} — must be one of "
            f"{ACCOUNTING_MODES}, explicitly. An engine that can't say which "
            f"clock it uses can't be audited for lookahead (constraint 7)."
        )
    if not c.get("engine"):
        raise ValueError("contract needs an 'engine' id string")
    assets = c.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise ValueError("contract needs a non-empty 'assets' dict")
    for name, a in assets.items():
        for key in ("close", "daily_strategy_returns", "trades"):
            if key not in a:
                raise ValueError(f"asset {name!r} missing {key!r}")
        if not isinstance(a["close"], pd.Series) or \
           not isinstance(a["daily_strategy_returns"], pd.Series):
            raise ValueError(f"asset {name!r}: close and "
                             f"daily_strategy_returns must be pd.Series")
        if not a["daily_strategy_returns"].index.equals(a["close"].index):
            raise ValueError(
                f"asset {name!r}: daily_strategy_returns index != close index "
                f"— the audit compares them bar-by-bar; align before emitting."
            )
        if c["accounting"] == "next_bar_open":
            if "open" not in a or not isinstance(a["open"], pd.Series) or \
                    not a["open"].index.equals(a["close"].index):
                raise ValueError(
                    f"asset {name!r}: next_bar_open accounting needs an "
                    f"'open' pd.Series on the close index — the gap-capture "
                    f"signature is undecidable without the fill day's open "
                    f"."
                )
        for t in a["trades"]:
            for key in ("entry_date", "entry_price", "exit_date", "exit_price"):
                if key not in t:
                    raise ValueError(
                        f"asset {name!r} trade missing {key!r} — the contract "
                        f"is entry/exit dates + prices per trade, so the "
                        f"canary can locate every decision bar."
                    )


def audit_lookahead(c: dict, tol: float = DEFAULT_TOL) -> list[str]:
    """The G-C canary. Returns [] when clean; each violation is one
    teach-the-fix line. Engine-agnostic: reads only the contract."""
    validate_contract(c)
    problems: list[str] = []
    if c["accounting"] == "same_bar":
        problems.append(
            f"{c['engine']}: declares accounting=same_bar — honest, but "
            f"same-bar results cannot feed a a graded verdict ("
            f"constraint 7). Fix: {LOOKAHEAD_FIX}"
        )
        return problems

    open_fill = c["accounting"] == "next_bar_open"
    for name, a in c["assets"].items():
        price_ret = a["close"].pct_change()
        gap = ((a["open"] - a["close"].shift(1)) / a["close"].shift(1)) \
            if open_fill else None
        strat = a["daily_strategy_returns"]
        # same-day exit→re-entry rollover: the bar's return legitimately
        # belongs to the OUTGOING trade (held through the bar) under both
        # accountings, so it can't distinguish the two clocks — skip it.
        # (Found as a false positive on AA RSI-MR 2022-04-21: stop-out -17%
        # then RSI<30 re-entry the same day.)
        exit_dates = {t["exit_date"] for t in a["trades"]}
        for t in a["trades"]:
            d = t["entry_date"]
            if d in exit_dates:
                continue
            if d not in strat.index:
                problems.append(f"{c['engine']}/{name}: trade entry_date {d} "
                                f"not on the return index — contract emission bug")
                continue
            move = float(price_ret.loc[d]) if pd.notna(price_ret.loc[d]) else 0.0
            sr = float(strat.loc[d])
            if open_fill:
                # fill at the entry bar's open: open→close is legitimately
                # earned, so only a material overnight gap can tell the two
                # clocks apart. The test is WHICH signature the day-return
                # is closer to — the full close-to-close move (gap captured)
                # or the open→close remainder (clean). A plain
                # |sr-move|<tol check false-positives when |gap| barely
                # clears tol and the intraday move is small (found on
                # test #18/TRGP 2022-07-05: sr within 0.10% of open→close,
                # yet 1.95% from move — clean, but inside a 2% band).
                g = float(gap.loc[d]) if pd.notna(gap.loc[d]) else 0.0
                oc = move - g  # the open→close remainder
                if abs(g) > tol and abs(sr - move) < tol and \
                        abs(sr - move) < abs(sr - oc):
                    problems.append(
                        f"{c['engine']}/{name} {getattr(d, 'date', lambda: d)()}: "
                        f"entry-day return matches close-to-close incl. the "
                        f"overnight gap (strategy {sr:+.2%} ≈ move {move:+.2%}, "
                        f"gap {g:+.2%}) — {GAP_CAPTURE_FIX}"
                    )
                continue
            # material entry-day move showing up in the strategy's own
            # day-return = the equity clock started ON the decision bar
            if abs(move) > tol and abs(sr) > tol and abs(sr - move) < tol:
                problems.append(
                    f"{c['engine']}/{name} {getattr(d, 'date', lambda: d)()}: "
                    f"equity series credits the entry day "
                    f"(strategy {sr:+.2%} ≈ price {move:+.2%}) — {LOOKAHEAD_FIX}"
                )
    return problems


def gc_has_power(weight: float, move: float, tol: float = DEFAULT_TOL) -> bool:
    """Would G-C's next_bar same-bar signature fire on an entry of this
    position weight and entry-day move? A same-bar clock at weight w credits
    w*move on the entry day, so the signature (|sr-move|<tol, |sr|>tol,
    |move|>tol) fires iff tol/w < |move| < tol/(1-w). That window is EMPTY
    for w<=0.5, bounded above at w=0.75, unbounded only at full weight. BOTH
    bars must clear: a full-weight entry on a sub-tol move has no power
    either. (addendum; the home of this function — it is
    a property of the contract signature, not of any one engine.)"""
    if weight <= 0.5 or abs(move) <= tol:
        return False
    lower = tol / weight
    upper = float("inf") if weight >= 1.0 else tol / (1.0 - weight)
    return lower < abs(move) < upper


def lookahead_power(c: dict, tol: float = DEFAULT_TOL) -> dict:
    """G-C detection power for a contract: how many of its trades sit on a
    decision bar where the canary COULD fire if the bug were present. A clean
    audit on zero powered trades is no evidence, so this
    is reported BESIDE every audit — the 'no power = no evidence' guard must
    be structural, not something each engine remembers to compute.

    Necessary-condition count, weight-agnostic — EXACT for full-weight
    long/flat engines (screener, rotator, satellite):
      · next_bar      — entry-day |move| > tol (a same-bar clock at full
        weight credits the whole move; below tol nothing is detectable at
        ANY weight, since the credited w*move <= move).
      · next_bar_open — entry-day |overnight gap| > tol (a prior-close fill
        shows only through a material gap).
      · same_bar      — n/a (declared, already ineligible for a verdict).
    Fractionally-sized engines (the regime backtester: 1.0/0.5/0.25) refine
    this per entry with gc_has_power — they alone know the applied weight,
    which the contract does not carry; there this count is an UPPER bound."""
    validate_contract(c)
    n_trades = sum(len(a["trades"]) for a in c["assets"].values())
    if c["accounting"] == "same_bar":
        return {"n_trades": n_trades, "n_powered": 0, "clean_is_evidence": False,
                "note": "same_bar declared — audit reports it as ineligible, "
                        "not clean; power n/a."}
    open_fill = c["accounting"] == "next_bar_open"
    powered = 0
    for a in c["assets"].values():
        price_ret = a["close"].pct_change()
        gap = ((a["open"] - a["close"].shift(1)) / a["close"].shift(1)) \
            if open_fill else None
        exit_dates = {t["exit_date"] for t in a["trades"]}
        for t in a["trades"]:
            d = t["entry_date"]
            # same-day exit->re-entry can't distinguish the two clocks, so it
            # carries no power either (mirrors audit_lookahead's skip).
            if d in exit_dates or d not in a["close"].index:
                continue
            signal = gap.loc[d] if open_fill else price_ret.loc[d]
            if pd.notna(signal) and abs(float(signal)) > tol:
                powered += 1
    has = powered > 0
    kind = "material overnight gap" if open_fill else "material entry-day move"
    return {
        "n_trades": n_trades, "n_powered": powered, "clean_is_evidence": has,
        "note": (f"G-C could fire on {powered}/{n_trades} trades "
                 f"(needs a {kind} > {tol:.0%}); a clean result on 0 powered "
                 f"trades is no evidence."
                 + ("" if has else " CLEAN HERE IS NOT EVIDENCE.")),
    }


def audit_and_report(c: dict, quiet_when_clean: bool = False) -> bool:
    """Convenience wrapper for engines' inline use: prints one line when
    clean, every violation when not — power reported on BOTH paths so a
    'clean' line can never be read without its detection power.
    Returns True when clean."""
    problems = audit_lookahead(c)
    pw = lookahead_power(c)
    n_trades = pw["n_trades"]
    powered = pw["n_powered"]
    if not problems:
        if not quiet_when_clean:
            evid = "" if pw["clean_is_evidence"] else " \033[33m— NO POWER, not evidence\033[0m"
            print(f"  G-C lookahead audit [{c['engine']}]: clean "
                  f"({n_trades} trades, {powered} powered, {len(c['assets'])} "
                  f"assets, accounting={c['accounting']}){evid}")
        return True
    print(f"  \033[31mG-C lookahead audit [{c['engine']}]: "
          f"{len(problems)} violation(s)\033[0m ({powered}/{n_trades} powered)")
    for p in problems[:10]:
        print(f"    ✗ {p}")
    if len(problems) > 10:
        print(f"    … {len(problems) - 10} more")
    return False


# ------------------------------------------- G-F: signal-timing canary ---

SIGNAL_TIMING_FIX = (
    "the signal consumed future data (the HMM gate-lag class, Harness "
    "design). Fix: compute the decision at t from its allowed window "
    "only — .shift(1) an applied gate/label series, and fit/normalize on "
    "the expanding window, never the full sample."
)

_CORRUPTIONS = ("nan", "x10", "shuffle")  # each catches different leaks


def _corrupt_tail(data, boundary_pos: int, mode: str):
    """Return a copy of data (Series or DataFrame) with every row strictly
    after boundary_pos corrupted. Index is preserved — only values change,
    so a leak-free signal computes an identical prefix."""
    import numpy as np
    out = data.copy()
    n = len(out)
    if boundary_pos + 1 >= n:
        return out
    if mode == "nan":
        out.iloc[boundary_pos + 1:] = float("nan")
    elif mode == "x10":
        out.iloc[boundary_pos + 1:] = out.iloc[boundary_pos + 1:] * 10.0
    elif mode == "shuffle":
        rng = np.random.default_rng(11)
        tail = out.iloc[boundary_pos + 1:]
        perm = rng.permutation(len(tail))
        out.iloc[boundary_pos + 1:] = tail.values[perm]
    else:
        raise ValueError(f"unknown corruption mode {mode!r}")
    return out


def audit_signal_timing(signal_fn, data, *, decision_lag: int = 0,
                        engine: str = "signal",
                        at_fractions=(0.35, 0.55, 0.75, 0.92)) -> list[str]:
    """The G-F canary. Returns [] when clean; each
    violation is one teach-the-fix line.

    signal_fn: callable(data) -> pd.Series aligned to data.index — the
      decision value per bar, recomputed from scratch on whatever it's given.
    data: pd.Series or pd.DataFrame the signal consumes (prices, ohlcv…).
    decision_lag: 0 = the value at bar t may use data up to and including t
      (decide on t's close, trade t+1 — the standard honest convention);
      1 = the value at t may only use data up to t-1 (an APPLIED gate/label
      series after its .shift(1)). The corruption boundary sits at
      t - decision_lag; anything beyond it is data the signal must not see.

    For several decision bars t spanning the series, every corruption of the
    forbidden region must leave the signal at all bars <= t bitwise
    unchanged — any difference means the signal referenced data beyond its
    decision bar."""
    base = signal_fn(data)
    if not isinstance(base, pd.Series) or not base.index.equals(data.index):
        raise ValueError(
            f"{engine}: signal_fn must return a pd.Series on data's index — "
            f"the canary compares prefixes bar-by-bar."
        )
    problems: list[str] = []
    n = len(data)
    positions = sorted({max(int(n * f), decision_lag + 1) for f in at_fractions})
    for pos in positions:
        if pos >= n:
            continue
        boundary = pos - decision_lag
        for mode in _CORRUPTIONS:
            pert = signal_fn(_corrupt_tail(data, boundary, mode))
            a, b = base.iloc[:pos + 1], pert.iloc[:pos + 1]
            if not a.equals(b):
                diff = a.ne(b) & ~(a.isna() & b.isna())
                first = diff[diff].index[0] if diff.any() else a.index[pos]
                problems.append(
                    f"{engine}: signal at {first} changed when data after "
                    f"{data.index[boundary]} was corrupted ({mode}, "
                    f"decision_lag={decision_lag}) — {SIGNAL_TIMING_FIX}"
                )
                break  # one mode per bar is proof enough; keep output short
    return problems


# ------------------------------------------------------------- selftest ---

def _synthetic_prices() -> pd.Series:
    """120 flat noisy days, then an engineered +8% signal-day shock, then a
    mild drift. Any trend engine entering on the shock day gives the canary
    a decision bar whose move is unmistakably material."""
    import numpy as np
    idx = pd.date_range("2024-01-01", periods=180, freq="B")
    rng = np.random.default_rng(7)
    px = [100.0]
    for i in range(1, 180):
        if i == 120:
            px.append(px[-1] * 1.08)          # the signal-day shock
        else:
            # mild DOWN-drift so the shock day is the first 20d-high break —
            # an up-drifting warmup breaks highs on small-move days and hands
            # the reference engine an immaterial first entry (found by this
            # selftest's own first failure)
            px.append(px[-1] * (1 - 0.001 + 0.002 * rng.standard_normal()))
    return pd.Series(px, index=idx, name="close")


def _reference_engine(close: pd.Series, *, buggy_same_bar: bool) -> dict:
    """Minimal 20-day-high breakout engine emitting the contract. The buggy
    variant starts the equity clock ON the entry bar while still CLAIMING
    next_bar — exactly the screener's pre-2026-07-14 defect."""
    hi20 = close.rolling(20).max().shift(1)
    moves = close.pct_change()
    # genuine breakout signals whose decision-bar move is material — the
    # case the canary exists for; immaterial entries can't distinguish the
    # two accounting clocks and prove nothing either way
    entry_days = close.index[(close > hi20) & (moves.abs() > 0.05)]
    if len(entry_days) == 0:
        raise AssertionError("selftest data produced no material-move entries "
                             "— synthetic path must trigger the reference engine")
    d = entry_days[0]
    pos = close.index.get_loc(d)
    exit_d = close.index[min(pos + 15, len(close) - 1)]
    trades = [{"entry_date": d, "entry_price": float(close.loc[d]),
               "exit_date": exit_d, "exit_price": float(close.loc[exit_d])}]
    start = pos if buggy_same_bar else pos + 1
    in_trade = pd.Series(False, index=close.index)
    in_trade[(close.index >= close.index[start]) & (close.index <= exit_d)] = True
    strat = close.pct_change().fillna(0.0).where(in_trade, 0.0)
    return make_contract("selftest-ref", "next_bar",
                         {"SYN": {"close": close, "trades": trades,
                                  "daily_strategy_returns": strat}})


def _reference_open_engine(*, buggy_gap_capture: bool) -> dict:
    """Minimal open-fill engine emitting the next_bar_open contract. The
    fill day carries an engineered +6% overnight gap with a small (+1%)
    intraday move, so the two fill clocks are unmistakable: a correct
    engine fills at the day's OPEN and earns only open→close; the buggy
    variant fills at the prior close — exactly the runner-class defect the
    G-C extension exists for."""
    idx = pd.date_range("2024-01-01", periods=40, freq="B")
    close = pd.Series(100.0, index=idx)
    open_ = close.shift(1).fillna(100.0)          # zero-gap baseline
    d, x = idx[20], idx[30]
    open_.loc[d] = 106.0                          # +6% overnight gap
    close.loc[close.index >= d] = 107.06          # +1% intraday, then flat
    fill = float(close.loc[idx[19]]) if buggy_gap_capture else float(open_.loc[d])
    strat = pd.Series(0.0, index=idx)
    strat.loc[d] = (close.loc[d] - fill) / close.loc[idx[19]]
    trades = [{"entry_date": d, "entry_price": fill,
               "exit_date": x, "exit_price": float(close.loc[x])}]
    return make_contract("selftest-openfill", "next_bar_open",
                         {"SYN": {"close": close, "open": open_,
                                  "trades": trades,
                                  "daily_strategy_returns": strat}})


def selftest() -> int:
    close = _synthetic_prices()

    correct = _reference_engine(close, buggy_same_bar=False)
    ok_problems = audit_lookahead(correct)
    assert ok_problems == [], f"correct next-bar engine flagged: {ok_problems}"

    buggy = _reference_engine(close, buggy_same_bar=True)
    bad_problems = audit_lookahead(buggy)
    assert bad_problems, "canary MISSED the same-bar bug — the test of the test failed"
    assert "BRK-20 artifact" in bad_problems[0] and "entry_date+1" in bad_problems[0]

    declared = dict(buggy, accounting="same_bar")
    sb = audit_lookahead(declared)
    assert sb and "cannot feed a a graded verdict" in sb[0]

    # ---- power reporting: the shipped 'clean' must carry its
    # detection power. The correct engine's entry is the +8% shock day, so it
    # IS powered; an all-immaterial contract audits clean but with zero power,
    # and that must read as 'no evidence', not a pass.
    pw = lookahead_power(correct)
    assert pw["n_powered"] >= 1 and pw["clean_is_evidence"], \
        f"material-move entry read as unpowered: {pw}"
    flat = close * 0 + 100.0                       # dead-flat: no material move
    powerless = _reference_engine(close, buggy_same_bar=False)
    powerless["assets"]["SYN"]["close"] = flat
    powerless["assets"]["SYN"]["daily_strategy_returns"] = flat.pct_change().fillna(0.0)
    pw0 = lookahead_power(powerless)
    assert pw0["n_powered"] == 0 and not pw0["clean_is_evidence"] \
        and "NOT EVIDENCE" in pw0["note"], f"powerless contract mislabeled: {pw0}"
    assert audit_lookahead(powerless) == [], "flat engine should audit clean"
    # gc_has_power boundary: empty window at/below half weight, open at full
    assert not gc_has_power(0.5, 0.10) and not gc_has_power(0.25, 0.10)
    assert gc_has_power(1.0, 0.08) and not gc_has_power(1.0, 0.01)

    try:
        make_contract("x", "creative_accounting", {})
        raise AssertionError("invalid accounting mode accepted")
    except ValueError:
        pass

    # ---- next_bar_open battery: correct open-fill engine passes;
    # the planted prior-close fill (gap capture) fails; missing open rejects
    ok_open = audit_lookahead(_reference_open_engine(buggy_gap_capture=False))
    assert ok_open == [], f"correct open-fill engine flagged: {ok_open}"
    bad_open = audit_lookahead(_reference_open_engine(buggy_gap_capture=True))
    assert bad_open, "canary MISSED the planted gap-capture bug"
    assert "overnight gap" in bad_open[0] and "never the signal bar's close" in bad_open[0]
    try:
        c_no_open = _reference_open_engine(buggy_gap_capture=False)
        del c_no_open["assets"]["SYN"]["open"]
        validate_contract(c_no_open)
        raise AssertionError("next_bar_open contract without open accepted")
    except ValueError:
        pass

    # marginal-gap geometry (the test #18/TRGP 2022-07-05 false positive,
    # replanted): |gap| barely over tol, small intraday move — a correct
    # open-fill return sits within tol of the full move by arithmetic, but
    # it is CLOSER to the open→close remainder and must stay clean
    idx_m = pd.date_range("2024-06-03", periods=6, freq="B")
    close_m = pd.Series([100.0, 100.0, 96.66, 96.66, 96.66, 96.66], index=idx_m)
    open_m = close_m.shift(1).fillna(100.0)
    open_m.iloc[2] = 97.95                      # -2.05% gap, -1.32% intraday
    d_m = idx_m[2]
    strat_m = pd.Series(0.0, index=idx_m)
    strat_m.loc[d_m] = (96.66 - 97.95 * 1.001) / 100.0
    marginal = make_contract("selftest-marginal-gap", "next_bar_open",
                             {"SYN": {"close": close_m, "open": open_m,
                                      "daily_strategy_returns": strat_m,
                                      "trades": [{"entry_date": d_m,
                                                  "entry_price": 97.95 * 1.001,
                                                  "exit_date": idx_m[5],
                                                  "exit_price": 96.66}]}})
    mg = audit_lookahead(marginal)
    assert mg == [], f"marginal-gap open fill false-positived: {mg}"

    # ---- G-F battery: correct rolling signal passes; the planted
    # HMM-style gate-lag bug and a full-sample normalization leak fail ----

    def ma_trend(px: pd.Series) -> pd.Series:
        # honest: the value at t reads closes <= t only (decision_lag=0)
        return (px.rolling(10).mean() > px.rolling(30).mean()).astype(float)

    ok = audit_signal_timing(ma_trend, close, decision_lag=0, engine="selftest-ma")
    assert ok == [], f"correct rolling signal flagged: {ok}"

    def gate_lag_bug(px: pd.Series) -> pd.Series:
        # the 2026-07-16 bug, replanted: the label at t keys on t's own
        # close, but the series claims to be the APPLIED gate (lag=1)
        return (px > px.rolling(20).mean()).astype(float)

    bad = audit_signal_timing(gate_lag_bug, close, decision_lag=1,
                              engine="selftest-gatelag")
    assert bad, "G-F canary MISSED the planted gate-lag bug"
    assert "gate-lag class" in bad[0] and ".shift(1)" in bad[0]

    fixed = audit_signal_timing(lambda px: gate_lag_bug(px).shift(1).fillna(0.0),
                                close, decision_lag=1, engine="selftest-gatelag-fixed")
    assert fixed == [], f"the .shift(1) fix still flagged: {fixed}"

    def zscore_leak(px: pd.Series) -> pd.Series:
        # full-sample normalization: every bar reads the whole panel's stats
        return (px - px.mean()) / px.std()

    bad_z = audit_signal_timing(zscore_leak, close, decision_lag=0,
                                engine="selftest-zscore")
    assert bad_z, "G-F canary MISSED the full-sample normalization leak"

    print("equity_contract selftest: G-C catches the planted same-bar bug, "
          "passes the correct engine, rejects undeclared accounting; "
          "reports detection power (clean on 0 powered = no "
          "evidence); next_bar_open catches the planted gap-capture fill, "
          "passes the open-fill engine, rejects a contract without opens; "
          "G-F catches the planted gate-lag and full-sample-normalization "
          "leaks, passes the honest rolling signal and the .shift(1) fix")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    print(__doc__)
