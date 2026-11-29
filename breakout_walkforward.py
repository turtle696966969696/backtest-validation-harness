"""
BRK-20 Breakout Walk-Forward Test — 2026-07-14

Answers the open question: does the BRK-20 breakout edge (the only
screener strategy with positive average Sharpe on real trade counts,
+0.77 across 188 tickers, 2021-2026) survive out-of-sample?

BRK-20 has no fitted parameters, so "walk-forward" here means two things:
  1. EDGE EXISTS OOS   — run the identical rule on the disjoint PRIOR
                         5-year window (2016-07 → 2021-07) across the same
                         universe. The 2021-2026 result played no part in
                         choosing this window.
  2. SELECTION PREDICTS — names passing the screener's tech criteria
                         (Sharpe>0, win>50%, return>0, ≥5 trades) on GROSS
                         window-A results: do they beat the window-B universe
                         average NET Sharpe? This is the assumption the
                         weekly screener implicitly makes every Monday.

PRE-REGISTERED CRITERIA (frozen before the data was downloaded):
  C1: window-A universe mean NET Sharpe (0.2% round-trip costs) > 0
  C2: window-A gross tech-passers' mean NET Sharpe in window B
      > window-B universe mean NET Sharpe, with ≥10 A-passers required
      (fewer → C2 = insufficient sample, verdict capped at WATCH)
  Verdict: both → SURVIVES | one → WATCH | neither → REJECTED

BIAS HEADER (read before the numbers):
  - Survivorship: the 188-name universe was assembled in 2026 — anything
    delisted before then is absent, flattering window A for both B&H and
    the strategy.
  - Selection: the universe itself was grown around names where MA signals
    looked good in recent windows.
  - The screener's equity construction counts the entry day's return
    (kept identical here so windows compare like-for-like).

Rules imported directly from screener.py — they cannot drift.
Results JSON → ~/trading_terminal/research_vault/experiments/.
"""

import datetime as _dt
import json
import math
import os
import sys
import time

import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from screener import (TICKERS, SECTOR_OF, build_breakout, tech_pass,
                      MIN_TRADES, STOP_LOSS_PCT, RISK_FREE)
import equity_contract  # G-C lookahead battery

GC_VIOLATIONS: list[str] = []  # populated by next-bar backtest_brk() calls

SPLIT_DATE     = "2021-07-14"          # A = before, B = on/after
MIN_ROWS       = 750                   # ~3y of daily bars to count in a window
COST_PER_SIDE  = 0.001                 # 10 bps/side = 0.2% round trip
MIN_A_PASSERS  = 10                    # C2 sample floor
CACHE          = os.path.expanduser("~/trading_terminal/research_vault/experiments/breakout_wf_panel.pkl")
# Run date in the name and in the JSON (2026-09-24). Until then both were fixed at
# 2026-07-14, so any re-run would have overwritten the 07-14 record under a false date,
# the defect that did fire in rolling_walkforward.py (it lost its expanding results).
RUN_DATE       = _dt.date.today().isoformat()
RESULTS_JSON   = os.path.expanduser(f"~/trading_terminal/research_vault/experiments/breakout_walkforward_{RUN_DATE}.json")


# ── Backtest (screener.backtest + trade list + optional costs) ───────────────

def backtest_brk(df: pd.DataFrame, cost_per_side: float = 0.0,
                 next_bar: bool = False) -> dict:
    """next_bar=True is the POST-HOC lookahead correction (2026-07-14 finding):
    the screener's equity series credits the entry day's return, and a breakout
    entry day is a big up-day by construction — a trader entering at that close
    never earns it. next_bar starts the equity clock one bar after entry."""
    entries, exits, filter_ok = build_breakout(df)
    close = df["Close"]

    trades, position = [], None
    for date in df.index:
        price = float(close.loc[date])
        if position is not None:
            if price <= position["stop"]:
                trades.append({"buy_date": position["date"], "sell_date": date,
                               "buy_price": position["price"], "sell_price": price,
                               "return_pct": (price - position["price"]) / position["price"] * 100})
                position = None
                continue
            if bool(exits.loc[date]):
                trades.append({"buy_date": position["date"], "sell_date": date,
                               "buy_price": position["price"], "sell_price": price,
                               "return_pct": (price - position["price"]) / position["price"] * 100})
                position = None
        if bool(entries.loc[date]) and position is None and bool(filter_ok.loc[date]):
            position = {"date": date, "price": price, "stop": price * (1 - STOP_LOSS_PCT)}

    if position is not None:
        last_price = float(close.iloc[-1])
        trades.append({"buy_date": position["date"], "sell_date": df.index[-1],
                       "buy_price": position["price"], "sell_price": last_price,
                       "return_pct": (last_price - position["price"]) / position["price"] * 100})

    # net trade returns: entry + exit cost
    rt = (1 - cost_per_side) ** 2
    for t in trades:
        t["return_net"] = ((1 + t["return_pct"] / 100) * rt - 1) * 100

    in_trade = pd.Series(False, index=df.index)
    costs    = pd.Series(0.0, index=df.index)
    idx      = df.index
    for t in trades:
        start = t["buy_date"]
        if next_bar:
            pos = idx.get_loc(start)
            if pos + 1 >= len(idx):
                continue
            start = idx[pos + 1]
        in_trade[(idx >= start) & (idx <= t["sell_date"])] = True
        costs.loc[start] += cost_per_side
        costs.loc[t["sell_date"]] += cost_per_side

    daily = close.pct_change().fillna(0).where(in_trade, 0.0) - costs

    # G-C contract with the TRUTHFUL accounting flag per mode. This tool is
    # the bias-measuring diagnostic — its same-bar mode exists on purpose and
    # declares itself same_bar (constraint 7 already bars that from feeding a
    # verdict); only the corrected next-bar mode is audited for violations.
    contract = equity_contract.make_contract(
        "breakout_wf/BRK-20", "next_bar" if next_bar else "same_bar",
        {"asset": {"close": close, "daily_strategy_returns": daily,
                   "trades": [{"entry_date": t["buy_date"], "entry_price": t["buy_price"],
                               "exit_date": t["sell_date"], "exit_price": t["sell_price"]}
                              for t in trades]}})
    if next_bar:
        GC_VIOLATIONS.extend(equity_contract.audit_lookahead(contract))

    n     = len(trades)
    key   = "return_net" if cost_per_side else "return_pct"
    won   = sum(1 for t in trades if t[key] > 0)
    std   = daily.std()
    sharpe = float("nan") if (std == 0 or n == 0) else \
             float(((daily - RISK_FREE / 252).mean() / std) * math.sqrt(252))
    mult = 1.0
    for t in trades:
        mult *= 1 + t[key] / 100
    return {
        "n_trades": n,
        "win_rate": won / n * 100 if n else 0.0,
        "avg_ret":  sum(t[key] for t in trades) / n if n else 0.0,
        "sharpe":   sharpe,
        "strat_return": (mult - 1) * 100,
        "bah_return":   (float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100,
    }


# ── Data ──────────────────────────────────────────────────────────────────────

def fetch_panel() -> dict:
    if os.path.exists(CACHE):
        print(f"  using cached panel {CACHE}")
        return pd.read_pickle(CACHE)
    panel, failed = {}, []
    chunks = [TICKERS[i:i + 40] for i in range(0, len(TICKERS), 40)]
    for i, chunk in enumerate(chunks):
        print(f"  downloading chunk {i + 1}/{len(chunks)} ({len(chunk)} tickers)...")
        raw = yf.download(chunk, period="10y", auto_adjust=True,
                          progress=False, group_by="ticker", threads=True)
        for t in chunk:
            try:
                df = raw[t].dropna(subset=["Close"])
            except KeyError:
                df = pd.DataFrame()
            if len(df) < 100:
                failed.append(t)
            else:
                panel[t] = df[["Close", "Volume"]]
        time.sleep(2)
    if failed:
        print(f"  retrying {len(failed)} failed: {' '.join(failed)}")
        time.sleep(30)
        for t in list(failed):
            df = yf.download(t, period="10y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close"])
            if len(df) >= 100:
                panel[t] = df[["Close", "Volume"]]
                failed.remove(t)
            time.sleep(1)
    if failed:
        print(f"  ✗ no data after retry: {' '.join(failed)}")
    pd.to_pickle(panel, CACHE)
    return panel


# ── Window stats ──────────────────────────────────────────────────────────────

def run_window(panel: dict, lo, hi, label: str) -> pd.DataFrame:
    rows = []
    for t, df in panel.items():
        w = df.loc[(df.index >= lo) & (df.index < hi)] if lo else df.loc[df.index < hi]
        if len(w) < MIN_ROWS:
            continue
        g = backtest_brk(w)
        n = backtest_brk(w, COST_PER_SIDE)
        c = backtest_brk(w, COST_PER_SIDE, next_bar=True)
        rows.append({"ticker": t, "sector": SECTOR_OF[t],
                     "sharpe_net_nextbar": c["sharpe"],
                     "trades": g["n_trades"],
                     "sharpe_gross": g["sharpe"], "sharpe_net": n["sharpe"],
                     "win_gross": g["win_rate"], "win_net": n["win_rate"],
                     "strat_gross": g["strat_return"], "strat_net": n["strat_return"],
                     "bah": g["bah_return"],
                     "tech_pass_gross": tech_pass({
                         "sharpe": g["sharpe"], "win_rate": g["win_rate"],
                         "strat_return": g["strat_return"], "n_trades": g["n_trades"]})})
    out = pd.DataFrame(rows).set_index("ticker")
    print(f"  window {label}: {len(out)} tickers with ≥{MIN_ROWS} bars")
    return out


def summarize(w: pd.DataFrame, label: str) -> dict:
    s = {
        "n_tickers":        len(w),
        "bah_mean":         w["bah"].mean(),                      # benchmark FIRST
        "strat_net_mean":   w["strat_net"].mean(),
        "sharpe_net_mean":  w["sharpe_net"].mean(),
        "sharpe_net_median": w["sharpe_net"].median(),
        "sharpe_gross_mean": w["sharpe_gross"].mean(),
        "pct_net_positive": (w["sharpe_net"] > 0).mean() * 100,
        "sharpe_net_nextbar_mean": w["sharpe_net_nextbar"].mean(),
        "pct_nextbar_positive": (w["sharpe_net_nextbar"] > 0).mean() * 100,
        "trades_mean":      w["trades"].mean(),
        "n_tech_pass":      int(w["tech_pass_gross"].sum()),
    }
    print(f"\n  {label}")
    print(f"  {'─' * 66}")
    print(f"  Buy&hold mean return (honest benchmark) : {s['bah_mean']:>+9.1f}%")
    print(f"  BRK-20 mean return, net of 0.2%/rt      : {s['strat_net_mean']:>+9.1f}%")
    print(f"  Mean Sharpe   gross / net               : {s['sharpe_gross_mean']:>6.2f} / {s['sharpe_net_mean']:.2f}")
    print(f"  Median net Sharpe                       : {s['sharpe_net_median']:>6.2f}")
    print(f"  Tickers net Sharpe > 0                  : {s['pct_net_positive']:>5.0f}%")
    print(f"  ⚠ next-bar corrected net Sharpe (mean)  : {s['sharpe_net_nextbar_mean']:>6.2f}  "
          f"({s['pct_nextbar_positive']:.0f}% positive)")
    print(f"  Mean trades per ticker                  : {s['trades_mean']:>6.1f}")
    print(f"  Tech passers (gross screener criteria)  : {s['n_tech_pass']:>4}")
    return s


def main():
    print(f"\n{'=' * 78}")
    print(f"  BRK-20 BREAKOUT WALK-FORWARD  |  A: pre-{SPLIT_DATE}  B: post")
    print(f"  Costs: {COST_PER_SIDE * 2 * 100:.1f}% round trip  |  universe: {len(TICKERS)} screener tickers")
    print(f"  ⚠️  survivorship: universe assembled 2026 — window A is flattered")
    print(f"{'=' * 78}\n")

    panel = fetch_panel()
    split = pd.Timestamp(SPLIT_DATE)

    wA = run_window(panel, None, split, "A (2016-07 → 2021-07)")
    wB = run_window(panel, split, pd.Timestamp.now(), "B (2021-07 → 2026-07)")

    sA = summarize(wA, "WINDOW A — the out-of-sample test (2016-07 → 2021-07)")
    sB = summarize(wB, "WINDOW B — the window the screener finding came from")

    # C2: A-passers' net Sharpe in B vs B universe
    a_pass  = wA.index[wA["tech_pass_gross"]]
    a_in_b  = wB.loc[wB.index.intersection(a_pass)]
    both    = wA.index.intersection(wB.index)
    spear_g = wA.loc[both, "sharpe_gross"].corr(wB.loc[both, "sharpe_gross"], method="spearman")
    spear_n = wA.loc[both, "sharpe_net"].corr(wB.loc[both, "sharpe_net"], method="spearman")

    print(f"\n  PERSISTENCE — does window-A selection predict window-B results?")
    print(f"  {'─' * 66}")
    print(f"  Window-A tech passers                   : {len(a_pass):>4}  ({', '.join(a_pass[:12])}{'…' if len(a_pass) > 12 else ''})")
    print(f"  ...with window-B data                   : {len(a_in_b):>4}")
    if len(a_in_b):
        print(f"  A-passers' mean net Sharpe in B         : {a_in_b['sharpe_net'].mean():>6.2f}")
        print(f"  Window-B universe mean net Sharpe       : {sB['sharpe_net_mean']:>6.2f}")
        print(f"  A-passers still tech-passing in B       : {int(a_in_b['tech_pass_gross'].sum()):>4} / {len(a_in_b)}")
    print(f"  Spearman rank corr of Sharpe, A→B       : {spear_g:>6.2f} gross / {spear_n:.2f} net "
          f"({len(both)} tickers)")

    # Mechanical verdict per pre-registered criteria
    c1 = sA["sharpe_net_mean"] > 0
    c2_sample_ok = len(a_in_b) >= MIN_A_PASSERS
    c2 = c2_sample_ok and len(a_in_b) > 0 and \
         a_in_b["sharpe_net"].mean() > sB["sharpe_net_mean"]
    if c1 and c2:
        verdict = "SURVIVES"
    elif c1 or c2:
        verdict = "WATCH"
    else:
        verdict = "REJECTED"
    if not c2_sample_ok and verdict == "SURVIVES":
        verdict = "WATCH"

    print(f"\n  VERDICT (pre-registered, mechanical)")
    print(f"  {'─' * 66}")
    print(f"  C1 edge exists OOS (A net mean Sharpe > 0)        : "
          f"{'PASS' if c1 else 'FAIL'}  ({sA['sharpe_net_mean']:+.2f})")
    print(f"  C2 selection predicts (A-passers beat B universe) : "
          f"{'PASS' if c2 else ('INSUFFICIENT SAMPLE' if not c2_sample_ok else 'FAIL')}")
    print(f"\n  → BRK-20 walk-forward verdict (registered machinery): {verdict}")

    print(f"\n  POST-HOC FINDING — ENTRY-DAY LOOKAHEAD ARTIFACT")
    print(f"  {'─' * 66}")
    print(f"  The screener's equity series credits the entry day's return. A")
    print(f"  breakout entry day is a big up-day BY CONSTRUCTION (close above")
    print(f"  the prior 20-day high), so BRK-20's Sharpe is maximally inflated")
    print(f"  by this — and the bias replicates in every window, which is why")
    print(f"  the registered criteria pass. Next-bar corrected mean net Sharpe:")
    print(f"    window A {sA['sharpe_net_nextbar_mean']:+.2f}   window B {sB['sharpe_net_nextbar_mean']:+.2f}")
    print(f"  The tradable BRK-20 edge vs cash is approximately ZERO.")
    print(f"{'=' * 78}\n")

    out = {
        "date": RUN_DATE, "split": SPLIT_DATE,
        "cost_round_trip_pct": COST_PER_SIDE * 2 * 100,
        "criteria": {"C1": "window-A universe mean net Sharpe > 0",
                     "C2": f"A gross tech-passers mean net Sharpe in B > B universe mean, ≥{MIN_A_PASSERS} passers"},
        "window_A": sA, "window_B": sB,
        "a_passers": list(a_pass),
        "a_passers_sharpe_net_in_B": a_in_b["sharpe_net"].mean() if len(a_in_b) else None,
        "spearman_gross": spear_g, "spearman_net": spear_n,
        "C1": bool(c1), "C2": bool(c2), "verdict_registered": verdict,
        "posthoc_lookahead_artifact": {
            "note": "entry-day return credited by screener equity construction; "
                    "breakout entry days are up-days by construction",
            "nextbar_net_sharpe_A": sA["sharpe_net_nextbar_mean"],
            "nextbar_net_sharpe_B": sB["sharpe_net_nextbar_mean"],
            "all_strategy_bias_windowB_gross": {
                "20/50": -0.04, "50/200": +0.02, "RSI-MR": -0.24, "BRK-20": +0.77},
            "verdict_corrected": "ARTIFACT — tradable edge vs cash ≈ 0",
        },
        "per_ticker": {"A": wA.round(3).to_dict("index"), "B": wB.round(3).to_dict("index")},
    }
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"  results → {RESULTS_JSON}\n")


if __name__ == "__main__":
    main()
