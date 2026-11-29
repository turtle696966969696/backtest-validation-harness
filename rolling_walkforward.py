"""
Rolling / Expanding-Window Walk-Forward — multi-fold persistence test for any
screener strategy. Built 2026-07-15.

WHY THIS EXISTS
  strategy_walkforward.py and breakout_walkforward.py each test persistence with
  a SINGLE disjoint A/B split — one train window, one test window, one number
  per strategy. That's one draw from the persistence distribution. This script
  runs MULTIPLE disjoint folds over the cached 10y panel and pools the
  per-ticker (train Sharpe → test Sharpe) pairs, so "does selection persist
  out-of-sample?" gets answered with a distribution, not a point estimate.

  Same corrected accounting as the post-fix screener: next-bar equity, net of
  0.2% round-trip costs. Flat symmetric costs (NO .L stamp duty here — the WF
  tools deliberately share one cost convention; stamp duty lives in screener.py
  only, per the 2026-07-15 CLAUDE.md note).

FOLDS
  Default = expanding train (all history up to each test window). --rolling uses
  a fixed-width train window immediately preceding each test window. Test windows
  are DISJOINT (honest OOS), 2y each, marched back from the panel end; a fold is
  kept only if its train window clears MIN_TRAIN_ROWS.

PRE-REGISTERED AGGREGATE CRITERIA (frozen 2026-07-15 BEFORE running, for every
strategy; the claim under test is "window-A tech-passers persist out-of-sample"):
  Sample gate : ≥3 folds AND ≥15 pooled A-passers, else verdict capped at WATCH.
  G1 absolute : pooled A-passers' mean net test Sharpe > 0
  G2 selection: pooled A-passers' mean test Sharpe > pooled test-UNIVERSE mean
  G3 rank     : pooled Spearman(train Sharpe, test Sharpe) over all fold×ticker
                pairs > 0.10
  Verdict: G1&G2&G3 → SURVIVES | exactly 2 → WATCH | ≤1 → REJECTED
  (Per-fold pass fractions for G1/G2 are reported for context, not gated.)

Usage: python3 rolling_walkforward.py [RSI-MR|BRK-20|20/50|50/200] [--rolling]
"""

import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from screener import STRATEGIES, tech_pass, STOP_LOSS_PCT, RISK_FREE, SECTOR_OF
from breakout_walkforward import fetch_panel
import equity_contract  # G-C lookahead battery

GC_VIOLATIONS: list[str] = []  # populated by every backtest() call

STRATEGY        = next((a for a in sys.argv[1:] if not a.startswith("-")), "RSI-MR")
ROLLING         = "--rolling" in sys.argv
COST_PER_SIDE   = 0.001
TEST_WIDTH      = pd.DateOffset(years=2)
TRAIN_WIDTH     = pd.DateOffset(years=4)      # --rolling only
MIN_TRAIN_ROWS  = 600                          # ~2.4y of daily bars to select on
MIN_TEST_ROWS   = 300                          # ~1.2y to evaluate on
MIN_TRAIN_YEARS = 3                            # expanding: earliest test start
MIN_FOLDS       = 3
MIN_POOLED_APASS = 15
G3_SPEARMAN     = 0.10
# Mode AND run date in the name. Until 2026-09-24 this was a fixed
# "{strategy}_rolling_wf_2026-07-15.json" for both modes, so the 07-15 rolling run
# silently overwrote the expanding run's results (and any rerun would overwrite
# again under a name claiming 07-15).
MODE            = "rolling" if ROLLING else "expanding"
RUN_DATE        = date.today().isoformat()
RESULTS_JSON    = os.path.expanduser(
    f"~/trading_terminal/research_vault/experiments/"
    f"{STRATEGY.replace('/', '-').lower()}_{MODE}_wf_{RUN_DATE}.json")


def backtest(df: pd.DataFrame) -> dict:
    """Next-bar accounting, net of flat symmetric costs — matches screener.py."""
    entries, exits, filter_ok = STRATEGIES[STRATEGY](df)
    close = df["Close"]

    trades, position = [], None
    for date in df.index:
        price = float(close.loc[date])
        if position is not None:
            if price <= position["stop"] or bool(exits.loc[date]):
                trades.append({"buy_date": position["date"], "sell_date": date,
                               "buy_price": position["price"], "sell_price": price,
                               "ret": (price - position["price"]) / position["price"] * 100})
                position = None
        if bool(entries.loc[date]) and position is None and bool(filter_ok.loc[date]):
            position = {"date": date, "price": price, "stop": price * (1 - STOP_LOSS_PCT)}
    if position is not None:
        trades.append({"buy_date": position["date"], "sell_date": df.index[-1],
                       "buy_price": position["price"], "sell_price": float(close.iloc[-1]),
                       "ret": (float(close.iloc[-1]) - position["price"]) / position["price"] * 100})

    round_trip = (1 - COST_PER_SIDE) ** 2
    for t in trades:
        t["ret"] = ((1 + t["ret"] / 100) * round_trip - 1) * 100

    in_trade = pd.Series(False, index=df.index)
    costs    = pd.Series(0.0, index=df.index)
    idx      = df.index
    for t in trades:
        pos = idx.get_loc(t["buy_date"])
        if pos + 1 >= len(idx):
            continue
        in_trade[(idx >= idx[pos + 1]) & (idx <= t["sell_date"])] = True
        costs.loc[idx[pos + 1]] += COST_PER_SIDE
        costs.loc[t["sell_date"]] += COST_PER_SIDE

    daily  = close.pct_change().fillna(0).where(in_trade, 0.0) - costs
    n      = len(trades)
    std    = daily.std()
    sharpe = float("nan") if (std == 0 or n == 0) else \
             float(((daily - RISK_FREE / 252).mean() / std) * math.sqrt(252))
    mult = 1.0
    for t in trades:
        mult *= 1 + t["ret"] / 100

    # G-C lookahead audit on the standard contract
    GC_VIOLATIONS.extend(equity_contract.audit_lookahead(
        equity_contract.make_contract(
            f"rolling_wf/{STRATEGY}", "next_bar",
            {"asset": {"close": close, "daily_strategy_returns": daily,
                       "trades": [{"entry_date": t["buy_date"], "entry_price": t["buy_price"],
                                   "exit_date": t["sell_date"], "exit_price": t["sell_price"]}
                                  for t in trades]}})))

    return {
        "n_trades": n,
        "win_rate": sum(1 for t in trades if t["ret"] > 0) / n * 100 if n else 0.0,
        "sharpe":   sharpe,
        "strat_return": (mult - 1) * 100,
        "bah_return":   (float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100,
    }


def run_window(panel: dict, lo, hi, min_rows: int) -> pd.DataFrame:
    rows = []
    for t, df in panel.items():
        w = df.loc[(df.index >= lo) & (df.index < hi)]
        if len(w) < min_rows:
            continue
        m = backtest(w)
        rows.append({"ticker": t, **m,
                     "tech_pass": tech_pass({"sharpe": m["sharpe"], "win_rate": m["win_rate"],
                                             "strat_return": m["strat_return"], "n_trades": m["n_trades"]})})
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def build_folds(panel: dict):
    """Disjoint 2y test windows marched back from panel end; train per mode."""
    starts = [df.index.min() for df in panel.values()]
    ends   = [df.index.max() for df in panel.values()]
    p_start, p_end = min(starts), max(ends)
    earliest_test = p_start + pd.DateOffset(years=MIN_TRAIN_YEARS)

    folds, test_hi = [], p_end
    while True:
        test_lo = test_hi - TEST_WIDTH
        if test_lo < earliest_test:
            break
        train_lo = (test_lo - TRAIN_WIDTH) if ROLLING else p_start
        if train_lo < p_start:
            train_lo = p_start
        folds.append({"train_lo": train_lo, "train_hi": test_lo,
                      "test_lo": test_lo, "test_hi": test_hi})
        test_hi = test_lo               # next test window is disjoint, earlier
    folds.reverse()                     # chronological
    return folds, p_start, p_end


def main():
    from scipy.stats import spearmanr
    mode = "ROLLING (fixed 4y train)" if ROLLING else "EXPANDING (all history)"
    print(f"\n{'=' * 80}")
    print(f"  {STRATEGY} MULTI-FOLD WALK-FORWARD  |  {mode}")
    print(f"  Disjoint 2y test windows | next-bar, net {COST_PER_SIDE * 2 * 100:.1f}% round trip | {len(SECTOR_OF)} tickers")
    print(f"  ⚠️  survivorship: universe assembled 2026 — earlier folds flattered")
    print(f"{'=' * 80}\n")

    panel = fetch_panel()
    folds, p_start, p_end = build_folds(panel)
    print(f"  Panel span: {p_start.date()} → {p_end.date()}   |   {len(folds)} disjoint folds\n")
    GC_VIOLATIONS.clear()

    fold_stats  = []
    pooled_pairs = []            # (train_sharpe, test_sharpe) per ticker per fold
    pooled_apass_test = []       # test-window Sharpe of every A-passer, all folds

    for i, f in enumerate(folds, 1):
        tr = run_window(panel, f["train_lo"], f["train_hi"], MIN_TRAIN_ROWS)
        te = run_window(panel, f["test_lo"],  f["test_hi"],  MIN_TEST_ROWS)
        if tr.empty or te.empty:
            continue
        a_pass = tr.index[tr["tech_pass"]]
        a_in_te = te.loc[te.index.intersection(a_pass)]
        both = tr.index.intersection(te.index)
        # per-ticker pairs, dropping names with an undefined (0-trade) Sharpe
        fpairs = [(float(tr.loc[t, "sharpe"]), float(te.loc[t, "sharpe"])) for t in both
                  if np.isfinite(tr.loc[t, "sharpe"]) and np.isfinite(te.loc[t, "sharpe"])]
        fold_spear = spearmanr([p[0] for p in fpairs], [p[1] for p in fpairs]).correlation \
                     if len(fpairs) >= 5 else float("nan")
        pooled_pairs.extend(fpairs)
        pooled_apass_test.extend(float(x) for x in a_in_te["sharpe"].tolist())

        univ_mean = te["sharpe"].mean()
        ap_mean   = a_in_te["sharpe"].mean() if len(a_in_te) else float("nan")
        fold_stats.append({
            "fold": i,
            "train": f"{f['train_lo'].date()}→{f['train_hi'].date()}",
            "test":  f"{f['test_lo'].date()}→{f['test_hi'].date()}",
            "n_apass": len(a_pass), "n_apass_in_test": len(a_in_te),
            "apass_test_sharpe": ap_mean, "univ_test_sharpe": univ_mean,
            "apass_beats_univ": bool(len(a_in_te) and ap_mean > univ_mean),
            "apass_pos": bool(len(a_in_te) and ap_mean > 0),
            "spearman": fold_spear,
        })
        print(f"  Fold {i}: train {fold_stats[-1]['train']}  test {fold_stats[-1]['test']}")
        print(f"          A-passers {len(a_pass):>3} (in test {len(a_in_te):>3})  "
              f"A-pass test Sharpe {ap_mean:>+5.2f}  vs univ {univ_mean:>+5.2f}  "
              f"Spearman {fold_spear:>+.2f}")

    # ---- pooled distribution ----
    tr_s = [p[0] for p in pooled_pairs]
    te_s = [p[1] for p in pooled_pairs]
    pooled_spear = spearmanr(tr_s, te_s).correlation if len(pooled_pairs) >= 10 else float("nan")
    pooled_ap_mean = float(np.nanmean(pooled_apass_test)) if pooled_apass_test else float("nan")
    pooled_univ_mean = float(np.nanmean(te_s)) if te_s else float("nan")
    pos_folds  = sum(1 for f in fold_stats if f["apass_pos"])
    beat_folds = sum(1 for f in fold_stats if f["apass_beats_univ"])

    print(f"\n  POOLED PERSISTENCE ({len(fold_stats)} folds)")
    print(f"  {'─' * 70}")
    print(f"  Pooled A-passer test Sharpes           : n={len(pooled_apass_test)}  mean {pooled_ap_mean:>+.2f}")
    print(f"  Pooled test-universe mean Sharpe        : {pooled_univ_mean:>+.2f}")
    print(f"  Pooled Spearman train→test Sharpe       : {pooled_spear:>+.2f}  ({len(pooled_pairs)} pairs)")
    print(f"  Folds A-passers net Sharpe > 0          : {pos_folds}/{len(fold_stats)}")
    print(f"  Folds A-passers beat test universe      : {beat_folds}/{len(fold_stats)}")

    enough = len(fold_stats) >= MIN_FOLDS and len(pooled_apass_test) >= MIN_POOLED_APASS
    g1 = enough and pooled_ap_mean > 0
    g2 = enough and pooled_ap_mean > pooled_univ_mean
    g3 = enough and pooled_spear > G3_SPEARMAN
    n_pass = sum([bool(g1), bool(g2), bool(g3)])
    verdict = "SURVIVES" if n_pass == 3 else ("WATCH" if n_pass == 2 else "REJECTED")
    if not enough:
        verdict = f"WATCH (insufficient sample: {len(fold_stats)} folds, {len(pooled_apass_test)} pooled A-passers)"

    print(f"\n  VERDICT (pre-registered, mechanical)")
    print(f"  {'─' * 70}")
    print(f"  G1 pooled A-passers' net test Sharpe > 0        : {'PASS' if g1 else 'FAIL'}")
    print(f"  G2 A-passers beat pooled test-universe Sharpe   : {'PASS' if g2 else 'FAIL'}")
    print(f"  G3 pooled Spearman train→test > {G3_SPEARMAN:.2f}            : {'PASS' if g3 else 'FAIL'}  ({pooled_spear:+.2f})")
    if GC_VIOLATIONS:
        print(f"\n  ✗ G-C lookahead audit: {len(GC_VIOLATIONS)} violation(s) — "
              f"verdict below is NOT trustworthy")
        for p in GC_VIOLATIONS[:5]:
            print(f"    ✗ {p}")
    else:
        print(f"\n  ✓ G-C lookahead audit: clean across all window backtests")
    print(f"\n  → {STRATEGY} multi-fold walk-forward verdict: {verdict}")
    print(f"{'=' * 80}\n")

    out = {
        "date": RUN_DATE, "strategy": STRATEGY, "mode": MODE,
        "panel": {"start": str(p_start.date()), "end": str(p_end.date())},
        "accounting": "next-bar, net of 0.2% round trip (flat symmetric, no stamp duty)",
        "criteria": {"G1": "pooled A-passers mean test Sharpe > 0",
                     "G2": "pooled A-passers mean test Sharpe > pooled test-universe mean",
                     "G3": f"pooled Spearman train→test > {G3_SPEARMAN}",
                     "min_folds": MIN_FOLDS, "min_pooled_apassers": MIN_POOLED_APASS},
        "n_folds": len(fold_stats), "folds": fold_stats,
        "pooled": {"apass_test_sharpe_mean": pooled_ap_mean,
                   "univ_test_sharpe_mean": pooled_univ_mean,
                   "spearman": pooled_spear, "n_pairs": len(pooled_pairs),
                   "n_apassers": len(pooled_apass_test),
                   "folds_apass_positive": pos_folds, "folds_apass_beat_univ": beat_folds},
        "G1": bool(g1), "G2": bool(g2), "G3": bool(g3), "verdict": verdict,
    }
    with open(RESULTS_JSON, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"  results → {RESULTS_JSON}\n")


if __name__ == "__main__":
    main()
