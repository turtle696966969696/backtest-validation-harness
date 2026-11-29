"""
Stock Screener — multi-strategy technical screen + fundamental gate.

Strategies (all with 10% stop-loss):
  20/50   — fast MA cross, RSI<70 + volume filter (the original core signal)
  50/200  — slow MA cross, RSI<70 + volume filter
  RSI-MR  — RSI mean reversion (buy RSI cross below 30, exit RSI>55), close>MA200 trend filter
  BRK-20  — 20-day Donchian breakout, exit on 10-day low, volume filter

Each ticker is scored on every strategy; the main table and screener_results.csv
show the BEST strategy per ticker (one row per ticker — weekly_report.sh and
trading212_sync.py depend on that shape). screener_results_full.csv has every
ticker x strategy row.

All performance metrics are NET of 0.2% round-trip costs (COST_PER_SIDE),
with next-bar equity accounting — both added 2026-07-14.

Recommended ★ = best strategy passes technicals (Sharpe>0, win>50%, return>0,
>=5 trades — all net of costs) AND the fundamental gate (profitable TTM, debt/equity within sector limit,
market cap > 1B). ☆ = technicals pass, fundamentals fail. Fundamentals are
fetched only for technical passers to keep yfinance .info calls down.
"""

import csv
import math
import datetime
from zoneinfo import ZoneInfo
import yfinance as yf
import pandas as pd

import equity_contract  # G-C lookahead battery
from machine_language import assert_machine_language  # success-claim ban

GC_VIOLATIONS: list[str] = []  # populated by every backtest() call
GC_POWER = {"powered": 0, "trades": 0}  # G-C detection power

# ── Universe ─────────────────────────────────────────────────────────────────
# Original commodity/energy/utility 100 (2026-07-02) now carries sector labels;
# 2026-07-13 expansion adds ~85 names across 7 new sectors to test whether the
# signals work outside commodities.

SECTORS = {
    "Energy": [
        "SHEL.L", "BP.L", "XOM", "CVX", "COP", "SLB", "MPC", "OXY", "PSX",
        "VLO", "EQT", "DVN", "EOG", "KMI", "HAL", "FANG", "WMB", "CNQ", "SU",
        "EQNR", "PBR", "TLW.L", "HBR.L", "ENQ.L", "APA", "OVV", "PR", "BKR",
        "NOV", "OKE", "LNG", "TRGP", "DINO", "TTE", "E", "EC", "CVE", "IMO",
        "TRP", "ENB", "PBA", "TS", "BTU", "AMR", "HCC", "CCJ", "UEC",
        "ENOG.L", "HTG.L",
    ],
    "Mining & Metals": [
        "RIO.L", "GLEN.L", "AAL.L", "BHP.L", "FRES.L", "ANTO.L", "FCX", "NEM",
        "GOLD", "AA", "NUE", "SCCO", "TECK", "WEIR.L", "FXPO.L", "EDV.L",
        "PAF.L", "HOC.L", "AEM", "KGC", "HL", "PAAS", "WPM", "FNV", "RGLD",
        "STLD", "CLF", "ATYM.L", "CAML.L",
    ],
    "Chemicals & Materials": [
        "MOS", "ALB", "CF", "NTR", "DOW", "LYB", "APD", "IP",
        "MNDI.L", "JMAT.L", "CRDA.L",
    ],
    "Utilities": [
        "SSE.L", "NG.L", "DRX.L", "CNA.L", "NEE", "DUK", "SO", "UU.L", "SVT.L",
    ],
    # ── 2026-07-13 sector expansion ──
    "Staples & Tobacco": [
        "IMB.L", "BATS.L",  # moved from the original energy/mining grouping
        "PG", "KO", "PEP", "WMT", "COST", "MDLZ",
        "ULVR.L", "DGE.L", "RKT.L", "TSCO.L",
    ],
    "Technology": [
        "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "ORCL",
        "AMD", "QCOM", "CSCO", "IBM",
    ],
    "Financials": [
        "JPM", "BAC", "GS", "MS", "WFC", "C", "BLK", "AXP", "V", "MA",
        "HSBA.L", "BARC.L", "LLOY.L", "NWG.L", "STAN.L",
        "LGEN.L", "AV.L", "PRU.L",
    ],
    "Healthcare": [
        "JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "AMGN",
        "AZN.L", "GSK.L", "SN.L", "HIK.L",
    ],
    "Industrials & Defence": [
        "CAT", "DE", "HON", "GE", "LMT", "RTX", "NOC", "UNP", "UPS",
        "BA.L", "RR.L", "MRO.L", "SMIN.L",
    ],
    "Consumer": [
        "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW",
        "NXT.L", "JD.L", "WTB.L",
    ],
    "Telecom & Media": [
        "T", "VZ", "TMUS", "CMCSA", "DIS", "VOD.L", "BT-A.L",
    ],
    "REITs": [
        "PLD", "AMT", "O", "SPG", "SGRO.L", "LAND.L", "BLND.L",
    ],
}

SECTOR_ABBR = {
    "Energy": "Energy",   "Mining & Metals": "Mining",  "Chemicals & Materials": "Chems",
    "Utilities": "Utils", "Staples & Tobacco": "Staples", "Technology": "Tech",
    "Financials": "Fins", "Healthcare": "Health", "Industrials & Defence": "Indust",
    "Consumer": "Consumr", "Telecom & Media": "Telecom", "REITs": "REITs",
}

SECTOR_OF = {t: s for s, ts in SECTORS.items() for t in ts}
TICKERS   = [t for ts in SECTORS.values() for t in ts]

MIN_TRADES    = 5    # tech_pass needs a real sample, not one open golden-cross ride
# Costs (2026-07-14): 10 bps per side = 0.2% round trip, the toolkit-wide
# convention (the research runner test #5, breakout_walkforward). Charged on every trade
# including still-open ones (conservative).
# UK stamp duty (2026-07-15): 0.5% Stamp Duty Reserve Tax on LSE (.L) BUYS
# only — asymmetric, added to the buy side, nothing on the sell. Modelled per
# ticker via ticker.endswith(".L"). All reported metrics (Sharpe, returns, win
# rate) and the ★ gate are net of both cost legs.
COST_PER_SIDE = 0.001
STAMP_DUTY    = 0.005   # UK SDRT, .L buys only
RSI_PERIOD    = 14
RSI_MAX       = 70
VOL_WINDOW    = 20
STOP_LOSS_PCT = 0.10
RISK_FREE     = 0.04
CSV_FILE      = "screener_results.csv"
CSV_FULL_FILE = "screener_results_full.csv"

# Fundamental gate: max debt/equity (yfinance reports it in %) by sector.
# Banks/insurers run on leverage by design — skip the check. REITs and
# utilities are capital-intensive, so they get more headroom.
D2E_LIMIT_DEFAULT = 200
D2E_LIMIT = {"Financials": None, "REITs": 400, "Utilities": 300}
MIN_MARKET_CAP = 1e9   # 1B in listing currency ($ or £)

# Valuation quality (Qual column, added 2026-07-14): sector-relative P/E cap +
# dividend-yield floor + the D/E limit above, collapsed into one ✓/—/n/a flag.
# Informational only — does NOT gate ★ (so no churn in the weekly diff).
# P/E is skipped for REITs (earnings mislead there; FFO is the real metric);
# yield floors apply only where income is the sector's deal.
PE_CAP_DEFAULT = 25
PE_CAP = {
    "Technology": 40, "Healthcare": 30, "Consumer": 30, "Staples & Tobacco": 30,
    "Utilities": 22, "Telecom & Media": 20,
    "Financials": 18, "Energy": 18, "Mining & Metals": 18,
    "REITs": None,
}
YIELD_FLOOR = {  # percentage points; sectors absent = no yield expectation
    "Utilities": 3.0, "Telecom & Media": 3.0, "REITs": 3.0,
    "Staples & Tobacco": 2.0, "Energy": 1.5,
}


def calc_rsi(close: pd.Series) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(RSI_PERIOD).mean()
    loss  = (-delta.clip(upper=0)).rolling(RSI_PERIOD).mean()
    return 100 - (100 / (1 + gain / loss))


# ── Strategies ───────────────────────────────────────────────────────────────
# Each builder returns (entries, exits, filter_ok): boolean Series on df's
# index. filter_ok gates entries (a blocked entry counts as "filtered").

def build_ma_cross(fast: int, slow: int):
    def build(df: pd.DataFrame):
        close  = df["Close"]
        volume = df["Volume"]
        ma_f   = close.rolling(fast).mean()
        ma_s   = close.rolling(slow).mean()
        rsi    = calc_rsi(close)
        avgvol = volume.rolling(VOL_WINDOW).mean()
        prev_f, prev_s = ma_f.shift(1), ma_s.shift(1)
        entries = (prev_f <= prev_s) & (ma_f > ma_s)
        exits   = (prev_f >= prev_s) & (ma_f < ma_s)
        filter_ok = (rsi < RSI_MAX) & (volume > avgvol)
        valid = ma_s.notna() & rsi.notna() & avgvol.notna()
        return entries & valid, exits & valid, filter_ok
    return build


def build_rsi_mr(df: pd.DataFrame):
    close = df["Close"]
    rsi   = calc_rsi(close)
    ma200 = close.rolling(200).mean()
    entries = (rsi < 30) & (rsi.shift(1) >= 30)
    exits   = rsi > 55
    filter_ok = close > ma200          # only buy dips in an uptrend
    valid = rsi.notna() & ma200.notna()
    return entries & valid, exits & valid, filter_ok


def build_breakout(df: pd.DataFrame):
    close  = df["Close"]
    volume = df["Volume"]
    high20 = close.rolling(20).max().shift(1)
    low10  = close.rolling(10).min().shift(1)
    avgvol = volume.rolling(VOL_WINDOW).mean()
    entries = close > high20
    exits   = close < low10
    filter_ok = volume > avgvol
    valid = high20.notna() & low10.notna() & avgvol.notna()
    return entries & valid, exits & valid, filter_ok


STRATEGIES = {
    "20/50":  build_ma_cross(20, 50),
    "50/200": build_ma_cross(50, 200),
    "RSI-MR": build_rsi_mr,
    "BRK-20": build_breakout,
}


def composite_score(sharpe: float, win_rate: float, avg_ret: float) -> float:
    """
    Weighted composite out of 100:
      40% — Sharpe  (Sharpe 2.0 = full marks; clamped at ±2)
      40% — Win rate (100% = full marks)
      20% — Avg return per trade (20% return = full marks; clamped at ±20%)
    """
    if math.isnan(sharpe):
        return float("nan")
    s = max(0.0, min(100.0, (sharpe + 2) / 4 * 100))
    w = max(0.0, min(100.0, win_rate))
    r = max(0.0, min(100.0, (avg_ret + 20) / 40 * 100))
    return round(s * 0.40 + w * 0.40 + r * 0.20, 1)


def _us_session_open(now_et) -> bool:
    """Regular US session, weekdays 09:30-16:00 ET. Holidays not modelled —
    it informs the declaration, it does not gate anything."""
    if now_et.weekday() >= 5:
        return False
    return (now_et.hour, now_et.minute) >= (9, 30) and now_et.hour < 16


def drop_untraded_bars(df: pd.DataFrame, ticker: str = "?") -> tuple:
    """Drop rows with no Close, and NAME the drop instead of absorbing it.

    yfinance serves a placeholder row for a session that has opened on the
    calendar but not yet traded. It is not an observation, and carrying it
    into the series is how a not-yet-opened market becomes a NaN metric.

    Measured on 2026-08-31 (screener_results.csv): the run fired at 05:02 ET,
    before the US open, so every US ticker carried a trailing empty bar while
    every `.L` ticker did not -- the LSE was shut for the UK Summer Bank
    Holiday and served no row at all. That is the whole of the 59-vs-129
    split in that file: 129 US rows lost `bah_return` (read positionally from
    `close.iloc[-1]`), and 110 lost `strat_return` as well, because an open
    position exits at that same last bar. A NaN `strat_return` then fails
    `tech_pass` silently -- `nan > 0` is False -- so those rows were dropped
    from ★ consideration by the clock, not by their returns.

    Returns (cleaned_df, note_or_None). The note is carried to the CSV and
    the console: a dropped bar is reported, never merely handled."""
    if "Close" not in df.columns:
        return df, f"{ticker}: no Close column — cannot validate bars"
    bad = df.index[df["Close"].isna()]
    if not len(bad):
        return df, None
    kept = df.drop(index=bad)
    dates = ", ".join(str(d.date()) for d in bad[:3]) + ("…" if len(bad) > 3 else "")
    if len(kept) < 2:
        return kept, (f"{ticker}: {len(bad)} untraded bar(s) dropped ({dates}) — "
                      f"only {len(kept)} valid bar(s) remain, too few to measure")
    return kept, f"{ticker}: {len(bad)} untraded bar(s) dropped ({dates})"


def backtest(df: pd.DataFrame, entries: pd.Series, exits: pd.Series,
             filter_ok: pd.Series, buy_side_extra: float = 0.0,
             ticker: str = "?", strategy: str = "?") -> dict:
    # buy_side_extra: asymmetric one-off buy cost (UK stamp duty for .L names).
    close = df["Close"]

    trades   = []   # {buy_date, sell_date, buy/sell_price, return_pct, hold_days, exit}
    filtered = 0
    position = None

    for date in df.index:
        price = float(close.loc[date])

        if position is not None:
            if price <= position["stop"]:
                hold = (date - position["date"]).days
                ret  = (price - position["price"]) / position["price"] * 100
                trades.append({"buy_date": position["date"], "sell_date": date,
                               "buy_price": position["price"], "sell_price": price,
                               "hold_days": hold, "return_pct": ret, "exit": "STOP-LOSS"})
                position = None
                continue
            if bool(exits.loc[date]):
                hold = (date - position["date"]).days
                ret  = (price - position["price"]) / position["price"] * 100
                trades.append({"buy_date": position["date"], "sell_date": date,
                               "buy_price": position["price"], "sell_price": price,
                               "hold_days": hold, "return_pct": ret, "exit": "SIGNAL"})
                position = None

        if bool(entries.loc[date]) and position is None:
            if bool(filter_ok.loc[date]):
                position = {"date": date, "price": price,
                            "stop": price * (1 - STOP_LOSS_PCT)}
            else:
                filtered += 1

    if position is not None:
        # Last VALID bar, not the last row: an open position marked to a
        # not-yet-traded placeholder returns NaN, and a NaN return fails
        # `tech_pass` silently because `nan > 0` is False.
        valid_close = close.dropna()
        last_date  = valid_close.index[-1] if len(valid_close) else df.index[-1]
        last_price = float(valid_close.iloc[-1]) if len(valid_close) else float("nan")
        hold = (last_date - position["date"]).days
        ret  = (last_price - position["price"]) / position["price"] * 100
        trades.append({"buy_date": position["date"], "sell_date": last_date,
                       "buy_price": position["price"], "sell_price": last_price,
                       "hold_days": hold, "return_pct": ret, "exit": "OPEN"})

    # Net of costs: haircut every trade. Sell side = COST_PER_SIDE; buy side =
    # COST_PER_SIDE + buy_side_extra (stamp duty on .L buys) — asymmetric.
    round_trip = (1 - COST_PER_SIDE - buy_side_extra) * (1 - COST_PER_SIDE)
    for t in trades:
        t["return_pct"] = ((1 + t["return_pct"] / 100) * round_trip - 1) * 100

    # Equity curve from trade date ranges — next-bar accounting (2026-07-14):
    # the equity clock starts the bar AFTER entry. Crediting the entry day's
    # own move inflated Sharpe wherever entry days are directional by
    # construction (breakout day +0.77 bias, RSI<30 day -0.24) — found by
    # breakout_walkforward.py. Trade returns already enter at the signal
    # close, so only the daily series needed the fix. Costs land on the first
    # counted bar and the exit bar.
    in_trade = pd.Series(False, index=df.index)
    costs    = pd.Series(0.0, index=df.index)
    for t in trades:
        pos = df.index.get_loc(t["buy_date"])
        if pos + 1 >= len(df.index):
            continue
        in_trade[(df.index >= df.index[pos + 1]) & (df.index <= t["sell_date"])] = True
        costs.loc[df.index[pos + 1]] += COST_PER_SIDE + buy_side_extra
        costs.loc[t["sell_date"]]    += COST_PER_SIDE

    daily_stock = close.pct_change().fillna(0)
    daily_strat = daily_stock.where(in_trade, 0.0) - costs
    equity      = (1 + daily_strat).cumprod()

    n        = len(trades)
    won      = sum(1 for t in trades if t["return_pct"] > 0)
    win_rate = (won / n * 100) if n else 0.0
    avg_ret  = (sum(t["return_pct"] for t in trades) / n) if n else 0.0
    avg_hold = (sum(t["hold_days"] for t in trades) / n) if n else 0.0

    std = daily_strat.std()
    if std == 0 or n == 0:
        sharpe = float("nan")
    else:
        excess = daily_strat - RISK_FREE / 252
        sharpe = (excess.mean() / std) * math.sqrt(252)

    rolling_max = equity.cummax()
    max_dd      = float(((equity - rolling_max) / rolling_max).min()) * 100

    mult = 1.0
    for t in trades:
        mult *= (1 + t["return_pct"] / 100)
    strat_return = (mult - 1) * 100

    # Buy-and-hold from the first and last VALID close, not the first and last
    # ROW. Reading positionally treats a placeholder bar for a session that
    # has not traded as an observation, which is exactly how the 2026-08-31
    # run produced 129 bare NaNs (see drop_untraded_bars). The fetch boundary
    # already removes those; this is the second line of defence, and unlike
    # the version it replaces it says WHY when it cannot answer.
    valid = close.dropna()
    if len(valid) < 2:
        bah, bah_note = float("nan"), (
            f"buy-and-hold not computable: {len(valid)} valid close(s) in "
            f"{len(close)} bar(s)")
    elif float(valid.iloc[0]) == 0:
        bah, bah_note = float("nan"), "buy-and-hold not computable: first valid close is 0"
    else:
        start = float(valid.iloc[0])
        end   = float(valid.iloc[-1])
        bah, bah_note = (end - start) / start * 100, ""

    # Standard equity-series contract + inline G-C lookahead audit (constraint 7, Phase 1b 2026-07-15). Runs on every backtest, so the
    # 2026-07-14 entry-day-crediting class of bug can't silently come back.
    contract = equity_contract.make_contract(
        f"screener/{strategy}", "next_bar",
        {ticker: {"close": close, "daily_strategy_returns": daily_strat,
                  "trades": [{"entry_date": t["buy_date"], "entry_price": t["buy_price"],
                              "exit_date": t["sell_date"], "exit_price": t["sell_price"]}
                             for t in trades]}})
    gc_problems = equity_contract.audit_lookahead(contract)
    GC_VIOLATIONS.extend(gc_problems)
    gc_pw = equity_contract.lookahead_power(contract)
    GC_POWER["powered"] += gc_pw["n_powered"]
    GC_POWER["trades"] += gc_pw["n_trades"]

    return {
        "gc_clean":     not gc_problems,
        "n_trades":     n,
        "n_filtered":   filtered,
        "win_rate":     win_rate,
        "avg_ret":      avg_ret,
        "avg_hold":     avg_hold,
        "sharpe":       sharpe,
        "max_dd":       max_dd,
        "strat_return": strat_return,
        "bah_return":   bah,
        "bah_note":     bah_note,
        "score":        composite_score(sharpe, win_rate, avg_ret),
    }


def tech_pass(m: dict) -> bool:
    return (not math.isnan(m["sharpe"]) and m["sharpe"] > 0
            and m["win_rate"] > 50 and m["strat_return"] > 0
            and m["n_trades"] >= MIN_TRADES)


# ── Fundamentals ─────────────────────────────────────────────────────────────

def fetch_fundamentals(ticker: str, sector: str) -> dict:
    """
    Three checks, missing data counts as unknown (not a fail):
      profitable — trailing EPS > 0
      leverage   — debt/equity below sector limit (skipped for Financials)
      size       — market cap > 1B (listing currency)
    fund_pass = no known check fails.

    Also computes qual (✓/—/n/a): sector-relative valuation roll-up of P/E cap,
    dividend-yield floor, and the D/E limit — informational, never gates ★.
    yfinance units: dividendYield is percentage points (KO ≈ 2.5), correct for
    LSE too (unlike trailingAnnualDividendYield, which hits the GBp issue).
    """
    out = {"eps": None, "d2e": None, "mcap": None, "pe": None, "dy": None,
           "qual": "n/a", "fund_pass": True, "fund_notes": []}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as e:
        out["fund_notes"].append(f"no fundamental data ({type(e).__name__})")
        return out

    eps = info.get("trailingEps")
    if isinstance(eps, (int, float)):
        out["eps"] = eps
        if eps <= 0:
            out["fund_pass"] = False
            out["fund_notes"].append(f"unprofitable (EPS {eps:.2f})")

    d2e_limit = D2E_LIMIT.get(sector, D2E_LIMIT_DEFAULT)
    d2e = info.get("debtToEquity")
    if isinstance(d2e, (int, float)):
        out["d2e"] = d2e
        if d2e_limit is not None and d2e > d2e_limit:
            out["fund_pass"] = False
            out["fund_notes"].append(f"leveraged (D/E {d2e:.0f}% > {d2e_limit}%)")

    mcap = info.get("marketCap")
    if isinstance(mcap, (int, float)):
        out["mcap"] = mcap
        if mcap < MIN_MARKET_CAP:
            out["fund_pass"] = False
            out["fund_notes"].append(f"small cap ({mcap/1e9:.2f}B)")

    # Qual roll-up — informational, not part of fund_pass
    checks = []
    pe = info.get("trailingPE")
    if isinstance(pe, (int, float)):
        out["pe"] = pe
    pe_cap = PE_CAP.get(sector, PE_CAP_DEFAULT)
    if out["pe"] is not None and pe_cap is not None:
        checks.append(0 < out["pe"] <= pe_cap)
    dy = info.get("dividendYield")
    if isinstance(dy, (int, float)):
        out["dy"] = dy
    floor = YIELD_FLOOR.get(sector)
    if floor is not None:
        # missing yield = non-payer = 0, a real fail where income is expected
        checks.append((out["dy"] or 0.0) >= floor)
    if out["d2e"] is not None and d2e_limit is not None:
        checks.append(out["d2e"] <= d2e_limit)
    if checks:
        out["qual"] = "✓" if all(checks) else "—"

    if out["eps"] is None and out["d2e"] is None and out["mcap"] is None:
        out["fund_notes"].append("no fundamental data — passed unchecked")
    return out


# ── Output ───────────────────────────────────────────────────────────────────

def export_csv(results: list, path: str, per_strategy: list, full_path: str):
    run_date = datetime.date.today().isoformat()
    base_fields = [
        "run_date", "ticker", "sector", "strategy", "score", "recommended",
        "tech_pass", "fund_pass", "n_trades", "n_filtered", "win_rate",
        "avg_ret", "avg_hold_days", "sharpe", "max_dd",
        "strat_return", "bah_return", "eps", "debt_to_equity", "market_cap",
        "pe", "div_yield", "qual", "data_note",
    ]

    def row_of(r):
        return {
            "run_date":      run_date,
            "ticker":        r["ticker"],
            "sector":        r["sector"],
            "strategy":      r["strategy"],
            "score":         "" if math.isnan(r["score"]) else r["score"],
            "recommended":   "YES" if r.get("recommended") else "no",
            "tech_pass":     "YES" if r["tech_pass"] else "no",
            "fund_pass":     ("" if r.get("fund") is None
                              else ("YES" if r["fund"]["fund_pass"] else "no")),
            "n_trades":      r["n_trades"],
            "n_filtered":    r["n_filtered"],
            "win_rate":      round(r["win_rate"], 1),
            "avg_ret":       round(r["avg_ret"], 2),
            "avg_hold_days": round(r["avg_hold"], 1),
            "sharpe":        "" if math.isnan(r["sharpe"]) else round(r["sharpe"], 3),
            "max_dd":        round(r["max_dd"], 2),
            "strat_return":  round(r["strat_return"], 2),
            "bah_return":    round(r["bah_return"], 2),
            "eps":           "" if not r.get("fund") or r["fund"]["eps"]  is None else round(r["fund"]["eps"], 2),
            "debt_to_equity":"" if not r.get("fund") or r["fund"]["d2e"]  is None else round(r["fund"]["d2e"], 1),
            "market_cap":    "" if not r.get("fund") or r["fund"]["mcap"] is None else int(r["fund"]["mcap"]),
            "pe":            "" if not r.get("fund") or r["fund"]["pe"]   is None else round(r["fund"]["pe"], 1),
            "div_yield":     "" if not r.get("fund") or r["fund"]["dy"]   is None else round(r["fund"]["dy"], 2),
            "qual":          ("" if not r.get("fund")
                              else {"✓": "pass", "—": "fail"}.get(r["fund"]["qual"], "")),
            "data_note":     r.get("bah_note", ""),
        }

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_fields)
        w.writeheader()
        for r in results:
            w.writerow(row_of(r))

    with open(full_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_fields)
        w.writeheader()
        for r in per_strategy:
            w.writerow(row_of(r))


def _win_label(win_rate: float) -> str:
    if win_rate >= 75:
        return "very strong"
    if win_rate >= 60:
        return "strong"
    return "solid"


def _hold_label(avg_hold: float) -> str:
    if avg_hold < 30:
        return f"short swing trades averaging {avg_hold:.0f} days"
    if avg_hold < 90:
        return f"medium-term positions averaging {avg_hold:.0f} days"
    return f"long-duration trend rides averaging {avg_hold:.0f} days"


STRATEGY_BLURB = {
    "20/50":  "the 20-day moving average crossing above the 50-day, with RSI below 70 "
              "and volume above its 20-day average confirming the entry",
    "50/200": "the 50-day moving average crossing above the 200-day (golden cross), "
              "with RSI below 70 and above-average volume confirming the entry",
    "RSI-MR": "RSI dipping below 30 while price held above its 200-day average — "
              "buying pullbacks inside an established uptrend, exiting when RSI recovers past 55",
    "BRK-20": "price breaking above its 20-day high on above-average volume, "
              "riding the move until it closes below its 10-day low",
}


def _risk_note(r: dict) -> str:
    if r["n_trades"] < 5:
        return (
            f"Only {r['n_trades']} trades over 5 years — too small a sample to rely on "
            f"the win rate statistically; treat this as a signal to watch, not an edge claim."
        )
    if r["strat_return"] < r["bah_return"]:
        gap = r["bah_return"] - r["strat_return"]
        return (
            f"Strategy returned {r['strat_return']:+.1f}% vs buy-and-hold {r['bah_return']:+.1f}% "
            f"(+{gap:.1f}pp gap) — the signal manages risk and avoids some drawdowns, "
            f"but passive holding outperformed over this period."
        )
    if r["max_dd"] < -20:
        return (
            f"Max drawdown of {r['max_dd']:.1f}% — even with a 10% stop-loss, losing streaks "
            f"can compound. Position sizing matters."
        )
    return (
        f"Backtest metrics look clean, but a single ticker's 5-year result is one sample "
        f"path — position-size accordingly and watch correlation with the rest of the book."
    )


def print_commentary(results: list, W: int = 118):
    recommended = [r for r in results if r.get("recommended")]
    out: list[str] = []

    out.append(f"\n  ANALYSIS")
    out.append(f"  {'─' * (W - 2)}")

    if not recommended:
        out.append(f"  No stocks met all criteria (technicals + fundamentals).")
        out.append(f"  Consider widening the universe or waiting for cleaner trending conditions.")
    else:
        for r in recommended:
            out.append(f"  {r['ticker']}  ({r['sector']}, {r['strategy']})")
            out.append(
                f"    Why recommended: {_win_label(r['win_rate'])} win rate of {r['win_rate']:.0f}% "
                f"across {r['n_trades']} trades, Sharpe {r['sharpe']:.2f}, "
                f"strategy returned {r['strat_return']:+.1f}% over 5 years. "
                f"Signal: {STRATEGY_BLURB[r['strategy']]}."
            )
            out.append(f"    Typical trade: {_hold_label(r['avg_hold'])}.")
            if r.get("fund") and r["fund"]["fund_notes"]:
                out.append(f"    Fundamentals: {'; '.join(r['fund']['fund_notes'])}")
            out.append(f"    Risk: {_risk_note(r)}")
            out.append("")

    out.append(f"  {'─' * (W - 2)}\n")

    # the commentary is machine-authored prose that lands in the weekly
    # report — the success-claim ban applies to it, not just journal blocks.
    text = "\n".join(out)
    assert_machine_language(text)
    print(text)


# ── Main ─────────────────────────────────────────────────────────────────────

RETRY_PAUSE = 30   # s before the one per-name retry pass


def fetch_prices(tickers, pause=RETRY_PAUSE):
    """({ticker: frame}, {ticker: error}, [recovered]). Names whose download
    came back empty or raised get ONE retry pass after `pause`: 7-10 names a
    week failed transiently (2026-09-21/28) and sat outside ★ for a week, and
    weekly_report.sh only re-runs the whole screener above MAX_FAILURES."""
    import time
    frames, errors = {}, {}

    def get(t):
        try:
            raw = yf.download(t, period="5y", auto_adjust=True, progress=False)
            if raw is None or raw.empty:
                raise ValueError("No data returned")
            frames[t] = raw
            errors.pop(t, None)
        except Exception as e:
            errors[t] = e

    for i, t in enumerate(tickers, 1):
        print(f"  [{i:>3}/{len(tickers)}] {t:<10}", end="\r")
        get(t)
    retry = list(errors)
    if retry:
        print(f"\n  retrying {len(retry)} failed download(s) once in {pause}s: {', '.join(retry)}")
        time.sleep(pause)
        for t in retry:
            get(t)
    return frames, errors, [t for t in retry if t in frames]


def screen():
    print(f"\n  Multi-Strategy Screener — {len(TICKERS)} tickers x {len(STRATEGIES)} strategies "
          f"| {len(SECTORS)} sectors | {STOP_LOSS_PCT*100:.0f}% stop-loss")
    print(f"  Fetching 5 years of data...\n")

    best_rows    = []   # one per ticker: best strategy by composite score
    all_rows     = []   # every ticker x strategy
    errors       = []
    data_notes   = []   # dropped untraded bars — reported, never absorbed
    last_bars    = {}   # venue -> set of last bar dates actually used

    frames, dl_errors, recovered = fetch_prices(TICKERS)
    for ticker in TICKERS:
        if ticker in dl_errors:
            errors.append(f"{ticker}: {dl_errors[ticker]}")
            continue
        try:
            raw = frames[ticker]
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw, drop_note = drop_untraded_bars(raw, ticker)
            if drop_note:
                data_notes.append(drop_note)
            if len(raw):
                venue = "LSE" if ticker.endswith(".L") else "US"
                last_bars.setdefault(venue, set()).add(raw.index[-1].date())

            rows = []
            for name, builder in STRATEGIES.items():
                entries, exits, filter_ok = builder(raw)
                stamp = STAMP_DUTY if ticker.endswith(".L") else 0.0
                m = backtest(raw, entries, exits, filter_ok, buy_side_extra=stamp,
                             ticker=ticker, strategy=name)
                m["ticker"]    = ticker
                m["sector"]    = SECTOR_OF[ticker]
                m["strategy"]  = name
                m["tech_pass"] = tech_pass(m)
                rows.append(m)
            all_rows.extend(rows)

            # Best qualifying strategy wins; if none qualifies, best raw score.
            passing = [r for r in rows if r["tech_pass"]]
            scored  = [r for r in rows if not math.isnan(r["score"])]
            pool    = passing or scored or rows
            best_rows.append(max(pool, key=lambda r: r["score"] if not math.isnan(r["score"]) else -999))
        except Exception as e:
            errors.append(f"{ticker}: {e}")

    # Data-window declaration. The 2026-08-31 run priced a session that had
    # not opened and said nothing about it; the schedule was Mon 09:30 LOCAL
    # (Etc/GMT-7) = Sun 22:30 ET, and no run has ever fired at that time —
    # every one has been a wake-up catch-up landing 04:32-08:08 ET. A report
    # that does not name the session it priced cannot be distinguished from
    # one that priced the wrong session, so it names it.
    now_local = datetime.datetime.now().astimezone()
    now_et    = now_local.astimezone(ZoneInfo("America/New_York"))
    print(f"\n  data window — run {now_local:%Y-%m-%d %H:%M %Z} "
          f"({now_et:%H:%M} ET, {'US session OPEN' if _us_session_open(now_et) else 'US session closed'})")
    for venue in sorted(last_bars):
        dates = last_bars[venue]
        newest = max(dates)
        spread = ("" if len(dates) == 1
                  else f" (oldest {min(dates)} — {len(dates)} distinct last-bar dates)")
        partial = (venue == "US" and newest == now_et.date() and _us_session_open(now_et))
        print(f"    {venue:<4} last bar used {newest}"
              f"{' — TODAY, session still open, this bar is PARTIAL' if partial else ''}{spread}")

    # Dropped-bar report. A cleaned series that says nothing about what it
    # cleaned is the same silent fallback in a politer coat.
    if data_notes:
        print(f"\n  \033[33m~ untraded bars dropped for {len(data_notes)} ticker(s)"
              f"\033[0m — a session on the calendar that had not traded yet:")
        for n in data_notes[:8]:
            print(f"    ~ {n}")
        if len(data_notes) > 8:
            print(f"    ~ …and {len(data_notes) - 8} more")

    # G-C lookahead audit summary — every backtest above was audited inline,
    # with its detection power
    pw, tr = GC_POWER["powered"], GC_POWER["trades"]
    power_note = f"{pw}/{tr} entries carried detection power (material entry-day move)"
    if GC_VIOLATIONS:
        print(f"\n  \033[31m✗ G-C lookahead audit: {len(GC_VIOLATIONS)} violation(s) "
              f"— results above are NOT trustworthy\033[0m ({power_note})")
        for p in GC_VIOLATIONS[:10]:
            print(f"    ✗ {p}")
    elif pw:
        print(f"\n  ✓ G-C lookahead audit: clean across all backtests "
              f"(next-bar contract) — {power_note}")
    else:
        print(f"\n  \033[33m~ G-C lookahead audit: clean but UNPOWERED "
              f"({power_note}) — clean here is not evidence\033[0m")

    # Fundamental gate — only for tickers whose best strategy passes technicals
    candidates = [r for r in best_rows if r["tech_pass"]]
    print(f"\n  Technical passes: {len(candidates)} — fetching fundamentals for those...")
    for i, r in enumerate(candidates, 1):
        print(f"  [{i:>3}/{len(candidates)}] {r['ticker']:<10}", end="\r")
        r["fund"] = fetch_fundamentals(r["ticker"], r["sector"])
    for r in best_rows:
        r.setdefault("fund", None)
        r["recommended"] = bool(r["tech_pass"] and r["fund"] and r["fund"]["fund_pass"])
    fund_by_ticker = {r["ticker"]: r["fund"] for r in best_rows}
    for r in all_rows:
        r["fund"] = fund_by_ticker.get(r["ticker"])
        r["recommended"] = bool(r["tech_pass"] and r["fund"] and r["fund"]["fund_pass"])

    best_rows.sort(
        key=lambda r: r["score"] if not math.isnan(r["score"]) else -999,
        reverse=True,
    )

    # ── Table ──────────────────────────────────────────────────────────────
    W = 124
    print(f"\n{'=' * W}")
    print(f"  SCREENER RESULTS — best strategy per ticker | Ranked by Composite Score")
    print(f"  Composite = 40% Sharpe + 40% Win Rate + 20% Avg Return  (0–100 scale)")
    print(f"  ★ = technicals (Sharpe>0, win>50%, return>0, >={MIN_TRADES} trades — net of {COST_PER_SIDE*2*100:.1f}% round-trip costs) + fundamentals   ☆ = technicals only, fundamentals failed")
    print(f"  Qual = sector-relative valuation roll-up (P/E cap, yield floor, D/E) — informational, never gates ★. Raw numbers in CSV.")
    print(f"{'─' * W}")
    print(f"  {'':1} {'Ticker':<10} {'Sector':<8} {'Strat':<7} {'Score':>6} {'Trades':>6} {'Hold':>6} "
          f"{'Win%':>7} {'Sharpe':>7} {'MaxDD':>8} {'Strategy':>10} {'B&H':>10} {'Qual':>5}")
    print(f"  {'─':1} {'─'*10} {'─'*8} {'─'*7} {'─'*6} {'─'*6} {'─'*6} "
          f"{'─'*7} {'─'*7} {'─'*8} {'─'*10} {'─'*10} {'─'*5}")

    for r in best_rows:
        if r["recommended"]:
            flag = "★"
        elif r["tech_pass"]:
            flag = "☆"
        else:
            flag = " "
        score_s  = f"{r['score']:.1f}" if not math.isnan(r["score"]) else "n/a"
        sharpe_s = f"{r['sharpe']:.2f}" if not math.isnan(r["sharpe"]) else "n/a"
        hold_s   = f"{r['avg_hold']:.0f}d" if r["n_trades"] > 0 else "—"
        strat_a  = "▲" if r["strat_return"] >= 0 else "▼"
        bah_a    = "▲" if r["bah_return"]   >= 0 else "▼"
        qual_s = r["fund"]["qual"] if r.get("fund") else ""
        print(f"  {flag:1} {r['ticker']:<10} {SECTOR_ABBR[r['sector']]:<8} {r['strategy']:<7} "
              f"{score_s:>6} {r['n_trades']:>6} {hold_s:>6} "
              f"{r['win_rate']:>6.1f}% {sharpe_s:>7} "
              f"{r['max_dd']:>7.1f}% "
              f"{strat_a}{abs(r['strat_return']):>8.1f}% "
              f"{bah_a}{abs(r['bah_return']):>8.1f}% "
              f"{qual_s:>5}")

    print(f"{'─' * W}")

    # ── Sector summary ─────────────────────────────────────────────────────
    print(f"\n  BY SECTOR")
    print(f"  {'Sector':<24} {'Tickers':>7} {'★':>4} {'☆':>4} {'AvgScore':>9}  Best")
    print(f"  {'─'*24} {'─'*7} {'─'*4} {'─'*4} {'─'*9}  {'─'*24}")
    for sector in SECTORS:
        rs = [r for r in best_rows if r["sector"] == sector]
        if not rs:
            continue
        n_star = sum(1 for r in rs if r["recommended"])
        n_half = sum(1 for r in rs if r["tech_pass"] and not r["recommended"])
        scores = [r["score"] for r in rs if not math.isnan(r["score"])]
        avg_s  = sum(scores) / len(scores) if scores else float("nan")
        avg_str = f"{avg_s:.1f}" if not math.isnan(avg_s) else "n/a"
        top = rs[0]
        top_str = (f"{top['ticker']} ({top['score']:.1f}, {top['strategy']})"
                   if not math.isnan(top["score"]) else "—")
        print(f"  {sector:<24} {len(rs):>7} {n_star:>4} {n_half:>4} {avg_str:>9}  {top_str}")

    # ── Strategy summary ───────────────────────────────────────────────────
    print(f"\n  BY STRATEGY (across all {len(TICKERS)} tickers)")
    print(f"  {'Strategy':<8} {'BestFor':>8} {'TechPass':>9} {'AvgSharpe':>10} {'AvgWin%':>8} {'AvgTrades':>10}")
    print(f"  {'─'*8} {'─'*8} {'─'*9} {'─'*10} {'─'*8} {'─'*10}")
    for name in STRATEGIES:
        rs = [r for r in all_rows if r["strategy"] == name]
        if not rs:
            continue
        n_best  = sum(1 for b in best_rows if b["strategy"] == name)
        n_tech  = sum(1 for r in rs if r["tech_pass"])
        sharpes = [r["sharpe"] for r in rs if not math.isnan(r["sharpe"])]
        avg_sh  = sum(sharpes) / len(sharpes) if sharpes else float("nan")
        traded  = [r for r in rs if r["n_trades"] > 0]
        avg_wr  = sum(r["win_rate"] for r in traded) / len(traded) if traded else 0
        avg_nt  = sum(r["n_trades"] for r in rs) / len(rs)
        avg_sh_s = f"{avg_sh:.2f}" if not math.isnan(avg_sh) else "n/a"
        print(f"  {name:<8} {n_best:>8} {n_tech:>9} {avg_sh_s:>10} {avg_wr:>7.1f}% {avg_nt:>10.1f}")

    # ── Summary ────────────────────────────────────────────────────────────
    recommended = [r for r in best_rows if r["recommended"]]
    tech_only   = [r for r in best_rows if r["tech_pass"] and not r["recommended"]]

    print(f"\n  SUMMARY")
    # "(N failed" is parsed by weekly_report.sh and cleanup.py: keep that prefix
    print(f"  Tickers screened    : {len(best_rows)} ({len(errors)} failed; "
          f"{len(recovered)} recovered on retry{': ' + ', '.join(recovered) if recovered else ''})")
    print(f"  ★ Recommended       : {len(recommended)} — {', '.join(r['ticker'] for r in recommended) or 'none'}")
    print(f"  ☆ Tech-only         : {len(tech_only)} — {', '.join(r['ticker'] for r in tech_only) or 'none'}")

    if errors:
        print(f"\n  Errors:")
        for e in errors:
            print(f"  ⚠️  {e}")

    if best_rows:
        print_commentary(best_rows, W)

    export_csv(best_rows, CSV_FILE, all_rows, CSV_FULL_FILE)
    print(f"\n  Results saved to {CSV_FILE} (best per ticker) and {CSV_FULL_FILE} (all strategies)")
    print(f"{'=' * W}\n")


if __name__ == "__main__":
    screen()
