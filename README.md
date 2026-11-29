# Backtest validation harness

Tooling for checking whether a trading-strategy result survives honest testing:
walk-forward persistence, lookahead canaries, graduation gates, resampling
probes, and a point-in-time store for analyst-consensus data. Python, offline
tests, synthetic fixtures.

The design goal is that a safeguard should be impossible to skip, not merely
documented: every check here ships with a planted-bug test that must fire, and a
control that must stay quiet.

## What's here

| Area | Files | What it does |
|---|---|---|
| Lookahead canaries | `equity_contract.py` | A standard equity-series contract, plus two canaries: **G-C** (does the equity clock trade on the bar it decided on?) under next-close and next-open accounting, and **G-F** (signal-timing perturbation, catches lagged gates and full-sample normalisation). Each canary reports its own detection power. |
| Graduation gates | `gates.py` (`_grade`, `_gate_check`), `cost_model.py`, `machine_language.py` | A result is graded only if its method is sound: **G-A** bootstrap CI required, **G-B** costs declared, **G-D** at least 3 *effective* walk-forward folds (zero-trade warm-up folds leave both numerator and denominator), **G-E** baskets are benchmarked against their own equal-weight buy-and-hold, not an index. Verdict language is restricted (no "validated"/"proven"). |
| Resampling probes | `monte_carlo_probe.py`, `serial_contrast.py` | **M-A** circular block bootstrap over daily returns (tail fragility); **M-B** the i.i.d. contrast that shows whether the tail comes from serial structure. Advisory: they annotate a verdict, never change it. |
| Walk-forward + screener | `screener.py`, `rolling_walkforward.py`, `breakout_walkforward.py` | Screener over 188 tickers (129 US, 59 UK; 12 sectors) × 4 strategies (20/50 and 50/200 MA crosses, RSI mean-reversion, 20-day breakout), next-bar fills net of costs and UK stamp duty; multi-fold rolling walk-forward with pooled train→test rank persistence. |
| Point-in-time consensus | `pit_consensus.py`, `pit_consensus_collect.py`, `pit_revision.py`, `market_clock.py`, `analysis/pit_power.py` | Vendor estimate endpoints carry no vintage, so history from them leaks the future. This collects forward, one capture per US-Eastern day inside a pre-open window, and `consensus_asof` refuses any estimate that cannot prove when it was known. `pit_revision.py` turns the store into a revision event study (signed CARs, cluster-robust t-interval) behind a data gate that refuses before the registered sample size. |
| Event-study + ingest | `insider_event_study.py`, `edgar_cache.py` | SEC EDGAR Form 4 event study with disclosure-date anchoring; bounded-retry, window-scoped cache with resume. |

## Run the tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_tests.py      # 13 offline checks, prints N/N
```

No network or API key is needed for the tests. Live use needs:
- `FMP_API_KEY` for the consensus collector;
- `SEC_USER_AGENT` (your contact string, required by SEC fair-access rules) for EDGAR.

Runtime state goes under `~/.vibe-trading/` and `~/trading_terminal/`.

Comments cite earlier registered tests as `test #N` with their measured
numbers; those runs are the evidence each gate was built from.

## Not included

The backtest engine these gates grade is the open-source
[`vibe-trading-ai`](https://vibetrading.wiki/) package (MIT, HKUDS). The research runner that drives it, the engine
patches and the run artefacts are not part of this repo: `gates.py` is the
grading logic extracted from that runner, and it grades the runner's output
schema (`metrics`, `validation`, `run_dir`). Comments also mention sibling
tools from the same private toolkit (`weekly_chain.py`, `runner_audit.py`,
`path_sensitivity.py` and others); those are not included either.

## Results

The repo ships no data or run logs, so this table is the record. It is a
snapshot of the hypothesis registry on 2026-11-29: 72 hypotheses registered,
each with its criteria frozen (hash-guarded) before it ran; 65 graded.

| Verdict | Count | Note |
|---|---:|---|
| Rejected | 43 | failed their frozen criteria, or a gate blocked the method |
| Watch | 18 | some criteria met, not all |
| Cleared | 3 | all one 4-stock basket: it cleared under both sizing arms (risk-parity and equal-weight) and again on a re-run after an engine upgrade. Because it clears either way, the sizing treatment under test explains none of it: it is the basket's own codes clearing, not a treatment effect. |
| Validated (legacy) | 1 | graded before the gates existed; later re-graded to Watch (test #11) once G-A required a bootstrap CI |
| *not graded* | 7 | 4 blocked by gates or waiting on their data, 2 superseded, 1 engine error |

No treatment effect survived the gates. Separately, a multi-fold walk-forward of
the screener's strategies rejected RSI mean-reversion and the 20/50 cross out of
sample, and the breakout edge centred on zero, so the screener's output is
treated as a description of the past window, not a forward signal. The negative
results are the point: the harness exists to make that call reliably.

## License

MIT, see `LICENSE`.
