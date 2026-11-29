#!/usr/bin/env python3
"""Run every offline test and self-test; prints N/N and exits non-zero on any failure.

    python run_tests.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = [
    ["equity_contract.py", "selftest"],      # G-C / G-F lookahead canaries
    ["monte_carlo_probe.py", "selftest"],    # M-A block bootstrap probe
    ["serial_contrast.py", "selftest"],      # M-B i.i.d. contrast
    ["edgar_cache.py", "selftest"],          # bounded retry + window-scoped cache
    ["market_clock.py"],                     # local -> ET window, both sides of US DST
    ["pit_consensus_collect.py", "--selftest"],  # ET-window scheduler, injected clock
    ["analysis/pit_power.py", "--selftest"],     # power simulation for the revision study
    ["test_gates.py"],                      # G-A / G-B / G-D / G-E graduation gates
    ["test_pit_consensus.py"],               # point-in-time consensus store
    ["test_pit_revision.py"],                # revision study: gate, events, CARs, grade
    ["test_pit_shares_lookahead.py"],        # disclosure-date anchoring
    ["test_event_study_stats.py"],           # event-study stat layer
    ["test_ingest_resilience.py"],           # ingest retry / resume / staleness
]

failed = []
for c in CHECKS:
    p = subprocess.run([sys.executable, str(HERE / c[0]), *c[1:]], cwd=HERE,
                       capture_output=True, text=True, timeout=600)
    ok = p.returncode == 0
    print(f"{'PASS' if ok else 'FAIL'}  {' '.join(c)}")
    if not ok:
        failed.append(c)
        print((p.stdout + p.stderr)[-2000:])
print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)}")
sys.exit(1 if failed else 0)
