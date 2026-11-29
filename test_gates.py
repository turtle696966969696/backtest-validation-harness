"""Graduation-gate tests: G-A (bootstrap CI), G-B (costs), G-D (>=3 effective
walk-forward folds), G-E (honest basket benchmark). Offline, synthetic inputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def test_gates_a_b():
    import gates as ap
    ev = {'metrics': {'trade_count': 2, 'sharpe': -1.0, 'total_return': -0.1, 'benchmark_return': 0.1},
          'validation': {'bootstrap': {'ci_lower': -0.5}}}
    h = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 0},
         'criteria': {'min_trades': 5, 'bootstrap_ci_excludes_zero': True}}
    v, r = ap._grade(h, ev)
    assert v == 'Blocked' and 'G-B' in r[0] and 'BRK-20' in r[0]
    h2 = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 10},
          'criteria': {'min_trades': 5, 'bootstrap_ci_excludes_zero': False}}
    v, r = ap._grade(h2, ev)
    assert v == 'Blocked' and 'G-A' in r[0] and 'test #8' in r[0]
    h3 = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 10},
          'criteria': {'min_trades': 5, 'bootstrap_ci_excludes_zero': True}}
    v, r = ap._grade(h3, {'metrics': ev['metrics'], 'validation': {'bootstrap': {}}})
    assert v == 'Blocked' and 'ci_lower missing' in r[0]
    print('gates OK')

def test_gates_d_e():
    import csv, tempfile
    from pathlib import Path
    import gates as ap

    base = {'min_trades': 5, 'sharpe_gt': 0.0, 'bootstrap_ci_excludes_zero': True}
    m = {'trade_count': 20, 'sharpe': 0.9, 'total_return': 0.5, 'benchmark_return': 0.2}
    good_val = {'walk_forward': {'consistency_rate': 0.8, 'n_windows': 5},
                'bootstrap': {'ci_lower': 0.1}}

    # G-D criteria branch: no wf_consistency_gte registered
    h = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 10, 'codes': ['A.US']},
         'criteria': dict(base)}
    v, r = ap._grade(h, {'metrics': m, 'validation': good_val})
    assert v == 'Blocked' and 'G-D' in r[0] and 'wf_consistency_gte' in r[0]

    # G-D evidence branch: single-split walk-forward
    h2 = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 10, 'codes': ['A.US']},
          'criteria': dict(base, wf_consistency_gte=0.6)}
    v, r = ap._grade(h2, {'metrics': m, 'validation':
                          {'walk_forward': {'n_windows': 1, 'consistency_rate': 1.0},
                           'bootstrap': {'ci_lower': 0.1}}})
    assert v == 'Blocked' and 'G-D' in r[0] and '1 EFFECTIVE folds' in r[0]

    # G-E: 3+ code basket with no declared benchmark
    h3 = {'id': 'T', 'title': 't',
          'spec': {'cost_bps_per_side': 10, 'codes': ['A.US', 'B.US', 'C.US']},
          'criteria': dict(base, wf_consistency_gte=0.6)}
    v, r = ap._grade(h3, {'metrics': m, 'validation': good_val})
    assert v == 'Blocked' and 'G-E' in r[0] and 'basket' in r[0]

    # benchmark: basket → grader computes equal-weight basket B&H from artifacts
    run_dir = Path(tempfile.mkdtemp())
    (run_dir / 'artifacts').mkdir()
    for code_name, first, last in (('A.US', 100.0, 200.0), ('B.US', 50.0, 25.0),
                                   ('C.US', 10.0, 10.0)):
        with open(run_dir / 'artifacts' / f'ohlcv_{code_name}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['trade_date', 'close'])
            w.writerow(['2021-01-01', first]); w.writerow(['2026-01-01', last])
    bb = ap._basket_bh_return(str(run_dir), ['A.US', 'B.US', 'C.US'])
    assert abs(bb - (1.0 - 0.5 + 0.0) / 3) < 1e-9, bb
    h4 = {'id': 'T', 'title': 't',
          'spec': {'cost_bps_per_side': 10, 'benchmark': 'basket',
                   'codes': ['A.US', 'B.US', 'C.US']},
          'criteria': dict(base, wf_consistency_gte=0.6)}
    v, r = ap._grade(h4, {'metrics': m, 'validation': good_val,
                          'run_dir': str(run_dir)})
    assert v == 'Cleared' and any('equal-weight basket buy-and-hold' in x for x in r)

    # benchmark: basket with no artifacts to compute from → blocked, not SPY fallback
    v, r = ap._grade(h4, {'metrics': m, 'validation': good_val,
                          'run_dir': str(run_dir / 'nope')})
    assert v == 'Blocked' and 'G-E' in r[0] and 'artifacts' in r[0]

    # closure: a 2-CODE spec — below G-E's basket gate, the exact gap
    # test #11/test #12 fell through — must still quote the honest per-symbol B&H
    # and label the runner's daily-rebalanced line for what it is
    h5 = {'id': 'T', 'title': 't',
          'spec': {'cost_bps_per_side': 10, 'codes': ['A.US', 'B.US']},
          'criteria': dict(base, wf_consistency_gte=0.6)}
    v, r = ap._grade(h5, {'metrics': m, 'validation': good_val,
                          'run_dir': str(run_dir)})
    line = [x for x in r if 'holding' in x][0]
    assert 'equal-weight basket buy-and-hold +25.0%' in line, line  # (1.0-0.5)/2
    assert 'not a B&H figure' in line and '+20.0%' in line, line    # runner line labelled

    # and a 1-code spec keeps the runner line unrelabelled (the two coincide)
    h6 = {'id': 'T', 'title': 't',
          'spec': {'cost_bps_per_side': 10, 'codes': ['A.US']},
          'criteria': dict(base, wf_consistency_gte=0.6)}
    v, r = ap._grade(h6, {'metrics': m, 'validation': good_val,
                          'run_dir': str(run_dir)})
    line1 = [x for x in r if 'holding' in x][0]
    assert 'buy-and-hold +20.0%' in line1 and 'not a B&H figure' not in line1, line1
    print('gates DE OK')

def test_gd_effective_folds():
    import gates as ap

    wins = [
        {'window': 1, 'return': 0.0, 'trades': 0},      # warmup — excluded
        {'window': 2, 'return': -0.09, 'trades': 0},    # held across boundary — counts
        {'window': 3, 'return': 0.12, 'trades': 4},
        {'window': 4, 'return': -1e-06, 'trades': 5},
        {'window': 5, 'return': 0.30, 'trades': 6},
    ]
    n_eff, cons, n_warm = ap._wf_effective({'n_windows': 5, 'windows': wins,
                                            'consistency_rate': 0.4})
    assert (n_eff, n_warm) == (4, 1), (n_eff, n_warm)
    assert abs(cons - 0.5) < 1e-9, cons   # 2 profitable of 4 effective

    # fallback: no per-window detail (registration-time fabricated evidence)
    assert ap._wf_effective({'n_windows': 5, 'consistency_rate': 0.8}) == (5, 0.8, 0)

    # all-warmup degenerates to 0 effective folds -> G-D blocks
    n_eff, cons, n_warm = ap._wf_effective(
        {'n_windows': 2, 'windows': [{'return': 0.0, 'trades': 0}] * 2})
    assert n_eff == 0 and cons is None and n_warm == 2

    # grader surfaces the exclusion in the evidence line
    ev = {'metrics': {'trade_count': 20, 'sharpe': 0.9, 'total_return': 0.5,
                      'benchmark_return': 0.2},
          'validation': {'walk_forward': {'n_windows': 5, 'windows': wins},
                         'bootstrap': {'ci_lower': 0.1}}}
    h = {'id': 'T', 'title': 't', 'spec': {'cost_bps_per_side': 10},
         'criteria': {'min_trades': 5, 'sharpe_gt': 0.0,
                      'wf_consistency_gte': 0.6, 'bootstrap_ci_excludes_zero': True}}
    v, r = ap._grade(h, ev)
    line = [x for x in r if 'walk-forward' in x][0]
    assert '4 effective folds' in line and 'warmup' in line and '0.5' in line
    assert v == 'Watch'   # 0.5 < 0.6 fails the bar, sharpe>0 -> Watch
    print('gd effective OK')


if __name__ == "__main__":
    test_gates_a_b()
    test_gates_d_e()
    test_gd_effective_folds()
    print("PASS — gates: G-A/G-B/G-D/G-E block with teach-fix text; effective folds counted")
