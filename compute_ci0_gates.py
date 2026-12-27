import os
import sys
import json
from collections import Counter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
from _pkg_paths import in_fin, out_dir, chen48_u_dir

ck_raw = json.load(open(in_fin('ci0_chain_checkpoint.json')))['points']
pr = pd.read_parquet(in_fin('ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
print('ckpt len:', len(ck_raw), 'pr len:', len(pr))

ck_sorted = sorted(ck_raw, key=lambda r: float(r['m3']))
ms_ck = np.array([r['m3'] for r in ck_sorted])
ms_pr = pr['m3'].to_numpy(dtype=float)
# Match each pr row to ckpt by nearest m3
sys.path.insert(0, HERE)
from scipy.integrate import solve_ivp
from dop853_flow import rhs_state
from solver_nb import unpack_u

u0_arr = np.load(os.path.join(chen48_u_dir(), 'u_0.npz'))['u'].astype(np.float64)
K_u0 = (len(u0_arr) - 1) // 18
X0u, T0u = unpack_u(u0_arr, K_u0)
def ode_a(t, y):
    out = np.empty(18, dtype=np.float64)
    rhs_state(np.ascontiguousarray(y, dtype=np.float64), 1.0, out)
    return out
sol_a = solve_ivp(ode_a, (0.0, T0u), X0u[0].copy(), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True, max_step=T0u / 1500.0)
yend_a = sol_a.sol(T0u)
cerr_anchor = float(max(np.linalg.norm(yend_a[3*b:3*b+3] - X0u[0][3*b:3*b+3]) for b in range(3)))

matched = []
for _, row in pr.iterrows():
    mrow = float(row['m3'])
    if abs(mrow - 1.0) < 1e-12:
        r = {'m3': mrow, 'close_err': cerr_anchor}
        for p in ('12', '13', '23'):
            r[f'ok{p}'] = bool(row[f'ok{p}'])
            r[f'L{p}'] = int(row[f'L{p}']) if bool(row[f'ok{p}']) else -999999
            r[f'dpoly{p}'] = float(row[f'dpoly{p}'])
        matched.append(r)
    else:
        j = int(np.argmin(np.abs(ms_ck - mrow)))
        assert abs(ms_ck[j] - mrow) < 1e-10, (mrow, ms_ck[j])
        r = dict(ck_sorted[j])
        for p in ('12', '13', '23'):
            r[f'ok{p}'] = bool(row[f'ok{p}'])
        matched.append(r)
assert len(matched) == 247
anchor = [r for r in matched if abs(r['m3'] - 1.0) < 1e-12][0]
print('anchor close_err:', anchor['close_err'], 'L12, L13, L23:', anchor['L12'], anchor['L13'], anchor['L23'], 'ok:', anchor['ok12'], anchor['ok13'], anchor['ok23'])


def gate_cat(r, p):
    cerr = float(r['close_err'])
    dp = float(r[f'dpoly{p}'])
    ok = bool(r[f'ok{p}'])
    gc = cerr < 1e-7
    gd = dp > 2e-5
    if ok:
        return 'certified'
    if not gc:
        return 'fail_cerr_gate_priority'
    if not gd:
        return 'pass_cerr_fail_dp'
    return 'pass_cerr_pass_dp_fail_multiview'


CATS = ('certified', 'fail_cerr_gate_priority', 'pass_cerr_fail_dp', 'pass_cerr_pass_dp_fail_multiview')
ms_m = np.array([r['m3'] for r in matched])

summary = {}
for p in ('12', '13', '23'):
    cc = Counter(gate_cat(r, p) for r in matched)
    both_pass = [r for r in matched if r['close_err'] < 1e-7 and r[f'dpoly{p}'] > 2e-5]
    summary[f'pair{p}'] = {
        'certified_k': int(cc['certified']), 'n_total': 247,
        'mutually_exclusive': {k: int(cc[k]) for k in CATS},
        'cerr_pass_n_all247': sum(1 for r in matched if r['close_err'] < 1e-7),
        'dp_pass_n_all247': sum(1 for r in matched if r[f'dpoly{p}'] > 2e-5),
        'both_cerr_and_dp_pass_n': len(both_pass),
        'multiview_refusal_among_both_pass': sum(1 for r in both_pass if not r[f'ok{p}']),
        'dpoly_min_on_dp_fail_points': float(min(r[f'dpoly{p}'] for r in matched if r[f'dpoly{p}'] <= 2e-5)) if any(r[f'dpoly{p}'] <= 2e-5 for r in matched) else None,
        'dpoly_max_on_dp_fail_points': float(max(r[f'dpoly{p}'] for r in matched if r[f'dpoly{p}'] <= 2e-5)) if any(r[f'dpoly{p}'] <= 2e-5 for r in matched) else None,
    }

# Non-all3 contiguous runs
all3ok = np.array([bool(r['ok12']) and bool(r['ok13']) and bool(r['ok23']) for r in matched])
runs = []
in_gap = False
for i, v in enumerate(all3ok):
    if not v and not in_gap:
        s = i
        in_gap = True
    if v and in_gap:
        runs.append((s, i - 1))
        in_gap = False
if in_gap:
    runs.append((s, len(all3ok) - 1))

gap_list = []
for idx_g, (s, e) in enumerate(runs):
    sub = matched[s:e + 1]
    c12 = Counter(gate_cat(r, '12') for r in sub)
    c13 = Counter(gate_cat(r, '13') for r in sub)
    c23 = Counter(gate_cat(r, '23') for r in sub)
    gap_list.append({
        'run_index_1based': idx_g + 1,
        'n_consecutive_not_all3_cert': int(e - s + 1),
        'm3_first': float(ms_m[s]), 'm3_last': float(ms_m[e]),
        'left_neighbor_m3': float(ms_m[s - 1]) if s > 0 else None,
        'right_neighbor_m3': float(ms_m[e + 1]) if e + 1 < len(ms_m) else None,
        'left_all3_triple': [int(matched[s - 1][k]) for k in ('L12', 'L13', 'L23')] if s > 0 and all3ok[s - 1] else None,
        'right_all3_triple': [int(matched[e + 1][k]) for k in ('L12', 'L13', 'L23')] if e + 1 < len(ms_m) and all3ok[e + 1] else None,
        'pair12_counts': {k: int(c12[k]) for k in CATS},
        'pair13_counts': {k: int(c13[k]) for k in CATS},
        'pair23_counts': {k: int(c23[k]) for k in CATS},
        'dpoly_min_by_pair': {p: float(min(r[f'dpoly{p}'] for r in sub)) for p in ('12', '13', '23')},
        'dpoly_max_by_pair': {p: float(max(r[f'dpoly{p}'] for r in sub)) for p in ('12', '13', '23')},
        'close_err_min': float(min(r['close_err'] for r in sub)),
        'close_err_max': float(max(r['close_err'] for r in sub)),
    })

out = {
    'by_pair_gates_all_247_points': summary,
    'non_all3_contiguous_runs': gap_list,
    'close_err_max_all247': float(max(r['close_err'] for r in matched)),
    'close_err_max_on_certified_any_point_count': int(sum(1 for r in matched if r['ok12'] or r['ok13'] or r['ok23'])),
    'close_err_max_over_points_with_ge1_certified_pair': float(max(r['close_err'] for r in matched if r['ok12'] or r['ok13'] or r['ok23'])),
    'note': 'fail_cerr_gate_priority = non-certified pair-point with close_err >= 1e-7 (regardless of dp). pass_cerr_fail_dp = close_err < 1e-7 and dp <= 2e-5 and not certified. pass_cerr_pass_dp_fail_multiview = close_err < 1e-7 and dp > 2e-5 yet poly_lk_certified returned ok=False so not certified.',
}
json.dump(out, open(os.path.join(out_dir('repro_ci0_gates'), 'ci0_gates_exact.json'), 'w', encoding='utf-8'), indent=2)

for p in ('12', '13', '23'):
    print('pair', p, summary[f'pair{p}'])
for g in gap_list:
    print('run', g['run_index_1based'], 'n=', g['n_consecutive_not_all3_cert'], 'm3=[%.9f, %.9f]' % (g['m3_first'], g['m3_last']),
          'L:', g['left_all3_triple'], '->', g['right_all3_triple'],
          'cerr [%.2e, %.2e]' % (g['close_err_min'], g['close_err_max']),
          'dpmin12/13/23:', g['dpoly_min_by_pair']['12'], g['dpoly_min_by_pair']['13'], g['dpoly_min_by_pair']['23'])
    print('   pair12 cats:', g['pair12_counts']['certified'], g['pair12_counts']['fail_cerr_gate_priority'], g['pair12_counts']['pass_cerr_fail_dp'], g['pair12_counts']['pass_cerr_pass_dp_fail_multiview'])
    print('   pair23 cats:', g['pair23_counts']['certified'], g['pair23_counts']['fail_cerr_gate_priority'], g['pair23_counts']['pass_cerr_fail_dp'], g['pair23_counts']['pass_cerr_pass_dp_fail_multiview'])
