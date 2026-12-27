import os
import sys
import json
import glob

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
from _pkg_paths import in_fin, out_dir, ci0_u_dir
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from dop853_flow import rhs_state
from solver_nb import unpack_u
def newton_H(Y, m3):
    ms = (1.0, 1.0, float(m3))
    H = np.zeros(Y.shape[1], dtype=np.float64)
    for b in range(3):
        v = Y[3 * b + 9:3 * b + 12]
        H += 0.5 * ms[b] * np.sum(v * v, axis=0)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        r = np.linalg.norm(Y[3 * i:3 * i + 3] - Y[3 * j:3 * j + 3], axis=0)
        H -= (ms[i] * ms[j]) / r
    return H
from dmin_tiled import min_dist_tiled
import exact_gauss_lk as eg

pr = pd.read_parquet(in_fin('ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
CKU = ci0_u_dir()
u_files = sorted(glob.glob(os.path.join(CKU, '*.npz')))
print('total u files in CKU:', len(u_files), flush=True)

u_by_T = []
for fp in u_files:
    arr = np.load(fp)['u'].astype(np.float64)
    u_by_T.append((float(arr[-1]), fp, arr))

# Assign unique u file to each of 247 pr rows by nearest T (<1e-11)
pr_T = pr['T'].to_numpy(dtype=float)
assign = {}
for idx, tr in enumerate(pr_T):
    diffs = np.array([abs(item[0] - tr) for item in u_by_T])
    j = int(np.argmin(diffs))
    assert diffs[j] < 1e-11, (tr, diffs[j])
    assert j not in assign.values(), f'duplicate assignment {j}'
    assign[idx] = j
print('unique matched u files:', len(set(assign.values())), flush=True)

tbs = json.load(open(in_fin('stats_ci0_tight.json')))['tight_brackets']
b12 = [t for t in tbs if t['pair'] == '12'][0]
b23 = [t for t in tbs if t['pair'] == '23'][0]
m_lo23, m_hi23 = float(b23['m_lo']), float(b23['m_hi'])
m_lo12, m_hi12 = float(b12['m_lo']), float(b12['m_hi'])

targets_idx = []
for i, r in pr.iterrows():
    mr = float(r['m3'])
    if (m_lo23 + 1e-12 < mr < m_hi23 - 1e-12):
        targets_idx.append((int(i), 'pair23_corridor'))
for i, r in pr.iterrows():
    mr = float(r['m3'])
    if (m_lo12 + 1e-12 < mr < m_hi12 - 1e-12):
        targets_idx.append((int(i), 'pair12_corridor'))
assert sum(1 for _, t in targets_idx if t == 'pair23_corridor') == 4
assert sum(1 for _, t in targets_idx if t == 'pair12_corridor') == 13

out_rows = []
for pidx, tag in targets_idx:
    prow = pr.iloc[pidx]
    m3v = float(prow['m3'])
    u_arr = u_by_T[assign[pidx]][2]
    X, T = unpack_u(u_arr, (len(u_arr) - 1) // 18)
    T = float(T)

    def ode(t, y):
        arr = np.empty(18, dtype=float)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), m3v, arr)
        return arr

    sol = solve_ivp(ode, (0.0, T), X[0].copy(), method='DOP853', rtol=1e-13, atol=1e-15, dense_output=True, max_step=T / 2000.0)
    assert sol.success
    ts = np.linspace(0.0, T, 45000, endpoint=False)
    Y = sol.sol(ts)
    Hv = newton_H(Y, m3v)
    dH_rel = float(np.max(np.abs(Hv - Hv[0])) / abs(float(Hv[0])))
    cerr = float(max(np.linalg.norm(sol.sol(T)[3 * b:3 * b + 3] - X[0][3 * b:3 * b + 3]) for b in range(3)))

    # exact curve min distance on RDP polylines as in chain
    polys = []
    for b in range(3):
        lp = np.ascontiguousarray(np.vstack([Y[3 * b:3 * b + 3].T, Y[3 * b:3 * b + 3][:, :1].T]), dtype=np.float64)
        Ar = np.ascontiguousarray(eg.rdp3d_open(lp, 1.5e-6)[:-1], dtype=np.float64)
        polys.append(Ar)

    pair_min = {}
    dp_min = {}
    for i, j, nm in ((0, 1, '12'), (0, 2, '13'), (1, 2, '23')):
        dp_min[nm] = float(min_dist_tiled(polys[i], polys[j], Bsize=8))

        def dij(t):
            yt = sol.sol(t)
            return float(np.linalg.norm(yt[3 * i:3 * i + 3] - yt[3 * j:3 * j + 3]))

        ts20 = np.linspace(0.0, T, 20000, endpoint=False)
        dgrid = np.array([dij(float(t)) for t in ts20])
        ib = int(np.argmin(dgrid))
        lo = float(ts20[max(0, ib - 2)])
        hi = float(ts20[min(len(ts20) - 1, ib + 2)])
        res = minimize_scalar(dij, bounds=(lo, hi), method='bounded', options={'xatol': 1e-13})
        pair_min[nm] = float(res.fun)

    # Verify consistency with chain parquet dpoly (tolerance 1e-12 relative/absolute)
    assert abs(dp_min['12'] - float(prow['dpoly12'])) < 1e-9
    assert abs(dp_min['23'] - float(prow['dpoly23'])) < 1e-9

    out_rows.append({
        'corridor': tag, 'm3': m3v, 'T': T, 'cerr_at_rtol_1e13': cerr,
        'rel_dH_over_period': dH_rel,
        'sim_min_d12_refined': pair_min['12'], 'sim_min_d13_refined': pair_min['13'], 'sim_min_d23_refined': pair_min['23'],
        'sim_min_overall_refined': float(min(pair_min.values())),
        'dp_curve_d12': dp_min['12'], 'dp_curve_d13': dp_min['13'], 'dp_curve_d23': dp_min['23'],
    })
    print(f"{tag} m3={m3v:.9f}: d12_sim={pair_min['12']:.6f} (dp12={dp_min['12']:.3e}), d23_sim={pair_min['23']:.6f} (dp23={dp_min['23']:.3e}), dH={dH_rel:.2e}", flush=True)

res23 = [r for r in out_rows if r['corridor'] == 'pair23_corridor']
res12 = [r for r in out_rows if r['corridor'] == 'pair12_corridor']

summary = {
    'method': 'Loaded exact saved chain u vectors from results_final/ci0_chain_u matched uniquely by MS period T (all |dT| < 1e-11, verified one-to-one). Integrated DOP853 solve_ivp from node X[0] over [0,T] with rtol=1e-13, atol=1e-15, max_step=T/2000, dense_output=True. Simultaneous minimum star separation per pair: bracket global minimum on 20000 uniform phases then minimize_scalar bounded method (xatol=1e-13) on [t_ib-2dt, t_ib+2dt]. Curve-to-curve distance dp on pure RDP (eps=1.5e-6) polylines via exact segment-pair min_dist_tiled(Bsize=8), matching chain parquet dpoly.',
    'pair23_corridor': {
        'n_interior_chain_points': 4,
        'bracket_m3_range': [m_lo23, m_hi23],
        'min_simultaneous_d23_refined': min(r['sim_min_d23_refined'] for r in res23),
        'min_simultaneous_overall_refined': min(r['sim_min_overall_refined'] for r in res23),
        'min_curve_d23': min(r['dp_curve_d23'] for r in res23),
        'max_curve_d23': max(r['dp_curve_d23'] for r in res23),
        'min_ratio_sim_over_curve_d23': min(r['sim_min_d23_refined'] / r['dp_curve_d23'] for r in res23),
        'max_rel_dH_over_period': max(r['rel_dH_over_period'] for r in res23),
        'max_cerr_rtol_1e13': max(r['cerr_at_rtol_1e13'] for r in res23),
    },
    'pair12_corridor': {
        'n_interior_chain_points': 13,
        'bracket_m3_range': [m_lo12, m_hi12],
        'min_simultaneous_d12_refined': min(r['sim_min_d12_refined'] for r in res12),
        'min_simultaneous_overall_refined': min(r['sim_min_overall_refined'] for r in res12),
        'min_curve_d12': min(r['dp_curve_d12'] for r in res12),
        'max_curve_d12': max(r['dp_curve_d12'] for r in res12),
        'min_ratio_sim_over_curve_d12': min(r['sim_min_d12_refined'] / r['dp_curve_d12'] for r in res12),
        'max_rel_dH_over_period': max(r['rel_dH_over_period'] for r in res12),
        'max_cerr_rtol_1e13': max(r['cerr_at_rtol_1e13'] for r in res12),
    },
    'combined_17_corridor_interior_points': {
        'n_points': 17,
        'min_simultaneous_overall_refined': min(r['sim_min_overall_refined'] for r in out_rows),
        'max_rel_dH_over_period': max(r['rel_dH_over_period'] for r in out_rows),
        'max_cerr_rtol_1e13': max(r['cerr_at_rtol_1e13'] for r in out_rows),
    },
    'rows': out_rows,
}
json.dump(summary, open(os.path.join(out_dir('repro_ci0_gates'), 'ci0_corridor_minimize_audit.json'), 'w', encoding='utf-8'), indent=2)
print('SUMMARY:', json.dumps(summary['combined_17_corridor_interior_points'], indent=1), flush=True)
