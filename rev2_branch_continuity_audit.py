import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import sys
import json
import glob
import time
import numpy as np
import pandas as pd

from _pkg_paths import in_fin, out_dir, ci0_u_dir

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
R_ROOT = in_fin()
OUT_DIR = out_dir('repro_rev2')

from solver_nb import solve_periodic_ms, unpack_u


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    pr = pd.read_parquet(os.path.join(R_ROOT, 'ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
    u_files = sorted(glob.glob(os.path.join(ci0_u_dir(), '*.npz')))
    assert len(u_files) >= 247
    u_by_T = []
    for fp in u_files:
        arr = np.load(fp)['u'].astype(np.float64)
        u_by_T.append((float(arr[-1]), fp, arr))
    pr_T = pr['T'].to_numpy(dtype=float)
    assign = {}
    for idx, tr in enumerate(pr_T):
        diffs = np.array([abs(item[0] - tr) for item in u_by_T])
        j = int(np.argmin(diffs))
        assert diffs[j] < 1e-11
        assert j not in assign.values()
        assign[idx] = j
    assert len(assign) == 247

    tbs = json.load(open(os.path.join(R_ROOT, 'stats_ci0_tight.json')))['tight_brackets']
    out = {}
    for tb in tbs:
        ptag = str(tb['pair'])
        if ptag not in ('12', '23'):
            continue
        m_lo, m_hi = float(tb['m_lo']), float(tb['m_hi'])
        i_lo = int(np.argmin(np.abs(pr['m3'].to_numpy() - m_lo)))
        u_lo = u_by_T[assign[i_lo]][2]
        K_u = (len(u_lo) - 1) // 18
        m_grid = np.linspace(m_lo, m_hi, 41)
        u_prev = u_lo.copy()
        T_prev = float(u_lo[-1])
        branch_rows = []
        max_step_du = 0.0
        max_step_dT_rel = 0.0
        T_list, rn_list = [], []
        for k, mk in enumerate(m_grid):
            u_sol, rn, okms, work = solve_periodic_ms(
                np.ascontiguousarray(u_prev[:18], dtype=np.float64), float(T_prev), float(mk),
                K=K_u, max_iter=30, tol=1e-12, work_budget=300000,
                seed_u=np.ascontiguousarray(u_prev, dtype=np.float64),
            )
            assert u_sol is not None and np.isfinite(rn) and rn < 1e-10
            Xk, Tk = unpack_u(u_sol, K_u)
            du = float(np.max(np.abs(u_sol[:-1] - u_prev[:-1])))
            dT_rel = abs(float(Tk) - T_prev) / T_prev
            if k > 0:
                max_step_du = max(max_step_du, du)
                max_step_dT_rel = max(max_step_dT_rel, dT_rel)
            T_prev = float(Tk)
            u_prev = u_sol.copy()
            T_list.append(float(Tk))
            rn_list.append(float(rn))
            branch_rows.append({'m3': float(mk), 'T': float(Tk), 'rn_ms': float(rn), 'du_inf_from_prev': du, 'dT_rel_from_prev': dT_rel})
        T_arr = np.array(T_list)
        dT_monotone = bool(np.all(np.diff(T_arr) >= 0) or np.all(np.diff(T_arr) <= 0))
        rec = {
            'pair': f'pair{ptag}', 'K_u': int(K_u), 'n_points': 41,
            'm_lo': m_lo, 'm_hi': m_hi, 'bracket_width': m_hi - m_lo,
            'n_ms_converged_rn_lt_1em10': int(sum(r < 1e-10 for r in rn_list)),
            'max_rn_ms': float(max(rn_list)),
            'max_step_du_inf': float(max_step_du),
            'max_step_dT_rel': float(max_step_dT_rel),
            'T_span': float(T_arr.max() - T_arr.min()),
            'T_monotone': dT_monotone,
            'rows': branch_rows,
        }
        out[f'pair{ptag}'] = rec
        print(f"pair{ptag}: n=41 converged={rec['n_ms_converged_rn_lt_1em10']} max rn={rec['max_rn_ms']:.4e} max du_inf={max_step_du:.4e} max dT_rel={max_step_dT_rel:.4e} T_span={rec['T_span']:.6e} mono={dT_monotone}", flush=True)
    out['elapsed_s'] = time.time() - t0
    fp_out = os.path.join(OUT_DIR, 'branch_continuity_audit.json')
    json.dump(out, open(fp_out, 'w'), indent=2)
    print('WROTE', fp_out, 'elapsed', round(out['elapsed_s'], 1), flush=True)


if __name__ == '__main__':
    main()
