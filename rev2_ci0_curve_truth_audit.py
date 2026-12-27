import os
from _pkg_paths import in_fin, out_dir, ci0_u_dir
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys, glob, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.integrate import solve_ivp
from dop853_flow import rhs_state
from solver_nb import unpack_u, solve_periodic_ms, ms_res, f_rhs
from dmin_tiled import min_dist_tiled
import prod_pipeline as pp
from poly_builder import orbit_polyline_fast
from fast_lk_proj import poly_lk_exact

pr = pd.read_parquet(in_fin('ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
us_all = [np.load(f)['u'].astype(np.float64) for f in sorted(glob.glob(os.path.join(ci0_u_dir(), '*.npz')))]
T_prof = pr['T'].to_numpy(); M_prof = pr['m3'].to_numpy()
row_u = {}
for u in us_all:
    k = int(np.argmin(np.abs(T_prof - u[-1])))
    row_u[round(float(M_prof[k]), 14)] = u
m_keys = sorted(row_u.keys())
ms_arr = np.array(m_keys)
u_list = [row_u[m] for m in m_keys]
L12_pr = dict(zip(pr['m3'].tolist(), pr['L12'].tolist()))
L23_pr = dict(zip(pr['m3'].tolist(), pr['L23'].tolist()))
dp12_pr = dict(zip(pr['m3'].tolist(), pr['dpoly12'].tolist()))
dp23_pr = dict(zip(pr['m3'].tolist(), pr['dpoly23'].tolist()))

def ms_exact_at(mv, u_seed):
    u = np.array(u_seed, dtype=np.float64).copy()
    best_u, best_rn = u.copy(), 1e300
    for outer in range(6):
        un, rn, ok, w = solve_periodic_ms(u[:18], float(u[-1]), float(mv), K=32, max_iter=20, tol=1e-12, work_budget=50000000, seed_u=u)
        if un is not None and np.isfinite(rn) and rn < best_rn:
            best_u, best_rn = un.copy(), float(rn)
        if best_rn < 1e-12:
            break
        u = best_u.copy()
    X, T = unpack_u(best_u, 32)
    X0 = X[0]
    f0 = f_rhs(X0, float(mv)); cv = f0/np.linalg.norm(f0)
    r, okr, _ = ms_res(best_u, float(mv), 32, cv, float(np.dot(cv, X0)))
    rmax = float(np.max(np.abs(r))) if okr else 1e99
    return best_u, X, float(T), rmax

def work_one(mv):
    t0 = time.time()
    k = int(np.argmin(np.abs(ms_arr - mv)))
    u, X, T, rms = ms_exact_at(mv, u_list[k])
    def ode(t, y):
        out = np.empty(18, dtype=np.float64)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), float(mv), out)
        return out
    sol = solve_ivp(ode, (0.0, T), X[0].copy(), method='DOP853', rtol=1e-13, atol=1e-15, dense_output=True, max_step=T/1200.0)
    out = {'m3': mv, 'ms_res_inf': rms, 'T': T}
    ng = 1000
    sg = np.linspace(0, 1, ng, endpoint=False)
    Yg = sol.sol(sg * T)
    for ptag, i, j in (('12', 0, 1), ('23', 1, 2)):
        Pi = Yg[3*i:3*i+3].T; Pj = Yg[3*j:3*j+3].T
        aa = np.sum(Pi*Pi, axis=1)[:,None]; bb = np.sum(Pj*Pj, axis=1)[None,:]
        D = np.maximum(aa + bb - 2*(Pi@Pj.T), 0)
        loc = np.ones_like(D, dtype=bool)
        for dr in (-2,-1,0,1,2):
            for dc in (-2,-1,0,1,2):
                if dr==0 and dc==0: continue
                loc &= (D <= np.roll(np.roll(D, dr, 0), dc, 1))
        loc &= (D < (2e-2)**2)
        rr, cc = np.nonzero(loc)
        P = np.column_stack([sg[rr], sg[cc]]).astype(float)  # (B, 2)
        Bn = len(P)
        if Bn == 0:
            out[f'dmin_curve_{ptag}'] = None
        else:
            for it in range(22):
                ts_eval = np.empty(2*Bn)
                ts_eval[0::2] = P[:,0]*T
                ts_eval[1::2] = P[:,1]*T
                Yb = sol.sol(ts_eval)  # (18, 2B)
                y1 = Yb[:, 0::2]  # (18, B)
                y2 = Yb[:, 1::2]
                F = (y1[3*i:3*i+3] - y2[3*j:3*j+3]).T  # (B, 3)
                fnorm = np.linalg.norm(F, axis=1)
                # velocities -> derivatives wrt phase (multiply by T)
                v1 = y1[3*i+9:3*i+12].T * T
                v2 = -y2[3*j+9:3*j+12].T * T
                # solve 2x2 normal equations J^T J delta = -J^T F for all B basins vectorized
                J00 = np.sum(v1*v1, axis=1); J01 = np.sum(v1*v2, axis=1); J11 = np.sum(v2*v2, axis=1)
                r0 = np.sum(v1*F, axis=1); r1 = np.sum(v2*F, axis=1)
                detJ = J00*J11 - J01*J01 + 1e-30
                d0 = (-r0*J11 + r1*J01) / detJ
                d1 = (-J00*r1 + J01*r0) / detJ
                # line search damping per basin (vectorized)
                step_norm = np.maximum(np.abs(d0), np.abs(d1))
                scale = np.where(step_norm > 0.004, 0.004 / np.maximum(step_norm, 1e-30), 1.0)
                d0 = d0 * scale; d1 = d1 * scale
                # simple backtracking alpha vectorized over 5 halvings
                alpha = np.ones(Bn)
                f_cur = fnorm*fnorm
                for ls in range(5):
                    Pc = (P + np.column_stack([d0*alpha, d1*alpha])) % 1.0
                    tse = np.empty(2*Bn); tse[0::2] = Pc[:,0]*T; tse[1::2] = Pc[:,1]*T
                    Yc = sol.sol(tse)
                    Fc = (Yc[3*i:3*i+3][:, 0::2] - Yc[3*j:3*j+3][:, 1::2]).T
                    fnew = np.sum(Fc*Fc, axis=1)
                    accept = (fnew <= f_cur) | (alpha <= 1e-4)
                    alpha = np.where(accept, alpha, alpha*0.5)
                P = (P + np.column_stack([d0*alpha, d1*alpha])) % 1.0
            ts_eval = np.empty(2*Bn); ts_eval[0::2] = P[:,0]*T; ts_eval[1::2] = P[:,1]*T
            Yb = sol.sol(ts_eval)
            F = (Yb[3*i:3*i+3][:, 0::2] - Yb[3*j:3*j+3][:, 1::2]).T
            fnorm = np.linalg.norm(F, axis=1)
            ib = int(np.argmin(fnorm))
            v1b = Yb[3*i+9:3*i+12, 2*ib]; v2b = Yb[3*j+9:3*j+12, 2*ib+1]
            th = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(v1b, v2b)))/(np.linalg.norm(v1b)*np.linalg.norm(v2b))))))
            out[f'dmin_curve_{ptag}'] = float(fnorm[ib])
            out[f'p_best_{ptag}'] = [float(P[ib,0]), float(P[ib,1])]
            out[f'theta_best_{ptag}'] = th
    # certified polylines with segment envelopes at two tolerances: 2e-5 (coarse) and 5e-8 (ultra fine)
    for tag, tol in (('fine5em8', 5e-8), ('coarse2em5', 2e-5)):
        V, E, nv, sm, okp = orbit_polyline_fast(X, T, float(mv), tol, max_total_pts=250000)
        out[f'Npoly_{tag}'] = int(nv)
        for ptag, i, j in (('12', 0, 1), ('23', 1, 2)):
            Va = np.ascontiguousarray(V[i]); Vb = np.ascontiguousarray(V[j])
            lb = float(pp._lb_pair(Va, Vb, E))
            dp_poly = float(min_dist_tiled(Va, Vb, Bsize=8))
            Lp = poly_lk_exact(Va, Vb)[0]
            # also poly_lk_certified if small enough or lb>margin
            out[f'dlb_{tag}_{ptag}'] = lb
            out[f'dpoly_{tag}_{ptag}'] = dp_poly
            out[f'Lpoly_{tag}_{ptag}'] = Lp
    # nearest original saved profile row Lk for comparison
    kr = int(np.argmin(np.abs(M_prof - mv)))
    out['L12_profile_nearest_row'] = int(pr.iloc[kr]['L12']) if bool(pr.iloc[kr]['ok12']) else None
    out['L23_profile_nearest_row'] = int(pr.iloc[kr]['L23']) if bool(pr.iloc[kr]['ok23']) else None
    out['m3_nearest_row'] = float(M_prof[kr])
    out['runtime_s'] = time.time() - t0
    return out

if __name__ == '__main__':
    t0 = time.time()
    m12 = np.linspace(1.00303, 1.00345, 43).tolist()
    m23 = np.linspace(0.99879, 0.99897, 37).tolist()
    m_list = sorted(m12 + m23)
    results = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(work_one, m_list, chunksize=1):
            results.append(r)
            if len(results) % 5 == 0 or len(results) == len(m_list):
                print(f'completed {len(results)}/{len(m_list)} in {time.time()-t0:.1f}s', flush=True)
    results.sort(key=lambda r: r['m3'])
    json.dump(results, open(os.path.join(out_dir('repro_rev2'), 'ci0_continuous_dmin_and_lk_audit.json'), 'w'), indent=2)
    print('\n=== PAIR 12 CORRIDOR TABLE ===', flush=True)
    for r in results:
        if r['m3'] > 1.003:
            print(f"m3={r['m3']:.9f} curve_dmin12={r['dmin_curve_12']:.3e} (th={r['theta_best_12']:.2f}) | lb5em8={r['dlb_fine5em8_12']:.3e} L_5em8={r['Lpoly_fine5em8_12']} | lb2em5={r['dlb_coarse2em5_12']:.3e} L_2em5={r['Lpoly_coarse2em5_12']} | msres={r['ms_res_inf']:.1e} rt={r['runtime_s']:.1f}s", flush=True)
    print('\n=== PAIR 23 CORRIDOR TABLE ===', flush=True)
    for r in results:
        if r['m3'] < 1.0:
            print(f"m3={r['m3']:.9f} curve_dmin23={r['dmin_curve_23']:.3e} (th={r['theta_best_23']:.2f}) | lb5em8={r['dlb_fine5em8_23']:.3e} L_5em8={r['Lpoly_fine5em8_23']} | lb2em5={r['dlb_coarse2em5_23']:.3e} L_2em5={r['Lpoly_coarse2em5_23']} | msres={r['ms_res_inf']:.1e} rt={r['runtime_s']:.1f}s", flush=True)
