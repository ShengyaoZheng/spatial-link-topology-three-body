import os
from _pkg_paths import in_fin, out_dir, ci0_u_dir
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys, glob, json, time, hashlib
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dop853_flow import rhs_state
from solver_nb import unpack_u, solve_periodic_ms, ms_res, f_rhs
import prod_pipeline as pp
from poly_builder import orbit_polyline_fast
from fast_lk_proj import poly_lk_exact

t_start = time.time()
pr = pd.read_parquet(in_fin('ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
us_all = [np.load(f)['u'].astype(np.float64) for f in sorted(glob.glob(os.path.join(ci0_u_dir(), '*.npz')))]
T_prof = pr['T'].to_numpy(); M_prof = pr['m3'].to_numpy()
row_u = {}
for u in us_all:
    k = int(np.argmin(np.abs(T_prof - u[-1])))
    row_u[round(float(M_prof[k]), 14)] = u
ms_arr = np.array(sorted(row_u.keys()))
u_list = [row_u[m] for m in ms_arr]

def nearest_cached_u(mv):
    return u_list[int(np.argmin(np.abs(ms_arr - mv)))]

def ms_exact_at(mv, u_seed=None):
    if u_seed is None:
        u_seed = nearest_cached_u(mv)
    u0_ref = np.array(u_seed, dtype=np.float64).copy()
    u = u0_ref.copy()
    best_u, best_rn = u.copy(), 1e300
    for outer in range(6):
        un, rn, ok, w = solve_periodic_ms(u0_ref[:18], float(u0_ref[-1]), float(mv), K=32, max_iter=20, tol=1e-12, work_budget=80000000, seed_u=u)
        if un is not None and np.isfinite(rn) and rn < best_rn:
            best_u, best_rn = un.copy(), float(rn)
        if best_rn < 1e-12:
            break
        u = best_u.copy()
    return best_u, best_rn

def ode_rhs(mv):
    def ode(t, y):
        out = np.empty(18, dtype=np.float64)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), float(mv), out)
        return out
    return ode

def integrate_dense(mv, X0, T, rtol=1e-13, atol=1e-15):
    sol = solve_ivp(ode_rhs(mv), (0.0, float(T)), np.ascontiguousarray(X0, dtype=np.float64), method='DOP853', rtol=rtol, atol=atol, dense_output=True, max_step=float(T)/1500.0)
    return sol

class FastModel:
    def __init__(self, i, j, m_a, m_b, n_m=25, n_ph=32768):
        self.i, self.j, self.m_a, self.m_b, self.n_m, self.n_ph = i, j, m_a, m_b, n_m, n_ph
        self.mid, self.half = 0.5*(m_a+m_b), 0.5*(m_b-m_a)
        self.x_lob = np.cos(np.pi * np.arange(n_m) / (n_m - 1))
        self.w_lob = np.array([(-1.0)**k for k in range(n_m)]) * np.array([0.5] + [1.0]*(n_m - 2) + [0.5])
        self.m_nodes = self.mid + self.half * self.x_lob
        self.ph = np.arange(n_ph) / n_ph
        key = hashlib.md5(f'{i},{j},{m_a:.15f},{m_b:.15f},{n_m},{n_ph}'.encode()).hexdigest()[:12]
        cache = os.path.join(out_dir('repro_cache/corridor_model'), f'ci0_corridor_model_cache_{i}{j}_{key}.npz')
        if os.path.exists(cache):
            z = np.load(cache)
            self.Pi_nodes, self.Pj_nodes, self.V_i, self.V_j, self.uc_nodes = z['Pi_nodes'], z['Pj_nodes'], z['V_i'], z['V_j'], z['uc_nodes']
        else:
            Pi_nodes = np.zeros((n_m, n_ph, 3)); Pj_nodes = np.zeros((n_m, n_ph, 3))
            V_i = np.zeros((n_m, n_ph, 3)); V_j = np.zeros((n_m, n_ph, 3))
            with mp.Pool(4) as pool:
                results = pool.map(_ms_worker, [(float(mv), nearest_cached_u(float(mv))) for mv in self.m_nodes])
            self.uc_nodes = np.array([r[0] for r in results])
            for k_m, uc in enumerate(self.uc_nodes):
                X, T = unpack_u(uc, 32); T = float(T)
                Y = integrate_dense(float(self.m_nodes[k_m]), X[0], T).sol(self.ph * T)
                Pi_nodes[k_m] = Y[3*i:3*i+3].T; V_i[k_m] = Y[3*i+9:3*i+12].T * T
                Pj_nodes[k_m] = Y[3*j:3*j+3].T; V_j[k_m] = Y[3*j+9:3*j+12].T * T
            self.Pi_nodes, self.Pj_nodes, self.V_i, self.V_j = Pi_nodes, Pj_nodes, V_i, V_j
            np.savez(cache, Pi_nodes=Pi_nodes, Pj_nodes=Pj_nodes, V_i=V_i, V_j=V_j, uc_nodes=self.uc_nodes)

    def lagrange_m(self, mv):
        x = (mv - self.mid) / self.half
        diffs = x - self.x_lob
        idx0 = int(np.argmin(np.abs(diffs)))
        if abs(diffs[idx0]) < 1e-13:
            w = np.zeros(self.n_m); w[idx0] = 1.0
            return w
        num = self.w_lob / diffs
        return num / np.sum(num)

    def positions_at_m(self, mv, stride=1):
        wm = self.lagrange_m(mv)
        Pi = np.sum(wm[:, None, None] * self.Pi_nodes, axis=0)[::stride]
        Pj = np.sum(wm[:, None, None] * self.Pj_nodes, axis=0)[::stride]
        return Pi, Pj

    def eval(self, mv, p1, p2):
        wm = self.lagrange_m(mv)
        n_ph = self.n_ph
        pf1 = (p1 % 1.0) * n_ph; k1 = int(pf1); h1 = pf1 - k1
        k1a = k1 % n_ph; k1b = (k1 + 1) % n_ph
        A_nodes = (2*h1**3 - 3*h1**2 + 1)*self.Pi_nodes[:, k1a, :] + ((h1**3 - 2*h1**2 + h1)/n_ph)*self.V_i[:, k1a, :] + (-2*h1**3 + 3*h1**2)*self.Pi_nodes[:, k1b, :] + ((h1**3 - h1**2)/n_ph)*self.V_i[:, k1b, :]
        pf2 = (p2 % 1.0) * n_ph; k2 = int(pf2); h2 = pf2 - k2
        k2a = k2 % n_ph; k2b = (k2 + 1) % n_ph
        B_nodes = (2*h2**3 - 3*h2**2 + 1)*self.Pj_nodes[:, k2a, :] + ((h2**3 - 2*h2**2 + h2)/n_ph)*self.V_j[:, k2a, :] + (-2*h2**3 + 3*h2**2)*self.Pj_nodes[:, k2b, :] + ((h2**3 - h2**2)/n_ph)*self.V_j[:, k2b, :]
        Pa = np.sum(wm[:, None] * A_nodes, axis=0)
        Pb = np.sum(wm[:, None] * B_nodes, axis=0)
        return Pa - Pb, Pa

def _ms_worker(args):
    mv, us = args
    uc, rn = ms_exact_at(mv, us)
    return uc, rn

def _polish_lm_worker(args):
    mv0, p10, p20, u_ref, i, j = args
    u_cur = np.array(u_ref, dtype=np.float64).copy()
    def G_ex(z):
        nonlocal u_cur
        mv = float(z[2]); p1 = float(z[0]); p2 = float(z[1])
        un, rn, ok, _ = solve_periodic_ms(u_cur[:18], float(u_cur[-1]), mv, K=32, max_iter=12, tol=1e-12, work_budget=80000000, seed_u=u_cur)
        if un is not None and np.isfinite(rn) and rn < 1e-9:
            u_cur = un.copy()
        X, T = unpack_u(u_cur, 32); T = float(T)
        sol = integrate_dense(mv, X[0], T, rtol=1e-13, atol=1e-15)
        y1 = sol.sol(p1*T); y2 = sol.sol(p2*T)
        return y1[3*i:3*i+3] - y2[3*j:3*j+3]
    ls = least_squares(G_ex, [p10, p20, mv0], method='lm', xtol=1e-13, ftol=1e-13, max_nfev=80)
    p1, p2, mv = float(ls.x[0] % 1.0), float(ls.x[1] % 1.0), float(ls.x[2])
    # clean independent re-integration from exact converged MS at fixed phase anchor
    uc, rn_ms = ms_exact_at(mv, u_cur)
    X, T = unpack_u(uc, 32); T = float(T)
    sol = integrate_dense(mv, X[0], T, rtol=1e-13, atol=1e-15)
    # refine (p1, p2) alone on this fixed exact orbit so cres minimal
    def G2(pp_):
        y1 = sol.sol(pp_[0]*T); y2 = sol.sol(pp_[1]*T)
        return y1[3*i:3*i+3] - y2[3*j:3*j+3]
    ls2 = least_squares(G2, [p1, p2], method='lm', xtol=1e-14, ftol=1e-14, max_nfev=40)
    p1, p2 = float(ls2.x[0] % 1.0), float(ls2.x[1] % 1.0)
    y1 = sol.sol(p1*T); y2 = sol.sol(p2*T)
    cres = float(np.max(np.abs(y1[3*i:3*i+3] - y2[3*j:3*j+3])))
    v1 = y1[3*i+9:3*i+12]; v2 = y2[3*j+9:3*j+12]
    theta = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(v1, v2)))/(np.linalg.norm(v1)*np.linalg.norm(v2))))))
    # crossing Jacobian condition number on (t1, t2) partials at fixed m (for transversality of spatial crossing locally)
    lag = float(((p1 - p2 + 0.5) % 1.0) - 0.5)
    ts_s = np.linspace(0, T, 40000, endpoint=False)
    Ys = sol.sol(ts_s)
    dsim_pair = float(np.min(np.linalg.norm(Ys[3*i:3*i+3].T - Ys[3*j:3*j+3].T, axis=1)))
    dsim_all = min(float(np.min(np.linalg.norm(Ys[0:3].T - Ys[3:6].T, axis=1))), float(np.min(np.linalg.norm(Ys[0:3].T - Ys[6:9].T, axis=1))), float(np.min(np.linalg.norm(Ys[3:6].T - Ys[6:9].T, axis=1))))
    f0 = f_rhs(X[0], float(mv)); cv = f0/np.linalg.norm(f0)
    r_seam, _, _ = ms_res(uc, float(mv), 32, cv, float(np.dot(cv, X[0])))
    seam_inf = float(np.max(np.abs(r_seam))) if r_seam is not None else 1e9
    return dict(m3_star=mv, phase1=p1, phase2=p2, phase_lag_cycles=lag, point=y1[3*i:3*i+3].tolist(), curve_point_res_inf=cres, ms_seam_res_inf=seam_inf, ms_ret_rn=float(rn_ms), T_at_star=T, tangent_angle_deg=theta, simultaneous_min_dist_this_pair=dsim_pair, min_simultaneous_dist_all_pairs=dsim_all)

def _lk_worker_top(args):
    mv, i, j = args
    uc, rn = ms_exact_at(mv, nearest_cached_u(mv))
    X, T = unpack_u(uc, 32); T = float(T)
    V, E, nv, sm, okp = orbit_polyline_fast(X, T, float(mv), 2e-8, max_total_pts=350000)
    Va = np.ascontiguousarray(V[i]); Vb = np.ascontiguousarray(V[j])
    lb = float(pp._lb_pair(Va, Vb, E))
    Lp = poly_lk_exact(Va, Vb)[0]
    f0 = f_rhs(X[0], float(mv)); cv = f0/np.linalg.norm(f0)
    r_seam, _, _ = ms_res(uc, float(mv), 32, cv, float(np.dot(cv, X[0])))
    seam_inf = float(np.max(np.abs(r_seam))) if r_seam is not None else 1e9
    return dict(m3=float(mv), lb=float(lb), L_poly=int(Lp), Npoly=int(nv), ms_seam_res_inf=seam_inf, L_cert=(int(Lp) if lb > 0 else None))

def run_pair(pair_num):
    i, j = (0, 1) if pair_num == '12' else (1, 2)
    tight = json.load(open(in_fin('stats_ci0_tight.json')))
    tb = {t['pair']: t for t in tight['tight_brackets']}[pair_num]
    m_lo, m_hi = float(tb['m_lo']), float(tb['m_hi'])
    m_a, m_b = m_lo - 3e-5, m_hi + 3e-5
    model = FastModel(i, j, m_a, m_b)
    print(f'pair {pair_num}: model ready ({time.time()-t_start:.1f}s)', flush=True)

    # KDTree local minima basin seeds + 4-fold shifts
    seeds = []
    for mv in np.linspace(m_lo, m_hi, 41):
        Pi, Pj = model.positions_at_m(mv, stride=4)
        d, idx = cKDTree(Pj).query(Pi)
        n = len(d)
        is_min = (d <= np.roll(d, 1)) & (d <= np.roll(d, -1)) & (d < 0.03)
        for k in np.nonzero(is_min)[0]:
            seeds.append((float(mv), float(k/n), float(idx[k]/n)))
    # cluster seeds by (m rounded to 4e-6, p1 rounded to 0.01) to reduce near-duplicate model solves
    seeds.sort(key=lambda s: (round(s[0]/4e-6), round(s[1]/0.01), s[0]))
    uniq_s = []
    for s0 in seeds:
        if not any(abs(s0[0]-q[0]) < 3e-6 and min(abs(s0[1]-q[1]), 1-abs(s0[1]-q[1])) < 0.008 and min(abs(s0[2]-q[2]), 1-abs(s0[2]-q[2])) < 0.008 for q in uniq_s):
            uniq_s.append(s0)
    print(f'pair {pair_num}: model seeds dedup = {len(uniq_s)}', flush=True)

    cand = []
    for mv0, p10, p20 in uniq_s:
        def Gm(zz):
            dv, _ = model.eval(float(zz[2]), float(zz[0]), float(zz[1]))
            return dv
        ls = least_squares(Gm, [p10, p20, mv0], method='lm', xtol=1e-12, ftol=1e-12, max_nfev=80)
        mv, p1, p2 = float(ls.x[2]), float(ls.x[0] % 1.0), float(ls.x[1] % 1.0)
        dv, _ = model.eval(mv, p1, p2)
        if np.max(np.abs(dv)) < 1e-5 and (m_a <= mv <= m_b):
            cand.append((mv, p1, p2))
    cand.sort()
    m_cand = []
    for mv, p1, p2 in cand:
        if not any(abs(mv-q[0]) < 2e-6 and min(abs(p1-q[1]), 1-abs(p1-q[1])) < 2e-3 and min(abs(p2-q[2]), 1-abs(p2-q[2])) < 2e-3 for q in m_cand):
            m_cand.append((mv, p1, p2))
    print(f'pair {pair_num}: distinct model root basins to polish = {len(m_cand)}', flush=True)

    tasks = []
    for mv0, p10, p20 in m_cand:
        u_ref = model.uc_nodes[int(np.argmin(np.abs(model.m_nodes - mv0)))].copy()
        tasks.append((mv0, p10, p20, u_ref, i, j))
    with mp.Pool(4) as pool:
        raw_ver = pool.map(_polish_lm_worker, tasks)
    print(f'pair {pair_num}: raw LM polished cres max = {max(r["curve_point_res_inf"] for r in raw_ver):.2e}', flush=True)
    verified = [r for r in raw_ver if r['curve_point_res_inf'] < 1e-9 and r['ms_seam_res_inf'] < 1e-10]
    verified.sort(key=lambda r: r['m3_star'])
    ded = []
    for r in verified:
        if not any(abs(r['m3_star']-q['m3_star']) < 1e-7 and np.max(np.abs(np.array(r['point']) - np.array(q['point']))) < 1e-5 for q in ded):
            ded.append(r)
    verified = ded
    print(f'pair {pair_num}: verified distinct roots (cres<1e-9, seam<1e-10) = {len(verified)}, inside saved corridor = {sum(1 for r in verified if m_lo < r["m3_star"] < m_hi)} ({time.time()-t_start:.1f}s)', flush=True)

    # Certified Lk staircase on uniform m grid (spacing ~ span/60) with lb > 0 certification
    m_grid = np.linspace(m_lo - 2e-6, m_hi + 2e-6, 61).tolist()
    # include local windows right around each root m* to bound individual jumps cleanly
    for r in verified:
        if m_lo < r['m3_star'] < m_hi:
            m_grid.append(r['m3_star'] - 1e-7)
            m_grid.append(r['m3_star'] + 1e-7)
    m_grid = sorted(set(round(float(v), 15) for v in m_grid))
    print(f'pair {pair_num}: computing {len(m_grid)} certified envelope points...', flush=True)
    with mp.Pool(4) as pool:
        lk_pts = pool.map(_lk_worker_top, [(mv, i, j) for mv in m_grid])
    lk_pts.sort(key=lambda d: d['m3'])
    cert_pts = [d for d in lk_pts if d['L_cert'] is not None and d['lb'] > 1e-8]
    n_cert = len(cert_pts)
    print(f'pair {pair_num}: certified points with lb > 1e-8: {n_cert}/{len(lk_pts)}', flush=True)

    # Assign each root jump: find certified points immediately left and right of root m* not crossing another root
    root_m = np.array([r['m3_star'] for r in verified])
    root_jumps = []
    for idx_r, mr in enumerate(root_m):
        prev_root = root_m[idx_r-1] if idx_r > 0 else -1e9
        next_root = root_m[idx_r+1] if idx_r+1 < len(root_m) else 1e9
        left_cands = [d for d in cert_pts if prev_root < d['m3'] < mr - 1e-9]
        right_cands = [d for d in cert_pts if mr + 1e-9 < d['m3'] < next_root]
        # pick closest certified left and right
        l_pt = max(left_cands, key=lambda d: d['m3']) if left_cands else None
        r_pt = min(right_cands, key=lambda d: d['m3']) if right_cands else None
        if l_pt is not None and r_pt is not None:
            root_jumps.append(dict(root_m3=mr, left_cert_m=l_pt['m3'], right_cert_m=r_pt['m3'], left_lb=l_pt['lb'], right_lb=r_pt['lb'], L_left=l_pt['L_cert'], L_right=r_pt['L_cert'], jump_cert=int(r_pt['L_cert'] - l_pt['L_cert'])))

    inside_roots = [r for r in verified if m_lo < r['m3_star'] < m_hi]
    inside_jumps = [j for j in root_jumps if m_lo < j['root_m3'] < m_hi]
    # certified L at outer ends
    cert_inside = [d for d in cert_pts if m_lo <= d['m3'] <= m_hi]
    L_first_in = cert_inside[0]['L_cert'] if cert_inside else None
    L_last_in = cert_inside[-1]['L_cert'] if cert_inside else None
    sum_j = sum(j['jump_cert'] for j in inside_jumps)
    expected = int(int(tb['L_hi']) - int(tb['L_lo']))

    out = dict(
        pair=f'pair{pair_num}',
        corridor_saved=dict(m_lo=m_lo, m_hi=m_hi, L_lo=int(tb['L_lo']), L_hi=int(tb['L_hi']), width=float(tb['width'])),
        n_verified_roots_total=len(verified),
        n_verified_roots_inside_saved_corridor=len(inside_roots),
        n_roots_with_certified_local_jump=len(root_jumps),
        n_roots_inside_with_certified_local_jump=len(inside_jumps),
        sum_local_certified_jumps_inside_saved_corridor=int(sum_j),
        expected_total_jump_L_hi_minus_L_lo=expected,
        conservation_matches_saved_corridor_L_change=bool(sum_j == expected and len(inside_jumps) == len(inside_roots)),
        certified_staircase_first_L_inside=L_first_in,
        certified_staircase_last_L_inside=L_last_in,
        roots=[dict(r, inside_saved_corridor=bool(m_lo < r['m3_star'] < m_hi)) for r in verified],
        root_local_jumps=root_jumps,
        certified_lk_points=lk_pts
    )
    out_path = os.path.join(out_dir('repro_rev2'), f'ci0_exact_crossings_pair{pair_num}.json')
    json.dump(out, open(out_path, 'w'), indent=2)
    print(f'=== pair {pair_num} SUMMARY ===', flush=True)
    print(json.dumps({k: v for k, v in out.items() if k not in ('roots', 'certified_lk_points')}, indent=2), flush=True)
    for r in verified:
        print('  root:', json.dumps(r), flush=True)
    print(f'pair {pair_num} done in {time.time()-t_start:.1f}s -> {out_path}', flush=True)

if __name__ == '__main__':
    run_pair(sys.argv[1])
