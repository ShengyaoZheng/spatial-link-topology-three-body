import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import json
import math
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import prod_pipeline as pp
from solver_nb import solve_periodic_ms, unpack_u
from dop853_flow import rhs_state
from dmin_tiled import min_dist_tiled
import gauss_exact as eg
from isotopy_gauss import isotopic_gauss_pair
HERE = os.path.dirname(os.path.abspath(__file__))
M_LO_C = 0.9983898829132158
M_HI_C = 1.0045196633473097
M_LO = M_LO_C + 1e-05
M_HI = M_HI_C - 1e-05
EPS_RDP = 1.5e-06
SEP_MARGIN = 2e-05
PAIRS = (('12', 0, 1), ('13', 0, 2), ('23', 1, 2))

def ms_step(u_seed, x0, T0, m_target, K_u, tol=1e-11, max_iter=14, budget=90000):
    un, rn, ok, work = solve_periodic_ms(np.ascontiguousarray(x0, dtype=np.float64), float(T0), float(m_target), K=int(K_u), max_iter=int(max_iter), tol=float(tol), work_budget=int(budget), seed_u=u_seed)
    un = np.asarray(un, dtype=np.float64)
    if ok and np.isfinite(rn) and (rn < 1e-09):
        return (un, float(rn), True)
    un2, rn2, ok2, _ = solve_periodic_ms(np.ascontiguousarray(x0, dtype=np.float64), float(T0), float(m_target), K=int(K_u), max_iter=20, tol=1e-12, work_budget=180000, seed_u=un)
    un2 = np.asarray(un2, dtype=np.float64)
    if ok2 and np.isfinite(rn2) and (rn2 < 1e-09):
        return (un2, float(rn2), True)
    return (un2, float(rn if np.isfinite(rn) else 1.0), False)

def analyze_u(uu, m3, do_glk=False):
    K_u = (len(uu) - 1) // 18
    X, T = unpack_u(uu, K_u)
    X = np.ascontiguousarray(X, dtype=np.float64)
    T = float(T)
    m3 = float(m3)

    def ode(t, y):
        out = np.empty(18, dtype=np.float64)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), m3, out)
        return out
    sol = solve_ivp(ode, (0.0, T), X[0].copy(), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True, max_step=T / 1500.0)
    rec = {'m3': m3, 'T': T, 'int_ok': bool(sol.success), 'close_err': 1.0}
    for ptag, i, j in PAIRS:
        rec[f'ok{i + 1}{j + 1}'] = False
        rec[f'L{i + 1}{j + 1}'] = -999999
        rec[f'dpoly{i + 1}{j + 1}'] = 0.0
        rec[f'dsim{i + 1}{j + 1}'] = 0.0
        rec[f'nseg{i + 1}{j + 1}'] = 0
        if do_glk:
            rec[f'glk{i + 1}{j + 1}'] = None
            rec[f'glk_ok{i + 1}{j + 1}'] = False
    if not sol.success:
        return (rec, None)
    yend = sol.sol(T)
    cerr = float(max((np.linalg.norm(yend[3 * b:3 * b + 3] - X[0][3 * b:3 * b + 3]) for b in range(3))))
    rec['close_err'] = cerr
    ts = np.linspace(0.0, T, 45000, endpoint=False)
    Y = sol.sol(ts)
    pos = [np.ascontiguousarray(Y[3 * b:3 * b + 3].T, dtype=np.float64) for b in range(3)]
    dsim = {'12': float(np.min(np.linalg.norm(pos[0] - pos[1], axis=1))), '13': float(np.min(np.linalg.norm(pos[0] - pos[2], axis=1))), '23': float(np.min(np.linalg.norm(pos[1] - pos[2], axis=1)))}
    polys = []
    for b in range(3):
        lp = np.ascontiguousarray(np.vstack([pos[b], pos[b][:1]]), dtype=np.float64)
        Ar = eg.rdp3d_open(lp, EPS_RDP)[:-1]
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        polys.append(Ar)
    for ptag, i, j in PAIRS:
        Ar, Br = (polys[i], polys[j])
        dp = float(min_dist_tiled(Ar, Br, Bsize=8))
        rec[f'dpoly{ptag}'] = dp
        rec[f'dsim{ptag}'] = dsim[ptag]
        rec[f'nseg{ptag}'] = int(min(len(Ar), len(Br)))
        okL, L = (False, -999999)
        if dp > SEP_MARGIN and cerr < 1e-07:
            Lc, okc = pp.poly_lk_certified(Ar, Br)
            if okc:
                okL, L = (True, int(Lc))
        rec[f'ok{ptag}'] = bool(okL)
        rec[f'L{ptag}'] = int(L) if okL else -999999
        if do_glk and okL:
            gv = float(eg._exact_glk_core(Ar, Br))
            rec[f'glk{ptag}'] = gv
            rec[f'glk_ok{ptag}'] = bool(abs(gv - L) < 1e-06)
    return (rec, (uu, polys))

def dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)

def seed_from_chain(ckpt_dir, tag, m_target):
    u = np.load(os.path.join(ckpt_dir, tag + '.npz'))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    un, rn, okms = ms_step(u, np.ascontiguousarray(X[0]), float(T), float(m_target), K_u)
    rec, _ = analyze_u(un, float(m_target), do_glk=False)
    rec['rn_ms'] = float(rn)
    rec['ms_ok'] = bool(okms)
    np.savez_compressed(os.path.join(ckpt_dir, tag + '_refined.npz'), u=un)
    return rec

def build_profile(u0_path, out_dir):
    ckpt_dir = os.path.join(out_dir, 'chain_u')
    os.makedirs(ckpt_dir, exist_ok=True)
    u0 = np.load(u0_path)['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    X0, T0 = unpack_u(u0, K_u)
    ua, rna, oka = ms_step(u0, np.ascontiguousarray(X0[0]), float(T0), 1.0, K_u)
    ra, _ = analyze_u(ua, 1.0, do_glk=False)
    ra.update({'direction': 'anchor', 'chain_idx': 0, 'rn_ms': float(rna), 'ms_ok': bool(oka), 'tag': 'anchor_1'})
    np.savez_compressed(os.path.join(ckpt_dir, 'anchor_1.npz'), u=ua)
    ndown = int(math.ceil((1.0 - M_LO) / 2.5e-05))
    nup = int(math.ceil((M_HI - 1.0) / 2.5e-05))
    all_pts = [ra]
    t0 = time.time()
    for sign, nsteps, direction in ((-1, ndown, 'down'), (1, nup, 'up')):
        prev_u = ua.copy()
        for k in range(1, nsteps + 1):
            m_t = float(1.0 + sign * k * 2.5e-05)
            tag = f'{direction}_{k:04d}'
            cjp = os.path.join(out_dir, tag + '.json')
            if os.path.exists(cjp) and os.path.exists(os.path.join(ckpt_dir, tag + '.npz')):
                rec = json.loads(open(cjp, encoding='utf-8').read())
                prev_u = np.load(os.path.join(ckpt_dir, tag + '.npz'))['u'].astype(np.float64)
            else:
                prev_X, prev_T = unpack_u(prev_u, K_u)
                un, rn, okms = ms_step(prev_u, np.ascontiguousarray(prev_X[0]), float(prev_T), m_t, K_u)
                rec, _ = analyze_u(un, m_t, do_glk=False)
                rec.update({'direction': direction, 'chain_idx': k, 'rn_ms': float(rn), 'ms_ok': bool(okms), 'tag': tag})
                np.savez_compressed(os.path.join(ckpt_dir, tag + '.npz'), u=un)
                dump_json(cjp, rec)
                prev_u = un
            all_pts.append(rec)
    all_pts = sorted(all_pts, key=lambda r: r['m3'])
    return (all_pts, ckpt_dir)

def tight_brackets(all_pts, ckpt_dir):
    tasks = []
    for ptag in ('12', '13', '23'):
        cert = [r for r in all_pts if r[f'ok{ptag}']]
        for a, b in zip(cert[:-1], cert[1:]):
            if a[f'L{ptag}'] != b[f'L{ptag}']:
                tasks.append((ptag, a['m3'], b['m3'], a[f'L{ptag}'], b[f'L{ptag}'], a.get('tag'), b.get('tag')))
    out_b = []
    for ptag, ma0, mb0, La, Lb, ta, tb in tasks:
        ua = np.load(os.path.join(ckpt_dir, ta + '.npz'))['u'].astype(np.float64)
        ub = np.load(os.path.join(ckpt_dir, tb + '.npz'))['u'].astype(np.float64)
        pool_u = [(ma0, ua), (mb0, ub)]
        ma, mb = (float(ma0), float(mb0))
        stop_reason = 'width_below_2e-7'
        for _ in range(16):
            if mb - ma <= 2e-07:
                break
            mid = 0.5 * (ma + mb)
            near = min(pool_u, key=lambda t: abs(t[0] - mid))
            K_u = (len(near[1]) - 1) // 18
            Xs, Ts = unpack_u(near[1], K_u)
            un, rn, okms = ms_step(near[1], np.ascontiguousarray(Xs[0]), float(Ts), mid, K_u)
            rec, _ = analyze_u(un, mid, do_glk=False)
            if rec[f'ok{ptag}'] and rec[f'L{ptag}'] == La:
                ma = float(mid)
                pool_u.append((ma, un))
            elif rec[f'ok{ptag}'] and rec[f'L{ptag}'] == Lb:
                mb = float(mid)
                pool_u.append((mb, un))
            else:
                stop_reason = 'uncertified_corridor_inside' if not rec[f'ok{ptag}'] else f"intermediate_value_{rec[f'L{ptag}']}"
                break
        out_b.append({'pair': ptag, 'm_lo': ma, 'm_hi': mb, 'L_lo': int(La), 'L_hi': int(Lb), 'width': float(mb - ma), 'both_cert': True, 'stop_reason': stop_reason})
    return out_b

def collision_audit(ua_path, n_points=145):
    from solver_nb import unpack_u as _uu
    u0 = np.load(ua_path)['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    X0, T0 = _uu(u0, K_u)
    out_pts = []
    for m in np.linspace(0.99865, 1.0, n_points):
        un, rn, okms = ms_step(u0, np.ascontiguousarray(X0[0]), float(T0), float(m), K_u)
        Xn, Tn = _uu(un, K_u)
        Tn = float(Tn)

        def ode(t, y):
            arr = np.empty(18, dtype=float)
            rhs_state(np.ascontiguousarray(y, dtype=np.float64), float(m), arr)
            return arr
        sol = solve_ivp(ode, (0.0, Tn), np.asarray(Xn[0], dtype=float), method='DOP853', rtol=1e-13, atol=1e-15, dense_output=True, max_step=Tn / 2000.0)
        ts = np.linspace(0.0, Tn, 4000, endpoint=False)
        Y = sol.sol(ts)

        def sep_t(t):
            yt = sol.sol(t)
            p1, p2, p3 = (yt[0:3], yt[3:6], yt[6:9])
            return min(float(np.linalg.norm(p1 - p2)), float(np.linalg.norm(p1 - p3)), float(np.linalg.norm(p2 - p3)))
        vals = np.array([sep_t(float(t)) for t in ts])
        ib = int(np.argmin(vals))
        t0 = ts[max(0, ib - 1)]
        t1 = ts[min(len(ts) - 1, ib + 1)]
        res = minimize_scalar(sep_t, bounds=(t0, t1), method='bounded', options={'xatol': 1e-12})
        out_pts.append({'m3': float(m), 'T': Tn, 'ms_rn': float(rn), 'min_simultaneous_star_gap_refined': float(res.fun), 'n_grid_local_min': float(vals[ib])})
    return out_pts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--u-file', default=os.path.join(HERE, 'repro_chen', 'chen48_u', 'u_0.npz'))
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'repro_ci0'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    all_pts, ckpt_dir = build_profile(args.u_file, args.out_dir)
    tight = tight_brackets(all_pts, ckpt_dir)
    gauss_checks = []
    chain_only = sorted([r for r in all_pts if r.get('direction') != 'anchor'], key=lambda x: x['m3'])
    anc_pts = [r for r in all_pts if r.get('direction') == 'anchor']
    sub_pts = [r for i_c, r in enumerate(chain_only) if i_c % 6 == 0] + anc_pts[:1]
    for r in sub_pts:
        tag = r['tag']
        u = np.load(os.path.join(ckpt_dir, tag + '.npz'))['u'].astype(np.float64)
        rec, pack = analyze_u(u, r['m3'], do_glk=False)
        checks = []
        if pack is not None:
            polys = pack[1]
            for ptag, ii, jj in (('12', 0, 1), ('13', 0, 2), ('23', 1, 2)):
                if rec[f'ok{ptag}']:
                    gv, ec_u, dmin_c, isob = isotopic_gauss_pair(polys[ii], polys[jj], dp_hint=rec[f'dpoly{ptag}'], ec_cap=5e-05, max_prod=30000000)
                    checks.append({'pair': ptag, 'L': rec[f'L{ptag}'], 'glk': gv, 'match': bool(gv is not None and abs(gv - rec[f'L{ptag}']) < 1e-06), 'eps_coarse': ec_u, 'dmin_coarse': dmin_c, 'isotopy_bound': isob})
        gauss_checks.append({'m3': r['m3'], 'checks': checks})
    ev = sum((len(g['checks']) for g in gauss_checks))
    okm = sum((sum((1 for c in g['checks'] if c['match'])) for g in gauss_checks))
    ca = collision_audit(args.u_file, n_points=145)
    out = {'window_lo': M_LO, 'window_hi': M_HI, 'm3_lo_chen': M_LO_C, 'm3_hi_chen': M_HI_C, 'n_points': len(all_pts), 'n_ms_ok': int(sum((1 for r in all_pts if r['ms_ok']))), 'tight_brackets': tight, 'gauss_crosscheck_evals': ev, 'gauss_crosscheck_matches': okm, 'collision_audit_min_gap': min((p['min_simultaneous_star_gap_refined'] for p in ca)), 'profile': all_pts, 'collision_audit_points': ca}
    dump_json(os.path.join(args.out_dir, 'ci0_profile_clean.json'), out)
    print('CI0 DONE: n_points=', len(all_pts), 'tight_brackets=', len(tight), 'gauss match=', f'{okm}/{ev}', 'min simultaneous star gap=', out['collision_audit_min_gap'], flush=True)
if __name__ == '__main__':
    main()
