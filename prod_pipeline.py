import numpy as np
from solver_nb import solve_periodic_ms, split_u, unpack_u
from poly_builder import orbit_polyline_fast as orbit_polyline
from dmin_bounds import dmin_lb_core
from poly_builder import orbit_polyline_fast as orbit_polyline
from fast_topo_v2 import poly_lk_certified
from dmin_tiled import min_dist_tiled
from fast_topo_v2 import poly_lk_certified
PAIRS = (('12', 0, 1), ('13', 0, 2), ('23', 1, 2))

def state_from_ic(z0, vx, vy, vz, m3):
    return np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, z0, vx, vy, vz, vx, vy, -vz, -2.0 * vx / m3, -2.0 * vy / m3, 0.0], dtype=np.float64)

def hamiltonian(x, m3):
    p1, p2, p3 = (x[0:3], x[3:6], x[6:9])
    v1, v2, v3 = (x[9:12], x[12:15], x[15:18])
    return 0.5 * (np.sum(v1 * v1) + np.sum(v2 * v2) + m3 * np.sum(v3 * v3)) - 1.0 / np.linalg.norm(p1 - p2) - m3 / np.linalg.norm(p1 - p3) - m3 / np.linalg.norm(p2 - p3)

def ang_mom(x):
    Lx = x[1] * x[11] - x[2] * x[10] + (x[4] * x[14] - x[5] * x[13]) + (x[7] * x[17] - x[8] * x[16])
    Ly = x[2] * x[9] - x[0] * x[11] + (x[5] * x[12] - x[3] * x[14]) + (x[8] * x[15] - x[6] * x[17])
    Lz = x[0] * x[10] - x[1] * x[9] + (x[3] * x[13] - x[4] * x[12]) + (x[6] * x[16] - x[7] * x[15])
    return (float(Lx), float(Ly), float(Lz))

def solve_cascade(x0, T0, m3, tol_accept=1e-05):
    u16, mrn16, _, w1 = solve_periodic_ms(x0, T0, m3, K=16, max_iter=11, tol=1e-10, work_budget=18000)
    wtot = w1
    best_u, best_mrn, best_k, best_name = (u16, mrn16, 16, 'MS16')
    if u16 is not None and np.isfinite(mrn16) and (mrn16 < tol_accept):
        return (u16, float(mrn16), 16, 'MS16', wtot)
    u32_0 = None
    if u16 is not None:
        try:
            u32_0 = split_u(u16, 16, m3)
        except Exception:
            u32_0 = None
    if u32_0 is not None:
        u32, mrn32, _, w2 = solve_periodic_ms(x0, float(u32_0[-1]), m3, K=32, max_iter=10, tol=1e-09, work_budget=22000, seed_u=u32_0)
        wtot += w2
        if u32 is not None and np.isfinite(mrn32) and (mrn32 < best_mrn):
            best_u, best_mrn, best_k, best_name = (u32, mrn32, 32, 'MS32')
        if best_mrn < tol_accept:
            return (best_u, float(best_mrn), best_k, best_name, wtot)
        u64_0 = split_u(u32, 32, m3)
        u64, mrn64, _, w3 = solve_periodic_ms(x0, float(u64_0[-1]), m3, K=64, max_iter=10, tol=1e-09, work_budget=28000, seed_u=u64_0)
        wtot += w3
        if u64 is not None and np.isfinite(mrn64) and (mrn64 < best_mrn):
            best_u, best_mrn, best_k, best_name = (u64, mrn64, 64, 'MS64')
    return (best_u, float(best_mrn), best_k, best_name, wtot)

def _lb_pair(Va, Vb, Epos):
    N = len(Va)
    e = np.ascontiguousarray(Epos[(np.arange(N) + 1) % N])
    u1 = np.roll(Va, -1, axis=0)
    u2 = np.roll(Vb, -1, axis=0)
    return float(dmin_lb_core(Va[:, 0], Va[:, 1], Va[:, 2], Vb[:, 0], Vb[:, 1], Vb[:, 2], u1[:, 0], u1[:, 1], u1[:, 2], u2[:, 0], u2[:, 1], u2[:, 2], e, e, 16))

def certify_orbit(u, m3, tol_coarse=2e-05, tol_fine=3e-06, margin1=5e-06, margin2=5e-08):
    X, Tref = unpack_u(u, int(round((len(u) - 1) / 18.0)))
    K_used = int(round((len(u) - 1) / 18.0))
    res = {'T_ref': float(Tref), 'K_ms': K_used}
    V1, E1, nv1, sm1, ok1 = orbit_polyline(X, Tref, m3, tol_coarse, max_total_pts=120000)
    res['Npoly1'] = int(nv1)
    res['close_res'] = float(sm1)
    res['seam_max'] = float(sm1)
    res['poly_ok_coarse'] = bool(ok1 and nv1 > 3 and (sm1 < 0.001))
    if not res['poly_ok_coarse']:
        return (res, None)
    need_fine = []
    for nm, i, j in PAIRS:
        Va = np.ascontiguousarray(V1[i])
        Vb = np.ascontiguousarray(V1[j])
        lb = _lb_pair(Va, Vb, E1)
        res[f'dlb1_{nm}'] = lb
        res[f'ok{nm}'] = False
        res[f'L{nm}'] = -999999
        res[f'tier{nm}'] = 0
        if lb > margin1:
            L, okL = poly_lk_certified(Va, Vb)
            if okL:
                res[f'ok{nm}'] = True
                res[f'L{nm}'] = int(L)
                res[f'dlb{nm}'] = lb
                res[f'tier{nm}'] = 1
                continue
        if res[f'dlb1_{nm}'] > -8e-05:
            need_fine.append(nm)
    if need_fine:
        V2, E2, nv2, sm2, ok2 = orbit_polyline(X, Tref, m3, tol_fine, max_total_pts=120000)
        res['Npoly2'] = int(nv2)
        res['poly_ok_fine'] = bool(ok2)
        if ok2:
            for nm, i, j in PAIRS:
                if nm not in need_fine:
                    continue
                Va = np.ascontiguousarray(V2[i])
                Vb = np.ascontiguousarray(V2[j])
                lb = _lb_pair(Va, Vb, E2)
                res[f'dlb{nm}'] = lb
                if lb > margin2:
                    L, okL = poly_lk_certified(Va, Vb)
                    if okL:
                        res[f'ok{nm}'] = True
                        res[f'L{nm}'] = int(L)
                        res[f'tier{nm}'] = 2
                        continue
    for nm, _, _ in PAIRS:
        res.setdefault(f'dlb{nm}', res[f'dlb1_{nm}'])
        res.setdefault(f'Npoly2', 0)
    res['ok_all3'] = bool(res['ok12'] and res['ok13'] and res['ok23'])
    res['L13_eq_L23'] = bool(res['L13'] == res['L23']) if res['ok13'] and res['ok23'] else None
    return (res, (V1, V2 if need_fine and res.get('poly_ok_fine') else None))

def run_one_census(row_dict):
    t0 = __import__('time').time()
    m3 = float(row_dict['m3'])
    z0 = float(row_dict['z0_off'])
    vx = float(row_dict['vx_off'])
    vy = float(row_dict['vy_off'])
    vz = float(row_dict['vz_off'])
    T0 = float(row_dict['T_off'])
    x0 = state_from_ic(z0, vx, vy, vz, m3)
    import time
    tms0 = time.time()
    u, mrn, K_ms, method, wtot = solve_cascade(x0, T0, m3)
    out = {'orbit_id': int(row_dict['orbit_id']), 'label': row_dict['label'], 'm3': m3, 'stability': row_dict['stability'], 'topo_off': str(row_dict.get('topo_off', '')), 'red_off': str(row_dict.get('red_off', '')), 'T_off': T0, 'z0_off': z0, 'vx_off': vx, 'vy_off': vy, 'vz_off': vz, 'method': method, 'K_ms': int(K_ms), 'mrn': float(mrn), 'work_total': float(wtot), 't_ms': float(time.time() - tms0), 'ok_curve': False, 'ok_all3': False, 'ok12': False, 'ok13': False, 'ok23': False, 'L12': -999999, 'L13': -999999, 'L23': -999999, 'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan, 'tier12': 0, 'tier13': 0, 'tier23': 0, 'L13_eq_L23': None, 'Npoly1': 0, 'Npoly2': 0, 'close_res': np.nan, 'seam_max': np.nan, 'poly_ok_coarse': False, 'T_ref': np.nan, 'T_ratio': np.nan, 'H_ref': np.nan, 'absJ': np.nan, 'Lz_ref': np.nan, 'K_scale': np.nan, 'Lc_scale': np.nan}
    if u is None or not np.isfinite(mrn) or mrn >= 1e-05:
        out['total_t'] = time.time() - t0
        return out
    X, Tref = unpack_u(u, K_ms)
    H_ref = float(hamiltonian(X[0], m3))
    lx, ly, lz = ang_mom(X[0])
    out.update({'T_ref': float(Tref), 'T_ratio': float(Tref / T0), 'H_ref': H_ref, 'absJ': float(np.sqrt(lx * lx + ly * ly + lz * lz)), 'Lz_ref': float(lz), 'K_scale': float(Tref * Tref * (-H_ref) ** 3) if H_ref < 0 else np.nan, 'Lc_scale': float(np.sqrt(-H_ref) * np.sqrt(lx * lx + ly * ly)) if H_ref < 0 else np.nan})
    cert, _ = certify_orbit(u, m3)
    out.update(cert)
    out['ok_curve'] = bool(out.get('poly_ok_coarse', False))
    out['total_t'] = time.time() - t0
    out['_u_array'] = np.asarray(u, dtype=np.float64).copy()
    return out
