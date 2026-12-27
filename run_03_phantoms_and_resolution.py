import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import json
import math
import time
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy import stats as sps
import prod_pipeline as pp
from solver_nb import unpack_u
from dop853_flow import dop853_int
from link_vec import link_one_vec
import gauss_exact as eg
from fast_topo_v2 import poly_lk_certified
HERE = os.path.dirname(os.path.abspath(__file__))
RES = None
CKPT = None
FINE_CKPT = None
DIRS = eg.make_hemisphere_dirs(24)
PAIRS = (('12', 0, 1), ('13', 0, 2), ('23', 1, 2))
TOLS = [0.0001, 3e-05, 1e-05, 3e-06, 1e-06]

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(max(0.0, cen - half)), float(min(1.0, cen + half)))

def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return float('nan')
    g = 0.0
    l = 0.0
    for a in x:
        g += float(np.sum(a > y))
        l += float(np.sum(a < y))
    return (g - l) / (len(x) * len(y))

def bootstrap_ci_stat(x, y, fn, B=2000, seed=12345):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return [None, None]
    vals = np.empty(B, dtype=float)
    nx, ny = (len(x), len(y))
    for b in range(B):
        vals[b] = fn(x[rng.integers(0, nx, nx)], y[rng.integers(0, ny, ny)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]

def _warmup():
    x = pp.state_from_ic(0.2, 0.4, 0.5, 0.1, 1.0)
    A = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 200, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 200, endpoint=False)), np.zeros(200)])
    B = np.column_stack([1 + 0.8 * np.cos(np.linspace(0, 2 * np.pi, 200, endpoint=False)), np.zeros(200), 0.8 * np.sin(np.linspace(0, 2 * np.pi, 200, endpoint=False))])
    link_one_vec(np.ascontiguousarray(A), np.ascontiguousarray(B), np.array([0.2, 0.3, 0.9327379]))
    dop853_int(x, 1.0, 1.0, 8, 1e-10, 1e-12, 1000, False)
    eg._min_dist_core(np.ascontiguousarray(A), np.ascontiguousarray(B), 10.0)
    eg.rdp3d_open(np.ascontiguousarray(A), 0.001)

def phantom_orbit(task):
    oid, label, m3, stability, census_flags, census_L = task
    op = os.path.join(CKPT, f'oid_{oid}.json')
    if os.path.exists(op):
        try:
            with open(op) as f:
                return (oid, True)
        except Exception:
            _ = 0
    t0 = time.time()
    u = np.load(os.path.join(RES, 'census_full_ckpt', 'u_states', f'u_{oid}.npz'))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    m3f = float(m3)
    V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3f, 5e-06, max_total_pts=120000)
    nt = 1024
    arr, _, oki, nsteps = dop853_int(np.ascontiguousarray(X[0], dtype=np.float64), m3f, float(T), nt, 1e-11, 1e-13, 400000, False)
    rec = {'orbit_id': int(oid), 'label': str(label), 'm3': m3f, 'stability_census': str(stability), 'poly_ok': bool(okp), 'nv_coarse': int(nv), 'close_res': float(sm), 'int_ok_same_time': bool(oki), 'nsteps_int': int(nsteps)}
    if oki:
        pos = arr[:-1]
        r1, r2, r3 = (pos[:, 0:3], pos[:, 3:6], pos[:, 6:9])
        rec['d_same_time_12'] = float(np.min(np.linalg.norm(r1 - r2, axis=1)))
        rec['d_same_time_13'] = float(np.min(np.linalg.norm(r1 - r3, axis=1)))
        rec['d_same_time_23'] = float(np.min(np.linalg.norm(r2 - r3, axis=1)))
    else:
        rec['d_same_time_12'] = rec['d_same_time_13'] = rec['d_same_time_23'] = np.nan
    Lv = np.array(pp.ang_mom(np.asarray(X[0], dtype=np.float64)), dtype=float)
    Ln = np.linalg.norm(Lv)
    nL = Lv / Ln if Ln > 0 else np.array([0.0, 0.0, 1.0])
    if nL[2] < 0 or (nL[2] == 0 and nL[0] < 0):
        nL = -nL
    rec['abs_LangMom_unweighted'] = float(Ln)
    pair_out = []
    for ptag, i, j in PAIRS:
        A = np.ascontiguousarray(V[i], dtype=np.float64)
        B = np.ascontiguousarray(V[j], dtype=np.float64)
        lb = float(pp._lb_pair(A, B, E))
        Ar = eg.rdp_closed_3d(A, 2e-06, max_pts=4000)
        Br = eg.rdp_closed_3d(B, 2e-06, max_pts=4000)
        d3 = float(eg.min_dist_poly3d(Ar, Br))
        vals = []
        degs = 0
        for nv in DIRS:
            tot, deg, _ = link_one_vec(A, B, nv)
            if deg == 0:
                vals.append(int(round(tot)))
            else:
                degs += 1
        tL, degL, _ = link_one_vec(A, B, nL)
        Lperp = int(round(tL)) if degL == 0 else None
        ck = f'ok{ptag}'
        Lc_k = f'L{ptag}'
        is_cert_census = bool(census_flags.get(ck, False))
        Lc = int(census_L.get(Lc_k, -999999)) if is_cert_census else None
        if len(vals) > 0:
            mn, mx = (int(min(vals)), int(max(vals)))
            uq = sorted(set(vals))
            vc = pd.Series(vals).value_counts()
            modal_v = int(vc.index[0])
            modal_c = int(vc.iloc[0])
        else:
            mn = mx = 0
            uq = []
            modal_v, modal_c = (None, 0)
        dst = rec.get(f'd_same_time_{ptag}', np.nan)
        pair_out.append({'orbit_id': int(oid), 'label': str(label), 'm3': m3f, 'stability': str(stability), 'pair': ptag, 'ok_census': is_cert_census, 'L_census': Lc, 'lb_fine': lb, 'd_poly3d': d3, 'd_same_time': dst, 'n_dirs_valid': int(len(vals)), 'n_dirs_deg': int(degs), 'proj_min': mn, 'proj_max': mx, 'proj_range': int(mx - mn) if len(vals) else None, 'n_unique_proj_int': int(len(uq)), 'modal_proj_val': modal_v, 'modal_frac': float(modal_c / len(vals)) if len(vals) else 0.0, 'Lperp_val': Lperp, 'Lperp_nonzero': bool(Lperp is not None and Lperp != 0), 'modal_eq_L_census': bool(modal_v == Lc) if is_cert_census and modal_v is not None else None, 'n_unique_exceeds_one': bool(len(uq) > 1)})
    out = {'meta': rec, 'pairs': pair_out, 'elapsed_s': float(time.time() - t0)}
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, op)
    return (int(oid), True)

def fine_orbit(task):
    oid, label, m3, L_base_trip = task
    op = os.path.join(FINE_CKPT, f'oid_{oid}.json')
    if os.path.exists(op):
        return (oid, True)
    u = np.load(os.path.join(RES, 'census_full_ckpt', 'u_states', f'u_{oid}.npz'))['u'].astype(np.float64)
    cert, _ = pp.certify_orbit(u, float(m3), tol_coarse=2e-06, tol_fine=5e-07, margin1=2e-06, margin2=1e-08)
    rec = {'orbit_id': int(oid), 'label': str(label), 'm3': float(m3), 'base_L12': int(L_base_trip[0]), 'base_L13': int(L_base_trip[1]), 'base_L23': int(L_base_trip[2]), 'fine_ok12': bool(cert.get('ok12', False)), 'fine_ok13': bool(cert.get('ok13', False)), 'fine_ok23': bool(cert.get('ok23', False)), 'fine_L12': int(cert['L12']) if cert.get('ok12') else None, 'fine_L13': int(cert['L13']) if cert.get('ok13') else None, 'fine_L23': int(cert['L23']) if cert.get('ok23') else None, 'fine_dlb12': float(cert.get('dlb12', np.nan)), 'fine_dlb13': float(cert.get('dlb13', np.nan)), 'fine_dlb23': float(cert.get('dlb23', np.nan))}
    rec['fine_ok_all3'] = bool(rec['fine_ok12'] and rec['fine_ok13'] and rec['fine_ok23'])
    rec['same_triple_where_fine_all3'] = bool(rec['fine_ok_all3'] and (rec['fine_L12'], rec['fine_L13'], rec['fine_L23']) == tuple((int(v) for v in L_base_trip)))
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f)
    os.replace(tmp, op)
    return (int(oid), True)

def _init_worker(cfg):
    globals()['RES'] = cfg['RES']
    globals()['CKPT'] = cfg['phantom_ckpt']
    globals()['FINE_CKPT'] = cfg['fine_ckpt']
    globals()['DIRS'] = eg.make_hemisphere_dirs(24)

def sweep_pair(task):
    key, oid, pair_idx, cls, res_dir, sweep_ckpt = task
    op = os.path.join(sweep_ckpt, f'{key}.json')
    if os.path.exists(op):
        return json.loads(open(op, encoding='utf-8').read())
    u = np.load(os.path.join(res_dir, 'census_full_ckpt', 'u_states', f'u_{oid}.npz'))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    mrow = pd.read_parquet(os.path.join(res_dir, 'three_d_10059_master.parquet'), columns=['orbit_id', 'm3'])
    m3 = float(mrow[mrow['orbit_id'] == oid]['m3'].iloc[0])
    levels = []
    for tol in TOLS:
        V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3, tol, max_total_pts=400000)
        A = np.ascontiguousarray(V[pair_idx[0]])
        B = np.ascontiguousarray(V[pair_idx[1]])
        Ar, _ = eg.rdp_fixed(A, tol * 0.03, min(3e-05, tol * 0.3))
        Br, _ = eg.rdp_fixed(B, tol * 0.03, min(3e-05, tol * 0.3))
        d3r = float(eg.min_dist_poly3d(Ar, Br)) if len(Ar) <= 9000 and len(Br) <= 9000 else 0.0
        intersects = bool(d3r == 0.0)
        Lv, okl = poly_lk_certified(A, B)
        lb = float(pp._lb_pair(A, B, E)) if E is not None else 0.0
        levels.append({'tol': tol, 'nv': int(nv), 'L_naive': int(Lv), 'ok_naive': bool(okl), 'd3_rdp': float(d3r), 'intersects_3d_poly': intersects, 'lb': float(lb), 'lb_pos': bool(lb > 0)})
    out = {'key': key, 'orbit_id': int(oid), 'pair': ''.join((str(x + 1) for x in pair_idx)), 'cls': cls, 'levels': levels}
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, allow_nan=False)
    os.replace(tmp, op)
    return out

def woolf_or(a, b, c, d):
    ha = 0.5 if min(a, b, c, d) == 0 else 0.0
    aa, bb, cc, dd = (a + ha, b + ha, c + ha, d + ha)
    orv = aa * dd / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(orv) - 1.959963984540054 * se)
    hi = math.exp(math.log(orv) + 1.959963984540054 * se)
    return {'or': float(orv), 'lo': float(lo), 'hi': float(hi), 'P_fisher': float(sps.fisher_exact([[a, b], [c, d]])[1])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res-dir', default=os.path.join(HERE, 'repro_out'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    res_dir = os.path.abspath(args.res_dir)
    phantom_ckpt = os.path.join(res_dir, 'phantom_ckpt')
    fine_ckpt = os.path.join(res_dir, 'finegrid_ckpt')
    sweep_ckpt = os.path.join(res_dir, 'resolution_sweep_ckpt')
    for d in (phantom_ckpt, fine_ckpt, sweep_ckpt):
        os.makedirs(d, exist_ok=True)
    cfg = {'RES': res_dir, 'phantom_ckpt': phantom_ckpt, 'fine_ckpt': fine_ckpt}
    globals()['RES'] = res_dir
    globals()['CKPT'] = phantom_ckpt
    globals()['FINE_CKPT'] = fine_ckpt
    _warmup()
    df = pd.read_parquet(os.path.join(res_dir, 'census_full.parquet'))
    for c in ('ok12', 'ok13', 'ok23', 'ok_curve', 'ok_all3'):
        df[c] = df[c].fillna(False).astype(bool)
    df['ok_all3_calc'] = df['ok12'] & df['ok13'] & df['ok23']
    closed = df[df['ok_curve']].copy()
    non_all = closed[~closed['ok_all3_calc']].copy()
    non_all['pat'] = non_all['ok12'].astype(int).astype(str) + non_all['ok13'].astype(int).astype(str) + non_all['ok23'].astype(int).astype(str)
    rng = np.random.default_rng(20261227)
    non_sel_parts = []
    for p in sorted(non_all['pat'].unique().tolist()):
        sub = non_all[non_all['pat'] == p]
        quota = max(4, min(int(round(160 * len(sub) / len(non_all))), len(sub)))
        non_sel_parts.append(sub.sample(n=quota, random_state=int(rng.integers(1, 10 ** 8))))
    non_sel = pd.concat(non_sel_parts, ignore_index=True).drop_duplicates('orbit_id')
    if len(non_sel) > 160:
        non_sel = non_sel.sample(n=160, random_state=20261227)
    cert_all = df[df['ok_all3_calc']].copy()
    cert_sel = cert_all.sample(n=120, random_state=20261227)
    comb = pd.concat([non_sel, cert_sel], ignore_index=True).drop_duplicates('orbit_id')
    ptasks = []
    for _, r in comb.iterrows():
        cf = {'ok12': bool(r['ok12']), 'ok13': bool(r['ok13']), 'ok23': bool(r['ok23'])}
        cl = {'L12': int(r['L12']), 'L13': int(r['L13']), 'L23': int(r['L23'])}
        ptasks.append((int(r['orbit_id']), str(r['label']), float(r['m3']), str(r['stability']), cf, cl))
    fsel = cert_all.sample(n=120, random_state=20261228)
    ftasks = [(int(r['orbit_id']), str(r['label']), float(r['m3']), (int(r['L12']), int(r['L13']), int(r['L23']))) for _, r in fsel.iterrows()]
    ctx = get_context('fork')
    t0 = time.time()
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        list(pool.imap_unordered(phantom_orbit, ptasks))
        print(f'phantom audit done elapsed={time.time() - t0:.1f}s', flush=True)
        list(pool.imap_unordered(fine_orbit, ftasks))
        print(f'fine-grid audit done elapsed={time.time() - t0:.1f}s', flush=True)
    pair_rows = []
    for fn in sorted(os.listdir(phantom_ckpt)):
        if fn.startswith('oid_') and fn.endswith('.json'):
            rec = json.loads(open(os.path.join(phantom_ckpt, fn), encoding='utf-8').read())
            if isinstance(rec, dict) and 'pairs' in rec:
                for pr in rec['pairs']:
                    pair_rows.append(dict(pr))
    pa_df = pd.DataFrame(pair_rows)
    pa_df.to_parquet(os.path.join(res_dir, 'phantom_pair_audit.parquet'), index=False)
    non_pa = pa_df[pa_df['ok_census'] == False]
    cert_pa = pa_df[pa_df['ok_census'] == True]
    non_def = int(non_pa['Lperp_val'].notna().sum())
    non_nz = int(non_pa['Lperp_nonzero'].sum())
    cert_def = int(cert_pa['Lperp_val'].notna().sum())
    cert_nz = int(cert_pa['Lperp_nonzero'].sum())
    noncircular = {'noncert_Lperp_nonzero_wilson': wilson(non_nz, non_def), 'cert_Lperp_nonzero_wilson': wilson(cert_nz, cert_def), 'fisher_woolf': woolf_or(non_nz, non_def - non_nz, cert_nz, cert_def - cert_nz)}
    rs_tasks = []
    for cls, target in [('noncert', False), ('cert', True)]:
        sub = pa_df[pa_df['ok_census'] == target]
        samp = sub.sample(n=min(64, len(sub)), random_state=20261227)
        for _, r in samp.iterrows():
            pstr = str(r['pair'])
            idx = (int(pstr[0]) - 1, int(pstr[1]) - 1)
            key = f"{cls}_{int(r['orbit_id'])}_{pstr}"
            rs_tasks.append((key, int(r['orbit_id']), idx, cls, res_dir, sweep_ckpt))
    with ctx.Pool(args.workers) as pool:
        rs_out = list(pool.map(sweep_pair, rs_tasks))
    sweep_rows = []
    for item in rs_out:
        for lv in item['levels']:
            sweep_rows.append({'key': item['key'], 'cls': item['cls'], 'orbit_id': item['orbit_id'], 'pair': item['pair'], 'tol': lv['tol'], 'L_naive': lv['L_naive'], 'ok_naive': lv['ok_naive'], 'lb': lv['lb'], 'intersects_3d_poly': lv['intersects_3d_poly']})
    pd.DataFrame(sweep_rows).to_parquet(os.path.join(res_dir, 'resolution_sweep_levels.parquet'), index=False)
    summary = {'n_phantom_orbits_sampled': int(len(comb)), 'n_pair_rows': int(len(pa_df)), 'Lperp_noncircular': noncircular, 'resolution_sweep_n_tasks': len(rs_out)}
    with open(os.path.join(res_dir, 'stats_phantoms_clean.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print('PHANTOM CLEAN SUMMARY:', json.dumps(summary, indent=2), flush=True)
if __name__ == '__main__':
    main()
