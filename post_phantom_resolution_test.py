import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import sys
import json
import math
import time
import numpy as np
import pandas as pd
from scipy import stats as spstats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prod_pipeline as pp
from solver_nb import unpack_u
from fast_topo_v2 import poly_lk_certified
import exact_gauss_lk as eg

from _pkg_paths import in_res, out_dir, u_state_file
IN_RES = in_res()
OUT_RES = out_dir('repro_phantom_sweep')
RES = OUT_RES
CKPT = os.path.join(OUT_RES, 'phantom_res_sweep_ckpt')
TOLS = [1e-4, 3e-5, 1e-5, 3e-6, 1e-6]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None, None]
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, cen - h), min(1.0, cen + h)]


def run_pair(task):
    key, oid, pair_idx, cls = task
    op = os.path.join(CKPT, f'{key}.json')
    if os.path.exists(op):
        with open(op) as f:
            return json.load(f)
    u = np.load(u_state_file(oid))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    mrow = pd.read_parquet(os.path.join(IN_RES, 'three_d_10059_master.parquet'), columns=['orbit_id', 'm3'])
    m3 = float(mrow[mrow['orbit_id'] == oid]['m3'].iloc[0])
    # faster: m3 loaded once outside via global dict? cache
    levels = []
    for tol in TOLS:
        V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3, tol, max_total_pts=400000)
        A = np.ascontiguousarray(V[pair_idx[0]])
        B = np.ascontiguousarray(V[pair_idx[1]])
        Ar, _ = eg.rdp_fixed(A, tol * 0.03, min(3e-5, tol * 0.3))
        Br, _ = eg.rdp_fixed(B, tol * 0.03, min(3e-5, tol * 0.3))
        d3r = float(eg.min_dist_poly3d(Ar, Br)) if len(Ar) < 9000 and len(Br) < 9000 else float('nan')
        intersects = bool(d3r == 0.0)
        Lv, okl = poly_lk_certified(A, B) if not intersects else (None, False)
        lb = float(pp._lb_pair(A, B, E)) if E is not None else None
        levels.append({'tol': tol, 'nv': int(nv), 'L_naive': Lv if not intersects else None, 'ok_naive': bool(okl),
                       'd3_rdp': d3r, 'intersects_3d_poly': intersects, 'lb': lb, 'lb_pos': bool(lb is not None and lb > 0)})
    out = {'key': key, 'orbit_id': int(oid), 'pair': ''.join(str(x + 1) for x in pair_idx), 'cls': cls, 'levels': levels}
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, op)
    return out


def main():
    global M3_MAP
    t0 = time.time()
    os.makedirs(CKPT, exist_ok=True)
    pq = pd.read_parquet(os.path.join(IN_RES, 'phantom_pair_audit.parquet'))
    mrow = pd.read_parquet(os.path.join(IN_RES, 'three_d_10059_master.parquet'), columns=['orbit_id', 'm3'])
    m3_map = dict(zip(mrow['orbit_id'].astype(int), mrow['m3'].astype(float)))

    nc = pq[~pq['ok_census'].astype(bool)].copy()
    nc_nz = nc[nc['modal_proj_val'].astype(float) != 0]
    nc_z = nc[nc['modal_proj_val'].astype(float) == 0]
    nc1 = nc_nz.sample(n=36, random_state=20261229)
    nc2 = nc_z.sample(n=min(28, len(nc_z)), random_state=20261230)
    nc_sel = pd.concat([nc1, nc2])

    ce = pq[pq['ok_census'].astype(bool)].copy()
    ce_nz = ce[ce['L_census'].astype(float) != 0].sample(n=32, random_state=20261231)
    ce_z = ce[ce['L_census'].astype(float) == 0].sample(n=32, random_state=20260101)
    ce_sel = pd.concat([ce_nz, ce_z])

    tasks = []
    for cls, sub in [('noncert', nc_sel), ('cert', ce_sel)]:
        for i, (_, r) in enumerate(sub.iterrows()):
            p = str(r['pair'])
            idx = (0, 1) if p == '12' else ((0, 2) if p == '13' else (1, 2))
            key = f'{cls}_{i}_{int(r["orbit_id"])}_{p}'
            tasks.append((key, int(r['orbit_id']), idx, cls, m3_map[int(r['orbit_id'])], float(r['d_poly3d']) if pd.notna(r['d_poly3d']) else None, float(r['modal_proj_val']) if pd.notna(r['modal_proj_val']) else None))

    results = []
    for i, (key, oid, idx, cls, m3, d_poly_rec, modal_rec) in enumerate(tasks):
        op = os.path.join(CKPT, f'{key}.json')
        if os.path.exists(op):
            with open(op) as f:
                rec = json.load(f)
        else:
            u = np.load(u_state_file(oid))['u'].astype(np.float64)
            K_u = (len(u) - 1) // 18
            X, T = unpack_u(u, K_u)
            levels = []
            for tol in TOLS:
                V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3, tol, max_total_pts=400000)
                A = np.ascontiguousarray(V[idx[0]])
                B = np.ascontiguousarray(V[idx[1]])
                Ar, _ = eg.rdp_fixed(A, tol * 0.03, min(3e-5, tol * 0.3))
                Br, _ = eg.rdp_fixed(B, tol * 0.03, min(3e-5, tol * 0.3))
                d3r = float(eg.min_dist_poly3d(Ar, Br)) if len(Ar) <= 9000 and len(Br) <= 9000 else float('nan')
                intersects = bool(d3r == 0.0)
                Lv, okl = poly_lk_certified(A, B)
                lb = float(pp._lb_pair(A, B, E)) if E is not None else None
                levels.append({'tol': tol, 'nv': int(nv), 'L_naive': int(Lv), 'ok_naive': bool(okl),
                               'd3_rdp': d3r, 'intersects_3d_poly': intersects, 'lb': lb, 'lb_pos': bool(lb is not None and lb > 0)})
            rec = {'key': key, 'orbit_id': int(oid), 'pair': ''.join(str(x + 1) for x in idx), 'cls': cls, 'levels': levels}
            tmp = op + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(rec, f)
            os.replace(tmp, op)
        rec['d_poly3d_audit'] = d_poly_rec
        rec['modal_proj_val_audit'] = modal_rec
        results.append(rec)
        if (i + 1) % 16 == 0 or i == len(tasks) - 1:
            print(f'res-sweep {i + 1}/{len(tasks)} elapsed={time.time() - t0:.1f}s', flush=True)

    summary = {'TOLS': TOLS, 'n_pairs': len(results)}
    pvals = {}
    for cls in ('noncert', 'cert'):
        sub = [r for r in results if r['cls'] == cls]
        n = len(sub)
        n_ge2_L_all_defined = 0
        n_defined_all = 0
        n_ge2_L_nonintersecting = 0
        n_any_intersect = 0
        n_any_noninteger_approx = 0
        nz_L_levels_frac = []
        L_spans = []
        for r in sub:
            lv = r['levels']
            Ls_all = [x['L_naive'] for x in lv]
            if all(x is not None for x in Ls_all):
                n_defined_all += 1
                if len(set(Ls_all)) >= 2:
                    n_ge2_L_all_defined += 1
            nonint_Ls = [x['L_naive'] for x in lv if not x['intersects_3d_poly']]
            if len(set(nonint_Ls)) >= 2:
                n_ge2_L_nonintersecting += 1
            if any(x['intersects_3d_poly'] for x in lv):
                n_any_intersect += 1
            nzL = [x['L_naive'] != 0 for x in lv]
            nz_L_levels_frac.append(sum(nzL) / len(lv))
            Ls_c = [x for x in Ls_all if x is not None]
            L_spans.append((max(Ls_c) - min(Ls_c)) if Ls_c else 0)
        n_nonzero_L_any = sum(1 for r in sub if any(x['L_naive'] != 0 for x in r['levels']))
        summary[cls] = {
            'n_pairs': n,
            'frac_L_changes_across_5tols': wilson(n_ge2_L_all_defined, n),
            'frac_L_changes_among_nonintersecting_tols': wilson(n_ge2_L_nonintersecting, n),
            'frac_polyline_intersects_at_some_tol': wilson(n_any_intersect, n),
            'frac_any_nonzero_naive_L_at_some_tol': wilson(n_nonzero_L_any, n),
            'mean_fraction_of_tols_with_nonzero_L': float(np.mean(nz_L_levels_frac)),
            'median_abs_L_span_across_tols': float(np.median(L_spans)),
            'max_abs_L_span_across_tols': int(max(L_spans)) if L_spans else 0,
            'frac_lb_pos_by_tol': {str(t): wilson(sum(1 for r in sub if r['levels'][k]['lb_pos']), n) for k, t in enumerate(TOLS)},
            'L_by_tol_medians': {str(t): float(np.median([abs(r['levels'][k]['L_naive']) for r in sub])) for k, t in enumerate(TOLS)},
            'L_stability_per_tol_pair_consecutive': [wilson(sum(1 for r in sub if r['levels'][k]['L_naive'] != r['levels'][k + 1]['L_naive']), n) for k in range(len(TOLS) - 1)],
        }
    a, b = summary['noncert'], summary['cert']
    k1 = a['frac_L_changes_across_5tols'][0] * a['n_pairs']
    k2 = b['frac_L_changes_across_5tols'][0] * b['n_pairs']
    ka, kb = int(round(a['frac_L_changes_across_5tols'][0] * a['n_pairs'])), int(round(b['frac_L_changes_across_5tols'][0] * b['n_pairs']))
    ka = sum(1 for r in results if r['cls'] == 'noncert' and len(set(x['L_naive'] for x in r['levels'] if x['L_naive'] is not None)) >= 2)
    kb = sum(1 for r in results if r['cls'] == 'cert' and len(set(x['L_naive'] for x in r['levels'] if x['L_naive'] is not None)) >= 2)
    odds, pf = spstats.fisher_exact([[ka, a['n_pairs'] - ka], [kb, b['n_pairs'] - kb]])
    summary['test_L_changes_noncert_vs_cert'] = {'noncert_k_n': [ka, a['n_pairs']], 'cert_k_n': [kb, b['n_pairs']], 'OR_fisher': float(odds) if np.isfinite(odds) else None, 'P_fisher': float(pf)}

    # stratify noncert by modal_proj_val zero vs nonzero
    for sub_cls_name, cond in [('noncert_modal_nonzero', lambda r: r['cls'] == 'noncert' and r.get('modal_proj_val_audit') not in (None, 0.0)),
                               ('noncert_modal_zero', lambda r: r['cls'] == 'noncert' and r.get('modal_proj_val_audit') == 0.0)]:
        ss = [r for r in results if cond(r)]
        if ss:
            kchg = sum(1 for r in ss if len(set(x['L_naive'] for x in r['levels'])) >= 2)
            k_nz = sum(1 for r in ss if any(x['L_naive'] != 0 for x in r['levels']))
            summary[sub_cls_name] = {'n': len(ss), 'frac_L_changes': wilson(kchg, len(ss)), 'frac_any_nonzero_L': wilson(k_nz, len(ss))}

    with open(os.path.join(RES, 'stats_phantom_resolution_sweep.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame([{'key': r['key'], 'cls': r['cls'], 'orbit_id': r['orbit_id'], 'pair': r['pair'],
                   **{f'L_tol{k}': r['levels'][k]['L_naive'] for k in range(len(TOLS))},
                   **{f'lb_tol{k}': r['levels'][k]['lb'] for k in range(len(TOLS))},
                   'L_changed': len(set(x['L_naive'] for x in r['levels'])) >= 2,
                   'any_intersect': any(x['intersects_3d_poly'] for x in r['levels'])} for r in results]).to_parquet(os.path.join(RES, 'phantom_resolution_sweep.parquet'), index=False)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'RES SWEEP DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
