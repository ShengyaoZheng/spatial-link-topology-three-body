import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import json
import math
from multiprocessing import Pool
import numpy as np
import pandas as pd
import prod_pipeline as pp
from solver_nb import unpack_u
from isotopy_gauss import isotopic_gauss_pair
HERE = os.path.dirname(os.path.abspath(__file__))

def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj

def dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)

def pair_worker(task):
    idx_t, oid, ptag, m3, L_census, u_path, ckpt_dir = task
    jp = os.path.join(ckpt_dir, f'{idx_t:04d}.json')
    if os.path.exists(jp):
        return json.loads(open(jp, encoding='utf-8').read())
    u = np.load(u_path)['u'].astype(np.float64)
    X, T = unpack_u(u, (len(u) - 1) // 18)
    V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), float(m3), 2e-05, max_total_pts=120000)
    i, j = {'12': (0, 1), '13': (0, 2), '23': (1, 2)}[ptag]
    A = np.ascontiguousarray(V[i], dtype=np.float64)
    B = np.ascontiguousarray(V[j], dtype=np.float64)
    lb = float(pp._lb_pair(A, B, E))
    Lc, okc = pp.poly_lk_certified(A, B)
    if lb > 0 and okc:
        gv, ec, dmin_c, isob = isotopic_gauss_pair(A, B, dp_hint=max(float(lb), 0.0002), ec_cap=0.0002, max_prod=36000000)
    else:
        gv, ec, dmin_c, isob = (None, None, None, None)
    row = {'orbit_id': int(oid), 'pair': ptag, 'm3': float(m3), 'L_census': int(L_census), 'L_recomp': int(Lc) if okc else None, 'ok_recomp': bool(okc), 'lb_recomp': float(lb), 'poly_ok_coarse': bool(okp), 'close_res': float(sm), 'n_vertices': int(nv), 'glk_raw_exact': float(gv) if gv is not None else None, 'coarse_eps': float(ec) if ec is not None else None, 'coarse_dmin': float(dmin_c) if dmin_c is not None else None, 'isotopy_hausdorff_sum_bound': float(isob) if isob is not None else None, 'glk_matches_L_recomp': bool(gv is not None and okc and (abs(gv - Lc) < 1e-06)), 'glk_matches_L_census': bool(gv is not None and abs(gv - int(L_census)) < 1e-06)}
    dump_json(jp, row)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res-dir', default=os.path.join(HERE, 'repro_out'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    res_dir = os.path.abspath(args.res_dir)
    ckpt_dir = os.path.join(res_dir, 'census_glk_ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)
    cfull = pd.read_parquet(os.path.join(res_dir, 'census_full.parquet')).sort_values('orbit_id').reset_index(drop=True)
    rng = np.random.default_rng(20261227)
    tasks = []
    for ptag in ('12', '13', '23'):
        sub = cfull[cfull[f'ok{ptag}'].fillna(False).astype(bool)].copy()
        nz = sub[sub[f'L{ptag}'] != 0]
        zr = sub[sub[f'L{ptag}'] == 0]
        nz_s = nz.sample(n=min(55, len(nz)), random_state=int(rng.integers(1, 10 ** 8)))
        z_s = zr.sample(n=min(25, len(zr)), random_state=int(rng.integers(1, 10 ** 8)))
        for rr in list(nz_s.itertuples()) + list(z_s.itertuples()):
            oid = int(rr.orbit_id)
            up = os.path.join(res_dir, 'census_full_ckpt', 'u_states', f'u_{oid}.npz')
            tasks.append((oid, ptag, float(rr.m3), int(getattr(rr, f'L{ptag}')), up))
    full_tasks = [(i, t[0], t[1], t[2], t[3], t[4], ckpt_dir) for i, t in enumerate(tasks)]
    with Pool(args.workers) as pool:
        out = list(pool.imap_unordered(pair_worker, full_tasks))
    out = sorted(out, key=lambda r: (r['pair'], r['orbit_id']))
    dump_json(os.path.join(res_dir, 'census_glk_crosscheck.json'), {'rows': out})
    n_comp = sum((1 for r in out if r['glk_raw_exact'] is not None))
    summary = {'n_sampled': len(out), 'n_recomp_ok_lb_pos': int(sum((1 for r in out if r['ok_recomp'] and r['lb_recomp'] > 0))), 'n_glk_computed': int(n_comp), 'n_glk_equals_L_recomp': int(sum((1 for r in out if r['glk_matches_L_recomp']))), 'n_glk_equals_L_census': int(sum((1 for r in out if r['glk_matches_L_census']))), 'max_abs_glk_minus_int': float(max((abs(r['glk_raw_exact'] - round(r['glk_raw_exact'])) for r in out if r['glk_raw_exact'] is not None))) if n_comp else None}
    dump_json(os.path.join(res_dir, 'stats_census_glk_crosscheck.json'), summary)
    print('CENSUS GAUSS CROSSCHECK:', json.dumps(summary, indent=2), flush=True)
if __name__ == '__main__':
    main()
