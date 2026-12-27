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

def fine_worker(task):
    oid, m3, b12, b13, b23, u_path, ckpt_dir = task
    jp = os.path.join(ckpt_dir, f'oid_{oid}.json')
    if os.path.exists(jp):
        return json.loads(open(jp, encoding='utf-8').read())
    u = np.load(u_path)['u'].astype(np.float64)
    X, T = unpack_u(u, (len(u) - 1) // 18)
    X = np.ascontiguousarray(X, dtype=np.float64)
    T = float(T)
    m3 = float(m3)
    cert, _ = pp.certify_orbit(u, m3, tol_coarse=2e-06, tol_fine=5e-07, margin1=2e-06, margin2=1e-08)
    V1, E1, nv1, sm1, ok1 = pp.orbit_polyline(X, T, m3, 2e-06, max_total_pts=120000)
    poc = bool(ok1 and nv1 > 3 and (sm1 < 0.001))
    poc_fine = False
    nv2, sm2 = (0, None)
    if poc:
        V2, E2, nv2, sm2_raw, ok2 = pp.orbit_polyline(X, T, m3, 5e-07, max_total_pts=120000)
        poc_fine = bool(ok2 and nv2 > 3 and (sm2_raw < 0.001))
        sm2 = float(sm2_raw) if math.isfinite(float(sm2_raw)) else None
    row = {'orbit_id': int(oid), 'm3': m3, 'base_L12': int(b12), 'base_L13': int(b13), 'base_L23': int(b23), 'fine_ok12': bool(cert.get('ok12', False)), 'fine_ok13': bool(cert.get('ok13', False)), 'fine_ok23': bool(cert.get('ok23', False)), 'fine_ok_all3': bool(cert.get('ok_all3', False)), 'poc_coarse': poc, 'poc_fine': poc_fine if poc else None, 'nv1': int(nv1), 'sm1': float(sm1) if math.isfinite(float(sm1)) else None, 'nv2': int(nv2), 'sm2': sm2}
    for pt in ('12', '13', '23'):
        row[f'fine_L{pt}'] = int(cert[f'L{pt}']) if row[f'fine_ok{pt}'] else None
        row[f'same_L{pt}_where_fine'] = bool(row[f'fine_ok{pt}'] and row[f'fine_L{pt}'] == int(row[f'base_L{pt}']))
    row['same_triple_where_fine_all3'] = bool(row['fine_ok_all3'] and row['fine_L12'] == int(b12) and (row['fine_L13'] == int(b13)) and (row['fine_L23'] == int(b23)))
    row['fine_ok_ref'] = {'12': row['fine_ok12'], '13': row['fine_ok13'], '23': row['fine_ok23']}
    dump_json(jp, row)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res-dir', default=os.path.join(HERE, 'repro_out'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    res_dir = os.path.abspath(args.res_dir)
    ckpt_dir = os.path.join(res_dir, 'finegrid_dropout_ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)
    df = pd.read_parquet(os.path.join(res_dir, 'census_full.parquet'))
    df['ok_all3_c'] = df['ok12'].fillna(False).astype(bool) & df['ok13'].fillna(False).astype(bool) & df['ok23'].fillna(False).astype(bool)
    cert = df[df['ok_all3_c']].sort_values('orbit_id').reset_index(drop=True)
    sel = cert.sample(n=min(120, len(cert)), random_state=20261228)
    tasks = []
    for r in sel.itertuples():
        oid = int(r.orbit_id)
        up = os.path.join(res_dir, 'census_full_ckpt', 'u_states', f'u_{oid}.npz')
        tasks.append((oid, float(r.m3), int(r.L12), int(r.L13), int(r.L23), up, ckpt_dir))
    with Pool(args.workers) as pool:
        rows = pool.map(fine_worker, tasks)
    rows = sorted(rows, key=lambda r: r['orbit_id'])
    dump_json(os.path.join(res_dir, 'finegrid_dropout_clean.json'), {'rows': rows})
    df_out = pd.DataFrame([{k: v for k, v in r.items() if k != 'fine_ok_ref'} for r in rows])
    df_out.to_parquet(os.path.join(res_dir, 'finegrid_convergence_clean.parquet'), index=False)
    cats = {pt: {'fine_certified': 0, 'coarse_budget_or_closure_fail': 0, 'fine_budget_fail': 0, 'post_budget_margin_or_projection_refusal': 0, 'unresolved_category': 0} for pt in ('12', '13', '23')}
    for r in rows:
        for pt in ('12', '13', '23'):
            if r[f'fine_ok{pt}']:
                cats[pt]['fine_certified'] += 1
            elif not r['poc_coarse']:
                cats[pt]['coarse_budget_or_closure_fail'] += 1
            elif r['poc_fine'] is False:
                cats[pt]['fine_budget_fail'] += 1
            elif r['poc_fine'] is True:
                cats[pt]['post_budget_margin_or_projection_refusal'] += 1
            else:
                cats[pt]['unresolved_category'] += 1
    still_all3 = int(sum((1 for r in rows if r['fine_ok_all3'])))
    tot_same = sum((cats[pt]['fine_certified'] for pt in ('12', '13', '23')))
    tot_agree = sum((1 for r in rows for pt in ('12', '13', '23') if r[f'same_L{pt}_where_fine']))
    summary = {'n_orbits': len(rows), 'k_still_all3': still_all3, 'k_identical_triple_where_all3_fine': int(sum((1 for r in rows if r['same_triple_where_fine_all3']))), 'by_pair_still_cert': {pt: cats[pt]['fine_certified'] for pt in ('12', '13', '23')}, 'total_still_cert_pair_evals': tot_same, 'total_integer_agreement_pair_evals': tot_agree, 'dropout_breakdown_exact': cats}
    dump_json(os.path.join(res_dir, 'stats_finegrid_clean.json'), summary)
    print('FINEGRID CLEAN SUMMARY:', json.dumps(summary, indent=2), flush=True)
if __name__ == '__main__':
    main()
