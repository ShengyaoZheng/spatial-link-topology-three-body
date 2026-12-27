import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import json
import math
import re
import time
from multiprocessing import get_context
import numpy as np
import pandas as pd
import prod_pipeline as pp
from solver_nb import solve_periodic_ms
HERE = os.path.dirname(os.path.abspath(__file__))

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return {'k': int(k), 'n': 0, 'p': None, 'lo': None, 'hi': None}
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {'k': int(k), 'n': int(n), 'p': float(p), 'lo': float(max(0.0, cen - half)), 'hi': float(min(1.0, cen + half))}

def dump_json(path, obj):

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return float(o) if math.isfinite(float(o)) else None
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(clean(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)

def load_official_table(ic_path, topo_path):
    pat = re.compile('^O_\\{(\\d+)\\}\\(([0-9.]+)\\)\\s+([-\\d.eE+]+)\\s+([-\\d.eE+]+)\\s+([-\\d.eE+]+)\\s+([-\\d.eE+]+)\\s+([-\\d.eE+]+)\\s+(S|U)\\s*$')
    rows = []
    with open(ic_path, encoding='utf-8') as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                n = int(m.group(1))
                m3 = float(m.group(2))
                rows.append({'n': n, 'm3': m3, 'z0_off': float(m.group(3)), 'vx_off': float(m.group(4)), 'vy_off': float(m.group(5)), 'vz_off': float(m.group(6)), 'T_off': float(m.group(7)), 'stability': m.group(8), 'label': f'O{n}({m3:.1f})'})
    df = pd.DataFrame(rows).sort_values(['m3', 'n']).reset_index(drop=True)
    df['orbit_id'] = 137806 + df.index
    words = {}
    with open(topo_path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3 and parts[0].startswith('O_{'):
                lab = parts[0].replace('O_{', 'O').replace('}', '')
                words[lab] = (parts[1].strip(), parts[2].strip())
    assert len(df) == 10059 and len(words) == 10059
    df['topological_sequence'] = [words[l][0] for l in df['label']]
    df['reduced_topological_sequence'] = [words[l][1] for l in df['label']]
    df['topo_off'] = df['topological_sequence']
    df['red_off'] = df['reduced_topological_sequence']
    return df

def worker_one(d):
    out = pp.run_one_census(d)
    u = out.pop('_u_array', None)
    return (out, u)

def warmup():
    x = np.array([-1.0, 0, 0, 1.0, 0, 0, 0, 0, 0.3, 0.4, 0.2, 0.1, 0.4, 0.2, -0.1, -0.8, -0.4, 0.0])
    solve_periodic_ms(x, 12.0, 1.0, K=4, max_iter=2, tol=1e-06, work_budget=800)
    pp.certify_orbit(np.concatenate([np.tile(x, 4), [6.0]]), 1.0, tol_coarse=0.002, tol_fine=0.001)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ic-file', default=os.path.join(HERE, 'initial_conditions_3d_official.txt'))
    ap.add_argument('--topo-file', default=os.path.join(HERE, 'topological_sequences_3d.txt'))
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'repro_out'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only-labels', default='')
    args = ap.parse_args()
    ckpt = os.path.join(args.out_dir, 'census_full_ckpt')
    udir = os.path.join(ckpt, 'u_states')
    os.makedirs(udir, exist_ok=True)
    master = load_official_table(args.ic_file, args.topo_file)
    master.to_parquet(os.path.join(args.out_dir, 'three_d_10059_master.parquet'), index=False)
    records = master.to_dict('records')
    if args.only_labels:
        keep = set(args.only_labels.split(','))
        records = [r for r in records if r['label'] in keep]
    if args.limit and args.limit > 0:
        records = records[:args.limit]
    tasks = []
    results_by_oid = {}
    for r in records:
        jp = os.path.join(ckpt, f"oid_{int(r['orbit_id'])}.json")
        if os.path.exists(jp):
            results_by_oid[int(r['orbit_id'])] = json.loads(open(jp, encoding='utf-8').read())
        else:
            tasks.append(r)
    t0 = time.time()
    print(f'Census todo={len(tasks)} cached={len(results_by_oid)} workers={args.workers}', flush=True)
    warmup()
    if tasks:
        ctx = get_context('fork')
        with ctx.Pool(args.workers) as pool:
            done = 0
            for out, u in pool.imap_unordered(worker_one, tasks):
                oid = int(out['orbit_id'])
                if u is not None:
                    np.savez_compressed(os.path.join(udir, f'u_{oid}.npz'), u=np.asarray(u, dtype=np.float64))
                row = {k: v for k, v in out.items() if k != '_u_array'}
                for k, v in list(row.items()):
                    if isinstance(v, float) and (not math.isfinite(v)):
                        row[k] = None
                    if isinstance(v, np.bool_):
                        row[k] = bool(v)
                    elif isinstance(v, np.integer):
                        row[k] = int(v)
                    elif isinstance(v, np.floating):
                        row[k] = float(v) if math.isfinite(float(v)) else None
                jp = os.path.join(ckpt, f'oid_{oid}.json')
                tmp = jp + '.tmp'
                with open(tmp, 'w', encoding='utf-8') as fh:
                    json.dump(row, fh, allow_nan=False)
                os.replace(tmp, jp)
                results_by_oid[oid] = row
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f'census done {done}/{len(tasks)} elapsed={time.time() - t0:.1f}s', flush=True)
    rows = []
    for r in records:
        row = dict(results_by_oid[int(r['orbit_id'])])
        for c in ('ok12', 'ok13', 'ok23', 'ok_all3', 'ok_curve', 'poly_ok_coarse'):
            row[c] = bool(row.get(c, False))
        for lc in ('L12', 'L13', 'L23'):
            row[lc] = int(row[lc]) if row.get(lc) is not None else -999999
        for dc in ('dlb12', 'dlb13', 'dlb23', 'close_res', 'T_ref'):
            if row.get(dc) is not None and (not math.isfinite(float(row[dc]))):
                row[dc] = np.nan
        row['topological_sequence'] = r['topological_sequence']
        row['reduced_topological_sequence'] = r['reduced_topological_sequence']
        row['stability'] = r['stability']
        row['m3'] = r['m3']
        row['label'] = r['label']
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(args.out_dir, 'census_full.parquet'), index=False)
    summary = {'n_total': int(len(df)), 'closed_poly_ok_wilson': wilson(int(df['ok_curve'].sum()), len(df)), 'cert12_wilson': wilson(int(df['ok12'].sum()), len(df)), 'cert13_wilson': wilson(int(df['ok13'].sum()), len(df)), 'cert23_wilson': wilson(int(df['ok23'].sum()), len(df)), 'cert_all3_wilson': wilson(int((df['ok12'] & df['ok13'] & df['ok23']).sum()), len(df))}
    both = df['ok13'] & df['ok23']
    summary['symmetry_L13_eq_L23'] = wilson(int((df.loc[both, 'L13'] == df.loc[both, 'L23']).sum()), int(both.sum()))
    for ptag, okc, lc in [('12', 'ok12', 'L12'), ('13', 'ok13', 'L13'), ('23', 'ok23', 'L23')]:
        s = df[df[okc]]
        summary[f'nonzero_Lk{ptag}_given_cert_wilson'] = wilson(int((s[lc] != 0).sum()), len(s))
        summary[f'Lk{ptag}_certified_min_max'] = [int(s[lc].min()), int(s[lc].max())]
    dump_json(os.path.join(args.out_dir, 'stats_census_summary.json'), summary)
    print('CENSUS SUMMARY:', json.dumps(summary), flush=True)
if __name__ == '__main__':
    main()
