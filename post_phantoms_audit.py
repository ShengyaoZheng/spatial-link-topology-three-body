import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import sys
import json
import math
import time
import argparse
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy import stats as spstats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prod_pipeline as pp
from solver_nb import unpack_u
from dop853_flow import dop853_int
from link_vec import link_one_vec
import exact_gauss_lk as eg

from _pkg_paths import in_res, out_dir, u_state_file
IN_RES = in_res()
OUT_RES = out_dir('repro_phantom_audit')
RES = OUT_RES
CKPT = os.path.join(OUT_RES, 'phantom_ckpt')
FINE_CKPT = os.path.join(OUT_RES, 'finegrid_ckpt')
DIRS = eg.make_hemisphere_dirs(24)
PAIRS = (('12', 0, 1), ('13', 0, 2), ('23', 1, 2))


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
    nx, ny = len(x), len(y)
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
    eg.rdp3d_open(np.ascontiguousarray(A), 1e-3)


def phantom_orbit(task):
    oid, label, m3, stability, census_flags, census_L = task
    op = os.path.join(CKPT, f'oid_{oid}.json')
    if os.path.exists(op):
        try:
            with open(op) as f:
                return oid, True
        except Exception:
            _ = 0
    t0 = time.time()
    u = np.load(u_state_file(oid))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    m3f = float(m3)
    V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3f, 5e-6, max_total_pts=120000)
    nt = 1024
    arr, _, oki, nsteps = dop853_int(np.ascontiguousarray(X[0], dtype=np.float64), m3f, float(T), nt, 1e-11, 1e-13, 400000, False)
    rec = {
        'orbit_id': int(oid), 'label': str(label), 'm3': m3f, 'stability_census': str(stability),
        'poly_ok': bool(okp), 'nv_coarse': int(nv), 'close_res': float(sm),
        'int_ok_same_time': bool(oki), 'nsteps_int': int(nsteps),
    }
    if oki:
        pos = arr[:-1]
        r1, r2, r3 = pos[:, 0:3], pos[:, 3:6], pos[:, 6:9]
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
        Ar = eg.rdp_closed_3d(A, 2e-6, max_pts=4000)
        Br = eg.rdp_closed_3d(B, 2e-6, max_pts=4000)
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
            mn, mx = int(min(vals)), int(max(vals))
            uq = sorted(set(vals))
            vc = pd.Series(vals).value_counts()
            modal_v = int(vc.index[0])
            modal_c = int(vc.iloc[0])
        else:
            mn = mx = 0
            uq = []
            modal_v, modal_c = None, 0
        dst = rec.get(f'd_same_time_{ptag}', np.nan)
        pair_out.append({
            'orbit_id': int(oid), 'label': str(label), 'm3': m3f, 'stability': str(stability), 'pair': ptag,
            'ok_census': is_cert_census, 'L_census': Lc,
            'lb_fine': lb, 'd_poly3d': d3, 'd_same_time': dst,
            'n_dirs_valid': int(len(vals)), 'n_dirs_deg': int(degs),
            'proj_min': mn, 'proj_max': mx, 'proj_range': int(mx - mn) if len(vals) else None,
            'n_unique_proj_int': int(len(uq)), 'modal_proj_val': modal_v,
            'modal_frac': (float(modal_c / len(vals)) if len(vals) else 0.0),
            'Lperp_val': Lperp,
            'Lperp_nonzero': bool(Lperp is not None and Lperp != 0),
            'modal_eq_L_census': (bool(modal_v == Lc) if (is_cert_census and modal_v is not None) else None),
            'n_unique_exceeds_one': bool(len(uq) > 1),
        })
    out = {'meta': rec, 'pairs': pair_out, 'elapsed_s': float(time.time() - t0)}
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, op)
    return int(oid), True


def fine_orbit(task):
    oid, label, m3, L_base_trip = task
    op = os.path.join(FINE_CKPT, f'oid_{oid}.json')
    if os.path.exists(op):
        return oid, True
    u = np.load(u_state_file(oid))['u'].astype(np.float64)
    cert, _ = pp.certify_orbit(u, float(m3), tol_coarse=2e-6, tol_fine=5e-7, margin1=2e-6, margin2=1e-8)
    rec = {
        'orbit_id': int(oid), 'label': str(label), 'm3': float(m3),
        'base_L12': int(L_base_trip[0]), 'base_L13': int(L_base_trip[1]), 'base_L23': int(L_base_trip[2]),
        'fine_ok12': bool(cert.get('ok12', False)), 'fine_ok13': bool(cert.get('ok13', False)), 'fine_ok23': bool(cert.get('ok23', False)),
        'fine_L12': int(cert['L12']) if cert.get('ok12') else None,
        'fine_L13': int(cert['L13']) if cert.get('ok13') else None,
        'fine_L23': int(cert['L23']) if cert.get('ok23') else None,
        'fine_dlb12': float(cert.get('dlb12', np.nan)), 'fine_dlb13': float(cert.get('dlb13', np.nan)), 'fine_dlb23': float(cert.get('dlb23', np.nan)),
    }
    rec['fine_ok_all3'] = bool(rec['fine_ok12'] and rec['fine_ok13'] and rec['fine_ok23'])
    rec['same_triple_where_fine_all3'] = bool(rec['fine_ok_all3'] and (rec['fine_L12'], rec['fine_L13'], rec['fine_L23']) == tuple(int(v) for v in L_base_trip))
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f)
    os.replace(tmp, op)
    return int(oid), True


def summarize_all():
    files = sorted([f for f in os.listdir(CKPT) if f.startswith('oid_') and f.endswith('.json')])
    all_pairs = []
    metas = []
    for f in files:
        with open(os.path.join(CKPT, f)) as fh:
            o = json.load(fh)
        metas.append(o['meta'])
        all_pairs.extend(o['pairs'])
    df = pd.DataFrame(all_pairs)
    df.to_parquet(os.path.join(RES, 'phantom_pair_audit.parquet'), index=False)
    mdf = pd.DataFrame(metas)
    mdf.to_parquet(os.path.join(RES, 'phantom_orbit_meta.parquet'), index=False)

    s = {'n_orbits_audited': int(len(mdf)), 'n_pair_audits': int(len(df))}
    cert_df = df[df['ok_census'].astype(bool)]
    non_df = df[~df['ok_census'].astype(bool)]

    s['certified_pairs_summary'] = {
        'n': int(len(cert_df)),
        'frac_n_unique_proj_int_eq_1': wilson(int((cert_df['n_unique_proj_int'] == 1).sum()), len(cert_df)),
        'frac_modal_eq_L_census': wilson(int(cert_df['modal_eq_L_census'].fillna(False).astype(bool).sum()), int(cert_df['modal_eq_L_census'].notna().sum())),
        'median_proj_range': float(cert_df['proj_range'].median()),
        'p95_proj_range': float(cert_df['proj_range'].quantile(0.95)),
        'median_Lperp_nonzero_given_nonzero_Lk': float(cert_df.loc[cert_df['L_census'] != 0, 'Lperp_nonzero'].mean()) if (cert_df['L_census'] != 0).any() else None,
        'median_d_poly3d': float(cert_df['d_poly3d'].median()),
        'median_d_same_time': float(cert_df['d_same_time'].median()),
    }
    s['noncertified_pairs_summary'] = {
        'n': int(len(non_df)),
        'frac_n_unique_proj_int_gt_1': wilson(int((non_df['n_unique_proj_int'] > 1).sum()), len(non_df)),
        'median_n_unique_proj_int': float(non_df['n_unique_proj_int'].median()),
        'iqr_n_unique_proj_int': [float(non_df['n_unique_proj_int'].quantile(0.25)), float(non_df['n_unique_proj_int'].quantile(0.75))],
        'max_n_unique_proj_int': int(non_df['n_unique_proj_int'].max()),
        'median_proj_range': float(non_df['proj_range'].median()),
        'iqr_proj_range': [float(non_df['proj_range'].quantile(0.25)), float(non_df['proj_range'].quantile(0.75))],
        'max_proj_range': int(non_df['proj_range'].max()),
        'frac_Lperp_nonzero': wilson(int(non_df['Lperp_nonzero'].sum()), int(non_df['Lperp_val'].notna().sum())),
        'n_Lperp_defined': int(non_df['Lperp_val'].notna().sum()),
        'Lperp_abs_median_among_nonzero': float(non_df.loc[non_df['Lperp_nonzero'], 'Lperp_val'].abs().median()) if non_df['Lperp_nonzero'].any() else None,
        'Lperp_abs_max': float(non_df['Lperp_val'].abs().max()) if non_df['Lperp_val'].notna().any() else None,
        'median_d_poly3d': float(non_df['d_poly3d'].median()),
        'q10_d_poly3d': float(non_df['d_poly3d'].quantile(0.10)),
        'median_d_same_time': float(non_df['d_same_time'].median()),
        'q05_d_same_time': float(non_df['d_same_time'].quantile(0.05)),
        'frac_d_poly3d_lt_1e_3': wilson(int((non_df['d_poly3d'] < 1e-3).sum()), len(non_df)),
        'frac_d_poly3d_lt_1e_4': wilson(int((non_df['d_poly3d'] < 1e-4).sum()), len(non_df)),
    }

    pvals = {}
    for metric, col in [('proj_range', 'proj_range'), ('n_unique_proj_int', 'n_unique_proj_int'), ('d_poly3d', 'd_poly3d'), ('d_same_time', 'd_same_time')]:
        a = non_df[col].dropna().astype(float).values
        b = cert_df[col].dropna().astype(float).values
        u_stat, pv = spstats.mannwhitneyu(a, b, alternative='two-sided')
        cd = cliffs_delta(a, b)
        cd_ci = bootstrap_ci_stat(a, b, cliffs_delta, B=2000, seed=4242)
        med_diff = float(np.median(a) - np.median(b))
        md_ci = bootstrap_ci_stat(a, b, lambda x, y: np.median(x) - np.median(y), B=2000, seed=4243)
        pvals[f'mw_{metric}_noncert_vs_cert'] = float(pv)
        s[f'test_{metric}_noncert_vs_cert'] = {
            'n_noncert': int(len(a)), 'n_cert': int(len(b)), 'median_noncert': float(np.median(a)), 'median_cert': float(np.median(b)),
            'U': float(u_stat), 'P': float(pv), 'cliffs_delta_noncert_minus_cert': float(cd), 'cliffs_delta_95ci': cd_ci,
            'median_diff': med_diff, 'median_diff_95ci': md_ci,
        }

    rho, p_sp = spstats.spearmanr(non_df['d_poly3d'].astype(float), non_df['proj_range'].astype(float))
    rng = np.random.default_rng(999)
    x = non_df['d_poly3d'].astype(float).values
    y = non_df['proj_range'].astype(float).values
    bs = []
    for _ in range(1000):
        idx = rng.integers(0, len(x), len(x))
        bs.append(float(spstats.spearmanr(x[idx], y[idx])[0]))
    s['spearman_d_poly3d_vs_proj_range_noncert'] = {
        'n': int(len(x)), 'rho': float(rho), 'P': float(p_sp), 'CI95_boot_B1000': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    }
    pvals['spearman_d_poly3d_vs_proj_range_noncert'] = float(p_sp)

    if (cert_df['L_census'] != 0).any():
        cc = cert_df[cert_df['L_census'] != 0]
        a_nz = int(non_df['Lperp_nonzero'].sum())
        a_tot = int(non_df['Lperp_val'].notna().sum())
        b_nz = int(cc.loc[cc['L_census'] != 0, 'Lperp_nonzero'].sum())
        b_tot = int(len(cc.loc[cc['L_census'] != 0]))
        fisher_p = float(spstats.fisher_exact([[a_nz, a_tot - a_nz], [b_nz, b_tot - b_nz]])[1])
        s['Lperp_nonzero_noncert_vs_cert_nonzeroL'] = {'noncert_k': a_nz, 'noncert_n': a_tot, 'cert_k': b_nz, 'cert_n': b_tot, 'Fisher_P': fisher_p}
        pvals['Lperp_nonzero_noncert_vs_cert_nonzeroL'] = fisher_p

    keys = sorted(pvals.keys())
    ps = np.array([pvals[k] for k in keys], dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = ps[idx] * m / (rank + 1.0)
        prev = min(prev, val)
        q[idx] = min(1.0, prev)
    s['BH_FDR_q_values'] = {k: float(q[i]) for i, k in enumerate(keys)}

    ffiles = sorted([f for f in os.listdir(FINE_CKPT) if f.startswith('oid_') and f.endswith('.json')])
    frows = [json.load(open(os.path.join(FINE_CKPT, f))) for f in ffiles]
    fdf = pd.DataFrame(frows)
    if len(fdf):
        fdf.to_parquet(os.path.join(RES, 'finegrid_convergence.parquet'), index=False)
        k_same = int(fdf['same_triple_where_fine_all3'].sum())
        per_pair_fine = {}
        for lc in ('12', '13', '23'):
            mask = fdf[f'fine_ok{lc}'].astype(bool)
            subf = fdf[mask]
            keq = int((subf[f'fine_L{lc}'] == subf[f'base_L{lc}']).sum())
            per_pair_fine[lc] = wilson(keq, int(len(subf)))
        s['finegrid_check'] = {
            'n_baseline_all3_orbits': int(len(fdf)),
            'k_still_all3_and_identical_triple': k_same,
            'frac_identical': wilson(k_same, len(fdf)),
            'frac_still_all3_cert': wilson(int(fdf['fine_ok_all3'].sum()), len(fdf)),
            'per_pair_fine_L_eq_base_among_fine_cert': per_pair_fine,
        }

    with open(os.path.join(RES, 'stats_phantoms_finegrid.json'), 'w') as f:
        json.dump(s, f, indent=2)
    print('PHANTOM + FINEGRID SUMMARY DONE', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--u-dir', default=None)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if getattr(args, 'u_dir', None):
        os.environ['CENSUS_U_DIR'] = args.u_dir
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(FINE_CKPT, exist_ok=True)
    t0 = time.time()
    _warmup()
    print(f'warmup {time.time() - t0:.1f}s', flush=True)

    df = pd.read_parquet(os.path.join(IN_RES, 'census_full.parquet'))
    for c in ('ok12', 'ok13', 'ok23', 'ok_curve'):
        df[c] = df[c].fillna(False).astype(bool)
    df['ok_all3_calc'] = df['ok12'] & df['ok13'] & df['ok23']
    rng = np.random.default_rng(20261227)
    closed = df[df['ok_curve'].astype(bool)].copy()
    non_all = closed[~closed['ok_all3_calc']].copy()
    non_all['pat'] = non_all['ok12'].astype(int).astype(str) + non_all['ok13'].astype(int).astype(str) + non_all['ok23'].astype(int).astype(str)
    non_sel_parts = []
    pats = sorted(non_all['pat'].unique().tolist())
    for p in pats:
        sub = non_all[non_all['pat'] == p]
        quota = int(round(160 * len(sub) / len(non_all)))
        quota = max(4, min(quota, len(sub)))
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

    with Pool(args.workers) as pool:
        d1 = 0
        for oid, ok in pool.imap_unordered(phantom_orbit, ptasks):
            d1 += 1
            if d1 % 20 == 0 or d1 == len(ptasks):
                print(f'phantom {d1}/{len(ptasks)} elapsed={time.time() - t0:.1f}s', flush=True)
        d2 = 0
        for oid, ok in pool.imap_unordered(fine_orbit, ftasks):
            d2 += 1
            if d2 % 20 == 0 or d2 == len(ftasks):
                print(f'finegrid {d2}/{len(ftasks)} elapsed={time.time() - t0:.1f}s', flush=True)
    summarize_all()


if __name__ == '__main__':
    main()
