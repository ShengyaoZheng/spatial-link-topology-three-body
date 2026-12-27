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
from scipy import stats as spstats
import prod_pipeline as pp
from solver_nb import solve_periodic_ms, unpack_u, pack_u
from dop853_flow import dop853_int
import chen_hf_io as chf
HERE = os.path.dirname(os.path.abspath(__file__))
RES = None
CKPT = None

def _mc_warmup():
    x = pp.state_from_ic(0.2, 0.4, 0.5, 0.1, 1.0)
    u, rn, ok, w = solve_periodic_ms(x, 6.0, 1.0, K=4, max_iter=1, tol=1e-08, work_budget=100)
    X = np.tile(x.reshape(1, 18), (4, 1))
    X[0, 0] = -1.0
    X[1, 0] = 1.0
    X[2, 0] = -0.8
    X[3, 0] = 0.8
    pp.certify_orbit(np.concatenate([X.reshape(-1), [6.0]]), 1.0, tol_coarse=0.002, tol_fine=0.001, margin1=2e-05, margin2=1e-06)

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(max(0.0, cen - half)), float(min(1.0, cen + half)))

def eval_and_cert(u, rn, work, m_new, ci, entry, direction, m3_lo, m3_hi, T_prev, K_u, n_step):
    Xn, Tn = unpack_u(u, K_u)
    t_jump = abs(float(Tn) - float(T_prev)) / max(abs(float(T_prev)), 1e-12)
    ms_ok = bool(rn is not None and np.isfinite(rn) and (rn < 1e-08) and np.isfinite(Tn) and (Tn > 0) and (t_jump < 0.15))
    row = {'ci': int(ci), 'entry': int(entry), 'm3': float(m_new), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi), 'direction': direction, 'step_index': int(n_step), 'K_u': int(K_u), 'mrn_ms': float(rn) if rn is not None and np.isfinite(rn) else float('nan'), 'work_ms': int(work or 0), 't_jump_rel': float(t_jump), 'ms_ok': ms_ok, 'T_ref': float(Tn), 'K_scale': np.nan, 'h_spread_max': np.nan, 'ok12': False, 'ok13': False, 'ok23': False, 'ok_all3': False, 'L12': None, 'L13': None, 'L23': None, 'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan}
    if ms_ok:
        Hs = np.array([float(pp.hamiltonian(Xn[k], float(m_new))) for k in range(K_u)])
        row['h_spread_max'] = float(np.max(np.abs(Hs - Hs[0])))
        row['K_scale'] = float(Tn * Tn * (-Hs[0]) ** 3) if Hs[0] < 0 else np.nan
        cert, _ = pp.certify_orbit(u, float(m_new), tol_coarse=1e-05, tol_fine=2e-06, margin1=2e-06, margin2=1e-07)
        for bk in ('ok12', 'ok13', 'ok23', 'ok_all3'):
            row[bk] = bool(cert.get(bk, False))
        for dk in ('dlb12', 'dlb13', 'dlb23'):
            vv = cert.get(dk, np.nan)
            row[dk] = float(vv) if vv is not None and np.isfinite(vv) else np.nan
        for Lc in ('L12', 'L13', 'L23'):
            vv = cert.get(Lc, None)
            okk = row['ok' + Lc[1:]]
            row[Lc] = int(vv) if okk and vv is not None and np.isfinite(float(vv)) and (abs(float(vv)) < 999999) else None
    return (row, ms_ok)

def run_interval_adapt(task):
    ci, entry, m3_lo, m3_hi = task
    op = os.path.join(CKPT, f'ci_{ci}.json')
    if os.path.exists(op):
        try:
            with open(op) as f:
                old = json.load(f)
            if old.get('done'):
                return (int(ci), len(old['records']))
        except Exception:
            _ = 0
    u0 = np.load(os.path.join(RES, 'chen48_u', f'u_{ci}.npz'))['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    X0, T0 = unpack_u(u0, K_u)
    T0f = float(T0)
    row0, _ = eval_and_cert(u0, 0.0, 0, 1.0, ci, entry, 'base', m3_lo, m3_hi, T0f, K_u, 0)
    row0['u'] = [float(x) for x in u0]
    lo_inner = float(m3_lo) + 0.01 * (float(m3_hi) - float(m3_lo))
    hi_inner = float(m3_hi) - 0.01 * (float(m3_hi) - float(m3_lo))
    records = [row0]
    for direction, target in (('down', lo_inner), ('up', hi_inner)):
        span = abs(target - 1.0)
        sign = 1.0 if target > 1.0 else -1.0
        h_min = span * 2e-05
        h_max = span / 12.0
        h = span / 20.0
        m_cur = 1.0
        u_cur = u0.copy()
        T_cur = T0f
        u_last = None
        m_last = None
        n_acc = 0
        n_rej = 0
        unresolved = []
        fail_start = None
        n_iter_guard = 0
        n_rej = 0
        stop_reason = 'target_reached'
        while (target - m_cur) * sign > 1e-12 and n_iter_guard < 900:
            n_iter_guard += 1
            if abs(target - m_cur) < h:
                h = abs(target - m_cur)
            m_next = m_cur + sign * h
            if n_acc > 0 and u_last is not None and (m_last is not None) and (abs(m_cur - m_last) > 1e-14):
                alpha = (m_next - m_cur) / (m_cur - m_last)
                u_seed = u_cur + alpha * (u_cur - u_last)
                if u_seed.shape != u0.shape:
                    u_seed = u_cur.copy()
                T_seed = T_cur + alpha * (T_cur - float(unpack_u(u_last, K_u)[1]))
            else:
                u_seed = u_cur.copy()
                T_seed = float(T_cur)
            u_new = None
            rn = np.nan
            work = 0
            try:
                u_new, rn, okms, work = solve_periodic_ms(np.ascontiguousarray(u_seed[:18], dtype=np.float64), float(T_seed), float(m_next), K=K_u, max_iter=12, tol=1e-11, work_budget=90000, seed_u=np.ascontiguousarray(u_seed, dtype=np.float64))
                if u_new is None or rn is None or (not np.isfinite(rn)) or (rn >= 1e-08):
                    u_new, rn, okms, work2 = solve_periodic_ms(np.ascontiguousarray(u_cur[:18], dtype=np.float64), float(T_cur), float(m_next), K=K_u, max_iter=20, tol=1e-11, work_budget=120000, seed_u=np.ascontiguousarray(u_cur, dtype=np.float64))
                    work = int(work or 0) + int(work2 or 0)
            except Exception:
                u_new, rn = (None, np.nan)
            if u_new is not None and rn is not None and np.isfinite(rn) and (rn < 1e-08):
                row_c, ok_acc = eval_and_cert(np.asarray(u_new, dtype=np.float64), float(rn), work, m_next, ci, entry, direction, m3_lo, m3_hi, T_cur, K_u, n_acc + 1)
                if ok_acc:
                    u_new_f = np.asarray(u_new, dtype=np.float64)
                    Xn, Tn = unpack_u(u_new_f, K_u)
                    u_last = u_cur.copy()
                    m_last = m_cur
                    u_cur = u_new_f.copy()
                    m_cur = float(m_next)
                    T_cur = float(Tn)
                    n_acc += 1
                    row_c['u'] = [float(x) for x in u_new_f]
                    records.append(row_c)
                    h = min(h * 1.3, h_max)
                    continue
            n_rej += 1
            if h * 0.5 < h_min:
                stop_reason = 'step_floor_reached'
                break
            h = h * 0.5
    out = {'ci': int(ci), 'entry': int(entry), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi), 'lo_inner': float(lo_inner), 'hi_inner': float(hi_inner), 'K_u': int(K_u), 'n_rejected_steps': int(n_rej), 'reach_m_min': float(min((r['m3'] for r in records))), 'reach_m_max': float(max((r['m3'] for r in records))), 'records': records, 'done': True}
    tmp = op + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, op)
    return (int(ci), len(records))

def summarize_adapt():
    files = sorted([f for f in os.listdir(CKPT) if f.startswith('ci_') and f.endswith('.json')])
    rows = []
    meta_rows = []
    for f in files:
        with open(os.path.join(CKPT, f)) as fh:
            o = json.load(fh)
        for r in o['records']:
            rr = {k: v for k, v in r.items() if k != 'u'}
            rows.append(rr)
        meta_rows.append({'ci': o['ci'], 'entry': o['entry'], 'm3_lo': o['m3_lo'], 'm3_hi': o['m3_hi'], 'lo_inner': o['lo_inner'], 'hi_inner': o['hi_inner'], 'n_records': len(o['records']), 'reach_m_min': o.get('reach_m_min', 1.0), 'reach_m_max': o.get('reach_m_max', 1.0), 'n_rejected_steps': o.get('n_rejected_steps', 0)})
    df = pd.DataFrame(rows)
    for c in ('ms_ok', 'ok12', 'ok13', 'ok23', 'ok_all3'):
        df[c] = df[c].fillna(False).astype(bool)
    df.to_parquet(os.path.join(RES, 'chen48_mass_adaptive.parquet'), index=False)
    pd.DataFrame(meta_rows).to_csv(os.path.join(RES, 'chen48_mass_adaptive_intervals.csv'), index=False)
    s = {}
    s['n_intervals'] = int(df['ci'].nunique())
    s['n_points_total'] = int(len(df))
    s['n_ms_ok'] = int(df['ms_ok'].sum())
    s['ms_ok_frac'] = wilson(int(df['ms_ok'].sum()), len(df))
    sub13 = df[df['ok13'] & df['ok23']]
    s['L13_eq_L23_among_cert_points'] = {'eq': int((sub13['L13'].astype(float) == sub13['L23'].astype(float)).sum()), 'n': int(len(sub13))}
    pair_rows = []
    int_rows = []
    for (ci, entry), g in df.groupby(['ci', 'entry']):
        g_ok = g[g['ms_ok']].sort_values('m3')
        gb = g[g['direction'] == 'base']
        brow = gb.iloc[0] if len(gb) else None
        base_all3 = bool(brow is not None and brow['ok_all3'])
        w = float(g['m3_hi'].iloc[0] - g['m3_lo'].iloc[0])
        lo_in = float(g['m3_lo'].iloc[0]) + 0.01 * w
        hi_in = float(g['m3_hi'].iloc[0]) - 0.01 * w
        reach_dn = float(g_ok['m3'].min()) if len(g_ok) else 1.0
        reach_up = float(g_ok['m3'].max()) if len(g_ok) else 1.0
        cov_dn = (1.0 - reach_dn) / max(1.0 - lo_in, 1e-15)
        cov_up = (reach_up - 1.0) / max(hi_in - 1.0, 1e-15)
        base_trip = (int(brow['L12']), int(brow['L13']), int(brow['L23'])) if base_all3 else None
        all_okall3 = bool(len(g_ok) and g_ok['ok_all3'].all())
        lock_same = bool(base_all3 and all_okall3 and all(((int(r['L12']), int(r['L13']), int(r['L23'])) == base_trip for _, r in g_ok.iterrows())))
        n_pairs_change = 0
        for ptag, Lcol, okc, dcol in [('12', 'L12', 'ok12', 'dlb12'), ('13', 'L13', 'ok13', 'dlb13'), ('23', 'L23', 'ok23', 'dlb23')]:
            base_L = int(brow[Lcol]) if brow is not None and brow[okc] else None
            cr = g_ok[g_ok[okc]][['m3', Lcol, dcol]].dropna(subset=[Lcol]).sort_values('m3')
            ls = [int(v) for v in cr[Lcol].tolist()]
            ms = [float(v) for v in cr['m3'].tolist()]
            dls = [float(v) for v in cr[dcol].tolist()]
            brackets = []
            for i in range(len(ls) - 1):
                if ls[i] != ls[i + 1]:
                    brackets.append({'m_lo': min(ms[i], ms[i + 1]), 'm_hi': max(ms[i], ms[i + 1]), 'L_at_lower_m': ls[i] if ms[i] < ms[i + 1] else ls[i + 1], 'L_at_upper_m': ls[i + 1] if ms[i] < ms[i + 1] else ls[i], 'm_span': abs(ms[i + 1] - ms[i]), 'dlb_endpoints': [dls[i], dls[i + 1]]})
            keep = int(sum((1 for v in ls if base_L is not None and v == base_L)))
            full_lock = bool(base_L is not None and len(ls) == len(g_ok) and (len(g_ok) > 0) and (keep == len(ls)))
            has_ch = len(brackets) > 0
            if has_ch:
                n_pairs_change += 1
            pair_rows.append({'ci': int(ci), 'entry': int(entry), 'pair': ptag, 'base_L': base_L, 'n_ms_ok': int(len(g_ok)), 'n_cert_pts': int(len(ls)), 'frac_pts_cert': float(len(ls) / len(g_ok)) if len(g_ok) else None, 'full_pair_link_lock_vs_base': full_lock, 'has_certified_Lk_change': has_ch, 'n_change_brackets': len(brackets), 'first_bracket': brackets[0] if brackets else None, 'min_span_of_change_m3': min([b['m_span'] for b in brackets]) if brackets else None, 'L_min': min(ls) if ls else None, 'L_max': max(ls) if ls else None, 'min_dlb_cert': min(dls) if dls else None, 'm3_interval_width': w, 'retention_frac_of_ms_ok': keep / len(ls) if ls else None, 'min_cert_bracket_width_m3': min((abs(ms[i + 1] - ms[i]) for i in range(len(ls) - 1) if ls[i] != ls[i + 1])) if has_ch else None})
        int_rows.append({'ci': int(ci), 'entry': int(entry), 'base_all3': base_all3, 'base_trip': list(base_trip) if base_trip else None, 'n_ms_ok': int(len(g_ok)), 'all_ms_ok_ok_all3': all_okall3, 'all3_lock_same_as_base': lock_same, 'n_pairs_with_change': n_pairs_change, 'm3_width': w, 'cov_down_frac': float(cov_dn), 'cov_up_frac': float(cov_up)})
    pdf = pd.DataFrame(pair_rows)
    idf = pd.DataFrame(int_rows)
    pdf.to_parquet(os.path.join(RES, 'chen48_mass_adapt_pair_summary.parquet'), index=False)
    idf.to_parquet(os.path.join(RES, 'chen48_mass_adapt_interval_summary.parquet'), index=False)
    wp = lambda k, n: {'k': int(k), 'n': int(n), 'p': wilson(k, n)[0], 'lo': wilson(k, n)[1], 'hi': wilson(k, n)[2]}
    s['mean_cov_down_frac'] = float(idf['cov_down_frac'].median())
    s['mean_cov_up_frac_median'] = float(idf['cov_up_frac'].median())
    s['intervals_base_all3_cert'] = int(idf['base_all3'].sum())
    s['intervals_with_ge1_pair_cert_change'] = wp(int((idf['n_pairs_with_change'] >= 1).sum()), int(len(idf)))
    s['intervals_with_ge1_pair_change_among_base_all3'] = wp(int((idf.loc[idf['base_all3'], 'n_pairs_with_change'] >= 1).sum()), int(idf['base_all3'].sum()))
    s['intervals_all3_lock_same_as_base_among_base_all3'] = wp(int(idf['all3_lock_same_as_base'].sum()), int(idf['base_all3'].sum()))
    s['pair_intervals_total'] = wp(int(len(pdf)), int(len(pdf)))
    s['pair_intervals_full_lock'] = wp(int(pdf['full_pair_link_lock_vs_base'].sum()), int(len(pdf)))
    s['pair_intervals_with_change'] = wp(int(pdf['has_certified_Lk_change'].sum()), int(len(pdf)))
    s['pair_intervals_with_change_among_base_cert'] = wp(int(pdf[pdf['base_L'].notna()]['has_certified_Lk_change'].sum()), int(pdf['base_L'].notna().sum()))
    s['total_change_brackets'] = int(pdf['n_change_brackets'].sum())
    s['min_m_span_of_change_m3'] = float(pdf['min_span_of_change_m3'].min()) if pdf['min_span_of_change_m3'].notna().any() else None
    s['median_change_m3_span'] = float(pdf['min_span_of_change_m3'].median()) if pdf['min_span_of_change_m3'].notna().any() else None
    by_pair = {}
    for ptag, g in pdf.groupby('pair'):
        by_pair[str(ptag)] = {'n': int(len(g)), 'n_full_lock': int(g['full_pair_link_lock_vs_base'].sum()), 'n_change': int(g['has_certified_Lk_change'].sum())}
    s['by_pair'] = by_pair
    s['change_intervals_detail'] = [{'ci': int(r['ci']), 'entry': int(r['entry']), 'm3_width': float(r['m3_width']), 'n_pairs_with_change': int(r['n_pairs_with_change']), 'base_trip': r['base_trip']} for _, r in idf[idf['n_pairs_with_change'] > 0].iterrows()]
    pdf_b = pdf[pdf['base_L'].notna()]
    if len(pdf_b) > 10:
        rho, pv = spstats.spearmanr(pdf_b['m3_interval_width'], pdf_b['retention_frac_of_ms_ok'])
        s['spearman_width_vs_retention'] = {'n': int(len(pdf_b)), 'rho': float(rho), 'P': float(pv)}
    with open(os.path.join(RES, 'stats_mass_cont_adaptive.json'), 'w') as f:
        json.dump(s, f, indent=2)
    print('ADAPTIVE MASS CONT SUMMARY DONE', flush=True)

def _init_mc_worker(res_dir, ckpt_dir):
    globals()['RES'] = res_dir
    globals()['CKPT'] = ckpt_dir

def reconstruct_chen_u48(chen_dir, out_u_dir):
    os.makedirs(out_u_dir, exist_ok=True)
    certs = chf.load_census_certs(chen_dir)
    claims = chf.load_mass_claims(chen_dir)
    assert len(certs) == 48 and len(claims) == 48
    xw = np.array([-1.0, 0, 0, 1.0, 0, 0, 0, 0, 0.5, 0.1, 0.2, 0.3, 0.1, 0.2, -0.3, -0.2, -0.4, 0.0])
    seg_x_w = chf.integrate_nodes_from_bary
    solve_periodic_ms(xw, 0.5, 1.0, K=4, max_iter=1, tol=1e-06, work_budget=100, seed_u=pack_u(np.repeat(xw[None, :], 4, axis=0), 1.0))
    meta_rows = []
    for c in certs:
        ci = int(c['ci'])
        x0 = chf.qw_to_bary(c['nodes12'][0], 1.0)
        Tc = float(c['T'])
        arr, phi, okd, ns = dop853_int(x0, 1.0, Tc, 32, 1e-12, 1e-14, 60000, False)
        u32 = pack_u(arr[:32].copy(), Tc)
        u_ms, mrn_ms, ok_ms, wu = solve_periodic_ms(x0, Tc, 1.0, K=32, max_iter=14, tol=1e-12, work_budget=80000, seed_u=u32)
        assert np.isfinite(mrn_ms) and mrn_ms < 1e-08, f'Chen baseline MS failed at ci={ci}: mrn={mrn_ms}'
        np.savez_compressed(os.path.join(out_u_dir, f'u_{ci}.npz'), u=u_ms, T=Tc, mrn=mrn_ms)
        meta_rows.append({'ci': ci, 'mrn_ms': float(mrn_ms), 'T_chen': Tc})
    pd.DataFrame(meta_rows).to_csv(os.path.join(out_u_dir, 'chen48_reconstructed_baseline.csv'), index=False)
    return claims

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chen-dir', default=os.path.join(HERE, 'chen_data'))
    ap.add_argument('--fetch-chen', action='store_true')
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'repro_chen'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    chen_dir = os.path.abspath(args.chen_dir)
    if args.fetch_chen:
        chf.download_chen_files(chen_dir)
    claims = chf.load_mass_claims(chen_dir)
    out_dir = os.path.abspath(args.out_dir)
    res_dir = out_dir
    ckpt_dir = os.path.join(out_dir, 'mass_cont_adapt_ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)
    u_dir = os.path.join(out_dir, 'chen48_u')
    _init_mc_worker(res_dir, ckpt_dir)
    reconstruct_chen_u48(chen_dir, u_dir)
    _mc_warmup()
    ci_entry = pd.read_csv(os.path.join(HERE, 'chen48_ci_entry_map.csv'))
    emap = {int(r['ci']): int(r['entry']) for _, r in ci_entry.iterrows()}
    tasks = [(int(ci), int(emap[int(ci)]), float(claims[int(ci)]['m3_lo']), float(claims[int(ci)]['m3_hi'])) for ci in sorted(claims.keys())]
    ctx = get_context('fork')
    t0 = time.time()
    with ctx.Pool(args.workers, initializer=_init_mc_worker, initargs=(res_dir, ckpt_dir)) as pool:
        for i, (ci, nrec) in enumerate(pool.imap_unordered(run_interval_adapt, tasks)):
            print(f'adaptive interval {i + 1}/48 done ci={ci} nrec={nrec} elapsed={time.time() - t0:.1f}s', flush=True)
    _init_mc_worker(res_dir, ckpt_dir)
    summarize_adapt()
    print('MASS CONTINUATION SUMMARY DONE ->', os.path.join(res_dir, 'stats_mass_cont_adaptive.json'), flush=True)
if __name__ == '__main__':
    main()
