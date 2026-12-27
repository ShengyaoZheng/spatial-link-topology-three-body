import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import sys
import json
import math
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prod_pipeline as pp
from solver_nb import solve_periodic_ms, unpack_u

from _pkg_paths import in_res, out_dir, chen48_u_dir
IN_RES = in_res()
OUT_RES = out_dir('repro_mass_cont_fixed')
RES = OUT_RES
CKPT_DIR = os.path.join(OUT_RES, 'mass_cont_ckpt')
N_WORKERS = 3


def _warmup():
    x = pp.state_from_ic(0.2, 0.4, 0.5, 0.1, 1.0)
    pp.hamiltonian(x, 1.0)
    u, rn, ok, w = solve_periodic_ms(x, 6.0, 1.0, K=4, max_iter=1, tol=1e-8, work_budget=100)
    X = np.zeros((4, 18), dtype=np.float64)
    for k in range(4):
        X[k] = x
    X[0, 0] = -1.0
    X[1, 0] = 1.0
    X[2, 0] = -0.8
    X[3, 0] = 0.8
    try:
        pp.certify_orbit(np.concatenate([X.reshape(-1), [6.0]]), 1.0, tol_coarse=2e-3, tol_fine=1e-3)
    except Exception:
        _ = 0


def run_interval(task):
    ci, entry, m3_lo, m3_hi, n_steps_side = task
    out_path = os.path.join(CKPT_DIR, f'ci_{ci}.json')
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                old = json.load(f)
            if len(old) >= 2 * n_steps_side + 1:
                return ci, len(old)
        except Exception:
            _ = 0

    u0 = np.load(os.path.join(chen48_u_dir(), f'u_{ci}.npz'))['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    lo = float(m3_lo) + 0.02 * (m3_hi - m3_lo)
    hi = float(m3_hi) - 0.02 * (m3_hi - m3_lo)
    down_pts = list(np.linspace(1.0, lo, n_steps_side + 1)[1:])
    up_pts = list(np.linspace(1.0, hi, n_steps_side + 1)[1:])

    rows = []

    def eval_one(m_new, direction, u_seed_u, X_seed0, T_seed):
        try:
            u_new, rn, ok_ms, work = solve_periodic_ms(
                X_seed0, float(T_seed), float(m_new), K=K_u, max_iter=12,
                tol=1e-11, work_budget=80000, seed_u=u_seed_u
            )
            if u_new is not None and rn is not None and np.isfinite(rn) and rn >= 1e-7:
                u_r, rn_r, _, work_r = solve_periodic_ms(
                    X_seed0, float(T_seed), float(m_new), K=K_u, max_iter=20,
                    tol=1e-11, work_budget=120000, seed_u=u_seed_u
                )
                if u_r is not None and rn_r is not None and np.isfinite(rn_r) and rn_r < rn:
                    u_new, rn, work = u_r, rn_r, (work or 0) + (work_r or 0)
            if u_new is not None and rn is not None and np.isfinite(rn) and rn >= 1e-7:
                u_r2, rn_r2, _, work_r2 = solve_periodic_ms(
                    np.ascontiguousarray(X0[0]), float(T0), float(m_new), K=K_u, max_iter=24,
                    tol=1e-11, work_budget=150000
                )
                if u_r2 is not None and rn_r2 is not None and np.isfinite(rn_r2) and rn_r2 < rn:
                    u_new, rn, work = u_r2, rn_r2, (work or 0) + (work_r2 or 0)
        except Exception as e:
            row_err = {'ci': int(ci), 'entry': int(entry), 'm3': float(m_new), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi),
                       'direction': direction, 'K_u': int(K_u), 'mrn_ms': np.nan, 'work_ms': 0, 't_jump_rel': np.nan,
                       'branch_ok': False, 'ms_ok': False, 'T_ref': np.nan, 'K_scale': np.nan, 'h_spread_max': np.nan,
                       'poly_ok_coarse': False, 'ok12': False, 'ok13': False, 'ok23': False, 'ok_all3': False,
                       'L12': None, 'L13': None, 'L23': None, 'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan,
                       'tier12': 0, 'tier13': 0, 'tier23': 0, 'ms_err': str(e)[:200]}
            return row_err, u_seed_u, None, float(T_seed)
        if u_new is None or rn is None or not np.isfinite(rn):
            row_err = {'ci': int(ci), 'entry': int(entry), 'm3': float(m_new), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi),
                       'direction': direction, 'K_u': int(K_u), 'mrn_ms': float(rn) if rn is not None else np.nan, 'work_ms': int(work or 0), 't_jump_rel': np.nan,
                       'branch_ok': False, 'ms_ok': False, 'T_ref': np.nan, 'K_scale': np.nan, 'h_spread_max': np.nan,
                       'poly_ok_coarse': False, 'ok12': False, 'ok13': False, 'ok23': False, 'ok_all3': False,
                       'L12': None, 'L13': None, 'L23': None, 'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan,
                       'tier12': 0, 'tier13': 0, 'tier23': 0}
            return row_err, u_seed_u, None, float(T_seed)
        u_new = np.asarray(u_new, dtype=np.float64)
        try:
            Xn, Tn = unpack_u(u_new, K_u)
        except Exception:
            row_err = {'ci': int(ci), 'entry': int(entry), 'm3': float(m_new), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi),
                       'direction': direction, 'K_u': int(K_u), 'mrn_ms': float(rn), 'work_ms': int(work), 't_jump_rel': np.nan,
                       'branch_ok': False, 'ms_ok': False, 'T_ref': np.nan, 'K_scale': np.nan, 'h_spread_max': np.nan,
                       'poly_ok_coarse': False, 'ok12': False, 'ok13': False, 'ok23': False, 'ok_all3': False,
                       'L12': None, 'L13': None, 'L23': None, 'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan,
                       'tier12': 0, 'tier13': 0, 'tier23': 0}
            return row_err, u_seed_u, None, float(T_seed)
        t_jump = abs(float(Tn) - float(T_seed)) / max(abs(float(T_seed)), 1e-12)
        branch_ok = bool(np.isfinite(Tn) and Tn > 0 and t_jump < 0.25 and np.isfinite(rn))
        ms_ok = bool(rn < 1e-7 and branch_ok)
        row = {
            'ci': int(ci), 'entry': int(entry), 'm3': float(m_new),
            'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi), 'direction': direction,
            'K_u': int(K_u), 'mrn_ms': float(rn), 'work_ms': int(work),
            't_jump_rel': float(t_jump), 'branch_ok': branch_ok, 'ms_ok': ms_ok,
            'T_ref': float(Tn) if np.isfinite(Tn) else np.nan,
            'K_scale': np.nan, 'h_spread_max': np.nan,
            'poly_ok_coarse': False, 'ok12': False, 'ok13': False, 'ok23': False, 'ok_all3': False,
            'L12': None, 'L13': None, 'L23': None,
            'dlb12': np.nan, 'dlb13': np.nan, 'dlb23': np.nan,
            'tier12': 0, 'tier13': 0, 'tier23': 0,
        }
        if ms_ok:
            try:
                Hs = np.array([float(pp.hamiltonian(Xn[k], float(m_new))) for k in range(K_u)])
                H_ref = float(Hs[0])
                row['h_spread_max'] = float(np.max(np.abs(Hs - H_ref)))
                if H_ref < 0:
                    row['K_scale'] = float(Tn * Tn * (-H_ref) ** 3)
                cert, _ = pp.certify_orbit(u_new, float(m_new), tol_coarse=1e-5, tol_fine=2e-6, margin1=2e-6, margin2=1e-7)
                for bk in ('poly_ok_coarse', 'ok12', 'ok13', 'ok23', 'ok_all3'):
                    row[bk] = bool(cert.get(bk, False))
                for tk in ('tier12', 'tier13', 'tier23'):
                    row[tk] = int(cert.get(tk, 0))
                for dk in ('dlb12', 'dlb13', 'dlb23'):
                    vv = cert.get(dk, np.nan)
                    row[dk] = float(vv) if vv is not None and np.isfinite(vv) else np.nan
                for Lc in ('L12', 'L13', 'L23'):
                    vv = cert.get(Lc, None)
                    row[Lc] = int(vv) if (vv is not None and np.isfinite(float(vv)) and abs(float(vv)) < 999999 and row[{'L12': 'ok12', 'L13': 'ok13', 'L23': 'ok23'}[Lc]]) else None
            except Exception as e:
                row['cert_err'] = str(e)[:200]
        return row, u_new, Xn, float(Tn)

    # baseline at m3 = 1.0 evaluated from u0 directly without MS re-solve to anchor exact branch start
    X0, T0 = unpack_u(u0, K_u)
    try:
        Hs = np.array([float(pp.hamiltonian(X0[k], 1.0)) for k in range(K_u)])
        H0 = float(Hs[0])
        cert0, _ = pp.certify_orbit(u0, 1.0, tol_coarse=1e-5, tol_fine=2e-6, margin1=2e-6, margin2=1e-7)
        r0 = {
            'ci': int(ci), 'entry': int(entry), 'm3': 1.0, 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi),
            'direction': 'base', 'K_u': int(K_u), 'mrn_ms': 0.0, 'work_ms': 0, 't_jump_rel': 0.0,
            'branch_ok': True, 'ms_ok': True, 'T_ref': float(T0),
            'K_scale': float(T0 * T0 * (-H0) ** 3) if H0 < 0 else np.nan,
            'h_spread_max': float(np.max(np.abs(Hs - H0))),
            'poly_ok_coarse': bool(cert0.get('poly_ok_coarse', False)),
            'ok12': bool(cert0.get('ok12', False)), 'ok13': bool(cert0.get('ok13', False)), 'ok23': bool(cert0.get('ok23', False)),
            'ok_all3': bool(cert0.get('ok_all3', False)),
            'L12': (int(cert0['L12']) if cert0.get('ok12') else None),
            'L13': (int(cert0['L13']) if cert0.get('ok13') else None),
            'L23': (int(cert0['L23']) if cert0.get('ok23') else None),
            'dlb12': float(cert0['dlb12']) if np.isfinite(cert0.get('dlb12', np.nan)) else np.nan,
            'dlb13': float(cert0['dlb13']) if np.isfinite(cert0.get('dlb13', np.nan)) else np.nan,
            'dlb23': float(cert0['dlb23']) if np.isfinite(cert0.get('dlb23', np.nan)) else np.nan,
            'tier12': int(cert0.get('tier12', 0)), 'tier13': int(cert0.get('tier13', 0)), 'tier23': int(cert0.get('tier23', 0)),
        }
        rows.append(r0)
    except Exception as e:
        rows.append({'ci': int(ci), 'entry': int(entry), 'm3': 1.0, 'direction': 'base', 'ms_ok': False, 'branch_ok': False, 'ms_err': str(e)[:200], 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi)})

    # sweep downward from 1.0 to lo
    u_prev, Xp, Tp = u0.copy(), X0, float(T0)
    for mv in down_pts:
        row, u_cand, Xc, Tc = eval_one(mv, 'down', u_prev, np.ascontiguousarray(Xp[0]), Tp)
        rows.append(row)
        if row['ms_ok'] and Xc is not None:
            u_prev, Xp, Tp = u_cand, Xc, Tc

    # sweep upward from 1.0 to hi
    u_prev, Xp, Tp = u0.copy(), X0, float(T0)
    for mv in up_pts:
        row, u_cand, Xc, Tc = eval_one(mv, 'up', u_prev, np.ascontiguousarray(Xp[0]), Tp)
        rows.append(row)
        if row['ms_ok'] and Xc is not None:
            u_prev, Xp, Tp = u_cand, Xc, Tc

    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rows, f)
    os.replace(tmp, out_path)
    return ci, len(rows)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def summarize(df):
    s = {}
    Npts = len(df)
    s['n_points_total'] = int(Npts)
    s['n_intervals'] = int(df['ci'].nunique())
    for col, name in [('ms_ok', 'ms_ok_points'), ('ok_all3', 'all3_cert_points'), ('ok12', 'ok12_points'), ('ok13', 'ok13_points'), ('ok23', 'ok23_points')]:
        k = int(df[col].astype(bool).sum())
        p, lo, hi = wilson(k, Npts)
        s[name] = {'k': k, 'n': int(Npts), 'p': p, 'lo': lo, 'hi': hi}
    sub = df[df['ok13'].astype(bool) & df['ok23'].astype(bool)]
    s['L13_eq_L23_mass_points'] = {'eq': int((sub['L13'].astype(float) == sub['L23'].astype(float)).sum()), 'n': int(len(sub))}

    # interval-level and pair-level analysis on MS-ok points (m3=1 baseline included and flagged)
    pair_info = []
    interval_full_lock_all3 = []
    interval_pair_lock_counts = []
    transitions_records = []
    n_intervals_base_all3_cert = 0

    for (ci, entry), g in df.groupby(['ci', 'entry']):
        g_ok = g[g['ms_ok'].astype(bool)].sort_values('m3')
        gbase = g[g['direction'] == 'base']
        base_row = gbase.iloc[0] if len(gbase) else None
        base_all3 = bool(base_row is not None and base_row['ok_all3'] and base_row['ms_ok'])
        if base_all3:
            n_intervals_base_all3_cert += 1
        # all3 full lock among MS-ok points: all have ok_all3 True and same triple as m3=1 certified triple (if base certified)
        all_ms_ok_okall3 = bool(len(g_ok) > 0 and g_ok['ok_all3'].astype(bool).all())
        ref_triple = (base_row['L12'], base_row['L13'], base_row['L23']) if (base_row is not None and base_row['ok_all3']) else None
        same_triple_as_base = False
        if ref_triple is not None and all(r is not None for r in ref_triple):
            same_triple_as_base = bool(all_ms_ok_okall3 and all((int(r['L12']), int(r['L13']), int(r['L23'])) == tuple(int(x) for x in ref_triple) for _, r in g_ok.iterrows()))
        interval_full_lock_all3.append({
            'ci': int(ci), 'entry': int(entry), 'n_ms_ok_pts': int(len(g_ok)), 'n_tot_pts': int(len(g)),
            'base_all3_cert': base_all3, 'all_ms_ok_points_ok_all3': all_ms_ok_okall3,
            'all3_lock_same_as_m3_1': bool(same_triple_as_base),
            'width_m3': float(base_row['m3_hi'] - base_row['m3_lo']) if base_row is not None else float(m3_hi - m3_lo),
            'min_dlb12_ms_ok': float(g_ok['dlb12'].min()) if len(g_ok) else np.nan,
            'min_dlb13_ms_ok': float(g_ok['dlb13'].min()) if len(g_ok) else np.nan,
        })

        n_lock_pairs_this_int = 0
        for ptag, Lcol, okc, dcol in [('12', 'L12', 'ok12', 'dlb12'), ('13', 'L13', 'ok13', 'dlb13'), ('23', 'L23', 'ok23', 'dlb23')]:
            base_L = int(base_row[Lcol]) if (base_row is not None and base_row[okc]) else None
            cert_rows = g_ok[g_ok[okc].astype(bool)]
            vals = [int(v) for v in cert_rows[Lcol].tolist() if v is not None]
            n_cert_pts = len(cert_rows)
            n_total_ms = len(g_ok)
            keep_L_base_count = 0
            if base_L is not None and len(g_ok) > 0:
                keep_L_base_count = sum(1 for _, r in g_ok.iterrows() if bool(r[okc]) and r[Lcol] is not None and int(r[Lcol]) == base_L)
            # certified transitions along sorted m3 among certified points: consecutive certified points with different L (both endpoints certified)
            cert_sorted = cert_rows[['m3', Lcol]].dropna().sort_values('m3')
            ms_vals = cert_sorted['m3'].tolist()
            ls_vals = [int(v) for v in cert_sorted[Lcol].tolist()]
            brackets = []
            for i in range(len(ls_vals) - 1):
                if ls_vals[i] != ls_vals[i + 1]:
                    brackets.append((float(ms_vals[i]), float(ms_vals[i + 1]), int(ls_vals[i]), int(ls_vals[i + 1])))
            has_change = len(brackets) > 0
            ret_frac = (keep_L_base_count / len(g_ok)) if (base_L is not None and len(g_ok) > 0) else None
            full_pair_lock = bool(base_L is not None and len(g_ok) > 0 and keep_L_base_count == len(g_ok))
            if full_pair_lock:
                n_lock_pairs_this_int += 1
            min_dlb_ms = float(g_ok[dcol].min()) if len(g_ok) and g_ok[dcol].notna().any() else np.nan
            pair_info.append({
                'ci': int(ci), 'entry': int(entry), 'pair': ptag,
                'base_L': base_L, 'n_ms_ok': int(n_total_ms), 'n_cert_pts': int(n_cert_pts),
                'frac_pts_cert': (float(n_cert_pts / n_total_ms) if n_total_ms else None),
                'n_pts_L_eq_base': int(keep_L_base_count), 'retention_frac_of_ms_ok': ret_frac,
                'full_pair_link_lock_vs_base': bool(full_pair_lock),
                'has_certified_Lk_transition': bool(has_change),
                'n_certified_transitions_brackets': len(brackets),
                'first_bracket': list(brackets[0]) if brackets else None,
                'L_values_certified_min': (int(min(vals)) if vals else None),
                'L_values_certified_max': (int(max(vals)) if vals else None),
                'L_values_certified_n_unique': int(len(set(vals))),
                'min_dlb_ms_ok': min_dlb_ms,
            })
            if has_change:
                transitions_records.append({'ci': int(ci), 'entry': int(entry), 'pair': ptag, 'base_L': base_L, 'first_bracket': list(brackets[0]), 'all_brackets': brackets[:20], 'n_brackets': len(brackets)})
        interval_pair_lock_counts.append({'ci': int(ci), 'entry': int(entry), 'n_pairs_full_lock': int(n_lock_pairs_this_int)})

    pdf = pd.DataFrame(pair_info)
    pdf.to_parquet(os.path.join(RES, 'chen48_mass_pair_summary.parquet'), index=False)
    sdf = pd.DataFrame(interval_full_lock_all3)
    sdf.to_csv(os.path.join(RES, 'chen48_mass_interval_lock.csv'), index=False)

    # core summary counts with Wilson CIs
    def wp(k, n):
        p, lo, hi = wilson(k, n)
        return {'k': int(k), 'n': int(n), 'p': p, 'lo': lo, 'hi': hi}

    s['n_intervals_base_all3_cert'] = int(n_intervals_base_all3_cert)
    s['intervals_all_points_ok_all3'] = wp(int(sdf['all_ms_ok_points_ok_all3'].sum()), 48)
    s['intervals_all3_lock_same_as_m3_1_among_base_cert'] = wp(int(sdf['all3_lock_same_as_m3_1'].sum()), n_intervals_base_all3_cert)
    s['intervals_with_at_least_one_certified_pair_change'] = wp(int(pdf.groupby('ci')['has_certified_Lk_transition'].any().sum()), 48)
    s['intervals_with_ge2_pairs_certified_change'] = wp(int((pdf.groupby('ci')['has_certified_Lk_transition'].sum() >= 2).sum()), 48)

    s['pair_intervals_total_144'] = wp(int(len(pdf)), 144)
    s['pair_intervals_full_link_lock'] = wp(int(pdf['full_pair_link_lock_vs_base'].sum()), int(len(pdf)))
    s['pair_intervals_with_certified_Lk_change'] = wp(int(pdf['has_certified_Lk_transition'].sum()), int(len(pdf)))
    by_pair = {}
    for ptag, g in pdf.groupby('pair'):
        by_pair[str(ptag)] = {
            'n_pair_intervals': int(len(g)),
            'n_full_lock': int(g['full_pair_link_lock_vs_base'].sum()),
            'n_with_certified_change': int(g['has_certified_Lk_transition'].sum()),
            'median_retention_frac_of_ms_ok_among_base_cert': float(g['retention_frac_of_ms_ok'].dropna().median()) if g['retention_frac_of_ms_ok'].notna().any() else None,
            'median_frac_pts_cert': float(g['frac_pts_cert'].dropna().median()),
        }
    s['by_pair_summary'] = by_pair

    # examples of certified transitions sorted by jump magnitude / interval width
    def width_of_ci(ci_v):
        row = df[df['ci'] == ci_v].iloc[0]
        return float(row['m3_hi'] - row['m3_lo'])
    tr_ex = []
    for t in transitions_records:
        ma, mb, la, lb = t['first_bracket']
        tr_ex.append({
            'ci': t['ci'], 'entry': t['entry'], 'pair': t['pair'], 'base_L': t['base_L'],
            'm_a': ma, 'm_b': mb, 'L_a': la, 'L_b': lb, 'delta_L': lb - la,
            'interval_width_m3': width_of_ci(t['ci']), 'n_brackets': t['n_brackets'],
        })
    tr_ex.sort(key=lambda x: -abs(x['delta_L']))
    s['top_certified_transition_examples'] = tr_ex[:20]
    s['n_certified_transition_brackets_total'] = int(pdf['n_certified_transitions_brackets'].sum())

    # correlation between interval mass width and pair retention fraction (Spearman) where base certified
    pdf_b = pdf[pdf['base_L'].notna()].copy()
    wmap = {int(r['ci']): float(r['width_m3']) for r in interval_full_lock_all3}
    pdf_b['width_m3'] = pdf_b['ci'].map(wmap)
    from scipy import stats as spstats
    if len(pdf_b) > 10:
        rho, pv = spstats.spearmanr(pdf_b['width_m3'], pdf_b['retention_frac_of_ms_ok'])
        s['spearman_interval_width_vs_pair_retention'] = {'n': int(len(pdf_b)), 'rho': float(rho), 'p': float(pv)}

    s['interval_full_lock_table'] = interval_full_lock_all3
    s['interval_pair_lock_counts'] = interval_pair_lock_counts
    with open(os.path.join(RES, 'stats_mass_cont.json'), 'w') as f:
        json.dump(s, f, indent=2)


def main():
    global CKPT_DIR
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    t0 = time.time()
    print('Warming up numba kernels in parent...', flush=True)
    _warmup()
    print(f'Warmup done in {time.time()-t0:.1f}s', flush=True)

    b48 = pd.read_parquet(os.path.join(IN_RES, 'chen48_baseline.parquet')).sort_values('ci').reset_index(drop=True)
    tasks = [(int(r['ci']), int(r['entry']), float(r['m3_lo']), float(r['m3_hi']), 18) for _, r in b48.iterrows()]
    if args.test:
        CKPT_DIR = os.path.join(RES, 'mass_cont_test_ckpt')
        os.makedirs(CKPT_DIR, exist_ok=True)
        for f in os.listdir(CKPT_DIR):
            os.remove(os.path.join(CKPT_DIR, f))
        tasks = [(tasks[0][0], tasks[0][1], tasks[0][2], tasks[0][3], 2), (tasks[1][0], tasks[1][1], tasks[1][2], tasks[1][3], 2)]
        t1 = time.time()
        for t in tasks:
            print('test run_interval:', run_interval(t), flush=True)
        print(f'test elapsed {time.time()-t1:.1f}s', flush=True)
        return

    with Pool(N_WORKERS) as pool:
        done = 0
        for ci, np_ in pool.imap_unordered(run_interval, tasks):
            done += 1
            print(f'[{done}/{len(tasks)}] interval ci={ci} n_rows={np_} elapsed={time.time()-t0:.1f}s', flush=True)

    all_rows = []
    for ci, *_ in tasks:
        with open(os.path.join(CKPT_DIR, f'ci_{ci}.json')) as f:
            all_rows.extend(json.load(f))
    df = pd.DataFrame(all_rows)
    for c in ('ms_ok', 'ok12', 'ok13', 'ok23', 'ok_all3', 'poly_ok_coarse'):
        df[c] = df[c].fillna(False).astype(bool)
    df.to_parquet(os.path.join(RES, 'chen48_mass_continuation.parquet'), index=False)
    summarize(df)
    print(f'MASS CONTINUATION ALL DONE in {time.time()-t0:.1f}s, total rows={len(df)}', flush=True)


if __name__ == '__main__':
    main()
