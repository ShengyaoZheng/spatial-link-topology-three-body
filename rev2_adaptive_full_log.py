import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import json
import math
import time
from multiprocessing import get_context
import numpy as np
import pandas as pd

from _pkg_paths import in_res, out_dir, chen48_u_dir
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)

import prod_pipeline as pp
from solver_nb import solve_periodic_ms, unpack_u, ms_res, f_rhs

TASKS_CSV = in_res('chen48_adapt_tasks.csv')
ORIG_U = chen48_u_dir()
OUT_DIR = os.path.join(out_dir('repro_rev2'), 'adapt_full_log')
CKPT = os.path.join(OUT_DIR, 'ckpt')

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None, None]
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, cen - half)), float(min(1.0, cen + half))]

def anchor_rn(u0, m3, K_u):
    f0 = f_rhs(u0[:18], float(m3))
    cvec = f0 / (np.linalg.norm(f0) + 1e-30)
    cref_dot = float(np.dot(cvec, u0[:18]))
    r, okr, _ = ms_res(u0, float(m3), K_u, cvec, cref_dot)
    if r is None or not okr:
        return float('nan')
    return float(np.linalg.norm(np.asarray(r, dtype=np.float64), np.inf))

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
    return row, ms_ok

def run_interval_adapt(task):
    ci, entry, m3_lo, m3_hi = task
    op = os.path.join(CKPT, f'ci_{ci}.json')
    u0 = np.load(os.path.join(ORIG_U, f'u_{ci}.npz'))['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    X0, T0 = unpack_u(u0, K_u)
    T0f = float(T0)
    rn_anchor = anchor_rn(u0, 1.0, K_u)
    row0, ms_ok0 = eval_and_cert(u0, rn_anchor, 0, 1.0, ci, entry, 'base', m3_lo, m3_hi, T0f, K_u, 0)
    lo_inner = float(m3_lo) + 0.01 * (float(m3_hi) - float(m3_lo))
    hi_inner = float(m3_hi) - 0.01 * (float(m3_hi) - float(m3_lo))
    records = [row0]
    all_attempts = []
    dir_summaries = {}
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
        n_rej_ms = 0
        n_rej_tj = 0
        n_newton_calls = 0
        n_iter_guard = 0
        stop_reason = 'target_reached'
        last_rej_h = None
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
            nc = 0
            rn1 = None
            fallback_used = False
            try:
                u_new, rn, okms, work = solve_periodic_ms(np.ascontiguousarray(u_seed[:18], dtype=np.float64), float(T_seed), float(m_next), K=K_u, max_iter=12, tol=1e-11, work_budget=90000, seed_u=np.ascontiguousarray(u_seed, dtype=np.float64))
                nc = 1
                rn1 = float(rn) if rn is not None and np.isfinite(rn) else None
                if u_new is None or rn is None or (not np.isfinite(rn)) or (rn >= 1e-08):
                    fallback_used = True
                    u_new, rn, okms, work2 = solve_periodic_ms(np.ascontiguousarray(u_cur[:18], dtype=np.float64), float(T_cur), float(m_next), K=K_u, max_iter=20, tol=1e-11, work_budget=120000, seed_u=np.ascontiguousarray(u_cur, dtype=np.float64))
                    nc = 2
                    work = int(work or 0) + int(work2 or 0)
            except Exception:
                u_new, rn = (None, np.nan)
            n_newton_calls += nc
            tj_rel = None
            if u_new is not None:
                _, Tn_try = unpack_u(np.asarray(u_new, dtype=np.float64), K_u)
                if np.isfinite(Tn_try) and Tn_try > 0:
                    tj_rel = abs(float(Tn_try) - T_cur) / max(abs(T_cur), 1e-12)
            accepted = False
            fail_cat = None
            row_c = None
            if u_new is not None and rn is not None and np.isfinite(rn) and (rn < 1e-08):
                row_c, ok_acc = eval_and_cert(np.asarray(u_new, dtype=np.float64), float(rn), work, m_next, ci, entry, direction, m3_lo, m3_hi, T_cur, K_u, n_acc + 1)
                if ok_acc:
                    accepted = True
                else:
                    fail_cat = 't_jump_guard'
            else:
                fail_cat = 'ms_nonconvergence'
            all_attempts.append({'ci': int(ci), 'direction': direction, 'attempt_index': int(n_acc + n_rej + 1), 'm_before': float(m_cur), 'm_proposed': float(m_next), 'h_used': float(h), 'newton_calls': int(nc), 'fallback_used': bool(fallback_used), 'rn_try1': rn1, 'rn_final': float(rn) if rn is not None and np.isfinite(rn) else None, 't_jump_rel': float(tj_rel) if tj_rel is not None else None, 'accepted': bool(accepted), 'fail_category': 'accepted' if accepted else fail_cat, 'work_ms_total': int(work or 0)})
            if accepted:
                u_new_f = np.asarray(u_new, dtype=np.float64)
                Xn, Tn = unpack_u(u_new_f, K_u)
                u_last = u_cur.copy()
                m_last = m_cur
                u_cur = u_new_f.copy()
                m_cur = float(m_next)
                T_cur = float(Tn)
                n_acc += 1
                records.append(row_c)
                h = min(h * 1.3, h_max)
                continue
            n_rej += 1
            if fail_cat == 'ms_nonconvergence':
                n_rej_ms += 1
            else:
                n_rej_tj += 1
            if h * 0.5 < h_min:
                stop_reason = 'step_floor_reached'
                last_rej_h = float(h)
                break
            h = h * 0.5
        if stop_reason != 'step_floor_reached':
            if (target - m_cur) * sign <= 1e-12:
                stop_reason = 'target_reached'
            else:
                stop_reason = 'iteration_guard_reached'
        cov = (float(m_cur) - 1.0) / (target - 1.0)
        dir_summaries[direction] = {'target_inner_m3': float(target), 'final_reached_m3': float(m_cur), 'inner_span_coverage_frac': float(cov), 'n_outer_attempts': int(n_acc + n_rej), 'n_accepted': int(n_acc), 'n_rejected': int(n_rej), 'n_rejected_ms_nonconvergence': int(n_rej_ms), 'n_rejected_t_jump_guard': int(n_rej_tj), 'n_newton_calls': int(n_newton_calls), 'stop_reason': stop_reason, 'last_rejected_h': last_rej_h}
    out = {'ci': int(ci), 'entry': int(entry), 'm3_lo': float(m3_lo), 'm3_hi': float(m3_hi), 'lo_inner': float(lo_inner), 'hi_inner': float(hi_inner), 'K_u': int(K_u), 'anchor_mrn_ms_true': float(rn_anchor) if np.isfinite(rn_anchor) else None, 'anchor_ms_ok_true': bool(ms_ok0), 'records': [{k: v for k, v in r.items()} for r in records], 'attempts': all_attempts, 'directions': dir_summaries, 'done': True}
    tmp = op + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    os.replace(tmp, op)
    return int(ci), len(records), int(len(all_attempts))

def _mc_warmup():
    x = pp.state_from_ic(0.2, 0.4, 0.5, 0.1, 1.0)
    u, rn, ok, w = solve_periodic_ms(x, 6.0, 1.0, K=4, max_iter=1, tol=1e-08, work_budget=100)
    X = np.tile(x.reshape(1, 18), (4, 1))
    X[0, 0] = -1.0
    X[1, 0] = 1.0
    X[2, 0] = -0.8
    X[3, 0] = 0.8
    pp.certify_orbit(np.concatenate([X.reshape(-1), [6.0]]), 1.0, tol_coarse=0.002, tol_fine=0.001, margin1=2e-05, margin2=1e-06)
    _ = anchor_rn(np.concatenate([X.reshape(-1), [6.0]]), 1.0, 4)

def summarize():
    fs = sorted([f for f in os.listdir(CKPT) if f.startswith('ci_') and f.endswith('.json')], key=lambda s: int(s[3:-5]))
    objs = [json.load(open(os.path.join(CKPT, f), encoding='utf-8')) for f in fs]
    rec_rows = []
    att_rows = []
    dir_rows = []
    for o in objs:
        rec_rows.extend(o['records'])
        att_rows.extend(o['attempts'])
        for d in ('down', 'up'):
            dd = dict(o['directions'][d])
            dd['ci'] = o['ci']
            dd['direction'] = d
            dir_rows.append(dd)
    df = pd.DataFrame(rec_rows)
    adf = pd.DataFrame(att_rows)
    ddf = pd.DataFrame(dir_rows)
    df.to_parquet(os.path.join(OUT_DIR, 'adaptive_records_relogged.parquet'), index=False)
    adf.to_parquet(os.path.join(OUT_DIR, 'adaptive_attempts.parquet'), index=False)
    ddf.to_csv(os.path.join(OUT_DIR, 'adaptive_direction_summary.csv'), index=False)

    orig_raw = json.load(open(in_res('chen48_adapt_orig_ref.json'), encoding='utf-8'))
    orig_by_ci = {int(k): v for k, v in orig_raw.items()}

    ci_match = []
    max_dm3 = 0.0
    n_l_diff = 0
    for o in objs:
        ci = int(o['ci'])
        old_rec = orig_by_ci[ci]
        new_nonbase = [r for r in o['records'] if r['direction'] != 'base']
        old_nonbase = [r for r in old_rec if r['direction'] != 'base']
        ok_cnt = len(new_nonbase) == len(old_nonbase)
        if ok_cnt:
            for rn_new, ro_old in zip(new_nonbase, old_nonbase):
                dm = abs(float(rn_new['m3']) - float(ro_old['m3']))
                max_dm3 = max(max_dm3, dm)
                if dm > 1e-13:
                    ok_cnt = False
                for lc in ('L12', 'L13', 'L23'):
                    a, b = rn_new[lc], ro_old[lc]
                    if a != b:
                        n_l_diff += 1
                        ok_cnt = False
        ci_match.append({'ci': ci, 'n_new_nonbase': len(new_nonbase), 'n_old_nonbase': len(old_nonbase), 'exact_state_sequence_match': bool(ok_cnt)})

    # Recompute interval / pair summaries using exact run_04 summarize_adapt logic on the relogged records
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
            brackets = []
            for i in range(len(ls) - 1):
                if ls[i] != ls[i + 1]:
                    brackets.append({'m_lo': min(ms[i], ms[i + 1]), 'm_hi': max(ms[i], ms[i + 1]), 'span': abs(ms[i + 1] - ms[i])})
            keep = int(sum((1 for v in ls if base_L is not None and v == base_L)))
            full_lock = bool(base_L is not None and len(ls) == len(g_ok) and (len(g_ok) > 0) and (keep == len(ls)))
            has_ch = len(brackets) > 0
            if has_ch:
                n_pairs_change += 1
            pair_rows.append({'ci': int(ci), 'pair': ptag, 'base_L': base_L, 'n_ms_ok': int(len(g_ok)), 'n_resolved_pts': int(len(ls)), 'full_pair_lock': full_lock, 'has_change': has_ch, 'n_change_brackets': len(brackets), 'min_change_span': min([b['span'] for b in brackets]) if brackets else None})
        int_rows.append({'ci': int(ci), 'base_all3': base_all3, 'n_ms_ok': int(len(g_ok)), 'all_ms_ok_ok_all3': all_okall3, 'all3_lock_same': lock_same, 'n_pairs_with_change': n_pairs_change, 'm3_width': w, 'cov_down_frac': float(cov_dn), 'cov_up_frac': float(cov_up)})
    pdf = pd.DataFrame(pair_rows)
    idf = pd.DataFrame(int_rows)
    idf.to_csv(os.path.join(OUT_DIR, 'adaptive_interval_outcomes.csv'), index=False)
    pdf.to_csv(os.path.join(OUT_DIR, 'adaptive_pair_outcomes.csv'), index=False)

    wp = lambda k, n: {'k': int(k), 'n': int(n), 'p': float(k / n), 'wilson95': wilson(int(k), int(n))}
    n_outer = int(len(adf))
    n_acc_out = int(adf['accepted'].sum())
    n_rej_out = int((~adf['accepted']).sum())
    n_tj_rej = int((adf['fail_category'] == 't_jump_guard').sum())
    n_ms_rej = int((adf['fail_category'] == 'ms_nonconvergence').sum())
    sum_tj_approaches_zero = int((adf['t_jump_rel'].fillna(1.0) < 1e-6).sum())
    s = {
        'provenance': 'Full re-run of run_04 adaptive continuation with identical numerical settings, parameters, initial u vectors and deterministic continuation control; only logging and anchor defect computation added (no manuscript files or original results modified). All counts deterministic, not i.i.d. Bernoulli draws.',
        'n_intervals': int(len(objs)),
        'n_anchors': int(len(objs)),
        'n_anchor_ms_ok_true': int(sum(1 for o in objs if o['anchor_ms_ok_true'])),
        'anchor_mrn_ms_max': float(max(o['anchor_mrn_ms_true'] for o in objs if o['anchor_mrn_ms_true'] is not None)),
        'anchor_mrn_ms_median': float(np.median([o['anchor_mrn_ms_true'] for o in objs if o['anchor_mrn_ms_true'] is not None])),
        'n_outer_attempts_continuation_only': n_outer,
        'n_accepted_continuation_states': n_acc_out,
        'n_rejected_outer_attempts': n_rej_out,
        'n_rejected_ms_nonconvergence': n_ms_rej,
        'n_rejected_t_jump_guard': n_tj_rej,
        'n_fallback_second_newton_triggered': int(adf['fallback_used'].sum()),
        'n_total_newton_solve_calls': int(adf['newton_calls'].sum()),
        'outer_acceptance_fraction_descriptive': float(n_acc_out / n_outer) if n_outer else None,
        'n_total_saved_states_including_anchors': int(len(df)),
        'n_directions_total': int(len(ddf)),
        'directions_reaching_inner_target': int((ddf['stop_reason'] == 'target_reached').sum()),
        'directions_stopping_at_step_floor': int((ddf['stop_reason'] == 'step_floor_reached').sum()),
        'directions_stopping_at_iteration_guard': int((ddf['stop_reason'] == 'iteration_guard_reached').sum()),
        'intervals_reaching_both_inner_targets': int(((idf['cov_down_frac'] >= 1.0 - 1e-12) & (idf['cov_up_frac'] >= 1.0 - 1e-12)).sum()),
        'intervals_with_true_anchor_ms_ok': int((idf['n_ms_ok'] >= 1).sum()),
        'median_cov_down_frac': float(idf['cov_down_frac'].median()),
        'median_cov_up_frac': float(idf['cov_up_frac'].median()),
        'min_cov_down_frac': float(idf['cov_down_frac'].min()),
        'min_cov_up_frac': float(idf['cov_up_frac'].min()),
        'min_of_both_cov_median': float(np.minimum(idf['cov_down_frac'], idf['cov_up_frac']).median()),
        'min_of_both_cov_min': float(np.minimum(idf['cov_down_frac'], idf['cov_up_frac']).min()),
        'intervals_with_min_cov_ge_half': int((np.minimum(idf['cov_down_frac'], idf['cov_up_frac']) >= 0.5).sum()),
        'intervals_with_min_cov_ge_quarter': int((np.minimum(idf['cov_down_frac'], idf['cov_up_frac']) >= 0.25).sum()),
        'reproduction_vs_original': {
            'n_intervals_exact_nonbase_sequence_match': int(sum(1 for x in ci_match if x['exact_state_sequence_match'])),
            'all_48_intervals_match': bool(all(x['exact_state_sequence_match'] for x in ci_match)),
            'max_abs_dm3': float(max_dm3),
            'n_link_integer_differences': int(n_l_diff),
            'details': ci_match,
        },
        'interval_level_outcomes': {
            'intervals_base_all3_resolved': int(idf['base_all3'].sum()),
            'intervals_with_ge1_pair_change': wp(int((idf['n_pairs_with_change'] >= 1).sum()), len(idf)),
            'intervals_with_ge1_pair_change_among_base_all3': wp(int((idf.loc[idf['base_all3'], 'n_pairs_with_change'] >= 1).sum()), int(idf['base_all3'].sum())),
            'intervals_all3_lock_among_base_all3': wp(int(idf['all3_lock_same'].sum()), int(idf['base_all3'].sum())),
            'pair_intervals_full_lock': wp(int(pdf['full_pair_lock'].sum()), len(pdf)),
            'pair_intervals_with_change': wp(int(pdf['has_change'].sum()), len(pdf)),
            'total_change_brackets': int(pdf['n_change_brackets'].sum()),
            'min_change_span': float(pdf['min_change_span'].min()),
            'median_of_per_pair_min_change_span': float(pdf['min_change_span'].dropna().median()),
        },
    }
    with open(os.path.join(OUT_DIR, 'adaptive_full_log_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(s, f, indent=2)
    print('SUMMARY_WRITTEN', json.dumps({k: v for k, v in s.items() if k != 'reproduction_vs_original'}, indent=2), flush=True)
    print('REPRO_ALL_48_MATCH:', s['reproduction_vs_original']['all_48_intervals_match'], 'n_int_match:', s['reproduction_vs_original']['n_intervals_exact_nonbase_sequence_match'], 'max_dm3:', s['reproduction_vs_original']['max_abs_dm3'], 'Ldiff:', s['reproduction_vs_original']['n_link_integer_differences'], flush=True)

def main():
    os.makedirs(CKPT, exist_ok=True)
    tasks = []
    _tdf = pd.read_csv(TASKS_CSV).sort_values('ci')
    assert len(_tdf) == 48
    for _, oo in _tdf.iterrows():
        tasks.append((int(oo['ci']), int(oo['entry']), float(oo['m3_lo']), float(oo['m3_hi'])))
    _mc_warmup()
    t0 = time.time()
    ctx = get_context('fork')
    with ctx.Pool(4) as pool:
        for i, (ci, nrec, natt) in enumerate(pool.imap_unordered(run_interval_adapt, tasks)):
            print(f'[rev2 adapt] {i+1}/48 ci={ci} n_rec={nrec} n_outer_att={natt} elapsed={time.time()-t0:.1f}s', flush=True)
    summarize()
    print('ALL_DONE elapsed=', time.time() - t0, flush=True)

if __name__ == '__main__':
    main()
