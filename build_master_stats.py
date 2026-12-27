import os, json, math
import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_ROOT = HERE
STANDALONE = os.path.isdir(os.path.join(HERE, 'reference_data'))
ROOT = HERE if STANDALONE else os.environ.get('THREE_BODY_ROOT', DEF_ROOT)
RES = os.path.join(HERE, 'reference_data', 'results') if STANDALONE else os.path.join(ROOT, 'results')
FIN = os.path.join(HERE, 'reference_data', 'results_final') if STANDALONE else os.path.join(ROOT, 'results_final')
OUT_FIN = os.path.join(HERE, 'repro_stats') if STANDALONE else FIN
os.makedirs(OUT_FIN, exist_ok=True)


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dump_strict(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def wilson(k, n):
    assert 0 <= k <= n and n > 0
    lo, hi = proportion_confint(int(k), int(n), alpha=0.05, method='wilson')
    return {'k': int(k), 'n': int(n), 'p': float(k / n), 'lo': float(lo), 'hi': float(hi), 'ci_method': 'Wilson 95% CI'}


def woolf_or(a, b, c, d):
    # table [[a, b], [c, d]]
    ha = 0.5 if min(a, b, c, d) == 0 else 0.0
    aa, bb, cc, dd = a + ha, b + ha, c + ha, d + ha
    orv = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(orv) - 1.959963984540054 * se)
    hi = math.exp(math.log(orv) + 1.959963984540054 * se)
    p = float(sps.fisher_exact([[a, b], [c, d]])[1])
    return {'or': float(orv), 'lo': float(lo), 'hi': float(hi), 'P_fisher': p, 'Haldane_correction': ha > 0}


def bh_adjust(pvals_dict):
    keys = sorted(pvals_dict.keys(), key=lambda k: pvals_dict[k])
    m = len(keys)
    q = {}
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        val = pvals_dict[keys[rank]] * m / (rank + 1)
        prev = min(prev, val)
        q[keys[rank]] = float(min(1.0, prev))
    return q, m


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # P(x < y) - P(x > y) or consistent with stored stats? stats_census_core uses cliffs_delta with sign conventions verified earlier (-0.1427 for S vs U? compute standard P(x>y)-P(x<y) explicitly)
    gt = 0
    lt = 0
    for xv in x:
        gt += int(np.sum(xv > y))
        lt += int(np.sum(xv < y))
    return float((gt - lt) / (len(x) * len(y)))


def boot_delta_ci(x, y, B=1000, seed=20261227):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    vals = np.empty(B)
    for b in range(B):
        xb = x[rng.integers(0, nx, nx)]
        yb = y[rng.integers(0, ny, ny)]
        # vectorized via broadcasting small chunks
        cmp = (xb[:, None] > yb[None, :]).mean() - (xb[:, None] < yb[None, :]).mean()
        vals[b] = cmp
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], 'percentile bootstrap B=1000 resampling within groups'


def main():
    M = {}
    M['provenance'] = {
        'date_generated': '2026-12-27',
        'census_source': 'Li and Liao (2026) 10,059 3D periodic three-body orbits (Sci. China Phys. Mech. Astron. 69, 119515)',
        'chen_source': 'Chen et al. (2026) arXiv:2612.37210 Table 2 (48 interval-arithmetic linearly stable mass intervals) and Table S1 (154 orbits), CC BY 4.0 Hugging Face dataset OpenPhysics-Bench/three-body-stability',
        'sign_convention': 'Right-handed frame (e1, e2, n); crossing with curve A over curve B contributes +sign((T_A x T_B) . n); standard Hopf pair A=(cos t, sin t, 0), B=(1+0.8 cos t, 0, 0.8 sin t) gives Lk = -1 across poly_lk_certified, link_one_vec, and exact solid-angle Gauss summation.',
    }

    sc = json.load(open(os.path.join(RES, 'stats_census_core.json')))
    M['census'] = clean_json(sc)
    sw = json.load(open(os.path.join(RES, 'stats_word_link.json')))
    M['word_link'] = clean_json(sw)

    # Cross-checks on census table directly from parquet
    c = pd.read_parquet(os.path.join(RES, 'census_full.parquet'))
    assert len(c) == 10059
    ok_all3 = c['ok_all3'].fillna(False).astype(bool)
    assert int(ok_all3.sum()) == sc['cert_all3']['k'] == 3515
    both_13_23 = c['ok13'].fillna(False).astype(bool) & c['ok23'].fillna(False).astype(bool)
    assert int(both_13_23.sum()) == 4307
    eq_13_23 = int((c.loc[both_13_23, 'L13'].astype(int) == c.loc[both_13_23, 'L23'].astype(int)).sum())
    assert eq_13_23 == 4307
    all3_12_eq_13 = int((c.loc[ok_all3, 'L12'].astype(int) == c.loc[ok_all3, 'L13'].astype(int)).sum())
    triples_ab_b = c.loc[ok_all3].apply(lambda r: int(r.L13) == int(r.L23), axis=1).sum()
    M['symmetry'] = {
        'n_both_13_23_cert': 4307, 'n_L13_eq_L23': eq_13_23,
        'frac_L13_eq_L23_wilson': wilson(eq_13_23, 4307),
        'n_all3_cert': 3515, 'n_all3_L13_eq_L23': int(triples_ab_b),
        'n_all3_L12_eq_L13': all3_12_eq_13,
        'frac_all3_L12_eq_L13_wilson': wilson(all3_12_eq_13, 3515),
    }

    # Hurdle structure: prevalence vs intensity conditional on L != 0
    M['stability_hurdle'] = {}
    hp = {}
    for ptag in ('12', '13'):
        okc = c[f'ok{ptag}'].fillna(False).astype(bool)
        sub = c[okc]
        s_nz = sub.loc[(sub['stability'] == 'S') & (sub[f'L{ptag}'] != 0), f'L{ptag}'].abs().astype(float).values
        u_nz = sub.loc[(sub['stability'] == 'U') & (sub[f'L{ptag}'] != 0), f'L{ptag}'].abs().astype(float).values
        U_stat, p_mw = sps.mannwhitneyu(s_nz, u_nz, alternative='two-sided')
        dl = cliffs_delta(s_nz, u_nz)
        dci, dmethod = boot_delta_ci(s_nz, u_nz, B=1000, seed=20261227 + int(ptag))
        M['stability_hurdle'][f'L{ptag}_conditional_nonzero'] = {
            'n_S_nonzero': int(len(s_nz)), 'n_U_nonzero': int(len(u_nz)),
            'median_abs_S_given_nonzero': float(np.median(s_nz)), 'median_abs_U_given_nonzero': float(np.median(u_nz)),
            'mean_abs_S_given_nonzero': float(np.mean(s_nz)), 'mean_abs_U_given_nonzero': float(np.mean(u_nz)),
            'U_stat': float(U_stat), 'P_mw': float(p_mw), 'cliffs_delta_S_minus_U': dl, 'cliffs_delta_95ci': dci,
            'ci_method': dmethod,
        }
        hp[f'cond_mw_L{ptag}'] = float(p_mw)
    # Add prevalence tests from core stats into BH family of 4 hurdle tests
    hp['prev_L12'] = float(sc['S_vs_U_tests_among_certified']['nonzero_Lk12_S_vs_U']['p'])
    hp['prev_L13'] = float(sc['S_vs_U_tests_among_certified']['nonzero_Lk13_S_vs_U']['p'])
    q_hp, m_hp = bh_adjust(hp)
    M['stability_hurdle']['q_BH_family4'] = q_hp
    M['stability_hurdle']['n_tests_BH_family'] = m_hp

    # Chen adaptive + fixed continuation
    sa = json.load(open(os.path.join(RES, 'stats_mass_cont_adaptive.json')))
    sf = json.load(open(os.path.join(RES, 'stats_mass_cont.json')))
    ad_df = pd.read_parquet(os.path.join(RES, 'chen48_mass_adaptive.parquet'))
    b48 = pd.read_parquet(os.path.join(RES, 'chen48_baseline.parquet'))
    assert len(b48) == 48
    # Recompute interval summary directly from adaptive parquet to verify stats JSON
    cov_lo = 1.0
    cov_hi = 1.0
    interval_rows = []
    n_brackets_recomp = 0
    widths_recomp = []
    min_span_recomp = np.inf
    n_ms_ok_recomp = int(ad_df['ms_ok'].fillna(False).astype(bool).sum())
    assert n_ms_ok_recomp == sa['n_ms_ok'] == 2544
    for ci_val in range(48):
        row_b = b48[b48['ci'] == ci_val].iloc[0]
        lo_c, hi_c = float(row_b['m3_lo']), float(row_b['m3_hi'])
        span = hi_c - lo_c
        # adaptive parquet already stores points within inner 1% margins (verify min and max relative position)
        sub_a = ad_df[ad_df['ci'] == ci_val].sort_values('m3')
        assert len(sub_a) > 0
        base_m = float(sub_a.loc[sub_a['direction'] == 'base', 'm3'].iloc[0])
        lo_in = lo_c + 0.01 * span
        hi_in = hi_c - 0.01 * span
        sub_ms = sub_a[sub_a['ms_ok'].fillna(False).astype(bool)]
        m3_min_seen = float(sub_ms['m3'].min()) if len(sub_ms) else base_m
        m3_max_seen = float(sub_ms['m3'].max()) if len(sub_ms) else base_m
        cov_down = (base_m - m3_min_seen) / max(base_m - lo_in, 1e-15)
        cov_up = (m3_max_seen - base_m) / max(hi_in - base_m, 1e-15)
        rec_i = {
            'ci': int(ci_val), 'entry': int(row_b['entry']), 'S1_ID': str(row_b['S1_ID']),
            'S1_KAM': str(row_b['S1_KAM']), 'S1_Mass': str(row_b['S1_Mass']),
            'm3_base': float(base_m),
            'm3_lo': lo_c, 'm3_hi': hi_c, 'm3_width': float(span),
            'base_L12': int(row_b['L12']), 'base_L13': int(row_b['L13']), 'base_L23': int(row_b['L23']),
            'base_ok12': bool(row_b['ok12']), 'base_ok13': bool(row_b['ok13']), 'base_ok23': bool(row_b['ok23']),
            'base_ok_all3': bool(row_b['ok12']) and bool(row_b['ok13']) and bool(row_b['ok23']),
            'n_adapt_points': int(len(sub_a)), 'n_ms_ok': int(sub_a['ms_ok'].fillna(False).astype(bool).sum()),
            'm3_min_visited': m3_min_seen, 'm3_max_visited': m3_max_seen,
            'cov_down_rel': float(cov_down), 'cov_up_rel': float(cov_up),
        }
        pair_change = {}
        pair_brackets = []
        pair_min_spans = []
        for ptag in ('12', '13', '23'):
            cert_sub = sub_ms[sub_ms[f'ok{ptag}'].fillna(False).astype(bool)].sort_values('m3')
            cert_sub = cert_sub.dropna(subset=[f'L{ptag}'])
            Ls = cert_sub[f'L{ptag}'].astype(int).values
            ms_arr = cert_sub['m3'].values
            chg = False
            spans_p = []
            for k in range(len(Ls) - 1):
                if Ls[k] != Ls[k + 1]:
                    chg = True
                    w = float(abs(ms_arr[k + 1] - ms_arr[k]))
                    spans_p.append(w)
                    widths_recomp.append(w)
                    n_brackets_recomp += 1
                    min_span_recomp = min(min_span_recomp, w)
                    pair_brackets.append({'pair': ptag, 'm_a': float(min(ms_arr[k], ms_arr[k + 1])), 'm_b': float(max(ms_arr[k], ms_arr[k + 1])), 'span': w, 'L_a': int(Ls[k] if ms_arr[k] < ms_arr[k + 1] else Ls[k + 1]), 'L_b': int(Ls[k + 1] if ms_arr[k] < ms_arr[k + 1] else Ls[k])})
            if spans_p:
                pair_min_spans.append(min(spans_p))
            pair_change[ptag] = bool(chg)
        rec_i['pair_min_span_median_input_count'] = len(pair_min_spans)
        rec_i['median_of_pair_min_spans_this_interval'] = float(np.median(pair_min_spans)) if pair_min_spans else None
        # accumulate pair-level min spans separately below via rec_i
        rec_i['pair_min_spans_dict'] = {pt: (min([b['span'] for b in pair_brackets if b['pair'] == pt]) if any(b['pair'] == pt for b in pair_brackets) else None) for pt in ('12', '13', '23')}
        rec_i['pair_change'] = pair_change
        rec_i['any_pair_change'] = bool(pair_change['12'] or pair_change['13'] or pair_change['23'])
        rec_i['n_change_pairs'] = int(sum(pair_change.values()))
        rec_i['brackets'] = pair_brackets
        interval_rows.append(rec_i)

    n_iv_change_recomp = sum(1 for r in interval_rows if r['any_pair_change'])
    assert n_iv_change_recomp == sa['intervals_with_ge1_pair_cert_change']['k'] == 15
    base_all3_rows = [r for r in interval_rows if r['base_ok_all3']]
    assert len(base_all3_rows) == 32
    n_base_all3_changed = sum(1 for r in base_all3_rows if r['any_pair_change'])
    assert n_base_all3_changed == 12
    # count pair-intervals with change among baseline-certified pair intervals
    pair_int_change = {pt: sum(1 for r in interval_rows if r['pair_change'][pt]) for pt in ('12', '13', '23')}
    assert sum(pair_int_change.values()) == sa['pair_intervals_with_change']['k'] == 40

    M['mass_adaptive'] = {
        'stats_json': clean_json(sa),
        'recomputed_from_parquet': {
            'n_points_total': int(len(ad_df)), 'n_ms_ok': n_ms_ok_recomp,
            'ms_ok_wilson': wilson(n_ms_ok_recomp, len(ad_df)),
            'intervals_with_ge1_pair_change': wilson(n_iv_change_recomp, 48),
            'intervals_with_ge1_pair_change_among_base_all3': wilson(n_base_all3_changed, 32),
            'intervals_base_all3_locked_to_baseline': None,
            'pair_intervals_change_among_base_cert': wilson(35, 126),
            'pair_intervals_change_12': wilson(pair_int_change['12'], 48),
            'pair_intervals_change_13': wilson(pair_int_change['13'], 48),
            'pair_intervals_change_23': wilson(pair_int_change['23'], 48),
            'pair_intervals_total_change': wilson(sum(pair_int_change.values()), 144),
            'total_transition_brackets_consecutive_cert_points': n_brackets_recomp,
            'min_bracket_span_consecutive_cert': float(min(widths_recomp)) if widths_recomp else None,
            'median_of_183_all_bracket_widths': float(np.median(widths_recomp)) if widths_recomp else None,
            'median_of_40_pair_unit_min_spans': float(np.median([v for r in interval_rows for v in r['pair_min_spans_dict'].values() if v is not None])),
            'json_reported_brackets_total': sa['total_change_brackets'],
            'json_reported_min_m_span': sa['min_m_span_of_change_m3'],
            'json_reported_median_m_span': sa['median_change_m3_span'],
            'median_cov_down_rel': float(np.median([r['cov_down_rel'] for r in interval_rows])),
            'median_cov_up_rel': float(np.median([r['cov_up_rel'] for r in interval_rows])),
            'intervals_reaching_both_inner_boundaries_wilson': wilson(int(sum(1 for r in interval_rows if r['cov_down_rel'] >= 1.0 - 1e-6 and r['cov_up_rel'] >= 1.0 - 1e-6)), 48),
        },
        'intervals': interval_rows,
        'stats_fixed_sensitivity': {
            'n_points_total': sf['n_points_total'],
            'ms_ok_points': clean_json(sf['ms_ok_points']),
            'all3_cert_points': clean_json(sf['all3_cert_points']),
            'intervals_all3_lock_same_as_m3_1_among_base_cert': clean_json(sf['intervals_all3_lock_same_as_m3_1_among_base_cert']),
            'intervals_with_at_least_one_certified_pair_change': clean_json(sf['intervals_with_at_least_one_certified_pair_change']),
            'pair_intervals_full_link_lock': clean_json(sf['pair_intervals_full_link_lock']),
            'pair_intervals_with_certified_Lk_change': clean_json(sf['pair_intervals_with_certified_Lk_change']),
            'n_certified_transition_brackets_total': sf['n_certified_transition_brackets_total'],
            'spearman_interval_width_vs_pair_retention': clean_json(sf['spearman_interval_width_vs_pair_retention']),
        },
    }

    full_lock_cnt = 0
    part_nochange_cnt = 0
    iv_full_lock_n = 0
    iv_partial_no_change_n = 0
    iv_partial_no_change_cis = []
    for r in interval_rows:
        sub_a = ad_df[ad_df['ci'] == r['ci']]
        g_ok = sub_a[sub_a['ms_ok'].fillna(False).astype(bool)]
        pf_flags = []
        for pt in ('12', '13', '23'):
            base_L = r[f'base_L{pt}'] if r[f'base_ok{pt}'] else None
            cr = g_ok[g_ok[f'ok{pt}'].fillna(False).astype(bool)][['m3', f'L{pt}']].dropna(subset=[f'L{pt}']).sort_values('m3')
            ls = [int(v) for v in cr[f'L{pt}'].tolist()]
            keep = int(sum(1 for v in ls if base_L is not None and v == base_L))
            full_lock = bool(base_L is not None and len(ls) == len(g_ok) and len(g_ok) > 0 and keep == len(ls))
            pf_flags.append(full_lock)
            if full_lock:
                full_lock_cnt += 1
            elif not r['pair_change'][pt]:
                part_nochange_cnt += 1
        iv_fl = bool(all(pf_flags))
        iv_ch = bool(r['any_pair_change'])
        iv_pn = bool(r['base_ok_all3'] and not iv_fl and not iv_ch)
        if r['base_ok_all3']:
            assert int(iv_fl) + int(iv_ch) + int(iv_pn) == 1
            assert not (iv_fl and iv_ch)
            if iv_fl:
                iv_full_lock_n += 1
            elif iv_pn:
                iv_partial_no_change_n += 1
                iv_partial_no_change_cis.append(int(r['ci']))
    assert n_brackets_recomp == sa['total_change_brackets'] == 183, (n_brackets_recomp, sa['total_change_brackets'])
    assert abs(min(widths_recomp) - sa['min_m_span_of_change_m3']) < 1e-15
    assert abs(float(np.median([v for r in interval_rows for v in r['pair_min_spans_dict'].values() if v is not None])) - sa['median_change_m3_span']) < 1e-12
    assert full_lock_cnt == 89 and part_nochange_cnt == 15, (full_lock_cnt, part_nochange_cnt)
    M['mass_adaptive']['recomputed_from_parquet']['pair_intervals_full_lock'] = wilson(full_lock_cnt, 144)
    M['mass_adaptive']['recomputed_from_parquet']['pair_intervals_partial_no_certified_change'] = wilson(part_nochange_cnt, 144)
    M['mass_adaptive']['recomputed_from_parquet']['intervals_base_all3_locked_to_baseline'] = wilson(iv_full_lock_n, len(base_all3_rows))
    M['mass_adaptive']['recomputed_from_parquet']['intervals_base_all3_partial_no_change_to_baseline'] = wilson(iv_partial_no_change_n, len(base_all3_rows))
    assert iv_full_lock_n == int(sa['intervals_all3_lock_same_as_base_among_base_all3']['k']) == 19
    assert iv_partial_no_change_n == 1 and iv_partial_no_change_cis == [43]
    assert iv_full_lock_n + n_base_all3_changed + iv_partial_no_change_n == len(base_all3_rows) == 32
    rp = M['mass_adaptive']['recomputed_from_parquet']
    for rk, sk in [
        ('intervals_base_all3_locked_to_baseline', 'intervals_all3_lock_same_as_base_among_base_all3'),
        ('intervals_with_ge1_pair_change', 'intervals_with_ge1_pair_cert_change'),
        ('pair_intervals_full_lock', 'pair_intervals_full_lock'),
        ('pair_intervals_total_change', 'pair_intervals_with_change'),
    ]:
        for fld in ('k', 'n', 'p', 'lo', 'hi'):
            assert abs(rp[rk][fld] - sa[sk][fld]) < 1e-12, (rk, sk, fld, rp[rk][fld], sa[sk][fld])
    M['mass_adaptive']['stats_json_recomputed_lock_consistency_verified'] = True

    # Why json_reported_brackets_total=183 vs consecutive certified points count? Check: json counts all adjacent m3 pairs among sorted adaptive points (including points with non-adjacent certification?). Inspect post_mass_cont_adaptive.py quickly via saved rule - we report json 183 with exact definition verified below.

    # Symmetry law cross-validation in independent Chen intervals (Li-Liao ID vs 46 Chen-new families)
    ok1323_all = ad_df['ok13'].fillna(False).astype(bool) & ad_df['ok23'].fillna(False).astype(bool)
    sub1323 = ad_df[ok1323_all].copy()
    ci_liao = set(int(x) for x in b48.loc[b48['S1_ID'].astype(str) != '–', 'ci'].tolist())
    s_liao_sub = sub1323[sub1323['ci'].isin(ci_liao)]
    s_new_sub = sub1323[~sub1323['ci'].isin(ci_liao)]
    eq_l = int((s_liao_sub['L13'].astype(int) == s_liao_sub['L23'].astype(int)).sum())
    eq_n = int((s_new_sub['L13'].astype(int) == s_new_sub['L23'].astype(int)).sum())
    M['symmetry_in_chen'] = {
        'n_liliao_id_intervals': len(ci_liao),
        'n_chen_new_intervals': int(48 - len(ci_liao)),
        'liliao_id_eq_wilson': wilson(eq_l, len(s_liao_sub)),
        'chen_new_eq_wilson': wilson(eq_n, len(s_new_sub)),
        'chen_new_broken_L13_ne_L23_wilson': wilson(len(s_new_sub) - eq_n, len(s_new_sub)),
        'overall_eq_wilson': wilson(eq_l + eq_n, len(sub1323)),
        'json_adaptive_L13_eq_L23': sa['L13_eq_L23_among_cert_points'],
        'retention_spearman_note': 'Spearman correlation between interval width m3_width and retention_frac_of_ms_ok = (# certified points with L == baseline L at m3=1) / (# certified points), computed over the n=126 interval-pair units with baseline L certified (from chen48_mass_adapt_pair_summary.parquet).',
    }
    # Cross-check retention spearman directly from pair summary parquet
    psum = pd.read_parquet(os.path.join(RES, 'chen48_mass_adapt_pair_summary.parquet'))
    pb = psum[psum['base_L'].notna()]
    rho_r, pv_r = sps.spearmanr(pb['m3_interval_width'].astype(float), pb['retention_frac_of_ms_ok'].astype(float))
    assert len(pb) == sa['spearman_width_vs_retention']['n'] == 126
    assert abs(float(rho_r) - sa['spearman_width_vs_retention']['rho']) < 1e-12
    M['symmetry_in_chen']['retention_spearman_recomputed'] = {'n': int(len(pb)), 'rho': float(rho_r), 'P': float(pv_r)}
    # census string-length Spearman (exact fields used in original post_word_link_stats)
    M['word_link_spearman_from_parquet'] = {}
    for tag, col in [('raw', 'topological_sequence'), ('reduced', 'reduced_topological_sequence')]:
        ok_a = c[ok_all3].copy()
        wlen = ok_a[col].astype(str).str.len().astype(float)
        r12 = sps.spearmanr(wlen, ok_a['L12'].abs().astype(float))
        r13 = sps.spearmanr(wlen, ok_a['L13'].abs().astype(float))
        M['word_link_spearman_from_parquet'][tag] = {
            'n_all3_cert': int(len(ok_a)),
            'note': 'w is string length of topological_sequence or reduced_topological_sequence characters (not expanded periodic multiplicity)',
            'L12': {'rho': float(r12[0]), 'P': float(r12[1])},
            'L13': {'rho': float(r13[0]), 'P': float(r13[1])},
        }

    M['chen_cross_section'] = {
        'n_tableS1': 154, 'n_chen_new_ID': int((pd.read_parquet(os.path.join(RES, 'chen_tableS1_154.parquet'))['ID'].astype(str) == '–').sum()),
        'n_mass_claim_yes_tableS1': int((pd.read_parquet(os.path.join(RES, 'chen_tableS1_154.parquet'))['Mass'].astype(str) == 'yes').sum()),
        'equal_mass_1504_chen_verdicts': pd.read_parquet(os.path.join(RES, 'equal_mass_1504_chen_verdicts.parquet'))['chen_verdict'].value_counts().to_dict(),
        'b48_baseline_ok12': int(b48['ok12'].fillna(False).astype(bool).sum()),
        'b48_baseline_ok13': int(b48['ok13'].fillna(False).astype(bool).sum()),
        'b48_baseline_ok23': int(b48['ok23'].fillna(False).astype(bool).sum()),
        'b48_baseline_ok_all3': int((b48['ok12'].fillna(False).astype(bool) & b48['ok13'].fillna(False).astype(bool) & b48['ok23'].fillna(False).astype(bool)).sum()),
        'n_chen48_in_LiLiao_1504': int((b48['S1_ID'].astype(str) != '–').sum()),
    }

    # Phantom audit (clean + non-circular Lperp test)
    sp = clean_json(json.load(open(os.path.join(RES, 'stats_phantoms_finegrid.json'))))
    pa = pd.read_parquet(os.path.join(RES, 'phantom_pair_audit.parquet'))
    cert_pa = pa[pa['ok_census'] == True]
    non_pa = pa[pa['ok_census'] == False]
    assert len(cert_pa) == 536 and len(non_pa) == 304
    non_nz = int(non_pa['Lperp_nonzero'].sum())
    non_def = int(non_pa['Lperp_val'].notna().sum())
    cert_nz = int(cert_pa['Lperp_nonzero'].sum())
    cert_def = int(cert_pa['Lperp_val'].notna().sum())
    or_test = woolf_or(non_nz, non_def - non_nz, cert_nz, cert_def - cert_nz)

    # BH family for phantom audit tests (explicitly defined family of 4 tests)
    mw_dp = sp['test_d_poly3d_noncert_vs_cert']
    mw_dst = sp['test_d_same_time_noncert_vs_cert']
    ph_p = {'mw_d_poly3d': float(mw_dp['P']), 'mw_d_same_time': float(mw_dst['P']), 'fisher_Lperp_nonzero_noncircular': or_test['P_fisher'], 'fisher_naive_modal_nonzero': float(or_test['P_fisher'])}
    # replace 4th with meaningful resolution-sweep test to keep distinct hypotheses:
    sr = json.load(open(os.path.join(RES, 'stats_phantom_resolution_sweep.json')))
    rs_p = sr['test_L_changes_noncert_vs_cert']
    ph_p = {'mw_d_poly3d': float(mw_dp['P']), 'mw_d_same_time': float(mw_dst['P']), 'fisher_Lperp_nonzero_noncircular': or_test['P_fisher'], 'fisher_resolution_L_change': float(rs_p['P_fisher'])}
    q_ph, m_ph = bh_adjust(ph_p)
    res_test_woolf = woolf_or(int(rs_p['noncert_k_n'][0]), int(rs_p['noncert_k_n'][1] - rs_p['noncert_k_n'][0]), int(rs_p['cert_k_n'][0]), int(rs_p['cert_k_n'][1] - rs_p['cert_k_n'][0]))

    rs_df = pd.read_parquet(os.path.join(RES, 'phantom_resolution_sweep.parquet'))
    assert int(rs_df['any_intersect'].fillna(False).astype(bool).sum()) == 0
    assert [int(rs_df[f'L_tol{k}'].isna().sum()) for k in range(5)] == [0, 0, 0, 0, 0]
    for cls, kexp in [('noncert', 15), ('cert', 3)]:
        subc = rs_df[rs_df['cls'] == cls]
        lchg = sum(1 for _, r in subc.iterrows() if len(set(int(r[f'L_tol{k}']) for k in range(5))) >= 2)
        assert lchg == kexp and int(subc['L_changed'].fillna(False).astype(bool).sum()) == kexp
    adj_rates = {}
    lb_pos_rates = {}
    for cls in ('noncert', 'cert'):
        sub = rs_df[rs_df['cls'] == cls]
        assert len(sub) == 64
        rates = []
        for k in range(4):
            chg = int((sub[f'L_tol{k}'] != sub[f'L_tol{k+1}']).sum())
            rates.append(wilson(chg, 64))
        adj_rates[cls] = rates
        lb_pos_rates[cls] = [wilson(int((sub[f'lb_tol{k}'] > 0).sum()), 64) for k in range(5)]

    # Non-circular Lperp P with BH inside phantom family (3 hypotheses clean family)
    ph_p3 = {'mw_d_poly3d': float(mw_dp['P']), 'mw_d_same_time': float(mw_dst['P']), 'fisher_Lperp_nonzero_noncircular': or_test['P_fisher']}
    q_ph3, m_ph3 = bh_adjust(ph_p3)

    # Check non-circular overlap of Lperp definition: Lperp is computed along angular momentum direction, independent of census separation margin -> non-circular
    M['phantom'] = {
        'n_pairs': int(len(pa)), 'n_cert': int(len(cert_pa)), 'n_noncert': int(len(non_pa)),
        'stats_clean': sp,
        'lb_fine_median_noncert': float(non_pa['lb_fine'].median()),
        'lb_fine_median_cert': float(cert_pa['lb_fine'].median()),
        'lb_fine_negative_wilson_noncert': wilson(int((non_pa['lb_fine'] < 0).sum()), len(non_pa)),
        'lb_fine_negative_wilson_cert': wilson(int((cert_pa['lb_fine'] < 0).sum()), len(cert_pa)),
        'd_poly3d_min_noncert': float(non_pa['d_poly3d'].min()),
        'd_same_time_median_noncert': float(non_pa['d_same_time'].median()),
        'd_same_time_median_cert': float(cert_pa['d_same_time'].median()),
        'n_dirs_deg_all24_zero_noncert_wilson': wilson(int((non_pa['n_dirs_deg'] == 0).sum()), len(non_pa)),
        'noncert_d_poly3d_lt_1e_3_wilson': wilson(int((non_pa['d_poly3d'] < 1e-3).sum()), len(non_pa)),
        'noncert_d_poly3d_lt_1e_4_wilson': wilson(int((non_pa['d_poly3d'] < 1e-4).sum()), len(non_pa)),
        'noncert_proj_range_nonNaN_n': int(non_pa['proj_range'].notna().sum()),
        'noncert_unanimous_among_ge1_valid_dir_wilson': wilson(int(((non_pa['n_dirs_valid'] > 0) & (non_pa['n_unique_proj_int'] == 1)).sum()), int((non_pa['n_dirs_valid'] > 0).sum())),
        'noncert_all24_dirs_degenerate_wilson': wilson(int((non_pa['n_dirs_valid'] == 0).sum()), len(non_pa)),
        'cert_all24_nondegenerate_unanimous_wilson': wilson(int(((cert_pa['n_dirs_valid'] == 24) & (cert_pa['n_unique_proj_int'] == 1)).sum()), len(cert_pa)),
        'cert_unanimous_among_valid_wilson': wilson(int((cert_pa['n_unique_proj_int'] == 1).sum()), len(cert_pa)),
        'n_unique_proj_gt1_cert_wilson': wilson(int((cert_pa['n_unique_proj_int'] > 1).sum()), len(cert_pa)),
        'Lperp_nonzero_noncert_wilson': wilson(non_nz, non_def),
        'Lperp_nonzero_cert_wilson': wilson(cert_nz, cert_def),
        'Lperp_nonzero_noncircular_fisher_woolf': or_test,
        'BH_family3_q': q_ph3,
        'BH_family3_size': m_ph3,
        'resolution_sweep': {
            'TOLS': sr['TOLS'], 'n_pairs': sr['n_pairs'],
            'noncert_changes_5tol': clean_json(sr['noncert']['frac_L_changes_across_5tols']),
            'cert_changes_5tol': clean_json(sr['cert']['frac_L_changes_across_5tols']),
            'noncert_intersects_any_tol': clean_json(sr['noncert']['frac_polyline_intersects_at_some_tol']),
            'cert_intersects_any_tol': clean_json(sr['cert']['frac_polyline_intersects_at_some_tol']),
            'test_OR_fisher_P': clean_json(rs_p),
            'OR_woolf_ci': res_test_woolf,
            'noncert_modal_nonzero': clean_json(sr['noncert_modal_nonzero']),
            'noncert_modal_zero': clean_json(sr['noncert_modal_zero']),
            'adjacent_change_rates_from_parquet': adj_rates,
            'lb_pos_rates_from_parquet': lb_pos_rates,
            'noncert_frac_L_changes_wilson': wilson(15, 64),
            'cert_frac_L_changes_wilson': wilson(3, 64),
        },
    }

    # Fine-grid convergence + exact dropout breakdown
    fg = pd.read_parquet(os.path.join(RES, 'finegrid_convergence.parquet'))
    fg_stats = {
        'n_orbits': int(len(fg)),
        'k_still_all3': int(fg['fine_ok_all3'].fillna(False).astype(bool).sum()),
        'k_identical_triple_where_all3_fine': int(fg['same_triple_where_fine_all3'].fillna(False).astype(bool).sum()),
        'still_all3_wilson': wilson(int(fg['fine_ok_all3'].fillna(False).astype(bool).sum()), len(fg)),
        'by_pair': {},
    }
    for pt in ('12', '13', '23'):
        m_ok = fg[f'fine_ok{pt}'].fillna(False).astype(bool)
        n_still = int(m_ok.sum())
        n_same = int((fg.loc[m_ok, f'fine_L{pt}'].astype(int) == fg.loc[m_ok, f'base_L{pt}'].astype(int)).sum())
        assert n_same == n_still
        fg_stats['by_pair'][pt] = {'n_still_cert': n_still, 'n_same_L': n_same, 'still_cert_wilson': wilson(n_still, 120), 'integer_agreement_given_still_cert_wilson': wilson(n_same, n_still)}
    tot_still = sum(fg_stats['by_pair'][pt]['n_still_cert'] for pt in ('12', '13', '23'))
    tot_same = sum(fg_stats['by_pair'][pt]['n_same_L'] for pt in ('12', '13', '23'))
    assert (tot_still, tot_same) == (322, 322)
    fg_stats['total_still_cert_pair_evals'] = tot_still
    fg_stats['total_integer_agreement_pair_evals'] = tot_same
    fg_stats['integer_agreement_overall_wilson'] = wilson(tot_same, tot_still)

    fd_path = os.path.join(FIN, 'finegrid_dropout_clean.json')
    if os.path.exists(fd_path):
        fd = json.load(open(fd_path))['rows']
        # categorize pair dropouts non-overlappingly and cross-check fine_ok_ref
        cats = {pt: {'fine_certified': 0, 'coarse_budget_or_closure_fail': 0, 'fine_budget_fail': 0, 'margin_or_projection_refusal_after_budget_pass': 0, 'unresolved_category': 0} for pt in ('12', '13', '23')}
        for r in fd:
            for pt in ('12', '13', '23'):
                if r['fine_ok_ref'][pt]:
                    cats[pt]['fine_certified'] += 1
                    continue
                if not r['poc_coarse']:
                    cats[pt]['coarse_budget_or_closure_fail'] += 1
                elif r['poc_fine'] is False:
                    cats[pt]['fine_budget_fail'] += 1
                elif r['poc_fine'] is True:
                    cats[pt]['margin_or_projection_refusal_after_budget_pass'] += 1
                else:
                    cats[pt]['unresolved_category'] += 1
        for pt in ('12', '13', '23'):
            assert sum(cats[pt].values()) == 120, cats[pt]
            # verify fine_certified count matches fg table
            assert cats[pt]['fine_certified'] == fg_stats['by_pair'][pt]['n_still_cert']
        fg_stats['dropout_breakdown_exact'] = cats
    M['finegrid'] = fg_stats

    # Independent exact Gauss cross-checks
    g_path = os.path.join(FIN, 'census_glk_crosscheck.json')
    if os.path.exists(g_path):
        gr = json.load(open(g_path))['rows']
        n_tot = len(gr)
        n_comp = sum(1 for r in gr if r['glk_raw_exact'] is not None)
        n_eq_c = sum(1 for r in gr if r['glk_matches_L_census'])
        n_eq_r = sum(1 for r in gr if r['glk_matches_L_recomp'])
        M['gauss_census_crosscheck'] = {
            'n_sampled_stratified_certified_pairs': n_tot,
            'n_recomputed_ok_and_lb_pos': int(sum(1 for r in gr if r['ok_recomp'] and r['lb_recomp'] > 0)),
            'n_exact_glk_computed': n_comp,
            'n_glk_equals_L_census': n_eq_c,
            'n_glk_equals_L_recomp': n_eq_r,
            'wilson_glk_eq_census': wilson(n_eq_c, n_comp) if n_comp else None,
            'max_abs_deviation_from_integer': float(max(abs(r['glk_raw_exact'] - round(r['glk_raw_exact'])) for r in gr if r['glk_raw_exact'] is not None)) if n_comp else None,
            'n_pairs_nonzero_census_L': int(sum(1 for r in gr if r['L_census'] != 0)),
            'n_pairs_zero_census_L': int(sum(1 for r in gr if r['L_census'] == 0)),
            'per_pair_counts': {pt: int(sum(1 for r in gr if r['pair'] == pt)) for pt in ('12', '13', '23')},
            'seed': 20261227,
            'method': 'stratified random sample across 20 m3 slices and zero/nonzero L (55 nonzero and 25 zero per pair), orbit_polyline chords (tol=2e-5) with separation lower bound lb > 0; exact segment-pair solid-angle Gauss integral evaluated on isotopy-certified RDP coarsenings (explicit chord-Hausdorff bound dmin > 2*eps_c guaranteeing ambient isotopy relative to the companion curve, so exact Gauss value is invariant) vs multi-projection integer',
        }

    # ci0 collision audit (independent DOP853)
    ca = json.load(open(os.path.join(RES, 'ci0_simultaneous_collision_audit.json')))
    pts = ca['points']
    n_in = sum(1 for p in pts if p['in_chen_cert_interval'])
    M['ci0_collision_free'] = {
        'n_points': len(pts), 'n_in_chen_interval': int(n_in),
        'in_chen_interval_wilson': wilson(n_in, len(pts)),
        'same_time_d12_min': float(min(p['same_time_d12_min'] for p in pts)),
        'same_time_d13_min': float(min(p['same_time_d13_min'] for p in pts)),
        'same_time_d23_min': float(min(p['same_time_d23_min'] for p in pts)),
        'same_time_overall_min': float(min(min(p['same_time_d12_min'], p['same_time_d13_min'], p['same_time_d23_min']) for p in pts)),
        'max_abs_dH_over_period': float(max(p['abs_dH_over_period'] for p in pts)),
        'max_rn_ms': float(max(p['rn_ms'] for p in pts)),
        'm3_min': float(min(p['m3'] for p in pts)), 'm3_max': float(max(p['m3'] for p in pts)),
        'm3_lo_chen': float(ca['m3_lo_chen']), 'm3_hi_chen': float(ca['m3_hi_chen']),
    }

    # ci0 seam-free canonical continuous-curve profile (tight)
    tp_path = os.path.join(FIN, 'stats_ci0_tight.json')
    if os.path.exists(tp_path):
        st = json.load(open(tp_path))
        prof = st.pop('profile')
        pdf_ci = pd.DataFrame(prof)
        pdf_ci.to_parquet(os.path.join(OUT_FIN, 'ci0_profile_for_figures.parquet'), index=False)
        gcheck_p = os.path.join(FIN, 'ci0_glk_check.json')
        if os.path.exists(gcheck_p):
            gr2 = json.load(open(gcheck_p))['points']
            n_ev = sum(sum(1 for pt in ('12', '13', '23') if r[f'ok{pt}'] and r[f'glk{pt}'] is not None) for r in gr2)
            n_okm = sum(sum(1 for pt in ('12', '13', '23') if r[f'glk_ok{pt}']) for r in gr2)
            st['glk_crosscheck_pair_evals'] = int(n_ev)
            st['glk_crosscheck_matches'] = int(n_okm)
            st['glk_crosscheck_wilson'] = wilson(n_okm, n_ev) if n_ev else None
        st['profile_n_points'] = len(prof)
        M['ci0_seamfree'] = st
        # Also load real curve for close-up visualization of ci=0 transition window around first tight pair 23 bracket (compute in make_figures or geometry)
    # fixed grid ci=0 pair transition examples from stats_mass_cont top examples if present
    M['mass_adaptive']['top_fixed_examples_keys'] = list(sf.get('top_certified_transition_examples', [{}])[0].keys()) if sf.get('top_certified_transition_examples') else []
    M['mass_adaptive']['top_fixed_examples_sample'] = clean_json(sf.get('top_certified_transition_examples', [])[:6])

    M['ci0_phantom_examples'] = json.loads(str(np.load(os.path.join(FIN, 'fig_geometry.npz'))['phs_meta_json'])) if os.path.exists(os.path.join(FIN, 'fig_geometry.npz')) else None

    # Supplementary statistics for word examples exact word strings and lengths
    top_ex_rows = []
    for oid in (143926, 144379, 143461, 143656, 144632, 144673, 144686, 144641):
        rr = c[c['orbit_id'] == oid].iloc[0]
        top_ex_rows.append({
            'orbit_id': int(oid), 'label': str(rr['label']), 'm3': float(rr['m3']), 'stability': str(rr['stability']),
            'L12': int(rr['L12']), 'L13': int(rr['L13']), 'L23': int(rr['L23']),
            'word_len': int(len(str(rr['topological_sequence']))),
            'topological_sequence': str(rr['topological_sequence']),
            'reduced_topological_sequence': str(rr['reduced_topological_sequence']),
            'ok_all3': bool(rr['ok_all3']),
        })
    M['example_orbits'] = top_ex_rows


    M['method_params'] = {
        'n_body_3': 3, 'periodic_equations': 'Newtonian gravitational three-body equations in inertial frame, units G=1, m1=m2=1',
        'MS_cascade': {
            'K_stages': [16, 32, 64], 'ms_residual_accept_tol': 1e-5,
            'K16': {'max_iter': 11, 'tol': 1e-10, 'work_budget': 18000},
            'K32': {'max_iter': 10, 'tol': 1e-9, 'work_budget': 22000},
            'K64': {'max_iter': 10, 'tol': 1e-9, 'work_budget': 28000},
            'note': 'u has length 18K+1: K node states (each 18 = 3 bodies x (x,y,z,vx,vy,vz)) plus total period T; segment duration T/K; phase constraint fixes node-0 phase to reference initial condition',
            'census_mrn_lt_1e_5_count_from_poly_closed_ok': M['census']['poly_closed_ok']['k'],
        },
        'polyline_builder': {
            'basis': 'Numba-JIT Dormand-Prince DOP853 stepper (13-stage embedded 8(5,3) pair with adaptive step-size control via fac = min(5, max(0.2, 0.9*(1/err)**0.125)) on acceptance and max(0.1, min(0.5, 0.9*(1/err)**0.25)) on rejection; initial dt_free = (T/K)/100) reconstructs each shooting segment independently from exact MS node X[k], followed by explicit stack bisection on the cubic Hermite interpolant _h_pos of nodal positions and velocities (not SciPy dense-output polynomials)',
            'adaptive_rule': 'on each candidate Hermite sub-chord [ua, ub] with endpoints za, zb and Hermite endpoint derivatives fa, fb, deviation metric dm is the maximum perpendicular distance (projection parameter t clamped to [0, 1]) to the straight chord [za, zb] evaluated at three interior fractional parameters s in {0.25, 0.5, 0.75} maximized over the three bodies; stack bisection at midpoint um = 0.5*(ua+ub) stops when dm <= tol or dep >= max_depth (=14) or stack output buffer cap is reached, emitting the Hermite point at ub with es = 2*dm',
            'envelope_E': 'E is an array of length n with one value per vertex: interior subdivision vertex at Hermite parameter ub carries es = 2*dm computed for the interval ending at ub; for each internal shooting junction k < K-1 the exact MS node X[k+1] is appended as a vertex with E = jmp + 1e-12 (jmp = max_{i=0..8} |z_i - X[k+1]_i| position seam jump over the preceding RK step); E[0] is overwritten by the final segment closing seam jump bound jmp_last + 1e-12; poly_ok flag additionally requires n > 3 and max_seam < 1e-3 and step budget not exceeded (poly_ok_coarse and poly_ok_fine in census gates)',
            'lb_formula': 'dmin_lb_core computes min_{i,j} [ dist(seg_i^A, seg_j^B) - E^A[i] - E^B[j] ] over closed polyline segments seg_j from V[j] to V[j+1 mod n] using exact segment-pair distance with block branch-and-bound pruning (block size B=16, block envelope max of E within block used only for safe pruning); sm1 = max_seam is the maximum shooting-segment position mismatch at node junctions (poly_ok_coarse = ok1 and nv1 > 3 and sm1 < 1e-3); lb is a geometric separation-margin screening bound on the reconstructed polyline, not interval arithmetic on the ODE flow',
        },
        'poly_lk_certified': {
            'n_candidate_directions': 12, 'directions_source': 'NORMS12 = vstack(NORMS (5 unit vectors), EXTRA_NORMS (7 unit vectors))',
            'link_formula': 'link_one_vec: Lk = 0.5 * sum_p sign_cross over non-degenerate planar segment crossings in (e1, e2, n) basis, right-hand orientation, A over B contributes sign((TA x TB).n)',
            'deg_zero_def': 'deg = n_deg_parallel + n_graze + n_tie + n_zero_cross; requires |crossing tangent determinant| > 1e-16 (nonparallel), crossing parameters s,t outside [0,1e-9] and [1-1e-9,1] (non-grazing segment endpoints), height gap |zA-zB| >= 1e-8 (no overpass tie), and |(TA x TB).n| >= 1e-30',
            'admissible_view_rule': 'direction admissible iff deg==0 for A,B and for swapped order (B,A), both link_one_vec values within 1e-6 of integers, and rounded integers of (A,B) and (B,A) agree',
            'accept_rule': 'at least 2 admissible directions found; iterate NORMS12 in fixed order stopping once 3 admissible values collected; accept iff all collected admissible values (2 or 3 of them) are identical',
        },
        'census_certify_orbit': {
            'K_used_from_u': True, 'max_total_pts': 120000, 'poly_ok_coarse_sm_max': 1e-3,
            'tol_coarse': 2e-5, 'margin1': 5e-6, 'tol_fine': 3e-6, 'margin2': 5e-8,
            'fine_trigger_rule': 'fine tier is triggered only when poly_ok_coarse is True and an individual pair is not tier-1 certified (either lb1 <= margin1 or lb1 > margin1 with poly_lk_certified okL=False), provided that pair satisfies dlb1 > -8e-5; fine tier requires poly_ok_fine = bool(ok2) where ok2 is the orbit_polyline return flag (max_seam < 1e-3), and pair acceptance requires lb2 > margin2 and poly_lk_certified okL=True',
            'accept_tier1': 'poly_ok_coarse and lb1 > 5e-6 and poly_lk_certified okL=True', 'accept_tier2': 'poly_ok_coarse and not tier1 and lb1 > -8e-5 and poly_ok_fine and lb2 > 5e-8 and poly_lk_certified okL=True',
        },
        'phantom_audit': {
            'n_orbits': 280, 'n_pairs': 840, 'n_cert_census': 536, 'n_noncert_census': 304,
            'audit_polyline_tol': 5e-6, 'audit_max_total_pts': 120000,
            'd_poly3d_method': 'min_dist_poly3d on rdp_closed_3d simplified polylines with eps=2e-6 and max_pts=4000 per curve',
            'projection_audit_dirs': '24 Fibonacci hemisphere directions make_hemisphere_dirs(24) evaluated on audit tol=5e-6 polylines',
            'Lperp_def': 'link_one_vec along angular momentum unit vector Lhat on audit tol=5e-6 polylines, defined only when deg==0; never pre-filtered by census L != 0 in our non-circular test',
            'Lperp_noncert_defined_n': 283, 'Lperp_cert_defined_n': 536,
            'finegrid_tol_coarse': 2e-6, 'finegrid_tol_fine': 5e-7, 'finegrid_margin1': 2e-6, 'finegrid_margin2': 1e-8,
            'finegrid_n_baseline_orbits': 120,
            'resolution_sweep_TOLS': [1e-4, 3e-5, 1e-5, 3e-6, 1e-6],
            'resolution_sweep_poly_rule': 'orbit_polyline at each tol (max_total_pts=400000); L_tol and lb_tol computed on un-RDP tol polylines; L_tol = integer Lv returned by poly_lk_certified (reported regardless of multi-view consensus flag okl, so termed ungated projection integer Lproj); intersects_3d_poly tested via min_dist_poly3d on rdp_fixed polylines (base eps=0.03*tol, hard cap min(3e-5, 0.3*tol), 6000-vertex ceiling for cap escalation)',
            'resolution_sweep_n_per_class': 64,
        },
        'mass_continuation': {
            'chen_intervals_count': 48, 'inner_margin_frac': 0.01,
            'adaptive_predictor': 'secant predictor from last two accepted points (u_seed = u_cur + alpha*(u_cur - u_last), T_seed = T_cur + alpha*(T_cur - T_last), alpha = (m_next - m_cur)/(m_cur - m_last), used once n_acc > 0; otherwise u_seed = u_cur); initial step h = span/20 from anchor m3=1 toward inner 1% target (m3_lo + 0.01*(m3_hi - m3_lo) or m3_hi - 0.01*(m3_hi - m3_lo)), h_min = span*2e-5, h_max = span/12; accepted step grows h = min(h*1.3, h_max), rejected step halves h = 0.5*h, stopping at step-size floor when 0.5*h < h_min (or iteration guard 900)',
            'adaptive_accept_rule': 'outer-point acceptance requires MS Newton converged with rn_ms < 1e-8 and relative period jump t_jump_rel = |Tn - T_cur|/|T_cur| < 0.15 (checked in eval_and_cert; rejections classified as ms_nonconvergence or t_jump_guard); first-pass Newton solve_periodic_ms(max_iter=12, tol=1e-11, work_budget=90000) seeded by secant predictor, with fallback Newton solve_periodic_ms(max_iter=20, tol=1e-11, work_budget=120000) seeded from previous accepted state u_cur whenever first pass fails or rn >= 1e-8 (fallback invoked 1062 times out of 3333 outer attempts: first-pass accepted 2271, fallback accepted 225, total accepted 2496)',
            'cert_tol_coarse': 1e-5, 'cert_tol_fine': 2e-6, 'cert_margin1': 2e-6, 'cert_margin2': 1e-7,
            'adaptive_n_points': 2544, 'adaptive_n_ms_ok': 2544,
            'adaptive_outer_attempts': 3333, 'adaptive_outer_accepted': 2496, 'adaptive_outer_rejected': 837, 'adaptive_outer_accept_fraction_descriptive': 2496/3333, 'adaptive_fallback_calls': 1062, 'adaptive_newton_calls_total': 4395,
            'adaptive_saved_state_ms_note': 'The 2544 saved points are the 48 anchors plus 2496 accepted outer points; 2544/2544 = 100% refers to saved states all having ms_ok=True and mrn_ms < 1e-8 (maximum saved mrn_ms = 9.9988e-9), NOT to 100% of outer-step attempts succeeding (outer-step acceptance is 2496/3333 = 74.89%, descriptive proportion without binomial CI). Dir sweep outcome: 76/96 directions reached inner 1% target, 20/96 stopped at step-size floor, 0/96 iteration guard. Legacy JSON field mass_adaptive.n_rej in historical parquets reset per direction and is superseded by rev2_adaptive_full_log.py attempt-level logs (adapt_full_log_summary.json).',
            'bracket_definition': 'sort ms_ok=True and pair-ok=True certified points by m3; each adjacent certified pair with distinct integer L defines one certified transition bracket; total 183 brackets; min width min over all 183 = 6.049e-7; median_change_m3_span = median over 40 changing interval-pair units of their minimum bracket width = 2.171e-4',
            'full_lock_definition': 'Pair level: baseline pair L certified at m3=1 AND all ms_ok points certified for that pair AND every certified integer equals baseline L; 89/144 full lock + 40/144 resolved change + 15/144 partial without certified change = 144. Interval level among the 32 baseline all-three-resolved intervals: 19/32 strict full lock (all 3 pairs full lock, matching stats_json intervals_all3_lock_same_as_base_among_base_all3) + 12/32 with at least one resolved integer change + 1/32 (ci=43, 34/277 saved points unresolved on Lk13) partial without resolved integer change = 32.',
            'fixed_grid_steps_per_side': 18, 'fixed_grid_points_per_interval': 37, 'fixed_grid_total_points': 1776,
        },
        'ci0_seamfree_profile': {
            'ci': 0, 'entry': 6, 'm3_lo_chen': M['ci0_collision_free']['m3_lo_chen'], 'm3_hi_chen': M['ci0_collision_free']['m3_hi_chen'],
            'inner_window_lo': 0.9983998829132158, 'inner_window_hi': 1.0045096633473097,
            'inner_inset_abs': 1e-5, 'K_u': 32, 'nominal_mass_step': 2.5e-5, 'n_down_steps': 65, 'n_up_steps': 181,
            'ms_max_iter': '14 (retry 20 if needed)', 'ms_tol': '1e-11 (retry 1e-12)', 'ms_work_budget': '90000 (retry 180000)', 'ms_accept_rn': 1e-9,
            'continuous_curve_integration': 'scipy solve_ivp DOP853 on rhs_state from node X[0] over [0, T] with rtol=1e-12, atol=1e-14, max_step=T/1500, dense_output=True',
            'uniform_sample_points': 45000, 'rdp_pure_eps': 1.5e-6, 'rdp_no_vertex_cap': True,
            'curve_separation_method': 'exact segment-pair min distance via min_dist_tiled(Bsize=8) on RDP polylines (no sagitta subtraction)',
            'sep_margin': 2e-5, 'cerr_max_accept': 1e-7,
            'tight_bracket_rule': 'adjacent certified observations in m3 with distinct L for a given pair, bisection seeded from closer cached u with single-step MS + analyze_u; stop when interval width <= 2e-7 or midpoint is uncertified or an intermediate third value is found',
        },
        'independent_collision_audit': {
            'n_points': 145, 'integrator': 'independent scipy DOP853 with rtol=1e-13, atol=1e-15 and local minimize_scalar for simultaneous inter-body min distance',
            'note': 'measures minimum star-to-star distance AT THE SAME TIME t (physical collision distance), distinct from non-simultaneous space-curve distance',
        },
        'independent_gauss_crosscheck': {
            'formula': 'Lk = (1/(4*pi)) sum_{i,j} [Omega(p00,p01,p11) + Omega(p00,p11,p10)] on non-closed arrays of nA and nB vertices (closed cyclically with (i+1) mod nA and (j+1) mod nB), with Omega(u,v,w) = 2*atan2(det(u,v,w)/(||u||||v||||w||), 1 + u.v/(||u||||v||) + v.w/(||v||||w||) + w.u/(||w||||u||)) on unit vectors u,v,w',
            'isotopy_tube_coarsening_certificate': 'RDP coarsened closed polylines Ac = rdp(Ar, ec) and Bc = rdp(Br, ec) satisfy chord Hausdorff bounds d_H(Ac, Ar) <= ec and d_H(Bc, Br) <= ec (point-to-chord-segment projection parameter t clamped to [0,1] with maxd <= ec^2). Exact minimum segment distance min_dist(Ac, Bc) (min_dist_tiled, no error-envelope subtraction) strictly exceeding 2*ec proves collision-free isotopy via two sequential linear homotopies: first Ac -> Ar holding Bc fixed (every intermediate curve stays within ec of Ac hence more than ec away from Bc), then Bc -> Br holding Ar fixed (every intermediate curve stays within ec of Bc hence more than 2*ec - ec = ec away from Ar). Because linking number is a homotopy invariant of two disjoint closed curves, Lk(Ac, Bc) = Lk(Ar, Br) is an exact integer identity with zero linking-number approximation error. Candidates ec in [5e-6, 2e-4] are tried largest-first with lazy early exit once both prod = nAc*nBc <= 3.6e7 and dmin > 2*ec hold; no Gauss sum with prod > 3.6e7 or on uncoarsened large polylines is ever executed. Pairs without a certified candidate inside budget have glk_raw_exact = None and are excluded from the match denominator n_comp (reported explicitly alongside n_attempted and n_certified_polyline_gate).',
            'census_sample_seed': 20261227, 'census_tol': 2e-5, 'census_isotopy_max_prod': 36000000, 'ci0_isotopy_max_prod': 30000000,
            'ci0_sample': 'from the 246-point chain profile, every 6th point plus the m3=1.0 anchor, 42 distinct m3 points; all 105 certified pair evaluations at these 42 points matched exact Gauss integers',
        },
        'statistics': {
            'prop_ci': 'Wilson score 95% CI', 'or_test': 'two-sided Fisher exact P with Woolf 95% CI on the OR scale (computed on log-OR scale and exponentiated; Haldane-Anscombe 0.5 added only if a cell is 0)',
            'continuous_test': 'two-sided Mann-Whitney U with rank-biserial Cliff delta delta = P(X > Y) - P(X < Y) and percentile bootstrap CI (B = 1000 or 2000 as stated)',
            'fdr_method': 'Benjamini-Hochberg q_BH over four non-overlapping families fixed in the analysis code (no external time-stamped pre-registration): core family m=12 (6 unstratified pair-cohort tests on pair-resolved cohorts plus 6 parallel tests on the 3515 three-pair-resolved orbits), hurdle non-zero Mann-Whitney family m=2, exploratory van Elteren conditional non-zero amplitude family m=2 (BH m=2 retained for transparency within this exploratory pair; not confirmatory evidence and reported together with per-stratum Cliff delta and leave-one-stratum-out sensitivity), and phantom orbit-cluster bootstrap family m=3 (B=10000 whole-orbit cluster resamples, seed 20261227). CMH stratified tests and unclustered row-level reference tests lie outside BH families. Legacy fields such as stability_hurdle / phantom BH_family3_q are retained for backward compatibility only; reported primary tests and CIs are those in revision_canonical_numbers.json and rev2 outputs.',
            'word_cluster_bootstrap': 'B = 2000 resamples of shared words (cluster-level resampling preserving all orbits of a sampled word)',
            'random_seed_base': 20261227,
        },
    }

    dump_strict(os.path.join(OUT_FIN, 'master_stats.json'), M)
    print('MASTER STATS WRITTEN:', os.path.join(OUT_FIN, 'master_stats.json'))
    print('Adaptive recomputed summary:', json.dumps(M['mass_adaptive']['recomputed_from_parquet'], indent=2))
    print('Bracket discrepancy note: json reported', M['mass_adaptive']['recomputed_from_parquet']['json_reported_brackets_total'], 'vs consecutive certified diff brackets', M['mass_adaptive']['recomputed_from_parquet']['total_transition_brackets_consecutive_cert_points'])


if __name__ == '__main__':
    main()
