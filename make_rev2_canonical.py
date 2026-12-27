import os
import json
import math
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from _pkg_paths import in_res, in_fin, in_rev, in_sub, out_dir
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference_data', 'results_final')
V2 = os.path.join(R, 'revision_v2')
OUT_V2 = out_dir('repro_rev2')


def v2_in(name):
    p_new = os.path.join(OUT_V2, name)
    return p_new if os.path.exists(p_new) else in_rev(name)


SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def fmt_p(p, digits=2):
    if p == 0:
        return '0'
    if 1e-4 <= p < 1.0:
        return f'{p:.4f}'.rstrip('0').rstrip('.').replace('-', '−')
    m, ex = f'{p:.{digits}e}'.split('e')
    return (m + ' × 10' + str(int(ex)).translate(SUP)).replace('-', '−')


def bh(ps):
    ps = [float(x) for x in ps]
    m = len(ps)
    idx = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for r in range(m - 1, -1, -1):
        i = idx[r]
        val = min(prev, ps[i] * m / (r + 1))
        prev = val
        q[i] = min(1.0, val)
    return q


def wilson_list(k, n):
    lo, hi = proportion_confint(int(k), int(n), alpha=0.05, method='wilson')
    return [float(lo), float(hi)]


M = json.load(open(in_fin('master_stats.json')))
sc = M['census']
adapt = json.load(open(os.path.join(V2, 'adapt_full_log_summary.json')))
st = json.load(open(v2_in('rev2_stats_checks.json')))
ex = json.load(open(v2_in('rev2_extra_tests.json')))
cr = json.load(open(os.path.join(V2, 'ci0_final_certified_crossings.json')))
aud17 = json.load(open(in_fin('ci0_corridor_minimize_audit.json')))
glk_c_raw = json.load(open(in_fin('census_glk_crosscheck.json')))['rows']
glk_0_raw = json.load(open(in_fin('ci0_glk_check.json')))['points']
rec_pq = pd.read_parquet(os.path.join(V2, 'adapt_full_log', 'adaptive_records_relogged.parquet'))
att_pq = pd.read_parquet(os.path.join(V2, 'adapt_full_log', 'adaptive_attempts.parquet'))
pa_csv = pd.read_csv(in_sub('Table_S3_phantom_audit_840.csv'))

bc_path = v2_in('branch_continuity_audit.json')
bc = json.load(open(bc_path)) if os.path.exists(bc_path) else None

assert int(len(att_pq)) == 3333 and int(att_pq['accepted'].sum()) == 2496
nc1 = att_pq[att_pq['newton_calls'] == 1]
nc2 = att_pq[att_pq['newton_calls'] == 2]
first_pass_acc = int(nc1['accepted'].sum())
fallback_acc = int(nc2['accepted'].sum())
assert first_pass_acc == 2271 and fallback_acc == 225 and len(nc2) == 1062
assert int(att_pq['accepted'].sum()) == first_pass_acc + fallback_acc
assert int(len(rec_pq)) == 2544 and bool(rec_pq['ms_ok'].all())
saved_mrn_max = float(rec_pq['mrn_ms'].max())

adapt_c = {
    'n_anchors': 48, 'n_anchor_ms_ok': 48,
    'anchor_mrn_ms_max': float(adapt['anchor_mrn_ms_max']),
    'anchor_mrn_ms_median': float(adapt['anchor_mrn_ms_median']),
    'X_attempts': 3333, 'Y_accepted': 2496, 'Z_rejected': 837,
    'saved_total': 2544, 'accept_frac': float(adapt['outer_acceptance_fraction_descriptive']),
    'fallback_newton_attempts': 1062, 'newton_calls_total': 4395,
    'first_pass_accepted': first_pass_acc, 'fallback_accepted': fallback_acc,
    'accepted_after_fallback_fail': 837,
    'saved_mrn_ms_max': saved_mrn_max,
    'saved_ok12_n': int(rec_pq['ok12'].sum()),
    'saved_ok13_n': int(rec_pq['ok13'].sum()),
    'saved_ok23_n': int(rec_pq['ok23'].sum()),
    'saved_ok_all3_n': int(rec_pq['ok_all3'].sum()),
    'dir_total': 96, 'dir_reach_target': 76, 'dir_stop_floor': 20, 'dir_stop_guard': 0,
    'iv_both_inner_targets': 34, 'iv_both_inner_targets_wilson': wilson_list(34, 48),
    'iv_cov_ge_half': 41, 'iv_cov_ge_quarter': 42,
    'repro_all_48_match': bool(adapt['reproduction_vs_original']['all_48_intervals_match']),
    'repro_max_dm3': float(adapt['reproduction_vs_original']['max_abs_dm3']),
    'repro_L_diffs': int(adapt['reproduction_vs_original']['n_link_integer_differences']),
    'fixed_grid_points': 1776, 'fixed_ms_ok': 972, 'fixed_all3': 868,
    'fixed_ms_ok_wilson': M['mass_adaptive']['stats_fixed_sensitivity']['ms_ok_points'],
    'fixed_all3_wilson': M['mass_adaptive']['stats_fixed_sensitivity']['all3_cert_points'],
    'interval_change_wilson': M['mass_adaptive']['recomputed_from_parquet']['intervals_with_ge1_pair_change'],
    'pair_change_wilson': M['mass_adaptive']['recomputed_from_parquet']['pair_intervals_total_change'],
    'iv_full_lock_wilson': M['mass_adaptive']['recomputed_from_parquet']['intervals_base_all3_locked_to_baseline'],
    'iv_partial_no_change_wilson': M['mass_adaptive']['recomputed_from_parquet']['intervals_base_all3_partial_no_change_to_baseline'],
}
assert adapt_c['iv_full_lock_wilson']['k'] == 19 and adapt_c['iv_full_lock_wilson']['n'] == 32
assert adapt_c['iv_partial_no_change_wilson']['k'] == 1 and adapt_c['iv_partial_no_change_wilson']['n'] == 32
assert adapt_c['iv_full_lock_wilson']['k'] + 12 + adapt_c['iv_partial_no_change_wilson']['k'] == 32

core_keys = [
    'nonzero_Lk12_S_vs_U', 'nonzero_Lk13_S_vs_U',
    'abs_Lk12_S_vs_U_mw', 'abs_Lk13_S_vs_U_mw',
    'abs_Lk12_vs_topo_word_len_spearman', 'abs_Lk13_vs_topo_word_len_spearman',
]
s1c = sc['S_vs_U_tests_among_certified']
s1a = sc['S_vs_U_tests_among_all3_certified']
p_core12 = [float(s1c[k]['p']) for k in core_keys] + [float(s1a[k]['p']) for k in core_keys]
q_core12 = bh(p_core12)
q_stored = [float(s1c[k]['q_BH']) for k in core_keys] + [float(s1a[k]['q_BH']) for k in core_keys]
assert max(abs(a - b) for a, b in zip(q_core12, q_stored)) < 1e-12

k4 = st['k4_stratified']
q_hurdle_m2 = bh([M['stability_hurdle']['L12_conditional_nonzero']['P_mw'], M['stability_hurdle']['L13_conditional_nonzero']['P_mw']])
q_ve_m2 = bh([k4['12']['van_Elteren_conditional_absL']['p'], k4['13']['van_Elteren_conditional_absL']['p']])

pa_csv['ok_census_b'] = pa_csv['ok_census'].astype(str).str.lower().isin(('true', '1')) if pa_csv['ok_census'].dtype == object else pa_csv['ok_census'].astype(bool)
nc_df = pa_csv[~pa_csv['ok_census_b']]
ct_df = pa_csv[pa_csv['ok_census_b']]
assert len(pa_csv) == 840 and pa_csv['orbit_id'].nunique() == 280 and len(nc_df) == 304 and len(ct_df) == 536
assert (pa_csv.groupby('orbit_id').size() == 3).all()
lp_nc_nz = int((nc_df['Lperp_val'].abs() > 0).sum())
lp_nc_def = int(nc_df['Lperp_val'].notna().sum())
lp_ct_nz = int((ct_df['Lperp_val'].abs() > 0).sum())
lp_ct_def = int(ct_df['Lperp_val'].notna().sum())
assert (lp_nc_nz, lp_nc_def, lp_ct_nz, lp_ct_def) == (235, 283, 292, 536)

ph_cl = ex['phantom_orbit_cluster_bootstrap_full']
q_ph_m3 = bh([ph_cl['d_poly3d']['p_boot'], ph_cl['d_same_time']['p_boot'], ph_cl['Lperp_nonzero_diffprop']['p_boot']])
assert max(abs(a - b) for a, b in zip(q_ph_m3, ph_cl['BH_family3_cluster_boot_q'].values())) < 1e-15

n_recomp_ok = sum(1 for r in glk_c_raw if r['ok_recomp'] and int(r['L_recomp']) == int(r['L_census']))
assert len(glk_c_raw) == 240 and n_recomp_ok == 240
n_gate1 = sum(1 for r in glk_c_raw if r['ok_recomp'] and float(r['lb_recomp']) > 0)
n_glk_c = sum(1 for r in glk_c_raw if r['glk_raw_exact'] is not None)
assert n_gate1 == 161 and n_glk_c == 89

g0_n_inst = 3 * len(glk_0_raw)
g0_n_gate = sum(int(bool(p.get('ok' + pt, False))) for p in glk_0_raw for pt in ('12', '13', '23'))
g0_n_glk = sum(1 for p in glk_0_raw for pt in ('12', '13', '23') if p.get('glk' + pt) is not None and p.get('glk_ok' + pt))
g0_maxdev = max(abs(float(p['glk' + pt]) - float(p['L' + pt])) for p in glk_0_raw for pt in ('12', '13', '23') if p.get('glk' + pt) is not None and p.get('ok' + pt))
assert (g0_n_inst, g0_n_gate, g0_n_glk) == (126, 105, 105)

c12_cert_p = json.load(open(v2_in('ci0_exact_crossings_pair12.json')))
c23_cert_p = json.load(open(v2_in('ci0_exact_crossings_pair23.json')))
for pp in ('pair12', 'pair23'):
    assert cr[pp]['conservation_exact'] is True
    assert cr[pp]['exact_crossing_count'] == 8
    assert len(cr[pp]['roots_table']) == 8

out = {
    'adapt': adapt_c,
    'bh_families': {
        'core_m12': {
            'm': 12, 'p_values': p_core12, 'q_values': q_core12,
            'prev_L12_q': q_core12[0], 'prev_L13_q': q_core12[1],
            'mw_all_L12_q': q_core12[2], 'mw_all_L13_q': q_core12[3],
            'sp_all_L12_q': q_core12[4], 'sp_all_L13_q': q_core12[5],
            'all3_prev_L12_q': q_core12[6], 'all3_prev_L13_q': q_core12[7],
            'all3_mw_L12_q': q_core12[8], 'all3_mw_L13_q': q_core12[9],
            'all3_sp_L12_q': q_core12[10], 'all3_sp_L13_q': q_core12[11],
        },
        'hurdle_m2': {'m': 2, 'q_L12': q_hurdle_m2[0], 'q_L13': q_hurdle_m2[1]},
        've_m2': {'m': 2, 'q_L12': q_ve_m2[0], 'q_L13': q_ve_m2[1], 'role': 'exploratory', 'note': 'Exploratory conditional rank family (m=2 BH applied within this exploratory pair); sensitive to m3=1 stratum, see strat[*].van_Elteren_exploratory_sensitivity'},
        'phantom_m3': {'m': 3, 'q_d_poly3d': q_ph_m3[0], 'q_d_same_time': q_ph_m3[1], 'q_Lperp': q_ph_m3[2]},
    },
    'strat': {'12': k4['12'], '13': k4['13']},
    'hurdle': {
        'L12': M['stability_hurdle']['L12_conditional_nonzero'],
        'L13': M['stability_hurdle']['L13_conditional_nonzero'],
    },
    'phantom': {
        'rows_total': 840, 'G_orbits': 280, 'rows_noncert': 304, 'rows_cert': 536,
        'lp_nc_nz': lp_nc_nz, 'lp_nc_def': lp_nc_def, 'lp_ct_nz': lp_ct_nz, 'lp_ct_def': lp_ct_def,
        'B': ph_cl['B'], 'seed': ph_cl['seed'],
        'd_poly3d': ph_cl['d_poly3d'], 'd_same_time': ph_cl['d_same_time'],
        'Lperp_diffprop': ph_cl['Lperp_nonzero_diffprop'],
        'unclustered_mw_p_dpoly': float(M['phantom']['stats_clean']['test_d_poly3d_noncert_vs_cert']['P']),
        'unclustered_mw_p_dsame': float(M['phantom']['stats_clean']['test_d_same_time_noncert_vs_cert']['P']),
    },
    'cross': {'pair12': cr['pair12'], 'pair23': cr['pair23']},
    'gauss_census': {
        'n_sampled': 240, 'n_recomp_ok_and_L_eq': n_recomp_ok, 'pass_gate1_lb_pos': n_gate1,
        'n_isotopy_glk': n_glk_c, 'n_match': int(M['gauss_census_crosscheck']['n_glk_equals_L_census']),
        'max_abs_dev': float(M['gauss_census_crosscheck']['max_abs_deviation_from_integer']),
    },
    'gauss_ci0': {
        'n_points': len(glk_0_raw), 'n_pair_instances': g0_n_inst, 'pass_analytic_gate': g0_n_gate,
        'n_glk_match': g0_n_glk, 'max_abs_dev': float(g0_maxdev),
    },
    'o2_env': ex['o2_1_0_envelope_check'],
    'audit17': aud17['combined_17_corridor_interior_points'],
    'audit17_detail': {'pair23': aud17['pair23_corridor'], 'pair12': aud17['pair12_corridor'], 'method': aud17['method']},
    'branch_continuity': ({k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in bc.items() if isinstance(v, dict)} if bc else None),
    'L12_abs_p95': float(np.percentile(pd.read_parquet(in_res('census_full.parquet')).loc[lambda d: d['ok12'].fillna(False), 'L12'].abs().astype(float), 95)),
    'L12_signed_p95': float(np.percentile(pd.read_parquet(in_res('census_full.parquet')).loc[lambda d: d['ok12'].fillna(False), 'L12'].astype(float), 95)),
    'L12_signed_median': float(np.median(pd.read_parquet(in_res('census_full.parquet')).loc[lambda d: d['ok12'].fillna(False), 'L12'].astype(float))),
}
assert abs(out['L12_abs_p95'] - 18.0) < 1e-9 and abs(out['L12_signed_p95'] - 9.0) < 1e-9

fp_out = os.path.join(OUT_V2, 'revision_canonical_numbers.json')
with open(fp_out, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, allow_nan=False)
print('WROTE canonical numbers:', fp_out, 'bytes:', os.path.getsize(fp_out))
print('BH non-overlapping q summary:', json.dumps({k: v for k, v in out['bh_families'].items() if k != 'core_m12'}, indent=1))
print('adapt saved_mrn_max:', saved_mrn_max, 'L12 percentiles:', out['L12_abs_p95'], out['L12_signed_p95'])
if out['branch_continuity']:
    print('branch continuity summary:', json.dumps(out['branch_continuity'], indent=1))
