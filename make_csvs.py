import os
import json
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from _pkg_paths import in_res, in_fin, out_dir
OUT = out_dir('repro_csvs')
os.makedirs(OUT, exist_ok=True)
M = json.load(open(in_fin('master_stats.json'), encoding='utf-8'))


def save_clean(df, fname):
    for c in df.columns:
        s = df[c]
        if s.dtype == object:
            df[c] = s.where(~s.isna(), '')
    path = os.path.join(OUT, fname)
    df.to_csv(path, index=False, encoding='utf-8-sig', na_rep='')
    txt = open(path, encoding='utf-8-sig').read()
    for bad in ('-999999', '−999999', 'nan', 'NaN', 'None', 'inf', 'Infinity'):
        assert bad not in txt, f'{fname} contains {bad}'
    chk = pd.read_csv(path, keep_default_na=False, encoding='utf-8-sig')
    assert len(chk) == len(df), fname
    return path


iv = M['mass_adaptive']['intervals']
assert len(iv) == 48
mp_lo = float(M['method_params']['mass_continuation']['inner_margin_frac'])
base48 = pd.read_parquet(in_res('chen48_baseline.parquet'))
rows1 = []
for r in iv:
    b = base48[base48['ci'] == int(r['ci'])].iloc[0]
    lo_full, hi_full = float(b['m3_lo']), float(b['m3_hi'])
    span_full = hi_full - lo_full
    inner_lo, inner_hi = lo_full + mp_lo * span_full, hi_full - mp_lo * span_full
    ok12, ok13, ok23 = bool(r['base_ok12']), bool(r['base_ok13']), bool(r['base_ok23'])
    s1id = str(r['S1_ID'])
    rows1.append({
        'ci': int(r['ci']),
        'entry_tableS1_chen': int(r['entry']),
        'liliao_family_id_in_chen_table': '' if s1id in ('–', '-', '') else s1id,
        'has_liliao_id': bool(s1id not in ('–', '-', '')),
        'm3_base': float(r['m3_base']),
        'm3_lo_chen_full_table2': lo_full,
        'm3_hi_chen_full_table2': hi_full,
        'm3_width_chen_full': span_full,
        'm3_lo_inner_1pct_window': inner_lo,
        'm3_hi_inner_1pct_window': inner_hi,
        'base_ok12': ok12, 'base_ok13': ok13, 'base_ok23': ok23, 'base_ok_all3': ok12 and ok13 and ok23,
        'base_L12': str(int(r['base_L12'])) if ok12 else '',
        'base_L13': str(int(r['base_L13'])) if ok13 else '',
        'base_L23': str(int(r['base_L23'])) if ok23 else '',
        'n_adaptive_points': int(r['n_adapt_points']),
        'n_ms_ok_points': int(r['n_ms_ok']),
        'm3_min_visited': float(r['m3_min_visited']),
        'm3_max_visited': float(r['m3_max_visited']),
        'cov_down_rel_to_inner_window': float(r['cov_down_rel']),
        'cov_up_rel_to_inner_window': float(r['cov_up_rel']),
        'pair12_certified_integer_changed': bool(r['pair_change']['12']),
        'pair13_certified_integer_changed': bool(r['pair_change']['13']),
        'pair23_certified_integer_changed': bool(r['pair_change']['23']),
        'any_pair_certified_integer_changed': bool(r['any_pair_change']),
        'n_change_pairs': int(r['n_change_pairs']),
        'median_of_pair_min_bracket_spans_m3': '' if r['median_of_pair_min_spans_this_interval'] is None else float(r['median_of_pair_min_spans_this_interval']),
    })
assert abs(rows1[0]['m3_lo_chen_full_table2'] - 0.9983898829132158) < 1e-14
assert abs(rows1[0]['m3_hi_chen_full_table2'] - 1.0045196633473097) < 1e-14
assert abs(rows1[0]['m3_lo_inner_1pct_window'] - 0.9984511807175568) < 1e-14
both_reach = [r for r in iv if r['cov_down_rel'] >= 1.0 - 1e-6 and r['cov_up_rel'] >= 1.0 - 1e-6]
not_both = [r for r in iv if not (r['cov_down_rel'] >= 1.0 - 1e-6 and r['cov_up_rel'] >= 1.0 - 1e-6)]
assert len(both_reach) == 34 and len(not_both) == 14
cat_target_opposite = [r for r in not_both if (r['m3_lo'] + 0.01*r['m3_width']) >= r['m3_base'] or (r['m3_hi'] - 0.01*r['m3_width']) <= r['m3_base']]
rem = [r for r in not_both if r not in cat_target_opposite]
cat_pos_fail_both = [r for r in rem if r['cov_down_rel'] < 1.0 - 1e-6 and r['cov_up_rel'] < 1.0 - 1e-6]
rem2 = [r for r in rem if r not in cat_pos_fail_both]
cat_pos_fail_down = [r for r in rem2 if r['cov_down_rel'] < 1.0 - 1e-6]
cat_pos_fail_up = [r for r in rem2 if r['cov_up_rel'] < 1.0 - 1e-6]
assert len(cat_target_opposite) + len(cat_pos_fail_both) + len(cat_pos_fail_down) + len(cat_pos_fail_up) == 14
json.dump({
    'both_inner_reached_k_n': [34, 48],
    'cov_down_ge1_k_n': [sum(1 for r in iv if r['cov_down_rel'] >= 1.0 - 1e-6), 48],
    'cov_up_ge1_k_n': [sum(1 for r in iv if r['cov_up_rel'] >= 1.0 - 1e-6), 48],
    'not_both_14_exclusive_breakdown': {
        'inner_target_opposite_side_of_baseline': len(cat_target_opposite),
        'positive_inner_sides_stopped_short_on_both_sides': len(cat_pos_fail_both),
        'positive_inner_side_stopped_short_down_only': len(cat_pos_fail_down),
        'positive_inner_side_stopped_short_up_only': len(cat_pos_fail_up),
    },
}, open(os.path.join(OUT, 'interval_coverage_exact.json'), 'w'), indent=2)
assert sum(1 for r in rows1 if r['any_pair_certified_integer_changed']) == 15
assert sum(1 for r in rows1 if r['has_liliao_id']) == 2
save_clean(pd.DataFrame(rows1), 'Table_S1_chen48_intervals.csv')

pr = pd.read_parquet(in_fin('ci0_profile_for_figures.parquet')).copy()
for c in ('ok12', 'ok13', 'ok23', 'ms_ok'):
    pr[c] = pr[c].fillna(False).astype(bool)
pr = pr.sort_values('m3').reset_index(drop=True)
assert len(pr) == 247 and int(pr['ms_ok'].sum()) == 247
rows2 = []
for _, r in pr.iterrows():
    o12, o13, o23 = bool(r['ok12']), bool(r['ok13']), bool(r['ok23'])
    rows2.append({
        'm3': float(r['m3']), 'period_T': float(r['T']), 'ms_ok': bool(r['ms_ok']),
        'ok12': o12, 'L12': str(int(r['L12'])) if o12 else '',
        'ok13': o13, 'L13': str(int(r['L13'])) if o13 else '',
        'ok23': o23, 'L23': str(int(r['L23'])) if o23 else '',
        'dpoly12': float(r['dpoly12']), 'dpoly13': float(r['dpoly13']), 'dpoly23': float(r['dpoly23']),
        'dsim12': float(r['dsim12']), 'dsim13': float(r['dsim13']), 'dsim23': float(r['dsim23']),
    })
save_clean(pd.DataFrame(rows2), 'Table_S2_ci0_chain_profile.csv')
all3p = pr[pr['ok12'] & pr['ok13'] & pr['ok23']]
assert len(all3p) == 201 and sorted(all3p['L13'].unique().tolist()) == [-28]

pa = pd.read_parquet(in_res('phantom_pair_audit.parquet')).copy()
pa['ok_census'] = pa['ok_census'].fillna(False).astype(bool)
assert len(pa) == 840 and int(pa['ok_census'].sum()) == 536
cols3 = ['orbit_id', 'label', 'm3', 'stability', 'pair', 'ok_census', 'L_census', 'lb_fine', 'd_poly3d', 'd_same_time',
         'n_dirs_valid', 'n_dirs_deg', 'n_unique_proj_int', 'modal_proj_val', 'modal_frac',
         'proj_min', 'proj_max', 'proj_range', 'n_unique_exceeds_one', 'Lperp_val', 'Lperp_nonzero']
sub3 = pa[cols3].copy()
mask_nc = sub3['n_dirs_valid'] == 0
for c in ('proj_min', 'proj_max', 'proj_range'):
    sub3.loc[mask_nc, c] = np.nan
sub3.loc[~sub3['ok_census'], 'L_census'] = np.nan
sub3['modal_eq_L_census_when_both_defined'] = [
    (float(r['modal_proj_val']) == float(r['L_census'])) if (int(r['n_dirs_valid']) > 0 and bool(r['ok_census']) and pd.notna(r['modal_proj_val']) and pd.notna(r['L_census'])) else ''
    for _, r in pa.iterrows()
]
for c in ('L_census', 'Lperp_val', 'proj_min', 'proj_max', 'modal_proj_val'):
    sub3[c] = sub3[c].apply(lambda v: '' if pd.isna(v) else str(int(round(float(v)))))
sub3['proj_range'] = sub3['proj_range'].apply(lambda v: '' if pd.isna(v) else str(float(v)))
save_clean(sub3, 'Table_S3_phantom_audit_840.csv')
assert int((sub3['ok_census'].astype(str) == 'False').sum()) == 304

C = pd.read_parquet(in_res('census_full.parquet')).copy()
for c in ('ok12', 'ok13', 'ok23', 'ok_curve', 'poly_ok_coarse'):
    C[c] = C[c].fillna(False).astype(bool)
bm = {float(d['m3']): d for d in M['census']['by_m3']}
rows4 = []
for m3v, g in C.groupby('m3'):
    m3f = float(m3v)
    n = len(g)
    n_s = int((g['stability'] == 'S').sum())
    n_u = int((g['stability'] == 'U').sum())
    k12, k13, k23 = int(g['ok12'].sum()), int(g['ok13'].sum()), int(g['ok23'].sum())
    ka = int((g['ok12'] & g['ok13'] & g['ok23']).sum())
    d = bm[m3f]
    assert int(d['n']) == n and int(d['n_S']) == n_s and int(d['cert_all3_k']) == ka
    assert int(d['cert12_k']) == k12 and int(d['cert13_k']) == k13
    p13nz = float(d['nonzero_Lk13_given_cert13'])
    assert abs(p13nz - (float((g.loc[g['ok13'], 'L13'] != 0).mean()) if k13 > 0 else 0.0)) < 1e-12

    def wci(k, nn):
        if nn == 0:
            return ('', '', '')
        lo, hi = proportion_confint(int(k), int(nn), method='wilson')
        return (float(k / nn), float(lo), float(hi))

    p12r = wci(k12, n)
    p13r = wci(k13, n)
    par = wci(ka, n)
    g13 = g.loc[g['ok13']]
    knz13 = int((g13['L13'] != 0).sum())
    wnz13 = wci(knz13, k13)
    g12 = g.loc[g['ok12']]
    knz12 = int((g12['L12'] != 0).sum())
    rows4.append({
        'm3': round(m3f, 4), 'n_total_slice': n, 'n_S': n_s, 'n_U': n_u,
        'n_poly_ok_mrn_lt_1e5': int(g['poly_ok_coarse'].sum()),
        'cert12_k': k12, 'cert12_frac': p12r[0], 'cert12_wilson_lo': p12r[1], 'cert12_wilson_hi': p12r[2],
        'cert13_k': k13, 'cert13_frac': p13r[0], 'cert13_wilson_lo': p13r[1], 'cert13_wilson_hi': p13r[2],
        'cert23_k': k23, 'cert_all3_k': ka, 'cert_all3_frac': par[0], 'cert_all3_wilson_lo': par[1], 'cert_all3_wilson_hi': par[2],
        'nonzero_Lk12_given_cert12_k': knz12, 'nonzero_Lk12_given_cert12_frac': (knz12 / k12 if k12 else ''),
        'nonzero_Lk13_given_cert13_k': knz13, 'nonzero_Lk13_given_cert13_frac': wnz13[0] if k13 else '',
        'nonzero_Lk13_given_cert13_wilson_lo': wnz13[1], 'nonzero_Lk13_given_cert13_wilson_hi': wnz13[2],
        'Lk13_eq_L23_given_both_cert_k': int((g.loc[g['ok13'] & g['ok23'], 'L13'] == g.loc[g['ok13'] & g['ok23'], 'L23']).sum()),
        'both_13_23_cert_n': int((g['ok13'] & g['ok23']).sum()),
        'max_abs_Lk12_certified': (int(g.loc[g['ok12'], 'L12'].abs().max()) if k12 else ''),
        'max_abs_Lk13_certified': (int(g13['L13'].abs().max()) if k13 else ''),
    })
assert sum(r['n_total_slice'] for r in rows4) == 10059
save_clean(pd.DataFrame(rows4), 'Table_S4_census_by_mass_m3.csv')

for fn in sorted(os.listdir(OUT)):
    print(fn, os.path.getsize(os.path.join(OUT, fn)), 'bytes')
print('ALL 4 CSVs BUILT AND ASSERTED')
