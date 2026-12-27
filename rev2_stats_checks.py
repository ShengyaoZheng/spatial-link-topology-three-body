import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import json
import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.contingency_tables import StratifiedTable
import statsmodels.formula.api as smf

from _pkg_paths import in_res, in_fin, in_sub, out_dir
OUT = out_dir('repro_rev2')

def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ys = np.sort(y)
    n1, n2 = len(x), len(y)
    n_x_gt_y = np.searchsorted(ys, x, side='left')
    n_x_lt_y = n2 - np.searchsorted(ys, x, side='right')
    return float(np.sum(n_x_gt_y - n_x_lt_y) / (n1 * n2))

def _selftest_cliffs():
    import scipy.stats as _st
    assert abs(cliffs_delta([10.0], [1.0, 2.0]) - 1.0) < 1e-15
    assert abs(cliffs_delta([1.0, 2.0], [10.0]) + 1.0) < 1e-15
    rng = np.random.default_rng(42)
    for _ in range(20):
        xx = rng.normal(size=int(rng.integers(3, 40)))
        yy = rng.normal(size=int(rng.integers(3, 40)))
        u = _st.mannwhitneyu(xx, yy, alternative='two-sided').statistic
        assert abs(cliffs_delta(xx, yy) - (2.0*u/(len(xx)*len(yy)) - 1.0)) < 1e-12
_selftest_cliffs()

def bh_adjust_dict(pd_dict):
    keys = sorted(pd_dict.keys())
    ps = np.array([pd_dict[k] for k in keys], dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        prev = min(prev, ps[idx] * m / (rank + 1.0))
        q[idx] = min(1.0, prev)
    return {k: float(q[i]) for i, k in enumerate(keys)}

def van_elteren(xs, ys, ss, su):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ss = np.asarray(ss)
    su = np.asarray(su)
    all_strata = sorted(set(np.unique(ss).tolist()) | set(np.unique(su).tolist()))
    num = 0.0
    var_tot = 0.0
    used = 0
    for h in all_strata:
        xh = xs[ss == h]
        yh = ys[su == h]
        nh1, nh2 = len(xh), len(yh)
        Nh = nh1 + nh2
        if nh1 == 0 or nh2 == 0:
            continue
        used += 1
        pooled = np.concatenate([xh, yh])
        ranks = sps.rankdata(pooled, method='average')
        r_s = ranks[:nh1]
        u_centered = float(r_s.sum() - nh1 * (Nh + 1) / 2.0)
        rc = ranks - ranks.mean()
        var_r = float(np.sum(rc * rc))
        vh = (nh1 * nh2 / (Nh * (Nh - 1.0))) * var_r if Nh > 1 else 0.0
        wh = 1.0 / (Nh + 1.0)
        num += wh * u_centered
        var_tot += (wh * wh) * vh
    z = num / np.sqrt(var_tot) if var_tot > 0 else 0.0
    p = float(2.0 * sps.norm.sf(abs(z)))
    return {'z': float(z), 'p': p, 'n_strata_used': used}


def van_elteren_sensitivity(xs, ys, ss, su):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ss = np.asarray(ss)
    su = np.asarray(su)
    full_ve = van_elteren(xs, ys, ss, su)
    all_h = sorted(set(np.unique(ss).tolist()) | set(np.unique(su).tolist()))
    strata = []
    num_tot = 0.0
    for h in all_h:
        xh = xs[ss == h]
        yh = ys[su == h]
        nh1, nh2 = len(xh), len(yh)
        if nh1 == 0 or nh2 == 0:
            continue
        nh = nh1 + nh2
        ranks = sps.rankdata(np.concatenate([xh, yh]), method='average')
        u_c = float(ranks[:nh1].sum() - nh1 * (nh + 1) / 2.0)
        wu = u_c / (nh + 1.0)
        num_tot += wu
        strata.append({
            'm3': float(h), 'n_S': int(nh1), 'n_U': int(nh2),
            'cliffs_delta': cliffs_delta(xh, yh), 'weighted_u_contrib': float(wu),
        })
    dw_full = sum(r['n_S'] * r['n_U'] * r['cliffs_delta'] for r in strata) / sum(r['n_S'] * r['n_U'] for r in strata)
    loo = []
    for drop in [r['m3'] for r in strata]:
        ks = ss != drop
        ku = su != drop
        v = van_elteren(xs[ks], ys[ku], ss[ks], su[ku])
        sub = [r for r in strata if abs(r['m3'] - drop) > 1e-12]
        dw = sum(r['n_S'] * r['n_U'] * r['cliffs_delta'] for r in sub) / sum(r['n_S'] * r['n_U'] for r in sub)
        loo.append({'m3_dropped': float(drop), 'z': v['z'], 'p': v['p'], 'n_strata_used': int(v['n_strata_used']), 'delta_w': float(dw)})
    m1 = [r for r in strata if abs(r['m3'] - 1.0) < 1e-12][0]
    m1_lo = [r for r in loo if abs(r['m3_dropped'] - 1.0) < 1e-12][0]
    others_wu = sum(r['weighted_u_contrib'] for r in strata if abs(r['m3'] - 1.0) >= 1e-12)
    assert len(strata) == full_ve['n_strata_used'] and len(loo) == len(strata)
    assert sum(1 for r in strata if r['cliffs_delta'] > 0) + sum(1 for r in strata if r['cliffs_delta'] < 0) + sum(1 for r in strata if r['cliffs_delta'] == 0) == len(strata)
    assert int(sum(1 for r in loo if r['p'] < 0.05)) <= len(loo)
    return {
        'status': 'exploratory_post_hoc_conditional_rank_analysis',
        'full_ve_z': full_ve['z'], 'full_ve_p': full_ve['p'], 'full_ve_n_strata': int(full_ve['n_strata_used']),
        'pair_count_weighted_delta_w_full': float(dw_full),
        'n_strata_delta_positive': int(sum(1 for r in strata if r['cliffs_delta'] > 0)),
        'n_strata_delta_negative': int(sum(1 for r in strata if r['cliffs_delta'] < 0)),
        'n_strata_delta_zero': int(sum(1 for r in strata if r['cliffs_delta'] == 0)),
        'strata_cliffs_delta_min': float(min(r['cliffs_delta'] for r in strata)),
        'strata_cliffs_delta_max': float(max(r['cliffs_delta'] for r in strata)),
        'strata': strata,
        'm3_1_stratum': {**m1, 'net_weighted_u_contrib_all_strata': float(num_tot), 'weighted_u_contrib_sum_excluding_m3_1': float(others_wu), 'fraction_of_net_weighted_u_contrib': float(m1['weighted_u_contrib'] / num_tot)},
        'leave_out_m3_1': m1_lo,
        'leave_one_stratum_out': loo,
        'loo_n_p_lt_0_05': int(sum(1 for r in loo if r['p'] < 0.05)),
        'loo_drops_with_p_ge_0_05': [r for r in loo if r['p'] >= 0.05],
        'loo_z_min': float(min(r['z'] for r in loo)), 'loo_z_max': float(max(r['z'] for r in loo)),
        'loo_p_min': float(min(r['p'] for r in loo)), 'loo_p_max': float(max(r['p'] for r in loo)),
    }

def main():
    df = pd.read_parquet(in_res('census_full.parquet'))
    for c in ('ok12', 'ok13', 'ok23', 'ok_all3'):
        df[c] = df[c].fillna(False).astype(bool)
    M = json.load(open(in_fin('master_stats.json'), encoding='utf-8'))
    res = {'k4_stratified': {}, 's1_bh_hurdle2': {}, 's2_phantom_cluster': {}}

    for ptag, lc, okc in [('12', 'L12', 'ok12'), ('13', 'L13', 'ok13')]:
        sub = df[df[okc]].copy()
        sub['nz'] = (sub[lc].astype(float) != 0.0).astype(int)
        sub['S_ind'] = (sub['stability'] == 'S').astype(int)
        s_cnt = sub[sub['stability'] == 'S']
        u_cnt = sub[sub['stability'] == 'U']
        tables = []
        slice_rows = []
        n_degenerate = 0
        for mval in sorted(sub['m3'].unique()):
            sm_ = sub[sub['m3'] == mval]
            s_n = sm_[sm_['stability'] == 'S']
            u_n = sm_[sm_['stability'] == 'U']
            a = int(s_n['nz'].sum())
            b = int(len(s_n) - a)
            c = int(u_n['nz'].sum())
            d = int(len(u_n) - c)
            if len(s_n) > 0 and len(u_n) > 0:
                tables.append([[a, b], [c, d]])
            else:
                n_degenerate += 1
            ps = a / len(s_n) if len(s_n) else None
            pu = c / len(u_n) if len(u_n) else None
            sign_s = 'NA' if (ps is None or pu is None) else ('S>U' if ps > pu else ('S<U' if ps < pu else 'equal'))
            or_h = (((a + 0.5) / (b + 0.5)) / ((c + 0.5) / (d + 0.5))) if (a + 0.5 > 0 and b + 0.5 > 0) else None
            slice_rows.append({'m3': float(mval), 'n_S_cert': int(len(s_n)), 'k_S_nz': a, 'p_S_nz': ps, 'n_U_cert': int(len(u_n)), 'k_U_nz': c, 'p_U_nz': pu, 'unadjusted_rd_pp': ((ps - pu) * 100 if (ps is not None and pu is not None) else None), 'slice_OR_Haldane': float(or_h) if or_h is not None else None, 'direction': sign_s})
        tables_arr = np.array(tables)
        st = StratifiedTable(tables_arr.transpose(1, 2, 0))
        cmh_res = st.test_null_odds(correction=False)
        cmh_corr = st.test_null_odds(correction=True)
        or_cmh = float(st.oddsratio_pooled)
        or_ci = [float(x) for x in st.oddsratio_pooled_confint()]

        mod = smf.logit('nz ~ S_ind + C(m3)', data=sub).fit(disp=0, maxiter=300)
        fe_or = float(np.exp(mod.params['S_ind']))
        fe_or_ci = [float(np.exp(v)) for v in mod.conf_int().loc['S_ind'].tolist()]
        fe_p = float(mod.pvalues['S_ind'])

        per_slice_data = []
        for mval in sorted(sub['m3'].unique()):
            s_arr = sub.loc[(sub['m3'] == mval) & (sub['stability'] == 'S'), 'nz'].to_numpy(dtype=int)
            u_arr = sub.loc[(sub['m3'] == mval) & (sub['stability'] == 'U'), 'nz'].to_numpy(dtype=int)
            if len(s_arr) > 0 and len(u_arr) > 0:
                per_slice_data.append((len(s_arr), len(u_arr), s_arr, u_arr))
        rng = np.random.default_rng(20261227 + int(ptag))
        B = 4000
        boots_rd = np.empty(B)
        for b in range(B):
            num_b = 0.0
            den_b = 0.0
            for n1, n0, s_arr, u_arr in per_slice_data:
                a_b = float(s_arr[rng.integers(0, n1, size=n1)].sum())
                c_b = float(u_arr[rng.integers(0, n0, size=n0)].sum())
                w_b = n1 * n0 / (n1 + n0)
                num_b += w_b * (a_b / n1 - c_b / n0)
                den_b += w_b
            boots_rd[b] = num_b / den_b
        num_p = sum((n1 * n0 / (n1 + n0)) * (s_arr.mean() - u_arr.mean()) for (n1, n0, s_arr, u_arr) in per_slice_data)
        den_p = sum((n1 * n0 / (n1 + n0)) for (n1, n0, _, _) in per_slice_data)
        cochran_rd = num_p / den_p
        cochran_rd_ci = [float(np.percentile(boots_rd, 2.5)), float(np.percentile(boots_rd, 97.5))]

        s_nz = sub.loc[(sub['stability'] == 'S') & (sub['nz'] == 1), lc].abs().to_numpy(dtype=float)
        u_nz = sub.loc[(sub['stability'] == 'U') & (sub['nz'] == 1), lc].abs().to_numpy(dtype=float)
        s_st = sub.loc[(sub['stability'] == 'S') & (sub['nz'] == 1), 'm3'].to_numpy()
        u_st = sub.loc[(sub['stability'] == 'U') & (sub['nz'] == 1), 'm3'].to_numpy()
        ve = van_elteren(s_nz, u_nz, s_st, u_st)
        ve_sens = van_elteren_sensitivity(s_nz, u_nz, s_st, u_st)

        slice_pairs = []
        for mval in sorted(sub['m3'].unique()):
            sx = sub.loc[(sub['m3'] == mval) & (sub['stability'] == 'S') & (sub['nz'] == 1), lc].abs().to_numpy(dtype=float)
            ux = sub.loc[(sub['m3'] == mval) & (sub['stability'] == 'U') & (sub['nz'] == 1), lc].abs().to_numpy(dtype=float)
            if len(sx) > 0 and len(ux) > 0:
                slice_pairs.append((sx, ux))
        num_d = sum((len(sx) * len(ux)) * cliffs_delta(sx, ux) for sx, ux in slice_pairs)
        den_d = sum(len(sx) * len(ux) for sx, ux in slice_pairs)
        d_strat_w = float(num_d / den_d)
        rng2 = np.random.default_rng(20261227 + 100 + int(ptag))
        bs_d = np.empty(2000)
        for b in range(2000):
            nb = 0.0
            db = 0.0
            for sx, ux in slice_pairs:
                sxb = sx[rng2.integers(0, len(sx), size=len(sx))]
                uxb = ux[rng2.integers(0, len(ux), size=len(ux))]
                nb += (len(sx) * len(ux)) * cliffs_delta(sxb, uxb)
                db += (len(sx) * len(ux))
            bs_d[b] = nb / db
        d_w_ci = [float(np.percentile(bs_d, 2.5)), float(np.percentile(bs_d, 97.5))]

        n_up = sum(1 for r in slice_rows if r['direction'] == 'S>U')
        n_down = sum(1 for r in slice_rows if r['direction'] == 'S<U')
        n_na = sum(1 for r in slice_rows if r['direction'] == 'NA')
        s_max = max(r['p_S_nz'] for r in slice_rows if r['p_S_nz'] is not None)
        s_min = min(r['p_S_nz'] for r in slice_rows if r['p_S_nz'] is not None)
        res['k4_stratified'][ptag] = {
            'n_pair_resolved_total': int(len(sub)),
            'n_S_cert_total': int(len(s_cnt)), 'n_U_cert_total': int(len(u_cnt)),
            'k_S_nz_total': int(s_nz.__len__()), 'k_U_nz_total': int(len(u_nz)),
            'per_slice_rows': slice_rows,
            'n_slices_S_gt_U': int(n_up), 'n_slices_S_lt_U': int(n_down), 'n_slices_either_group_empty': int(n_na),
            'n_cmh_nondegenerate_strata': int(len(tables)), 'n_cmh_degenerate_strata_dropped': int(n_degenerate),
            's_nonzero_rate_slice_min': float(s_min), 's_nonzero_rate_slice_max': float(s_max),
            's_overall_share_slice_min': float(df.groupby('m3')['stability'].apply(lambda s: (s == 'S').mean()).min()),
            's_overall_share_slice_max': float(df.groupby('m3')['stability'].apply(lambda s: (s == 'S').mean()).max()),
            'cmh_chi2_uncorrected': float(cmh_res.statistic), 'cmh_P_uncorrected': float(cmh_res.pvalue),
            'cmh_chi2_corrected': float(cmh_corr.statistic), 'cmh_P_corrected': float(cmh_corr.pvalue),
            'cmh_common_OR_S_over_U': or_cmh, 'cmh_common_OR_CI95': or_ci,
            'cochran_weighted_RD_pp': float(cochran_rd * 100), 'cochran_weighted_RD_CI95_pp': [x * 100 for x in cochran_rd_ci],
            'cochran_RD_CI_method': 'Percentile bootstrap B=4000 resampling orbits with replacement within each m3 x stability stratum (degenerate one-group strata omitted from weighted average); seed 20261227',
            'logit_FE_m3_OR_S_over_U': fe_or, 'logit_FE_m3_OR_CI95': fe_or_ci, 'logit_FE_m3_P': fe_p,
            'van_Elteren_conditional_absL': ve,
            'van_Elteren_exploratory_sensitivity': ve_sens,
            'cond_pair_weighted_stratified_Cliff_delta': d_strat_w, 'cond_pair_weighted_stratified_Cliff_delta_CI95': d_w_ci,
            'cond_unadjusted_Cliff_delta': float(M['stability_hurdle'][f'L{ptag}_conditional_nonzero']['cliffs_delta_S_minus_U']),
            'cond_unadjusted_Cliff_CI95': M['stability_hurdle'][f'L{ptag}_conditional_nonzero']['cliffs_delta_95ci'],
            'cond_P_mw': float(M['stability_hurdle'][f'L{ptag}_conditional_nonzero']['P_mw']),
        }
        k4 = res['k4_stratified'][ptag]
        print(f'K4 pair {ptag}: slices S>U={n_up}, S<U={n_down}, NA={n_na}; CMH K_eff={len(tables)}/20')
        print(f'  CMH chi2={cmh_res.statistic:.4f}, P={cmh_res.pvalue:.6e} (corrected P={cmh_corr.pvalue:.6e})')
        print(f'  CMH common OR (S/U)={or_cmh:.5f} CI {or_ci}')
        print(f'  Cochran weighted RD={cochran_rd*100:.3f} pp CI [{cochran_rd_ci[0]*100:.3f}, {cochran_rd_ci[1]*100:.3f}]')
        print(f'  Logit FE m3 OR (S/U)={fe_or:.5f} CI {fe_or_ci} P={fe_p:.6e}')
        print(f'  Cond |L| van Elteren: {ve}; strat-weighted Cliff delta={d_strat_w:+.5f} CI {d_w_ci}')

    p_h2 = {
        'cond_mw_L12': float(M['stability_hurdle']['L12_conditional_nonzero']['P_mw']),
        'cond_mw_L13': float(M['stability_hurdle']['L13_conditional_nonzero']['P_mw']),
    }
    q_h2 = bh_adjust_dict(p_h2)
    res['s1_bh_hurdle2'] = {'p': p_h2, 'q': q_h2, 'm': 2}
    print('S1 hurdle m=2 BH q:', q_h2)

    sc = json.load(open(in_res('stats_census_core.json'), encoding='utf-8'))
    def collect_q(obj, prefix=''):
        found = []
        if isinstance(obj, dict):
            if 'p' in obj and 'q_BH' in obj and isinstance(obj['q_BH'], (int, float)):
                found.append((prefix, float(obj['p']), float(obj['q_BH'])))
            else:
                for k, v in obj.items():
                    found.extend(collect_q(v, prefix + '/' + str(k)))
        return found
    core_q = collect_q(sc['S_vs_U_tests_among_certified'], 'cert') + collect_q(sc['S_vs_U_tests_among_all3_certified'], 'all3cert')
    print('core S_vs_U q_BH entries found:', len(core_q))
    for t in core_q:
        print('  core q:', t)

    t3 = pd.read_csv(in_sub('Table_S3_phantom_audit_840.csv'))
    orbits = sorted(t3['orbit_id'].unique())
    orb_rows = [t3[t3['orbit_id'] == o].index.to_numpy() for o in orbits]
    d_poly_all = t3['d_poly3d'].to_numpy(dtype=float)
    d_sim_all = t3['d_same_time'].to_numpy(dtype=float)
    cert_all = t3['ok_census'].to_numpy(dtype=bool)
    point_dp = cliffs_delta(d_poly_all[~cert_all], d_poly_all[cert_all])
    point_ds = cliffs_delta(d_sim_all[~cert_all], d_sim_all[cert_all])
    B = 10000
    rng = np.random.default_rng(20261227)
    b_dp = np.empty(B)
    b_ds = np.empty(B)
    for b in range(B):
        draw_o = rng.integers(0, len(orbits), size=len(orbits))
        idx = np.concatenate([orb_rows[o] for o in draw_o])
        cc = cert_all[idx]
        b_dp[b] = cliffs_delta(d_poly_all[idx][~cc], d_poly_all[idx][cc])
        b_ds[b] = cliffs_delta(d_sim_all[idx][~cc], d_sim_all[idx][cc])
    ci_dp = [float(np.percentile(b_dp, 2.5)), float(np.percentile(b_dp, 97.5))]
    ci_ds = [float(np.percentile(b_ds, 2.5)), float(np.percentile(b_ds, 97.5))]
    lm_rows = []
    for col, nm in [('d_poly3d', 'd_poly3d'), ('d_same_time', 'd_same_time')]:
        subl = t3[['orbit_id', 'ok_census', col]].copy()
        subl['noncert'] = (~subl['ok_census']).astype(int)
        subl['logd'] = np.log(subl[col].astype(float))
        fit = smf.ols('logd ~ noncert', data=subl).fit(cov_type='cluster', cov_kwds={'groups': subl['orbit_id']})
        lm_rows.append({'metric': nm, 'coef_log_noncert_minus_cert': float(fit.params['noncert']), 'ratio_geomean': float(np.exp(fit.params['noncert'])), 'ci95_log': [float(v) for v in fit.conf_int().loc['noncert'].tolist()], 'P_cluster_robust': float(fit.pvalues['noncert']), 'n_clusters': len(orbits)})
        print(f'Cluster-robust log-linear model {nm}: ratio={np.exp(fit.params["noncert"]):.5f}, P={fit.pvalues["noncert"]:.4e}')

    res['s2_phantom_cluster'] = {
        'canonical_bootstrap_source': 'phantom_orbit_cluster_bootstrap_full in rev2_extra_tests.json (B=10000, seed 20261227) is the primary phantom bootstrap used in the manuscript; this block is a supplementary B=10000 orbit-cluster CI cross-check',
        'B': B, 'seed': 20261227, 'n_orbits': len(orbits), 'n_pair_rows': int(len(t3)),
        'd_poly3d_Cliff_delta': point_dp, 'd_poly3d_cluster_CI95': ci_dp,
        'd_same_time_Cliff_delta': point_ds, 'd_same_time_cluster_CI95': ci_ds,
        'bootstrap_method': 'Nonparametric orbit-cluster bootstrap resampling the 280 orbits with replacement (all 3 pair audits per sampled orbit retained together) and pooling sampled pair rows by ok_census group; percentile 95% CI',
        'cluster_robust_log_models': lm_rows,
        'old_point_and_indep_CI_from_M': {
            'dp': M['phantom']['stats_clean']['test_d_poly3d_noncert_vs_cert'],
            'ds': M['phantom']['stats_clean']['test_d_same_time_noncert_vs_cert'],
        },
    }
    print(f'S2 d_poly3d Cliff delta point={point_dp:.6f}, orbit-cluster 95% CI={ci_dp}')
    print(f'S2 d_same_time Cliff delta point={point_ds:.6f}, orbit-cluster 95% CI={ci_ds}')

    with open(os.path.join(OUT, 'rev2_stats_checks.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    pd.DataFrame(res['k4_stratified']['12']['per_slice_rows']).to_csv(os.path.join(OUT, 'm3_per_slice_Lk12.csv'), index=False)
    pd.DataFrame(res['k4_stratified']['13']['per_slice_rows']).to_csv(os.path.join(OUT, 'm3_per_slice_Lk13.csv'), index=False)
    print('SAVED rev2_stats_checks.json')

if __name__ == '__main__':
    main()
