import os
import json
import math
import numpy as np
import pandas as pd
from scipy import stats

from _pkg_paths import in_res, out_dir
import argparse
HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def main(from_parquet=None, out_dir_path=None):
    OUT = out_dir_path if out_dir_path else out_dir('repro_census')
    os.makedirs(OUT, exist_ok=True)
    if from_parquet is None and not os.path.isdir(in_res('census_full_ckpt')):
        from_parquet = in_res('census_full.parquet')
    if from_parquet is not None:
        mg = pd.read_parquet(from_parquet)
    else:
        CKPT = in_res('census_full_ckpt')
        files = sorted([f for f in os.listdir(CKPT) if f.startswith('oid_') and f.endswith('.json')])
        rows = []
        for f in files:
            with open(os.path.join(CKPT, f)) as fh:
                rows.append(json.load(fh))
        df = pd.DataFrame(rows)
        assert len(df) == 10059, f'expected 10059 rows, got {len(df)}'
        assert df['orbit_id'].nunique() == 10059, 'duplicate orbit_id in census outputs'
        m = pd.read_parquet(in_res('three_d_10059_master.parquet'))
        mcols = [c for c in m.columns if c not in ('orbit_id', 'label', 'm3', 'stability') or c == 'orbit_id']
        mm = m[mcols].copy()
        for dropc in ('label', 'm3', 'stability'):
            if dropc in mm.columns and dropc in df.columns:
                mm = mm.drop(columns=[dropc])
        mg = df.merge(mm, on='orbit_id', how='left', validate='one_to_one')
        mg.to_parquet(os.path.join(OUT, 'census_full.parquet'), index=False)
    assert len(mg) == 10059 and mg['orbit_id'].nunique() == 10059 and mg['label'].notna().all()
    csv_df = mg.copy()
    for c in csv_df.columns:
        if csv_df[c].dtype == object:
            csv_df[c] = csv_df[c].astype(str).str.slice(0, 400)
    csv_df.to_csv(os.path.join(OUT, 'census_full.csv'), index=False, float_format='%.12g')

    N = len(mg)
    for c in ['ok_curve', 'ok12', 'ok13', 'ok23']:
        mg[c] = mg[c].fillna(False).astype(bool)
    ok_all3 = mg['ok12'] & mg['ok13'] & mg['ok23']
    ok_c13 = mg['ok13'] & mg['ok23']

    s = {'n_total': int(N)}

    def add_prop(name, k, n):
        p, lo, hi = wilson(int(k), int(n))
        s[name] = {'k': int(k), 'n': int(n), 'p': p, 'lo': lo, 'hi': hi, 'ci_method': 'Wilson'}

    add_prop('ms_converged_mrn_lt_1e8', int((mg['mrn'].astype(float) < 1e-8).sum()), N)
    add_prop('poly_closed_ok', int(mg['ok_curve'].sum()), N)
    add_prop('cert_12', int(mg['ok12'].sum()), N)
    add_prop('cert_13', int(mg['ok13'].sum()), N)
    add_prop('cert_23', int(mg['ok23'].sum()), N)
    add_prop('cert_all3', int(ok_all3.sum()), N)
    add_prop('cert_all3_given_closed', int(ok_all3.sum()), int(mg['ok_curve'].sum()))

    # symmetry check L13 == L23 where both certified
    sub13 = mg[mg['ok13'] & mg['ok23']]
    sym_eq = int((sub13['L13'] == sub13['L23']).sum())
    s['sym_L13_eq_L23'] = {'equal': sym_eq, 'n_both_cert': int(len(sub13)), 'frac': (sym_eq / len(sub13) if len(sub13) else None)}

    # tier breakdown for all3 certified
    s['tier1_all3_count'] = int(((mg.get('tier12', 1) == 1) & (mg.get('tier13', 1) == 1) & (mg.get('tier23', 1) == 1) & ok_all3).sum())

    # nonzero linking among certified pairs
    for p, col in [('12', 'L12'), ('13', 'L13'), ('23', 'L23')]:
        okc = mg['ok' + p]
        vals = mg.loc[okc, col].astype(float).to_numpy()
        nz = int((vals != 0).sum())
        add_prop('nonzero_Lk' + p + '_given_cert', nz, int(okc.sum()))
        s['Lk' + p + '_abs_stats'] = {
            'n_cert': int(len(vals)),
            'min': float(np.min(vals)) if len(vals) else None,
            'median': float(np.median(vals)) if len(vals) else None,
            'p95': float(np.percentile(vals, 95)) if len(vals) else None,
            'max': float(np.max(vals)) if len(vals) else None,
            'max_abs': float(np.max(np.abs(vals))) if len(vals) else None,
            'n_distinct_values': int(len(np.unique(vals))) if len(vals) else 0,
        }
    vals_all = []
    for col, okc in [('L12', mg['ok12']), ('L13', mg['ok13']), ('L23', mg['ok23'])]:
        vals_all.extend(np.abs(mg.loc[okc, col].astype(float).tolist()))
    vals_all = np.array(vals_all)
    imax = int(np.argmax(vals_all)) if len(vals_all) else 0
    s['Lk_overall_max_abs'] = float(np.max(vals_all)) if len(vals_all) else None

    # find which orbit holds overall max |Lk|
    mx = s['Lk_overall_max_abs']
    holders = []
    for _, r in mg[ok_all3].iterrows():
        for col in ('L12', 'L13', 'L23'):
            if abs(float(r[col])) == mx:
                holders.append({'label': r['label'], 'pair': col, 'value': float(r[col]), 'm3': float(r['m3'])})
                break
    s['max_Lk_holders'] = holders[:10]

    # Lk distribution histogram bins for nonzero certified Lk12 & Lk13
    for tag, col, okc in [('L12', 'L12', mg['ok12']), ('L13', 'L13', mg['ok13'])]:
        v = mg.loc[okc, col].astype(int).tolist()
        from collections import Counter
        cc = Counter(v)
        s[tag + '_value_counts_top30'] = [[int(k), int(c)] for k, c in cc.most_common(30)]

    # linear stability S vs U linkage with nonzero linking (among closed, and among all3 certified)
    mg['S_flag'] = (mg['stability'].astype(str) == 'S')
    s['n_S_Liao'] = int(mg['S_flag'].sum())
    s['n_U_Liao'] = int((~mg['S_flag']).sum())

    def contingency_and_tests(mask_label, rowmask):
        sub = mg[rowmask]
        out = {}
        # 2x2: S vs nonzero Lk12 among ok12
        for pair in ['12', '13']:
            okp = sub['ok' + pair]
            Lcol = 'L' + pair
            subp = sub[okp]
            a = int(((subp['S_flag']) & (subp[Lcol] != 0)).sum())
            b = int(((subp['S_flag']) & (subp[Lcol] == 0)).sum())
            c = int(((~subp['S_flag']) & (subp[Lcol] != 0)).sum())
            d = int(((~subp['S_flag']) & (subp[Lcol] == 0)).sum())
            tab = np.array([[a, b], [c, d]])
            chi2, pval, dof, _ = stats.chi2_contingency(tab, correction=False)
            cramer_v = math.sqrt(chi2 / max(1, tab.sum())) if tab.sum() > 0 else 0.0
            # bootstrap 95% CI for Cramer's V (B=2000)
            rng = np.random.default_rng(20261227)
            flat = np.array([1] * (a) + [2] * b + [3] * c + [4] * d, dtype=np.int8)
            nbt = len(flat)
            boots = []
            # vectorized multinomial counts per bootstrap replicate (fast exact multinomial from cell counts!)
            draws = rng.multinomial(nbt, [a / nbt, b / nbt, c / nbt, d / nbt], size=2000)
            for r0, r1, r2, r3 in draws:
                t2 = np.array([[r0, r1], [r2, r3]], dtype=float)
                tt = t2.sum()
                if tt <= 0 or np.any(t2.sum(axis=0) == 0) or np.any(t2.sum(axis=1) == 0):
                    boots.append(0.0)
                    continue
                c2 = stats.chi2_contingency(t2, correction=False)[0]
                boots.append(math.sqrt(c2 / tt))
            v_lo, v_hi = np.percentile(boots, [2.5, 97.5])
            # effect size risk difference with Newcombe-Wald / bootstrap
            pS = a / max(1, (a + b))
            pU = c / max(1, (c + d))
            rd = pS - pU
            se_rd = math.sqrt(pS * (1 - pS) / max(1, a + b) + pU * (1 - pU) / max(1, c + d))
            out['nonzero_Lk' + pair + '_S_vs_U'] = {
                'n_S_cert': a + b, 'n_U_cert': c + d,
                'nonzero_S': a, 'nonzero_U': c,
                'p_nonzero_S': pS, 'p_nonzero_U': pU,
                'risk_diff': rd, 'risk_diff_ci95': [rd - 1.96 * se_rd, rd + 1.96 * se_rd],
                'risk_diff_ci_method': 'Wald normal approximation',
                'chi2': float(chi2), 'dof': int(dof), 'p': float(pval),
                'cramers_v': float(cramer_v), 'cramers_v_ci95': [float(v_lo), float(v_hi)],
                'effect_ci_method': 'percentile bootstrap B=2000 multinomial resampling',
                'contingency': [[a, b], [c, d]],
            }
        # continuous Lk magnitude |Lk13| S vs U: Mann-Whitney U, Cliff's delta, rank-biserial, Spearman(S indicator, |Lk|)
        for pair in ['12', '13']:
            subp = sub[sub['ok' + pair]]
            vS = np.abs(subp.loc[subp['S_flag'], 'L' + pair].astype(float).to_numpy())
            vU = np.abs(subp.loc[~subp['S_flag'], 'L' + pair].astype(float).to_numpy())
            if len(vS) > 0 and len(vU) > 0:
                mw = stats.mannwhitneyu(vS, vU, alternative='two-sided')
                # Cliff's delta via rank sums: delta = 2U/(nS*nU) - 1 where U for vS > vU
                delta = 2.0 * float(mw.statistic) / (len(vS) * len(vU)) - 1.0
                # bootstrap CI for Cliff's delta
                rng = np.random.default_rng(12345)
                boots = []
                for _ in range(1000):
                    bs = rng.choice(vS, size=len(vS), replace=True)
                    bu = rng.choice(vU, size=len(vU), replace=True)
                    mu = stats.mannwhitneyu(bs, bu, alternative='two-sided').statistic
                    boots.append(2.0 * float(mu) / (len(bs) * len(bu)) - 1.0)
                blo, bhi = np.percentile(boots, [2.5, 97.5])
                # also |Lk| Spearman with topo word length (projection complexity vs spatial linking)
                tcol = 'topo_off' if 'topo_off' in subp.columns else ('topological_sequence' if 'topological_sequence' in subp.columns else 'reduced_topological_sequence')
                subp_len = subp[tcol].astype(str).str.len().astype(float)
                sp_r, sp_p = stats.spearmanr(subp_len, np.abs(subp['L' + pair].astype(float)))
                # bootstrap Spearman CI
                boots_sp = []
                xarr = subp_len.to_numpy()
                yarr = np.abs(subp['L' + pair].astype(float).to_numpy())
                nsp = len(xarr)
                for _ in range(1000):
                    ix = rng.integers(0, nsp, nsp)
                    rr = stats.spearmanr(xarr[ix], yarr[ix]).statistic
                    if np.isfinite(rr):
                        boots_sp.append(rr)
                slo, shi = np.percentile(boots_sp, [2.5, 97.5])
                out[f'abs_Lk{pair}_S_vs_U_mw'] = {
                    'n_S': int(len(vS)), 'n_U': int(len(vU)),
                    'median_abs_S': float(np.median(vS)), 'median_abs_U': float(np.median(vU)),
                    'mean_abs_S': float(np.mean(vS)), 'mean_abs_U': float(np.mean(vU)),
                    'U_stat': float(mw.statistic), 'p': float(mw.pvalue),
                    'cliffs_delta': float(delta), 'cliffs_delta_ci95': [float(blo), float(bhi)],
                    'delta_ci_method': 'percentile bootstrap B=1000 resampling within S and U groups',
                }
                out[f'abs_Lk{pair}_vs_topo_word_len_spearman'] = {
                    'n': int(nsp), 'rho': float(sp_r), 'p': float(sp_p),
                    'ci95': [float(slo), float(shi)],
                    'ci_method': 'percentile bootstrap B=1000 resampling pairs',
                }
        # mutual information / NMI between certified reduced Lk13 classes and topological word (red_off)
        return out

    s['S_vs_U_tests_among_certified'] = contingency_and_tests('certified', np.ones(N, dtype=bool))
    s['S_vs_U_tests_among_all3_certified'] = contingency_and_tests('all3', ok_all3.to_numpy())

    # also zero vs nonzero Lk patterns (Lk12, Lk13) categories among all3-certified, cross-tab with S/U
    all3_sub = mg[ok_all3].copy()
    all3_sub['pat'] = all3_sub.apply(lambda r: f"{int(r['L12']) != 0},{int(r['L13']) != 0}", axis=1)
    ct = pd.crosstab(all3_sub['pat'], all3_sub['S_flag'])
    s['Lk12_Lk13_nonzero_pattern_counts_all3cert'] = {str(k): {str(c2): int(v2) for c2, v2 in row.items()} for k, row in ct.to_dict(orient='index').items()}

    # dlb separation margins distribution among certified vs non-certified
    s['min_dlb_cert_all3_p5_p50_p95'] = None
    dlbs = []
    for col, okc in [('dlb12', mg['ok12']), ('dlb13', mg['ok13']), ('dlb23', mg['ok23'])]:
        dlbs.extend(mg.loc[okc, col].astype(float).tolist())
    dlbs = np.array(dlbs)
    s['certified_dlb_summary'] = {'n': int(len(dlbs)), 'min': float(np.min(dlbs)), 'p5': float(np.percentile(dlbs, 5)), 'median': float(np.median(dlbs)), 'p95': float(np.percentile(dlbs, 95))}
    ndlb = mg.loc[~ok_all3, ['dlb12', 'dlb13', 'dlb23']].astype(float).to_numpy().ravel()
    ndlb = ndlb[np.isfinite(ndlb)]
    s['all_pairs_dlb_nonall3_p05_p25_p50'] = [float(np.percentile(ndlb, q)) for q in [5, 25, 50]] if len(ndlb) else None

    # by m3 mass group: count, cert_all3 rate, nonzero Lk12 rate, max |Lk13|
    by_m3 = []
    for mv, g in mg.groupby('m3'):
        oka = g['ok12'] & g['ok13'] & g['ok23']
        gok13 = g[g['ok13']]
        by_m3.append({
            'm3': float(mv), 'n': int(len(g)), 'n_S': int(g['S_flag'].sum()),
            'cert_all3_k': int(oka.sum()), 'cert_all3_p': float(oka.mean()),
            'cert12_k': int(g['ok12'].sum()), 'cert13_k': int(g['ok13'].sum()),
            'nonzero_Lk13_given_cert13': (float((gok13['L13'] != 0).mean()) if len(gok13) else None),
            'max_abs_Lk13_cert': (float(gok13['L13'].abs().max()) if len(gok13) else None),
        })
    s['by_m3'] = by_m3

    # BH-FDR adjustment across all reported hypothesis-test p-values in this script (core tests)
    p_items = []
    for grp in ['S_vs_U_tests_among_certified', 'S_vs_U_tests_among_all3_certified']:
        for k, v in s[grp].items():
            if isinstance(v, dict) and 'p' in v:
                p_items.append((f'{grp}.{k}.p', v['p']))
    if p_items:
        mtests = len(p_items)
        ps = np.array([x[1] for x in p_items], dtype=float)
        order = np.argsort(ps)
        qvals = np.empty(mtests)
        prev = 1.0
        for rank_idx in range(mtests - 1, -1, -1):
            i = order[rank_idx]
            rank = rank_idx + 1
            q = min(prev, ps[i] * mtests / rank)
            prev = q
            qvals[i] = q
        for idx, (key, pv) in enumerate(p_items):
            parts = key.split('.')
            s[parts[0]][parts[1]]['q_BH'] = float(qvals[idx])
    s['n_hypothesis_tests_BH_family_core'] = len(p_items)

    with open(os.path.join(OUT, 'stats_census_core.json'), 'w') as f:
        json.dump(s, f, indent=2)
    print(json.dumps({k: v for k, v in s.items() if k not in ('by_m3', 'L12_value_counts_top30', 'L13_value_counts_top30', 'S_vs_U_tests_among_certified', 'S_vs_U_tests_among_all3_certified')}, indent=2))
    print('CERTIFIED S vs U key results:')
    for k, v in s['S_vs_U_tests_among_certified'].items():
        print(' ', k, json.dumps(v))


if __name__ == '__main__':
    _ap = argparse.ArgumentParser()
    _ap.add_argument('--from-parquet', default=None)
    _ap.add_argument('--out-dir', default=None)
    _args = _ap.parse_args()
    main(from_parquet=_args.from_parquet, out_dir_path=_args.out_dir)
