import os
import json
import math
import argparse
import numpy as np
import pandas as pd
from scipy import stats as spstats
HERE = os.path.dirname(os.path.abspath(__file__))
RES = None

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(max(0.0, cen - half)), float(min(1.0, cen + half)))

def nmi_arithmetic(labels_a, labels_b):
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    n = len(ai)
    ka = int(ai.max()) + 1
    kb = int(bi.max()) + 1
    joint = np.bincount(ai * kb + bi, minlength=ka * kb).reshape(ka, kb).astype(float) / n
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))
    ha = float(-np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
    hb = float(-np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
    return 2.0 * mi / (ha + hb) if ha + hb > 0 else 0.0

def _word_link_main():
    df = pd.read_parquet(os.path.join(RES, 'census_full.parquet'))
    for c in ('ok12', 'ok13', 'ok23', 'ok_curve'):
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(bool)
    ok_all3 = df['ok12'] & df['ok13'] & df['ok23']
    out = {'n_total': int(len(df)), 'n_all3_cert': int(ok_all3.sum())}
    max_info = {}
    holders_all = []
    for pair, lc, okc in [('12', 'L12', 'ok12'), ('13', 'L13', 'ok13'), ('23', 'L23', 'ok23')]:
        sub = df[df[okc]].copy()
        sub['absL'] = sub[lc].astype(float).abs()
        mx = float(sub['absL'].max())
        top = sub[sub['absL'] == mx][['orbit_id', 'label', 'm3', lc, 'stability', 'topological_sequence']].copy()
        hs = [{'orbit_id': int(r['orbit_id']), 'label': str(r['label']), 'm3': float(r['m3']), 'L': int(r[lc]), 'stability': str(r['stability']), 'word_len': int(len(str(r['topological_sequence'])))} for _, r in top.iterrows()]
        holders_all.extend([(int(r[lc]), pair, r['label'], r['orbit_id']) for _, r in sub.iterrows()])
        max_info[f'max_abs_L{pair}'] = mx
        max_info[f'max_L{pair}_holders'] = hs
        max_info[f'n_unique_L{pair}_cert'] = int(sub[lc].nunique())
        vals = sub[lc].astype(int).tolist()
        max_info[f'L{pair}_minmax_cert'] = [int(min(vals)), int(max(vals))]
    df_a = df[ok_all3]
    gmax = max_info['max_abs_L12']
    all_candidates = []
    for pair, lc, okc in [('12', 'L12', 'ok12'), ('13', 'L13', 'ok13'), ('23', 'L23', 'ok23')]:
        sub = df[df[okc] & (df[lc].astype(float).abs() == max_info[f'max_abs_L{pair}'])]
        for _, r in sub.iterrows():
            all_candidates.append({'pair': pair, 'L': int(r[lc]), 'abs_L': float(abs(r[lc])), 'label': str(r['label']), 'orbit_id': int(r['orbit_id']), 'm3': float(r['m3'])})
    overall_max = max((x['abs_L'] for x in all_candidates))
    out['global_max_abs_Lk'] = {'value': float(overall_max), 'holders': [x for x in all_candidates if x['abs_L'] == overall_max], 'by_pair_max': {k: max_info[k] for k in ('max_abs_L12', 'max_abs_L13', 'max_abs_L23')}, 'by_pair_holders': {f'L{pair}': max_info[f'max_L{pair}_holders'] for pair in ('12', '13', '23')}, 'by_pair_unique_counts': {f'L{pair}': max_info[f'n_unique_L{pair}_cert'] for pair in ('12', '13', '23')}, 'by_pair_minmax': {f'L{pair}': max_info[f'L{pair}_minmax_cert'] for pair in ('12', '13', '23')}}
    out['n_unique_link_triples_all3'] = int(df_a[['L12', 'L13', 'L23']].drop_duplicates().shape[0])
    out['n_distinct_topological_sequences_all3'] = int(df_a['topological_sequence'].nunique())
    out['n_distinct_reduced_topological_sequences_all3'] = int(df_a['reduced_topological_sequence'].nunique())
    p = os.path.join(RES, 'stats_census_core.json')
    with open(p) as f:
        core = json.load(f)
    core['max_Lk_holders_fixed'] = out['global_max_abs_Lk']['holders']
    core['max_Lk_value_fixed'] = out['global_max_abs_Lk']['value']
    core['max_abs_L_by_pair'] = out['global_max_abs_Lk']['by_pair_max']
    core['L13_value_max_abs'] = out['global_max_abs_Lk']['by_pair_max']['max_abs_L13']
    with open(p, 'w') as f:
        json.dump(core, f, indent=2)
    for tag, msub in [('all_m3', df_a), ('m3_1', df_a[np.isclose(df_a['m3'].astype(float), 1.0)])]:
        for wcol in ('topological_sequence', 'reduced_topological_sequence'):
            sub = msub.copy()
            sub['w'] = sub[wcol].astype(str)
            sub['trip'] = list(zip(sub['L12'].astype(int), sub['L13'].astype(int), sub['L23'].astype(int)))
            sub['wlen'] = sub['w'].str.len()
            g = sub.groupby('w')
            sizes = g.size()
            multi_w = sizes[sizes >= 2].index
            n_multi_words = int(len(multi_w))
            n_unique_links_per_word = g['trip'].nunique()
            multi_link_flags = n_unique_links_per_word.loc[multi_w] >= 2
            k_ml = int(multi_link_flags.sum())
            wp_p, wp_lo, wp_hi = wilson(k_ml, n_multi_words)
            rng = np.random.default_rng(20261227)
            B = 2000
            w_arrays = [grp['trip'].tolist() for _, grp in g if len(grp) >= 2]
            m_arr = np.array([len(set(x)) >= 2 for x in w_arrays], dtype=float)
            boot_frac = []
            n_cl = len(m_arr)
            for _ in range(B):
                idx = rng.integers(0, n_cl, size=n_cl)
                boot_frac.append(float(np.mean(m_arr[idx])) if n_cl > 0 else np.nan)
            b_lo, b_hi = np.nanpercentile(boot_frac, [2.5, 97.5]).tolist() if n_cl > 0 else (None, None)
            sub['trip_str'] = sub['L12'].astype(str) + ',' + sub['L13'].astype(str) + ',' + sub['L23'].astype(str)
            _, trip_codes = np.unique(sub['trip_str'].values, return_inverse=True)
            _, w_codes = np.unique(sub['w'].values, return_inverse=True)

            def nmi_codes(ai, bi):
                n = len(ai)
                ka = int(ai.max()) + 1
                kb = int(bi.max()) + 1
                joint = np.bincount(ai * kb + bi, minlength=ka * kb).reshape(ka, kb).astype(float) / n
                pa = joint.sum(axis=1, keepdims=True)
                pb = joint.sum(axis=0, keepdims=True)
                nz = joint > 0
                mi = float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))
                ha = float(-np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
                hb = float(-np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
                return 2.0 * mi / (ha + hb) if ha + hb > 0 else 0.0
            nmi_w = nmi_codes(trip_codes, w_codes)
            null_nmis = []
            for _ in range(B):
                null_nmis.append(nmi_codes(trip_codes, rng.permutation(w_codes)))
            null_arr = np.array(null_nmis)
            p_perm = float((np.sum(null_arr >= nmi_w) + 1.0) / (B + 1.0))
            same_word_pairs = 0
            same_word_diff_link = 0
            same_word_same_link = 0
            for wv, grp in sub.groupby('w'):
                tr = grp['trip'].tolist()
                m = len(tr)
                if m >= 2:
                    for i in range(m):
                        for j in range(i + 1, m):
                            same_word_pairs += 1
                            if tr[i] != tr[j]:
                                same_word_diff_link += 1
                            else:
                                same_word_same_link += 1
            ex_pairs = []
            for wv, grp in sub.groupby('w'):
                if len(grp) < 2:
                    continue
                recs = grp.to_dict('records')
                best_pair = None
                best_gap = -1
                for i in range(len(recs)):
                    for j in range(i + 1, len(recs)):
                        if recs[i]['trip'] == recs[j]['trip']:
                            continue
                        gap = abs(int(recs[i]['L13']) - int(recs[j]['L13'])) + abs(int(recs[i]['L12']) - int(recs[j]['L12']))
                        if recs[i]['L13'] == 0 and abs(int(recs[j]['L13'])) >= 20:
                            gap += 10000
                        if recs[j]['L13'] == 0 and abs(int(recs[i]['L13'])) >= 20:
                            gap += 10000
                        if gap > best_gap:
                            best_gap = gap
                            best_pair = (recs[i], recs[j])
                if best_pair is not None and best_gap >= 20:
                    a, b = best_pair
                    ex_pairs.append({'m3': float(a['m3']), 'word_len': int(len(wv)), 'red_word_len': int(len(str(a['reduced_topological_sequence']))), 'word_prefix': wv[:80], 'A': {'label': str(a['label']), 'orbit_id': int(a['orbit_id']), 'L12': int(a['L12']), 'L13': int(a['L13']), 'L23': int(a['L23']), 'stability': str(a['stability'])}, 'B': {'label': str(b['label']), 'orbit_id': int(b['orbit_id']), 'L12': int(b['L12']), 'L13': int(b['L13']), 'L23': int(b['L23']), 'stability': str(b['stability'])}})
            ex_pairs.sort(key=lambda x: -(abs(x['A']['L13'] - x['B']['L13']) + abs(x['A']['L12'] - x['B']['L12'])))
            rho_wl12, p_wl12 = spstats.spearmanr(sub['wlen'], sub['L12'].astype(float).abs())
            rho_wl13, p_wl13 = spstats.spearmanr(sub['wlen'], sub['L13'].astype(float).abs())
            out[f'{tag}__{wcol}'] = {'n_orbits': int(len(sub)), 'n_distinct_words': int(sub['w'].nunique()), 'n_distinct_link_triples': int(sub['trip'].nunique()), 'n_multi_orbit_words': n_multi_words, 'k_multi_orbit_words_with_distinct_links': k_ml, 'frac_multi_words_multi_links': {'p': wp_p, 'lo': wp_lo, 'hi': wp_hi, 'ci': 'Wilson'}, 'frac_cluster_bootstrap_B2000_ci': [float(b_lo), float(b_hi)] if b_lo is not None else [None, None], 'max_distinct_link_triples_in_one_word': int(n_unique_links_per_word.max()) if len(n_unique_links_per_word) else 0, 'same_word_pair_count': int(same_word_pairs), 'same_word_different_link_pair_count': int(same_word_diff_link), 'frac_same_word_pairs_different_links': float(same_word_diff_link / same_word_pairs) if same_word_pairs else None, 'NMI_link_vs_word': float(nmi_w), 'NMI_null_mean': float(np.mean(null_arr)), 'NMI_null_95pct': float(np.percentile(null_arr, 95)), 'NMI_excess_over_null': float(nmi_w - np.mean(null_arr)), 'NMI_perm_p': p_perm, 'NMI_perm_B': B, 'wordlen_spearman_absL12': {'rho': float(rho_wl12), 'p': float(p_wl12)}, 'wordlen_spearman_absL13': {'rho': float(rho_wl13), 'p': float(p_wl13)}, 'top_examples': ex_pairs[:8]}
    with open(os.path.join(RES, 'stats_word_link.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('WORD-LINK STATS DONE')
    print(json.dumps({k: v for k, v in out.items() if k in ('global_max_abs_Lk', 'n_unique_link_triples_all3', 'n_distinct_topological_sequences_all3', 'm3_1__topological_sequence')}, indent=2)[:5500])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res-dir', default=os.path.join(HERE, 'repro_out'))
    args = ap.parse_args()
    globals()['RES'] = os.path.abspath(args.res_dir)
    _word_link_main()
if __name__ == '__main__':
    main()
