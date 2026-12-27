import json
import os
import numpy as np
import pandas as pd


def _ci3(iv):
    return '[' + f'{iv[0]:.3f}' + ', ' + f'{iv[1]:.3f}' + ']'


def _orci3(d):
    return f"{d['OR_MH']:.3f} [{d['OR_CI95'][0]:.3f}, {d['OR_CI95'][1]:.3f}]"


def _ptex(p):
    if p == 0.0:
        return r'$P < 10^{-300}$'
    if p < 0.01:
        m, e = f'{p:.2e}'.split('e')
        return r'$P = ' + m + r' \times 10^{' + str(int(e)) + '}$'
    return f'$P = {p:.4f}$'


def _pct(x, nd=2):
    return f'{x:.{nd}f}\\%'


def r5_null_sentence(C, HERE):
    txt_map = {}
    with open(os.path.join(HERE, 'topological_sequences_3d.txt'), encoding='utf-8') as fh:
        for ln in fh:
            p = ln.rstrip('\r\n').split('\t')
            if len(p) == 3 and p[0].strip().startswith('O_{'):
                lab = p[0].strip().replace('O_{', 'O').replace('}', '').replace('_', '')
                txt_map[lab] = (p[1].strip(), p[2].strip())
    assert len(txt_map) == 10059
    f_nonnull = f_match = f_null = 0
    r_nonnull = r_match = r_null = 0
    fnull_labels = []
    for _, cr in C.iterrows():
        fw, rw = txt_map[cr['label']]
        pf, pr = str(cr['topological_sequence']), str(cr['reduced_topological_sequence'])
        assert pf == fw and pr == rw
        if fw == 'NULL':
            f_null += 1
            fnull_labels.append(cr['label'])
        else:
            f_nonnull += 1
            f_match += int(pf == fw)
        if rw == 'NULL':
            r_null += 1
        else:
            r_nonnull += 1
            r_match += int(pr == rw)
    assert (f_nonnull, f_null, f_match) == (10056, 3, 10056)
    assert (r_nonnull, r_null, r_match) == (10051, 8, 10051)
    C3 = C[C['ok12'] & C['ok13'] & C['ok23']]
    assert len(C3) == 3515
    red = C3['reduced_topological_sequence'].astype(str)
    full = C3['topological_sequence'].astype(str)
    rn_3515 = int((red == 'NULL').sum())
    fn_3515 = int((full == 'NULL').sum())
    rnn_3515 = int((red != 'NULL').sum())
    hat_3515 = int(C3.loc[red != 'NULL', 'reduced_topological_sequence'].astype(str).str.contains('^', regex=False).sum())
    C1 = C3[np.abs(C3['m3'] - 1.0) < 1e-9]
    rn_m1 = int((C1['reduced_topological_sequence'].astype(str) == 'NULL').sum())
    assert (rn_3515, fn_3515, rnn_3515, hat_3515, rn_m1) == (7, 3, 3508, 2098, 0)

    parts = [
        r"A small number of source entries carry the literal token \texttt{NULL}. Parsing \texttt{topological\_sequences\_3d.txt} directly and comparing character-for-character with \texttt{census\_full.parquet} confirms verbatim identity on all $10{,}059$ rows: for the full word, all ",
        f'${f_nonnull:,}$',
        r' non-\texttt{NULL} strings match (',
        f'${f_match}/{f_nonnull}$',
        r') and the ',
        str(f_null),
        r' source \texttt{NULL} tokens (',
        ', '.join(fnull_labels),
        r') appear identically as \texttt{NULL}; for the reduced word, all ',
        f'${r_nonnull:,}$',
        r' non-\texttt{NULL} strings match (',
        f'${r_match}/{r_nonnull}$',
        r') and all ',
        str(r_null),
        r' source \texttt{NULL} tokens appear identically as \texttt{NULL}. Within the $3{,}515$ three-pair-resolved orbits, ',
        str(rn_3515),
        r' carry \texttt{NULL} in the reduced field (',
        str(rn_m1),
        r' at $m_3 = 1$) and ',
        str(fn_3515),
        r' carry \texttt{NULL} in the full field. Among the ',
        f'${rnn_3515:,}$',
        r' non-\texttt{NULL} reduced strings in that cohort, ',
        f'${hat_3515:,}/{rnn_3515:,}$',
        ' (',
        _pct(100.0 * hat_3515 / rnn_3515),
        r') use compact exponent notation (circumflex power form). All grouping and pair-counting statistics in Table~\ref{tab:word_blocks} group by \textbf{exact equality of the stored string} returned by Li--Liao.',
    ]
    out = ''.join(parts)
    assert out.count('{') == out.count('}') and out.count('$') % 2 == 0
    return out


def selection_sensitivity_tex(C, HERE, FIN, SUB_IN):
    SS = json.load(open(os.path.join(FIN, 'selection_sensitivity_stats.json'), encoding='utf-8'))
    SSEL = SS['full_catalogue_10059']
    assert SSEL['n_total'] == 10059 and SSEL['n_S'] == 1996 and SSEL['n_U'] == 8063

    obs = {}
    for pk, col, ok in [('Lk12', 'L12', 'ok12'), ('Lk13', 'L13', 'ok13')]:
        subS = C[C['stability'] == 'S']
        subU = C[C['stability'] == 'U']
        rS = subS[subS[ok]]
        rU = subU[subU[ok]]
        kS = int((rS[col] != 0).sum())
        kU = int((rU[col] != 0).sum())
        cc = SSEL['complete_case_nonzero'][pk]
        assert abs(100.0 * kS / len(rS) - cc['observed_rate_S_pct']) < 1e-9
        assert abs(100.0 * kU / len(rU) - cc['observed_rate_U_pct']) < 1e-9
        obs[pk] = dict(
            rS=len(rS), rU=len(rU), kS=kS, kU=kU,
            bS_lo=100.0 * kS / len(subS), bS_hi=100.0 * (kS + len(subS) - len(rS)) / len(subS),
            bU_lo=100.0 * kU / len(subU), bU_hi=100.0 * (kU + len(subU) - len(rU)) / len(subU),
        )

    PA = SS['projection_audit_table_S3_by_pair']
    PALL = PA['all']
    P13 = PA['13']
    for pkey in ['S_unresolved', 'U_unresolved', 'S_resolved', 'U_resolved']:
        for fld in ['Lperp_nonzero_k', 'Lperp_nonzero_n', 'modal12_nonzero_k', 'modal12_nonzero_n']:
            assert PALL[pkey][fld] == sum(PA[pp][pkey][fld] for pp in ['12', '13', '23'])

    pdf = pd.read_csv(os.path.join(SUB_IN, 'Table_S3_phantom_audit_840.csv'), encoding='utf-8-sig')
    assert len(pdf) == 840
    for k in ['S_unresolved', 'U_unresolved']:
        stg = k[0]
        rst = k.endswith('resolved') and not k.endswith('_unresolved')
        rst = (k.split('_')[1] == 'resolved')
        sub = pdf[(pdf['stability'] == stg) & (pdf['ok_census'] == rst)]
        subm = sub[sub['modal_proj_val'].notna()]
        assert len(subm) == PALL[k]['modal12_nonzero_n']
        assert int((subm['modal_proj_val'] != 0).sum()) == PALL[k]['modal12_nonzero_k']
        sublp = sub[sub['Lperp_val'].notna()]
        assert len(sublp) == PALL[k]['Lperp_nonzero_n']
        assert int((sublp['Lperp_val'] != 0).sum()) == PALL[k]['Lperp_nonzero_k']
    n_res_audit = int(pdf['ok_census'].sum())
    n_modal_eq = int(pdf.loc[pdf['ok_census'], 'modal_eq_L_census_when_both_defined'].sum())
    assert n_res_audit == 536 and n_modal_eq == 536
    nd = pdf[pdf['n_dirs_valid'] > 0]
    n_nd = len(nd)
    assert n_nd == 827 and int((nd['modal_frac'] == 1.0).sum()) == n_nd

    g12 = SSEL['gates']['Lk12']
    g13 = SSEL['gates']['Lk13']
    g23 = SSEL['gates']['Lk23']
    ga3 = SSEL['gates']['all3']
    i12 = SSEL['ipw_mar']['point_estimates']['Lk12']
    i13 = SSEL['ipw_mar']['point_estimates']['Lk13']
    b12 = SSEL['ipw_mar']['bootstrap']['Lk12']
    b13 = SSEL['ipw_mar']['bootstrap']['Lk13']
    B_IPW = SSEL['ipw_mar']['bootstrap_B']
    cc12 = SSEL['complete_case_nonzero']['Lk12']
    cc13 = SSEL['complete_case_nonzero']['Lk13']
    pm12 = SSEL['pattern_mixture']['Lk12']
    pm13 = SSEL['pattern_mixture']['Lk13']
    ss12 = pm12['shared_shift']
    ss13 = pm13['shared_shift']
    ds12 = pm12['differential_S_shift_U_MAR']
    ds13 = pm13['differential_S_shift_U_MAR']
    dp12 = pm12['differential_S_prob_level_U_MAR']
    dp13 = pm13['differential_S_prob_level_U_MAR']

    assert ss13['OR_eq_1_crossings'] == [] and ss13['P_eq_0.05_crossings'] == []
    assert ss13['OR_min_grid'] > 0.5 and ss13['max_P_unc_grid'] < 0.05
    assert ss13['limit_alpha_plus_inf_all_missing_nonzero']['OR_MH'] < 1.0
    assert ss13['limit_alpha_plus_inf_all_missing_nonzero']['P_CM_H_uncorrected'] < 0.05
    assert ss12['P_eq_0.05_crossings'] and ss12['RD_eq_0_crossings']
    assert 0.0 < ds13['delta_P05_boundary_near_MAR'] < ds13['delta_star_OR_eq_1'] < ds13['delta_star_crude_RD_eq_0']
    assert 0.0 < ds12['delta_star_crude_RD_eq_0'] < ds12['delta_P05_boundary_near_MAR'] < ds12['delta_star_OR_eq_1']
    assert ds12['row_at_delta_star_RD_eq_0']['OR_MH'] < 1.0 and ds12['row_at_delta_star_RD_eq_0']['P_CM_H_uncorrected'] < 0.05
    assert dp12['q_star_crude_RD_eq_0'] < dp12['q_P05_boundary_near_MAR'] < dp12['q_star_OR_eq_1']
    assert dp13['q_S_mar_mean'] < dp13['q_P05_boundary_near_MAR'] < dp13['q_star_OR_eq_1'] < dp13['q_star_crude_RD_eq_0']
    assert dp13['q_U_mar_overall'] < dp13['q_star_OR_eq_1']

    lt_rows = [
        (r'Pair resolution rate (S vs U)',
         f"{g12['S_pct']:.2f}" + r'\%' + ' vs ' + f"{g12['U_pct']:.2f}" + r'\%',
         f"{g13['S_pct']:.2f}" + r'\%' + ' vs ' + f"{g13['U_pct']:.2f}" + r'\%'),
        (r'$m_3$-stratified OR of resolution (95\% CI), uncorrected $P$',
         _orci3(g12) + '; ' + _ptex(g12['P_CM_H_uncorrected']),
         _orci3(g13) + '; ' + _ptex(g13['P_CM_H_uncorrected'])),
        (r'Pair-resolved non-zero rate (S vs U)',
         _pct(100.0 * obs['Lk12']['kS'] / obs['Lk12']['rS']) + ' (' + f"{obs['Lk12']['kS']}/{obs['Lk12']['rS']}" + ') vs ' + _pct(100.0 * obs['Lk12']['kU'] / obs['Lk12']['rU']) + ' (' + f"{obs['Lk12']['kU']}/{obs['Lk12']['rU']}" + ')',
         _pct(100.0 * obs['Lk13']['kS'] / obs['Lk13']['rS']) + ' (' + f"{obs['Lk13']['kS']}/{obs['Lk13']['rS']}" + ') vs ' + _pct(100.0 * obs['Lk13']['kU'] / obs['Lk13']['rU']) + ' (' + f"{obs['Lk13']['kU']}/{obs['Lk13']['rU']}" + ')'),
        (r'$m_3$-adjusted CMH OR of non-zero $Lk$ given resolution (95\% CI), $P$',
         _orci3(cc12) + '; ' + _ptex(cc12['P_CM_H_uncorrected']),
         _orci3(cc13) + '; ' + _ptex(cc13['P_CM_H_uncorrected'])),
        (r'Deterministic overall non-zero bounds (0 to 1), S vs U',
         '[' + _pct(obs['Lk12']['bS_lo']) + ', ' + _pct(obs['Lk12']['bS_hi']) + '] vs [' + _pct(obs['Lk12']['bU_lo']) + ', ' + _pct(obs['Lk12']['bU_hi']) + ']',
         '[' + _pct(obs['Lk13']['bS_lo']) + ', ' + _pct(obs['Lk13']['bS_hi']) + '] vs [' + _pct(obs['Lk13']['bU_lo']) + ', ' + _pct(obs['Lk13']['bU_hi']) + ']'),
        (r'IPW-MAR non-zero rate (S vs U) and RD',
         _pct(100.0 * i12['rate_S']) + ' vs ' + _pct(100.0 * i12['rate_U']) + f"; RD {i12['RD_pp']:+.2f} pp",
         _pct(100.0 * i13['rate_S']) + ' vs ' + _pct(100.0 * i13['rate_U']) + f"; RD {i13['RD_pp']:+.2f} pp"),
        (r'IPW-MAR OR (model / bootstrap 95\% CI)',
         f"{i12['OR_MH']:.3f} " + _ci3(i12['OR_CI95']) + ' ; boot ' + _ci3(b12['OR_CI95_percentile']),
         f"{i13['OR_MH']:.3f} " + _ci3(i13['OR_CI95']) + ' ; boot ' + _ci3(b13['OR_CI95_percentile'])),
        (r'IPW-MAR RD bootstrap 95\% CI (pp) and add-one $P$',
         f"[{b12['RD_CI95_percentile_pp'][0]:+.2f}, {b12['RD_CI95_percentile_pp'][1]:+.2f}]" + r' pp, $P = ' + f"{b12['P_two_sided_bootstrap_add1']:.4f}$",
         f"[{b13['RD_CI95_percentile_pp'][0]:+.2f}, {b13['RD_CI95_percentile_pp'][1]:+.2f}]" + r' pp, $P = ' + f"{b13['P_two_sided_bootstrap_add1']:.4f}$"),
        (r'Shared shift $\alpha \in [-40, 40]$: OR range, max $P$',
         f"OR [{ss12['OR_min_grid']:.3f}, {ss12['OR_max_grid']:.3f}]" + r', max $P = ' + f"{ss12['max_P_unc_grid']:.3f}$",
         f"OR [{ss13['OR_min_grid']:.3f}, {ss13['OR_max_grid']:.3f}]" + r', max $P = ' + f"{ss13['max_P_unc_grid']:.4f}$"),
        (r'Shared shift $\alpha \to +\infty$: OR [95\% CI], $P$',
         _orci3(ss12['limit_alpha_plus_inf_all_missing_nonzero']) + '; ' + _ptex(ss12['limit_alpha_plus_inf_all_missing_nonzero']['P_CM_H_uncorrected']),
         _orci3(ss13['limit_alpha_plus_inf_all_missing_nonzero']) + '; ' + _ptex(ss13['limit_alpha_plus_inf_all_missing_nonzero']['P_CM_H_uncorrected'])),
        (r'Shared shift $\alpha \to +\infty$: crude RD and $P = 0.05$',
         f"RD {ss12['limit_alpha_plus_inf_all_missing_nonzero']['RD_pp']:+.2f} pp" + r'; $P = 0.05$ at $\alpha = ' + f"{ss12['P_eq_0.05_crossings'][0]:.3f}$",
         f"RD {ss13['limit_alpha_plus_inf_all_missing_nonzero']['RD_pp']:+.2f} pp" + r'; $P < 0.05$ for all $\alpha$'),
        (r'Differential $\delta$ (U at MAR): OR $= 1$ at $\delta^*$',
         r'$\delta^* = ' + f"{ds12['delta_star_OR_eq_1']:.3f}" + r'$ (implied mean $' + f"{100.0*ds12['row_at_delta_star_OR_eq_1']['implied_unresolved_S_nonzero_prob']:.2f}" + r'\%$)',
         r'$\delta^* = ' + f"{ds13['delta_star_OR_eq_1']:.3f}" + r'$ (implied mean $' + f"{100.0*ds13['row_at_delta_star_OR_eq_1']['implied_unresolved_S_nonzero_prob']:.2f}" + r'\%$)'),
        (r'Differential $\delta$: $P = 0.05$ at $\delta^*$',
         r'$\delta^* = ' + f"{ds12['delta_P05_boundary_near_MAR']:.3f}" + r'$ (implied mean $' + f"{100.0*ds12['row_at_P05_boundary']['implied_unresolved_S_nonzero_prob']:.2f}" + r'\%$)',
         r'$\delta^* = ' + f"{ds13['delta_P05_boundary_near_MAR']:.3f}" + r'$ (implied mean $' + f"{100.0*ds13['row_at_P05_boundary']['implied_unresolved_S_nonzero_prob']:.2f}" + r'\%$)'),
        (r'Uniform $q_S$: OR $= 1$ boundary (vs $q_{U,\mathrm{MAR}}$)',
         r'$q^*_S = ' + f"{dp12['q_star_OR_eq_1']:.4f}" + r'$ (vs $q_{U,\mathrm{MAR}} = ' + f"{dp12['q_U_mar_overall']:.4f}" + r'$)',
         r'$q^*_S = ' + f"{dp13['q_star_OR_eq_1']:.4f}" + r'$ (vs $q_{U,\mathrm{MAR}} = ' + f"{dp13['q_U_mar_overall']:.4f}" + r'$)'),
        (r'Uniform $q_S$: crude RD $= 0$ boundary',
         r'$q_{\mathrm{RD}} = ' + f"{dp12['q_star_crude_RD_eq_0']:.4f}" + r'$',
         r'$q_{\mathrm{RD}} = ' + f"{dp13['q_star_crude_RD_eq_0']:.4f}" + r'$'),
        (r'Uniform $q_S$: $P = 0.05$ threshold',
         r'$q_{0.05} = ' + f"{dp12['q_P05_boundary_near_MAR']:.4f}" + r'$',
         r'$q_{0.05} = ' + f"{dp13['q_P05_boundary_near_MAR']:.4f}" + r'$'),
        (r'MAR benchmark $q_{S,\mathrm{MAR}}$ vs $q_{U,\mathrm{MAR}}$',
         '$' + f"{dp12['q_S_mar_mean']:.4f}" + r'$ vs $' + f"{dp12['q_U_mar_overall']:.4f}" + r'$',
         '$' + f"{dp13['q_S_mar_mean']:.4f}" + r'$ vs $' + f"{dp13['q_U_mar_overall']:.4f}" + r'$'),
    ]
    lt_body = []
    for r0, r1, r2 in lt_rows:
        ln = r0 + ' & ' + r1 + ' & ' + r2 + r' \\'
        assert ln.count('&') == 2, ln
        assert ln.count('$') % 2 == 0, ln
        assert ln.count('{') == ln.count('}'), ln
        lt_body.append(ln)

    hdr = r'Scenario / quantity & $Lk_{12}$ (pair 1,2) & $Lk_{13}$ (pair 1,3)' + r' \\'
    lt_lines = [
        r'\par\vspace{4pt}\noindent{\small\bfseries Continuation of Table~\ref{tab:strat_m3_Lk} (resolution probability, non-zero prevalence given resolution, and missing-resolution sensitivity across the 10,059-orbit catalogue).}\par\vspace{3pt}',
        r'{\scriptsize\setlength{\tabcolsep}{4pt}',
        r'\begin{longtable}{@{}p{4.8cm}p{5.4cm}p{5.4cm}@{}}',
        r'\toprule',
        hdr,
        r'\midrule',
        r'\endfirsthead',
        r'\toprule',
        hdr,
        r'\midrule',
        r'\endhead',
    ] + lt_body + [
        r'\bottomrule',
        r'\end{longtable}}',
        r'\addtocounter{table}{-1}',
        r'\par',
    ]
    lt_note_parts = [
        r'\noindent{\small Continuation notes: S and U denote linearly stable ($n = 1{,}996$) and unstable ($n = 8{,}063$) orbits. CMH tests stratify on the 20 mass slices and report uncorrected two-sided $P$ values with Woolf 95\% confidence intervals on the OR scale. IPW-MAR fits logistic resolution propensities separately within S and U on 20 mass indicators, $\log_{10}(T)$, energy, $z_0$, and $v_{x,0}$ (L2 penalty 0.5, positivity floor 0.05, Hajek within-cell normalization; stratified bootstrap $B = ',
        str(B_IPW),
        r'$ replicates, seed 20261227; ',
        str(b12['count_OR_ge_1']),
        r' of ',
        str(B_IPW),
        r' bootstrap OR replicates are $\ge 1$ for either pair). Pattern-mixture shifts use $\mathrm{logit}\,p_{g,h,\mathrm{miss}} = \mathrm{logit}\,p_{g,h,\mathrm{obs}} + \alpha_g$ (MAR at $\alpha_g = 0$) for shared shifts $\alpha_S = \alpha_U = \alpha$ and differential shifts $\alpha_S = \delta$, $\alpha_U = 0$; the uniform-$q_S$ model holds U at its stratum MAR rate and assigns unresolved S orbits a common probability $q_S$ across strata. This sensitivity block reports its own unadjusted $P$ values and 95\% intervals separately from the core BH family ($m = 12$). Source: \texttt{selection\_sensitivity\_stats.json} and \texttt{census\_full.parquet}.}\par\vspace{4pt}',
    ]
    lt_tex = '\n'.join(lt_lines) + '\n' + ''.join(lt_note_parts) + '\n'

    p1 = (
        r'\subsection{Resolution mechanism and missing-not-at-random sensitivity}' + '\n'
        + r"Resolution rates and pair-resolved prevalences are distinct estimands and are reported separately. Across the full catalogue ($n_{S} = 1{,}996$, $n_{U} = 8{,}063$), pair-resolution probabilities in S versus U are "
        + _pct(g12['S_pct']) + r' versus ' + _pct(g12['U_pct']) + r' for pair $(1,2)$ ($m_3$-stratified OR '
        + _orci3(g12) + ', ' + _ptex(g12['P_CM_H_uncorrected']) + '), '
        + _pct(g13['S_pct']) + r' versus ' + _pct(g13['U_pct']) + r' for pair $(1,3)$ (OR ' + _orci3(g13) + ', ' + _ptex(g13['P_CM_H_uncorrected']) + '), '
        + _pct(g23['S_pct']) + r' versus ' + _pct(g23['U_pct']) + r' for pair $(2,3)$, and '
        + _pct(ga3['S_pct']) + r' versus ' + _pct(ga3['U_pct'])
        + r' for all three pairs jointly. U-classified orbits resolve more often on every pair, so pair-resolved cohorts retain a larger fraction of U than of S. Within pair-resolved cohorts, $m_3$-adjusted non-zero prevalence is lower in S for $Lk_{13}$ (common OR '
        + f"{cc13['OR_MH']:.4f}" + r', Woolf 95\% CI ' + _ci3(cc13['OR_CI95']) + ', ' + _ptex(cc13['P_CM_H_uncorrected']) + ', from $'
        + f"{obs['Lk13']['kS']:,}/{obs['Lk13']['rS']:,}" + r'$ versus $'
        + f"{obs['Lk13']['kU']:,}/{obs['Lk13']['rU']:,}" + r'$) and for $Lk_{12}$ (common OR '
        + f"{cc12['OR_MH']:.4f}" + r', 95\% CI ' + _ci3(cc12['OR_CI95']) + ', ' + _ptex(cc12['P_CM_H_uncorrected'])
        + r'). Imputing 0 or 1 uniformly to all unresolved orbits yields overlapping overall non-zero bounds ('
        + _pct(obs['Lk13']['bS_lo']) + r'--' + _pct(obs['Lk13']['bS_hi']) + r' in S versus '
        + _pct(obs['Lk13']['bU_lo']) + r'--' + _pct(obs['Lk13']['bU_hi'])
        + r' in U for $Lk_{13}$); we therefore model the resolution mechanism directly in three ways.' + '\n\n'
    )

    p2 = (
        r'\textbf{(1) Propensity weighting under MAR.} Resolution propensities were modelled separately in S and U as logistic functions of 20 mass-slice indicators, $\log_{10}(T)$, energy, $z_0$, and $v_{x,0}$ (all defined before integration with zero missing values; L2 penalty 0.5, positivity floor $\hat p \ge 0.05$, Hajek weights normalized to group-mass cell counts). For $Lk_{13}$, weighted non-zero prevalence is '
        + _pct(100.0 * i13['rate_S']) + r' in S versus ' + _pct(100.0 * i13['rate_U']) + r' in U (weighted OR '
        + f"{i13['OR_MH']:.4f}" + r', model 95\% CI ' + _ci3(i13['OR_CI95']) + r', bootstrap percentile 95\% CI ' + _ci3(b13['OR_CI95_percentile'])
        + r' from $B = ' + str(B_IPW) + r'$ stratum-cell resamples with seed 20261227; RD $= ' + f"{i13['RD_pp']:+.2f}" + r'$ percentage points, bootstrap 95\% CI $['
        + f"{b13['RD_CI95_percentile_pp'][0]:+.2f}, {b13['RD_CI95_percentile_pp'][1]:+.2f}" + r']$ pp; add-one bootstrap $P = '
        + f"{b13['P_two_sided_bootstrap_add1']:.4f}" + r'$ with $' + f"{b13['count_OR_ge_1']}/{b13['valid_reps']}" + r'$ replicates having OR $\ge 1$). For $Lk_{12}$, weighted OR is '
        + f"{i12['OR_MH']:.4f}" + r' (bootstrap 95\% CI ' + _ci3(b12['OR_CI95_percentile']) + ', add-one $P = '
        + f"{b12['P_two_sided_bootstrap_add1']:.4f}" + r'$).' + '\n\n'
    )

    p3 = (
        r'\textbf{(2) Pattern-mixture tipping points.} Writing $\mathrm{logit}\,p_{g,h,\mathrm{miss}} = \mathrm{logit}\,p_{g,h,\mathrm{obs}} + \alpha_g$ separates shared shifts ($\alpha_{S} = \alpha_{U} = \alpha$) from differential shifts in S alone ($\alpha_{U} = 0$, $\alpha_{S} = \delta$). Under shared shifts on $\alpha \in [-40, 40]$ ($8{,}001$-point grid plus analytic limits $\alpha \to \pm\infty$), $Lk_{13}$ keeps OR $< 1$ and uncorrected CMH $P < 0.05$ everywhere: OR spans $['
        + f"{ss13['OR_min_grid']:.4f}, {ss13['OR_max_grid']:.4f}" + r']$ with maximum $P = ' + f"{ss13['max_P_unc_grid']:.4f}"
        + r'$, and at $\alpha \to +\infty$ (every unresolved orbit imputed non-zero) OR $= '
        + f"{ss13['limit_alpha_plus_inf_all_missing_nonzero']['OR_MH']:.4f}" + r'$ (95\% CI ' + _ci3(ss13['limit_alpha_plus_inf_all_missing_nonzero']['OR_CI95']) + ', '
        + _ptex(ss13['limit_alpha_plus_inf_all_missing_nonzero']['P_CM_H_uncorrected']) + r') with crude RD $= '
        + f"{ss13['limit_alpha_plus_inf_all_missing_nonzero']['RD_pp']:+.2f}" + r'$ percentage points. For $Lk_{12}$, shared shifts preserve OR $< 1$ up to the limit OR $= '
        + f"{ss12['limit_alpha_plus_inf_all_missing_nonzero']['OR_MH']:.4f}" + r'$ and cross uncorrected $P = 0.05$ at $\alpha = '
        + f"{ss12['P_eq_0.05_crossings'][0]:.3f}" + r'$ (crude RD $= 0$ at $\alpha = ' + f"{ss12['RD_eq_0_crossings'][0]:.3f}" + r'$). Under differential S-only shifts with U held at MAR, $Lk_{13}$ OR $< 1$ holds for every $\delta < '
        + f"{ds13['delta_star_OR_eq_1']:.4f}" + r'$: reaching OR $= 1$ requires an implied mean unresolved-S non-zero probability of '
        + _pct(100.0 * ds13['row_at_delta_star_OR_eq_1']['implied_unresolved_S_nonzero_prob']) + r" compared with U's unresolved MAR rate of "
        + _pct(100.0 * ds13['row_at_delta_star_OR_eq_1']['implied_unresolved_U_nonzero_prob']) + r', while uncorrected $P < 0.05$ holds for $\delta < '
        + f"{ds13['delta_P05_boundary_near_MAR']:.4f}" + r'$ (implied unresolved-S probability '
        + _pct(100.0 * ds13['row_at_P05_boundary']['implied_unresolved_S_nonzero_prob'])
        + r'). In the uniform-$q_S$ parameterization ($q_{S,\mathrm{MAR}} = '
        + f"{dp13['q_S_mar_mean']:.4f}" + r'$ at MAR versus $q_{U,\mathrm{MAR}} = ' + f"{dp13['q_U_mar_overall']:.4f}" + r'$ for U), OR $= 1$ is reached only at $q_S = '
        + f"{dp13['q_star_OR_eq_1']:.4f}" + r'$ (above ' + "U's" + r' MAR benchmark), and crude RD $= 0$ at $q_S = '
        + f"{dp13['q_star_crude_RD_eq_0']:.4f}" + r'$. For $Lk_{12}$ the corresponding uniform-$q_S$ boundaries are $q^*_S = '
        + f"{dp12['q_star_OR_eq_1']:.4f}" + r'$ for OR $= 1$ and $q_S = ' + f"{dp12['q_star_crude_RD_eq_0']:.4f}" + r'$ for crude RD $= 0$ (MAR benchmarks $q_{S,\mathrm{MAR}} = '
        + f"{dp12['q_S_mar_mean']:.4f}" + r'$, $q_{U,\mathrm{MAR}} = ' + f"{dp12['q_U_mar_overall']:.4f}" + r'$). Under differential logit shifts $\delta$ in S only, $Lk_{12}$ keeps uncorrected $P < 0.05$ up to $\delta = '
        + f"{ds12['delta_P05_boundary_near_MAR']:.4f}" + r'$ (implied mean unresolved-S probability ' + _pct(100.0 * ds12['row_at_P05_boundary']['implied_unresolved_S_nonzero_prob'])
        + r') and OR $< 1$ up to $\delta = ' + f"{ds12['delta_star_OR_eq_1']:.4f}" + r'$ (implied mean '
        + _pct(100.0 * ds12['row_at_delta_star_OR_eq_1']['implied_unresolved_S_nonzero_prob']) + r' versus U MAR '
        + _pct(100.0 * ds12['row_at_delta_star_OR_eq_1']['implied_unresolved_U_nonzero_prob'])
        + r'); its crude RD reaches 0 already at $\delta = ' + f"{ds12['delta_star_crude_RD_eq_0']:.4f}" + r'$ (implied mean '
        + _pct(100.0 * ds12['row_at_delta_star_RD_eq_0']['implied_unresolved_S_nonzero_prob']) + r'), where the $m_3$-stratified CMH OR remains '
        + f"{ds12['row_at_delta_star_RD_eq_0']['OR_MH']:.3f}" + r' with ' + _ptex(ds12['row_at_delta_star_RD_eq_0']['P_CM_H_uncorrected'])
        + r', showing that mass stratification sustains the prevalence contrast beyond crude-rate equalization.' + '\n\n'
    )

    def _kpair(k1, n1, k2, n2):
        return f'${k1}/{n1}$ versus ${k2}/{n2}$'

    _m_all = _kpair(PALL['S_unresolved']['modal12_nonzero_k'], PALL['S_unresolved']['modal12_nonzero_n'],
                    PALL['U_unresolved']['modal12_nonzero_k'], PALL['U_unresolved']['modal12_nonzero_n'])
    _m_13 = _kpair(P13['S_unresolved']['modal12_nonzero_k'], P13['S_unresolved']['modal12_nonzero_n'],
                   P13['U_unresolved']['modal12_nonzero_k'], P13['U_unresolved']['modal12_nonzero_n'])
    _lp_all = _kpair(PALL['S_unresolved']['Lperp_nonzero_k'], PALL['S_unresolved']['Lperp_nonzero_n'],
                     PALL['U_unresolved']['Lperp_nonzero_k'], PALL['U_unresolved']['Lperp_nonzero_n'])
    _lp_13 = _kpair(P13['S_unresolved']['Lperp_nonzero_k'], P13['S_unresolved']['Lperp_nonzero_n'],
                    P13['U_unresolved']['Lperp_nonzero_k'], P13['U_unresolved']['Lperp_nonzero_n'])
    _mpct_s = _pct(100.0 * PALL['S_unresolved']['modal12_nonzero_k'] / PALL['S_unresolved']['modal12_nonzero_n'])
    _mpct_u = _pct(100.0 * PALL['U_unresolved']['modal12_nonzero_k'] / PALL['U_unresolved']['modal12_nonzero_n'])
    p4 = (
        r'\textbf{(3) Independent multi-view projection audit on unresolved orbits.} '
        r'In the 840-row multi-view audit (\texttt{Table\_S3\_phantom\_audit\_840.csv}, $280$ rows per pair), '
        r'modal projected linking values are non-zero on unresolved S versus unresolved U rows in ratios ' + _m_all
        + ' (' + _mpct_s + ' versus ' + _mpct_u + r'), and on pair $(1,3)$ specifically ' + _m_13 + '. '
        r'Restricting to the pair-perpendicular direction $L_{\perp}$ gives unresolved-S versus unresolved-U non-zero ratios '
        + _lp_all + ' pooled and ' + _lp_13 + r' on pair $(1,3)$. '
        r'$L_{\perp}$ denominators count rows with a defined $L_{\perp}$ value, and modal denominators count rows with a defined modal integer (non-degenerate viewing set); the two denominators differ slightly on degenerate-view rows. '
        r'On resolved audit rows, modal projection integers equal the certified census integers on $'
        + str(n_modal_eq) + '/' + str(n_res_audit) + r'$ (100\%). '
        r'On all $' + str(n_nd) + r'$ rows with non-degenerate multi-direction viewing sets, every valid viewing direction yields the same integer (modal fraction $= 1.0$ and \texttt{n\_unique\_proj\_int} $= 1$ on all '
        + str(n_nd) + '/' + str(n_nd) + '). '
        r'Unresolved S orbits thus carry lower non-zero projection linking than unresolved U orbits in this independent geometric audit, matching the direction observed among pair-resolved orbits. '
        r'Audit rates describe the audited subset and stand alongside the census estimands. All estimates and tipping boundaries are collected in the continuation of Table~\ref{tab:strat_m3_Lk} below.' + '\n\n'
    )

    out = p1 + p2 + p3 + p4 + lt_tex
    for ln in out.splitlines():
        assert ln.count('$') % 2 == 0, ('odd $', ln[:160], ln.count('$'))
        i = 0
        while True:
            j = ln.find('%', i)
            if j < 0:
                break
            nb = 0
            k = j - 1
            while k >= 0 and ln[k] == '\\':
                nb += 1
                k -= 1
            assert nb % 2 == 1, ('unescaped %', ln[max(0, j-30):j+10])
            i = j + 1
    assert out.count('{') == out.count('}'), 'global brace imbalance'
    assert '20/32' not in out and '-999999' not in out and 'confirmatory' not in out.lower()
    return out


def o2_control_para(C, O2):
    b1, b2, b3 = O2['bodies']
    r_o2 = C[(C['label'] == 'O2(1.0)') & (np.abs(C['m3'] - 1.0) < 1e-9)]
    assert len(r_o2) == 1
    r_o2 = r_o2.iloc[0]
    assert bool(r_o2['ok12']) and int(r_o2['L12']) == 0 and (not bool(r_o2['ok13'])) and (not bool(r_o2['ok23']))
    oid = int(r_o2['orbit_id'])
    dlb12 = float(r_o2['dlb12'])
    dlb13 = float(r_o2['dlb13'])
    dlb23 = float(r_o2['dlb23'])
    exs = [b1['continuous_flow_max_excess_over_E_endindexed'], b2['continuous_flow_max_excess_over_E_endindexed'], b3['continuous_flow_max_excess_over_E_endindexed']]
    frs = [100.0 * b1['continuous_flow_frac_exceeding_E_endindexed'], 100.0 * b2['continuous_flow_frac_exceeding_E_endindexed'], 100.0 * b3['continuous_flow_frac_exceeding_E_endindexed']]
    med_hi = max(b1['segment_flow_median_dist_over_E'], b2['segment_flow_median_dist_over_E'], b3['segment_flow_median_dist_over_E'])
    med_lo = min(b1['segment_flow_median_dist_over_E'], b2['segment_flow_median_dist_over_E'], b3['segment_flow_median_dist_over_E'])
    seg_ex = max(b1['segment_flow_max_excess_over_E_endindexed'], b2['segment_flow_max_excess_over_E_endindexed'], b3['segment_flow_max_excess_over_E_endindexed'])

    parts = [
        r'\textbf{Empirical test of envelope E against continuous ODE flow (O2(1.0) close-approach control).} On census orbit O2(1.0) at $m_3 = 1$ (linear stability U, orbit identifier ',
        str(oid),
        r', multiple-shooting residual $\mathrm{mrn\_ms} = ',
        f"{O2['mrn_ms']:.4e}",
        r'$, $K_{\mathrm{ms}} = ' + str(O2['K_ms']) + r'$, period $T = ',
        f"{O2['T']:.10f}",
        r'$, chord tolerance $\mathrm{tol} = ',
        f"{O2['tol_coarse']:.1e}",
        r'$, polyline vertex count $',
        str(O2['Npoly']),
        r'$, maximum seam mismatch $',
        f"{O2['seam_max']:.3e}",
        r'$), the two-tier gates resolve pair $(1,2)$ with $Lk_{12} = 0$ ($\mathrm{dlb}_{12} = ',
        f'{dlb12:.4f}',
        r'$), whereas pairs $(1,3)$ and $(2,3)$ are unresolved ($Lk_{13}$ and $Lk_{23}$ unresolved; $\mathrm{dlb}_{13} = ',
        f'{dlb13:.3e}',
        r'$ and $\mathrm{dlb}_{23} = ',
        f'{dlb23:.3e}',
        r'$, just below the fine-tier margin threshold): this orbit sits directly on the envelope boundary and is the sharpest test of band coverage. For each body trajectory independently of pairwise linking gates, we compared band envelope E against two reference flows: (a) a single continuous DOP853 reference trajectory ($\mathrm{rtol} = 10^{-13}$, $\mathrm{atol} = 10^{-15}$) sampled at $200{,}000$ points with the same end-of-subinterval indexing gave maximum envelope excess $E_{\mathrm{cont}}(t) - \mathrm{band}(t)$ of ',
        f'{exs[0]:.3e}',
        r', ',
        f'{exs[1]:.3e}',
        r', and ',
        f'{exs[2]:.3e}',
        r' for bodies $1$--$3$, occurring on ',
        f'{frs[0]:.3f}',
        r'\%, ',
        f'{frs[1]:.3f}',
        r'\%, and ',
        f'{frs[2]:.4f}',
        r'\% of points; and (b) segment-wise flows re-initialized from each polyline chord start point gave 0\% envelope excess (maximum excess ',
        f'{seg_ex:.3e}',
        r', all negative; median distance-to-$E$ ratios ',
        f'{med_lo:.3f}',
        r'--',
        f'{med_hi:.3f}',
        r'). Envelope E thus acts as a quantitatively calibrated separation band for the curve-margin statistic $\mathrm{lb}$: sub-chord Hermite deviations measured from local segment starts remain strictly inside the $2\cdot\mathrm{dm}$ band, and piecewise-versus-continuous drift stays below ',
        f'{max(exs):.2e}',
        r' (exceeding $E$ on at most ',
        f'{max(frs):.4f}',
        r'\% of samples on any body). \textbf{Gate parameter sets:} census two-tier resolution uses $\mathrm{tol}_{\mathrm{coarse}} = 2\times10^{-5}$, $\mathrm{tol}_{\mathrm{fine}} = 3\times10^{-6}$, $\mathrm{margin}_1 = 5\times10^{-6}$, and $\mathrm{margin}_2 = 5\times10^{-8}$, whereas the 48-interval continuation uses $\mathrm{tol}_{\mathrm{coarse}} = 10^{-5}$, $\mathrm{tol}_{\mathrm{fine}} = 2\times10^{-6}$, $\mathrm{margin}_1 = 2\times10^{-6}$, and $\mathrm{margin}_2 = 10^{-7}$ (Table~\ref{tab:cert_rules}); each analysis applies its stated parameter set throughout.\par',
    ]
    out = ''.join(parts)
    assert out.count('{') == out.count('}') and out.count('$') % 2 == 0 and '-999999' not in out
    return out


def s26_bh_tail(bhf):
    q12 = bhf['ve_m2']['q_L12']
    q13 = bhf['ve_m2']['q_L13']
    return (
        rf"Benjamini--Hochberg $q$ values use four non-overlapping test families fixed in the analysis code: the core prevalence and signed-null family ($m = 12$: the $6$ pair-resolved-cohort tests in main-text Table 1 and the $6$ parallel tests on the $3{{,}}515$ three-pair-resolved orbits, with $q$ values $1.78\times10^{{-6}}$, $2.04\times10^{{-17}}$, $1.57\times10^{{-5}}$, $2.21\times10^{{-9}}$, $5.97\times10^{{-94}}$, $4.71\times10^{{-90}}$ and $0.2787$, $1.90\times10^{{-8}}$, $0.6497$, $0.0175$, $1.90\times10^{{-8}}$, $2.27\times10^{{-88}}$, respectively); the hurdle non-zero Mann--Whitney family ($m = 2$: Lk$_{{12}}$ $P = 0.00192$, $q = 0.00384$ and Lk$_{{13}}$ $P = 0.6335$, $q = 0.6335$); the conditional non-zero van Elteren amplitude family ($m = 2$: $q_{{m=2}} = {q12:.2e}$ and $q_{{m=2}} = {q13:.2e}$); and the phantom orbit-cluster bootstrap family ($m = 3$, Table~\ref{{tab:phantom_m3}}). CMH and van Elteren tests report two-sided unadjusted $P$ values alongside BH-adjusted $q$ values of their stated family, and bootstrap procedures report 95\% percentile intervals."
    )
