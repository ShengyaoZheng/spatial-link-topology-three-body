import os
import json
import math
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import chi2 as chi2dist
from scipy.optimize import brentq
from statsmodels.stats.contingency_tables import StratifiedTable

from _pkg_paths import in_res, in_sub, out_dir

Z95 = 1.959963984540054


def cmh_arrays(tables):
    arr = np.array(tables, dtype=float)
    if arr.ndim == 2 and arr.shape[-1] == 4:
        arr = arr.reshape(arr.shape[0], 2, 2)[None, ...]
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr.reshape(arr.shape[0], arr.shape[1], 2, 2)
    elif arr.ndim == 3 and arr.shape[1] == 2:
        arr = arr[None, ...]
    a = arr[:, :, 0, 0]
    b = arr[:, :, 0, 1]
    c = arr[:, :, 1, 0]
    d = arr[:, :, 1, 1]
    n_raw = a + b + c + d
    n = np.where(n_raw > 1e-12, n_raw, 1.0)
    nm1 = np.where(n_raw > 1e-12, n - 1.0, 1.0)
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    ad = a * d
    bc = b * c
    adns = np.sum(ad / n, axis=-1)
    bcns = np.sum(bc / n, axis=-1)
    lor = adns / bcns
    apd = a + d
    lor_va = np.sum(apd * ad / (n * n), axis=-1) / (adns * adns)
    mid = apd * bc / (n * n) + (1.0 - apd / n) * (ad / n)
    lor_va = lor_va + np.sum(mid, axis=-1) / (adns * bcns) + np.sum((1.0 - apd / n) * bc / n, axis=-1) / (bcns * bcns)
    lor_va = 0.5 * np.maximum(lor_va, 1e-300)
    se = np.sqrt(lor_va)
    lo = np.exp(np.log(lor) - Z95 * se)
    hi = np.exp(np.log(lor) + Z95 * se)
    chi_stat = (np.abs(np.sum(a - r1 * c1 / n, axis=-1)) ** 2) / np.sum(r1 * c1 * r2 * c2 / (n * n * nm1), axis=-1)
    pval = chi2dist.sf(chi_stat, 1)
    return lor, lo, hi, chi_stat, pval


def cmh_one(tabs):
    lor, lo, hi, cs, pv = cmh_arrays(np.array(tabs, dtype=float)[None, ...])
    return {'OR_MH': float(lor[0]), 'OR_CI95': [float(lo[0]), float(hi[0])], 'P_CM_H_uncorrected': float(pv[0]), 'chi2_uncorrected': float(cs[0])}


def verify_against_statsmodels(df):
    S = (df['stability'].values == 'S')
    m3 = df['m3'].values
    m3_vals = sorted(np.round(np.unique(m3), 6).tolist())
    for okc, lc in [('ok12', 'L12'), ('ok13', 'L13')]:
        r = df[okc].fillna(False).values
        nz = (df[lc].values != 0) & (df[lc].values != -999999)
        tabs = []
        for mv in m3_vals:
            msk = np.abs(m3 - mv) < 1e-6
            tabs.append([int((r & S & msk & nz).sum()), int((r & S & msk & ~nz).sum()), int((r & ~S & msk & nz).sum()), int((r & ~S & msk & ~nz).sum())])
        ours = cmh_one(tabs)
        sm_arr = np.array(tabs, dtype=float).reshape(len(tabs), 2, 2).transpose(1, 2, 0)
        st = StratifiedTable(sm_arr, shift_zeros=False)
        lo_s, hi_s = st.oddsratio_pooled_confint()
        assert abs(ours['OR_MH'] - float(st.oddsratio_pooled)) < 1e-12
        assert abs(ours['OR_CI95'][0] - float(lo_s)) < 1e-10 and abs(ours['OR_CI95'][1] - float(hi_s)) < 1e-10
        assert abs(ours['P_CM_H_uncorrected'] - float(st.test_null_odds(correction=False).pvalue)) < 1e-15


def fit_logistic_irls(Xb, y, lam=0.5):
    beta = np.zeros(Xb.shape[1])
    pen = np.ones(Xb.shape[1])
    pen[0] = 1e-6
    for _ in range(80):
        eta = np.clip(Xb @ beta, -35.0, 35.0)
        p = np.clip(expit(eta), 1e-12, 1.0 - 1e-12)
        w = p * (1.0 - p)
        g = Xb.T @ (y - p) - lam * pen * beta
        H = (Xb.T * w) @ Xb + np.diag(lam * pen)
        step = np.linalg.solve(H, g)
        mx = float(np.max(np.abs(step)))
        if mx > 2.0:
            step = step * (2.0 / mx)
        ll0 = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) - 0.5 * lam * np.sum(pen * beta ** 2))
        ss = 1.0
        for _ls in range(10):
            bn = beta + ss * step
            pn = np.clip(expit(np.clip(Xb @ bn, -35.0, 35.0)), 1e-12, 1.0 - 1e-12)
            lln = float(np.sum(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn)) - 0.5 * lam * np.sum(pen * bn ** 2))
            if lln >= ll0 - 1e-11:
                beta = bn
                break
            ss *= 0.5
        if mx * ss < 1e-8:
            break
    return beta


def run_pair_resolution_sensitivity(df):
    S = (df['stability'].values == 'S')
    m3 = df['m3'].values
    m3_vals = sorted(np.round(np.unique(m3), 6).tolist())
    n_str = len(m3_vals)

    res_out = {}
    for subset_name, base_mask in [('full_catalogue_10059', np.ones(len(df), dtype=bool)), ('curve_certified_9882', df['ok_curve'].values.astype(bool))]:
        idx_sub = np.where(base_mask)[0]
        S_sub = S[idx_sub]
        m3_sub = m3[idx_sub]
        dsub = df.iloc[idx_sub].reset_index(drop=True)
        entry = {'n_S': int(S_sub.sum()), 'n_U': int((~S_sub).sum()), 'n_total': int(len(idx_sub)), 'gates': {}, 'complete_case_nonzero': {}, 'pattern_mixture': {}}

        for gkey, okc, lc in [('Lk12', 'ok12', 'L12'), ('Lk13', 'ok13', 'L13'), ('Lk23', 'ok23', 'L23'), ('all3', 'ok_all3', 'L13')]:
            r = dsub[okc].fillna(False).values
            tabs = []
            for mv in m3_vals:
                msk = np.abs(m3_sub - mv) < 1e-6
                tabs.append([int((r & S_sub & msk).sum()), int((~r & S_sub & msk).sum()), int((r & ~S_sub & msk).sum()), int((~r & ~S_sub & msk).sum())])
            d = cmh_one(tabs)
            ks = sum(t[0] for t in tabs); ns = ks + sum(t[1] for t in tabs)
            ku = sum(t[2] for t in tabs); nu = ku + sum(t[3] for t in tabs)
            d.update({'S_k': ks, 'S_n': ns, 'S_pct': 100.0 * ks / ns, 'U_k': ku, 'U_n': nu, 'U_pct': 100.0 * ku / nu, 'unresolved_S_n': ns - ks, 'unresolved_U_n': nu - ku})
            entry['gates'][gkey] = d

        for lk, okc, lc in [('Lk12', 'ok12', 'L12'), ('Lk13', 'ok13', 'L13')]:
            r = dsub[okc].fillna(False).values
            nz = ((dsub[lc].values != 0) & (dsub[lc].values != -999999))
            tabs_cc = []
            cells = []
            for mv in m3_vals:
                msk = np.abs(m3_sub - mv) < 1e-6
                ns = int((msk & S_sub).sum()); nu = int((msk & ~S_sub).sum())
                rs = int((msk & S_sub & r).sum()); ru = int((msk & ~S_sub & r).sum())
                ks = int((msk & S_sub & r & nz).sum()); ku = int((msk & ~S_sub & r & nz).sum())
                cells.append((ns, nu, rs, ru, ks, ku))
                if rs + ru > 1:
                    tabs_cc.append([ks, rs - ks, ku, ru - ku])
            cc = cmh_one(tabs_cc)
            cc['observed_rate_S_pct'] = 100.0 * sum(ck[4] for ck in cells) / sum(ck[2] for ck in cells)
            cc['observed_rate_U_pct'] = 100.0 * sum(ck[5] for ck in cells) / sum(ck[3] for ck in cells)
            cc['observed_R_12_13_note'] = 'fractional imputation preserves stratum margins ns, nu'
            entry['complete_case_nonzero'][lk] = cc

            arr_cells = np.array(cells, dtype=float)
            ns_a, nu_a, rs_a, ru_a, ks_a, ku_a = arr_cells.T
            p_s_obs = np.where(rs_a > 0, ks_a / np.maximum(rs_a, 1.0), sum(ks_a) / sum(rs_a))
            p_u_obs = np.where(ru_a > 0, ku_a / np.maximum(ru_a, 1.0), sum(ku_a) / sum(ru_a))
            ls_obs = logit(np.clip(p_s_obs, 1e-9, 1.0 - 1e-9))
            lu_obs = logit(np.clip(p_u_obs, 1e-9, 1.0 - 1e-9))
            w_s_u = ns_a - rs_a
            w_u_u = nu_a - ru_a
            p_u_obs_weighted = float((w_u_u * p_u_obs).sum() / w_u_u.sum())

            def pm_eval_batch(alpha_S_vec, alpha_U_vec):
                aS = np.asarray(alpha_S_vec, dtype=float).reshape(-1, 1)
                aU = np.asarray(alpha_U_vec, dtype=float).reshape(-1, 1)
                ps_m = expit(ls_obs[None, :] + aS)
                pu_m = expit(lu_obs[None, :] + aU)
                es = ks_a[None, :] + w_s_u[None, :] * ps_m
                eu = ku_a[None, :] + w_u_u[None, :] * pu_m
                tabs_b = np.stack([
                    np.stack([es, ns_a[None, :] - es], axis=-1),
                    np.stack([eu, nu_a[None, :] - eu], axis=-1),
                ], axis=-2)
                lor, lo, hi, cs, pv = cmh_arrays(tabs_b)
                rate_s = es.sum(axis=1) / ns_a.sum()
                rate_u = eu.sum(axis=1) / nu_a.sum()
                # unresolved-weighted missing non-zero probabilities
                pms_s_w = (w_s_u[None, :] * ps_m).sum(axis=1) / w_s_u.sum()
                pms_u_w = (w_u_u[None, :] * pu_m).sum(axis=1) / w_u_u.sum()
                out_list = []
                for i in range(len(lor)):
                    out_list.append({
                        'OR_MH': float(lor[i]), 'OR_CI95': [float(lo[i]), float(hi[i])], 'P_CM_H_uncorrected': float(pv[i]),
                        'rate_S': float(rate_s[i]), 'rate_U': float(rate_u[i]), 'RD_pp': float(100.0 * (rate_s[i] - rate_u[i])),
                        'implied_unresolved_S_nonzero_prob': float(pms_s_w[i]), 'implied_unresolved_U_nonzero_prob': float(pms_u_w[i]),
                        'alpha_S': float(np.asarray(alpha_S_vec).reshape(-1)[i]), 'alpha_U': float(np.asarray(alpha_U_vec).reshape(-1)[i]),
                    })
                return out_list

            def eval_scalar(aS, aU):
                return pm_eval_batch([aS], [aU])[0]

            def exact_limit(p_s_fill, p_u_fill):
                es = ks_a + w_s_u * p_s_fill
                eu = ku_a + w_u_u * p_u_fill
                tabs = [[[es[k], ns_a[k] - es[k]], [eu[k], nu_a[k] - eu[k]]] for k in range(n_str)]
                st = cmh_one(tabs)
                st['rate_S'] = float(es.sum() / ns_a.sum()); st['rate_U'] = float(eu.sum() / nu_a.sum())
                st['RD_pp'] = 100.0 * (st['rate_S'] - st['rate_U'])
                st['implied_unresolved_S_nonzero_prob'] = float(p_s_fill); st['implied_unresolved_U_nonzero_prob'] = float(p_u_fill)
                return st

            sh_grid = np.linspace(-40.0, 40.0, 8001)
            sh_rows = pm_eval_batch(sh_grid, sh_grid)
            sh_ors = np.array([x['OR_MH'] for x in sh_rows]); sh_ps = np.array([x['P_CM_H_uncorrected'] for x in sh_rows]); sh_rd = np.array([x['RD_pp'] for x in sh_rows])

            def find_crossings(g, vals, lev):
                xs = []
                for i in range(len(vals) - 1):
                    v0 = vals[i] - lev; v1 = vals[i + 1] - lev
                    if (v0 <= 0.0 <= v1) or (v1 <= 0.0 <= v0):
                        t = 0.0 if v1 == v0 else -v0 / (v1 - v0)
                        xs.append(float(g[i] + t * (g[i + 1] - g[i])))
                return xs

            ds_grid = np.linspace(-8.0, 8.0, 16001)
            ds_rows = pm_eval_batch(ds_grid, np.zeros_like(ds_grid))
            ds_or_cross = find_crossings(ds_grid, [x['OR_MH'] for x in ds_rows], 1.0)
            ds_rd_cross = find_crossings(ds_grid, [x['RD_pp'] for x in ds_rows], 0.0)

            delta_star_or = float(brentq(lambda d: eval_scalar(d, 0.0)['OR_MH'] - 1.0, -5.0, 6.0))
            delta_star_rd = float(brentq(lambda d: eval_scalar(d, 0.0)['RD_pp'], -5.0, 6.0))
            row_at_star_or = eval_scalar(delta_star_or, 0.0)
            row_at_star_rd = eval_scalar(delta_star_rd, 0.0)
            # P=0.05 boundary on lower side of delta_star_or (direction-preserving significance limit)
            def p_minus(d):
                return eval_scalar(d, 0.0)['P_CM_H_uncorrected'] - 0.05
            if p_minus(0.0) < 0 and p_minus(delta_star_or) > 0:
                d_p05 = float(brentq(p_minus, -10.0, delta_star_or))
            else:
                d_p05 = float('nan')
            row_p05 = eval_scalar(d_p05, 0.0) if np.isfinite(d_p05) else None

            entry['pattern_mixture'][lk] = {
                'model_definition': 'Within each m3 stratum h and group g, logit(p_{g,h,miss}) = logit(p_{g,h,obs}) + alpha_g, so unresolved non-zero odds are exp(alpha_g) times resolved odds; observed stratum probabilities p_{g,h,obs} are computed from observed non-zero rates with pooled group rate where group resolved count is zero, and clipped to [1e-9, 1-1e-9] before logit transform (so logit-shift model at alpha=0 imputes 1e-9 rather than exact 0 in boundary strata). Expected 2x2 counts imputed deterministically; MH OR, Robins-Breslow-Greenland CI, and uncorrected CMH score P computed identically to complete-case CMH.',
                'shared_shift': {
                    'grid_range_alpha': [-40.0, 40.0], 'grid_n': len(sh_grid),
                    'OR_min_grid': float(sh_ors.min()), 'OR_max_grid': float(sh_ors.max()),
                    'max_P_unc_grid': float(sh_ps.max()), 'min_P_unc_grid': float(sh_ps.min()),
                    'OR_eq_1_crossings': find_crossings(sh_grid, sh_ors, 1.0),
                    'P_eq_0.05_crossings': find_crossings(sh_grid, sh_ps, 0.05),
                    'RD_eq_0_crossings': find_crossings(sh_grid, sh_rd, 0.0),
                    'limit_alpha_minus_inf_all_missing_zero': exact_limit(0.0, 0.0),
                    'limit_alpha_plus_inf_all_missing_nonzero': exact_limit(1.0, 1.0),
                    'rows_at_alpha': {str(a): eval_scalar(a, a) for a in [-6.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]},
                },
                'differential_S_shift_U_MAR': {
                    'delta_star_OR_eq_1': delta_star_or, 'row_at_delta_star_OR_eq_1': row_at_star_or,
                    'delta_star_crude_RD_eq_0': delta_star_rd, 'row_at_delta_star_RD_eq_0': row_at_star_rd,
                    'delta_P05_boundary_near_MAR': (float(d_p05) if np.isfinite(d_p05) else None), 'row_at_P05_boundary': row_p05,
                    'limit_delta_minus_inf': exact_limit(0.0, 0.0),
                },
            }
            # exact U-MAR (alpha_U=0) with S all missing non-zero (p_s_fill=1):
            eu_u_mar = ku_a + w_u_u * p_u_obs
            es1 = ks_a + w_s_u * 1.0
            st_dplus = cmh_one([[[es1[k], ns_a[k] - es1[k]], [eu_u_mar[k], nu_a[k] - eu_u_mar[k]]] for k in range(n_str)])
            st_dplus['rate_S'] = float(es1.sum() / ns_a.sum()); st_dplus['rate_U'] = float(eu_u_mar.sum() / nu_a.sum())
            st_dplus['RD_pp'] = 100.0 * (st_dplus['rate_S'] - st_dplus['rate_U'])
            st_dplus['implied_unresolved_S_nonzero_prob'] = 1.0
            st_dplus['implied_unresolved_U_nonzero_prob'] = float(p_u_obs_weighted)
            entry['pattern_mixture'][lk]['differential_S_shift_U_MAR']['limit_delta_plus_inf_S_all_nonzero_U_MAR'] = st_dplus
            st_dm = entry['pattern_mixture'][lk]['differential_S_shift_U_MAR']['limit_delta_minus_inf']
            st_dm['implied_unresolved_S_nonzero_prob'] = 0.0
            st_dm['implied_unresolved_U_nonzero_prob'] = float(p_u_obs_weighted)

            # Pure probability-difference parameterization: U missing non-zero probabilities held at MAR
            # stratum rates p_u_obs[h]; missing S non-zero probability set to a uniform level q_S in [0, 1].
            q_s_mar_obs = float((w_s_u * p_s_obs).sum() / w_s_u.sum())
            p_u_mar_overall = float((w_u_u * p_u_obs).sum() / w_u_u.sum())

            def q_eval_batch(q_vec):
                q_arr = np.asarray(q_vec, dtype=float).reshape(-1, 1)
                es_q = ks_a[None, :] + w_s_u[None, :] * q_arr
                eu_q = eu_u_mar[None, :] * np.ones_like(q_arr)
                # Build explicitly to avoid any axis ambiguity: shape (m, 20, 2, 2)
                tabs_q = np.zeros((len(es_q), n_str, 2, 2), dtype=float)
                tabs_q[:, :, 0, 0] = es_q
                tabs_q[:, :, 0, 1] = ns_a[None, :] - es_q
                tabs_q[:, :, 1, 0] = eu_q
                tabs_q[:, :, 1, 1] = nu_a[None, :] - eu_q
                lor, lo, hi, cs, pv = cmh_arrays(tabs_q)
                out_q = []
                for i in range(len(es_q)):
                    out_q.append({
                        'q_S_missing': float(np.asarray(q_vec).reshape(-1)[i]),
                        'OR_MH': float(lor[i]), 'OR_CI95': [float(lo[i]), float(hi[i])], 'P_CM_H_uncorrected': float(pv[i]),
                        'rate_S': float(es_q[i].sum() / ns_a.sum()), 'rate_U': float(eu_q[i].sum() / nu_a.sum()),
                        'RD_pp': float(100.0 * (es_q[i].sum() / ns_a.sum() - eu_q[i].sum() / nu_a.sum())),
                    })
                return out_q

            def q_scalar(qv):
                return q_eval_batch([qv])[0]

            q_grid = np.linspace(0.0, 1.0, 10001)
            q_rows = q_eval_batch(q_grid)
            q_ors = np.array([r['OR_MH'] for r in q_rows])
            q_rds = np.array([r['RD_pp'] for r in q_rows])
            q_ps = np.array([r['P_CM_H_uncorrected'] for r in q_rows])

            def brent_near_target(arr, target, q_ref, fn_val):
                idxs = np.where((arr[:-1] - target) * (arr[1:] - target) <= 0.0)[0]
                assert len(idxs) > 0, f'no crossing for target {target} on [0,1] grid'
                best_i = min(idxs, key=lambda i: abs(0.5 * (q_grid[i] + q_grid[i + 1]) - q_ref))
                a, b = float(q_grid[best_i]), float(q_grid[best_i + 1])
                root = float(brentq(lambda qq: fn_val(qq) - target, a, b, xtol=1e-13))
                return root

            q_star_or = brent_near_target(q_ors, 1.0, q_s_mar_obs, lambda qq: q_scalar(qq)['OR_MH'])
            q_star_rd = brent_near_target(q_rds, 0.0, q_s_mar_obs, lambda qq: q_scalar(qq)['RD_pp'])
            # P=0.05 boundary between q_S at MAR and q_star_OR_eq_1
            lo_p = min(q_s_mar_obs, q_star_or)
            hi_p = max(q_s_mar_obs, q_star_or)
            f_lo = q_scalar(lo_p)['P_CM_H_uncorrected'] - 0.05
            f_hi = q_scalar(hi_p)['P_CM_H_uncorrected'] - 0.05
            if f_lo * f_hi <= 0.0 and f_lo != f_hi:
                q_p05 = float(brentq(lambda qq: q_scalar(qq)['P_CM_H_uncorrected'] - 0.05, lo_p, hi_p, xtol=1e-13))
                row_q_p05 = q_scalar(q_p05)
            else:
                q_p05 = None
                row_q_p05 = None

            row_at_mean_q = q_scalar(q_s_mar_obs)
            assert abs(q_s_mar_obs - float((w_s_u * p_s_obs).sum() / w_s_u.sum())) < 1e-15
            assert abs(row_at_mean_q['rate_S'] - eval_scalar(0.0, 0.0)['rate_S']) <= 2.0 * n_str * 1e-9

            entry['pattern_mixture'][lk]['differential_S_prob_level_U_MAR'] = {
                'model_definition': 'U unresolved non-zero probabilities fixed at stratum MAR rates p_{U,h,obs}; unresolved S non-zero probability set to a common uniform level q_S in [0,1] across all strata (distinct from stratum-specific MAR imputation, which shares the same crude rate_S at mean q_S but different stratum composition). Exact brentq roots for MH OR=1, crude RD=0, and CMH P=0.05 along the segment between mean observed missing-S MAR probability q_S_mar_mean and OR=1 root.',
                'q_S_mar_mean': q_s_mar_obs,
                'q_U_mar_overall': p_u_mar_overall,
                'row_at_q_equal_to_mar_mean': row_at_mean_q,
                'q_star_OR_eq_1': q_star_or, 'row_at_q_star_OR_eq_1': q_scalar(q_star_or),
                'q_star_crude_RD_eq_0': q_star_rd, 'row_at_q_star_crude_RD_eq_0': q_scalar(q_star_rd),
                'q_P05_boundary_near_MAR': q_p05, 'row_at_q_P05_boundary': row_q_p05,
                'grid_range_q_S': [0.0, 1.0], 'grid_n': len(q_grid),
                'OR_min_grid': float(q_ors.min()), 'OR_max_grid': float(q_ors.max()),
                'limit_q0_S_missing_all_zero_U_MAR': q_scalar(0.0),
                'limit_q1_S_missing_all_nonzero_U_MAR': q_scalar(1.0),
            }

        # IPW on this subset using only pre-integration catalogue covariates
        cov_mat = np.column_stack([
            np.log10(np.clip(dsub['T_off_x'].values, 1e-6, None)),
            dsub['energy'].values,
            dsub['z0_off_x'].values,
            dsub['vx_off_x'].values,
        ])
        assert not np.isnan(cov_mat).any()
        mu = cov_mat.mean(axis=0); sd = cov_mat.std(axis=0)
        Xs = (cov_mat - mu) / sd
        m3_oh = (np.round(m3_sub[:, None], 6) == np.array(m3_vals)[None, :]).astype(float)
        Dmat = np.column_stack([np.ones(len(dsub)), Xs, m3_oh])

        def run_ipw(bidx):
            S_b = S_sub[bidx]; m3_b = m3_sub[bidx]; D_b = Dmat[bidx]
            res_pair = {}
            for pk, okc, lc in [('Lk12', 'ok12', 'L12'), ('Lk13', 'ok13', 'L13')]:
                r_b = np.asarray(dsub[okc].values[bidx], dtype=bool)
                nz_b = ((dsub[lc].values[bidx] != 0) & (dsub[lc].values[bidx] != -999999)).astype(float)
                wS = np.zeros(len(bidx)); wU = np.zeros(len(bidx))
                for g_flag, w_arr in [(True, wS), (False, wU)]:
                    gm = (S_b == g_flag)
                    Dg = D_b[gm]; rg = r_b[gm].astype(float)
                    beta = fit_logistic_irls(Dg, rg)
                    p_hat = np.clip(expit(np.clip(Dg @ beta, -30.0, 30.0)), 0.05, 0.999)
                    wg = np.zeros(gm.sum())
                    wg[r_b[gm]] = 1.0 / p_hat[r_b[gm]]
                    mg = m3_b[gm]
                    for mv in np.unique(mg):
                        sm = np.abs(mg - mv) < 1e-6
                        tot = wg[sm].sum()
                        if tot > 0:
                            wg[sm] *= (sm.sum() / tot)
                    w_arr[gm] = wg
                wS = wS * r_b; wU = wU * r_b
                tabs = []
                for mv in m3_vals:
                    msk = np.abs(m3_b - mv) < 1e-6
                    a = float((wS[msk] * nz_b[msk]).sum()); b = float(wS[msk].sum() - a)
                    c = float((wU[msk] * nz_b[msk]).sum()); d = float(wU[msk].sum() - c)
                    tabs.append([max(a, 0.0), max(b, 0.0), max(c, 0.0), max(d, 0.0)])
                st = cmh_one(tabs)
                ns_w = sum(t[0] + t[1] for t in tabs); nu_w = sum(t[2] + t[3] for t in tabs)
                st['rate_S'] = sum(t[0] for t in tabs) / ns_w; st['rate_U'] = sum(t[2] for t in tabs) / nu_w
                st['RD_pp'] = 100.0 * (st['rate_S'] - st['rate_U'])
                res_pair[pk] = st
            return res_pair

        point = run_ipw(np.arange(len(dsub)))
        rng = np.random.default_rng(20261227)
        cell_indices = [np.where((S_sub == sv) & (np.abs(m3_sub - mv) < 1e-6))[0] for sv in [True, False] for mv in m3_vals]
        cell_indices = [ci for ci in cell_indices if len(ci) > 0]
        B = 500
        b_or = {pk: [] for pk in ['Lk12', 'Lk13']}; b_rd = {pk: [] for pk in ['Lk12', 'Lk13']}
        for _b in range(B):
            bi = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cell_indices])
            est = run_ipw(bi)
            for pk in ['Lk12', 'Lk13']:
                b_or[pk].append(est[pk]['OR_MH']); b_rd[pk].append(est[pk]['RD_pp'])
        ipw_out = {'point_estimates': point, 'bootstrap_B': B, 'seed': 20261227, 'bootstrap': {}}
        for pk in ['Lk12', 'Lk13']:
            ao = np.array(b_or[pk]); ar = np.array(b_rd[pk])
            ci_o = [float(np.percentile(ao, 2.5)), float(np.percentile(ao, 97.5))]
            ci_r = [float(np.percentile(ar, 2.5)), float(np.percentile(ar, 97.5))]
            k_tail = min(int(np.sum(ao >= 1.0)), int(np.sum(ao <= 1.0)))
            p_boot = float(min(1.0, 2.0 * (k_tail + 1) / (B + 1)))
            ipw_out['bootstrap'][pk] = {'OR_CI95_percentile': ci_o, 'RD_CI95_percentile_pp': ci_r, 'P_two_sided_bootstrap_add1': p_boot, 'tail_count_min': k_tail, 'count_OR_ge_1': int(np.sum(ao >= 1.0)), 'valid_reps': int(len(ao))}
        entry['ipw_mar'] = ipw_out
        ipw_out['covariates_and_settings'] = 'logistic P(resolved=1) fitted separately within S and U on 20 m3 indicators + log10(T_off_x), energy, z0_off_x, vx_off_x (all pre-integration, zero missing); L2 penalty 0.5 on non-intercept coefficients; positivity floor p_hat >= 0.05; Hajek normalization to group-stratum n within each m3 stratum; stratified bootstrap (within group x m3 cells) resamples.'
        res_out[subset_name] = entry

    # Projection audit by pair from Table S3 (descriptive external anchor on unresolved geometry)
    t3 = pd.read_csv(in_sub('Table_S3_phantom_audit_840.csv'))
    proj = {}
    for pname in [12, 13, 23, 'all']:
        sub = t3 if pname == 'all' else t3[t3['pair'] == pname]
        d = {}
        for st_g in ['S', 'U']:
            for rstate, rlabel in [(False, 'unresolved'), (True, 'resolved')]:
                s = sub[(sub['stability'] == st_g) & (sub['ok_census'] == rstate)]
                defn = s[s['Lperp_val'].notna()]
                k_lp = int((defn['Lperp_val'] != 0).sum()); n_lp = int(len(defn))
                mdef = s[s['modal_proj_val'].notna()]
                k_mo = int((mdef['modal_proj_val'] != 0).sum()); n_mo = int(len(mdef))
                d[f'{st_g}_{rlabel}'] = {'Lperp_nonzero_k': k_lp, 'Lperp_nonzero_n': n_lp, 'modal12_nonzero_k': k_mo, 'modal12_nonzero_n': n_mo}
        proj[str(pname)] = d
    res_out['projection_audit_table_S3_by_pair'] = proj
    return res_out


def main():
    df = pd.read_parquet(in_res('census_full.parquet'))
    verify_against_statsmodels(df)
    out = run_pair_resolution_sensitivity(df)
    def _assert_finite(o):
        if isinstance(o, float):
            assert math.isfinite(o), f'non-finite float {o}'
        elif isinstance(o, dict):
            for v in o.values():
                _assert_finite(v)
        elif isinstance(o, list):
            for v in o:
                _assert_finite(v)
    _assert_finite(out)
    od = out_dir('repro_selection')
    op = os.path.join(od, 'selection_sensitivity_stats.json')
    with open(op, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({
        'full_Lk12_res_OR': out['full_catalogue_10059']['gates']['Lk12']['OR_MH'],
        'full_Lk13_res_OR': out['full_catalogue_10059']['gates']['Lk13']['OR_MH'],
        'full_Lk12_cc_OR': out['full_catalogue_10059']['complete_case_nonzero']['Lk12']['OR_MH'],
        'full_Lk13_cc_OR': out['full_catalogue_10059']['complete_case_nonzero']['Lk13']['OR_MH'],
        'ipw_Lk12_OR': out['full_catalogue_10059']['ipw_mar']['point_estimates']['Lk12']['OR_MH'],
        'ipw_Lk13_OR': out['full_catalogue_10059']['ipw_mar']['point_estimates']['Lk13']['OR_MH'],
    }, indent=2))
    print('Saved:', op)
    return out


if __name__ == '__main__':
    main()
