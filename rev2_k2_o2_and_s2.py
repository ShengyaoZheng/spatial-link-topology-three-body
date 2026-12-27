import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, json, time
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
GH = HERE
sys.path.insert(0, HERE)
from _pkg_paths import in_fin, in_sub, out_dir
OUT_DIR = out_dir('repro_rev2')
os.makedirs(OUT_DIR, exist_ok=True)
from prod_pipeline import solve_cascade, state_from_ic
from poly_builder import orbit_polyline_fast as orbit_polyline
from run_01_ms_and_census import load_official_table
from dop853_flow import rhs_state

t0 = time.time()
master = load_official_table(os.path.join(GH, 'initial_conditions_3d_official.txt'), os.path.join(GH, 'topological_sequences_3d.txt'))
r = master[master['label'] == 'O2(1.0)'].iloc[0]
m3 = float(r['m3']); z0 = float(r['z0_off']); vx = float(r['vx_off']); vy = float(r['vy_off']); vz = float(r['vz_off']); T0 = float(r['T_off'])
x0 = state_from_ic(z0, vx, vy, vz, m3)
u, mrn, K_ms, method, wtot = solve_cascade(x0, T0, m3)
K_used = int(round((len(u) - 1)/18.0))
X = u[:-1].reshape(K_used, 18)
T = float(u[-1])
V, E, nv, sm, okp = orbit_polyline(X, T, m3, 2e-5, max_total_pts=120000)
hs = T / K_used
E_seg = np.roll(E, -1)

def ode(t, y):
    o = np.empty(18, dtype=np.float64)
    rhs_state(np.ascontiguousarray(y, dtype=np.float64), float(m3), o)
    return o

# 1. single continuous flow from X[0]
sol_full = solve_ivp(ode, (0.0, T), np.ascontiguousarray(X[0]), method='DOP853', rtol=1e-13, atol=1e-15, dense_output=True, max_step=T/2000.0)
ph = np.linspace(0.0, T, 200000, endpoint=False)
Yfull = sol_full.sol(ph)

def eval_poly(Pb, Q, n_chunk=64):
    Pnext = np.roll(Pb, -1, axis=0)
    seg = Pnext - Pb
    seg2 = np.sum(seg*seg, axis=1)
    nref = Q.shape[0]
    best_d2 = np.full(nref, np.inf)
    best_j = np.zeros(nref, dtype=np.int64)
    for s0 in range(0, nref, n_chunk):
        Qc = Q[s0:s0+n_chunk]
        m_c = Qc.shape[0]
        W = Qc[:, None, :] - Pb[None, :, :]
        tpar = np.sum(W*seg[None, :, :], axis=2) / np.maximum(seg2_b_safe(seg2), 1e-300) if False else np.sum(W*seg[None, :, :], axis=2) / np.maximum(seg2[None, :], 1e-300)
        tpar = np.clip(tpar, 0.0, 1.0)
        proj = Pb[None, :, :] + tpar[:, :, None]*seg[None, :, :]
        diff = Qc[:, None, :] - proj
        d2 = np.sum(diff*diff, axis=2)
        jj = np.argmin(d2, axis=1)
        best_d2[s0:s0+m_c] = d2[np.arange(m_c), jj]
        best_j[s0:s0+m_c] = jj
    return np.sqrt(best_d2), best_j

bodies_o2 = []
for b in range(3):
    Pb = V[b]
    dist_full, j_full = eval_poly(Pb, Yfull[3*b:3*b+3].T)
    exc_endE = dist_full - E_seg[j_full]  # E[j+1], exact _lb_pair convention
    exc_startE = dist_full - E[j_full]    # E[j] (shifted convention)
    # segment-wise flow from X[k]
    refs = []
    for k in range(K_used):
        solk = solve_ivp(ode, (0.0, hs), np.ascontiguousarray(X[k, 0:18]), method='DOP853', rtol=1e-13, atol=1e-15, dense_output=True, max_step=hs/500.0)
        uu = (np.arange(501) + 0.5)/501.0
        Yk = solk.sol(uu*hs)
        refs.append(Yk[3*b:3*b+3].T)
    Qseg = np.vstack(refs)
    dist_seg, j_seg = eval_poly(Pb, Qseg)
    exc_seg = dist_seg - E_seg[j_seg]
    rec = dict(
        continuous_flow_max_dist_to_polyline=float(dist_full.max()),
        continuous_flow_max_excess_over_E_endindexed=float(exc_endE.max()),
        continuous_flow_frac_exceeding_E_endindexed=float(np.mean(exc_endE > 0)),
        continuous_flow_max_excess_over_E_startindexed=float(exc_startE.max()),
        segment_flow_max_dist_to_polyline=float(dist_seg.max()),
        segment_flow_max_excess_over_E_endindexed=float(exc_seg.max()),
        segment_flow_frac_exceeding_E_endindexed=float(np.mean(exc_seg > 0)),
        segment_flow_median_dist_over_E=float(np.median(dist_seg / np.maximum(E_seg[j_seg], 1e-30))),
        median_E=float(np.median(E_seg[j_seg])),
    )
    bodies_o2.append(rec)
    print(f'body {b+1}: cont_exc_endE={rec["continuous_flow_max_excess_over_E_endindexed"]:.4e} (frac {rec["continuous_flow_frac_exceeding_E_endindexed"]:.5f}), cont_exc_startE={rec["continuous_flow_max_excess_over_E_startindexed"]:.4e}, seg_exc_endE={rec["segment_flow_max_excess_over_E_endindexed"]:.4e}, median dist/E={rec["segment_flow_median_dist_over_E"]:.4f}, med E={rec["median_E"]:.3e}', flush=True)

# 2. S2 cluster bootstrap on orbit_id
df = pd.read_csv(in_sub('Table_S3_phantom_audit_840.csv'))
grp = (~df['ok_census'].astype(bool)).astype(int).to_numpy()  # 1 = noncert, 0 = cert
oid = df['orbit_id'].to_numpy()
u_orbits, inv = np.unique(oid, return_inverse=True)
G = len(u_orbits)
# distribution of per-orbit group composition
comp = {}
for g in range(G):
    m = inv == g
    key = int(grp[m].sum())
    comp[key] = comp.get(key, 0) + 1
print('orbit group composition (number of noncert rows in orbit -> number of orbits):', comp, flush=True)
assert G == 280

# orbit-cluster bootstrap B=10000
B = 10000
rng = np.random.default_rng(20261227)
row_idx_per_orbit = [np.where(inv == g)[0] for g in range(G)]

# precompute tie-corrected Cliff's delta via pairwise comparison function on moderate n (~280 vs ~560 rows -> 157k pairs per b, B=10000 -> 1.57e9 ops too slow in Python loop of numpy? 10000 * vectorized 280x560 outer (~157k floats) = ~10s in numpy if efficient! Use searchsorted on sorted group arrays O(n log n) -> super fast!)
def cliffs_fast(x, y):
    # delta = P(x > y) - P(x < y), ties ignored
    xs = np.sort(x); ys = np.sort(y)
    # count y < xi: searchsorted(ys, xs, side='left'); count y <= xi: side='right'
    gt = np.searchsorted(ys, xs, side='left').sum()
    lt = (len(ys) - np.searchsorted(ys, xs, side='right')).sum()
    return (gt - lt) / (len(xs)*len(ys))

dp = df['d_poly3d'].to_numpy(dtype=float)
ds = df['d_same_time'].to_numpy(dtype=float)
mask_lp = df['Lperp_val'].notna().to_numpy()
lp = (df['Lperp_val'].to_numpy(dtype=float)[mask_lp] != 0).astype(float)
grp_lp = grp[mask_lp]
inv_lp = inv[mask_lp]
inv_full_lp = np.full(len(df), -1, dtype=int)
inv_full_lp[np.where(mask_lp)[0]] = np.arange(int(mask_lp.sum()))

obs_dp = cliffs_fast(dp[grp == 1], dp[grp == 0])
obs_ds = cliffs_fast(ds[grp == 1], ds[grp == 0])
obs_lp_rd = lp[grp_lp == 1].mean() - lp[grp_lp == 0].mean()
print('obs deltas check:', obs_dp, obs_ds, 'lp RD:', obs_lp_rd, 'lp k/n:', int(lp[grp_lp==1].sum()), int((grp_lp==1).sum()), int(lp[grp_lp==0].sum()), int((grp_lp==0).sum()), flush=True)

dp_b = np.empty(B); ds_b = np.empty(B); lp_b = np.empty(B)
for b in range(B):
    # resample G orbits with replacement, build index array by concatenating row lists
    samp_orb = rng.integers(0, G, size=G)
    idx_all = np.concatenate([row_idx_per_orbit[g] for g in samp_orb])
    g_all = grp[idx_all]
    # drop degenerate draws if a group empty (never in practice)
    dp_b[b] = cliffs_fast(dp[idx_all][g_all == 1], dp[idx_all][g_all == 0])
    ds_b[b] = cliffs_fast(ds[idx_all][g_all == 1], ds[idx_all][g_all == 0])
    rowpos_lp_full = inv_full_lp[idx_all]
    valid_pos = rowpos_lp_full >= 0
    pos_v = rowpos_lp_full[valid_pos]
    g_v = grp[idx_all][valid_pos]
    lp_b[b] = lp[pos_v[g_v == 1]].mean() - lp[pos_v[g_v == 0]].mean()

# cluster bootstrap percentile CI
ci_dp = [float(np.percentile(dp_b, 2.5)), float(np.percentile(dp_b, 97.5))]
ci_ds = [float(np.percentile(ds_b, 2.5)), float(np.percentile(ds_b, 97.5))]
ci_lp = [float(np.percentile(lp_b, 2.5)), float(np.percentile(lp_b, 97.5))]
# bootstrap P values (two-sided sign-based, exact MC bound 2/(B+1))
p_dp_raw = 2*min(float(np.mean(dp_b <= 0)), float(np.mean(dp_b >= 0)))
p_ds_raw = 2*min(float(np.mean(ds_b <= 0)), float(np.mean(ds_b >= 0)))
p_lp_raw = 2*min(float(np.mean(lp_b <= 0)), float(np.mean(lp_b >= 0)))
# conservative cluster-bootstrap P with plus-one correction: max(raw, 2/(B+1))
p_dp = max(p_dp_raw, 2.0/(B + 1))
p_ds = max(p_ds_raw, 2.0/(B + 1))
p_lp = max(p_lp_raw, 2.0/(B + 1))

def bh_adjust_dict(d):
    keys = list(d.keys())
    vals = np.array([d[k] for k in keys], dtype=float)
    m = len(vals)
    order = np.argsort(vals)
    q = np.empty(m)
    cummin = 1.0
    for i in range(m-1, -1, -1):
        idx = order[i]
        cummin = min(cummin, vals[idx]*m/(i+1))
        q[idx] = cummin
    return {k: float(q[i]) for i, k in enumerate(keys)}

ph_boot_p = {'mw_d_poly3d_orbitclusterboot': p_dp, 'mw_d_same_time_orbitclusterboot': p_ds, 'propdiff_Lperp_nonzero_orbitclusterboot': p_lp}
ph_boot_q = bh_adjust_dict(ph_boot_p)

# Hurdle BH m=2 family from conditional Mann-Whitney P values; phantom BH m=3 family computed from orbit-cluster bootstrap above (B=10000)

M = json.load(open(in_fin('master_stats.json')))
p_c12 = float(M['stability_hurdle']['L12_conditional_nonzero']['P_mw'])
p_c13 = float(M['stability_hurdle']['L13_conditional_nonzero']['P_mw'])
q_hurdle2 = bh_adjust_dict({'cond_mw_L12': p_c12, 'cond_mw_L13': p_c13})

rows_nc_v = int(grp.sum())
rows_ct_v = int((1 - grp).sum())
_sz_l = [len(r) for r in row_idx_per_orbit]
orbit_sz_v = [int(min(_sz_l)), float(np.median(_sz_l)), int(max(_sz_l))]
assert (rows_nc_v, rows_ct_v) == (304, 536) and orbit_sz_v == [3, 3.0, 3]

out = {
    'o2_1_0_envelope_check': dict(mrn_ms=float(mrn), K_ms=K_ms, T=T, Npoly=int(nv), seam_max=float(sm), tol_coarse=2e-5, n_ref_points_continuous=200000, n_ref_points_per_segment_flow=K_used*501, bodies=bodies_o2),
    'phantom_orbit_cluster_bootstrap_full': dict(
        B=B, seed=20261227, G_orbits=G,
        rows_noncert=rows_nc_v, rows_cert=rows_ct_v,
        orbit_rows_per_orbit_min_median_max=orbit_sz_v,
        method='nonparametric orbit-cluster bootstrap resampling 280 orbit_id clusters with replacement (all rows of sampled clusters kept with multiplicity); statistics recomputed on noncert vs cert rows',
        d_poly3d=dict(obs_cliffs_delta=obs_dp, ci95=ci_dp, p_boot=p_dp),
        d_same_time=dict(obs_cliffs_delta=obs_ds, ci95=ci_ds, p_boot=p_ds),
        Lperp_nonzero_diffprop=dict(obs_rd=obs_lp_rd, ci95=ci_lp, p_boot=p_lp),
        BH_family3_cluster_boot_q=ph_boot_q,
    ),
    'hurdle_m2_exact': dict(P_cond_mw_L12=p_c12, P_cond_mw_L13=p_c13, q_BH_m2=q_hurdle2),
}
json.dump(out, open(os.path.join(OUT_DIR, 'rev2_extra_tests.json'), 'w'), indent=2)
print('DONE in', round(time.time()-t0, 1), 's', flush=True)
print('S2 bootstrap full:', json.dumps(out['phantom_orbit_cluster_bootstrap_full'], indent=2), flush=True)
