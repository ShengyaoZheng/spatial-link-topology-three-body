import os
from _pkg_paths import in_rev, out_dir


def _pair_json(pn):
    p_new = os.path.join(out_dir('repro_rev2'), f'ci0_exact_crossings_pair{pn}.json')
    return p_new if os.path.exists(p_new) else in_rev(f'ci0_exact_crossings_pair{pn}.json')

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rev2_ci0_crossings_one_pair as m
from poly_builder import orbit_polyline_fast
import prod_pipeline as pp
from fast_lk_proj import poly_lk_exact
from solver_nb import unpack_u, ms_res, f_rhs
import multiprocessing as mp

def ultra_lk_pair(args):
    mv, i, j, tol = args
    uc, rn = m.ms_exact_at(mv)
    X, T = unpack_u(uc, 32); T = float(T)
    V, E, nv, sm, okp = orbit_polyline_fast(X, T, float(mv), tol, max_total_pts=2000000)
    Va = np.ascontiguousarray(V[i]); Vb = np.ascontiguousarray(V[j])
    lb = float(pp._lb_pair(Va, Vb, E))
    Lp = poly_lk_exact(Va, Vb)[0]
    return dict(m3=float(mv), tol=tol, Npoly=int(nv), lb=lb, L_poly=int(Lp), L_cert=(int(Lp) if lb > 0 else None), ms_rn=float(rn))

def det_sign_for_root(mv, p1, p2, i, j, r_point):
    eps_m = 1e-7
    u_seed = m.nearest_cached_u(mv)
    ucp, _ = m.ms_exact_at(mv + eps_m, u_seed)
    ucm, _ = m.ms_exact_at(mv - eps_m, u_seed)
    Xp, Tp = unpack_u(ucp, 32); Tp = float(Tp)
    Xm, Tm = unpack_u(ucm, 32); Tm = float(Tm)
    solp = m.integrate_dense(mv + eps_m, Xp[0], Tp)
    solm = m.integrate_dense(mv - eps_m, Xm[0], Tm)
    y1p, y2p = solp.sol(p1*Tp), solp.sol(p2*Tp)
    y1m, y2m = solm.sol(p1*Tm), solm.sol(p2*Tm)
    ddmd = ((y1p[3*i:3*i+3] - y2p[3*j:3*j+3]) - (y1m[3*i:3*i+3] - y2m[3*j:3*j+3])) / (2*eps_m)
    uc0, _ = m.ms_exact_at(mv, u_seed)
    X0, T0 = unpack_u(uc0, 32); T0 = float(T0)
    sol0 = m.integrate_dense(mv, X0[0], T0)
    y10, y20 = sol0.sol(p1*T0), sol0.sol(p2*T0)
    TA = y10[3*i+9:3*i+12]; TB = y20[3*j+9:3*j+12]
    detv = float(np.linalg.det(np.column_stack([TA, TB, ddmd])))
    return int(np.sign(detv)), detv

final = {}
tasks_lk = []
meta = []
for pair_num, i, j in [('12', 0, 1), ('23', 1, 2)]:
    d = json.load(open(_pair_json(pair_num)))
    rs = sorted(d['roots'], key=lambda r: r['m3_star'])
    m_min = min(r['m3_star'] for r in rs); m_max = max(r['m3_star'] for r in rs)
    for off in (1e-6, 3e-6):
        for tag, mv in [('left', m_min - off), ('right', m_max + off)]:
            tasks_lk.append((mv, i, j, 5e-9))
            meta.append((pair_num, off, tag))

with mp.Pool(4) as pool:
    lk_out = pool.map(ultra_lk_pair, tasks_lk)
lk_map = {}
idx_k = 0
for pair_num in ('12', '23'):
    for off in (1e-6, 3e-6):
        for tag in ('left', 'right'):
            lk_map[(pair_num, off, tag)] = lk_out[idx_k]
            idx_k += 1

for pair_num, i, j in [('12', 0, 1), ('23', 1, 2)]:
    d = json.load(open(_pair_json(pair_num)))
    rs = sorted(d['roots'], key=lambda r: r['phase1'])
    signs_and_dets = [det_sign_for_root(r['m3_star'], r['phase1'], r['phase2'], i, j, r['point']) for r in rs]
    signs = [s for s, _ in signs_and_dets]
    dets = [v for _, v in signs_and_dets]
    # Determine global convention by matching outer certified jump: we know all 8 same sign -> signed sum must equal L(right)-L(left)
    s1 = lk_map[(pair_num, 1e-6, 'left')]
    s1r = lk_map[(pair_num, 1e-6, 'right')]
    s3 = lk_map[(pair_num, 3e-6, 'left')]
    s3r = lk_map[(pair_num, 3e-6, 'right')]
    outer_jump = s1r['L_cert'] - s1['L_cert']
    outer_jump3 = s3r['L_cert'] - s3['L_cert']
    # assign signed per-crossing jumps consistent with outer certified jump:
    sign_conv = 1 if (sum(signs) == outer_jump) else (-1 if (-sum(signs) == outer_jump) else 0)
    per_crossing_jump = [sign_conv * s for s in signs] if sign_conv != 0 else None
    m_stars = [r['m3_star'] for r in rs]
    pts = np.array([r['point'] for r in rs])
    summary = dict(
        pair=f'pair{pair_num}',
        saved_corridor=d['corridor_saved'],
        exact_crossing_count=len(rs),
        m3_star_mean=float(np.mean(m_stars)),
        m3_star_min=float(min(m_stars)),
        m3_star_max=float(max(m_stars)),
        m3_star_spread=float(max(m_stars) - min(m_stars)),
        tangent_angle_deg_min=float(min(r['tangent_angle_deg'] for r in rs)),
        tangent_angle_deg_max=float(max(r['tangent_angle_deg'] for r in rs)),
        phase_lag_abs_cycles=float(np.mean([abs(r['phase_lag_cycles']) for r in rs])),
        simultaneous_min_dist_pair_min=float(min(r['simultaneous_min_dist_this_pair'] for r in rs)),
        simultaneous_min_dist_all_pairs_min=float(min(r['min_simultaneous_dist_all_pairs'] for r in rs)),
        max_curve_point_res_inf=float(max(r['curve_point_res_inf'] for r in rs)),
        max_ms_seam_res_inf=float(max(r['ms_seam_res_inf'] for r in rs)),
        sandwich_1em6_left=s1, sandwich_1em6_right=s1r,
        sandwich_3em6_left=s3, sandwich_3em6_right=s3r,
        sandwich_jump_1em6=outer_jump, sandwich_jump_3em6=outer_jump3,
        determinant_raw_signs=signs,
        per_crossing_Lk_jumps=per_crossing_jump,
        sum_per_crossing_Lk_jumps=(int(sum(per_crossing_jump)) if per_crossing_jump is not None else None),
        conservation_exact=bool(per_crossing_jump is not None and sum(per_crossing_jump) == outer_jump and outer_jump == outer_jump3 and outer_jump == int(d['corridor_saved']['L_hi']) - int(d['corridor_saved']['L_lo'])),
        roots_table=[],
        certified_staircase_L_values_inside=sorted(set(p['L_cert'] for p in d['certified_lk_points'] if p['L_cert'] is not None and d['corridor_saved']['m_lo'] <= p['m3'] <= d['corridor_saved']['m_hi'])),
        certified_staircase_n_certified_inside=sum(1 for p in d['certified_lk_points'] if p['L_cert'] is not None and d['corridor_saved']['m_lo'] <= p['m3'] <= d['corridor_saved']['m_hi']),
        certified_staircase_n_total_inside=sum(1 for p in d['certified_lk_points'] if d['corridor_saved']['m_lo'] <= p['m3'] <= d['corridor_saved']['m_hi'])
    )
    for k, r in enumerate(rs):
        summary['roots_table'].append(dict(
            index=k+1, pair=f'pair{pair_num}', m3_star=r['m3_star'],
            x=r['point'][0], y=r['point'][1], z=r['point'][2],
            phase_i=r['phase1'], phase_j=r['phase2'], phase_lag_cycles=r['phase_lag_cycles'],
            tangent_angle_deg=r['tangent_angle_deg'],
            simultaneous_min_dist_pair=r['simultaneous_min_dist_this_pair'],
            simultaneous_min_dist_all_pairs=r['min_simultaneous_dist_all_pairs'],
            curve_point_res_inf=r['curve_point_res_inf'], ms_seam_res_inf=r['ms_seam_res_inf'],
            det_value=dets[k], Lk_jump=per_crossing_jump[k] if per_crossing_jump else None
        ))
    final[f'pair{pair_num}'] = summary
    print(f"=== {pair_num} FINAL CERTIFIED CROSSING SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != 'roots_table'}, indent=2), flush=True)
    for rt in summary['roots_table']:
        print('  row:', f"#{rt['index']} m*={rt['m3_star']:.12f} pt=({rt['x']:.6f},{rt['y']:.6f},{rt['z']:.6f}) lag={rt['phase_lag_cycles']:+.6f} theta={rt['tangent_angle_deg']:.4f} jump={rt['Lk_jump']}", flush=True)

json.dump(final, open(os.path.join(out_dir('repro_rev2'), 'ci0_final_certified_crossings.json'), 'w'), indent=2)
print('saved results_final/revision_v2/ci0_final_certified_crossings.json', flush=True)
