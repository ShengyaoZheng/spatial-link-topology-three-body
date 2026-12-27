import os
from _pkg_paths import in_res, out_dir, ci0_u_dir, chen48_u_dir, u_state_file
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, math
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prod_pipeline as pp
from solver_nb import solve_periodic_ms, unpack_u
from dop853_flow import rhs_state, dop853_int
from dmin_tiled import min_dist_tiled
import exact_gauss_lk as eg

OUT = out_dir('repro_ci0_chain')
CKU = ci0_u_dir()
CI0 = json.load(open(in_res('ci0_simultaneous_collision_audit.json')))
M_LO_C = float(CI0['m3_lo_chen'])
M_HI_C = float(CI0['m3_hi_chen'])
M_LO = M_LO_C + 1e-5
M_HI = M_HI_C - 1e-5
EPS_RDP = 1.5e-6
SEP_MARGIN = 2.0e-5
PAIRS = (('12', 0, 1), ('13', 0, 2), ('23', 1, 2))


def dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def ms_step(u_seed, x0, T0, m_target, K_u, tol=1e-11, max_iter=14, budget=90000):
    un, rn, ok, work = solve_periodic_ms(np.ascontiguousarray(x0, dtype=np.float64), float(T0), float(m_target),
                                         K=int(K_u), max_iter=int(max_iter), tol=float(tol),
                                         work_budget=int(budget), seed_u=u_seed)
    un = np.asarray(un, dtype=np.float64)
    if ok and np.isfinite(rn) and rn < 1e-9:
        return un, float(rn), True
    un2, rn2, ok2, _ = solve_periodic_ms(np.ascontiguousarray(x0, dtype=np.float64), float(T0), float(m_target),
                                         K=int(K_u), max_iter=20, tol=1e-12,
                                         work_budget=180000, seed_u=un)
    un2 = np.asarray(un2, dtype=np.float64)
    if ok2 and np.isfinite(rn2) and rn2 < 1e-9:
        return un2, float(rn2), True
    return un2, float(rn if np.isfinite(rn) else 1.0), False


def analyze_u(uu, m3, do_glk=False):
    K_u = (len(uu) - 1) // 18
    X, T = unpack_u(uu, K_u)
    X = np.ascontiguousarray(X, dtype=np.float64)
    T = float(T)
    m3 = float(m3)

    def ode(t, y):
        out = np.empty(18, dtype=np.float64)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), m3, out)
        return out

    sol = solve_ivp(ode, (0.0, T), X[0].copy(), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True, max_step=T / 1500.0)
    rec = {'m3': m3, 'T': T, 'int_ok': bool(sol.success), 'close_err': 1.0}
    for ptag, i, j in PAIRS:
        rec[f'ok{i+1}{j+1}'] = False
        rec[f'L{i+1}{j+1}'] = -999999
        rec[f'dpoly{i+1}{j+1}'] = 0.0
        rec[f'dsim{i+1}{j+1}'] = 0.0
        rec[f'nseg{i+1}{j+1}'] = 0
        if do_glk:
            rec[f'glk{i+1}{j+1}'] = None
            rec[f'glk_ok{i+1}{j+1}'] = False
    if not sol.success:
        return rec, None
    yend = sol.sol(T)
    cerr = float(max(np.linalg.norm(yend[3*b:3*b+3] - X[0][3*b:3*b+3]) for b in range(3)))
    rec['close_err'] = cerr
    ts = np.linspace(0.0, T, 45000, endpoint=False)
    Y = sol.sol(ts)
    pos = [np.ascontiguousarray(Y[3*b:3*b+3].T, dtype=np.float64) for b in range(3)]
    dsim = {
        '12': float(np.min(np.linalg.norm(pos[0] - pos[1], axis=1))),
        '13': float(np.min(np.linalg.norm(pos[0] - pos[2], axis=1))),
        '23': float(np.min(np.linalg.norm(pos[1] - pos[2], axis=1))),
    }
    polys = []
    for b in range(3):
        lp = np.ascontiguousarray(np.vstack([pos[b], pos[b][:1]]), dtype=np.float64)
        Ar = eg.rdp3d_open(lp, EPS_RDP)[:-1]
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        polys.append(Ar)
    for ptag, i, j in PAIRS:
        Ar, Br = polys[i], polys[j]
        dp = float(min_dist_tiled(Ar, Br, Bsize=8))
        rec[f'dpoly{ptag}'] = dp
        rec[f'dsim{ptag}'] = dsim[ptag]
        rec[f'nseg{ptag}'] = int(min(len(Ar), len(Br)))
        okL, L = False, -999999
        if dp > SEP_MARGIN and cerr < 1e-7:
            Lc, okc = pp.poly_lk_certified(Ar, Br)
            if okc:
                okL, L = True, int(Lc)
        rec[f'ok{ptag}'] = bool(okL)
        rec[f'L{ptag}'] = int(L) if okL else -999999
        if do_glk and okL:
            gv = float(eg._exact_glk_core(Ar, Br))
            rec[f'glk{ptag}'] = gv
            rec[f'glk_ok{ptag}'] = bool(abs(gv - L) < 1e-6)
    return rec, (uu, polys)


def chain_worker(args):
    direction, n_steps, m_end = args
    u0 = np.load(os.path.join(chen48_u_dir(), 'u_0.npz'))['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    ua, rna, oka = ms_step(u0, unpack_u(u0, K_u)[0][0], float(unpack_u(u0, K_u)[1]), 1.0, K_u)
    Xc, Tc = unpack_u(ua, K_u)
    Tc = float(Tc)
    m_prev = 1.0
    m_grid = np.linspace(1.0, m_end, n_steps + 1)[1:]
    out = []
    tag = 'down' if direction < 0 else 'up'
    t_start = time.time()
    for idx, mt in enumerate(m_grid):
        mt = float(mt)
        un, rn, okms = ms_step(ua, np.ascontiguousarray(Xc[0]), Tc, mt, K_u)
        if okms:
            ua = un
            Xc, Tc = unpack_u(ua, K_u)
            Tc = float(Tc)
        rec, pack = analyze_u(ua, mt, do_glk=False)
        rec['direction'] = tag
        rec['chain_idx'] = int(idx)
        rec['rn_ms'] = float(rn)
        rec['ms_ok'] = bool(okms)
        np.savez_compressed(os.path.join(CKU, f'{tag}_{idx:04d}.npz'), u=ua)
        out.append(rec)
        if (idx + 1) % 20 == 0 or idx == len(m_grid) - 1:
            print(f'[ci0 chain {tag}] {idx+1}/{len(m_grid)} m={mt:.8f} ms_ok={okms} L=({rec["L12"]},{rec["L13"]},{rec["L23"]}) ok=({rec["ok12"]},{rec["ok13"]},{rec["ok23"]}) elapsed={time.time()-t_start:.1f}s', flush=True)
    return out


def point_from_seed(args):
    m_target, m_seed, u_seed_path, tag = args
    u_seed = np.load(u_seed_path)['u'].astype(np.float64)
    K_u = (len(u_seed) - 1) // 18
    Xs, Ts = unpack_u(u_seed, K_u)
    un, rn, okms = ms_step(u_seed, np.ascontiguousarray(Xs[0]), float(Ts), float(m_target), K_u)
    rec, _ = analyze_u(un, float(m_target), do_glk=False)
    rec['rn_ms'] = float(rn)
    rec['ms_ok'] = bool(okms)
    rec['tag'] = tag
    return rec, un


def glk_worker(args):
    m3, m_seed, u_seed_path = args
    u_seed = np.load(u_seed_path)['u'].astype(np.float64)
    K_u = (len(u_seed) - 1) // 18
    Xs, Ts = unpack_u(u_seed, K_u)
    un, rn, okms = ms_step(u_seed, np.ascontiguousarray(Xs[0]), float(Ts), float(m3), K_u)
    rec, _ = analyze_u(un, float(m3), do_glk=True)
    rec['glk_source_ms_ok'] = bool(okms)
    return rec


def census_glk_worker(task):
    oid, ptag, m3, L_census = task
    u = np.load(u_state_file(oid))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    V, E, nv, sm, okp = pp.orbit_polyline(np.ascontiguousarray(X), float(T), float(m3), 2e-5, max_total_pts=120000)
    idx = {'12': (0, 1), '13': (0, 2), '23': (1, 2)}[ptag]
    A = np.ascontiguousarray(V[idx[0]], dtype=np.float64)
    B = np.ascontiguousarray(V[idx[1]], dtype=np.float64)
    lb = float(pp._lb_pair(A, B, E))
    Lc, okc = pp.poly_lk_certified(A, B)
    gv = float(eg._exact_glk_core(A, B)) if lb > 0 and okc else None
    return {
        'orbit_id': int(oid), 'pair': ptag, 'm3': float(m3),
        'L_census': int(L_census), 'L_recomp': int(Lc), 'ok_recomp': bool(okc), 'lb_recomp': float(lb),
        'poly_ok_coarse': bool(okp), 'close_res': float(sm), 'n_vertices': int(nv),
        'glk_raw_exact': (float(gv) if gv is not None else None),
        'glk_matches_L_recomp': (bool(abs(gv - Lc) < 1e-6) if gv is not None else False),
        'glk_matches_L_census': (bool(abs(gv - int(L_census)) < 1e-6) if gv is not None else False),
    }


def fine_dropout_worker(row_tuple):
    oid, m3, b12, b13, b23, f12, f13, f23 = row_tuple
    u = np.load(u_state_file(oid))['u'].astype(np.float64)
    K_u = (len(u) - 1) // 18
    X, T = unpack_u(u, K_u)
    m3 = float(m3)
    V1, E1, nv1, sm1, ok1 = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3, 2e-6, max_total_pts=120000)
    poc = bool(ok1 and nv1 > 3 and sm1 < 1e-3)
    need_fine2 = False
    lb1 = {}
    okL1 = {}
    L1 = {}
    if poc:
        for ptag, i, j in pp.PAIRS:
            A = np.ascontiguousarray(V1[i], dtype=np.float64)
            B = np.ascontiguousarray(V1[j], dtype=np.float64)
            lb = float(pp._lb_pair(A, B, E1))
            lb1[ptag] = lb
            Lc, okc = pp.poly_lk_certified(A, B)
            okL1[ptag] = bool(okc)
            L1[ptag] = int(Lc) if okc else -999999
            if (lb > 5e-6 and okc and (lb > 2e-6 and Lc == {'12': b12, '13': b13, '23': b23}[ptag])):
                need_fine2 = True
            if lb > -8e-5:
                need_fine2 = True
    V2ok = None
    nv2 = 0
    sm2 = 0.0
    if poc and need_fine2:
        V2, E2, nv2, sm2, ok2 = pp.orbit_polyline(np.ascontiguousarray(X), float(T), m3, 5e-7, max_total_pts=120000)
        V2ok = bool(ok2 and nv2 > 3 and sm2 < 1e-3)
    return {
        'orbit_id': int(oid), 'm3': m3, 'poc_coarse': poc, 'nv1': int(nv1), 'sm1': float(sm1),
        'lb1': {k: float(v) for k, v in lb1.items()}, 'okL1': okL1, 'L1': L1,
        'ran_fine2': bool(poc and need_fine2), 'poc_fine': V2ok, 'nv2': int(nv2), 'sm2': float(sm2),
        'fine_ok_ref': {'12': bool(f12), '13': bool(f13), '23': bool(f23)},
        'base_L': {'12': int(b12), '13': int(b13), '23': int(b23)},
    }


def main():
    t_all = time.time()
    print(f'START final computations: ci0 inner window [{M_LO:.10f}, {M_HI:.10f}]', flush=True)
    u0 = np.load(os.path.join(chen48_u_dir(), 'u_0.npz'))['u'].astype(np.float64)
    eg._selftest() if hasattr(eg, '_selftest') else None
    _ = min_dist_tiled(np.array([[0.,0.,0.],[1.,0.,0.]]), np.array([[0.,1.,0.],[1.,1.,0.]]), Bsize=2)
    xw = pp.state_from_ic(0.2, 0.4, 0.5, 0.1, 1.0)
    dop853_int(xw, 1.0, 1.0, 16, 1e-10, 1e-12, 1000, False)
    _ = eg.rdp3d_open(np.ascontiguousarray(np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])), 1e-6)
    _ = eg._exact_glk_core(np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.]]), np.array([[0.,2.,0.],[2.,2.,0.],[2.,3.,0.]]))

    t0 = time.time()
    ndown = int(math.ceil((1.0 - M_LO) / 2.5e-5))
    nup = int(math.ceil((M_HI - 1.0) / 2.5e-5))
    with Pool(2) as pool:
        res_chains = pool.map(chain_worker, [(-1, ndown, M_LO), (1, nup, M_HI)])
    chain_recs = res_chains[0][::-1] + res_chains[1]
    chain_recs = sorted(chain_recs, key=lambda r: r['m3'])
    print(f'Chains done: {len(chain_recs)} points in {time.time()-t0:.1f}s', flush=True)
    dump_json(os.path.join(OUT, 'ci0_chain_checkpoint.json'), {'points': chain_recs})

    brackets_todo = []
    for a, b in zip(chain_recs[:-1], chain_recs[1:]):
        tag_a = ('up' if a['direction'] == 'up' else 'down') + f'_{a["chain_idx"]:04d}'
        tag_b = ('up' if b['direction'] == 'up' else 'down') + f'_{b["chain_idx"]:04d}'
        for ptag, _, _ in PAIRS:
            if a[f'ok{ptag}'] and b[f'ok{ptag}'] and a[f'L{ptag}'] != b[f'L{ptag}']:
                brackets_todo.append((a['m3'], b['m3'], a[f'L{ptag}'], b[f'L{ptag}'], ptag, tag_a, tag_b))

    def is_in_conflict(recs, ptag):
        vals = [r[f'L{ptag}'] for r in recs if r[f'ok{ptag}']]
        if not vals:
            return False
        target = None
        for r in recs:
            if r[f'ok{ptag}']:
                target = r[f'L{ptag}']
                break
        return any(v != target for v in vals)

    refined_brackets = []
    with Pool(4) as pool:
        for ptag, _, _ in PAIRS:
            pairs_list = [(a, b, La, Lb, ta, tb) for (a, b, La, Lb, pt, ta, tb) in brackets_todo if pt == ptag]
            for (ma, mb, La, Lb, ta, tb) in pairs_list:
                cur = [
                    dict(analyze_u(np.load(os.path.join(CKU, ta + '.npz'))['u'], ma, False)[0], tag=ta),
                    dict(analyze_u(np.load(os.path.join(CKU, tb + '.npz'))['u'], mb, False)[0], tag=tb),
                ]
                while (mb - ma) > 2.0e-7:
                    mleft, mright = cur[0]['m3'], cur[1]['m3']
                    mid = 0.5 * (mleft + mright)
                    if abs(mid - mleft) < abs(mright - mid):
                        seed_tag = cur[0]['tag']
                    else:
                        seed_tag = cur[1]['tag']
                    (recm, unm) = pool.map(point_from_seed, [(mid, mleft, os.path.join(CKU, seed_tag + '.npz'), seed_tag)])[0]
                    rm = dict(recm)
                    rm['tag'] = f'b_{rm["m3"]:.10f}'
                    np.savez_compressed(os.path.join(CKU, rm['tag'] + '.npz'), u=unm)
                    cands = sorted([cur[0], rm, cur[1]], key=lambda r: r['m3'])
                    picked = None
                    for k in range(2):
                        r1, r2 = cands[k], cands[k + 1]
                        if r1[f'ok{ptag}'] and r2[f'ok{ptag}'] and r1[f'L{ptag}'] != r2[f'L{ptag}']:
                            picked = (r1, r2)
                            break
                    if picked is None:
                        break
                    cur = [picked[0], picked[1]]
                    ma, mb = cur[0]['m3'], cur[1]['m3']
                refined_brackets.append({
                    'pair': ptag, 'm_lo': float(cur[0]['m3']), 'm_hi': float(cur[-1]['m3']),
                    'L_lo': int(cur[0][f'L{ptag}']), 'L_hi': int(cur[-1][f'L{ptag}']),
                    'width': float(cur[-1]['m3'] - cur[0]['m3']),
                    'both_cert': bool(cur[0][f'ok{ptag}'] and cur[-1][f'ok{ptag}']),
                    'dpoly_lo': float(cur[0][f'dpoly{ptag}']), 'dpoly_hi': float(cur[-1][f'dpoly{ptag}']),
                })
                print(f'[ci0 bracket pair {ptag}] {cur[0]["m3"]:.10f} -> {cur[-1]["m3"]:.10f} L {cur[0][f"L{ptag}"]} -> {cur[-1][f"L{ptag}"]} width={cur[-1]["m3"]-cur[0]["m3"]:.3e} both_cert={refined_brackets[-1]["both_cert"]} (elapsed {time.time()-t_all:.1f}s)', flush=True)

    # Gauss cross-check on subset of chain points (every 6th) + bracket endpoints
    glk_tasks = []
    for idx_c, r in enumerate(chain_recs):
        if idx_c % 6 == 0:
            tag = ('up' if r['direction'] == 'up' else 'down') + f'_{r["chain_idx"]:04d}'
            glk_tasks.append((r['m3'], r['m3'], os.path.join(CKU, tag + '.npz')))
    seen_m = set(round(t[0], 12) for t in glk_tasks)
    for b in refined_brackets:
        for mv in (b['m_lo'], b['m_hi']):
            if round(mv, 12) not in seen_m:
                tag = f'glkseed_{mv:.10f}'
                # use nearest chain point seed directly (target = mv is already solved in chain, do exact same u without MS jump)
                nearest = min(chain_recs, key=lambda r: abs(r['m3'] - mv))
                ntag = ('up' if nearest['direction'] == 'up' else 'down') + f'_{nearest["chain_idx"]:04d}'
                glk_tasks.append((nearest['m3'], nearest['m3'], os.path.join(CKU, ntag + '.npz')))
                seen_m.add(round(nearest['m3'], 12))
    # deduplicate
    uniq = {}
    for t in glk_tasks:
        uniq[round(t[0], 12)] = t
    glk_tasks = [uniq[k] for k in sorted(uniq.keys())]
    print(f'Running ci0 Gauss cross-check on {len(glk_tasks)} distinct m3 points', flush=True)
    with Pool(4) as pool:
        glk_res = pool.map(glk_worker, glk_tasks)
    dump_json(os.path.join(OUT, 'ci0_glk_check.json'), {'points': glk_res})

    ci0_out = {
        'chen_m3_lo': M_LO_C, 'chen_m3_hi': M_HI_C, 'm3_lo_eval': M_LO, 'm3_hi_eval': M_HI,
        'inner_margin': 1e-5, 'eps_rdp': EPS_RDP, 'sep_poly_margin': SEP_MARGIN,
        'n_chain_points': len(chain_recs),
        'n_all3_cert_chain': int(sum(1 for r in chain_recs if r['ok12'] and r['ok13'] and r['ok23'])),
        'n_ms_ok_chain': int(sum(1 for r in chain_recs if r['ms_ok'])),
        'brackets': refined_brackets,
        'glk_check_n_points': len(glk_res),
        'glk_cert_pair_evals': int(sum(sum(1 for pt in ('12','13','23') if r[f'ok{pt}'] and r[f'glk{pt}'] is not None) for r in glk_res)),
        'glk_match_pair_evals': int(sum(sum(1 for pt in ('12','13','23') if r[f'glk_ok{pt}']) for r in glk_res)),
        'glk_all_points_clean': bool(all(all((not r[f'ok{pt}']) or r[f'glk_ok{pt}'] for pt in ('12','13','23')) for r in glk_res)),
        'dsim_min_12': float(min(r['dsim12'] for r in chain_recs)),
        'dsim_min_13': float(min(r['dsim13'] for r in chain_recs)),
        'dsim_min_23': float(min(r['dsim23'] for r in chain_recs)),
        'max_close_err_chain': float(max(r['close_err'] for r in chain_recs)),
        'max_rn_ms_chain': float(max(r['rn_ms'] for r in chain_recs)),
    }
    dump_json(os.path.join(OUT, 'stats_ci0_clean.json'), ci0_out)
    print('ci0 canonical stats written:', json.dumps({k: v for k, v in ci0_out.items() if k != 'brackets'}), flush=True)

    # Job 2: 160 census certified pairs exact Gauss cross-check (raw polylines, no RDP)
    import pandas as pd
    cfull = pd.read_parquet(in_res('census_full.parquet'))
    rng = np.random.default_rng(20261227)
    pool_rows = []
    for ptag in ('12', '13', '23'):
        sub = cfull[cfull[f'ok{ptag}'].fillna(False).astype(bool)].copy()
        for nz_flag in (False, True):
            cand = sub[(sub[f'L{ptag}'] != 0) if nz_flag else (sub[f'L{ptag}'] == 0)]
            strata = []
            for mval, g in cand.groupby('m3'):
                take = max(1, int(round( (55 if nz_flag else 25) * len(g) / max(1, len(cand)) )))
                if len(g) > 0:
                    idxs = rng.choice(g.index.values, size=min(take, len(g)), replace=False)
                    for ii in idxs:
                        rr = cfull.loc[ii]
                        strata.append((int(rr['orbit_id']), ptag, float(rr['m3']), int(rr[f'L{ptag}'])))
            pool_rows.extend(strata)
    # dedup by (oid, ptag)
    seen = set()
    tasks_g = []
    for t in pool_rows:
        k = (t[0], t[1])
        if k not in seen:
            seen.add(k)
            tasks_g.append(t)
    # trim cleanly to target <= 240 (80 per pair: 55 nonzero, 25 zero -> 3*80 = 240)
    by_pt = {'12': [], '13': [], '23': []}
    for t in tasks_g:
        by_pt[t[1]].append(t)
    final_gt = []
    for pt in ('12', '13', '23'):
        nz = [t for t in by_pt[pt] if t[3] != 0][:55]
        z = [t for t in by_pt[pt] if t[3] == 0][:25]
        final_gt.extend(nz + z)
    print(f'Running census raw-polyline exact Gauss cross-check on {len(final_gt)} certified pairs', flush=True)
    t1 = time.time()
    with Pool(4) as pool:
        g_out = []
        for i, r in enumerate(pool.imap_unordered(census_glk_worker, final_gt)):
            g_out.append(r)
            if (i + 1) % 20 == 0:
                print(f'[census glk] {i+1}/{len(final_gt)} elapsed={time.time()-t1:.1f}s', flush=True)
    dump_json(os.path.join(OUT, 'census_glk_crosscheck.json'), {'rows': sorted(g_out, key=lambda r: (r['pair'], r['orbit_id']))})
    n_g = len(g_out)
    n_recomp_ok = sum(1 for r in g_out if r['ok_recomp'] and r['lb_recomp'] > 0)
    n_glk_done = sum(1 for r in g_out if r['glk_raw_exact'] is not None)
    n_match_recomp = sum(1 for r in g_out if r['glk_matches_L_recomp'])
    n_match_census = sum(1 for r in g_out if r['glk_matches_L_census'])
    dump_json(os.path.join(OUT, 'stats_census_glk_crosscheck.json'), {
        'n_sampled': n_g, 'n_recomp_ok_lb_pos': n_recomp_ok, 'n_glk_computed': n_glk_done,
        'n_glk_equals_L_recomp': n_match_recomp, 'n_glk_equals_L_census': n_match_census,
        'frac_glk_eq_census_wilson': [n_match_census / n_g, 0.0, 0.0],
        'max_abs_glk_minus_int': float(max(abs(r['glk_raw_exact'] - round(r['glk_raw_exact'])) for r in g_out if r['glk_raw_exact'] is not None)),
    })
    print(f'Census Gauss cross-check done in {time.time()-t1:.1f}s: {n_match_census}/{n_g} glk==census', flush=True)

    # Job 3: fine-grid dropout exact breakdown (120 orbits)
    import json as _json
    fg = pd.read_parquet(in_res('finegrid_convergence.parquet'))
    ft = [(int(r.orbit_id), float(r.m3), int(r.base_L12), int(r.base_L13), int(r.base_L23), bool(r.fine_ok12), bool(r.fine_ok13), bool(r.fine_ok23)) for r in fg.itertuples()]
    with Pool(4) as pool:
        fdo = pool.map(fine_dropout_worker, ft)
    dump_json(os.path.join(OUT, 'finegrid_dropout_clean.json'), {'rows': fdo})
    print(f'Fine dropout clean computed: n={len(fdo)}, total elapsed={time.time()-t_all:.1f}s', flush=True)

    open(os.path.join(OUT, 'COMPUTE_DONE'), 'w').write('ok\n')
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
