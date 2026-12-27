import os, sys, json, time
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg_paths import in_fin, out_dir, chen48_u_dir
import numpy as np
from multiprocessing import Pool
import run_final_compute as rfc


def dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def refine_one_bracket(task):
    ptag, m_a0, m_b0, La, Lb, ta, tb = task
    ua = np.load(os.path.join(rfc.CKU, ta + '.npz'))['u'].astype(np.float64)
    ub = np.load(os.path.join(rfc.CKU, tb + '.npz'))['u'].astype(np.float64)
    pool_u = [(m_a0, ua), (m_b0, ub)]
    ma, mb = float(m_a0), float(m_b0)
    stop_reason = 'width_below_2e-7'
    iters = 0
    extra_vals = []
    while (mb - ma) > 2.0e-7 and iters < 16:
        iters += 1
        mid = 0.5 * (ma + mb)
        nearest = min(pool_u, key=lambda t: abs(t[0] - mid))
        from solver_nb import unpack_u
        Xs, Ts = unpack_u(nearest[1], (len(nearest[1]) - 1) // 18)
        un, rn, okms = rfc.ms_step(nearest[1], np.ascontiguousarray(Xs[0]), float(Ts), mid, (len(nearest[1]) - 1) // 18)
        rec, _ = rfc.analyze_u(un, mid, do_glk=False)
        if rec[f'ok{ptag}'] and rec[f'L{ptag}'] == La:
            ma = float(mid)
            pool_u.append((ma, un))
        elif rec[f'ok{ptag}'] and rec[f'L{ptag}'] == Lb:
            mb = float(mid)
            pool_u.append((mb, un))
        else:
            stop_reason = 'uncertified_corridor_inside' if not rec[f'ok{ptag}'] else f'intermediate_value_{rec[f"L{ptag}"]}'
            extra_vals.append(rec[f'L{ptag}'] if rec[f'ok{ptag}'] else None)
            break
    return {
        'pair': ptag, 'm_lo': float(ma), 'm_hi': float(mb), 'L_lo': int(La), 'L_hi': int(Lb),
        'width': float(mb - ma), 'both_cert': True, 'bisect_iters': int(iters), 'stop_reason': stop_reason,
    }


def main():
    ck = json.load(open(in_fin('ci0_chain_checkpoint.json')))
    chain = sorted(ck['points'], key=lambda r: r['m3'])
    # exact m3 = 1.0 anchor
    u0 = np.load(os.path.join(chen48_u_dir(), 'u_0.npz'))['u'].astype(np.float64)
    K_u = (len(u0) - 1) // 18
    from solver_nb import unpack_u
    X0, T0 = unpack_u(u0, K_u)
    ua, rna, oka = rfc.ms_step(u0, np.ascontiguousarray(X0[0]), float(T0), 1.0, K_u)
    ra, _ = rfc.analyze_u(ua, 1.0, do_glk=False)
    ra.update({'direction': 'anchor', 'chain_idx': 0, 'rn_ms': float(rna), 'ms_ok': bool(oka), 'tag': 'anchor_1'})
    np.savez_compressed(os.path.join(rfc.CKU, 'anchor_1.npz'), u=ua)
    all_pts = sorted(chain + [ra], key=lambda r: r['m3'])
    for r in all_pts:
        r['tag'] = r.get('tag') or (('up' if r['direction'] == 'up' else 'down') + f'_{r["chain_idx"]:04d}')

    tasks = []
    for ptag in ('12', '13', '23'):
        cert = [r for r in all_pts if r[f'ok{ptag}']]
        for a, b in zip(cert[:-1], cert[1:]):
            if a[f'L{ptag}'] != b[f'L{ptag}']:
                tasks.append((ptag, a['m3'], b['m3'], a[f'L{ptag}'], b[f'L{ptag}'], a['tag'], b['tag']))
    print(f'Refining {len(tasks)} tight certified-to-certified brackets', flush=True)
    with Pool(4) as pool:
        tight = pool.map(refine_one_bracket, tasks)
    tight = sorted(tight, key=lambda b: (b['pair'], b['m_lo']))

    # plateaus summary from chain points (plus anchor)
    plateaus = {}
    for ptag in ('12', '13', '23'):
        cert = [r for r in all_pts if r[f'ok{ptag}']]
        segs = []
        for r in cert:
            lv = r[f'L{ptag}']
            if segs and segs[-1]['L'] == lv and (r['m3'] - segs[-1]['m_last']) <= 3.0e-5:
                segs[-1]['m_last'] = float(r['m3'])
                segs[-1]['n_cert'] += 1
            else:
                segs.append({'L': int(lv), 'm_first': float(r['m3']), 'm_last': float(r['m3']), 'n_cert': 1})
        vals = sorted(set(s['L'] for s in segs))
        plateaus[ptag] = {'distinct_cert_values': vals, 'n_distinct_cert_values': len(vals), 'segments': segs}

    all3_cert = [r for r in all_pts if r['ok12'] and r['ok13'] and r['ok23']]
    out = {
        'n_points_including_anchor': len(all_pts),
        'n_chain_points': len(chain),
        'n_all3_cert_points': len(all3_cert),
        'frac_all3_cert_wilson': rfc_wilson(len(all3_cert), len(all_pts)),
        'L12_eq_L23_among_all3_cert': int(sum(1 for r in all3_cert if r['L12'] == r['L23'])),
        'n_all3_cert_for_sym': len(all3_cert),
        'ms_ok_all_points': int(sum(1 for r in all_pts if r['ms_ok'])),
        'tight_brackets': tight,
        'n_tight_brackets_total': len(tight),
        'n_tight_brackets_by_pair': {pt: int(sum(1 for b in tight if b['pair'] == pt)) for pt in ('12', '13', '23')},
        'min_tight_bracket_width': float(min(b['width'] for b in tight)) if tight else None,
        'median_tight_bracket_width': float(np.median([b['width'] for b in tight])) if tight else None,
        'plateaus': plateaus,
        'dsim_min_all': float(min(min(r['dsim12'], r['dsim13'], r['dsim23']) for r in all_pts)),
        'dsim_min_by_pair': {pt: float(min(r[f'dsim{pt}'] for r in all_pts)) for pt in ('12', '13', '23')},
        'dpoly_min_all': float(min(min(r['dpoly12'], r['dpoly13'], r['dpoly23']) for r in all_pts)),
        'dpoly_median_all3_cert': float(np.median([min(r['dpoly12'], r['dpoly13'], r['dpoly23']) for r in all3_cert])) if all3_cert else None,
        'max_close_err': float(max(r['close_err'] for r in all_pts)),
        'max_rn_ms': float(max(r['rn_ms'] for r in all_pts)),
        'profile': [{k: r[k] for k in ('m3', 'T', 'ms_ok', 'ok12', 'L12', 'ok13', 'L13', 'ok23', 'L23', 'dpoly12', 'dpoly13', 'dpoly23', 'dsim12', 'dsim13', 'dsim23')} for r in all_pts],
    }
    dump_json(os.path.join(out_dir('repro_ci0_tight'), 'stats_ci0_tight.json'), out)
    print('tight brackets summary:', {k: v for k, v in out.items() if k not in ('profile', 'plateaus')}, flush=True)
    for pt in ('12', '13', '23'):
        print('plateau', pt, out['plateaus'][pt]['distinct_cert_values'], [(s['L'], round(s['m_first'], 7), round(s['m_last'], 7)) for s in out['plateaus'][pt]['segments'][:20]], flush=True)
    open(os.path.join(out_dir('repro_ci0_tight'), 'TIGHT_DONE'), 'w').write('ok\n')


def rfc_wilson(k, n):
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(k, n, alpha=0.05, method='wilson')
    return [float(k / n), float(lo), float(hi)]


if __name__ == '__main__':
    main()
