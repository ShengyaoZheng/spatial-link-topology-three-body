import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import prod_pipeline as pp
from link_vec import link_one_vec, NORMS
from fast_topo_v2 import poly_lk_certified
import gauss_exact as eg
import chen_hf_io as chf
from isotopy_gauss import isotopic_gauss_pair
from run_01_ms_and_census import load_official_table, HERE

def main():
    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    A = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    B = np.column_stack([1.0 + 0.8 * np.cos(t), np.zeros_like(t), 0.8 * np.sin(t)])
    glk = float(eg._exact_glk_core(np.ascontiguousarray(A), np.ascontiguousarray(B)))
    assert abs(glk - -1.0) < 1e-09, f'Hopf exact Gauss link failed: {glk}'
    Lp, okp = poly_lk_certified(np.ascontiguousarray(A), np.ascontiguousarray(B))
    assert okp and Lp == -1, f'poly_lk_certified Hopf failed: {Lp} {okp}'
    lv, dg, _ = link_one_vec(np.ascontiguousarray(A), np.ascontiguousarray(B), NORMS[0])
    assert dg == 0 and int(round(lv)) == -1, f'link_one_vec Hopf failed: {lv} {dg}'
    gv_iso, ec_iso, dmin_iso, isob_iso = isotopic_gauss_pair(A, B, dp_hint=0.2, ec_cap=5e-05, max_prod=30000000)
    assert gv_iso is not None and abs(gv_iso - -1.0) < 1e-06 and (dmin_iso > 2.0 * ec_iso), f'isotopic Gauss Hopf failed: {gv_iso}, {ec_iso}, {dmin_iso}'
    gv_iso0, _, _, _ = isotopic_gauss_pair(B, B + np.array([10.0, 0.0, 0.0]), dp_hint=10.0, ec_cap=5e-05, max_prod=30000000)
    assert gv_iso0 is not None and abs(gv_iso0) < 1e-06, f'isotopic Gauss separated circles failed: {gv_iso0}'
    B2 = B + np.array([10.0, 0.0, 0.0])
    glk0 = float(eg._exact_glk_core(np.ascontiguousarray(A), np.ascontiguousarray(B2)))
    assert abs(glk0) < 1e-09, f'Disjoint circles link should be 0: {glk0}'
    y12 = np.array([0.7, -0.2, 0.4, -0.3, 0.9, -0.5, 0.1, 0.3, 0.2, -0.15, 0.25, 0.35])
    rt = chf.bary_to_qw(chf.qw_to_bary(y12, 0.8))
    assert np.max(np.abs(rt - y12)) < 1e-12, 'barycentric/quaternion-coordinate round trip failed'
    master = load_official_table(os.path.join(HERE, 'initial_conditions_3d_official.txt'), os.path.join(HERE, 'topological_sequences_3d.txt'))
    assert len(master) == 10059 and int(master['orbit_id'].min()) == 137806 and (int(master['orbit_id'].max()) == 147864)
    r0 = master.iloc[0].to_dict()
    assert r0['label'] == 'O1(0.1)' and int(r0['orbit_id']) == 137806
    # official verbatim topological sequences check: raw txt -> load_official_table -> census_full.parquet
    import pandas as pd
    words_direct = {}
    with open(os.path.join(HERE, 'topological_sequences_3d.txt'), encoding='utf-8') as fh:
        for line in fh:
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) == 3 and parts[0].strip().startswith('O_{'):
                lab = parts[0].strip().replace('O_{', 'O').replace('}', '').replace('_', '')
                assert lab not in words_direct
                words_direct[lab] = (parts[1].strip(), parts[2].strip())
    assert len(words_direct) == 10059, len(words_direct)
    cens = pd.read_parquet(os.path.join('reference_data', 'results', 'census_full.parquet'))
    assert len(cens) == 10059 and cens['label'].nunique() == 10059
    assert set(cens['label']) == set(words_direct)
    lab_to_cens = {r['label']: r for _, r in cens.iterrows()}
    master_by_label = master.set_index('label')
    n_full_nonnull_match = 0
    n_red_nonnull_match = 0
    n_null_full = 0
    for lab, (fw, rw) in words_direct.items():
        cr = lab_to_cens[lab]
        f_par = str(cr['topological_sequence'])
        r_par = str(cr['reduced_topological_sequence'])
        assert str(master_by_label.loc[lab, 'topological_sequence']) == fw
        assert str(master_by_label.loc[lab, 'reduced_topological_sequence']) == rw
        if fw != 'NULL':
            assert f_par == fw, f'full word mismatch at {lab}'
            assert set(fw) <= set('123'), f'unexpected char in {lab}'
            n_full_nonnull_match += 1
        else:
            assert f_par == 'NULL', f'expected literal NULL at {lab}, got {f_par[:20]}'
            n_null_full += 1
        if rw != 'NULL':
            assert r_par == rw, f'reduced word mismatch at {lab}'
            n_red_nonnull_match += 1
        else:
            assert r_par == 'NULL'
    assert n_full_nonnull_match == 10056 and n_null_full == 3 and n_red_nonnull_match == 10051
    print(f'Official source file check: full sequences verbatim {n_full_nonnull_match}/10056 non-NULL (+{n_null_full} literal NULL), reduced sequences verbatim {n_red_nonnull_match}/10051 non-NULL, all cross-checked against official topological_sequences_3d.txt.')
    out = pp.run_one_census(r0)
    assert out['mrn'] < 1e-05, f"MS residual too large: {out['mrn']}"
    assert out['ok12'] and (int(out['L12']), int(out['L13']), int(out['L23'])) == (-2, 0, 0), f"O1(0.1) link mismatch: {out['L12']}, {out['L13']}, {out['L23']}"
    print(f"O1(0.1) MS residual mrn={out['mrn']:.3e}, certified triple=({out['L12']}, {out['L13']}, {out['L23']})")
    print('SMOKE TEST PASSED (including official topological_sequences_3d.txt verbatim 10,056/10,056 full-word match and 10,051/10,051 reduced-word match)')
if __name__ == '__main__':
    main()
