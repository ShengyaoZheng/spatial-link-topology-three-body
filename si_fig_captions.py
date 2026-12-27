import json
import os
import numpy as np
import pandas as pd


def _pair_dis(df, col):
    num = 0
    den = 0
    for _, g in df.groupby(col):
        nw = len(g)
        if nw < 2:
            continue
        den += nw * (nw - 1) // 2
        vc = g.groupby(['L12', 'L13', 'L23']).size().values
        eqp = int(sum(v * (v - 1) // 2 for v in vc))
        num += nw * (nw - 1) // 2 - eqp
    return num, den


def supp_figs_tex(C, FIN):
    r12 = C[C['ok12'].fillna(False).astype(bool)]
    r13 = C[C['ok13'].fillna(False).astype(bool)]
    le12 = int((r12['L12'] <= 0).sum())
    neg12 = int((r12['L12'] < 0).sum())
    le13 = int((r13['L13'] <= 0).sum())
    neg13 = int((r13['L13'] < 0).sum())
    assert (le12, neg12, int(r12['L12'].min()), int(r12['L12'].max())) == (7625, 971, -157, 1636)
    assert (le13, neg13, int(r13['L13'].min()), int(r13['L13'].max())) == (2582, 1513, -363, 1629)
    assert (len(r12), len(r13)) == (8639, 4466)
    msz = C.groupby('m3').size()
    assert (int(msz.min()), int(msz.max()), int(msz.median())) == (11, 1504, 362)

    M = json.load(open(os.path.join(FIN, 'master_stats.json'), encoding='utf-8'))
    wl = M['word_link']
    R3 = C[C['ok12'] & C['ok13'] & C['ok23']]
    R3m1 = R3[np.abs(R3['m3'] - 1.0) < 1e-9]
    p_f1 = _pair_dis(R3m1, 'topological_sequence')
    p_r1 = _pair_dis(R3m1, 'reduced_topological_sequence')
    p_fa = _pair_dis(R3, 'topological_sequence')
    p_ra = _pair_dis(R3, 'reduced_topological_sequence')
    for key, pr in [('m3_1__topological_sequence', p_f1), ('m3_1__reduced_topological_sequence', p_r1),
                    ('all_m3__topological_sequence', p_fa), ('all_m3__reduced_topological_sequence', p_ra)]:
        assert (int(wl[key]['same_word_different_link_pair_count']), int(wl[key]['same_word_pair_count'])) == pr, (key, pr)

    phs = json.loads(str(np.load(os.path.join(FIN, 'fig_geometry.npz'), allow_pickle=True)['phs_meta_json']))
    p0, p1 = phs[0], phs[1]
    assert p0['oid'] == 144686 and p1['oid'] == 143105

    s3m = json.load(open(os.path.join(FIN, 's3_example_meta.json'), encoding='utf-8'))
    oa = C[C['orbit_id'] == int(s3m['orbit_id_A'])].iloc[0]
    ob = C[C['orbit_id'] == int(s3m['orbit_id_B'])].iloc[0]
    assert str(oa['reduced_topological_sequence']) == str(ob['reduced_topological_sequence']) == s3m['reduced_word_compact']
    d12 = abs(int(oa['L12']) - int(ob['L12']))
    d13 = abs(int(oa['L13']) - int(ob['L13']))
    d23 = abs(int(oa['L23']) - int(ob['L23']))
    assert (d12, d13, d23) == (269, 291, 291)
    cw_tex = str(s3m['reduced_word_compact']).replace('^', r'\textasciicircum{}')

    blocks = [
        '\n'.join([
            r'\section{Supplementary figures}',
            r'Figures~S1--S3 are produced by \texttt{make\_figures.py} and embedded here as vector PDFs; standalone vector PDFs \texttt{FigS1.pdf}, \texttt{FigS2.pdf}, and \texttt{FigS3.pdf} accompany the submission. The palette uses teal (\texttt{\#0F6B78}) and coral (\texttt{\#E76F51}) for primary contrast series, amber (\texttt{\#E9A03B}) for three-pair aggregates, and neutral greys for reference lines, without boxed legends; each caption states its series colours, data source, statistical measures, and sample sizes.',
            '',
        ]),
        '\n'.join([
            r'\begin{figure}[!htbp]',
            r'\centering',
            r'\includegraphics[width=\textwidth]{FigS1_census_slices_and_records.pdf}',
            (
                r'\caption{\textbf{Census slice resolution, signed linking distributions, and record-magnitude linked orbits.} Source: MS-refined Li--Liao catalogue (\texttt{census\_full.parquet}, $N = 10{,}059$ orbits across 20 mass slices $m_3 = 0.1$--$2.0$); integers computed with the two-tier polyline separation-margin and multi-view projection gates (Methods, Section~4). '
                r'\textbf{(A)} Pair-resolution fraction against $m_3$ for $Lk_{12}$ (coral solid circles), $Lk_{13}$ (teal solid circles), and all three pairs jointly (amber solid circles); lines connect discrete mass slices without smoothing. Slice sizes span $n = 11$ at $m_3 = 0.1$ to $n = 1{,}504$ at $m_3 = 1.0$ (mean $502.95$, median $362$; per-slice $n$ in external Table~S4). '
                rf'\textbf{{(B)}} Empirical quantiles $q \in [0, 1]$ of signed resolved linking integers on a symlog vertical scale (linear within $\pm 10$): $Lk_{{12}}$ on $n = 8{{,}}639$ pair-resolved orbits (coral) and $Lk_{{13}}$ on $n = 4{{,}}466$ pair-resolved orbits (teal); dotted line at $Lk = 0$. Non-positive values account for ${le12:,}/{len(r12):,}$ (${100.0*le12/len(r12):.2f}\%$) of $Lk_{{12}}$ (${neg12}$ strictly negative, range $[-157, 1{{,}}636]$) and ${le13:,}/{len(r13):,}$ (${100.0*le13/len(r13):.2f}\%$) of $Lk_{{13}}$ (${neg13}$ strictly negative, range $[-363, 1{{,}}629]$). '
                r'\textbf{(C)} Spatial curves of bodies 1 (teal) and 2 (coral) for the maximum-$|Lk_{12}|$ orbit O1476(1.0) (\texttt{orbit\_id} $= 144686$, $m_3 = 1$, stability U) projected onto the optimal viewing plane at equal aspect ratio: $Lk_{12} = 1{,}636$, with $Lk_{13}$ and $Lk_{23}$ unresolved (n.r. = not resolved). '
                r'\textbf{(D)} Spatial curves of bodies 1 (teal) and 3 (coral) on the optimal viewing plane of the pair for maximum-$Lk_{13}$ orbit O1431(1.0) (\texttt{orbit\_id} $= 144641$, $m_3 = 1$, stability U): $Lk_{13} = Lk_{23} = 1{,}629$ alongside unresolved $Lk_{12}$, showing symmetry-constrained equality coexisting with pair-specific resolution.'
                r'}'
            ),
            r'\label{fig:si_s1}',
            r'\end{figure}',
            '',
        ]),
        '\n'.join([
            r'\begin{figure}[!htbp]',
            r'\centering',
            r'\includegraphics[width=\textwidth]{FigS2_delayed_close_pass_geometry.pdf}',
            (
                rf'\caption{{\textbf{{Geometry of asynchronous close approaches.}} Two unresolved near-approach configurations in which non-simultaneous curve-to-curve distance $d_{{\mathrm{{local}}}}$ is orders of magnitude smaller than simultaneous star separation $d_{{\mathrm{{same\_time}}}}$, driving the chord-band separation margin $\mathrm{{lb}}$ negative. Curves of body $A$ (teal) and body $B$ (coral) are integrated with DOP853 and plotted in a local orthonormal plane whose horizontal axis $u_1$ points along the closest-approach vector $p_{{A,c}} - p_{{B,c}}$ and vertical axis $u_2$ is orthogonal to it, at equal aspect ratio (closest-point metadata from \texttt{{fig\_geometry.npz}}, \texttt{{phs\_meta\_json}}). Filled dots mark body $A$ at $t_1$ and body $B$ at $t_2$ where closest non-simultaneous approach occurs; the open circle marks body $A$ at the same instant $t_2$, and the dashed teal segment joins body $A$ at $t_1$ to body $A$ at $t_2$ to show how far $A$ travels during the phase lag. Upper-right framed insets enlarge the dotted ellipse neighbourhood. '
                rf'\textbf{{(A)}} Orbit O1476(1.0) (\texttt{{orbit\_id}} $= 144686$, $m_3 = 1$), pair $(2,3)$: $d_{{\mathrm{{local}}}} = {p0["d_local_approach"]:.3e}$, attained at phases $t_1/T = {p0["t1_frac"]:.6f}$ and $t_2/T = {p0["t2_frac"]:.6f}$ (phase separation ${p0["phase_sep_frac"]:.6f}$), whereas simultaneous star separation at $t_1$ is $d_{{\mathrm{{same\_time}}}}(t_1) = {p0["sim_sep_at_t1"]:.5f}$. '
                rf'\textbf{{(B)}} Orbit O1102(0.9) (\texttt{{orbit\_id}} $= 143105$, $m_3 = 0.9$), pair $(1,3)$: $d_{{\mathrm{{local}}}} = {p1["d_local_approach"]:.3e}$ at $t_1/T = {p1["t1_frac"]:.6f}$ and $t_2/T = {p1["t2_frac"]:.6f}$ (phase separation ${p1["phase_sep_frac"]:.6f}$), versus simultaneous star separation $d_{{\mathrm{{same\_time}}}}(t_1) = {p1["sim_sep_at_t1"]:.5f}$.'
                r'}'
            ),
            r'\label{fig:si_s2}',
            r'\end{figure}',
            '',
        ]),
        '\n'.join([
            r'\begin{figure}[!htbp]',
            r'\centering',
            r'\includegraphics[width=\textwidth]{FigS3_additional_words_and_pair_disagreement.pdf}',
            (
                rf'\caption{{\textbf{{Cross-mass symbolic counterexample and pairwise word-disagreement rates.}} Source: \texttt{{census\_full.parquet}} and \texttt{{master\_stats.json}}; three-pair-resolved cohort $n = 3{{,}}515$ ($m_3 = 1$ subset $n = 664$). '
                rf'\textbf{{(A)}} Two three-pair-resolved MS-converged orbits on distinct mass slices sharing the reduced word ({cw_tex} in canonical exponent notation, selected by maximum $|\Delta Lk_{{12}}|$ among cross-mass matches excluding Fig.~2B--C orbits; bodies 1 and 2 drawn in teal and coral in each left/right sub-panel): {s3m["label_A"]} (\texttt{{orbit\_id}} $= {int(oa["orbit_id"])}$, $m_3 = {float(oa["m3"]):.2f}$) with $(Lk_{{12}}, Lk_{{13}}, Lk_{{23}}) = ({int(oa["L12"])}, {int(oa["L13"])}, {int(oa["L23"])})$, and {s3m["label_B"]} (\texttt{{orbit\_id}} $= {int(ob["orbit_id"])}$, $m_3 = {float(ob["m3"]):.2f}$) with $({int(ob["L12"])}, {int(ob["L13"])}, {int(ob["L23"])})$. Their resolved integers differ by $|\Delta Lk_{{12}}| = {d12}$, $|\Delta Lk_{{13}}| = {d13}$, and $|\Delta Lk_{{23}}| = {d23}$, extending the same-mass counterexamples of Fig.~2B--C across mass. '
                rf'\textbf{{(B)}} Proportion of unordered pairs of three-pair-resolved orbits that share an identical stored word yet carry different link triples $(Lk_{{12}}, Lk_{{13}}, Lk_{{23}})$, with exact counts and Wilson 95\% confidence intervals: full word at $m_3 = 1$ (${p_f1[0]}/{p_f1[1]} = {100.0*p_f1[0]/p_f1[1]:.2f}\%$), reduced word at $m_3 = 1$ (${p_r1[0]}/{p_r1[1]} = {100.0*p_r1[0]/p_r1[1]:.2f}\%$), full word across all $m_3$ (${p_fa[0]:,}/{p_fa[1]:,} = {100.0*p_fa[0]/p_fa[1]:.2f}\%$), and reduced word across all $m_3$ (${p_ra[0]:,}/{p_ra[1]:,} = {100.0*p_ra[0]/p_ra[1]:.2f}\%$). Each ratio is a pairwise probability conditioned on two orbits belonging to a word of multiplicity $n_w \ge 2$, distinct from the per-word multi-valued fractions plotted in Fig.~2E.'
                r'}'
            ),
            r'\label{fig:si_s3}',
            r'\end{figure}',
            '',
        ]),
    ]
    out = '\n'.join(blocks)
    for ln in out.splitlines():
        assert ln.count('$') % 2 == 0, ('odd $', ln[:120], ln.count('$'))
        j = 0
        while True:
            k = ln.find('%', j)
            if k < 0:
                break
            nb = 0
            t = k - 1
            while t >= 0 and ln[t] == '\\':
                nb += 1
                t -= 1
            assert nb % 2 == 1, ('unescaped %', ln[max(0, k-20):k+5])
            j = k + 1
    assert out.count('{') == out.count('}'), ('braces', out.count('{'), out.count('}'))
    assert 'Design intention' not in out
    return out
