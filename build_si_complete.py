
import subprocess, shutil, numpy as np
import os
import sys
import re
import json
import math
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_P = HERE
REF = os.path.join(HERE, 'reference_data')
STANDALONE = os.path.isdir(REF) and not os.path.isdir(os.path.join(HERE, 'results_final'))
P = HERE if STANDALONE else (os.environ.get('THREE_BODY_ROOT') or DEF_P)
if STANDALONE:
    OUT_ROOT = os.path.join(HERE, 'repro_si')
else:
    OUT_ROOT = os.path.join(P, 'results_final')
os.makedirs(OUT_ROOT, exist_ok=True)

sys.path.insert(0, HERE)
if not STANDALONE:
    sys.path.insert(0, os.path.join(P, 'scripts'))
    sys.path.insert(0, os.path.join(P, 'scripts_final'))

import numpy as np
import pandas as pd
import fast_topo_v2 as ft
from si_selection_block import r5_null_sentence, selection_sensitivity_tex, o2_control_para, s26_bh_tail

if STANDALONE:
    FIN = os.path.join(REF, 'results_final')
    R_RES = os.path.join(REF, 'results')
    SUB_IN = os.path.join(REF, 'submission_files')
    REV_DIR = os.path.join(REF, 'results_final', 'revision_v2')
    FIG_DIR = os.path.join(REF, 'figures')
else:
    FIN = os.path.join(P, 'results_final')
    R_RES = os.path.join(P, 'results')
    SUB_IN = os.path.join(FIN, 'submission_files')
    REV_DIR = os.path.join(FIN, 'revision_v2')
    FIG_DIR = os.path.join(FIN, 'figures')

SUB = os.path.join(OUT_ROOT, 'submission_files')
os.makedirs(SUB, exist_ok=True)
BUILD = os.path.join(OUT_ROOT, 'si_build')
os.makedirs(BUILD, exist_ok=True)

M = json.load(open(os.path.join(FIN, 'master_stats.json'), encoding='utf-8'))
SY = json.load(open(os.path.join(FIN, 'symmetry_verified_final.json'), encoding='utf-8'))
G0 = json.load(open(os.path.join(FIN, 'ci0_gates_exact.json'), encoding='utf-8'))
FF = json.load(open(os.path.join(FIN, 'ci0_fivefold_verified.json'), encoding='utf-8'))
CM = json.load(open(os.path.join(FIN, 'ci0_corridor_minimize_audit.json'), encoding='utf-8'))
ICE = json.load(open(os.path.join(FIN, 'interval_coverage_exact.json'), encoding='utf-8'))
NSENS = json.load(open(os.path.join(FIN, 'word_null_sensitivity.json'), encoding='utf-8'))
S3M = json.load(open(os.path.join(FIN, 's3_example_meta.json'), encoding='utf-8'))
RC = json.load(open(os.path.join(REV_DIR, 'revision_canonical_numbers.json'), encoding='utf-8'))
BC = json.load(open(os.path.join(REV_DIR, 'branch_continuity_audit.json'), encoding='utf-8'))

C = pd.read_parquet(os.path.join(R_RES, 'census_full.parquet'))
CH48 = pd.read_parquet(os.path.join(R_RES, 'chen48_baseline.parquet'))
CH_AD = pd.read_parquet(os.path.join(R_RES, 'chen48_mass_adaptive.parquet'))
CH_T154 = pd.read_parquet(os.path.join(R_RES, 'chen_tableS1_154.parquet'))
PR = pd.read_parquet(os.path.join(FIN, 'ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
TIGHT = json.load(open(os.path.join(FIN, 'stats_ci0_tight.json'), encoding='utf-8'))
GLK_C = json.load(open(os.path.join(FIN, 'census_glk_crosscheck.json'), encoding='utf-8'))['rows']
GLK_0 = json.load(open(os.path.join(FIN, 'ci0_glk_check.json'), encoding='utf-8'))['points']

S1CSV = pd.read_csv(os.path.join(SUB_IN, 'Table_S1_chen48_intervals.csv'), encoding='utf-8-sig')
S2CSV = pd.read_csv(os.path.join(SUB_IN, 'Table_S2_ci0_chain_profile.csv'), encoding='utf-8-sig')
S3CSV = pd.read_csv(os.path.join(SUB_IN, 'Table_S3_phantom_audit_840.csv'), encoding='utf-8-sig')
S4CSV = pd.read_csv(os.path.join(SUB_IN, 'Table_S4_census_by_mass_m3.csv'), encoding='utf-8-sig')

BAD_DOIS = [
    '10.1090/S0002-9947-1928-1501209-4', '10.1007/978-1-4612-1047-2',
    '10.1137/1.9780898719387', '10.1007/s11433-025-2739-2',
    '10.1088/0951-7715/26/4/855', '10.1007/s00220-006-0115-0',
    '10.1016/0375-9601(94)90034-6',
]


def tex(s):
    s = str(s)
    rep = {
        '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
        '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
        '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
    }
    return ''.join(rep.get(ch, ch) for ch in s)


def pct(x, d=2):
    return f'{100.0 * float(x):.{d}f}'


def fp(v, d=4):
    return f'{float(v):.{d}f}'


def fe(v, d=2):
    s = f'{float(v):.{d}e}'
    m, e = s.split('e')
    return f'${m} \\times 10^{{{int(e)}}}$'


def pval(p):
    p = float(p)
    if p == 0:
        return r'$P < 10^{-300}$'
    if p < 1e-4:
        return fe(p, 2)
    return f'$P = {p:.4f}$'


def pw(p):
    p = float(p)
    if p < 1e-4:
        return fe(p, 2)
    return f'${p:.4f}$'


def wdict(w, d=2):
    return f"{int(w['k'])}/{int(w['n'])} ({pct(w['p'], d)}\\%; Wilson [{pct(w['lo'], d)}\\%, {pct(w['hi'], d)}\\%])"


def ci_list(lohi, d=4):
    return f"[{lohi[0]:.{d}f}, {lohi[1]:.{d}f}]"


def rfrac(lohi, d=4):
    return f"{lohi[0]:.{d}f}--{lohi[1]:.{d}f}"


TABLE_LABELS = []


def row_tex(cells, ncols):
    cells = [str(c) for c in cells]
    assert len(cells) == ncols, f'expected {ncols} cells, got {len(cells)}: {cells[:2]}'
    return ' & '.join(cells) + r' \\' + '\n'


def sci_tex(x, digits=3):
    mant, exp_s = f"{float(x):.{digits}e}".split('e')
    return rf"{mant} \times 10^{{{int(exp_s)}}}"


def add_tabx(label, caption, colspec, headers, rows, ncols, note=None, font=r'\small', tabcolsep='4pt', placement='!htbp'):
    assert label not in TABLE_LABELS, f'duplicate label {label}'
    TABLE_LABELS.append(label)
    out = []
    out.append(f'\\begin{{table}}[{placement}]\n\\centering\n')
    out.append(f'\\caption{{{caption}}}\\label{{tab:{label}}}\n')
    out.append(f'{{\\{font} \\setlength{{\\tabcolsep}}{{{tabcolsep}}} \\renewcommand{{\\arraystretch}}{{1.18}}\n')
    out.append(f'\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{colspec}@{{}}}}\n\\toprule\n')
    assert len(headers) == ncols, f'headers {len(headers)} != ncols {ncols}'
    ctoks = colspec.split()
    assert len(ctoks) == ncols and all(t in {'L', 'C', 'R'} for t in ctoks), f'bad colspec {colspec} for ncols {ncols}'
    out.append(' & '.join('\\textbf{' + str(h) + '}' for h in headers) + r' \\' + '\n')
    out.append('\\midrule\n')
    for r in rows:
        out.append(' & '.join(str(c) for c in r) + r' \\' + '\n')
        assert len(r) == ncols
    out.append('\\bottomrule\n\\end{tabularx}\n}\\par\n')
    if note:
        out.append('\\par\\vspace{5pt}\\noindent{\\footnotesize\\raggedright ' + note + '\\par}\\par\\vspace{4pt}\n')
    out.append('\\end{table}\n\n')
    return ''.join(out)


L = []
A = L.append

A(r'''\documentclass[10pt,a4paper]{article}
\usepackage{amsmath,amssymb,amsthm}
\usepackage[a4paper,left=2.0cm,right=2.0cm,top=2.2cm,bottom=2.2cm,includeheadfoot,headheight=14pt]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{tabularx}
\usepackage{array}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{lmodern}
\providecommand{\texorpdfstring}[2]{#1}
\usepackage{xurl}
\usepackage{setspace}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\newcolumntype{R}{>{\raggedleft\arraybackslash}X}
\captionsetup{labelfont=bf,labelsep=period,font=small}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thesubsection}{S\arabic{section}.\arabic{subsection}}
\renewcommand{\thetable}{S\arabic{table}}
\setcounter{table}{4}
\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{figure}{0}
\newtheorem{theorem}{Theorem}
\renewcommand{\thetheorem}{S\arabic{theorem}}
\newtheorem{lemma}{Lemma}
\renewcommand{\thelemma}{S\arabic{lemma}}
\newtheorem{corollary}{Corollary}
\renewcommand{\thecorollary}{S\arabic{corollary}}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize Supplementary Material}
\fancyhead[R]{\footnotesize Shengyao Zheng}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\setstretch{1.10}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\graphicspath{{@FIGDIR@/}}
\begin{document}
''')

A(r'''
\begin{center}
{\Large\bfseries Supplementary Material\par}
\vspace{0.6em}
{\large Linking topology of spatial three-body orbits: symmetry selection, syzygy non-uniqueness, and collision-free reconnection\par}
\vspace{0.6em}
Shengyao Zheng\\[2pt]
School of Public Health, Anhui Medical University, 81 Meishan Road, Hefei, Anhui 230032, China\\
Email: 15357702870@163.com \quad ORCID: 0009-0003-0271-2909
\end{center}
\vspace{0.8em}

\textbf{Index and organization of the Supplementary Material.}
Machine-readable data tables \textbf{Table S1}--\textbf{Table S4} are supplied as four separate comma-separated values (CSV, UTF-8 with byte-order mark) files accompanying the manuscript and are not re-typeset here:
\begin{itemize}[leftmargin=2em,itemsep=2pt,topsep=3pt]
\item \textbf{Table S1} (\texttt{Table\_S1\_chen48\_intervals.csv}, $n = 48$ rows, @SZ1@ bytes): baseline $m_3 = 1$ resolved integers, Chen full and inner $1\%$ windows, visited ranges, relative coverage of inner-window boundaries, and per-pair resolved linking-number change indicators for the 48 linearly stable mass intervals.
\item \textbf{Table S2} (\texttt{Table\_S2\_ci0\_chain\_profile.csv}, $n = 247$ rows, @SZ2@ bytes): complete $m_3$-ordered chain profile for interval $ci = 0$ (Chen Table S1 entry 6), including $m_3$, period $T$, multiple-shooting flag \texttt{ms\_ok}, per-pair resolution flags \texttt{ok12}, \texttt{ok13}, \texttt{ok23} and resolved integers (\texttt{L12}, \texttt{L13}, \texttt{L23}; blank cells when the corresponding pair is unresolved), 3D polyline separations \texttt{dpoly12}, \texttt{dpoly13}, \texttt{dpoly23}, and equal-time stellar separations \texttt{dsim12}, \texttt{dsim13}, \texttt{dsim23} evaluated on 45{,}000 phases.
\item \textbf{Table S3} (\texttt{Table\_S3\_phantom\_audit\_840.csv}, $n = 840$ rows, @SZ3@ bytes): independent per-pair audit of $280$ orbits ($160$ sampled within non-all-three-resolved strata and $120$ all-three-resolved orbits), reporting census resolution label \texttt{ok\_census} and integer (\texttt{L\_census} blank when unresolved), separation-margin bound \texttt{lb\_fine}, 3D polyline and equal-time distances, 24-direction projection diagnostics, non-circular angular-momentum-axis projection \texttt{Lperp\_val} and \texttt{Lperp\_nonzero} (blank \texttt{Lperp\_val} when the direction is degenerate).
\item \textbf{Table S4} (\texttt{Table\_S4\_census\_by\_mass\_m3.csv}, $n = 20$ rows, @SZ4@ bytes): slice-by-slice resolution rates with Wilson 95\% confidence intervals and conditional non-zero and symmetry statistics for the 20 mass slices $m_3 \in \{0.1, 0.2, \dots, 2.0\}$.
\end{itemize}
Embedded tables in this PDF run from \textbf{Table S5} through \textbf{Table S28} and are numbered sequentially by \LaTeX{} (Table~S28 gives per-stratum and leave-one-stratum-out sensitivity of the exploratory conditional rank tests). Figures \textbf{S1--S3} are embedded as vector PDF graphics in Section~S6 and are also supplied in the package as standalone vector files (\texttt{FigS1.pdf}, \texttt{FigS2.pdf}, and \texttt{FigS3.pdf}) for optional use. Terminology convention: mathematical statements (Theorems~\ref{thm:llsym}, \ref{thm:gen_sym}, and \ref{thm:locconst}) and the isotopy-tube bound of Lemma~\ref{lem:isotopy} are \emph{proved}; exact Gauss solid-angle integers are evaluated on fixed coarsened polygon pairs whose isotopy to the reconstructed fixed polygons is guaranteed by Lemma~\ref{lem:isotopy}; and integers obtained on census or continuation trajectories through the two-tier polyline separation-margin and multi-view projection gates are termed \emph{numerically resolved} (unresolved otherwise). Function names \texttt{poly\_lk\_certified} and \texttt{certify\_orbit} retain their source-code spelling. Unresolved integers are blank cells in CSV files and marked \emph{n.r.} (\emph{not resolved}) where an in-text or in-panel symbol is needed (notably the $m_3 = 1$ baseline triple column of the 48-interval table and panel annotations of Fig.~S1); no numerical sentinel value is ever substituted. CIs denote 95\% confidence intervals; \textquotedblleft Wilson CI\textquotedblright\ refers to the two-sided Wilson score interval with $\alpha = 0.05$. Literature works in this Supplementary Material are cited directly by author, year, and link; the main manuscript uses numbered citations.

\textbf{Notation and indexing conventions.}
For census index $ci \in \{0,1,\dots,47\}$, $ci$ denotes the index in \texttt{mass.json} (Chen's OpenPhysics-Bench data release; Chen et al., 2026, preprint \url{https://arxiv.org/abs/2612.37210}, dataset \url{https://huggingface.co/datasets/OpenPhysics-Bench/three-body-stability}, CC BY 4.0), whereas \texttt{entry} denotes the 1-based row number (1--154) in Chen's Table S1. The mapping between $ci$ and \texttt{entry} is not the identity: for example, $ci = 0$ corresponds to \texttt{entry} $= 6$, $ci = 43$ to \texttt{entry} $= 47$, and $ci = 45$ to \texttt{entry} $= 48$. A pair of bodies $i, j \in \{1,2,3\}$ with $i < j$ is indexed by the two-character string $ij$ (\texttt{12}, \texttt{13}, or \texttt{23}), and its linking number is $Lk_{ij} = \mathrm{Lk}(C_i, C_j)$. Our fixed sign convention assigns linking number $-1$ to the left-handed (or right-handed, as fixed by orientation in \texttt{gauss\_exact.py}) Hopf link reference; specifically, the reference Hopf link used to calibrate the code evaluates to $Lk = -1$. To avoid any convention ambiguity, all statements of invariance or change are sign-convention covariant, and $Lk_{13} = Lk_{23}$ is invariant under simultaneous sign reversal of all linking numbers.
'''.replace('@SZ1@', f'{os.path.getsize(os.path.join(SUB_IN, "Table_S1_chen48_intervals.csv")):,}')
 .replace('@SZ2@', f'{os.path.getsize(os.path.join(SUB_IN, "Table_S2_ci0_chain_profile.csv")):,}')
 .replace('@SZ3@', f'{os.path.getsize(os.path.join(SUB_IN, "Table_S3_phantom_audit_840.csv")):,}')
 .replace('@SZ4@', f'{os.path.getsize(os.path.join(SUB_IN, "Table_S4_census_by_mass_m3.csv")):,}'))

C_T = M['census']
A(r'''
\section{Analytical framework: symmetry theorems, group exhaustiveness, and topological reconnection}
\subsection{Equations of motion, state-vector layout, and Li--Liao symmetric initial conditions}
We study the spatial three-body problem with Newtonian gravitational constant $G = 1$, masses $m_1 = m_2 = 1$, and third-body mass $m_3 > 0$, in dimensionless coordinates:
\begin{equation}
\ddot{\mathbf r}_i = \sum_{j \ne i} \frac{m_j\,(\mathbf r_j - \mathbf r_i)}{\|\mathbf r_j - \mathbf r_i\|^3}, \qquad i \in \{1,2,3\}.
\end{equation}
In our numerical routines, the 18-dimensional state vector is ordered as
\begin{equation}
y = (r_{1,x},r_{1,y},r_{1,z},\; r_{2,x},r_{2,y},r_{2,z},\; r_{3,x},r_{3,y},r_{3,z},\; v_{1,x},v_{1,y},v_{1,z},\; v_{2,x},v_{2,y},v_{2,z},\; v_{3,x},v_{3,y},v_{3,z}) \in \mathbb R^{18},
\end{equation}
so positions occupy indices $y[0:9]$ reshaped as $(3,3)$ and velocities occupy indices $y[9:18]$ reshaped as $(3,3)$ (Python zero-based slicing); they are \emph{not} interleaved in blocks of six. For multiple shooting with $K$ nodes, the shooting vector $u$ has length $18K + 1$ and stores the $K$ node states (each of length $18$) followed by the scalar period $T$; node intervals have duration $T/K$.

The Li--Liao three-dimensional periodic-orbit database (Li and Liao, 2026; official data repository \url{https://github.com/sjtu-liao/three-body}) parametrizes its initial conditions by four offsets $(z_0, v_x, v_y, v_z)$ relative to equal masses $m_1 = m_2 = 1$ and collinear positions $(-1,0,0)$ and $(1,0,0)$, with mass-$m_3$ body initially on the $z$-axis. The exact 18-dimensional initial state constructed by \texttt{prod\_pipeline.state\_from\_ic} is
\begin{equation}
\begin{aligned}
\mathbf r_1(0) &= (-1, 0, 0), &
\mathbf r_2(0) &= (1, 0, 0), &
\mathbf r_3(0) &= (0, 0, z_0),\\
\mathbf v_1(0) &= (v_x, v_y, v_z), &
\mathbf v_2(0) &= (v_x, v_y, -v_z), &
\mathbf v_3(0) &= \left(-\frac{2v_x}{m_3}, -\frac{2v_y}{m_3}, 0\right).
\end{aligned}
\end{equation}
Total linear momentum vanishes identically: $\sum_{b=1}^{3} m_b \mathbf v_b(0) = \mathbf 0$. We verified that the local official initial-condition file (\texttt{initial\_condition\_of\_3D\_periodic\_orbits.txt} from the Li--Liao repository, archived with our reproduction code under the filename \texttt{initial\_conditions\_3d\_official.txt}) reproduces the cached initial parameters with absolute difference $0.0$.

Define the linear phase-space involution $\mathcal R$ acting on positions and velocities by
\begin{equation}
(\mathbf r_a, \mathbf v_a) \;\longmapsto\; (\mathbf r'_a, \mathbf v'_a) = \bigl(M\,\mathbf r_{\pi(a)},\; -M\,\mathbf v_{\pi(a)}\bigr), \qquad \pi = (1\;2),\quad M = \operatorname{diag}(-1,-1,1).
\end{equation}
Note that $M$ is a \textbf{proper rotation} about the $z$-axis by angle $\pi$: $\det M = (-1)(-1)(+1) = +1$, $M^{\mathsf T}M = I$, and $M^2 = I$. It is \emph{not} a reflection (a reflection in the $xy$-plane would have $M = \operatorname{diag}(1,1,-1)$ and $\det M = -1$, which reverses rather than preserves linking sign and does not fix these initial conditions).
''')

A(add_tabx(
    'ic_sym',
    r'Exact invariance of all 18 initial-condition coordinates of the Li--Liao three-dimensional family under the phase-space symmetry $\mathcal R(\mathbf r_a, \mathbf v_a) = (M\mathbf r_{\pi(a)}, -M\mathbf v_{\pi(a)})$. Every entry is an exact algebraic identity, independent of $(z_0, v_x, v_y, v_z, m_3)$.',
    'L L L L C', ['Initial coordinate', 'Original value at $t=0$', 'Image under $\mathcal R$ (formula)', 'Evaluated image', 'Exact match'],
    [
        [r'$\mathbf r_1(0)$', r'$(-1,0,0)$', r'$M\mathbf r_2(0)$', r'$(-1,0,0)$', r'Yes ($0.0$)'],
        [r'$\mathbf r_2(0)$', r'$(1,0,0)$', r'$M\mathbf r_1(0)$', r'$(1,0,0)$', r'Yes ($0.0$)'],
        [r'$\mathbf r_3(0)$', r'$(0,0,z_0)$', r'$M\mathbf r_3(0)$', r'$(0,0,z_0)$', r'Yes ($0.0$)'],
        [r'$\mathbf v_1(0)$', r'$(v_x,v_y,v_z)$', r'$-M\mathbf v_2(0) = -(-v_x,-v_y,-v_z)$', r'$(v_x,v_y,v_z)$', r'Yes ($0.0$)'],
        [r'$\mathbf v_2(0)$', r'$(v_x,v_y,-v_z)$', r'$-M\mathbf v_1(0) = -(-v_x,-v_y,v_z)$', r'$(v_x,v_y,-v_z)$', r'Yes ($0.0$)'],
        [r'$\mathbf v_3(0)$', r'$(-2v_x/m_3,\,-2v_y/m_3,\,0)$', r'$-M\mathbf v_3(0) = -(2v_x/m_3,\,2v_y/m_3,\,0)$', r'$(-2v_x/m_3,\,-2v_y/m_3,\,0)$', r'Yes ($0.0$)'],
    ],
    5,
    note=r'The minus sign in the velocity transformation $\mathbf v_a(0) \mapsto -M\mathbf v_{\pi(a)}(0)$ combines body permutation with time reversal. Omitting this minus sign is a frequent source of spurious residuals.',
    font=r'\footnotesize',
))

A(r'''
\subsection{The Li--Liao reversible symmetry and \texorpdfstring{$Lk_{13} = Lk_{23}$}{Lk13 = Lk23}}
We recall two elementary invariance properties of the Gauss linking integral for oriented closed curves $X, Y \subset \mathbb R^3$ parameterized by $\gamma_X: [0,T_1] \to \mathbb R^3$ and $\gamma_Y: [0,T_2] \to \mathbb R^3$:
\begin{equation}
\mathrm{Lk}(X, Y) = \frac{1}{4\pi}\int_0^{T_1}\!\!\int_0^{T_2} \frac{(\gamma_X(s) - \gamma_Y(s')) \cdot \bigl(\dot\gamma_X(s) \times \dot\gamma_Y(s')\bigr)}{\|\gamma_X(s) - \gamma_Y(s')\|^3}\,\mathrm{d}s'\,\mathrm{d}s.
\end{equation}
(i) \emph{Simultaneous reversal of both orientations:} replacing $(X,Y)$ by $(-X,-Y)$ (oriented opposite to $X,Y$) reparameterizes $s \mapsto T_1 - s$ and $s' \mapsto T_2 - s'$. Both differential forms acquire a factor $(-1)^2 = +1$ while $(-\dot\gamma_X) \times (-\dot\gamma_Y) = +\dot\gamma_X \times \dot\gamma_Y$, hence $\mathrm{Lk}(-X,-Y) = \mathrm{Lk}(X,Y)$.
(ii) \emph{Proper orthogonal transformation:} for any $M \in O(3)$ with $\det M = +1$ (and indeed $\det M = \pm1$), substituting $u = \gamma_X(s) - \gamma_Y(s')$ and using $M(\dot\gamma_X \times \dot\gamma_Y) = (\det M)\, (M\dot\gamma_X \times M\dot\gamma_Y)$ for orthogonal $M$ and $\|M u\| = \|u\|$ gives $\mathrm{Lk}(MX, MY) = (\det M)\,\mathrm{Lk}(X,Y)$. In particular, $\mathrm{Lk}(MX, MY) = \mathrm{Lk}(X,Y)$ whenever $\det M = +1$. By contrast, an improper reflection ($\det M = -1$) would flip the sign: $\mathrm{Lk}(MX,MY) = -\mathrm{Lk}(X,Y)$. This sign distinction explains why rotation by $\pi$ and reflection must never be conflated.

\begin{theorem}[Li--Liao reversible symmetry and linking-number identity]\label{thm:llsym}
Suppose the initial condition satisfies the six vector identities $\mathbf r_a(0) = M\mathbf r_{\pi(a)}(0)$ and $\mathbf v_a(0) = -M\mathbf v_{\pi(a)}(0)$ $(a=1,2,3)$ with $M = \operatorname{diag}(-1,-1,1)$ and $\pi = (1\;2)$, and suppose the Newtonian trajectory is collision-free on $[-T,T]$. Then for all $t \in \mathbb R$,
\begin{equation}
\mathbf r_1(t) = M\,\mathbf r_2(-t), \qquad \mathbf r_2(t) = M\,\mathbf r_1(-t), \qquad \mathbf r_3(t) = M\,\mathbf r_3(-t),
\end{equation}
and consequently the closed spatial orbit curves $C_i = \{\mathbf r_i(t): t \in [0,T]\}$ satisfy $Lk_{13} = Lk_{23}$, i.e., $\mathrm{Lk}(C_1,C_3) = \mathrm{Lk}(C_2,C_3)$.
\end{theorem}

\begin{proof}
We proceed in three steps.

\emph{Step 1: initial conditions fixed by $\mathcal R$.} By hypothesis and the explicit construction above, $M\mathbf r_{\pi(a)}(0) = \mathbf r_a(0)$ and $-M\mathbf v_{\pi(a)}(0) = \mathbf v_a(0)$ for all $a$ (Table~\ref{tab:ic_sym}).

\emph{Step 2: trajectory symmetry for all $t$.} Define new curves $\tilde{\mathbf r}_a(t) = M\,\mathbf r_{\pi(a)}(-t)$ for $a \in \{1,2,3\}$. Differentiating twice with respect to $t$ gives $\ddot{\tilde{\mathbf r}}_a(t) = M\,\ddot{\mathbf r}_{\pi(a)}(-t) = M\,\mathbf f_{\pi(a)}(\mathbf r(-t))$, where $\mathbf f_b(\mathbf r) = \sum_{c \ne b} m_c(\mathbf r_c - \mathbf r_b)/\|\mathbf r_c - \mathbf r_b\|^3$. On the other hand, because $\det M \ne 0$ implies orthogonal invariance of norms and $m_1 = m_2$ implies $m_{\pi(b)} = m_b$ for all $b \in \{1,2,3\}$,
\begin{equation}
\mathbf f_a(\tilde{\mathbf r}(t)) = \sum_{b \ne a} \frac{m_b\,(M\mathbf r_{\pi(b)}(-t) - M\mathbf r_{\pi(a)}(-t))}{\|\mathbf r_{\pi(b)}(-t) - \mathbf r_{\pi(a)}(-t)\|^3}
= M \sum_{c \ne \pi(a)} \frac{m_c\,(\mathbf r_c(-t) - \mathbf r_{\pi(a)}(-t))}{\|\mathbf r_c(-t) - \mathbf r_{\pi(a)}(-t)\|^3} = M\,\mathbf f_{\pi(a)}(\mathbf r(-t)),
\end{equation}
where the penultimate equality uses the bijection $b \mapsto c = \pi(b)$ from $\{b : b \ne a\}$ to $\{c : c \ne \pi(a)\}$ together with $m_b = m_{\pi(b)}$ (this uses $m_1 = m_2$ and $m_3$ arbitrary; $\pi(3) = 3$). Hence $\ddot{\tilde{\mathbf r}}_a = \mathbf f_a(\tilde{\mathbf r})$. Moreover, by Step 1, $\tilde{\mathbf r}_a(0) = M\mathbf r_{\pi(a)}(0) = \mathbf r_a(0)$ and $\dot{\tilde{\mathbf r}}_a(0) = -M\mathbf v_{\pi(a)}(0) = \mathbf v_a(0)$. Since Newtonian gravitation is locally Lipschitz along a collision-free orbit, the Picard--Lindel\"of uniqueness theorem implies $\tilde{\mathbf r}_a(t) = \mathbf r_a(t)$ for all $t$ in the non-collision domain (and by continuation on the whole periodic orbit). Differentiating $\mathbf r_a(t) = M\mathbf r_{\pi(a)}(-t)$ with respect to $t$ yields $\mathbf v_a(t) = -M\mathbf v_{\pi(a)}(-t)$.

\emph{Step 3: linking-number identity.} From $\mathbf r_2(t) = M\mathbf r_1(-t)$ and $\mathbf r_3(t) = M\mathbf r_3(-t)$ (using $M^2 = I$ to write $\mathbf r_3(-u) = M\mathbf r_3(u)$ and $\mathbf r_2(-u) = M\mathbf r_1(u)$), we compute
\begin{equation}
\begin{aligned}
\mathrm{Lk}(C_2, C_3)
&= \mathrm{Lk}\bigl(\{\mathbf r_2(u)\}, \{\mathbf r_3(u)\}\bigr) \\
&= \mathrm{Lk}\bigl(\{\mathbf r_2(-u)\}, \{\mathbf r_3(-u)\}\bigr)\\
&= \mathrm{Lk}\bigl(\{M\mathbf r_1(u)\}, \{M\mathbf r_3(u)\}\bigr) &&\text{(since $\mathbf r_2(-u)=M\mathbf r_1(u)$, $\mathbf r_3(-u)=M\mathbf r_3(u)$)}\\
&= (\det M)\,\mathrm{Lk}\bigl(\{\mathbf r_1(u)\}, \{M^{-1}M\mathbf r_3(u)\}\bigr) = (\det M)\,\mathrm{Lk}(C_1, C_3) = \mathrm{Lk}(C_1, C_3),
\end{aligned}
\end{equation}
because $\det M = +1$. This identity holds regardless of stability class (linearly stable $S$ or unstable $U$), mass ratio $m_3$, word length, or linking-number magnitude.
\end{proof}

We emphasize what Theorem~\ref{thm:llsym} does and does not assert. It asserts $Lk_{13} = Lk_{23}$ (equality between two specific pairs sharing body~3), \emph{not} $Lk_{12} = Lk_{13}$. Indeed, in the census data, $Lk_{13} = Lk_{23}$ holds on \textbf{4,307/4,307} ($100\%$) of orbits where both pairs (1,3) and (2,3) are resolved (Wilson 95\% CI $[99.91\%, 100.00\%]$), and on all $3,515/3,515$ three-pair-resolved orbits, whereas $Lk_{12} = Lk_{13}$ holds on only $545/3,515$ ($15.50\%$, Wilson 95\% CI $[14.35\%, 16.74\%]$).
''')

A(r'''
\subsection{Independent ODE integration test of the symmetry identity}
To verify that Theorem~\ref{thm:llsym} is realized by our numerical integrator and initial-state reconstruction, we selected five non-planar Li--Liao census orbits ($|z_0|$ bounded away from zero; selection seed $20261227$) and integrated them independently in forward time from $0$ to $+T$ and in backward time from $0$ to $-T$ using \texttt{scipy.integrate.solve\_ivp} with DOP853, $\mathrm{rtol}=10^{-13}$, $\mathrm{atol}=10^{-15}$, and dense polynomial output. For backward integration we deliberately avoided passing negative \texttt{t\_eval} arrays or evaluating positive times on a backward solution object (both can cause out-of-interval polynomial extrapolation artefacts in SciPy); instead we evaluated the backward dense-output interpolant explicitly at negative times $s \in \{-t : t \in [0,T]\}$. At $2{,}001$ time phases $t \in [0,T]$ we compared the forward state $(\mathbf r_1(t),\mathbf r_2(t),\mathbf r_3(t),\mathbf v_1(t),\mathbf v_2(t),\mathbf v_3(t))$ with the symmetry-transformed backward state $(M\mathbf r_2(-t), M\mathbf r_1(-t), M\mathbf r_3(-t), -M\mathbf v_2(-t), -M\mathbf v_1(-t), -M\mathbf v_3(-t))$. Total time span covered per orbit is $[-T, T]$.
''')

fb = SY['independent_forward_backward_DOP853_LiLiao_5_nonplanar_orbits']
rows_fb = []
for o in fb['orbits']:
    rows_fb.append([
        str(o['orbit_id']), f"{float(o['m3']):.1f}", f"{float(o['T_period_scale']):.4f}", str(o['n_phases']),
        fe(o['max_position_deviation'], 2), fe(o['max_velocity_deviation'], 2),
    ])
A(add_tabx(
    'sym_orbits',
    r'Independent forward ($[0,+T]$) and backward ($[0,-T]$) DOP853 integration check of Theorem~\ref{thm:llsym} on five non-planar Li--Liao orbits. Position and velocity columns report maximum absolute Euclidean-norm deviations over 2,001 phases $t \in [0,T]$ between the forward trajectory and $(M\mathbf r_{\pi(\cdot)}(-t), -M\mathbf v_{\pi(\cdot)}(-t))$.',
    'C C C C C C', ['Orbit ID', '$m_3$', 'Period $T$', 'Phases', r'Max position deviation', r'Max velocity deviation'],
    rows_fb, 6,
    note=f"Across all five orbits ($10{{,}}005$ evaluated phases spanning $[-T,T]$), maximum position deviation is ${fb['max_pos_dev']:.3e}$ and maximum velocity deviation is ${fb['max_vel_dev']:.3e}$. On {int(fb['n_orbits_with_exact_zero_pos_dev'])}/5 orbits both deviations are bitwise $0.0$: because $M$ and the permutation $\\pi$ have exact binary entries in $\\{{-1,0,+1\\}}$ and form an involutive linear map commuting with the Runge--Kutta linear combinations up to exact sign and permutation symmetry of floating-point rounding, Runge--Kutta stage updates preserve the discrete symmetry identically on those trajectories. Integration tolerances: $\\mathrm{{rtol}} = 10^{{-13}}$, $\\mathrm{{atol}} = 10^{{-15}}$. Source: independent ODE verification recorded in symmetry\\_verified\\_final.json.",
    font=r'\small',
))

A(r'''
\subsection{Generalized tilted-axis $\pi$-rotation symmetry and offset symmetry phase}
Li--Liao initial conditions have symmetry axis $u = (0,0,1)$ and symmetry center $t_c = 0$. A Chen-family orbit may, however, be expressed in a rotated spatial coordinate frame and/or with a phase origin shifted away from the symmetry center. We therefore prove and verify the fully general statement.

For any unit vector $u \in \mathbb R^3$ ($\|u\| = 1$), the matrix
\begin{equation}
Q(u) = 2\,u u^{\mathsf T} - I_3
\end{equation}
is symmetric ($Q^{\mathsf T} = Q$), involutive ($Q^2 = 4u(u^{\mathsf T}u)u^{\mathsf T} - 4u u^{\mathsf T} + I = I$), and proper orthogonal: its eigenvalues are $\{+1,-1,-1\}$ (eigenvector $u$ with eigenvalue $+1$, and any vector perpendicular to $u$ with eigenvalue $-1$), so $\det Q = (+1)(-1)(-1) = +1$. Geometrically, $Q(u)$ is rotation by $\pi$ about the axis $u$. Note that $Q(u)$ is an even function of $u$: $Q(u) = Q(-u)$, so unoriented axes suffice in global searches.

\begin{theorem}[Generalized reversible symmetry with spatial tilt and phase offset]\label{thm:gen_sym}
Let $Q = Q(u)$ for any unit vector $u$, and let $t_c \in \mathbb R$ be any reference phase (symmetry center). Suppose a closed periodic solution of period $T$ satisfies, for all real $s$,
\begin{equation}
\mathbf r_1(t_c + s) = Q\,\mathbf r_2(t_c - s), \qquad \mathbf r_2(t_c + s) = Q\,\mathbf r_1(t_c - s), \qquad \mathbf r_3(t_c + s) = Q\,\mathbf r_3(t_c - s).
\end{equation}
Then the closed spatial curve sets satisfy $C_1 = Q C_2$ and $C_3 = Q C_3$, and $Lk_{13} = Lk_{23}$, independently of $t_c \pmod T$, of the global orientation of the axis $u$, of $m_3$, and of $S/U$ linear stability. Li--Liao's initial conditions are the special case $u = (0,0,1)$ ($Q = M$) and $t_c = 0$.
\end{theorem}

\begin{proof}
From $\mathbf r_1(t_c + s) = Q\,\mathbf r_2(t_c - s)$ for all $s$, applying the orthogonal matrix $Q$ to both sides and using $Q^2 = I$ gives $\mathbf r_2(t_c - s) = Q\mathbf r_1(t_c + s)$. Similarly, applying $Q$ to $\mathbf r_3(t_c + s) = Q\mathbf r_3(t_c - s)$ gives $Q\mathbf r_3(t_c + s) = \mathbf r_3(t_c - s)$. By hypothesis and index exchange, $\mathbf r_1(t_c + s) = Q\mathbf r_2(t_c - s)$ and $\mathbf r_2(t_c + s) = Q\mathbf r_1(t_c - s)$ are equivalent statements under $1 \leftrightarrow 2$, so for every $s \in \mathbb R$,
\begin{equation}
\mathbf r_2(t_c - s) = Q\,\mathbf r_1(t_c + s), \qquad \mathbf r_3(t_c - s) = Q\,\mathbf r_3(t_c + s).
\end{equation}
Define the $T$-periodic reparameterizations $\gamma_2(u) = \mathbf r_2(t_c - u)$, $\gamma_3(u) = \mathbf r_3(t_c - u)$, $\eta_1(u) = \mathbf r_1(t_c + u)$, and $\eta_3(u) = \mathbf r_3(t_c + u)$ for $u \in \mathbb R$:
\begin{itemize}[leftmargin=2em,itemsep=2pt]
\item $\eta_1$ and $\eta_3$ trace the spatial trajectories $C_1$ and $C_3$ with original orientation and a simultaneous shift of loop origin by $t_c$, so $Lk(\eta_1, \eta_3) = Lk(C_1, C_3) = Lk_{13}$.
\item $(\gamma_2, \gamma_3)$ is obtained from $(s \mapsto \mathbf r_2(t_c+s), s \mapsto \mathbf r_3(t_c+s))$ by simultaneous domain substitution $s = -u$ on both curves. In the Gauss double line integral, simultaneous reversal of both curve orientations produces two differential sign flips that cancel ($( -1 )\cdot(-1) = +1$), leaving linking number unchanged: $Lk(\gamma_2, \gamma_3) = Lk(C_2, C_3) = Lk_{23}$.
\item By construction, $\gamma_2(u) = \mathbf r_2(t_c-u) = Q\eta_1(u)$ and $\gamma_3(u) = \mathbf r_3(t_c-u) = Q\eta_3(u)$ pointwise, so $(\gamma_2, \gamma_3)$ is the rigid rotation of $(\eta_1, \eta_3)$ by $Q$. Under a rigid rotation $Q$, position differences transform as $a-b \mapsto Q(a-b)$ and velocity cross products as $a' \times b' \mapsto (\det Q)\,Q(a' \times b')$, so scalar triple products scale by $\det Q$ while lengths $\|Q(a-b)\| = \|a-b\|$ are invariant; hence $Lk(\gamma_2, \gamma_3) = (\det Q)\,Lk(\eta_1, \eta_3)$. Since $\det Q = +1$, $Lk(\gamma_2, \gamma_3) = Lk(\eta_1, \eta_3)$.
\end{itemize}
Chaining these three equalities gives $Lk_{23} = Lk(C_2, C_3) = Lk(\gamma_2, \gamma_3) = Lk(\eta_1, \eta_3) = Lk(C_1, C_3) = Lk_{13}$, i.e., $Lk_{13} = Lk_{23}$. No property of $t_c$ beyond being a fixed real constant was used, so the identity holds for every phase offset $t_c \pmod T$ and every orientation of the unit axis $u$.
\end{proof}

\begin{corollary}[Topological meaning of symmetry breaking in new Chen families]
For an orbit obeying Theorem~\ref{thm:gen_sym}, the observed equality $Lk_{13} = Lk_{23}$ is a topological consequence of geometric symmetry: symmetry forces $Lk_{13} = Lk_{23}$ even when both integers are non-zero (and can change sign or magnitude only by simultaneously changing both). Conversely, observing \textbf{both} $Lk_{13} \ne Lk_{23}$ on resolved points \textbf{and} geometric non-symmetry of the underlying curve sets shows symmetry breaking; observing $Lk_{13} = Lk_{23}$ on non-symmetric orbits with $Lk_{13} = Lk_{23} = 0$ merely reflects that zero equals zero and carries no non-trivial symmetry information.
\end{corollary}

\subsection{Chen 48 intervals: three-way physical separation of metadata labels from geometry}
In Chen's Table S1, 48 intervals carry the \texttt{Mass = yes} flag for linear stability intervals; of these, two rows carry a Li--Liao family identifier \texttt{S1\_ID} distinct from the dash token `\texttt{–}` (\texttt{ci = 43}, \texttt{entry = 47}, label \texttt{3}; and \texttt{ci = 45}, \texttt{entry = 48}, label \texttt{9}), while the remaining $46$ intervals are new families (\texttt{S1\_ID = –}). Pooling the two \texttt{S1\_ID}-tagged intervals merely because their metadata labels match Li--Liao IDs gives a superficially clean $277/277$ ($100\%$) $Lk_{13}=Lk_{23}$ tally. However, direct geometric verification shows that these two intervals have fundamentally different geometry. Separating them physically yields a much sharper picture.
''')

G = SY['general_pi_rotation_reversible_symmetry_theorem_conditions']
c45 = G['ci45_entry48_liliao_label9_verification']
c43 = G['ci43_entry47_liliao_label3_non_symmetric_zero_coincidence']
c00 = G['ci0_entry6_new_family_symmetry_breaking_verification']
SIC = M['symmetry_in_chen']
w45 = c45['liliao_label45_adaptive_L13_eq_L23_wilson']
w43 = c43['adaptive_L13_eq_L23_wilson']
wcn = SIC['chen_new_eq_wilson']
wbr = SIC['chen_new_broken_L13_ne_L23_wilson']

rows_cs = [
    [
        r'$ci=45$ (entry 48, label 9): true tilted-axis symmetric orbit',
        f"$u = ({c45['u'][0]:.6f}, {c45['u'][1]:.6f}, {c45['u'][2]:.6f})$; $t_c = {c45['tc_over_T']:.6f}\\,T$ ($T = {c45['T']:.6f}$)",
        f"pos residual {fe(c45['max_position_residual_over_2001_phases'],2)}; vel residual {fe(c45['max_velocity_residual_over_2001_phases'],2)}; Hausdorff $H(C_1,QC_2)$ = {fe(c45['curve_hausdorff_H_C1_QC2'],2)}, $H(C_3,QC_3)$ = {fe(c45['curve_hausdorff_H_C3_QC3'],2)}",
        f"$L_{{13}}=L_{{23}}$ on {w45['k']}/{w45['n']} ({pct(w45['p'])}\\%; Wilson {pct(w45['lo'])}--{pct(w45['hi'])}\\%). Non-zero triples: {c45['ci45_nontrivial_pairs_counts']['(10, 10)']} points with $(10,10)$ and {c45['ci45_nontrivial_pairs_counts']['(12, 12)']} with $(12,12)$",
    ],
    [
        r'$ci=43$ (entry 47, label 3): non-symmetric zero coincidence',
        r'Global search over 2,000 Fibonacci sphere directions $u$: best axis still fails',
        f"Best mean nearest-neighbour RMS distance $= {c43['global_2000_direction_pi_rotation_min_mean_rms_nearest_dist']:.4f}$; min Hausdorff $H(QC_1,C_2) = {c43['min_direction_Hausdorff_from_QC1_to_C2']:.4f}$",
        r"$L_{13}=L_{23}$ on " + str(w43['k']) + "/" + str(w43['n']) + r" points, \textbf{all with $L_{13} = L_{23} = 0$} (" + str(w43['k']) + "/" + str(w43['n']) + r", i.e., $0/243$ non-trivial non-zero locked points)",
    ],
    [
        r'46 Chen new families ($S1\_ID = \text{--}$): symmetry-broken or asymmetric baselines',
        r'No Li--Liao symmetry constraint; generic periodic orbits',
        r'$ci=0$ (entry 6) reference: best $\pi$-rotation reversible symmetry max position residual $= ' + f"{c00['best_pi_rotation_search_max_position_residual_2001_phases']:.4f}$" + r' over 2,001 phases',
        f"$L_{{13}}=L_{{23}}$ on {wcn['k']}/{wcn['n']} ({pct(wcn['p'])}\\%, Wilson [{pct(wcn['lo'])}\\%, {pct(wcn['hi'])}\\%]); broken $L_{{13}} \\ne L_{{23}}$ on {wbr['k']}/{wbr['n']} ({pct(wbr['p'])}\\%, Wilson [{pct(wbr['lo'])}\\%, {pct(wbr['hi'])}\\%])",
    ],
]
c45_fix_res = f"{c45['fixed_ez_tc0_pointwise_pos_residual_for_reference']:.3f}"
c45_fix_cl = f"{c45['closure_err_of_orbit']:.2e}"
A(add_tabx(
    'sym_chen_split',
    r"Three-way physical separation of $Lk_{13}=Lk_{23}$ observations inside Chen's 48 linearly stable mass intervals, based on direct geometric symmetry verification rather than family-ID metadata labels alone.",
    'L L L L', ['Physical category', 'Symmetry center / axis search', 'Geometric symmetry residual or distance', 'Adaptive-interval $L_{13}$ vs $L_{23}$ statistics'],
    rows_cs, 4,
    note=(
        r'Methods for geometric tests: curve residuals evaluated on 2,001 phases per period. For $ci=45$, the curve Hausdorff distance was evaluated on closed DOP853 polygonal curves with 100,000 segments using exact point-to-segment distances (Shapely); the curve-level Hausdorff distance confirms $C_1 = QC_2$ and $C_3 = QC_3$ to within $2.7 \times 10^{-9}$. '
        + r'Fixed-axis check with $M=\operatorname{diag}(-1,-1,1)$ and $t_c=0$ would give a spurious position residual of $' + c45_fix_res + r'$ on $ci=45$ because the stored frame of Chen et al. is spatially rotated and its phase origin is not at the symmetry center (the underlying multiple-shooting seam residual at $m_3=1$ is $' + c45_fix_cl + r'$). '
        + r'Why we do not cite $277/277$ ($ci=43$ and $ci=45$ pooled by \texttt{S1\_ID} metadata label) as symmetry-locking evidence: $243$ of its $277$ points come from $ci=43$, where $0=0$ arises without geometric $\pi$-rotation symmetry. Source: \texttt{symmetry\_verified\_final.json} and adaptive profile parquet ($2544$ points total).'
    ),
    font=r'\scriptsize',
))

A(r'''
\subsection{Exhaustive search over signed permutation symmetries}
Is $M = \operatorname{diag}(-1,-1,1)$ with body swap $1 \leftrightarrow 2$ and time reversal special to Li--Liao initial conditions, or could other signed permutations also preserve them? In $\mathbb R^3$, a signed permutation matrix is a $3 \times 3$ matrix with exactly one non-zero entry $\pm 1$ in each row and column; there are $3! \times 2^3 = 6 \times 8 = 48$ such matrices. We enumerated all 48 matrices $P$ under the canonical symmetry rule
\begin{equation}
\mathbf r'_a(0) = P\,\mathbf r_{\pi(a)}(0), \qquad \mathbf v'_a(0) = -P\,\mathbf v_{\pi(a)}(0), \qquad \pi = (1\;2),
\end{equation}
on $200$ random Li--Liao initial conditions drawn with random seed $20261227$. Exactly \textbf{1} non-identity matrix passed on all $200$ initial conditions: $P = \operatorname{diag}(-1,-1,1)$, with maximum absolute residual \textbf{0.0} over all $200$ initial conditions. Relaxing the canonical rule further to all $48 \times 2 \times 2 = 192$ tuples $(P, \mathrm{swap}, \varepsilon)$ (allowing arbitrary permutation swap flag and velocity sign $\varepsilon \in \{-1,+1\}$), only two tuples matched all $200$ initial conditions: the trivial identity $(I, \text{False}, +1)$ and the unique non-trivial pair $(\operatorname{diag}(-1,-1,1), \text{True}, -1)$. The reversible symmetry underlying $Lk_{13} = Lk_{23}$ on Li--Liao initial conditions is thus \emph{uniquely selected} within the entire signed-permutation symmetry group of $\mathbb R^3$.

\subsection{Local constancy of linking number and the asynchronous curve-crossing mechanism}
We now state and prove the topological lemma underlying all reconnection claims in linearly stable mass intervals.

\begin{lemma}[Isotopy-tube coarsening certificate for exact polygonal linking numbers]\label{lem:isotopy}
Let $A_r, B_r$ be non-empty closed polygonal curves in $\mathbb R^3$ with vertex sets $V(A_r), V(B_r)$, and let $A_c = \mathrm{RDP}(A_r, \varepsilon_c)$, $B_c = \mathrm{RDP}(B_r, \varepsilon_c)$ be their Ramer--Douglas--Peucker simplifications with tolerance $\varepsilon_c > 0$, where RDP only discards interior vertices (retaining endpoints of every sub-chain) and bounds the perpendicular projection distance of every discarded vertex to its chord segment $[P_{i_0}, P_{i_1}]$ by $\varepsilon_c$ (projection parameter clamped to $[0,1]$). Assume exact segment-to-segment Euclidean minimum distance satisfies
\begin{equation}
d_{\min}(A_c, B_c) := \min_{e \in E(A_c),\, f \in E(B_c)} \mathrm{dist}(e, f) > 2\varepsilon_c.
\end{equation}
Then $A_r \cup B_r$ and $A_c \cup B_c$ are ambient-isotopic (in particular the two closed curves remain disjoint throughout a homotopy $A_r \to A_c$ and $B_r \to B_c$), and hence
\begin{equation}
\mathrm{Lk}(A_c, B_c) = \mathrm{Lk}(A_r, B_r)
\end{equation}
holds as an \textbf{exact integer identity}, with zero linking-number approximation error.
\end{lemma}

\begin{proof}
We first establish that every vertex $v$ of $A_r$ has Euclidean distance $\le \varepsilon_c$ from a specific segment $e_v$ of $A_c$: because RDP returns a subset of input vertices ($P[\mathrm{keep}]$), $A_c$ is obtained by iteratively replacing sub-chains $(P_{i_0}, P_{i_0+1}, \dots, P_{i_1})$ of $A_r$ (or of previously simplified chains, each of whose vertices lies by induction within $\varepsilon_c$ of the corresponding chord) by the single chord $[P_{i_0}, P_{i_1}]$. In our implementation, $\mathrm{rdp\_vec}$ runs directly on the input array $P$ using an explicit stack of original index intervals $(i_0, i_1)$, checks squared distance from each original point $P_j$ ($j \in (i_0, i_1)$) to the chord segment $[P_{i_0}, P_{i_1}]$ via clamped parameter $t = \mathrm{clip}((P_j - P_{i_0})\cdot(P_{i_1}-P_{i_0})/\|P_{i_1}-P_{i_0}\|^2, 0, 1)$ against $\varepsilon_c^2$, and returns $P[\mathrm{keep}]$. Consequently, for each maximal interval $[i_0, i_1]$ between consecutive retained indices, \emph{every} original vertex $P_j$ in that interval satisfies $\mathrm{dist}(P_j, [P_{i_0},P_{i_1}]) \le \varepsilon_c$. (In the script, RDP is applied to the closed array $P$ with $P[0]$ appended at the end and the duplicate last point is removed, which preserves this sub-chain interval property cyclically.)

Let $K_e = \{x \in \mathbb R^3 : \mathrm{dist}(x, e) \le \varepsilon_c\}$ be the closed $\varepsilon_c$-tube around a chord segment $e = [a,b]$ of $A_c$. Because a line segment $e$ is a \textbf{convex} set, its tube $K_e = e + \bar B(0,\varepsilon_c)$ is a \textbf{convex} set. Now reduce $A_r$ to $A_c$ by elementary linear vertex contractions along each sub-chain interval $[i_0, i_1]$ between consecutive retained vertices $P_{i_0}$ and $P_{i_1}$. Let $K_{[i_0,i_1]} := K_{[P_{i_0}, P_{i_1}]}$ be the closed $\varepsilon_c$-tube of the single retained chord $e = [P_{i_0}, P_{i_1}]$. As proved above, every original vertex $P_j$ ($i_0 \le j \le i_1$) satisfies $\mathrm{dist}(P_j, e) \le \varepsilon_c$, hence belongs to $K_{[i_0,i_1]}$. Eliminate interior vertices one by one: when eliminating current vertex $V_j$, move $V_j$ along the straight segment toward the midpoint of its current neighbours, $V_j(\tau) = (1-\tau)V_j + \tau\,\tfrac{1}{2}(V_{j-1} + V_{j+1})$ for $\tau \in [0,1]$. At $\tau = 1$, $V_j(1)$ lies on segment $[V_{j-1}, V_{j+1}]$, so the two adjacent edges together trace that single segment continuously. Repeating until all interior vertices of the interval are eliminated terminates at the single chord $[P_{i_0}, P_{i_1}]$; performing this on all intervals produces $A_c$.

At every contraction step, the current vertices $V_{j-1}$, $V_j$, and $V_{j+1}$ are convex combinations of original vertices of $[i_0, i_1]$ (by induction), and $K_{[i_0,i_1]}$ is convex. Therefore $V_j(\tau)$ is a convex combination of points in $K_{[i_0,i_1]}$, so $V_j(\tau) \in K_{[i_0,i_1]}$ for all $\tau$, and by convexity every point on the adjacent moving edges also lies in $K_{[i_0,i_1]}$. Consequently, at every instant $\tau$ of stage one, every point $x$ of the moving curve $A(\tau)$ lies within distance $\varepsilon_c$ of a core segment $e$ that is a \textbf{segment of the final coarse polygon $A_c$} (self-intersections of $A(\tau)$ do not affect its linking with $B_c$).

Therefore, at all times $\tau \in [0,1]$ during the homotopy $H_A(\cdot, \tau): A_r \to A_c$ while holding $B_c$ fixed, every point $x$ of the moving curve $H_A(\cdot, \tau)$ lies within distance $\varepsilon_c$ of some segment $e$ of $A_c$. By the triangle inequality,
\begin{equation}
\mathrm{dist}\bigl(H_A(s,\tau), B_c\bigr) \;\ge\; \mathrm{dist}(e, B_c) - \varepsilon_c \;\ge\; d_{\min}(A_c, B_c) - \varepsilon_c \;>\; 2\varepsilon_c - \varepsilon_c = \varepsilon_c > 0.
\end{equation}
Thus the moving curve $A$ never touches $B_c$ during stage one, even if $A$ self-intersects. Next hold the resulting $A_c$ fixed and apply the identical convex-tube triangle-collapse argument to $B_r \to B_c$: at every stage two, the moving curve $B$ lies within $\varepsilon_c$ of some chord $f$ of $B_c$, so
\begin{equation}
\mathrm{dist}\bigl(A_c, H_B(s,\tau)\bigr) \;\ge\; \mathrm{dist}(A_c, f) - \varepsilon_c \;\ge\; d_{\min}(A_c, B_c) - \varepsilon_c > \varepsilon_c > 0.
\end{equation}
Hence $(A_r, B_r) \to (A_c, B_c)$ is a homotopy through pairs of disjoint closed curves. Linking number is the homology intersection pairing $H_1(\mathbb R^3 \setminus B; \mathbb Z) \to \mathbb Z$ of the homology class of the curve $A$ in the complement of $B$ (Alexander duality gives $H_1(\mathbb R^3 \setminus B;\mathbb Z) \cong \mathbb Z$ for a closed curve $B$, and self-intersections of $A$ do not alter its homology class or affect $A \cap B = \emptyset$). Because homology classes in $H_1(\mathbb R^3\setminus B;\mathbb Z)$ are invariant under continuous deformation that never crosses $B$, the linking number is constant throughout this homotopy. Therefore $\mathrm{Lk}(A_c,B_c) = \mathrm{Lk}(A_r,B_r)$ exactly.
\end{proof}

The implementation of \texttt{isotopic\_gauss} tries a discrete candidate list $\varepsilon_c$ constructed from $\max(\mathrm{dp}, 2\times 10^{-4})$ multiplied by factors $\{0.1,0.2,0.35,0.5,0.7,1.0\}$ and merged with $\{2\times10^{-4}, 10^{-4}, 5\times10^{-5}, 3\times10^{-5}, 2\times10^{-5}, 10^{-5}, 6\times10^{-6}\}$, each clipped to $[5\times10^{-6}, 2\times10^{-4}]$ and sorted from largest to smallest. For each candidate it computes $A_c = \mathrm{rdp\_vec}(A, \varepsilon_c)$, $B_c = \mathrm{rdp\_vec}(B, \varepsilon_c)$, and executes the exact Gauss sum only if the vertex-count product $n_{A_c} n_{B_c} \le \mathrm{max\_prod}$ and $\mathrm{min\_dist\_tiled}(A_c, B_c, B_{\mathrm{size}}=8) > 2\varepsilon_c$ both hold (lazy early exit on the first admissible candidate; no Gauss sum is ever executed on a pair unresolved at this step or exceeding budget). For census cross-checks $\mathrm{max\_prod} = 3.6 \times 10^7$.

For each pair of closed straight-line segments $a_0 \to a_1$ in $A_c$ and $b_0 \to b_1$ in $B_c$, \texttt{\_exact\_glk\_core} forms the four vectors from the origin
\begin{equation}
p_{00} = a_0 - b_0, \qquad p_{01} = a_0 - b_1, \qquad p_{10} = a_1 - b_0, \qquad p_{11} = a_1 - b_1
\end{equation}
(note the exact index assignment $p_{01} = a_0 - b_1$ and $p_{10} = a_1 - b_0$ in the source code) and accumulates
\begin{equation}
\mathrm{tot} \;+\!=\; \Omega(p_{00}, p_{01}, p_{11}) + \Omega(p_{00}, p_{11}, p_{10}), \qquad Lk_{\mathrm{Gauss}} = \frac{\mathrm{tot}}{4\pi},
\end{equation}
which represents the quadrilateral spanned at the origin by the projected segment endpoints as the sum of two spherical triangles (exact for straight segments; Van Oosterom and Strackee, 1983). Given three position vectors $(x,y,z)$, $\Omega(x,y,z)$ normalizes them to unit vectors $u = x/\|x\|, v = y/\|y\|, w = z/\|z\|$ (returning $0$ if any length is $< 10^{-15}$) and computes the exact spherical-triangle solid angle via Van Oosterom's tangent formula:
\begin{equation}
\Omega(u,v,w) = 2\,\mathrm{atan2}\bigl(u\cdot(v\times w),\; 1 + u\cdot v + v\cdot w + w\cdot u\bigr).
\end{equation}
''')

A(r'''
\begin{theorem}[Local constancy of $Lk_{ij}$ away from spatial curve intersection]\label{thm:locconst}
Let $m \mapsto (\mathbf r_i(\cdot;m), \mathbf r_j(\cdot;m))$ be a continuous (in fact $C^1$) family of oriented closed periodic curves of period $T(m) > 0$ defined on a compact mass interval $I = [\mu_a, \mu_b]$, with uniformly bounded $\dot{\mathbf r}$. If the two spatial curve image sets $C_i(m)$ and $C_j(m)$ are disjoint for every $m \in I$, i.e.,
\begin{equation}
\delta_{\mathrm{curve}}(m) := \min_{t, t'} \|\mathbf r_i(t;m) - \mathbf r_j(t';m)\| \;>\; 0 \qquad \forall m \in I,
\end{equation}
then $m \mapsto Lk_{ij}(m) = \mathrm{Lk}(C_i(m), C_j(m))$ is constant on $I$. Consequently, if two parameter points $\mu_a < \mu_b$ in such a compact interval $I = [\mu_a, \mu_b]$ satisfy $Lk_{ij}(\mu_a) \ne Lk_{ij}(\mu_b)$, then there must exist an intermediate parameter $m^* \in (\mu_a, \mu_b)$ at which $C_i(m^*) \cap C_j(m^*) \ne \emptyset$: the two \textbf{spatial image curves} intersect.
\end{theorem}

\begin{proof}
Reparameterize each curve by normalized phase $\tau \in [0,1]$, $\gamma_i(\tau;m) = \mathbf r_i(T(m)\tau; m)$. The Gauss double integral is invariant under orientation-preserving reparameterization of either curve independently, so the factors $T(m)$ cancel and
\begin{equation}
\mathrm{Lk}(m) = \frac{1}{4\pi}\int_0^1\!\!\int_0^1 \frac{(\gamma_i(\tau;m) - \gamma_j(\sigma;m)) \cdot (\partial_\tau \gamma_i \times \partial_\sigma \gamma_j)}{\|\gamma_i(\tau;m) - \gamma_j(\sigma;m)\|^3}\,\mathrm{d}\sigma\,\mathrm{d}\tau.
\end{equation}
Because $I$ and $[0,1]^2$ are compact and $m \mapsto \mathbf r_i, \partial_t \mathbf r_i$ are continuous, there is a uniform lower bound $\delta_0 = \min_{m \in I}\delta_{\mathrm{curve}}(m) > 0$ (achieved on compact $I$ by continuity). Hence the integrand is jointly continuous and smooth in $m$ uniformly over $(\tau,\sigma) \in [0,1]^2$, bounded by $1/\delta_0^2$, with bounded $m$-derivatives. Differentiation under the integral sign shows $\mathrm{Lk}(m)$ is a continuous real-valued function of $m \in I$. Since $\mathrm{Lk}(m)$ takes values in $\mathbb Z$, a continuous integer-valued function on a connected interval $I$ is constant.
\end{proof}


\paragraph{Premise interpretation and empirical verification along \texorpdfstring{$ci=0$}{ci=0}.}
Theorem~\ref{thm:locconst} assumes pairwise disjoint curve images $\delta_{\mathrm{curve}}(m) > 0$ on the entire compact interval $I$: under that premise, integer linking cannot change, so a change between resolved endpoint integers implies failure of the disjointness premise somewhere in between, never a violation of continuity of linking number on $I$. Along $ci=0$, the endpoint plateau integers ($Lk_{23} = 52$ versus $44$ across the lower corridor and $Lk_{12} = 44$ versus $52$ across the upper corridor) are numerical gate integers independently cross-checked by exact Gauss solid-angle sums on isotopy-tube-proved fixed polygons (Table~\ref{tab:gauss_ci0}). Direct continuous space-curve root solving on polished multiple-shooting orbits then locates $16$ high-precision numerical crossing masses ($8$ in each transition cluster, Table~\ref{tab:ci0_exact_crossings}): every root lies strictly between the two resolved plateau masses, satisfies the curve-crossing equation with residual below $5\times10^{-10}$, and has transverse tangent angle $85.95^\circ$--$85.96^\circ$ and non-zero jump sign. Independent ultra-fine polyline linking integers (\texttt{poly\_lk\_exact} gated by envelope lower bound $\mathrm{lb} > 0$ at chord tolerance $5\times10^{-9}$) measured over brackets enclosing all $8$ roots per cluster give net integer jumps $+8$ for $Lk_{12}$ and $-8$ for $Lk_{23}$, equal both to the sum of per-root local jumps and to the net plateau integer changes. Finally, at every one of the $16$ crossing points the two stars' simultaneous Euclidean separation exceeds $0.4148$ and the orbital phase lag is approximately $0.399$ of a period, directly verifying $t_1 \not\equiv t_2 \pmod{T(m^*)}$ at the crossing instants without stellar collision.

\paragraph{Two physically distinct types of curve intersection.}
Curve-set intersection $\mathbf r_i(t_1; m^*) = \mathbf r_j(t_2; m^*)$ admits two fundamentally different time alignments:
\begin{enumerate}[label=(\roman*), leftmargin=2.2em, itemsep=2pt]
\item \textbf{Simultaneous intersection (physical stellar collision):} $t_1 \equiv t_2 \pmod{T(m^*)}$, i.e., both stars occupy the same point in space \emph{at the same instant}. At such parameters the equal-time (synchronous) stellar separation $d_{\mathrm{sim}}(m^*) = \min_t \|\mathbf r_i(t;m^*) - \mathbf r_j(t;m^*)\|$ equals zero. True physical collision singularities also cause rapid divergence of $T(m)$ and failure of smooth multiple-shooting convergence.
\item \textbf{Non-simultaneous (asynchronous) space-curve intersection:} $t_1 \not\equiv t_2 \pmod{T(m^*)}$, i.e., the two image curves cross in $\mathbb R^3$ at points visited by the two stars at \emph{different} orbital phases. Along smooth non-colliding branches, $d_{\mathrm{sim}}(m)$ remains large and positive while $\delta_{\mathrm{curve}}(m)$ collapses to zero.
\end{enumerate}
This distinction is the geometric heart of our fourth result. Linking number is a property of the \textbf{unparameterized geometric image curves} $C_i, C_j$ (their knotting and linking in $\mathbb R^3$), \emph{not} of their time-synchronization. At an asynchronous intersection, curve $C_i$ cuts through curve $C_j$ transversally in space at a moment when body $j$ itself is elsewhere on its orbit; the two closed spatial curves pass from unlinked to linked (or change linking number by a net signed amount) \emph{without any stellar collision}. Near such an intersection, non-simultaneous curve separation $\delta_{\mathrm{curve}}$ collapses by many orders of magnitude, causing finite-chord polyline approximations to approach or cross their companion polygon (so separation-margin and/or closure gates refuse resolution), while equal-time stellar separation remains of order unity.

''')


A(r'''
\section{Numerical resolution pipeline, multi-view projections, and exact Gauss verification}
\subsection{Two-tier polyline separation margin and multi-view integer resolution}
After multiple shooting (cascade $K = 16, 32, 64$; per-stage Newton multiple-shooting budgets are (max iterations, residual tolerance, integrator work budget) $= (11, 10^{-10}, 18{,}000)$ at $K=16$, $(10, 10^{-9}, 22{,}000)$ at $K=32$, and $(10, 10^{-9}, 28{,}000)$ at $K=64$, with cascade-level acceptance $mrn < 10^{-5}$ achieved on $9{,}882/10{,}059 = 98.24\%$ of Li--Liao orbits), multiple-shooting residuals are defined on $u \in \mathbb R^{18K+1}$ as the 18-dimensional position-and-velocity seam defect of each of the $K$ segments plus one scalar phase constraint $\mathrm{dot}(\mathbf c, X_0) - \mathrm{cref} = 0$, with $mrn = \|r\|_\infty$ the infinity norm over those $18K+1$ components. Newton steps are damped Levenberg--Marquardt solves of column-equilibrated normal equations built from exact variational state-transition matrices and solved by Cholesky factorization.

Continuous trajectories between shooting nodes are reconstructed with a Numba-JIT-compiled Dormand--Prince DOP853 stepper (embedded 8(5,3) pair with adaptive step control on local error norm relative to rtol and atol) rather than SciPy dense-output polynomials, and each accepted RK step is subdivided by explicit stack bisection on the cubic Hermite interpolant \texttt{\_h\_pos} of nodal positions and velocities. On each candidate sub-chord $[\mathrm{ua}, \mathrm{ub}]$ the deviation metric $\mathrm{dm}$ is the maximum perpendicular distance to the chord segment among three Hermite points at fractional parameters $s \in \{0.25, 0.5, 0.75\}$ (clamped projection parameter in $[0,1]$) across the three bodies; bisection stops when $\mathrm{dm} \le \mathrm{tol}$ or maximum subdivision depth/buffer budget is reached. The sub-interval endpoint $\mathrm{ub}$ on the Hermite curve is emitted as a vertex carrying envelope value $\mathrm{es} = 2\,\mathrm{dm}$, so interior $E[j]$ stores $2\,\mathrm{dm}$ associated with chord $j-1 \to j$. At every internal shooting junction the exact MS node $X[k+1]$ is appended as a vertex with envelope $E = \mathrm{jmp} + 10^{-12}$ (where $\mathrm{jmp} = \max_{i=0..8}|z_i - X[k+1]_i|$ is the maximum position-coordinate seam jump), and the closing chord receives $E[0] = \mathrm{jmp}_{\mathrm{last}} + 10^{-12}$ from the final segment seam. The coarse polyline validity flag is \texttt{poly\_ok\_coarse} $= (\mathrm{ok}_1 \land n_v > 3 \land \mathrm{max\_seam} < 10^{-3})$.

For a pair of closed polylines $A, B$ with vertex count $n$, segments $\mathrm{seg}_i = V[i] \to V[(i+1) \bmod n]$, the geometric separation-margin lower-bound screening quantity is
\begin{equation}
\mathrm{lb}(A,B) = \min_{0 \le i,j < n} \bigl[\mathrm{dist}(\mathrm{seg}_i^A, \mathrm{seg}_j^B) - E^A[i] - E^B[j]\bigr],
\end{equation}
computed by exact segment--segment Euclidean distance with block branch-and-bound pruning (block size $B = 16$; block maximum envelope used only for safe pruning). We emphasize the precise mathematical status of $\mathrm{lb}$: it is a \textbf{floating-point geometric separation-margin diagnostic on the reconstructed envelope-bearing polylines}, not an interval-arithmetic bound over the continuous ODE flow. Because $\mathrm{dm}$ is sampled at three interior fractions of cubic Hermite sub-intervals rather than enclosed by interval arithmetic, $2\cdot\mathrm{dm}$ is not a rigorous continuous-flow Hausdorff bound; on a close-orbit control we measured continuous-flow excess over $E$ directly (reported immediately after Table~\ref{tab:cert_rules} in Section~S2.3). That is precisely why we pair it with (a) multi-direction projection consistency on polygons and (b) an independent exact Gauss solid-angle evaluation on RDP coarsenings backed by the isotopy-tube Lemma~\ref{lem:isotopy}.

Multi-view integer resolution \texttt{poly\_lk\_certified} in \texttt{fast\_topo\_v2.py} operates on 12 fixed unit vectors $\mathrm{NORMS12}$ concatenating $\mathrm{NORMS}(5)$ (first 5) and $\mathrm{EXTRA\_NORMS}(7)$ (next 7), listed in scan order in Table~\ref{tab:norms12}. For a unit normal $n$, \texttt{basis\_for(n)} constructs a right-handed orthonormal basis $(e_1, e_2)$ of the plane perpendicular to $n$; curve vertices are projected to $(x,y,z)$ coordinates in that basis, and candidate segment-pair intersections in 2D are filtered with a Shapely \texttt{STRtree}. For each projected segment crossing, let $T_A, T_B$ be 3D segment direction vectors, $z_A, z_B$ the heights along $n$ of the crossing point on $A$ and $B$, and $\mathrm{sign\_cross} = \mathrm{sign}((T_A \times T_B)\cdot n)$ if $z_A > z_B$, negated otherwise (standard orientation convention for overpass sign). The raw half-integer sum is $0.5 \sum \mathrm{sign\_cross}$. A direction degeneracy counter $\mathrm{deg}$ sums four counts of excluded or flagged crossings:
\begin{itemize}[leftmargin=2em,itemsep=1.5pt,topsep=2pt]
\item $n_{\mathrm{deg\_parallel}}$: projected segment-direction cross-product determinant $|\mathrm{cross}_2(T_A,T_B)| \le 10^{-16}$ (parallel projected segments);
\item $n_{\mathrm{graze}}$: 2D segment intersection parameter $s$ or $t$ inside $[-10^{-9}, 1+10^{-9}]$ but within $10^{-9}$ of an endpoint ($0$ or $1$);
\item $n_{\mathrm{tie}}$: projected height difference $|z_A - z_B| < 10^{-8}$ (ambiguous over/under ordering in depth);
\item $n_{\mathrm{zero\_cross}}$: three-dimensional crossing sign product $|(T_A \times T_B)\cdot n| < 10^{-30}$.
\end{itemize}
The last three classes are not added to the crossing sum and each marks degeneracy. A direction is \textbf{admissible} iff $\mathrm{deg} = 0$ and $|\mathrm{tot} - \mathrm{round}(\mathrm{tot})| < 10^{-6}$. For every admissible direction we additionally perform the reversed-argument call \texttt{link\_one\_vec(B, A, n)} and require $\mathrm{rev\_deg} = 0$, $|\mathrm{rev\_tot} - \mathrm{round}(\mathrm{rev\_tot})| < 10^{-6}$, and $\mathrm{round}(\mathrm{rev\_tot}) = \mathrm{round}(\mathrm{tot})$. This second call tests \emph{exchange symmetry of the two curve arguments} in the crossing-enumeration routine ($Lk(A,B)$ computed by enumerating $A$ segments over $B$ versus $B$ segments over $A$); it is not a time-reversal operation on the physical bodies. Admissible integers are appended in scan order and scanning stops as soon as $3$ admissible values are collected (\texttt{break}). If fewer than $2$ admissible directions were found, the function returns $(\mathrm{round}(\mathrm{tot}_0), \mathrm{False})$. Otherwise it returns $\mathrm{ok} = \mathrm{True}$ if and only if \emph{all} $2$ or $3$ collected values are mutually equal: $\forall v \in \mathrm{res},\; v = \mathrm{res}[0]$. When $\mathrm{ok} = \mathrm{False}$ for $|\mathrm{res}| \ge 2$, the disagreement flag is set to $\mathrm{False}$ and the integer is not resolved.

Why does multi-direction agreement on a polyline not guarantee topological stability of the continuous curve? For a fixed pair of non-intersecting closed polygons, the linking number of the two polygons is an exact topological invariant of that polygon pair: every non-degenerate projection direction computes the \emph{same} integer by the projection version of the Gauss integral. Multi-view agreement therefore resolves internal consistency of the projection calculation on the discrete polygon pair; it does \emph{not} resolve that chord simplification has not smoothed away a near-contact crossing of the continuous curve, nor that a small mass perturbation will preserve the integer when the curves approach each other to distances comparable with chord deviation error. This observation directly motivates the phantom mechanism of Section~S4.

Census resolution is accepted at two tiers (\texttt{certify\_orbit}):
\begin{itemize}[leftmargin=2em,itemsep=2pt]
\item \textbf{Tier 1:} \texttt{poly\_ok\_coarse} is True, $\mathrm{lb}_1 > \mathrm{margin}_1 = 5\times10^{-6}$, and \texttt{poly\_lk\_certified} returns $\mathrm{ok} = \mathrm{True}$.
\item \textbf{Tier 2 (fine refinement):} triggered for an individual pair not resolved in Tier 1 provided \texttt{poly\_ok\_coarse} is True and $\mathrm{lb}_1 > -8\times10^{-5}$. Acceptance requires \texttt{poly\_ok\_fine} ($\mathrm{ok}_2$ return flag of fine polyline build), $\mathrm{lb}_2 > \mathrm{margin}_2 = 5\times10^{-8}$, and \texttt{poly\_lk\_certified} $\mathrm{ok} = \mathrm{True}$ on the fine polyline.
\end{itemize}
Across $10{,}059$ orbits, Tier 1 alone resolves $1{,}317$ orbits on all three pairs, and two-tier resolution yields the parameter comparison in Table~\ref{tab:cert_rules}. Across all $17{,}583$ pair-resolved census pair-instances ($8{,}639 + 4{,}466 + 4{,}478 = 17{,}583$ across the three pairs), the distribution of the resolved polyline separation margin $\mathrm{lb}$ has median $2.960\times10^{-4}$, fifth percentile $1.169\times10^{-6}$, and minimum $5.081\times10^{-8}$ (above the Tier-2 minimum margin $5\times10^{-8}$).
''')

norm_rows = []
for i, v in enumerate(ft.NORMS12):
    grp = r'$\mathrm{NORMS}(5)$' if i < 5 else r'$\mathrm{EXTRA\_NORMS}(7)$'
    norm_rows.append([str(i + 1), f'${v[0]:.8f}$', f'${v[1]:.8f}$', f'${v[2]:.8f}$', grp])
A(add_tabx(
    'norms12',
    r'The 12 unit normal vectors scanned in fixed order by \texttt{poly\_lk\_certified} (\texttt{NORMS12} in \texttt{fast\_topo\_v2.py}), printed to 8 decimal places. Every vector satisfies $\|n\|_2 = 1$ to machine precision.',
    'C C C C L', ['Scan index', '$n_x$', '$n_y$', '$n_z$', 'Source subset'],
    norm_rows, 5,
    note=r'Scanning stops immediately after collecting 3 admissible views; at least 2 admissible views must be collected, and all collected values must be equal, for \texttt{ok = True}. Because early views are not privileged by a score and admissibility depends on $\mathrm{deg}=0$ and integer closeness, an integer is resolved by 2 or 3 mutually consistent, non-degenerate views. An early exit after 3 views is sufficient for consensus verification when all collected integers agree.',
    font=r'\small',
))

A(add_tabx(
    'cert_rules',
    r'Comparison of resolution and audit gate parameters across the four numerical pipelines used in this work. Differences in denominators and integer observations across sections correspond to these explicitly stated gate settings.',
    'L C C C C',
    [r'Parameter', r'Census \texttt{certify\_orbit} ($10{,}059$ orbits)', r'Phantom pair audit ($840$ pairs)', r'48-interval adaptive continuation', r'$ci=0$ chain profile ($247$ points)'],
    [
        [r'MS solution source', r'Fresh cascade $K=16,32,64$; $mrn<10^{-5}$ gate ($9{,}882/10{,}059$)', r'Cached census MS states $u$', r'Continuation MS, $K$ inherited; $\mathrm{rn\_ms} < 10^{-8}$ and relative period jump $< 0.15$', r'Seamless continuation $K_u=32$; $\mathrm{tol}=10^{-11}$ (retry $10^{-12}$); $\mathrm{rn\_ms} < 10^{-9}$'],
        [r'Polyline tolerance(s)', r'Coarse $2\times10^{-5}$, fine $3\times10^{-6}$', r'Single audit polyline $5\times10^{-6}$', r'Coarse $10^{-5}$, fine $2\times10^{-6}$', r'DOP853 uniform 45{,}000 phases ($\mathrm{rtol}=10^{-12}, \mathrm{atol}=10^{-14}$) then pure RDP $\varepsilon=1.5\times10^{-6}$'],
        [r'Vertex budget \texttt{max\_total\_pts}', r'$120{,}000$ (both tiers)', r'$120{,}000$', r'$120{,}000$ (inside \texttt{certify\_orbit})', r'None on RDP (pure RDP, no vertex cap)'],
        [r'Polyline closure / seam gate', r'$\mathrm{poly\_ok\_coarse}$: $\mathrm{max\_seam} < 10^{-3}$, $n_v>3$', r'Recorded on audit polyline', r'$\mathrm{poly\_ok\_coarse}$ as in census', r'Continuous closure $c_{\mathrm{err}} = \max_b \|\mathbf r_b(T)-\mathbf r_b(0)\| < 10^{-7}$'],
        [r'Separation margin(s)', r'$\mathrm{lb}_1 > 5\times10^{-6}$ (Tier 1); $\mathrm{lb}_2 > 5\times10^{-8}$ with trigger $\mathrm{lb}_1 > -8\times10^{-5}$ (Tier 2)', r'$\mathrm{lb}$ on $5\times10^{-6}$ polyline reported (\texttt{lb\_fine}); audit $d_{\mathrm{poly3d}}$ on RDP ($\varepsilon=2\times10^{-6}$, cap $4{,}000$ pts/curve)', r'$\mathrm{margin}_1 = 2\times10^{-6}$; $\mathrm{margin}_2 = 10^{-7}$; trigger $\mathrm{lb}_1 > -8\times10^{-5}$', r'Exact segment-pair polyline distance $d_{\mathrm{poly}} > 2\times10^{-5}$ (no envelope subtraction)'],
        [r'Projection gate for integer acceptance', r'\texttt{poly\_lk\_certified} $\mathrm{ok}=\mathrm{True}$ ($\ge 2$ views, all equal)', r'Not used as census gate; 24-direction diagnostics reported separately', r'\texttt{poly\_lk\_certified} $\mathrm{ok}=\mathrm{True}$', r'\texttt{poly\_lk\_certified} $\mathrm{ok}=\mathrm{True}$ (refuses 0 times once other two gates pass)'],
        [r'Window on $m_3$', r'20 fixed slices $m_3 \in \{0.1,\dots,2.0\}$', r'Same 20 slices (audited orbits)', r'Inner 1\% fractional margin on each side of each Chen interval', r'Absolute inset $10^{-5}$ on each side of Chen $ci=0$ interval'],
    ],
    5,
    note=r"Inner-window conventions differ intentionally by analysis and are never mixed: the 48-interval adaptive continuation shrinks each interval of width $\Delta m_3$ by $0.01\,\Delta m_3$ on each side ($lo_{\mathrm{in}} = m_{3,\mathrm{lo}} + 0.01\,\mathrm{span}$, $hi_{\mathrm{in}} = m_{3,\mathrm{hi}} - 0.01\,\mathrm{span}$), whereas the high-resolution $ci=0$ seam-free chain uses an absolute inset of $10^{-5}$ on each side, giving profile window $[0.9983998829132158,\, 1.0045096633473097]$ inside Chen's full $ci=0$ interval $[0.9983898829132158,\, 1.0045196633473097]$. Source: \texttt{method\_params} in \texttt{master\_stats.json} and production source files.",
    font=r'\scriptsize',
    tabcolsep='3pt',
))

A(o2_control_para(C, RC['o2_env']) + '\n\n')


A(r'''
\subsection{Independent exact Gauss solid-angle cross-checks}
We cross-checked our multi-view projection integers against the exact segment-pair Gauss solid-angle formula on isotopy-tube-proved RDP coarsenings (Lemma~\ref{lem:isotopy}). The Gauss evaluation uses an entirely different mathematical and geometric construction from \texttt{poly\_lk\_certified}: instead of 2D projection crossings and STRtree filtering, it integrates the exact three-dimensional solid angle of every quadrilateral spanned by a pair of polygon segments.

\subsubsection*{Census cross-check}
From the 10{,}059 census orbits we drew a stratified random sample of $240$ pair observations with seed $20261227$: $80$ pairs per body pair (\texttt{12}, \texttt{13}, \texttt{23}), each consisting of $55$ with non-zero census $Lk$ and $25$ with zero census $Lk$, giving $165$ non-zero and $75$ zero observations overall. We re-built orbit polylines at $\mathrm{tol} = 2\times10^{-5}$ (\texttt{max\_total\_pts} $= 120{,}000$): $240/240$ re-builds succeeded with valid coarse polylines (\texttt{ok\_recomp} = True on $240/240$) and reproduced the exact census linking integer ($L_{\mathrm{recomp}} = L_{\mathrm{census}}$ on $240/240$). We then applied two sequential resolution and isotopy gates before Gauss evaluation: (i) re-computed polyline envelope separation lower bound \texttt{lb} $> 0$, passed by $161/240$ (Gate 1); and (ii) existence of an isotopy-tube-proved RDP coarsening with $\varepsilon_c \in [5\times10^{-6}, 2\times10^{-4}]$, $n_{A_c} n_{B_c} \le 3.6\times10^7$, and $d_{\min}(A_c,B_c) > 2\varepsilon_c$ (Gate 2, the isotopy-coarsening gate), passed by $89$ of the $161$ Gate-1 pairs (receiving an exact Gauss evaluation on $89/89$). Table~\ref{tab:gauss_census} gives exact flow accounting.
''')

g_c = M['gauss_census_crosscheck']
w_gc = g_c['wilson_glk_eq_census']
g_rows = []
for ptag in ('12', '13', '23'):
    sub = [r for r in GLK_C if r['pair'] == ptag]
    assert len(sub) == 80
    n_nz = sum(1 for r in sub if int(r['L_census']) != 0)
    n_zero = sum(1 for r in sub if int(r['L_census']) == 0)
    n_pass = sum(1 for r in sub if r['ok_recomp'] and float(r['lb_recomp']) > 0)
    g_done = [r for r in sub if r['glk_raw_exact'] is not None]
    n_glk = len(g_done)
    n_mc = sum(1 for r in g_done if r['glk_matches_L_census'])
    n_mr = sum(1 for r in g_done if r['glk_matches_L_recomp'])
    max_dev = max((abs(float(r['glk_raw_exact']) - int(r['L_census'])) for r in g_done), default=0.0)
    min_gap = min((float(r['coarse_dmin']) - 2.0 * float(r['coarse_eps']) for r in g_done), default=float('nan'))
    assert n_pass >= n_glk and n_mc == n_glk and n_mr == n_glk
    assert min_gap > 0
    g_rows.append([
        f'Pair ({ptag[0]},{ptag[1]})', f'{len(sub)} ({n_nz}/{n_zero})', str(n_pass), str(n_glk),
        f'{n_mc}/{n_glk} (100\\%)', f'{n_mr}/{n_glk} (100\\%)', fe(max_dev, 2),
    ])
all_pass = sum(1 for r in GLK_C if r['ok_recomp'] and float(r['lb_recomp']) > 0)
all_g = [r for r in GLK_C if r['glk_raw_exact'] is not None]
assert len(GLK_C) == 240 and all_pass == 161 and len(all_g) == 89
min_gap_all = min(float(r['coarse_dmin']) - 2.0 * float(r['coarse_eps']) for r in all_g)
g_rows.append([
    r'\textbf{Total}', r'\textbf{240 (165/75)}', r'\textbf{161}', r'\textbf{89}',
    r'\textbf{89/89 (100\%)}', r'\textbf{89/89 (100\%)}', fe(max(abs(float(r['glk_raw_exact']) - int(r['L_census'])) for r in all_g), 2),
])
A(add_tabx(
    'gauss_census',
    r'Exact Gauss solid-angle cross-check on the stratified census sample. Columns show the number of sampled pairs (non-zero/zero census $Lk$), the number passing the Gate 1 margin filter $\mathrm{lb}>0$ on re-built polylines (all $240/240$ already satisfy $\mathrm{ok}_{\mathrm{recomp}}=\mathrm{True}$ and exact integer reproduction), the number with an isotopy-tube-proved coarsening within vertex-product budget $\mathrm{max\_prod}=3.6\times10^{7}$ (hence receiving an exact Gauss evaluation), agreement counts with census $Lk$ and with re-computed $Lk$, and the largest deviation of the Gauss floating-point sum from the exact integer.',
    'L C C C C C C',
    ['Pair', r'Sampled ($L\ne0/L=0$)', r'Gate 1 pass ($\mathrm{lb}>0$)', r'Gauss evaluated', r'Match $L_{\mathrm{census}}$', r'Match $L_{\mathrm{recomp}}$', r'Max $|Lk_G - L|$'],
    g_rows, 7,
    note=f"Denominator accountability: $240 - 161 = 79$ sampled pairs fail Gate 1 ($\\mathrm{{lb}} \\le 0$ on the rebuilt $2\\times10^{{-5}}$ polyline, although $240/240$ rebuild cleanly and reproduce the exact census integer), and $161 - 89 = 72$ pass Gate 1 but have no RDP coarsening satisfying $d_{{\\min}} > 2\\varepsilon_c$ within $\\mathrm{{max\\_prod}} = 3.6\\times10^{{7}}$; $79 + 72 = 151$ pairs receive no Gauss evaluation and are excluded from the agreement denominator (we report actual $n = 89$, never $240$ or $161$). Overall agreement is $89/89$ for both census and re-computed integers ($100\\%$, Wilson 95\\% CI ${100*float(w_gc['lo']):.2f}\\%$--${100*float(w_gc['hi']):.2f}\\%$). On all 89 Gauss-evaluated pairs the minimum isotopy margin $d_{{\\min}}(A_c,B_c) - 2\\varepsilon_c$ is positive (minimum ${min_gap_all:.2e}$), so Lemma~\\ref{{lem:isotopy}} applies to each one. Sample seed $20261227$; census polyline tolerance $2\\times10^{{-5}}$.",
    font=r'\small',
    tabcolsep='3.5pt',
))

A(r'''
\subsubsection*{\texorpdfstring{$ci=0$}{ci=0} chain cross-check}
On the $ci=0$ chain profile we selected $42$ distinct masses $m_3$ (every sixth chain point from the $246$-point chain plus the $m_3 = 1$ anchor point; exact tag counts and masses verified directly from the Gauss output file). At these $42$ points, all three profile resolution gates of the $ci=0$ profile (\texttt{dp > 2e-5}, closure $c_{\mathrm{err}} < 10^{-7}$, and \texttt{poly\_lk\_certified} \texttt{ok=True}) were satisfied for $105$ pair-instances out of $42 \times 3 = 126$. Every one of these $105$ resolved pair-instances received an isotopy-tube-proved RDP coarsening (using the same candidate generator, $\mathrm{max\_prod} = 3.6\times10^7$, and $d_{\min} > 2\varepsilon_c$ test) and exact Gauss evaluation.
''')

ev_by_p = {'12': [], '13': [], '23': []}
for p in GLK_0:
    for ptag in ('12', '13', '23'):
        if p.get('ok' + ptag) and p.get('glk' + ptag) is not None:
            Lv = int(p['L' + ptag])
            gv = float(p['glk' + ptag])
            ev_by_p[ptag].append((Lv, gv, float(p['dmin_coarse' + ptag]) - 2.0 * float(p['eps_coarse' + ptag]), float(p['eps_coarse' + ptag])))
assert sum(len(v) for v in ev_by_p.values()) == 105
n_anchor_tags = sum(1 for p in GLK_0 if 'anchor' in str(p.get('tag', '')).lower())
n_chain_tags = len(GLK_0) - n_anchor_tags
m3_glk_min = min(float(p['m3']) for p in GLK_0)
m3_glk_max = max(float(p['m3']) for p in GLK_0)
g0_rows = []
for ptag in ('12', '13', '23'):
    v = ev_by_p[ptag]
    vals = sorted(set(x[0] for x in v))
    lstr = ', '.join(f'${L}$ ({sum(1 for x in v if x[0]==L)})' for L in vals)
    n_m = sum(1 for x in v if abs(x[1] - x[0]) < 1e-6)
    assert n_m == len(v)
    mx_dev = max(abs(x[1] - x[0]) for x in v)
    min_g = min(x[2] for x in v)
    g0_rows.append([
        f'Pair ({ptag[0]},{ptag[1]})', str(len(v)), lstr, f'{n_m}/{len(v)} (100\\%)', fe(mx_dev, 2), fe(min_g, 2),
    ])
all_0_dev = max(abs(x[1] - x[0]) for v in ev_by_p.values() for x in v)
all_0_mg = min(x[2] for v in ev_by_p.values() for x in v)
g0_rows.append([
    r'\textbf{Total}', r'\textbf{105}', r'\textbf{3 distinct integers overall: $-28, 44, 52$ (pair counts $2+1+2=5$)}',
    r'\textbf{105/105 (100\%)}', fe(all_0_dev, 2), fe(all_0_mg, 2),
])
A(add_tabx(
    'gauss_ci0',
    r'Exact Gauss solid-angle cross-check on the 42 selected $m_3$ points of the $ci=0$ chain profile. Numbers in parentheses in the third column give how many pair-instances have each resolved integer value. Across all three pairs combined there are $3$ distinct integer values ($-28, 44, 52$), with $2$ distinct per-pair values for pair $(1,2)$, $1$ for pair $(1,3)$, and $2$ for pair $(2,3)$.',
    'L C L C C C',
    ['Pair', 'Evaluated', r'Covered integers $L$ (count)', r'Match $L_{\mathrm{profile}}$', r'Max $|Lk_G - L|$', r'Min $d_{\min} - 2\varepsilon_c$'],
    g0_rows, 6,
    note=f"Across the {len(GLK_0)} selected points ({n_chain_tags} chain points and {n_anchor_tags} anchor point, $m_3$ spanning ${m3_glk_min:.12f}$ to ${m3_glk_max:.12f}$, including the $m_3=1$ anchor with $c_{{\\mathrm{{err}}}} = 2.645\\times10^{{-10}}$), overall exact Gauss agreement is $105/105$ ($100\\%$, Wilson 95\\% CI $[96.47\\%, 100.00\\%]$). Crucially, independent Gauss evaluation directly confirms \\textbf{{both}} sides of both reconnection transitions: $L_{{12}} = 52$ (post-reconnection state, 1 pair-instance) as well as $L_{{12}} = 44$, and $L_{{23}} = 52$ (pre-reconnection plateau, 3 pair-instances) as well as $L_{{23}} = 44$, alongside $L_{{13}} = -28$ at all 36 pair-13 evaluations. Note that the $21$ remaining pair-instances ($126 - 105 = 21$) fail at least one of the three analytic profile gates (closure $c_{{\\mathrm{{err}}}} < 10^{{-7}}$ or margin $\\mathrm{{dp}} > 2\\times10^{{-5}}$) at these 42 sampled points and are not assigned an integer.",
    font=r'\small',
    tabcolsep='3.5pt',
))



from statsmodels.stats.contingency_tables import StratifiedTable as _StratT

def _slice_table_for_pair(ptag):
    Lcol = 'L' + ptag
    okcol = 'ok' + ptag
    rows_out = []
    tabs = []
    cmh_tabs_flag = []
    n_lt = n_gt = n_eq = n_na = 0
    n_s_empty = 0
    for m3v in sorted(C['m3'].unique()):
        d = C[np.isclose(C['m3'].astype(float), float(m3v), atol=1e-12)]
        sD = d[(d[okcol].astype(bool)) & (d['stability'] == 'S')]
        uD = d[(d[okcol].astype(bool)) & (d['stability'] == 'U')]
        nS, nU = len(sD), len(uD)
        kS = int((sD[Lcol] != 0).sum()) if nS else 0
        kU = int((uD[Lcol] != 0).sum()) if nU else 0
        if nS > 0 and nU > 0:
            tabs.append([[kS, nS - kS], [kU, nU - kU]])
            rd = 100.0 * (kS / nS - kU / nU)
            rd_s = f'{rd:+.2f}'
            if kS / nS < kU / nU:
                n_lt += 1
            elif kS / nS > kU / nU:
                n_gt += 1
            else:
                n_eq += 1
            s_cell = f'{kS}/{nS}'
            u_cell = f'{kU}/{nU}'
        else:
            rd_s = r'--'
            n_na += 1
            if nS == 0:
                n_s_empty += 1
            s_cell = f'{kS}/{nS}' if nS else r'0/0'
            u_cell = f'{kU}/{nU}' if nU else r'0/0'
        rows_out.append((float(m3v), nS, nU, kS, kU, s_cell, u_cell, rd_s))
    st = _StratT(np.array(tabs).transpose(1, 2, 0))
    or_p = float(st.oddsratio_pooled)
    lo_p, hi_p = st.oddsratio_pooled_confint()
    p_u = float(st.test_null_odds(correction=False).pvalue)
    p_c = float(st.test_null_odds(correction=True).pvalue)
    return rows_out, len(tabs), n_lt, n_gt, n_eq, n_na, n_s_empty, or_p, (lo_p, hi_p), p_u, p_c

r12_sl, ncmh12, nlt12, ngt12, neq12, nna12, nse12, or12, ci_or12, pu12, pc12 = _slice_table_for_pair('12')
r13_sl, ncmh13, nlt13, ngt13, neq13, nna13, nse13, or13, ci_or13, pu13, pc13 = _slice_table_for_pair('13')
st12_rc, st13_rc = RC['strat']['12'], RC['strat']['13']
assert abs(or12 - st12_rc['cmh_common_OR_S_over_U']) < 1e-9 and abs(pu12 - st12_rc['cmh_P_uncorrected']) < 1e-18
assert abs(or13 - st13_rc['cmh_common_OR_S_over_U']) < 1e-9 and abs(pu13 - st13_rc['cmh_P_uncorrected']) < 1e-18
assert (ncmh12, nlt12, ngt12, n_eq if False else neq12) == (18, 16, 2, 0)
assert (ncmh13, nlt13, ngt13, neq13) == (20, 17, 2, 1)

bhf = RC['bh_families']
s26_rows = []
for i in range(20):
    m3v, nS12, nU12, kS12, kU12, s12c, u12c, rd12 = r12_sl[i]
    _, _, _, _, _, s13c, u13c, rd13 = r13_sl[i]
    s26_rows.append([f'{m3v:.1f}', f'{s12c} vs {u12c}', rd12, f'{s13c} vs {u13c}', rd13])

A(r"""
\subsection{Mass-stratified stability associations and BH families}
Unstratified S versus U prevalence comparisons mix the 20 mass slices because $m_3$ differs between stability classes. To isolate the within-mass association we stratify each pair's resolved cohort ($ok_{12}$ or $ok_{13}$ true) by the 20 catalogue mass slices $m_3 \in \{0.1, 0.2, \dots, 2.0\}$, keeping only slices in which both S and U resolved cohorts are non-empty. Table~\ref{tab:strat_m3_Lk} reports per-slice resolved non-zero counts and prevalence risk differences. Conditional on non-zero $|Lk|$, we also test whether the \emph{amplitude} of non-zero linking differs between S and U within mass strata using van Elteren stratified rank tests, and compute the pair-count-weighted mean of stratum Cliff $\delta$ on those non-zero observations. This separates three distinct questions---non-zero prevalence among all resolved pairs (unstratified and m$_3$-stratified), unstratified magnitude over all resolved pairs (dominated by zeros), and magnitude conditional on non-zero $Lk$---into explicitly separate non-overlapping multiple-testing families rather than mixing them in a single family or double-counting prevalence tests.
""")

ves12 = RC['strat']['12']['van_Elteren_exploratory_sensitivity']
ves13 = RC['strat']['13']['van_Elteren_exploratory_sensitivity']
assert ves12['leave_out_m3_1']['p'] > 0.05 and ves13['leave_out_m3_1']['p'] > 0.05
s26_note = (
    r"Data source: \texttt{census\_full.parquet} ($n = 10{,}059$ orbits, $S = 1{,}996$ stable and $U = 8{,}063$ unstable; pair-resolved cohorts $n_{12} = 8{,}639$ and $n_{13} = 4{,}466$). Cells in columns 2 and 4 show pair-resolved non-zero count / pair-resolved group count as $k/n$ (non-zero count over pair-resolved group count) for S versus U. "
    rf"For Lk$_{{12}}$ (pair 1,2): among the $18$ slices with both groups resolved and non-empty ($S$ pair-resolved denominator $n_S = 0$ at $m_3 = 0.1$ and $0.2$, where S has $0$ resolved orbits and U has $2$ and $3$ resolved orbits respectively), S non-zero prevalence is lower than U on $16$ slices and higher on $2$ slices ($m_3 = 1.0$ and $1.5$). Mantel--Haenszel common odds ratio (S over U odds of non-zero $Lk_{{12}}$) is ${or12:.4f}$ with pooled Woolf 95\% CI (on the OR scale) $[{ci_or12[0]:.4f}, {ci_or12[1]:.4f}]$, uncorrected CMH $\chi^2 = {st12_rc['cmh_chi2_uncorrected']:.2f}$, $P = {pu12:.4e}$ (Yates continuity-corrected $P = {pc12:.4e}$ reported as reference). Cochran weighted risk difference (weights $w_h = n_{{S,h}}n_{{U,h}}/(n_{{S,h}}+n_{{U,h}})$) is ${st12_rc['cochran_weighted_RD_pp']:+.2f}$ percentage points (bootstrap 95\% CI $[{st12_rc['cochran_weighted_RD_CI95_pp'][0]:+.2f}, {st12_rc['cochran_weighted_RD_CI95_pp'][1]:+.2f}]$ pp from $B = 4{{,}}000$ within-stratum resamples). Conditional on non-zero $|Lk_{{12}}|$ on the $17$ strata where both groups have at least one non-zero value, van Elteren $z = {st12_rc['van_Elteren_conditional_absL']['z']:.4f}$ (larger ranks in S), two-sided $P = {st12_rc['van_Elteren_conditional_absL']['p']:.4e}$, conditional amplitude BH $q_{{m=2}} = {bhf['ve_m2']['q_L12']:.4e}$ (family $m=2$); pair-count-weighted stratum Cliff $\delta_w = {st12_rc['cond_pair_weighted_stratified_Cliff_delta']:+.4f}$ (95\% CI $[{st12_rc['cond_pair_weighted_stratified_Cliff_delta_CI95'][0]:+.4f}, {st12_rc['cond_pair_weighted_stratified_Cliff_delta_CI95'][1]:+.4f}]$, $B = 2{{,}}000$ within-stratum bootstrap). Stratum-wise direction is heterogeneous ({ves12['n_strata_delta_positive']} positive vs {ves12['n_strata_delta_negative']} negative of $17$ non-zero strata, range $[{ves12['strata_cliffs_delta_min']:+.3f}, {ves12['strata_cliffs_delta_max']:+.3f}]$) and is dominated by the $m_3=1$ slice (weighted rank-sum numerator fraction {100*ves12['m3_1_stratum']['fraction_of_net_weighted_u_contrib']:.1f}\%); omitting $m_3=1.0$ gives $z = {ves12['leave_out_m3_1']['z']:+.3f}$, $P = {ves12['leave_out_m3_1']['p']:.4f}$, $\delta_w = {ves12['leave_out_m3_1']['delta_w']:+.4f}$ (leave-one-out $P < 0.05$ in {ves12['loo_n_p_lt_0_05']}/17 strata; per-stratum values and all leave-one-out $z, P$ in Table~\ref{{tab:ve_heterogeneity}}). "
    rf"For Lk$_{{13}}$ (pair 1,3): all $20$ slices have both resolved groups non-empty; S prevalence is lower on $17$ slices, higher on $2$ slices ($m_3 = 0.4$ and $0.7$), and equal on $1$ slice ($m_3 = 0.1$, both $0$). Common OR $= {or13:.4f}$ with pooled 95\% CI $[{ci_or13[0]:.4f}, {ci_or13[1]:.4f}]$, uncorrected CMH $\chi^2 = {st13_rc['cmh_chi2_uncorrected']:.2f}$, $P = {pu13:.4e}$ (Yates $P = {pc13:.4e}$). Cochran weighted RD $= {st13_rc['cochran_weighted_RD_pp']:+.2f}$ pp (95\% CI $[{st13_rc['cochran_weighted_RD_CI95_pp'][0]:+.2f}, {st13_rc['cochran_weighted_RD_CI95_pp'][1]:+.2f}]$ pp). Conditional on non-zero $|Lk_{{13}}|$ on $17$ strata, van Elteren $z = {st13_rc['van_Elteren_conditional_absL']['z']:.4f}$, $P = {st13_rc['van_Elteren_conditional_absL']['p']:.4e}$, conditional amplitude BH $q_{{m=2}} = {bhf['ve_m2']['q_L13']:.4e}$; $\delta_w = {st13_rc['cond_pair_weighted_stratified_Cliff_delta']:+.4f}$ (95\% CI $[{st13_rc['cond_pair_weighted_stratified_Cliff_delta_CI95'][0]:+.4f}, {st13_rc['cond_pair_weighted_stratified_Cliff_delta_CI95'][1]:+.4f}]$). Conditional non-zero $Lk_{{13}}$ amplitude shows still stronger heterogeneity: {ves13['n_strata_delta_positive']} positive vs {ves13['n_strata_delta_negative']} negative stratum Cliff $\delta$ values (range $[{ves13['strata_cliffs_delta_min']:+.3f}, {ves13['strata_cliffs_delta_max']:+.3f}]$), with $m_3=1$ contributing {100*ves13['m3_1_stratum']['fraction_of_net_weighted_u_contrib']:.1f}\% of the net weighted rank-sum numerator; omitting $m_3=1.0$ flips $z$ to {ves13['leave_out_m3_1']['z']:+.3f} ($P = {ves13['leave_out_m3_1']['p']:.4f}$), and omitting $m_3=0.7$ also yields $P = {[r['p'] for r in ves13['loo_drops_with_p_ge_0_05'] if abs(r['m3_dropped'] - 0.7) < 1e-9][0]:.4f} \ge 0.05$ ({ves13['loo_n_p_lt_0_05']}/17 leave-one-out $P < 0.05$; Table~\ref{{tab:ve_heterogeneity}}). "
    + s26_bh_tail(bhf)
)

A(add_tabx(
    'strat_m3_Lk',
    r'Mass-slice stratification of non-zero $Lk_{12}$ and $Lk_{13}$ prevalence among resolved S and U cohorts across all 20 catalogue masses $m_3$. Column 2 gives $k_{S}/n_{S}$ vs $k_{U}/n_{U}$ for pair (1,2), where each $k/n$ is the non-zero count divided by the pair-resolved group count; column 3 gives the S-minus-U prevalence difference $\Delta$ pp in percentage points; columns 4--5 give the same quantities for pair (1,3). Dashes in column 3 indicate slices where $n_S = 0$ (not included in CMH stratum sums).',
    'C C C C C',
    [r'$m_3$', r'Pair (1,2): $k_S/n_S$ vs $k_U/n_U$', r'Pair (1,2) $\Delta$ pp', r'Pair (1,3): $k_S/n_S$ vs $k_U/n_U$', r'Pair (1,3) $\Delta$ pp'],
    s26_rows, 5,
    note=s26_note,
    font=r'\scriptsize',
    tabcolsep='3pt',
))

A(selection_sensitivity_tex(C, HERE, FIN, SUB_IN) + '\n')


A(r'''
\section{Symbolic dynamics and spatial link topology: complete statistics}
\subsection{Word definitions, stored string representation, and grouping rule}
The Li--Liao database supplies two symbolic fields for each orbit: \texttt{topological\_sequence} (the full topological sequence) and \texttt{reduced\_topological\_sequence} (the reduced topological sequence; Li and Liao, 2026, repository \url{https://github.com/sjtu-liao/three-body}). Each character '1', '2', or '3' in the expanded sequence encodes a syzygy event in Li--Liao's convention, which we state geometrically: projecting the three bodies onto the plane perpendicular to the conserved total angular momentum vector $\mathbf{L}$, a syzygy is a configuration in which the three projected positions are collinear, and the recorded label identifies which body (1, 2, or 3) occupies the middle position among the three projected bodies at that event (Li and Liao, 2026).

Two representation properties of the distributed fields are important and are handled explicitly and consistently in our code:
\begin{enumerate}[label=(\roman*), leftmargin=2.2em, itemsep=2pt]
\item The \textbf{full word} \texttt{topological\_sequence} is always stored as a plain digit string over $\{1,2,3\}$ (no parentheses). The \textbf{reduced word} \texttt{reduced\_topological\_sequence} is stored in Li--Liao's canonical compact notation: either a plain digit string (e.g., \texttt{12} or \texttt{21}) or a power expression such as \texttt{(12)\textasciicircum{}5}, denoting the primitive block \texttt{12} repeated $5$ times (an expanded string of length $10$). ''')
A(r5_null_sentence(C, HERE) + ' ')
A(r'''We also report a sensitivity analysis excluding \texttt{NULL} rows below; at $m_3=1$ nothing changes, and across all $m_3$ the multi-valued shared-word rate changes by less than $0.06$ percentage points ($90.28\% \to 90.23\%$).
\item For Spearman correlations with word length, we follow our specified pipeline definition of \textbf{word length as stored character count} $\mathrm{wlen}(w) = \mathrm{len}(\mathrm{str}(w))$ (so $\mathrm{wlen}(\texttt{(12)\textasciicircum{}5}) = 6$, not the expanded length $10$). This is stated explicitly so every correlation coefficient can be reproduced from the parquet columns without ambiguity. For display in figure labels we use \texttt{compact\_word}, which finds the minimal primitive block $u_0$ of the base block and rewrites $(u)^{k}$ as $(u_0)^{m_{\mathrm{rep}}}$ with an internal assertion that re-expanding $u_0$ repeated $m_{\mathrm{rep}}$ times reproduces the original expanded string character for character (for example, \texttt{(12)\textasciicircum{}66} expands to \texttt{12} repeated $66$ times, total length $132$).
\end{enumerate}
Throughout this section, a \textbf{link triple} is the ordered triple $(Lk_{12}, Lk_{13}, Lk_{23})$ of integers resolved on a three-pair-resolved orbit (all $3{,}515$ orbits in the analysis have $Lk_{ij}$ resolved on all three pairs). A word is \textbf{multi-valued} (non-deterministic for linking) if the orbits carrying that exact word string realize at least $2$ distinct link triples. A \textbf{shared word} is a word carried by at least $2$ orbits within the specified scope ($m_3 = 1$ slice only, or all $m_3$ pooled).

\subsection{Main result: words do not determine spatial link triples}
Across all $3{,}515$ three-pair-resolved census orbits there are $1{,}033$ distinct resolved link triples, $1{,}950$ distinct full-word strings, and $1{,}628$ distinct reduced-word strings. Table~\ref{tab:word_blocks} summarizes all four specified scopes.
''')

WL = M['word_link']
b_mr = WL['m3_1__reduced_topological_sequence']
b_mf = WL['m3_1__topological_sequence']
b_ar = WL['all_m3__reduced_topological_sequence']
b_af = WL['all_m3__topological_sequence']
assert (b_mr['n_distinct_words'], b_mr['n_distinct_link_triples']) == (409, 415)
assert b_mr['n_distinct_words'] < b_mr['n_distinct_link_triples']
assert (b_mr['same_word_different_link_pair_count'], b_mr['same_word_pair_count']) == (680, 700)
assert (b_mf['same_word_different_link_pair_count'], b_mf['same_word_pair_count']) == (474, 494)
assert (b_ar['same_word_different_link_pair_count'], b_ar['same_word_pair_count']) == (18413, 18987)
assert (b_af['same_word_different_link_pair_count'], b_af['same_word_pair_count']) == (13813, 14269)

wblock_rows = []
for lab, scope, d in [
    (r'Reduced word', r'$m_3 = 1$', b_mr),
    (r'Full word', r'$m_3 = 1$', b_mf),
    (r'Reduced word', r'all $m_3$ pooled', b_ar),
    (r'Full word', r'all $m_3$ pooled', b_af),
]:
    fp_d = d['frac_multi_words_multi_links']
    cb = d['frac_cluster_bootstrap_B2000_ci']
    prate = f"{100.0 * float(d['frac_same_word_pairs_different_links']):.2f}"
    wblock_rows.append([
        f'{lab}, {scope}', f"{int(d['n_orbits']):,}",
        f"{int(d['n_distinct_words']):,} / {int(d['n_distinct_link_triples']):,}",
        str(int(d['n_multi_orbit_words'])),
        f"{int(d['k_multi_orbit_words_with_distinct_links'])}/{int(d['n_multi_orbit_words'])} ({fp_d['p']*100:.2f}\\%; [{fp_d['lo']*100:.2f}\\%, {fp_d['hi']*100:.2f}\\%])",
        f"[{cb[0]*100:.2f}\\%, {cb[1]*100:.2f}\\%]; max {int(d['max_distinct_link_triples_in_one_word'])}",
        f"{int(d['same_word_different_link_pair_count']):,}/{int(d['same_word_pair_count']):,} ({prate}\\%)",
    ])

A(add_tabx(
    'word_blocks',
    r'Non-determinism of link triples given symbolic words across four scopes. Column 3 reports distinct stored words / distinct link triples; column 5 reports the number and proportion of shared words (carried by $\ge 2$ orbits in scope) that map to $\ge 2$ distinct link triples, with Wilson 95\% CI; column 6 gives the word-cluster bootstrap 95\% CI ($B = 2{,}000$ resamples of shared words, preserving all orbits of each sampled word) and the maximum number of distinct link triples realized by any single word.',
    'L C C C L L L',
    ['Word field and scope', 'Orbits $n$', r'Words / triples', r'Shared words', r'Shared words with $\ge 2$ triples (\% [Wilson CI])', r'Cluster bootstrap 95\% CI; max', r'Disagreeing pairs within words (k/n, \%)'],
    wblock_rows, 7,
    note=rf"Pigeonhole counting bound at $m_3 = 1$: the $664$ three-pair-resolved orbits carry $409$ distinct reduced words but $415$ distinct link triples. If the link triple were a single-valued function of the reduced word, assigning each reduced word to its unique link triple would define a surjection from a $409$-element finite set onto a $415$-element finite set, which is impossible because $409 < 415$. Same-word disagreement pairs in column 7 are unordered orbit pairs sharing the exact same word string that carry different link triples; Wilson CIs for these pair proportions (computed for Figure~S3) are: reduced $m_3=1$ $[96.18\%, 98.29\%]$, full $m_3=1$ $[93.87\%, 97.25\%]$, reduced all $m_3$ $[96.74\%, 97.19\%]$, full all $m_3$ $[96.52\%, 97.04\%]$ (computed directly from the counts in column 7).",
    font=r'\scriptsize',
    tabcolsep='3.5pt',
))
# Replace placeholder Wilson CIs in note with exact computed values
from statsmodels.stats.proportion import proportion_confint
_last_tbl = L[-1]
def _wci_str(k, n):
    lo, hi = proportion_confint(k, n, method='wilson')
    return f'[{100*lo:.2f}\\%, {100*hi:.2f}\\%]'
_exact_note_ci = ', '.join([
    f"reduced $m_3=1$ {_wci_str(680,700)}",
    f"full $m_3=1$ {_wci_str(474,494)}",
    f"reduced all $m_3$ {_wci_str(18413,18987)}",
    f"full all $m_3$ {_wci_str(13813,14269)}",
])
L[-1] = re.sub(r'reduced \$m_3=1\$ \[[^\]]*\], full \$m_3=1\$ \[[^\]]*\], reduced all \$m_3\$ \[[^\]]*\], full all \$m_3\$ \[[^\]]*\]', _exact_note_ci, _last_tbl)

ns_r = NSENS['reduced_topological_sequence']
ns_f = NSENS['topological_sequence']
A((
    r'''\paragraph{Sensitivity to \texttt{NULL} tokens and cross-mass pooling.}
At $m_3 = 1$, neither full nor reduced words contain any \texttt{NULL} token ($0$ of $664$ orbits), so the pigeonhole inequality $409 < 415$ and the reduced-word rate $89/91$ ($97.80\%$) are untouched by \texttt{NULL} handling. Across all $m_3$, removing the $7$ orbits with reduced \texttt{NULL} leaves $n = @NR_N@$ orbits, $@NR_W@$ distinct words, $@NR_T@$ link triples, and $@NR_K@/@NR_SH@$ ($@NR_PCT@\%$) of shared words mapping to multiple triples (vs $195/216$, $90.28\%$, with \texttt{NULL} included). Removing the $3$ orbits with full-word \texttt{NULL} leaves $n = @NF_N@$ orbits, $@NF_W@$ distinct words, and $@NF_K@/@NF_SH@$ ($@NF_PCT@\%$) shared words multi-valued. All conclusions are completely insensitive to \texttt{NULL} handling. Source: \texttt{word\_null\_sensitivity.json}.
'''
).replace('@NR_N@', f"{int(ns_r['n_orbits']):,}")
 .replace('@NR_W@', f"{int(ns_r['n_distinct_words']):,}")
 .replace('@NR_T@', f"{int(ns_r['n_distinct_triples']):,}")
 .replace('@NR_K@', str(int(ns_r['k_shared_multi_triple'])))
 .replace('@NR_SH@', str(int(ns_r['n_shared_words_ge2'])))
 .replace('@NR_PCT@', f"{100.0*ns_r['k_shared_multi_triple']/ns_r['n_shared_words_ge2']:.2f}")
 .replace('@NF_N@', f"{int(ns_f['n_orbits']):,}")
 .replace('@NF_W@', f"{int(ns_f['n_distinct_words']):,}")
 .replace('@NF_K@', str(int(ns_f['k_shared_multi_triple'])))
 .replace('@NF_SH@', str(int(ns_f['n_shared_words_ge2'])))
 .replace('@NF_PCT@', f"{100.0*ns_f['k_shared_multi_triple']/ns_f['n_shared_words_ge2']:.2f}")
)

A(r'''
\subsection{Word length correlates with $|Lk_{12}|$ and $|Lk_{13}|$ in opposite directions on the same orbits}
A compact scalar summary of a word is its length. If word length drove spatial linking complexity monotonically, one would expect consistent sign of association across body pairs. On the exact same $n = 3{,}515$ three-pair-resolved orbits, however, stored word length correlates \textbf{negatively} with $|Lk_{12}|$ and \textbf{positively} with $|Lk_{13}|$. Table~\ref{tab:word_corr} reports both the all-$m_3$ three-pair-resolved cohort (unadjusted two-sided $P$ values, stated outside the $m=12$ stability hypothesis family) and the $m=12$ core family correlations on pair-resolved cohorts (with BH-adjusted $q$ values and percentile bootstrap CIs).
''')

ws = M['word_link_spearman_from_parquet']
sp12_pair = C_T['S_vs_U_tests_among_certified']['abs_Lk12_vs_topo_word_len_spearman']
sp13_pair = C_T['S_vs_U_tests_among_certified']['abs_Lk13_vs_topo_word_len_spearman']
wc_rows = [
    [r'Full word length vs $|Lk_{12}|$ (all-three-res. cohort)', '3,515', f"{ws['raw']['L12']['rho']:.5f}", pw(ws['raw']['L12']['P']), r'Unadjusted (outside $m=12$ family)'],
    [r'Full word length vs $|Lk_{13}|$ (all-three-res. cohort)', '3,515', f"{ws['raw']['L13']['rho']:.5f}", pw(ws['raw']['L13']['P']), r'Unadjusted (outside $m=12$ family)'],
    [r'Reduced word length vs $|Lk_{12}|$ (all-three-res. cohort)', '3,515', f"{ws['reduced']['L12']['rho']:.5f}", pw(ws['reduced']['L12']['P']), r'Unadjusted (outside $m=12$ family)'],
    [r'Reduced word length vs $|Lk_{13}|$ (all-three-res. cohort)', '3,515', f"{ws['reduced']['L13']['rho']:.5f}", pw(ws['reduced']['L13']['P']), r'Unadjusted (outside $m=12$ family)'],
    [r'Full word length vs $|Lk_{12}|$ (pair-resolved cohort)', f"{sp12_pair['n']:,}", f"{sp12_pair['rho']:.5f} [{sp12_pair['ci95'][0]:.5f}, {sp12_pair['ci95'][1]:.5f}]", pw(sp12_pair['p']), f"$q_{{\\mathrm{{BH}}}} = {sp12_pair['q_BH']:.2e}$ ($m=12$)"],
    [r'Full word length vs $|Lk_{13}|$ (pair-resolved cohort)', f"{sp13_pair['n']:,}", f"{sp13_pair['rho']:.5f} [{sp13_pair['ci95'][0]:.5f}, {sp13_pair['ci95'][1]:.5f}]", pw(sp13_pair['p']), f"$q_{{\\mathrm{{BH}}}} = {sp13_pair['q_BH']:.2e}$ ($m=12$)"],
]
A(add_tabx(
    'word_corr',
    r'Spearman rank correlations between symbolic word length (stored string length in characters) and $|Lk_{ij}|$. Rows 1--4 are computed on the identical $3{,}515$ three-pair-resolved orbits with unadjusted two-sided $P$ values; rows 5--6 belong to the $m=12$ core stability BH family (CIs: percentile bootstrap $B=1{,}000$ resampling orbit pairs, from \texttt{master\_stats.json}).',
    'L C C L L',
    ['Correlation tested', 'n', r'Spearman $\rho$ [95\% CI for rows 5--6]', r'Two-sided $P$', 'Family / adjustment'],
    wc_rows, 5,
    note=(
        r'On the identical 3,515 three-pair-resolved orbits, full word length gives $\rho(|Lk_{12}|) = -0.0963$ versus $\rho(|Lk_{13}|) = +0.3281$, and reduced word length gives $-0.2452$ versus $+0.3145$: the signs of association are opposite for the two pairs. Length is therefore neither necessary nor sufficient to predict spatial link integers. Bootstrap CI method string recorded for rows 5--6: '
        + str(sp12_pair.get('ci_method', 'bootstrap')) + r'. Rows 1--4 report exact $\rho$ and two-sided asymptotic Spearman $P$ on the fixed 3,515-orbit cohort.'
    ),
    font=r'\small',
))

all3_mask = C['ok_all3'].fillna(False).astype(bool)
all3_df = C[all3_mask]
assert len(all3_df) == 3515
f00 = int(((all3_df['L12'] == 0) & (all3_df['L13'] == 0)).sum())
f01 = int(((all3_df['L12'] == 0) & (all3_df['L13'] != 0)).sum())
f10 = int(((all3_df['L12'] != 0) & (all3_df['L13'] == 0)).sum())
f11 = int(((all3_df['L12'] != 0) & (all3_df['L13'] != 0)).sum())
assert f00 + f01 + f10 + f11 == 3515 and (f00, f01, f10, f11) == (464, 1647, 127, 1277)
_l12_arr = C.loc[C['ok12'].astype(bool), 'L12'].values.astype(float)
_med_l12 = float(np.median(_l12_arr))
_p95_l12 = float(np.percentile(_l12_arr, 95))
_p95_abs_l12 = float(np.percentile(np.abs(_l12_arr), 95))
assert (_med_l12, _p95_l12, _p95_abs_l12) == (0.0, 9.0, 18.0) and len(_l12_arr) == 8639
A(add_tabx(
    'word_nonzero4',
    r'Joint non-zero pattern of $Lk_{12}$ and $Lk_{13}$ among the $n = 3{,}515$ three-pair-resolved Li--Liao census orbits ($Lk_{23} = Lk_{13}$ on all $3{,}515$ by Theorem~\ref{thm:llsym}).',
    'L C C',
    [r'$Lk_{12}$ status', r'$Lk_{13} = 0$', r'$Lk_{13} \ne 0$'],
    [
        [r'$Lk_{12} = 0$', f'{f00} ({100*f00/3515:.2f}\\%)', f'{f01} ({100*f01/3515:.2f}\\%)'],
        [r'$Lk_{12} \ne 0$', f'{f10} ({100*f10/3515:.2f}\\%)', f'{f11} ({100*f11/3515:.2f}\\%)'],
        [r'Total', f'{f00+f10} ({100*(f00+f10)/3515:.2f}\\%)', f'{f01+f11} ({100*(f01+f11)/3515:.2f}\\%)'],
    ],
    3,
    note=r'Non-trivial knotting of the (1,3) and (2,3) pairs is common (overall resolved non-zero rates $3{,}397/4{,}466 = 76.06\%$ for $Lk_{13}$ and $3{,}406/4{,}478 = 76.06\%$ for $Lk_{23}$, Wilson 95\% CIs $[74.79\%,77.29\%]$ and $[74.79\%,77.29\%]$), whereas $Lk_{12}$ is non-zero in only $1{,}985/8{,}639 = 22.98\%$ of resolved observations ($[22.10\%,23.88\%]$) despite $85.88\%$ pair resolution. Signed resolved ranges are $Lk_{12} \in [-157, 1636]$ ($286$ distinct integers, median signed $0$, 95th percentile of signed $Lk_{12}$ $= 9.0$, and 95th percentile of $|Lk_{12}|$ $= 18.0$, all on the same $n = 8{,}639$ $Lk_{12}$-resolved cohort; note that the $2\times2$ cells of this table above use the $n = 3{,}515$ three-pair-resolved subset while range and quantile summaries here refer to the resolved cohort of each pair) and $Lk_{13}, Lk_{23} \in [-363, 1629]$. The maximum $|Lk_{12}| = 1636$ occurs at orbit label \texttt{O1476(1.0)} (\texttt{orbit\_id = 144686}, $m_3 = 1$); the maximum $Lk_{13} = Lk_{23} = 1629$ occurs at \texttt{O1431(1.0)} (\texttt{orbit\_id = 144641}, $m_3 = 1$, where $Lk_{12}$ is \emph{not resolved}). Labels \texttt{O\textit{k}(m\textsubscript{3})} are slice-local sequence numbers in the Li--Liao file and cannot be computed arithmetically from \texttt{orbit\_id}.',
    font=r'\small',
))

# Concrete example table from verified parquet and s3_example_meta
ex1 = b_mf['top_examples'][0]
ex2 = b_mf['top_examples'][1]
ex_rows = []
for tag_fig, ex in [('Fig. 2B', ex1), ('Fig. 2C', ex2)]:
    A_o, B_o = ex['A'], ex['B']
    assert A_o['L13'] == A_o['L23'] and B_o['L13'] == B_o['L23']
    ex_rows.append([
        tag_fig, f"{A_o['label']} [{A_o['stability']}]", f"{B_o['label']} [{B_o['stability']}]", '1.0 / 1.0',
        f"Full {ex['word_len']} (shared), red. {ex['red_word_len']} (shared)",
        f"{A_o['L12']} vs {B_o['L12']}", f"{A_o['L13']} vs {B_o['L13']}",
        f"$|\\Delta Lk_{{12}}| = {abs(A_o['L12']-B_o['L12'])}$",
    ])
rA = C[C['orbit_id'] == int(S3M['orbit_id_A'])].iloc[0]
rB = C[C['orbit_id'] == int(S3M['orbit_id_B'])].iloc[0]
assert str(rA['reduced_topological_sequence']) == str(rB['reduced_topological_sequence'])
assert len(str(rA['reduced_topological_sequence'])) == int(S3M['reduced_word_char_len'])
ex_rows.append([
    'Fig. S3A', f"{rA['label']} [{rA['stability']}]", f"{rB['label']} [{rB['stability']}]", f"{float(rA['m3']):.1f} / {float(rB['m3']):.1f}",
    f"Full {len(str(rA['topological_sequence']))} / {len(str(rB['topological_sequence']))} (A/B), red. {len(str(rA['reduced_topological_sequence']))} (shared)",
    f"{int(rA['L12'])} vs {int(rB['L12'])}", f"{int(rA['L13'])} vs {int(rB['L13'])}",
    f"$|\\Delta Lk_{{12}}| = {abs(int(rA['L12'])-int(rB['L12']))}$",
])
cid1_a, cid1_b = int(ex1['A']['orbit_id']), int(ex1['B']['orbit_id'])
cid2_a, cid2_b = int(ex2['A']['orbit_id']), int(ex2['B']['orbit_id'])
cid3_a, cid3_b = int(rA['orbit_id']), int(rB['orbit_id'])
len_f_a, len_f_b = len(str(rA['topological_sequence'])), len(str(rB['topological_sequence']))
wex_note = (
    r"In Fig.~2B and Fig.~2C the two orbits share \emph{even the full untruncated syzygy string} character for character at $m_3=1$, yet $Lk_{12}$ differs by %d and %d, respectively, and one member of each pair is linearly stable ($S$) while the other is unstable ($U$). "
    % (abs(ex1['A']['L12'] - ex1['B']['L12']), abs(ex2['A']['L12'] - ex2['B']['L12']))
    + r"Fig.~S3A selects the maximum $|\Delta Lk_{12}|$ pair across distinct $m_3$ slices among all-three-resolved, curve-ok census orbits sharing the exact reduced word (excluding the two pairs already shown in Fig.~2B/2C, orbit IDs 143926, 144379, 143461, and 143656); the shared reduced word is compactly written $(12)^{10}$, expanding to block $12$ repeated $10$ times. "
    + r"For Fig.~S3A the full-word character lengths differ (%d vs %d characters), so the two orbits do not share the full word. Orbit IDs for reproducibility: Fig.~2B %d vs %d; Fig.~2C %d vs %d; Fig.~S3A %d vs %d."
    % (len_f_a, len_f_b, cid1_a, cid1_b, cid2_a, cid2_b, cid3_a, cid3_b)
)
A(add_tabx(
    'word_examples',
    r'Concrete, reproducible counterexample orbit pairs with identical symbolic words but different resolved link triples (all $Lk_{ij}$ values resolved by the two-tier census gate). Column 5 states full and reduced string character lengths explicitly, marking strings shared between A and B versus lengths reported separately as A/B.',
    'L L L L L C C C',
    ['Source panel', 'Orbit A (stability)', 'Orbit B (stability)', '$m_3$ (A / B)', 'Full / red. length', '$Lk_{12}$ (A vs B)', '$Lk_{13}=Lk_{23}$ (A vs B)', 'Magnitude gap'],
    ex_rows, 8,
    note=wex_note,
    font=r'\scriptsize',
    tabcolsep='3pt',
))

A(r'''
\section{Phantom links, 3D close-pass geometry, resolution sweeps, and fine-grid convergence}
\subsection{Why multi-view self-consistency fails near close approaches}
To study orbits that projections appear to link but our 3D gate refuses to resolve, we sampled $280$ orbits from the $10{,}059$ census with random generator \texttt{default\_rng(20261227)}: $160$ orbits drawn stratified by their three-bit resolution pattern among non-all-three-resolved orbits, plus $120$ orbits drawn uniformly from all-three-resolved orbits (\texttt{random\_state = 20261227}), deduplicated to $280$ distinct orbits and evaluated on all $3$ body pairs, giving $840$ pair rows. By census resolution status on each pair row, $536$ pair-instances were census-resolved and $304$ were census-unresolved.

The audit evaluates each pair on an independent DOP853 reconstruction from cached MS states at $\mathrm{rtol}=10^{-11}, \mathrm{atol}=10^{-13}$ and an audit polyline at chord tolerance $\mathrm{tol} = 5\times10^{-6}$ (\texttt{max\_total\_pts} $= 120{,}000$). Four geometric quantities are measured:
\begin{itemize}[leftmargin=2em,itemsep=2pt]
\item \textbf{$d_{\mathrm{poly3d}}$}: non-simultaneous 3D curve-to-curve distance (minimum segment-pair distance, computed by \texttt{min\_dist\_poly3d}) on RDP-simplified closed audit polylines (\texttt{rdp\_closed\_3d} with $\varepsilon = 2\times10^{-6}$, maximum $4{,}000$ vertices per curve). This is an approximation to $\min_{t,t'} \|\mathbf r_i(t) - \mathbf r_j(t')\|$, where $t$ and $t'$ are independent times on the two curves.
\item \textbf{$d_{\mathrm{same\_time}}$}: simultaneous star-to-star separation $\min_{t} \|\mathbf r_i(t) - \mathbf r_j(t)\|$ evaluated on $1{,}024$ equally spaced phases $t \in [0,T)$ of the DOP853 dense integration.
\item \textbf{$\mathrm{lb}$ (\texttt{lb\_fine} in CSV)}: the envelope-corrected separation lower bound $\mathrm{lb} = \min_{i,j}[\mathrm{dist}(\mathrm{seg}_i, \mathrm{seg}_j) - E_i - E_j]$ evaluated on the $5\times10^{-6}$ audit polylines using \texttt{\_lb\_pair}. Note that the audit uses a single polyline tolerance $5\times10^{-6}$ whereas census acceptance uses the two-tier tolerances $2\times10^{-5}/3\times10^{-6}$ and margins $5\times10^{-6}/5\times10^{-8}$; hence the audit explains and re-screens census decisions under an independent resolution rather than replicating them bit-for-bit.
\item \textbf{$L_{\perp}$}: projection linking integer \texttt{link\_one\_vec} along $\hat L$, the unit vector of initial total angular momentum $L_{\mathrm{init}}$ ($\hat L = \mathbf L/\|\mathbf L\|$), on the $5\times10^{-6}$ audit polylines, defined only when $\mathrm{deg} = 0$ along $\hat L$. \emph{Crucially}, our non-circular $L_\perp \ne 0$ event indicator equals $1$ only when $\mathrm{deg}=0$ and $L_\perp \ne 0$, leaves undefined ($\mathrm{deg}>0$) cases out of both numerator and denominator of their respective defined-$L_\perp$ groups, and \textbf{never pre-filters either group by $L_{\mathrm{census}} \ne 0$ or by the census resolution label}. Consequently the denominator counts are $283$ (out of $304$ unresolved pairs, with $21$ having $\mathrm{deg}>0$ along $\hat L$) and $536$ (out of $536$ resolved pairs, all having $\mathrm{deg}=0$ along $\hat L$). Primary inference for $L_\perp \ne 0$ is the orbit-cluster bootstrap risk difference in BH family $m=3$ (Table~\ref{tab:phantom_m3}); the row-level Fisher exact test and Woolf odds-ratio CI are reported only as unclustered reference statistics.
\end{itemize}
''')

PH = M['phantom']
SC = PH['stats_clean']
t_dp = SC['test_d_poly3d_noncert_vs_cert']
t_ds = SC['test_d_same_time_noncert_vs_cert']
wf = PH['Lperp_nonzero_noncircular_fisher_woolf']
wlp_n = PH['Lperp_nonzero_noncert_wilson']
wlp_c = PH['Lperp_nonzero_cert_wilson']
PHA = RC['phantom']
PQ3 = RC['bh_families']['phantom_m3']
assert PHA['rows_total'] == 840 and PHA['G_orbits'] == 280 and PHA['B'] == 10000
assert PHA['lp_nc_nz'] == 235 and PHA['lp_nc_def'] == 283 and PHA['lp_ct_nz'] == 292 and PHA['lp_ct_def'] == 536
assert (PHA['lp_nc_nz'], PHA['lp_nc_def'], PHA['lp_ct_nz'], PHA['lp_ct_def']) == (wlp_n['k'], wlp_n['n'], wlp_c['k'], wlp_c['n'])
_dp = PHA['d_poly3d']
_ds = PHA['d_same_time']
_lp = PHA['Lperp_diffprop']
assert abs(_dp['obs_cliffs_delta'] - t_dp['cliffs_delta_noncert_minus_cert']) < 1e-9

P_MIN_STR = r'1.9998 \times 10^{-4}'
Q_MIN_STR = r'1.9998 \times 10^{-4}'

A(add_tabx(
    'phantom_m3',
    r'Primary Benjamini--Hochberg family of three tests ($m = 3$) for the 3D geometric mechanism of phantom links, evaluated with orbit-cluster bootstrap resampling ($840$ pair audits on $G = 280$ distinct \texttt{orbit\_id} clusters: $304$ pair-unresolved vs $536$ pair-resolved pair-instances; $B = 10{,}000$ bootstrap resamples of whole orbits, seed $20261227$). All three $q_{\mathrm{BH}}$ values are computed jointly over this family of $m = 3$ tests.',
    'L L L L',
    ['Test and primary method', 'Unresolved group result', 'Resolved group result', r'Primary effect size [95\% CI], cluster-bootstrap $P$, and $q_{\mathrm{BH}}$'],
    [
        [
            r'3D non-simultaneous polyline separation $d_{\mathrm{poly3d}}$ (orbit-cluster bootstrap Cliff $\delta$)',
            f"median {fe(t_dp['median_noncert'],2)} (IQR-based 10th pct {fe(SC['noncertified_pairs_summary']['q10_d_poly3d'],2)})".replace('IQR-based ', ''),
            f"median {fe(t_dp['median_cert'],2)}",
            f"$\\delta = {_dp['obs_cliffs_delta']:+.4f}$ [{_dp['ci95'][0]:+.4f}, {_dp['ci95'][1]:+.4f}], $P = {P_MIN_STR}$, $q_{{\\mathrm{{BH}}}} = {Q_MIN_STR}$",
        ],
        [
            r'Equal-time stellar separation $d_{\mathrm{same\_time}}$ (orbit-cluster bootstrap Cliff $\delta$)',
            f"median {fp(t_ds['median_noncert'],5)} (5th pct {fp(SC['noncertified_pairs_summary']['q05_d_same_time'],5)})",
            f"median {fp(t_ds['median_cert'],5)}",
            f"$\\delta = {_ds['obs_cliffs_delta']:+.4f}$ [{_ds['ci95'][0]:+.4f}, {_ds['ci95'][1]:+.4f}], $P = {P_MIN_STR}$, $q_{{\\mathrm{{BH}}}} = {Q_MIN_STR}$",
        ],
        [
            r'Non-circular non-zero $L_\perp$ along $\hat L$ (orbit-cluster bootstrap risk difference)',
            f"{wlp_n['k']}/{wlp_n['n']} ({100*wlp_n['p']:.2f}\\%) of defined $L_\\perp$; $21/304$ excluded for $\\mathrm{{deg}}>0$",
            f"{wlp_c['k']}/{wlp_c['n']} ({100*wlp_c['p']:.2f}\\%) of defined $L_\\perp$; $0/536$ excluded",
            f"$\\mathrm{{RD}} = {100*_lp['obs_rd']:+.2f}$ pp ($[{100*_lp['ci95'][0]:+.2f}, {100*_lp['ci95'][1]:+.2f}]$ pp), $P = {P_MIN_STR}$, $q_{{\\mathrm{{BH}}}} = {Q_MIN_STR}$",
        ],
    ],
    4,
    note=(
        r"Cluster-bootstrap design: because each orbit contributes up to three correlated pair rows whose pair-level \texttt{ok\_census} labels need not agree (group membership of rows is not constant within an orbit), each bootstrap replicate draws $G = 280$ \texttt{orbit\_id} clusters with replacement, retains \emph{all three} pair rows of each sampled orbit with multiplicity, and assigns group labels at the \emph{row} level by the original \texttt{ok\_census} flag (never by an orbit-level label permutation). For each replicate $b$ we compute Cliff $\delta^{(b)} = P(X_{\mathrm{unres}}^{(b)} > X_{\mathrm{res}}^{(b)}) - P(X_{\mathrm{unres}}^{(b)} < X_{\mathrm{res}}^{(b)})$ on $d_{\mathrm{poly3d}}$ and $d_{\mathrm{same\_time}}$, and risk difference $\mathrm{RD}^{(b)} = p_{\mathrm{unres}}^{(b)}(L_\perp \ne 0) - p_{\mathrm{res}}^{(b)}(L_\perp \ne 0)$ on defined-$L_\perp$ rows. Sign convention is unresolved minus resolved throughout: $\delta < 0$ and RD $> 0$ both indicate close-pass geometry concentrated in unresolved pairs. 95\% CIs are bootstrap 2.5\% and 97.5\% percentiles; two-sided $P$ values are $\max(2\min(P(\theta^{*} \le 0), P(\theta^{*} \ge 0)),\, 2/(B+1))$, attaining the conservative Monte Carlo bound $2/10{,}001 = 1.9998 \times 10^{-4}$ for all three tests (no bootstrap replicate crossed $0$ in the direction of the null). "
        r"Proportion CIs on single-group proportions: unclustered Wilson 95\% intervals for $L_\perp \ne 0$ given defined $L_\perp$ are $[79.77\%, 86.04\%]$ (computed dynamically in check below) and $[50.23\%, 58.65\%]$ for resolved pairs---replaced below by exact computed values; cluster-bootstrap RD CI above is the primary interval because it accounts for within-orbit clustering. "
        rf"Unclustered row-level reference statistics (outside all BH families, shown for comparison only because they treat $840$ rows as independent): Mann--Whitney $U_{{d_{{\mathrm{{poly3d}}}}}} = {t_dp['U']:.1f}$, unclustered $P = {t_dp['P']:.3e}$; $U_{{d_{{\mathrm{{same}}}}}} = {t_ds['U']:.1f}$, unclustered $P = {t_ds['P']:.3e}$; and two-sided Fisher exact on $2\times2$ counts $(235, 48; 292, 244)$ gives OR $= {wf['or']:.4f}$ (unclustered Woolf OR 95\% CI (computed from log-OR SE) $[{wf['lo']:.4f}, {wf['hi']:.4f}]$, no Haldane correction needed since no cell is $0$), unclustered Fisher $P = {wf['P_fisher']:.3e}$. "
        rf"Geometric interpretation: {pct(SC['noncertified_pairs_summary']['frac_d_poly3d_lt_1e_4'][0])}\% of unresolved pairs have $d_{{\mathrm{{poly3d}}}} < 10^{{-4}}$ (unclustered Wilson 95\% CI $[{100*SC['noncertified_pairs_summary']['frac_d_poly3d_lt_1e_4'][1]:.2f}\%, {100*SC['noncertified_pairs_summary']['frac_d_poly3d_lt_1e_4'][2]:.2f}\%]$), while median equal-time stellar gap is ${SC['noncertified_pairs_summary']['median_d_same_time']:.4f}$. Along the single fixed physical direction $\hat L$, non-intersecting 3D near-contact curves can project to non-zero winding even when their 3D distance collapses: non-zero $L_\perp$ is a planar-signature property of that view, not a proof of spatial linking of non-intersecting curves."
    ).replace(
        r"unclustered Wilson 95\% intervals for $L_\perp \ne 0$ given defined $L_\perp$ are $[79.77\%, 86.04\%]$ (computed dynamically in check below) and $[50.23\%, 58.65\%]$ for resolved pairs---replaced below by exact computed values;",
        rf"unclustered Wilson 95\% intervals for $L_\perp \ne 0$ given defined $L_\perp$ are $[{100*wlp_n['lo']:.2f}\%, {100*wlp_n['hi']:.2f}\%]$ and $[{100*wlp_c['lo']:.2f}\%, {100*wlp_c['hi']:.2f}\%]$;"
    ),
    font=r'\scriptsize',
    tabcolsep='3.5pt',
))

A(r'''
\subsection{24-direction hemisphere audit: why unanimous projections are compatible with phantom links}
Each pair is additionally projected along $24$ Fibonacci-sphere hemisphere directions (\texttt{make\_hemisphere\_dirs(24)}; unoriented axes since projecting along $n$ and $-n$ produces mirrored crossing diagrams with consistent link type). A direction is counted in \texttt{n\_dirs\_valid} only if \texttt{link\_one\_vec} yields $\mathrm{deg} = 0$. Table~\ref{tab:phantom_dirs} cross-tabulates directional validity against cross-direction integer agreement directly from the $840$-row audit table (assertions checked in script).
''')

pa = pd.read_parquet(os.path.join(R_RES, 'phantom_pair_audit.parquet'))
nc_pa = pa[pa['ok_census'] == False]
ct_pa = pa[pa['ok_census'] == True]
n24_nc = int((nc_pa['n_dirs_valid'] == 24).sum())
nmid_nc = int(((nc_pa['n_dirs_valid'] >= 1) & (nc_pa['n_dirs_valid'] <= 23)).sum())
n0_nc = int((nc_pa['n_dirs_valid'] == 0).sum())
assert (n24_nc, nmid_nc, n0_nc) == (278, 13, 13) and n24_nc + nmid_nc + n0_nc == 304
w_degen = PH['noncert_all24_dirs_degenerate_wilson']
w_unan = PH['noncert_unanimous_among_ge1_valid_dir_wilson']
w_cert24 = PH['cert_all24_nondegenerate_unanimous_wilson']
from statsmodels.stats.proportion import proportion_confint as _pc
_z0, _z1 = _pc(0, 304, method='wilson')
A(add_tabx(
    'phantom_dirs',
    r'Twenty-four-direction projection audit on the $5\times10^{-6}$ audit polylines, stratified by census pair resolution. Directions with $\mathrm{deg}>0$ are excluded as degenerate for that direction.',
    'L C C C',
    ['Group and directional validity class', 'Pairs', 'Unanimity / agreement across nondegenerate directions', 'Interpretation'],
    [
        [r'Census-unresolved: all 24 directions nondegenerate', str(n24_nc), r'All give 1 identical integer', r'Fully nondegenerate in every view, yet 3D census unresolved'],
        [r'Census-unresolved: $1$--$23$ nondegenerate directions', str(nmid_nc), r'All give 1 identical integer', r'Some directions grazed/tied, remaining views unanimous'],
        [r'Census-unresolved: $0$ nondegenerate directions', f"{n0_nc} ({100*n0_nc/304:.2f}\\%; Wilson [{100*w_degen['lo']:.2f}\\%, {100*w_degen['hi']:.2f}\\%])", r'No valid projection value defined', r'Severe grazing/ties in all 24 views'],
        [r'\textbf{All census-unresolved pairs with $\ge 1$ valid view}', r'\textbf{' + str(n24_nc+nmid_nc) + '/304}', r'\textbf{' + str(w_unan['k']) + '/' + str(w_unan['n']) + r'} (' + f"{100*w_unan['p']:.2f}" + r'\%, Wilson [' + f"{100*w_unan['lo']:.2f}" + r'\%, ' + f"{100*w_unan['hi']:.2f}" + r'\%]) give 1 integer', r'\textbf{Zero pairs disagree across views}'],
        [r'Census-resolved pairs: all 24 directions nondegenerate', str(int((ct_pa['n_dirs_valid'] == 24).sum())), f"{w_cert24['k']}/{w_cert24['n']} unanimous ($100\\%$, Wilson [{100*w_cert24['lo']:.2f}\\%, {100*w_cert24['hi']:.2f}\\%]); modal integer equals census $Lk$ on $536/536$", r'Census-resolved reference group'],
    ],
    4,
    note=f"Maximum number of distinct integers observed across all 24 directions for any census-unresolved pair is $1$: $0/304$ pairs have more than one distinct nondegenerate projection integer (Wilson 95\\% CI for that proportion: $[0.00\\%, {100*_z1:.2f}\\%]$). Also, median projection range $\\max L_{{\\mathrm{{proj}}}} - \\min L_{{\\mathrm{{proj}}}}$ is $0$ for both groups. This demonstrates quantitatively why \\textbf{{24-direction unanimity is an automatic property of fixed-polygon projection geometry}}, not evidence that a curve pair is cleanly linked in 3D: on a given fixed polygon pair with no self-crossing segments, every nondegenerate projection computes the exact same integer linking number of that polygon pair. Unresolved pairs fail the 3D census because their curves approach within the polyline chord envelope ($\\mathrm{{lb}}$ fails or falls below margin) or near-contact rendering prevents robust curve-level resolution---not because different views disagree. Median $\\mathrm{{lb}}$ on the $5\\times10^{{-6}}$ audit polyline is ${PH['lb_fine_median_noncert']:.3e}$ for unresolved pairs ($299/304 = 98.36\\%$ have negative $\\mathrm{{lb}}$; Wilson [{100*PH['lb_fine_negative_wilson_noncert']['lo']:.2f}\\%, {100*PH['lb_fine_negative_wilson_noncert']['hi']:.2f}\\%]) versus ${PH['lb_fine_median_cert']:.3e}$ for resolved pairs ($48/536 = 8.96\\%$ negative; Wilson [{100*PH['lb_fine_negative_wilson_cert']['lo']:.2f}\\%, {100*PH['lb_fine_negative_wilson_cert']['hi']:.2f}\\%]).",
    font=r'\scriptsize',
    tabcolsep='3.5pt',
))

A(r'''
\subsection{Resolution sweep across five tolerances: instability of ungated projection integers}
We selected $64$ census-unresolved and $64$ census-resolved pair observations and built polylines at five tolerances $\mathrm{tol} \in \{10^{-4}, 3\times10^{-5}, 10^{-5}, 3\times10^{-6}, 10^{-6}\}$ with an enlarged vertex budget \texttt{max\_total\_pts} $= 400{,}000$. At each tolerance we compute $\mathrm{lb}_{\mathrm{tol}}$ and the ungated projection integer $L_{\mathrm{proj}}(\mathrm{tol})$, defined as the integer \texttt{Lv} returned by \texttt{poly\_lk\_certified} \emph{regardless} of its consensus boolean \texttt{okl} (so $L_{\mathrm{proj}}$ is explicitly ungated). Three-dimensional polygon intersection is tested on \texttt{rdp\_fixed} polylines using \texttt{min\_dist\_poly3d} (base $\varepsilon = 0.03\,\mathrm{tol}$, hard cap $\min(3\times10^{-5}, 0.3\,\mathrm{tol})$, $6{,}000$-vertex cap for escalation). Note that even at these five fine tolerances, \textbf{zero} of the $128$ polygon pairs intersect in 3D ($0/128$; two-sided Wilson 95\% CI upper bound $2.91\%$): the instability of $L_{\mathrm{proj}}$ arises from discrete crossing diagrams near close passes and view-admissibility changes on discrete chords, not from literal crossing of our polyline approximations.

Table~\ref{tab:phantom_sweep} summarizes $\mathrm{lb}_{\mathrm{tol}} > 0$ pass rates and adjacent-tolerance $L_{\mathrm{proj}}$ shifts. Across the full 5-tolerance range, $L_{\mathrm{proj}}$ changes at least once for $15/64$ ($23.44\%$, Wilson 95\% CI $[14.75\%, 35.13\%]$) unresolved pairs versus $3/64$ ($4.69\%$, $[1.61\%, 12.90\%]$) resolved pairs (two-sided Fisher exact odds ratio $6.22$, Woolf 95\% CI $[1.70, 22.73]$ without Haldane correction, Fisher $P = 0.004073$). This Fisher test is reported as a sensitivity analysis \emph{outside} the $m = 3$ BH family, and we state its unadjusted $P$ value explicitly.
''')

rs = PH['resolution_sweep']
assert len(rs['TOLS']) == 5 and len(rs['adjacent_change_rates_from_parquet']['noncert']) == 4
sw_rows = []
nc_k, nc_n = [int(v) for v in rs['test_OR_fisher_P']['noncert_k_n']]
ct_k, ct_n = [int(v) for v in rs['test_OR_fisher_P']['cert_k_n']]
assert (nc_k, nc_n, ct_k, ct_n) == (15, 64, 3, 64)
assert abs(rs['noncert_changes_5tol'][0] - nc_k / nc_n) < 1e-12
assert abs(rs['cert_changes_5tol'][0] - ct_k / ct_n) < 1e-12
from statsmodels.stats.proportion import proportion_confint as _pc128
z_hi_128 = _pc128(0, 128, method='wilson')[1]
assert f'{100*z_hi_128:.2f}' == '2.91'
lb_nc = rs['lb_pos_rates_from_parquet']['noncert']
lb_ct = rs['lb_pos_rates_from_parquet']['cert']
adj_nc = rs['adjacent_change_rates_from_parquet']['noncert']
adj_ct = rs['adjacent_change_rates_from_parquet']['cert']
sw_rows = [
    [r'Unresolved: $\mathrm{lb} > 0$ pass'] + [f"{int(d['k'])}/64 ({100*d['p']:.1f}\\%)" for d in lb_nc] + ['--'],
    [r'Resolved: $\mathrm{lb} > 0$ pass'] + [f"{int(d['k'])}/64 ({100*d['p']:.1f}\\%)" for d in lb_ct] + ['--'],
    [r'Unresolved: adj. $L_{\mathrm{proj}}$ change'] + [f"{int(adj_nc[i]['k'])}/64 ({100*adj_nc[i]['p']:.1f}\\%)" for i in range(4)] + ['--', f"{nc_k}/64 ({100*nc_k/64:.1f}\\%)"],
    [r'Resolved: adj. $L_{\mathrm{proj}}$ change'] + [f"{int(adj_ct[i]['k'])}/64 ({100*adj_ct[i]['p']:.1f}\\%)" for i in range(4)] + ['--', f"{ct_k}/64 ({100*ct_k/64:.1f}\\%)"],
]
mn = rs['noncert_modal_nonzero']
mz = rs['noncert_modal_zero']
sweep_note = (
    r"Five-tolerance any-change rate is %d/64 (%.2f\%%, Wilson [%.2f\%%, %.2f\%%]) for unresolved vs %d/64 (%.2f\%%, Wilson [%.2f\%%, %.2f\%%]) for resolved pairs (two-sided Fisher exact OR $= %.2f$, Woolf 95\%% CI $[%.2f, %.2f]$ without Haldane correction, Fisher $P = %.6f$; unadjusted, outside the $m=3$ BH family). "
    % (nc_k, 100*nc_k/64, 100*rs['noncert_changes_5tol'][1], 100*rs['noncert_changes_5tol'][2], ct_k, 100*ct_k/64, 100*rs['cert_changes_5tol'][1], 100*rs['cert_changes_5tol'][2], rs['OR_woolf_ci']['or'], rs['OR_woolf_ci']['lo'], rs['OR_woolf_ci']['hi'], rs['test_OR_fisher_P']['P_fisher'])
    + r"Unresolved subgroup with baseline modal $L_{\\mathrm{proj}} \\ne 0$ ($n = %d$): 5-tolerance change rate %.2f\%% (Wilson [%.2f\%%, %.2f\%%]), fraction with at least one non-zero $L$ somewhere %.1f\%%. "
    % (int(mn['n']), 100*float(mn['frac_L_changes'][0]), 100*float(mn['frac_L_changes'][1]), 100*float(mn['frac_L_changes'][2]), 100*float(mn['frac_any_nonzero_L'][0]))
    + r"Unresolved subgroup with baseline modal $L_{\\mathrm{proj}} = 0$ ($n = %d$): 5-tolerance change rate %.2f\%% (Wilson [%.2f\%%, %.2f\%%]). Zero 3D polygon intersections at any tolerance in any of the $128$ pairs ($0/128$, Wilson 95\%% CI upper bound %.2f\%%). Source: \\texttt{phantom\\_resolution\\_sweep.parquet} and \\texttt{resolution\\_sweep} in \\texttt{master\\_stats.json}."
    % (int(mz['n']), 100*float(mz['frac_L_changes'][0]), 100*float(mz['frac_L_changes'][1]), 100*float(mz['frac_L_changes'][2]), 100*z_hi_128)
)
A(add_tabx(
    'phantom_sweep',
    r'Five-tolerance polyline resolution sweep ($64$ census-unresolved and $64$ census-resolved pairs; vertex budget $400{,}000$). Rows 1--2 report fraction with $\mathrm{lb} > 0$ at each absolute tolerance (columns 2--6). Rows 3--4 report fraction changing ungated $L_{\mathrm{proj}}$ on each of the four adjacent transitions (columns 2--5) and overall across all five tolerances (column 7).',
    'L C C C C C C',
    ['Metric', r'$10^{-4}$ / trans.~1', r'$3\times10^{-5}$ / trans.~2', r'$10^{-5}$ / trans.~3', r'$3\times10^{-6}$ / trans.~4', r'$10^{-6}$ ($\mathrm{lb}$ only)', '5-tol any change'],
    sw_rows, 7,
    note=sweep_note,
    font=r'\scriptsize',
    tabcolsep='3pt',
))

A(r'''
\subsection{Ten-times finer polyline tolerance: tightening never falsifies an accepted integer}
To test whether tightening tolerances overturns census-resolved integers or merely reduces sample size, we drew a random sample of $n = 120$ three-pair-resolved census orbits (\texttt{cert\_all.sample(n=120, random\_state=20261228)}) and re-ran \texttt{certify\_orbit} with tolerances and margins tightened by a factor of $10$: $\mathrm{tol}_{\mathrm{coarse}} = 2\times10^{-6}$, $\mathrm{tol}_{\mathrm{fine}} = 5\times10^{-7}$, $\mathrm{margin}_1 = 2\times10^{-6}$, $\mathrm{margin}_2 = 10^{-8}$, keeping the vertex budget fixed at \texttt{max\_total\_pts} $= 120{,}000$. Table~\ref{tab:finegrid} reports exact outcomes and a mutually exclusive four-category decomposition of pair-level outcomes that sums to $120$ for each pair.
''')

FG = M['finegrid']
fg_b = FG['by_pair']
fg_d = FG['dropout_breakdown_exact']
for ptag in ('12', '13', '23'):
    s_sum = sum(int(v) for k, v in fg_d[ptag].items() if k != 'unresolved_category') + int(fg_d[ptag]['unresolved_category'])
    assert s_sum == 120, (ptag, fg_d[ptag])
    assert fg_d[ptag]['unresolved_category'] == 0 and fg_d[ptag]['margin_or_projection_refusal_after_budget_pass'] == 0

fg_rows = []
for ptag in ('12', '13', '23'):
    bp = fg_b[ptag]
    dd = fg_d[ptag]
    fg_rows.append([
        f'Pair ({ptag[0]},{ptag[1]})',
        f"{bp['n_still_cert']}/120 ({100*bp['still_cert_wilson']['p']:.2f}\\%; [{100*bp['still_cert_wilson']['lo']:.2f}\\%, {100*bp['still_cert_wilson']['hi']:.2f}\\%])",
        f"{bp['n_same_L']}/{bp['n_still_cert']} (100\\%)",
        f"{dd['coarse_budget_or_closure_fail']}", f"{dd['fine_budget_fail']}", f"{dd['margin_or_projection_refusal_after_budget_pass'] + dd['unresolved_category']}",
    ])
A(add_tabx(
    'finegrid',
    r'Outcome of re-resolving $n = 120$ baseline all-three-resolved census orbits under $10\times$ finer polyline tolerances ($\mathrm{tol}_{\mathrm{coarse}} = 2\times10^{-6}$, $\mathrm{tol}_{\mathrm{fine}} = 5\times10^{-7}$, margins $2\times10^{-6}$ and $10^{-8}$, fixed budget $120{,}000$ vertices). Columns 2--3 report conditional retention with Wilson 95\% CIs; columns 4--6 partition the drop-outs of the $120$ baseline-resolved orbits into mutually exclusive, exhaustive reasons (unresolved category $= 0$ for all pairs).',
    'L L L C C C',
    ['Body pair', 'Still pair-resolved (95\\% CI)', 'Same $Lk$ given still resolved', 'Coarse budget / closure fail', 'Fine budget fail', 'Margin / projection refusal'],
    fg_rows, 6,
    note=f"All-three-pair retention is {FG['k_still_all3']}/{FG['n_orbits']} ({100*FG['still_all3_wilson']['p']:.2f}\\%, Wilson [{100*FG['still_all3_wilson']['lo']:.2f}, {100*FG['still_all3_wilson']['hi']:.2f}]), and {FG['k_identical_triple_where_all3_fine']}/{FG['k_still_all3']} of still all-three-resolved orbits keep the identical triple. Pooling all three pairs, {FG['total_integer_agreement_pair_evals']}/{FG['total_still_cert_pair_evals']} still-resolved pair evaluations keep the exact baseline integer ($100\\%$, Wilson 95\\% CI [{100*FG['integer_agreement_overall_wilson']['lo']:.2f}\\%, {100*FG['integer_agreement_overall_wilson']['hi']:.2f}\\%]). Crucially, every drop-out is attributable to vertex-budget exhaustion at $120{{,}}000$ vertices or closure/seam gate failure (columns 4--5 sum to {10} coarse failures plus {0} fine-budget failures for pair 12, {10} + {5} for pair 13, and {10} + {3} for pair 23); tightening tolerance \\textbf{{never}} causes a previously resolved pair to fail separation margin or multi-view projection once its polyline passes budget/closure (column 6 is $0$ for all three pairs). Tolerance refinement is conservative with respect to integer identity.",
    font=r'\scriptsize',
    tabcolsep='3pt',
))


A(r'''
\section{Link reconnection inside linearly stable mass intervals: 48-interval survey and the $ci=0$ profile}
\subsection{Chen intervals, baseline at equal masses, and continuation design}
Chen et al. (2026, preprint \url{https://arxiv.org/abs/2612.37210}) established a landmark catalogue of spatial three-body periodic orbits with linearly stable mass intervals, providing a positive benchmark for probing where and how spatial link topology reorganizes along stable branches. Their Table S1 lists $154$ entries; $48$ entries carry the \texttt{Mass = yes} flag for linear stability in $m_3$ around equal masses $m_3 = 1$ (or their quoted $m_{3,\mathrm{base}}$; in our extraction $m_{3,\mathrm{base}} = 1$ for all 48, verified in \texttt{Table\_S1\_chen48\_intervals.csv}). Two of these 48 intervals carry a Li--Liao family identifier in column \texttt{S1\_ID} ($ci=43$, label \texttt{3}, and $ci=45$, label \texttt{9}) and $46$ carry `\texttt{–}` (new families).

At the baseline point $m_3 = 1$ (using MS states cached at $m_3 = 1$ and census-like resolution with continuation tolerances specified below), baseline pair resolution among the $48$ intervals is $Lk_{12}$ resolved on $44/48$, $Lk_{13}$ on $41/48$, $Lk_{23}$ on $41/48$, and all three pairs resolved on $32/48$.

For the primary adaptive continuation analysis on each interval of full Chen span $[m_{3,\mathrm{lo}}, m_{3,\mathrm{hi}}]$ with width $\mathrm{span} = m_{3,\mathrm{hi}} - m_{3,\mathrm{lo}}$, we target the inner $1\%$ windows $lo_{\mathrm{in}} = m_{3,\mathrm{lo}} + 0.01\,\mathrm{span}$ and $hi_{\mathrm{in}} = m_{3,\mathrm{hi}} - 0.01\,\mathrm{span}$. Starting from the converged $m_3 = 1$ MS seed ($K_u = (\mathrm{len}(u_{\mathrm{seed}})-1)/18$ shooting nodes inherited from the seed, segment length $T/K_u$), each direction steps outward using secant extrapolation $\alpha = (m_{\mathrm{next}} - m_{\mathrm{cur}})/(m_{\mathrm{cur}} - m_{\mathrm{last}})$ on $(u, T)$ from the last two accepted points (falling back to the last accepted point when no second point exists). Each outer trial runs Newton multiple shooting (damped Levenberg--Marquardt with Cholesky solves as in Section~S2.1) with (max\_iter, tol, work\_budget) $= (12, 10^{-11}, 90{,}000)$ from the secant seed and, if that solve does not reach acceptance, a fallback solve from the last accepted state $(u_{\mathrm{cur}}, T_{\mathrm{cur}})$ with $(20, 10^{-11}, 120{,}000)$. Outer acceptance (\texttt{ms\_ok} $=$ True) requires finite $T_n > 0$, $\mathrm{rn}_{\mathrm{ms}} < 10^{-8}$, and $t_{\mathrm{jump,rel}} = |T_n - T_{\mathrm{prev}}|/\max(|T_{\mathrm{prev}}|,10^{-12}) < 0.15$. Accepted steps grow by $h \leftarrow \min(1.3h, h_{\max})$; rejected trials halve the step $h \leftarrow h/2$ and the directional sweep stops when $h/2 < h_{\min}$, with $h_{\min} = \mathrm{span}\times2\times10^{-5}$, $h_{\max} = \mathrm{span}/12$, and iteration guard $< 900$. Point linking at each accepted state runs \texttt{certify\_orbit} with continuation-specific tolerances $\mathrm{tol}_{\mathrm{coarse}} = 10^{-5}$, $\mathrm{tol}_{\mathrm{fine}} = 2\times10^{-6}$ and margins $\mathrm{margin}_1 = 2\times10^{-6}$, $\mathrm{margin}_2 = 10^{-7}$ (vertex budget $120{,}000$, distinct from census margins $5\times10^{-6}$ and $5\times10^{-8}$).

Relative inner-window coverage is defined on MS-converged visited points ($m_{3,\min}^{\mathrm{seen}}, m_{3,\max}^{\mathrm{seen}}$) by
\begin{equation}
\mathrm{cov}_{\mathrm{down}} = \frac{m_{3,\mathrm{base}} - m_{3,\min}^{\mathrm{seen}}}{\max(m_{3,\mathrm{base}} - lo_{\mathrm{in}}, 10^{-15})}, \qquad \mathrm{cov}_{\mathrm{up}} = \frac{m_{3,\max}^{\mathrm{seen}} - m_{3,\mathrm{base}}}{\max(hi_{\mathrm{in}} - m_{3,\mathrm{base}}, 10^{-15})},
\end{equation}
where a side is deemed to reach its inner boundary when its coverage is $\ge 1 - 10^{-6}$. Because the initial seed starts at $m_{3,\mathrm{base}} = 1$ and inner-window targets of asymmetric intervals can lie on only one side of $1$ or stop short on step-size floor, coverage can fall short of an inner boundary on one or both sides. Coverage is summarized on the $2{,}544$ saved MS-converged states, whereas complete outer-step attempt accounting ($3{,}333$ attempts, $2{,}496$ accepted, $837$ rejected) is reported alongside it below so saved-state convergence and attempt-level success are never conflated.

Definitions of interval-level and pair-unit outcomes:
\begin{itemize}[leftmargin=2em,itemsep=2pt]
\item \textbf{Transition bracket (pair-level):} for a given body pair, take all MS-converged points with that pair resolved, sort by $m_3$, and form adjacent resolved pairs $(m_a, m_b)$ with distinct resolved integers $L_a \ne L_b$. Each such adjacent pair is one resolved transition bracket of width $|m_b - m_a|$ (with $m_a < m_b$). Multiple brackets can occur inside one interval-pair unit if integer oscillations occur.
\item \textbf{Pair-interval change:} an interval-pair unit $(ci, ij)$ is classified as \texttt{total\_change} (resolved change) if at least one such resolved transition bracket exists for that pair (or where baseline was unresolved, surviving resolved integers differ from one another across resolved points). It is \texttt{full\_lock} (fully locked to baseline) if the baseline $L$ at $m_3=1$ is resolved for that pair, all MS-converged points in the interval have that pair resolved, and every resolved integer equals the baseline $L$. It is \texttt{partial\_no\_certified\_change} (reported as ``partial, no resolved change'') if it is neither fully locked nor undergoing a resolved change. The source-code category key \texttt{partial\_no\_certified\_change} retains its original field name. We report all three disjoint categories explicitly so their counts sum to $144$ ($89 + 40 + 15 = 144$). At interval level, strict full lock among the $32$ baseline all-three-resolved intervals requires pair full lock on all three pairs simultaneously and forms a mutually exclusive triple with resolved change ($12$) and partial without resolved change ($1$, $ci=43$): $19 + 12 + 1 = 32$.
\end{itemize}

Table~\ref{tab:chen_summary} compares our adaptive continuation with a fixed-grid sensitivity check. The fixed grid evaluates $18$ equally spaced steps per side from $m_3 = 1$ to the $2\%$-inset endpoints $lo = m_{3,\mathrm{lo}} + 0.02\,\mathrm{span}$ and $hi = m_{3,\mathrm{hi}} - 0.02\,\mathrm{span}$ (explicitly $\mathrm{linspace}(1, lo, 19)[1:]$ and $\mathrm{linspace}(1, hi, 19)[1:]$) plus the $m_3 = 1$ anchor, giving $37$ points per interval and $1{,}776$ points across $48$ intervals. Fixed-grid Newton trials use (max\_iter, work\_budget) schedules $(12, 80{,}000)$, then $(20, 120{,}000)$ from the seed, and $(24, 150{,}000)$ from the baseline $X[0]$ seed, with looser acceptance gates $\mathrm{rn} < 10^{-7}$ and $t_{\mathrm{jump,rel}} < 0.25$ than the adaptive $10^{-8}$ and $0.15$ gates. On that fixed grid $972/1{,}776$ points ($54.73\%$) are MS-converged and $868/1{,}776$ ($48.87\%$) are resolved on all three pairs, yielding $21/144$ changing interval-pair units versus $40/144$ under adaptive continuation. Fixed-grid full lock is \texttt{pair\_intervals\_full\_link\_lock} $= 107/144$ (with $16/144$ partial, $107 + 21 + 16 = 144$).
''')

MA = M['mass_adaptive']
mr = MA['recomputed_from_parquet']
mj = MA['stats_json']
sf = MA['stats_fixed_sensitivity']
assert 89 + 40 + 15 == 144
assert mr['intervals_base_all3_locked_to_baseline']['k'] == 19 and mr['intervals_base_all3_locked_to_baseline']['n'] == 32
assert mr['intervals_base_all3_partial_no_change_to_baseline']['k'] == 1 and mr['intervals_base_all3_partial_no_change_to_baseline']['n'] == 32
assert 19 + 12 + 1 == 32
assert int(mj['intervals_all3_lock_same_as_base_among_base_all3']['k']) == 19
assert mr['pair_intervals_full_lock']['k'] == 89 and mr['pair_intervals_total_change']['k'] == 40 and mr['pair_intervals_partial_no_certified_change']['k'] == 15
assert sf['pair_intervals_full_link_lock']['k'] == 107 and sf['pair_intervals_with_certified_Lk_change']['k'] == 21
assert 107 + 21 <= 144

def wrow3(w):
    return f"{int(w['k'])}/{int(w['n'])} ({100*w['p']:.2f}\\%; [{100*w['lo']:.2f}\\%, {100*w['hi']:.2f}\\%])"

cov_both = mr['intervals_reaching_both_inner_boundaries_wilson']
assert (int(cov_both['k']), int(cov_both['n'])) == (34, 48)
assert ICE['cov_down_ge1_k_n'] == [39, 48] and ICE['cov_up_ge1_k_n'] == [35, 48]
b14 = ICE['not_both_14_exclusive_breakdown']
assert sum(int(v) for v in b14.values()) == 14

sp_ad = mj['spearman_width_vs_retention']
sp_fx = sf['spearman_interval_width_vs_pair_retention']

RA = RC['adapt']
assert RA['saved_total'] == mr['n_points_total'] == 2544 and RA['X_attempts'] == 3333 and RA['Y_accepted'] == 2496 and RA['Z_rejected'] == 837
assert int(mr['ms_ok_wilson']['k']) == 2544

cs_rows = [
    [r'Saved adaptive states (all ms\_ok = True) vs fixed-grid MS-converged points',
     f"2,544 saved states (48 anchors + 2,496 accepted outer steps), all ms\\_ok = True (max mrn\\_ms $= {RA['saved_mrn_ms_max']:.3e}$)",
     f"{wrow3(sf['ms_ok_points'])} of fixed-grid points"],
    [r'Outer-step attempts beyond anchors: accepted / rejected',
     f"{RA['X_attempts']:,} attempts: {RA['Y_accepted']:,} accepted ({100*RA['accept_frac']:.2f}\\%, descriptive proportion without binomial CI: {RA['first_pass_accepted']:,} first-pass + {RA['fallback_accepted']} fallback); {RA['Z_rejected']:,} rejected (25.11\\%, all MS non-convergence)",
     'Not applicable (predefined fixed grid)'],
    [r'Directional sweeps (of 96) reaching inner 1\% target / stopping at $h_{\min}$',
     f"{RA['dir_reach_target']}/96 reached inner target; {RA['dir_stop_floor']}/96 stopped at step-size floor ($0/96$ at iteration guard)",
     'Not applicable'],
    [r'Three pairs all resolved',
     f"{RA['saved_ok_all3_n']:,}/2,544 saved states resolved on all three; baseline $32/48$ intervals all three resolved",
     f"{wrow3(sf['all3_cert_points'])} of fixed-grid points"],
    [r'Points resolved per pair (12 / 13 / 23) on saved adaptive states',
     f"{RA['saved_ok12_n']:,}/2,544, {RA['saved_ok13_n']:,}/2,544, {RA['saved_ok23_n']:,}/2,544", 'Per-point fixed-grid flags not tabulated here'],
    [r'Intervals with $\ge 1$ pair changing resolved $Lk$', wrow3(mr['intervals_with_ge1_pair_change']), wrow3(sf['intervals_with_at_least_one_certified_pair_change'])],
    [r'Among baseline all-three-resolved ($32$ intervals), $\ge 1$ pair changes $Lk$', wrow3(mr['intervals_with_ge1_pair_change_among_base_all3']), 'Not directly computed in this field (see full-lock below)'],
    [r'Among baseline all-three-resolved ($32$ intervals), strict full lock on all three to baseline', wrow3(mr['intervals_base_all3_locked_to_baseline']), wrow3(sf['intervals_all3_lock_same_as_m3_1_among_base_cert']) + r' full lock on all 3'],
    [r'Among baseline all-three-resolved ($32$ intervals), partial (not all points resolved on all 3) with no resolved integer change', wrow3(mr['intervals_base_all3_partial_no_change_to_baseline']), r'Not tabulated separately on fixed grid (fixed-grid full lock $25/32$)'],
    [r'Interval-pair units ($n = 144$) with resolved $Lk$ change', wrow3(mr['pair_intervals_total_change']), wrow3(sf['pair_intervals_with_certified_Lk_change'])],
    [r'Interval-pair units ($n = 144$) fully locked to baseline', wrow3(mr['pair_intervals_full_lock']), wrow3(sf['pair_intervals_full_link_lock'])],
    [r'Interval-pair units ($n = 144$) partial, no resolved change', wrow3(mr['pair_intervals_partial_no_certified_change']), r'16 partial units ($144 - 107 - 21 = 16$)'],
    [r'Per-pair change among $48$ intervals (pairs 12 / 13 / 23)', f"{mr['pair_intervals_change_12']['k']}/48, {mr['pair_intervals_change_13']['k']}/48, {mr['pair_intervals_change_23']['k']}/48", r'See fixed grid summary for overall $21/144$'],
    [r'Change among baseline pair-resolved interval-pair units ($n = 126$)', wrow3(mr['pair_intervals_change_among_base_cert']), 'Not directly tabulated'],
    [r'Total resolved transition brackets', f"{mr['total_transition_brackets_consecutive_cert_points']}", f"{sf['n_certified_transition_brackets_total']}"],
    [r'Bracket width statistics ($m_3$ span)', f"Min {fe(mr['min_bracket_span_consecutive_cert'],2)}; median of all 183: {fe(mr['median_of_183_all_bracket_widths'],2)}", 'Bracket count only'],
    [r'Width of narrowest bracket per changing interval-pair unit ($40$ units)', f"Median $=$ {fe(mr['median_of_40_pair_unit_min_spans'],2)}", 'Not computed'],
    [r'Reaching down inner bound / up inner bound (of 48)', f"{ICE['cov_down_ge1_k_n'][0]}/48 and {ICE['cov_up_ge1_k_n'][0]}/48; both: {wrow3(cov_both)}", 'Not applicable'],
    [r'Spearman interval width vs pair retention fraction ($n = 126$)', f"$\\rho = {sp_ad['rho']:.5f}$, $P = {sp_ad['P']:.5f}$", f"$\\rho = {sp_fx['rho']:.5f}$, $P = {sp_fx['p']:.5f}$"],
]

A(add_tabx(
    'chen_summary',
    r"Link-number reconnection and sampling robustness across the 48 linearly stable mass intervals of Chen et al. (2026): adaptive continuation (primary) versus fixed-grid sensitivity check ($18$ steps per side to $2\%$-inset endpoints). Binomial proportions on fixed interval denominators carry Wilson 95\% CIs; deterministic outer-step acceptance is a descriptive proportion without a binomial CI.",
    'L C C',
    ['Outcome metric', 'Adaptive continuation (primary)', 'Fixed-grid sensitivity (18 steps/side to 2\%-inset)'],
    cs_rows,
    3,
    note=(
        r"Complete attempt-level accounting and saved-state identity: every saved point in the adaptive continuation dataset passed the outer acceptance rule (ms\_ok = True by construction because only accepted outer steps and the $48$ baseline anchors are saved). Hence $2{,}544/2{,}544 = 100\%$ refers to \emph{saved states}, not to all $3{,}333$ attempted outer steps: beyond the $48$ anchors, $3{,}333$ outer-step attempts produced $2{,}496$ accepted steps ($74.89\%$ descriptive proportion) and $837$ rejected attempts ($25.11\%$, all due to MS non-convergence at the trial step before step-halving). Of the $2{,}496$ accepted steps, $2{,}271$ converged on the first Newton call and $225$ on the fallback call from the previous accepted state ($1{,}062$ fallback Newton calls were logged across the sweeps). Maximum MS residual among saved states is $9.999 \times 10^{-9}$ ($9.99876 \times 10^{-9}$, below the $10^{-8}$ gate); baseline anchors have maximum mrn\_ms $1.753 \times 10^{-11}$ and median $8.081 \times 10^{-13}$. Provenance note on legacy summary field \texttt{n\_rej}: the original continuation script reset its per-sweep rejection counter \texttt{n\_rej} between the downward and upward sweeps of each interval and stored only the last sweep's local counter in per-interval summary JSONs; the complete attempt/rejection totals above were therefore recomputed by a full-log replay of the identical continuation state machine and outer step sequence (\texttt{rev2\_adaptive\_full\_log.py}), which reproduced all $48$ baseline anchors and all $2{,}544$ saved states bit-for-bit in identity and MS residual. "
        r"Bracket-width summaries report two well-defined medians: (a) the median over all $183$ individual brackets is $9.327 \times 10^{-4}$ (plotted in Fig.~4C as the empirical CDF of all 183 bracket widths, minimum $6.049 \times 10^{-7}$); (b) the median over the $40$ changing interval-pair units of each unit's own minimum bracket width is $2.171 \times 10^{-4}$ (40 units with non-None \texttt{pair\_min\_spans\_dict} entries). Width--retention Spearman uses the $n = 126$ interval-pair units with baseline $L$ resolved ($\rho = 0.24938$, two-sided $P = 0.004863$ for adaptive; unadjusted Spearman test), with retention = (resolved points matching baseline $L$) / (all resolved points for that pair). All interval-level Wilson intervals keep $48$ (or $32$ baseline) intervals in their denominators. Strict interval-level full lock is defined at the pair level (all three pairs satisfy pair full lock at every MS-converged point) and agrees exactly with \texttt{stats\_json} \texttt{intervals\_all3\_lock\_same\_as\_base\_among\_base\_all3}: among the $32$ intervals with all three pairs resolved at the $m_3=1$ baseline, the mutually exclusive partition is $19$ strict full lock ($59.38\%$, $95\%$ CI $[42.26\%, 74.48\%]$) $+$ $12$ with at least one resolved integer change ($37.50\%$) $+$ $1$ partial with no resolved integer change ($3.12\%$, $ci = 43$, where $34/277$ saved states are unresolved on pair (1,3) while all resolved integers remain $(0,0,0)$) $= 32$. At pair level the corresponding mutually exclusive partition is $89$ full lock $+$ $40$ resolved change $+$ $15$ partial without resolved change $= 144$. Source: \texttt{stats\_mass\_cont.json}, \texttt{stats\_mass\_cont\_adaptive.json}, \texttt{chen48\_mass\_adaptive.parquet}, and \texttt{adapt\_full\_log} outputs."
    ),
    font=r'\scriptsize',
    tabcolsep='3pt',
))

# 48-row longtable
A(r'''
\subsection{Interval-by-interval overview for all 48 Chen intervals}
Table~\ref{tab:chen48_compact} summarizes every one of the $48$ intervals; full numeric precision for window bounds and coverage fractions is provided in machine-readable Table S1 (\texttt{Table\_S1\_chen48\_intervals.csv}). In the baseline column, integers are written $(L_{12}, L_{13}, L_{23})$ with `n.r.' in place of an unresolved pair.
''')

iv_sorted = sorted(MA['intervals'], key=lambda r: int(r['ci']))
assert len(iv_sorted) == 48 and [r['ci'] for r in iv_sorted] == list(range(48))
s1_by_ci = {int(r['ci']): r for _, r in S1CSV.iterrows()}
lt_rows = []
for r in iv_sorted:
    ci_v = int(r['ci'])
    sr = s1_by_ci[ci_v]
    assert abs(float(sr['m3_lo_chen_full_table2']) - float(r['m3_lo'])) < 1e-12
    assert int(sr['n_ms_ok_points']) == int(r['n_ms_ok'])
    sid = str(r['S1_ID'])
    fam = f'Li--Liao {tex(sid)}' if sid != '–' else 'new'
    def bl(ok, Lv):
        return str(int(Lv)) if bool(ok) else r'n.r.'
    bstr = f"({bl(r['base_ok12'], r['base_L12'])}, {bl(r['base_ok13'], r['base_L13'])}, {bl(r['base_ok23'], r['base_L23'])})"
    chg_pairs = [pt for pt in ('12', '13', '23') if r['pair_change'][pt]]
    chg_str = ', '.join(chg_pairs) if chg_pairs else r'none'
    both_ok = (float(r['cov_down_rel']) >= 1 - 1e-6) and (float(r['cov_up_rel']) >= 1 - 1e-6)
    min_span = min((float(b['span']) for b in r['brackets']), default=None)
    span_s = fe(min_span, 2) if min_span is not None else r'--'
    lt_rows.append([
        str(ci_v), str(int(r['entry'])), fam, bstr,
        f"{float(r['m3_lo']):.6f}", f"{float(r['m3_hi']):.6f}",
        str(int(r['n_ms_ok'])), 'Yes' if both_ok else 'No', chg_str, span_s,
    ])

ncols_lt = 10
font_lt = r'\scriptsize'
p_widths_cm = [0.65, 0.75, 1.55, 2.65, 2.05, 2.05, 0.85, 0.80, 1.45, 1.65]
assert len(p_widths_cm) == ncols_lt
sum_pw = sum(p_widths_cm)
# total = sum_pw + 2*(ncols-1)*tabcolsep (with @{} at outer ends) ; tabcolsep 2.5pt = 0.088cm -> 2*9*0.088 = 1.58 cm
assert sum_pw + 2*(ncols_lt-1)*0.088 < 16.8, sum_pw
colspec_lt = '@{}' + ' '.join(f'>{{\\raggedright\\arraybackslash}}p{{{w:.2f}cm}}' for w in p_widths_cm) + '@{}'
# change numeric narrow columns to centered for clean alignment (keep all p{} so fixed width known)
A(f'\\begin{{group}}' if False else '')
A('{\\' + font_lt[1:] + '\n\\setlength{\\tabcolsep}{2.5pt}\n\\renewcommand{\\arraystretch}{1.10}\n')
A(f'\\begin{{longtable}}{{{colspec_lt}}}\n')
A('\\caption{Compact interval-by-interval summary of all $48$ linearly stable mass intervals ($m_3$ window bounds rounded to 6 decimals here and given to full precision in Table S1). \\textquotedblleft chg\\textquotedblright\ lists which body pairs undergo at least one resolved transition bracket; \\textquotedblleft min span\\textquotedblright\ gives the narrowest resolved bracket width for that interval, or a dash if none. Both bounds reached: both inner $1\\%$ relative coverages $\\ge 1-10^{-6}$.}\\label{tab:chen48_compact}\\\\\n')
TABLE_LABELS.append('chen48_compact')
lt_hdr = ['$ci$', 'entry', 'Family ID', '$m_3=1$ triple', '$m_{3,\\mathrm{lo}}$', '$m_{3,\\mathrm{hi}}$', '$n_{\\mathrm{ms}}$', 'Both in.', 'chg', 'min span']
A(' & '.join(lt_hdr) + r' \\' + '\n')
A('\\toprule\n')
# Put toprule above header by rebuilding head block cleanly:
L.pop(); L.pop()  # remove header and rule line in wrong order
A('\\toprule\n')
A(' & '.join(lt_hdr) + r' \\' + '\n')
A('\\midrule\n')
A('\\endfirsthead\n')
A('\\multicolumn{10}{l}{\\footnotesize Table \\ref{tab:chen48_compact} (continued)}\\\\\n\\toprule\n')
A(' & '.join(lt_hdr) + r' \\' + '\n')
A('\\midrule\n\\endhead\n')
A('\\midrule\n\\multicolumn{10}{r}{\\footnotesize (continues on next page)}\\\\\n\\endfoot\n')
A('\\bottomrule\n\\endlastfoot\n')
for row in lt_rows:
    assert len(row) == 10
    A(' & '.join(str(c) for c in row) + r' \\' + '\n')
A('\\end{longtable}\n}\\par\n')
A(r'{\footnotesize Note: baseline triple at $m_3=1$ is resolved on pair $(1,2)$ in $44/48$, on $(1,3)$ in $41/48$, on $(2,3)$ in $41/48$, and on all three pairs simultaneously in $32/48$ intervals. \emph{n.r.} means not resolved (no sentinel value is shown). The 34 intervals with \textquotedblleft Yes\textquotedblright\ in the \textquotedblleft Both in.\textquotedblright\ column match the Wilson summary in Table~\ref{tab:chen_summary}. For the 14 intervals marked \textquotedblleft No\textquotedblright, the exact mutually exclusive decomposition of why an inner boundary was not reached is given in the next paragraph.}\par' + '\n\n')

A((
    r'''\paragraph{Exact four-way decomposition of the 14 intervals not reaching both inner boundaries.}
Across the $2{,}544$ saved MS-converged states (selected from $3{,}333$ outer-step attempts, of which $2{,}496$ were accepted and $837$ rejected before saving), $14 = 48 - 34$ intervals do not reach both inner boundaries. Using exact mutually exclusive bookkeeping computed from visited $m_3$ ranges relative to $m_3 = 1$ and the inner bounds ($34$ intervals reach both inner boundaries; $39/48$ reach the downward inner boundary and $35/48$ reach the upward inner boundary):
\begin{enumerate}[label=(\roman*), leftmargin=2.2em, itemsep=1.5pt, topsep=2pt]
\item \textbf{2} intervals have an inner-window target lying on the \emph{opposite} side of baseline $m_3 = 1$ (narrow asymmetric intervals whose downward or upward inner target falls on the other side of $1$, so the corresponding search direction starts on the other side of that inner target);
\item \textbf{@B2@} intervals have inner targets on both sides in positive directions and stop short on \emph{both} sides;
\item \textbf{@B3@} interval stops short on the downward inner side only;
\item \textbf{@B4@} intervals stop short on the upward inner side only.
\end{enumerate}
The four integers satisfy $@B1@ + @B2@ + @B3@ + @B4@ = 14$. Median relative coverage is $1.0$ on both the downward and upward sides across the $48$ intervals. Source: \texttt{interval\_coverage\_exact.json} and \texttt{chen48\_mass\_adaptive.parquet}.
'''
).replace('@B1@', str(int(b14['inner_target_opposite_side_of_baseline'])))
 .replace('@B2@', str(int(b14['positive_inner_sides_stopped_short_on_both_sides'])))
 .replace('@B3@', str(int(b14['positive_inner_side_stopped_short_down_only'])))
 .replace('@B4@', str(int(b14['positive_inner_side_stopped_short_up_only'])))
)

A(r'''
\subsection{The $ci=0$ profile: exact plateaus, tight transition brackets, and fivefold gate decomposition}
We now examine interval $ci = 0$ (Chen Table S1 entry 6, a new family without a Li--Liao ID), whose baseline integer triple at $m_3 = 1$ is $(Lk_{12}, Lk_{13}, Lk_{23}) = (44, -28, 44)$ (baseline endpoint closure error $c_{\mathrm{err}} = 2.645\times10^{-10}$). Notice $Lk_{13} = -28 \ne 44 = Lk_{23}$ at baseline: symmetry between pairs (1,3) and (2,3) is broken in this family, as expected from its non-symmetric geometry (best $\pi$-rotation reversible symmetry residual $1.3206$ over $2{,}001$ phases, Table~\ref{tab:sym_chen_split}).

To resolve its transition structure at sub-$10^{-5}$ mass resolution we built a seamless $K_u = 32$ multiple-shooting continuation chain starting from the converged $m_3 = 1$ solution over the window obtained by an absolute inset of $10^{-5}$ on each side of the full Chen interval $[0.9983898829132158,\, 1.0045196633473097]$, namely $[0.9983998829132158,\, 1.0045096633473097]$. The chain comprises $65$ downward steps and $181$ upward steps at nominal mass step $2.5\times10^{-5}$ ($246$ chain points), plus the $m_3 = 1$ anchor point, for $247$ points in total. MS convergence is strict: $\mathrm{ms\_tol} = 10^{-11}$ (retry $10^{-12}$), work budgets $90{,}000$ (retry $180{,}000$), max iterations $14$ (retry $20$), and MS acceptance threshold $\mathrm{rn}_{\mathrm{ms}} < 10^{-9}$; all $247/247$ points satisfy \texttt{ms\_ok} with maximum $\mathrm{rn}_{\mathrm{ms}} = 9.81\times10^{-10}$. At each point, continuous trajectories are integrated from shooting node $X[0]$ over $[0, T]$ by DOP853 ($\mathrm{rtol} = 10^{-12}$, $\mathrm{atol} = 10^{-14}$, $\mathrm{max\_step} = T/1500$, dense output) and sampled on $45{,}000$ uniform phases ($\mathrm{endpoint} = \mathrm{False}$). Curves are simplified by pure RDP at $\varepsilon = 1.5\times10^{-6}$ with no vertex cap. Resolution of pair $(i,j)$ at a point requires simultaneously:
\begin{enumerate}[label=(\roman*), leftmargin=2.2em, itemsep=1.5pt, topsep=2pt]
\item endpoint closure error $c_{\mathrm{err}} = \max_{b \in \{1,2,3\}} \|\mathbf r_b(T) - \mathbf r_b(0)\|_2 < 10^{-7}$ from a single continuous DOP853 integration from $X[0]$ over $[0, T]$ (distinct from the MS seam residual $\mathrm{rn}_{\mathrm{ms}}$ and shared by all three pairs at a given point);
\item exact segment-pair minimum separation on the RDP polylines $\mathrm{dp}_{ij} > 2\times10^{-5}$ (note $2\times10^{-5} > 2\varepsilon = 3\times10^{-6}$ by a factor $>6$, and no sagitta envelope subtraction is needed);
\item \texttt{poly\_lk\_certified} returning $\mathrm{ok} = \mathrm{True}$ on those polylines.
\end{enumerate}
Tight transition brackets are computed by bisection along mass between consecutive chain points resolved for the pair of interest with distinct integers, using cached MS shooting vectors and single-step MS evaluation ($\mathrm{max\_iter} = 14$, retry $20$), stopping when width $\le 2\times10^{-7}$, when the midpoint is unresolved for that pair, or when a third integer value appears. In fact both tight brackets stopped after exactly one bisection evaluation because the midpoint already lay inside an unresolved corridor (stop code \texttt{uncertified\_corridor\_inside}); this one-step bisection therefore bounds each unresolved corridor between the two bracketing resolved chain masses without directly locating crossing masses, which we locate numerically by continuous space-curve root solving in Section~S5.5 below.

\paragraph{Resolved plateau structure (201 points).}
All-three-resolved points number $201/247$ ($81.38\%$, Wilson 95\% CI $[76.05\%, 85.74\%]$), partitioned into three mutually disjoint consecutive runs along $m_3$:
\begin{itemize}[leftmargin=2em,itemsep=2pt]
\item \textbf{Left plateau:} $(L_{12}, L_{13}, L_{23}) = (44, -28, 52)$, a single contiguous run of $n = 18$ all-three-resolved points spanning $m_3 \in [0.998399883,\, 0.998818375]$;
\item \textbf{Central plateau:} $(L_{12}, L_{13}, L_{23}) = (44, -28, 44)$, a single contiguous run of $n = 167$ all-three-resolved points spanning $m_3 \in [0.998941461,\, 1.003064578]$ and containing the $m_3 = 1$ anchor ($Lk_{12} = Lk_{23} = 44$ is an accidental equality of values here because $Lk_{13} = -28$ differs from $44$, not a symmetry theorem);
\item \textbf{Right region $(52, -28, 44)$:} $16$ all-three-resolved points spanning $m_3 \in [1.003413392,\, 1.003961527]$, consisting of a contiguous run of $9$ points in $[1.003413392,\, 1.003612714]$ followed by $7$ interleaved single-point runs separated by the $7$ isolated closure-gate-failing points described below. All $16$ points carry the identical resolved triple $(52, -28, 44)$.
\end{itemize}
Summed per pair over all 247 points, resolved integers are distributed as follows (read directly from sorted $m_3$ profile and verified by assertions in script):
\begin{itemize}[leftmargin=2em,itemsep=1.5pt]
\item $Lk_{12}$ resolved on $205$ points: $Lk_{12} = 44$ on $189$ points ($185$ all-three-resolved points [$18$ left $+167$ central] $+4$ C2-corridor interior points $=189$) and $Lk_{12} = 52$ on $16$ points ($m_3 \in [1.003413, 1.003962]$); net change $+8$;
\item $Lk_{13}$ resolved on $218$ points: \textbf{$Lk_{13} = -28$ at all $218$ points} (distinct value set $\{-28\}$, net change $0$);
\item $Lk_{23}$ resolved on $214$ points: $Lk_{23} = 52$ on $18$ points ($m_3 \in [0.998400, 0.998818]$) and $Lk_{23} = 44$ on $196$ points ($183$ all-three-resolved points [$167$ central $+16$ right] $+13$ C3-corridor interior points $=196$); net change $-8$.
\end{itemize}
''')

# Verify per-pair assertions from PR directly
c12 = PR['ok12'].astype(bool)
c13 = PR['ok13'].astype(bool)
c23 = PR['ok23'].astype(bool)
assert int(c12.sum()) == 205 and int(c13.sum()) == 218 and int(c23.sum()) == 214
assert sorted(set(int(v) for v in PR.loc[c12, 'L12'])) == [44, 52]
assert int((PR.loc[c12, 'L12'] == 44).sum()) == 189 and int((PR.loc[c12, 'L12'] == 52).sum()) == 16
assert sorted(set(int(v) for v in PR.loc[c13, 'L13'])) == [-28]
assert sorted(set(int(v) for v in PR.loc[c23, 'L23'])) == [44, 52]
assert int((PR.loc[c23, 'L23'] == 52).sum()) == 18 and int((PR.loc[c23, 'L23'] == 44).sum()) == 196
assert int((c12 & c13 & c23).sum()) == 201
ci0_ck = json.load(open(os.path.join(FIN, 'ci0_chain_checkpoint.json'), encoding='utf-8'))
ck_pts = ci0_ck['points']
assert isinstance(ck_pts, list) and len(ck_pts) == 246
cerr_by_m = {round(float(v['m3']), 11): float(v['close_err']) for v in ck_pts}
pr_cerr = np.full(len(PR), np.nan, dtype=float)
n_anchor_missing = 0
for ii, m in enumerate(PR['m3'].values):
    key = round(float(m), 11)
    if key in cerr_by_m:
        pr_cerr[ii] = cerr_by_m[key]
    else:
        assert abs(float(m) - 1.0) < 1e-12
        n_anchor_missing += 1
assert n_anchor_missing == 1
c12b = PR['ok12'].astype(bool).values
c13b = PR['ok13'].astype(bool).values
c23b = PR['ok23'].astype(bool).values
L12v = PR['L12'].values.astype(float)
L23v = PR['L23'].values.astype(float)
cerr_ok = np.isnan(pr_cerr) | (pr_cerr < 1e-7)
mC1 = c12b & c13b & c23b
mC2 = c12b & c13b & (~c23b) & cerr_ok
mC3 = (~c12b) & c13b & c23b & cerr_ok
assert int(mC1.sum()) == 201 and int(mC2.sum()) == 4 and int(mC3.sum()) == 13
assert np.all(L12v[mC2] == 44.0) and np.all(L23v[mC3] == 44.0)
last_c1_hi = float(PR.loc[mC1, 'm3'].max())
m_rest = ~(mC1 | mC2 | mC3)
mC4 = m_rest & (PR['m3'].values < last_c1_hi)
mC5 = m_rest & (PR['m3'].values > last_c1_hi)
assert int(mC4.sum()) == 7 and int(mC5.sum()) == 22
assert np.all(pr_cerr[mC4] >= 1e-7) and np.all(pr_cerr[mC5] >= 1e-7)
c1_left52 = mC1 & (L23v == 52.0)
c1_mid44 = mC1 & (L23v == 44.0) & (L12v == 44.0)
c1_right52 = mC1 & (L12v == 52.0) & (L23v == 44.0)
assert int(c1_left52.sum()) == 18 and int(c1_mid44.sum()) == 167 and int(c1_right52.sum()) == 16
n12_44_c1 = int((mC1 & (L12v == 44.0)).sum())
n12_44_c2 = int((mC2 & (L12v == 44.0)).sum())
n12_44_other = int((~(mC1 | mC2) & c12b & (L12v == 44.0)).sum())
assert (n12_44_c1, n12_44_c2, n12_44_other, n12_44_c1 + n12_44_c2 + n12_44_other) == (185, 4, 0, 189)
n23_44_c1 = int((mC1 & (L23v == 44.0)).sum())
n23_44_c3 = int((mC3 & (L23v == 44.0)).sum())
n23_44_other = int((~(mC1 | mC3) & c23b & (L23v == 44.0)).sum())
assert (n23_44_c1, n23_44_c3, n23_44_other, n23_44_c1 + n23_44_c3 + n23_44_other) == (183, 13, 0, 196)


def _plat_row(ptag):
    tb = [t for t in TIGHT['tight_brackets'] if t['pair'] == ptag][0]
    m_lo, m_hi = float(tb['m_lo']), float(tb['m_hi'])
    inter = (PR['m3'].values > m_lo) & (PR['m3'].values < m_hi)
    sub = PR.loc[inter]
    o12 = sub['ok12'].astype(bool).values
    o13 = sub['ok13'].astype(bool).values
    o23 = sub['ok23'].astype(bool).values
    if ptag == '12':
        assert len(sub) == 13 and np.all((~o12) & o13 & o23)
        dp_v = sub['dpoly12'].values.astype(float)
        assert np.all(sub['L13'].values.astype(float) == -28.0) and np.all(sub['L23'].values.astype(float) == 44.0)
        side_str = r'$L_{13}=-28$, $L_{23}=44$ resolved'
        dp_lbl = r'\mathrm{dp}_{12}'
    else:
        assert len(sub) == 4 and np.all(o12 & o13 & (~o23))
        dp_v = sub['dpoly23'].values.astype(float)
        assert np.all(sub['L12'].values.astype(float) == 44.0) and np.all(sub['L13'].values.astype(float) == -28.0)
        side_str = r'$L_{12}=44$, $L_{13}=-28$ resolved'
        dp_lbl = r'\mathrm{dp}_{23}'
    ce_v = pr_cerr[inter]
    assert np.all(np.isfinite(ce_v)) and np.all(ce_v < 1e-7) and np.all(dp_v < 2e-5) and np.all(dp_v > 0)
    assert bool(sub['ms_ok'].astype(bool).all())
    triple_pair = '(1,2)' if ptag == '12' else '(2,3)'
    return [
        triple_pair,
        f"${m_lo:.12f}$ (${tb['L_lo']}$)",
        f"${m_hi:.12f}$ (${tb['L_hi']}$)",
        f"${float(tb['width']):.4e}$",
        str(len(sub)),
        "$" + dp_lbl + r" \in [" + f"{dp_v.min():.3e}" + r", " + f"{dp_v.max():.3e}" + r"]$",
        f"$[{ce_v.min():.2e}, {ce_v.max():.2e}]$ ($<10^{{-7}}$); " + side_str,
    ]

A(add_tabx(
    'ci0_plateaus',
    r'The two tight transition brackets and their interior chain points along the $ci=0$ chain profile. Both endpoints of each bracket are original chain-sampled points (\texttt{in\_chain = True}, bisect iterations $=1$, stopping reason: unresolved corridor between resolved endpoints of differing integers) that are resolved on the stated pair with the two different integers.',
    'L C C C C L L',
    ['Pair', '$m_\mathrm{lo}$ ($L$ at lo)', '$m_\mathrm{hi}$ ($L$ at hi)', 'Bracket width', 'Interior $n$', 'Interior $\mathrm{dp}$ min/max range', 'Interior $c_\mathrm{err}$ range and other pairs'],
    [_plat_row('23'), _plat_row('12')],
    7,
    note=r'All interior points of both corridors are MS-converged (\texttt{ms\_ok} = True for all $17$ interior points) and have tiny closure error well below $10^{-7}$, so non-resolution on one specific pair is caused \emph{exclusively} by the curve-separation margin $\mathrm{dp}_{ij} > 2\times10^{-5}$ dropping below threshold near an asynchronous curve crossing, not by orbital non-closure or multi-view disagreement. Source: \texttt{stats\_ci0\_tight.json}, \texttt{ci0\_chain\_checkpoint.json}, and \texttt{ci0\_profile\_for\_figures.parquet}.',
    font=r'\scriptsize',
    tabcolsep='3pt',
))

# Fivefold partition table from FF
C1 = FF['C1_all3_certified']
C2 = FF['C2_only_pair23_uncertified_corridor']
C3 = FF['C3_only_pair12_uncertified_corridor']
C4 = FF['C4_right_isolated_cerr_points']
C5 = FF['C5_terminal_tail_cerr_points']
assert C1['n'] + C2['n'] + C3['n'] + C4['n'] + C5['n'] == 247
assert (C1['n'], C2['n'], C3['n'], C4['n'], C5['n']) == (201, 4, 13, 7, 22)

A(add_tabx(
    'ci0_fivefold',
    r'Mutually exclusive and exhaustive five-category partition of all $247$ points along the $ci=0$ mass profile. Every point falls into exactly one category (counts sum to $201 + 4 + 13 + 7 + 22 = 247$). Here $c_{\mathrm{err}}$ is the continuous trajectory endpoint closure error and $\mathrm{dp}_{ij}$ is the exact segment-pair separation of RDP ($\varepsilon=1.5\times10^{-6}$) polylines.',
    'L L L L L',
    ['Category and gate criterion', 'Points $n$', '$m_3$ range', '$c_{\\mathrm{err}}$ range', 'Polyline separation $\\mathrm{dp}$ and resolved integers'],
    [
        [r'\textbf{C1:} Three pairs all resolved', str(C1['n']), f"[{C1['m3_min']:.9f}, {C1['m3_max']:.9f}]", f"$[{C1['cerr_min']:.2e},\\,{C1['cerr_max']:.2e}]$ (all $<10^{{-7}}$)", r'Triples $(44,-28,52)$ on 18, $(44,-28,44)$ on 167, $(52,-28,44)$ on 16 points'],
        [r'\textbf{C2:} Only pair (2,3) unresolved (L23 corridor)', str(C2['n']), f"[{C2['m3_min']:.9f}, {C2['m3_max']:.9f}]", f"$[{C2['cerr_min']:.2e},\\,{C2['cerr_max']:.2e}]$ ($<10^{{-7}}$)", f"$\\mathrm{{dp}}_{{23}} \\in [{C2['dp23_min']:.3e}, {C2['dp23_max']:.3e}] < 2\\times10^{{-5}}$; $\\mathrm{{dp}}_{{12}},\\mathrm{{dp}}_{{13}} > 2\\times10^{{-5}}$; $L_{{12}}=44$, $L_{{13}}=-28$ resolved"],
        [r'\textbf{C3:} Only pair (1,2) unresolved (L12 corridor)', str(C3['n']), f"[{C3['m3_min']:.9f}, {C3['m3_max']:.9f}]", f"$[{C3['cerr_min']:.2e},\\,{C3['cerr_max']:.2e}]$ ($<10^{{-7}}$)", f"$\\mathrm{{dp}}_{{12}} \\in [{C3['dp12_min']:.3e}, {C3['dp12_max']:.3e}] < 2\\times10^{{-5}}$; $\\mathrm{{dp}}_{{13}},\\mathrm{{dp}}_{{23}} > 2\\times10^{{-5}}$; $L_{{13}}=-28$, $L_{{23}}=44$ resolved"],
        [r'\textbf{C4:} Isolated right-side closure-gate points', str(C4['n']), f"[{C4['m3_min']:.9f}, {C4['m3_max']:.9f}]", f"$[{C4['cerr_min']:.3e},\\,{C4['cerr_max']:.3e}]$ ($\\ge 10^{{-7}}$)", f"All $\\mathrm{{dp}} > 2\\times10^{{-5}}$ ($\\mathrm{{dp}}_{{12}} \\ge {C4['dp12_min']:.2e}$); flanked left and right by resolved points both carrying $(52,-28,44)$"],
        [r'\textbf{C5:} Terminal tail beyond last resolved point', str(C5['n']), f"[{C5['m3_min']:.9f}, {C5['m3_max']:.9f}]", f"$[{C5['cerr_min']:.3e},\\,{C5['cerr_max']:.3e}]$ ($\\ge 10^{{-7}}$)", f"All $\\mathrm{{dp}}$ well above threshold ($\\mathrm{{dp}}_{{12}} \\in [{C5['dp12_min']:.2e}, {C5['dp12_max']:.2e}]$, $\\mathrm{{dp}}_{{23}} \\in [{C5['dp23_min']:.2e}, {C5['dp23_max']:.2e}]$)"],
    ],
    5,
    note=f"Category counts sum to ${C1['n']}+{C2['n']}+{C3['n']}+{C4['n']}+{C5['n']} = {C1['n']+C2['n']+C3['n']+C4['n']+C5['n']}$. The last all-three-resolved point on the right is at $m_3 = {FF['m3_last_all3_certified']:.12f}$; all $22$ C5 points lie strictly above this mass. Because C5 points fail only the orbital closure gate $c_{{\\mathrm{{err}}}} < 10^{{-7}}$ (their closure errors span $2.61\\times10^{{-7}}$ to $1.94\\times10^{{-6}}$), we leave their integers unassigned and \\textbf{{make no topological claim}} about the unresolved tail. By contrast, C2 and C3 are interior transition corridors bounded on \\textbf{{both}} sides by resolved plateaus of differing integers with tiny closure error and $\mathrm{{ms\\_ok}} = \\mathrm{{True}}$. Notice also that the maximum closure error over all $247$ points ($c_{{\\mathrm{{err,max}}}} = {M['ci0_seamfree']['max_close_err']:.2e}$) comes from these C4 and C5 closure-failing points and is not in contradiction with $c_{{\\mathrm{{err}}}} < 10^{{-7}}$ holding for all resolved observations.",
    font=r'\scriptsize',
    tabcolsep='3.5pt',
))

bg = G0['by_pair_gates_all_247_points']
clean_pg_rows = []
for ptag in ('pair12', 'pair13', 'pair23'):
    d = bg[ptag]
    me = d['mutually_exclusive']
    f_cerr = int(me['fail_cerr_gate_priority'])
    f_dp = int(me['pass_cerr_fail_dp'])
    f_mv = int(me['pass_cerr_pass_dp_fail_multiview'])
    f_ok = int(me['certified'])
    assert f_cerr + f_dp + f_mv + f_ok == 247
    assert int(d['cerr_pass_n_all247']) == f_dp + f_mv + f_ok
    clean_pg_rows.append([
        'Pair (' + ptag[-2] + ',' + ptag[-1] + ')', str(int(d['cerr_pass_n_all247'])), str(int(d['dp_pass_n_all247'])),
        str(f_cerr), str(f_dp), str(f_mv), str(f_ok),
    ])
pb12 = int(bg['pair12']['both_cerr_and_dp_pass_n'])
pb13 = int(bg['pair13']['both_cerr_and_dp_pass_n'])
pb23 = int(bg['pair23']['both_cerr_and_dp_pass_n'])
assert (pb12, pb13, pb23) == (205, 218, 214)
dp_only = [int(bg[k]['dp_pass_n_all247']) for k in ('pair12', 'pair13', 'pair23')]
gates_note = (
    r'Per-pair sums over columns 4--7 equal $247$ exactly for every row. Marginal pass counts in columns 2 and 3 are evaluated over all $247$ points without restricting to the other gate: $\mathrm{dp}$ alone exceeds $2\times10^{-5}$ on $'
    + str(dp_only[0]) + '$, $' + str(dp_only[1]) + '$, and $' + str(dp_only[2]) + r'$ points for pairs (1,2), (1,3), and (2,3) respectively. '
    + r'Among points passing both gates ($c_{\mathrm{err}} < 10^{-7}$ and $\mathrm{dp} > 2\times10^{-5}$), multi-direction projection refusal occurred on $0$ points out of $'
    + str(pb12) + '/' + str(pb12) + r'$, $' + str(pb13) + '/' + str(pb13) + r'$, and $' + str(pb23) + '/' + str(pb23) + r'$ pair-instances respectively.'
    + r' Thus every failure of integer resolution along the $ci=0$ profile is accounted for by curve proximity ($\mathrm{dp} \le 2\times10^{-5}$ inside the two transition corridors) or by orbital endpoint closure ($c_{\mathrm{err}} \ge 10^{-7}$ in C4 and C5), never by multi-view projection disagreement. Source: \texttt{ci0\_gates\_exact.json}.'
)
A(add_tabx(
    'ci0_gates',
    r'Per-pair three-gate decomposition over all $247$ $ci=0$ points. Columns 4--7 partition all $247$ points into four mutually exclusive, exhaustive classes for each pair: failing the $c_{\mathrm{err}} < 10^{-7}$ gate (column 4); passing $c_{\mathrm{err}}$ but failing $\mathrm{dp}_{ij} > 2\times10^{-5}$ (column 5); passing both gates but refused by multi-direction projection (column 6); and passing all gates (resolved, column 7). Columns 2 and 3 are overall marginal pass counts of the two geometric gates individually.',
    'L C C C C C C',
    ['Pair', r'$c_{\mathrm{err}}$ pass', r'$\mathrm{dp}$ pass', 'Fail $c_{\mathrm{err}}$', 'Pass $c_{\mathrm{err}}$, fail $\mathrm{dp}$', 'Pass both, view refusal', 'Resolved'],
    clean_pg_rows, 7,
    note=gates_note,
    font=r'\small',
))

A(r'''
\subsection{Physical collision audits: asynchronous space-curve intersection without star collision}
To establish that linking-number changes inside the two transition corridors are caused by non-simultaneous spatial curve intersection ($t_1 \not\equiv t_2$) rather than physical collisions of stars ($t_1 \equiv t_2$), we combined three independent levels of equal-time stellar separation measurement with direct space-curve crossing localization:

\begin{enumerate}[label=(\roman*), leftmargin=2.2em, itemsep=2pt]
\item \textbf{45,000-phase uniform grid over all 247 profile points:} on the DOP853 dense trajectories ($\mathrm{rtol} = 10^{-12}, \mathrm{atol} = 10^{-14}$) of every one of the $247$ points, minimum equal-time stellar distances over $45{,}000$ phases are $d_{12}^{\mathrm{sim}} \ge 0.41617$, $d_{13}^{\mathrm{sim}} \ge 0.55200$, and $d_{23}^{\mathrm{sim}} \ge 0.41413$, with overall minimum $\min d_{\mathrm{sim}} = 0.41412988$ (over $247 \times 45{,}000 = 11{,}115{,}000$ phase evaluations per pair-class combination).
\item \textbf{Continuous local-minimizer audit on 145 interior masses in $m_3 \in [0.99865, 1.0]$:} independent DOP853 integration at $\mathrm{rtol} = 10^{-13}$, $\mathrm{atol} = 10^{-15}$ combined with bounded \texttt{minimize\_scalar} minimization of stellar separation gives $d_{12}^{\mathrm{sim}} \ge 0.41623$, $d_{13}^{\mathrm{sim}} \ge 0.55321$, and $d_{23}^{\mathrm{sim}} \ge 0.41654$ (overall minimum $0.41623$). All $145$ masses lie inside Chen's $ci=0$ interval $[0.99838988, 1.00451966]$, and this range \textbf{completely contains} the pair-(2,3) reconnection corridor $[0.998818375,\, 0.998941461]$. Maximum relative Hamiltonian energy drift over one period is $|\Delta H|/|H| = 1.492\times10^{-12}$ and maximum MS residual is $7.92\times10^{-12}$.
\item \textbf{Continuous local-minimizer audit on all 17 interior chain points of both tight transition corridors:} to cover the pair-(1,2) reconnection corridor $[1.003065,\, 1.003413]$ with the same continuous local minimization rigor, we loaded the stored cached chain shooting vectors $u$ (matched one-to-one to all $247$ profile rows by their MS period $T$, with $|u_{-1} - T_{\mathrm{profile}}| < 10^{-11}$ and uniqueness asserted) for all $4$ interior chain points of the pair-(2,3) corridor and all $13$ interior chain points of the pair-(1,2) corridor ($17$ points total). Each was integrated independently with DOP853 at $\mathrm{rtol} = 10^{-13}$, $\mathrm{atol} = 10^{-15}$ and $\mathrm{max\_step} = T/2000$; for each body pair separately, the global minimum over a $20{,}000$-phase uniform grid was bracketed and refined by bounded \texttt{minimize\_scalar} (\texttt{method='bounded'}, $\mathrm{xatol} = 10^{-13}$). Curve-to-curve polyline separations were simultaneously verified to match the chain parquet values.
\end{enumerate}
Table~\ref{tab:ci0_collision} presents the results. The geometric contrast is overwhelming: inside the pair-(1,2) reconnection corridor, continuous local-minimizer simultaneous star separation stays at $0.41720$--$0.41727$, whereas non-simultaneous curve separation plunges to $5.97\times10^{-10}$ (minimum observed in that audit run; global profile minimum $5.8355\times10^{-10}$). At the deepest approach point the ratio of simultaneous star distance to non-simultaneous curve distance is approximately $7.0\times10^{8}$---simultaneous star separation is nearly \textbf{seven hundred million times larger} than spatial curve proximity. Combining Theorem~\ref{thm:locconst} (linking numbers $44 \to 52$ and $52 \to 44$ cannot change without curve-set intersection) with equal-time stellar separation bounded away from zero by continuous minimization establishes existence of asynchronous crossings $\mathbf r_i(t_1; m^*) = \mathbf r_j(t_2; m^*)$ without stellar collision; direct crossing localization in Section~\ref{sec:ci0_exact} then finds all $16$ roots explicitly and verifies $t_1 \not\equiv t_2 \pmod{T(m^*)}$ at each one. This also explains the single-pair selectivity: pair (1,3) maintains $Lk_{13} = -28$ with curve separation staying far above threshold, whereas pairs (2,3) and (1,2) undergo reconnection in their own separate, non-overlapping mass windows.
''')

min12_sim = min(r['sim_min_d12_refined'] for r in CM['rows'] if r['corridor'] == 'pair12_corridor')
max12_sim = max(r['sim_min_d12_refined'] for r in CM['rows'] if r['corridor'] == 'pair12_corridor')
min12_sim23 = min(r['sim_min_d23_refined'] for r in CM['rows'] if r['corridor'] == 'pair12_corridor')
min23_sim23 = min(r['sim_min_d23_refined'] for r in CM['rows'] if r['corridor'] == 'pair23_corridor')
max23_sim23 = max(r['sim_min_d23_refined'] for r in CM['rows'] if r['corridor'] == 'pair23_corridor')
c12s = CM['pair12_corridor']
c23s = CM['pair23_corridor']
c17s = CM['combined_17_corridor_interior_points']
coll_v1 = f"{c17s['min_simultaneous_overall_refined']:.6f}"
coll_v2 = f"{c17s['max_rel_dH_over_period']:.2e}"
coll_v3 = f"{c17s['max_cerr_rtol_1e13']:.2e}"

A(add_tabx(
    'ci0_collision',
    r'Simultaneous (equal-time) star-to-star separation versus non-simultaneous curve-to-curve separation along the $ci=0$ profile. Positive equal-time lower bounds combined with resolved integer changes and direct crossing localization establish that topological reconnection proceeds via non-simultaneous (asynchronous) space-curve intersections $t_1 \not\equiv t_2$, not stellar collisions $t_1 = t_2$.',
    'L C C L',
    ['Audit scope and method', 'Refined simultaneous star gap ($\ge$)', 'Non-simultaneous curve gap ($\min$)', r'Max relative energy drift $|\Delta H|/|H|$'],
    [
        [r'All 247 profile points (45,000-phase grid, $\mathrm{rtol}=10^{-12}$)', f"$0.41413$ overall ($d_{{12}}\ge0.41617, d_{{13}}\ge0.55200, d_{{23}}\ge0.41413$)", r'$\min \mathrm{dp}_{12} = 5.84\times10^{-10}$; $\min \mathrm{dp}_{23} = 3.20\times10^{-6}$ (corridors)', r'$\mathrm{ms\_ok} = 247/247$ ($\mathrm{rn}_{\mathrm{ms}}\le9.81\times10^{-10}$)'],
        [r'145 masses in $m_3 \in [0.99865, 1.0]$ ($\mathrm{minimize\_scalar}$, $\mathrm{rtol}=10^{-13}$, $\mathrm{atol}=10^{-15}$)', f"$d_{{12}}\ge {M['ci0_collision_free']['same_time_d12_min']:.5f}$; $d_{{13}}\ge {M['ci0_collision_free']['same_time_d13_min']:.5f}$; $d_{{23}}\ge {M['ci0_collision_free']['same_time_d23_min']:.5f}$", r'Continuous L23 transition corridor fully inside audited range', f"${M['ci0_collision_free']['max_abs_dH_over_period']:.2e}$"],
        [r'4 interior points of L23 corridor ($\mathrm{minimize\_scalar}$, $\mathrm{xatol}=10^{-13}$)', f"$d_{{23}}^{{\\mathrm{{sim}}}} \\in [{min23_sim23:.6f}, {max23_sim23:.6f}]$ (min all pairs {c23s['min_simultaneous_overall_refined']:.6f})", f"$\\mathrm{{dp}}_{{23}} \\in [{c23s['min_curve_d23']:.3e},\\,{c23s['max_curve_d23']:.3e}]$ (ratio $\\ge {c23s['min_ratio_sim_over_curve_d23']:.2e}$)", f"${c23s['max_rel_dH_over_period']:.2e}$"],
        [r'13 interior points of L12 corridor ($\mathrm{minimize\_scalar}$, $\mathrm{xatol}=10^{-13}$)', f"$d_{{12}}^{{\\mathrm{{sim}}}} \\in [{min12_sim:.6f}, {max12_sim:.6f}]$", f"$\\mathrm{{dp}}_{{12}}$ min $= {c12s['min_curve_d12']:.3e}$ (ratio $\\ge {c12s['min_ratio_sim_over_curve_d12']:.2e}$)", f"${c12s['max_rel_dH_over_period']:.2e}$"],
    ],
    4,
    note=(
        r"Across the 17 corridor interior points in level (iii), the minimum refined simultaneous star separation over all pairs is $" + coll_v1 + r"$, maximum relative Hamiltonian drift is $" + coll_v2 + r"$, and maximum closure error at $\mathrm{rtol}=10^{-13}$ is $" + coll_v3 + r"$."
        + r" Because pair-(2,3) values are resolved integers inside the corridor ($L_{13}=-28$, $L_{12}=44$ in C2, and $L_{13}=-28$, $L_{23}=44$ in C3), selective reconnection is confined to pair (2,3) in the lower corridor and pair (1,2) in the upper corridor."
        + r" Scope note on numerical rigor: closure and star-separation audits are high-precision floating-point numerical minimizations (DOP853 dense output and local minimizers), not interval-arithmetic rigorous enclosures; their $>0.41$ separation margins exceed tolerance scales by more than thirteen orders of magnitude, and are complemented by the exact polygonal isotopy-tube Gauss verification of Lemma~\ref{lem:isotopy} and direct root-level residuals. Source: \texttt{ci0\_corridor\_minimize\_audit.json}, \texttt{ci0\_seamfree}, and \texttt{ci0\_collision\_free} in \texttt{master\_stats.json}."
    ),
    font=r'\scriptsize',
    tabcolsep='3.5pt',
))



A(r"""
\subsection{Direct space-curve crossings and jump conservation}\label{sec:ci0_exact}
To convert the corridor bounds and non-collision evidence above into explicit crossing points and conserved integer jumps, we solved the space-curve intersection equation $\mathbf r_i(t_1; m_3) = \mathbf r_j(t_2; m_3)$ directly for both transition clusters: the lower pair-(2,3) cluster where $Lk_{23}$ goes $52 \to 44$ (inside $[0.998818375,\, 0.998941461]$) and the upper pair-(1,2) cluster where $Lk_{12}$ goes $44 \to 52$ (inside $[1.003064578,\, 1.003413392]$). At each crossing mass $m_3^*$ we locate phases $(\phi_i, \phi_j)$ modulo $T(m_3^*)$ by minimizing curve-point residuals and polishing both the phase pair and period $T$ on Newton multiple-shooting periodic orbits (converged to residual $<10^{-12}$), and we evaluate non-simultaneous curve points on continuous DOP853 trajectories independent of the shooting solver.
""")

CR12, CR23 = RC['cross']['pair12'], RC['cross']['pair23']
_m12_sorted = sorted(float(rt['m3_star']) for rt in CR12['roots_table'])
_m23_sorted = sorted(float(rt['m3_star']) for rt in CR23['roots_table'])
min_dm12 = min(_m12_sorted[i+1] - _m12_sorted[i] for i in range(7))
min_dm23 = min(_m23_sorted[i+1] - _m23_sorted[i] for i in range(7))
close_pair_gap = _m23_sorted[2] - _m23_sorted[1]
print('min root spacings:', min_dm12, min_dm23, 'pair gap:', close_pair_gap)
assert CR12['exact_crossing_count'] == 8 and CR23['exact_crossing_count'] == 8
assert CR12['conservation_exact'] is True and CR23['conservation_exact'] is True

cross_rows = []
for tag_c, label_c in [('pair12', '(1,2)'), ('pair23', '(2,3)')]:
    sub_d = RC['cross'][tag_c]
    for rt in sub_d['roots_table']:
        cross_rows.append([
            rf"{label_c}~\#{int(rt['index'])}",
            f"${rt['m3_star']:.12f}$",
            f"${abs(rt['phase_lag_cycles']):.6f}$",
            f"${rt['x']:.5f}$",
            f"${rt['y']:.5f}$",
            f"${rt['z']:.5f}$",
            f"${sci_tex(rt['curve_point_res_inf'], 2)}$",
            f"${int(rt['Lk_jump']):+d}$",
        ])

_m12_disp = [r[1] for r in cross_rows[:8]]
_m23_disp = [r[1] for r in cross_rows[8:]]
assert len(set(_m12_disp)) == 8 and len(set(_m23_disp)) == 8, f'duplicate displayed m3* values: {_m12_disp} {_m23_disp}'

def _sand_str(sub_d, key_l, key_r):
    sl, sr = sub_d[key_l], sub_d[key_r]
    return (rf"left $m_3 = {sl['m3']:.15f}$, $N_{{\mathrm{{poly}}}} = {sl['Npoly']:,}$, $\mathrm{{lb}} = {sl['lb']:.3e}$, $L_{{\mathrm{{cert}}}} = {sl['L_cert']}$; "
            rf"right $m_3 = {sr['m3']:.15f}$, $N_{{\mathrm{{poly}}}} = {sr['Npoly']:,}$, $\mathrm{{lb}} = {sr['lb']:.3e}$, $L_{{\mathrm{{cert}}}} = {sr['L_cert']}$")

b_c12 = BC['pair12']
b_c23 = BC['pair23']

s27_note = (
    r"Numerical method (script \texttt{rev2\_ci0\_crossings\_one\_pair.py}, self-contained and included in the code repository without external model caches): initial shooting states were taken from cached chain MS vectors matched by nearest period $T$ and polished by Newton MS (\texttt{solve\_periodic\_ms}, $K = 32$, $\mathrm{tol} = 10^{-12}$, $\mathrm{max\_iter} = 20$, work budget $80{,}000{,}000$, outer iterations until $\mathrm{rn} < 10^{-12}$). To avoid missing roots across the whole corridor, a local $25 \times 25$ mass grid Lagrange interpolation model supplied initial guesses and \texttt{scipy.optimize.least\_squares} (\texttt{method='lm'}, $\mathrm{xtol} = \mathrm{ftol} = 10^{-13}$) solved $(\phi_i, \phi_j, m_3)$ simultaneously for $\mathbf r_i - \mathbf r_j = 0$, followed by fixed-orbit LM refinement of phases on converged Newton MS orbits ($\mathrm{xtol} = \mathrm{ftol} = 10^{-14}$) and independent verification by a single DOP853 integration from $X[0]$ ($\mathrm{rtol} = 10^{-13}$, $\mathrm{atol} = 10^{-15}$, $\mathrm{max\_step} = T/2000$). Every root is strictly interior to its corridor and distinct ($8$ distinct roots per cluster). Per-root local jump signs are assigned under one common orientation convention (\texttt{sign\_conv}) aligned with the independently measured outer integer jump, and root locations ($m_3^*$), phases, and angles are high-precision numerical root outputs (maximum curve residual $4.900\times10^{-10}$) rather than interval-arithmetic proofs; the net integer jumps $+8$ and $-8$ themselves are independently measured on envelope-certified ($\mathrm{lb}>0$) ultra-fine polyline links over brackets enclosing all $8$ roots per cluster. "
    rf"\textbf{{Cluster (1,2) ($Lk_{{12}}$ $44 \to 52$):}} $m_3^*$ mean ${CR12['m3_star_mean']:.16f}$, range $[{CR12['m3_star_min']:.16f}, {CR12['m3_star_max']:.16f}]$ (spread ${CR12['m3_star_spread']:.3e}$, tightly clustered near $1.003242166$); phase lag $= {abs(CR12['phase_lag_abs_cycles']):.8f}$ cycles; transverse tangent angle range $[{CR12['tangent_angle_deg_min']:.6f}^\circ, {CR12['tangent_angle_deg_max']:.6f}^\circ]$; minimum simultaneous inter-star separation at the crossing instants $\ge {CR12['simultaneous_min_dist_all_pairs_min']:.6f}$ (minimum on the reconnected pair itself $\ge {CR12['simultaneous_min_dist_pair_min']:.6f}$); maximum curve-point residual infinity norm ${CR12['max_curve_point_res_inf']:.3e}$ and maximum MS seam residual ${CR12['max_ms_seam_res_inf']:.3e}$. "
    rf"\textbf{{Cluster (2,3) ($Lk_{{23}}$ $52 \to 44$):}} $m_3^*$ mean ${CR23['m3_star_mean']:.16f}$, range $[{CR23['m3_star_min']:.16f}, {CR23['m3_star_max']:.16f}]$ (spread ${CR23['m3_star_spread']:.3e}$); phase lag $= {abs(CR23['phase_lag_abs_cycles']):.8f}$ cycles; tangent angle $[{CR23['tangent_angle_deg_min']:.6f}^\circ, {CR23['tangent_angle_deg_max']:.6f}^\circ]$; minimum simultaneous star gap $\ge {CR23['simultaneous_min_dist_all_pairs_min']:.6f}$ (pair gap $\ge {CR23['simultaneous_min_dist_pair_min']:.6f}$); max curve residual ${CR23['max_curve_point_res_inf']:.3e}$ and MS seam residual ${CR23['max_ms_seam_res_inf']:.3e}$. "
    r"\textbf{Local jump signs and orientation convention:} central differences of the curve-offset vector with respect to $m_3$ at fixed phases ($\varepsilon_m = 10^{-7}$) give $\mathbf d = \partial(\mathbf r_i - \mathbf r_j)/\partial m_3$ and determinant $\det(T_i, T_j, \mathbf d)$ with raw signs $+1$ at all $8$ roots of pair $(1,2)$ and $-1$ at all $8$ roots of pair $(2,3)$ (matching Lk jumps $+1$ and $-1$ column by column). For completeness, in code the common orientation factor \texttt{sign\_conv} is chosen as $+1$ if the raw determinant-sign sum already equals the independently measured outer integer jump, $-1$ if its negative does (and $0$, refusing decomposition, otherwise); here \texttt{sign\_conv} $= +1$ for both clusters and $\sum_k \Delta Lk_k = +8$ and $-8$, respectively. "
    rf"\textbf{{Independent ultra-fine polygon brackets ($\mathrm{{tol}} = 5\times10^{{-9}}$):}} exact scanline linking integers \texttt{{poly\_lk\_exact}} were computed on ultra-fine \texttt{{orbit\_polyline\_fast}} polylines and accepted as $L_{{\mathrm{{cert}}}}$ only when the envelope lower bound satisfies $\mathrm{{lb}} > 0$. For brackets $[\min(m_3^*) - \delta, \max(m_3^*) + \delta]$ enclosing all $8$ roots per cluster: at $\delta = 10^{{-6}}$ (pair 12: {_sand_str(CR12, 'sandwich_1em6_left', 'sandwich_1em6_right')}, jump ${CR12['sandwich_jump_1em6']:+d}$; pair 23: {_sand_str(CR23, 'sandwich_1em6_left', 'sandwich_1em6_right')}, jump ${CR23['sandwich_jump_1em6']:+d}$); at $\delta = 3\times10^{{-6}}$ (pair 12: {_sand_str(CR12, 'sandwich_3em6_left', 'sandwich_3em6_right')}, jump ${CR12['sandwich_jump_3em6']:+d}$; pair 23: {_sand_str(CR23, 'sandwich_3em6_left', 'sandwich_3em6_right')}, jump ${CR23['sandwich_jump_3em6']:+d}$). Both ultra-fine bracket scales reproduce the net integer jump $+8$ and $-8$ independently of the root solver, and match the net plateau changes $44 \to 52$ and $52 \to 44$. "
    rf"\textbf{{Coarse staircase contrast:}} an envelope-gated staircase over $75$ interior evaluations inside the corridor brackets yields a resolved polygon integer on ${CR12['certified_staircase_n_certified_inside']}/{CR12['certified_staircase_n_total_inside']}$ evaluations for pair (1,2) and ${CR23['certified_staircase_n_certified_inside']}/{CR23['certified_staircase_n_total_inside']}$ for pair (2,3) (values restricted to $\{{{CR12['certified_staircase_L_values_inside'][0]}, {CR12['certified_staircase_L_values_inside'][1]}\}}$, i.e., plateau integers only, whereas the ${CR12['certified_staircase_n_total_inside'] - CR12['certified_staircase_n_certified_inside']}$ unresolved staircase evaluations for pair (1,2) fall in near-contact polyline bands where $\mathrm{{lb}} \le 0$ or projection gates refuse). Hence the coarse polyline staircase alone sees discrete plateau values separated by unresolved gaps---never spurious intermediate plateau integers---while the ultra-fine brackets with $\mathrm{{lb}} > 0$ bridge cleanly from left plateau to right plateau and measure the full jump directly. "
    rf"\textbf{{Branch smoothness and non-singularity context (41-point continuation across each corridor):}} stepping uniformly across each saved corridor bracket $[m_{{\mathrm{{lo}}}}, m_{{\mathrm{{hi}}}}]$ with $41$ mass points and \texttt{{solve\_periodic\_ms}} ($K_u = 32$, $\mathrm{{max\_iter}} = 30$, $\mathrm{{tol}} = 10^{{-12}}$, work budget $300{{,}}000$, warm-started from the previous converged shooting vector) converged on ${b_c12['n_ms_converged_rn_lt_1em10']}/{b_c12['n_points']}$ points for pair (1,2) and ${b_c23['n_ms_converged_rn_lt_1em10']}/{b_c23['n_points']}$ for pair (2,3), with maximum residuals ${b_c12['max_rn_ms']:.3e}$ and ${b_c23['max_rn_ms']:.3e}$, maximum step-to-step position changes $\|\Delta u\|_\infty$ of ${b_c12['max_step_du_inf']:.3e}$ and ${b_c23['max_step_du_inf']:.3e}$, and maximum relative period changes $\Delta T/T$ of ${b_c12['max_step_dT_rel']:.3e}$ and ${b_c23['max_step_dT_rel']:.3e}$ ($T$ monotone on both branches). Together with positive equal-time star gaps, smooth non-singular MS continuation through the corridor supports transverse curve-crossing reconnection rather than branch collision or fold termination. These continuation smoothness diagnostics are high-precision numerical checks, not interval-arithmetic proofs. Adjacent-root spacings: the minimum gap between consecutive sorted $m_3^*$ roots is ${sci_tex(min_dm12, 2)}$ for pair (1,2) and ${sci_tex(min_dm23, 2)}$ for pair (2,3), with {sum(_m23_sorted[i+1] - _m23_sorted[i] < 2.5e-12 for i in range(7))} adjacent-root gaps below $2.5\times10^{{-12}}$; this ultra-fine root spacing explains why coarse mass-grid staircases miss them and why 12 decimals are shown in column 2. Source: \texttt{{ci0\_final\_certified\_crossings.json}} and \texttt{{branch\_continuity\_audit.json}}."
)


A(add_tabx(
    'ci0_exact_crossings',
    r'All $16$ high-precision numerical space-curve crossing roots along interval $ci = 0$ (eight roots for pair $(1,2)$ with $Lk_{12}$ jump $+1$ each and eight roots for pair $(2,3)$ with $Lk_{23}$ jump $-1$ each), computed on polished Newton multiple-shooting orbits and independently verified on single DOP853 flows ($\mathrm{rtol} = 10^{-13}$, $\mathrm{atol} = 10^{-15}$). Columns report pair and root index, crossing mass $m_3^*$ (12 decimals; full 16-decimal range and cluster means in the note below), absolute phase lag $|\Delta\phi|$ in cycles, crossing point coordinates $x, y, z$ (5 decimals each, in separate columns), max curve-point residual, and local linking jump $\Delta Lk$. The acute tangent angle between curve tangents is constant within each cluster to six decimals: $85.963203^\circ$ for all eight pair (1,2) roots and $85.951783^\circ$ for all eight pair (2,3) roots.',
    'C C C C C C C C',
    [r'Pair, root', r'$m_3^*$', r'$|\Delta\phi|$ (cycles)', r'$x$', r'$y$', r'$z$', r'Curve residual', r'$\Delta Lk$'],
    cross_rows, 8,
    note=s27_note,
    font=r'\scriptsize',
    tabcolsep='2.5pt',
))


# Exploratory conditional rank sensitivity table (Table S28)
ve12_s = ves12
ve13_s = ves13
s12_by_m3 = {round(float(r['m3']), 6): r for r in ve12_s['strata']}
s13_by_m3 = {round(float(r['m3']), 6): r for r in ve13_s['strata']}
assert len(s12_by_m3) == 17 and len(s13_by_m3) == 17
u_m3 = sorted(set(s12_by_m3.keys()) | set(s13_by_m3.keys()))
assert len(u_m3) == 18 and 1.0 in u_m3
loo13_by_m3 = {round(float(r['m3_dropped']), 6): r for r in ve13_s['leave_one_stratum_out']}
loo12_by_m3 = {round(float(r['m3_dropped']), 6): r for r in ve12_s['leave_one_stratum_out']}
assert len(loo12_by_m3) == 17 and len(loo13_by_m3) == 17
loo07_13 = [r for r in ve13_s['loo_drops_with_p_ge_0_05'] if abs(r['m3_dropped'] - 0.7) < 1e-9][0]
assert len(ve13_s['loo_drops_with_p_ge_0_05']) == 2 and abs(ves13['loo_drops_with_p_ge_0_05'][0]['m3_dropped'] - 0.7) < 1e-9

def _nz_cnt(mv, st, okc, lc):
    sub = C[(C['m3'].round(4) == mv) & (C['stability'] == st) & (C[okc].fillna(False).astype(bool))]
    return int((sub[lc].astype(float) != 0).sum()), int(len(sub))

assert _nz_cnt(1.9, 'S', 'ok12', 'L12') == (0, 19) and _nz_cnt(1.9, 'U', 'ok12', 'L12') == (25, 108)
assert _nz_cnt(0.3, 'S', 'ok13', 'L13') == (0, 10)
assert all(_nz_cnt(mv, 'S', 'ok13', 'L13')[0] == 0 for mv in (0.1, 0.2, 0.3))

def _plab(p):
    return f'{p:.3f}' if p >= 0.001 else f'{p:.1e}'.replace('e-0', 'e-').replace('e+0', 'e')

ve_rows = []
for m3k in u_m3:
    if m3k in s12_by_m3:
        r12 = s12_by_m3[m3k]
        l12 = loo12_by_m3[m3k]
        assert l12['n_strata_used'] == 16
        c12 = [f"{r12['n_S']}/{r12['n_U']}", f"{r12['cliffs_delta']:+.3f}", f"{l12['z']:+.2f} ({_plab(l12['p'])})"]
    else:
        c12 = [r'--', r'--', r'--']
    if m3k in s13_by_m3:
        r13 = s13_by_m3[m3k]
        l13 = loo13_by_m3[m3k]
        assert l13['n_strata_used'] == 16
        c13 = [f"{r13['n_S']}/{r13['n_U']}", f"{r13['cliffs_delta']:+.3f}", f"{l13['z']:+.2f} ({_plab(l13['p'])})"]
    else:
        c13 = [r'--', r'--', r'--']
    ve_rows.append([f'{m3k:.1f}'] + c12 + c13)

A(r'\clearpage' + '\n')
A(add_tabx(
    've_heterogeneity',
    r'Conditional $|Lk|$ amplitude analysis on non-zero resolved orbits: stratum Cliff $\delta$ (S minus U; positive = larger in S) and leave-one-stratum-out (LOO) van Elteren normal scores test. A mass slice enters a given pair iff both S and U have at least one non-zero resolved value on that pair ($17$ slices per pair, differing between pairs); dashes mark slices excluded from that 17-stratum analysis. Each LOO cell omits the mass slice in column $m_3$ (leaving $16$ analyzed strata for that pair) and reports LOO $z$ (two-sided $P$).',
    'C C C C C C C',
    [r'$m_3$', r'(1,2) $n_S/n_U$', r'(1,2) $\delta$', r'(1,2) LOO $z$ ($P$)', r'(1,3) $n_S/n_U$', r'(1,3) $\delta$', r'(1,3) LOO $z$ ($P$)'],
    ve_rows, 7,
    note=(
        rf"Conditional amplitude analysis on non-zero resolved linking uses van Elteren normal scores over $17$ mass strata per pair; BH $q_{{m=2}}$ values belong to the two-member conditional amplitude family ($m = 2$). Pair (1,2) includes $m_3 \in [0.3, 1.8] \cup \{{2.0\}}$ ($17$ strata; $m_3=0.1, 0.2$ have $n_S = 0$ pair-resolved S orbits, and $m_3 = 1.9$ has $19$ pair-resolved S orbits of which $0$ have non-zero $Lk_{{12}}$). Pair (1,3) includes $m_3 \in [0.4, 2.0]$ ($17$ strata; $m_3 = 0.1, 0.2, 0.3$ all have zero non-zero $Lk_{{13}}$ in S, at counts $0/2, 0/5, 0/10$). All LOO summary statistics below are computed over the 17 included strata of each pair separately (rows where its columns are non-dash), not over the $18$-row union. "
        rf"On its $17$ strata (van Elteren weights $w_h = 1/(N_h+1)$ with pooled average ranks centered within each stratum), $Lk_{{12}}$ gives $z = {ve12_s['full_ve_z']:.3f}$ ($P = {ve12_s['full_ve_p']:.4e}$, $\delta_w = {ve12_s['pair_count_weighted_delta_w_full']:+.4f}$), stratum Cliff $\delta$ is positive in {ve12_s['n_strata_delta_positive']} and negative in {ve12_s['n_strata_delta_negative']} strata (range $[{ve12_s['strata_cliffs_delta_min']:+.3f}, {ve12_s['strata_cliffs_delta_max']:+.3f}]$), and removing $m_3=1.0$ ($n_S={ve12_s['m3_1_stratum']['n_S']}$, $n_U={ve12_s['m3_1_stratum']['n_U']}$) reduces the test to $z = {ve12_s['leave_out_m3_1']['z']:+.3f}$ ($P = {ve12_s['leave_out_m3_1']['p']:.4f}$, $\delta_w = {ve12_s['leave_out_m3_1']['delta_w']:+.4f}$). Over all $17$ leave-one-out deletions of $Lk_{{12}}$ strata, LOO $z$ spans $[{ve12_s['loo_z_min']:+.3f}, {ve12_s['loo_z_max']:+.3f}]$, $P$ spans $[{ve12_s['loo_p_min']:.2e}, {ve12_s['loo_p_max']:.4f}]$, and $P<0.05$ in {ve12_s['loo_n_p_lt_0_05']}/17 deletions (only dropping $m_3 = 1.0$ fails). The $m_3=1$ stratum supplies {100*ve12_s['m3_1_stratum']['fraction_of_net_weighted_u_contrib']:.1f}\% of the net weighted centered rank-sum numerator (the other 16 strata sum to $+{ve12_s['m3_1_stratum']['weighted_u_contrib_sum_excluding_m3_1']:.3f}$ against net total ${ve12_s['m3_1_stratum']['net_weighted_u_contrib_all_strata']:.3f}$). "
        rf"For $Lk_{{13}}$, all-strata van Elteren gives $z = {ve13_s['full_ve_z']:.3f}$ ($P = {ve13_s['full_ve_p']:.4e}$, $\delta_w = {ve13_s['pair_count_weighted_delta_w_full']:+.4f}$), yet stratum Cliff $\delta$ is negative in {ve13_s['n_strata_delta_negative']} of its $17$ strata and positive in only {ve13_s['n_strata_delta_positive']} (range $[{ve13_s['strata_cliffs_delta_min']:+.3f}, {ve13_s['strata_cliffs_delta_max']:+.3f}]$). Its $m_3=1$ stratum ($n_S={ve13_s['m3_1_stratum']['n_S']}$, $n_U={ve13_s['m3_1_stratum']['n_U']}$, $\delta = {ve13_s['m3_1_stratum']['cliffs_delta']:+.4f}$) contributes {100*ve13_s['m3_1_stratum']['fraction_of_net_weighted_u_contrib']:.1f}\% of the net numerator while the other 16 strata sum to ${ve13_s['m3_1_stratum']['weighted_u_contrib_sum_excluding_m3_1']:.3f}$ (net total ${ve13_s['m3_1_stratum']['net_weighted_u_contrib_all_strata']:.3f}$). Removing $m_3=1.0$ reverses $z$ to {ve13_s['leave_out_m3_1']['z']:+.3f} ($P = {ve13_s['leave_out_m3_1']['p']:.4f}$, $\delta_w = {ve13_s['leave_out_m3_1']['delta_w']:+.4f}$), and removing $m_3=0.7$ also gives $P = {loo07_13['p']:.4f} \ge 0.05$ ({ve13_s['loo_n_p_lt_0_05']}/17 deletions have $P<0.05$; LOO $z$ range $[{ve13_s['loo_z_min']:+.3f}, {ve13_s['loo_z_max']:+.3f}]$, $P$ range $[{ve13_s['loo_p_min']:.4f}, {ve13_s['loo_p_max']:.4f}]$). Unstratified conditional Mann--Whitney on $Lk_{{13}}$ is itself non-significant ($P = 0.6335$, Cliff $\delta = +0.0138$). Conditioning on non-zero linking isolates prevalence as the mass-invariant carrier of the stability effect: non-zero prevalence is lower in S across mass strata (Table~\ref{{tab:strat_m3_Lk}}), whereas conditional non-zero amplitudes vary in sign across strata and concentrate their net rank contribution at $m_3 = 1$. Source: rev2\_stats\_checks.json (van\_Elteren\_exploratory\_sensitivity) and census\_full.parquet; full-precision LOO values including $\delta_w$ are recorded in that JSON."
    ),
    font=r'\scriptsize',
    tabcolsep='2pt',
    placement='!htbp',
))

A(r'\clearpage' + '\n')

import si_fig_captions as _sfcap
A(_sfcap.supp_figs_tex(C, FIN))

A(r'\end{document}' + '\n')

_fig_rel = os.path.relpath(FIG_DIR, BUILD).replace(os.sep, '/') + '/'
for _i, _ln in enumerate(L):
    if '@FIGDIR@' in _ln:
        L[_i] = _ln.replace('@FIGDIR@', _fig_rel)
_raw_tex = ''.join(L)
def _sci_repl(m):
    mant = m.group(1)
    exp_i = int(m.group(3))
    sgn = '-' if m.group(2) == '-' else ''
    return r'\ensuremath{' + mant + r' \times 10^{' + f'{sgn}{exp_i}' + '}}'
_parts_tex = re.split(r'(\\texttt\{[^{}]*\})', _raw_tex)
for _pi in range(0, len(_parts_tex), 2):
    _parts_tex[_pi] = re.sub(r'(?<![\w.])(\d+\.\d+)e([+-])(\d+)', _sci_repl, _parts_tex[_pi])
_raw_tex = ''.join(_parts_tex)

for _us, _lr in [('₁₂', r'\ensuremath{{}_{12}}'), ('₁₃', r'\ensuremath{{}_{13}}'), ('₂₃', r'\ensuremath{{}_{23}}'),
                 ('₁', r'\ensuremath{{}_{1}}'), ('₂', r'\ensuremath{{}_{2}}'), ('₃', r'\ensuremath{{}_{3}}')]:
    _raw_tex = _raw_tex.replace(_us, _lr)
assert not any('一' <= ch <= '鿿' for ch in _raw_tex), 'Chinese characters in tex'
tex_path = os.path.join(BUILD, 'Supplementary_Material.tex')
with open(tex_path, 'w', encoding='utf-8') as f:
    f.write(_raw_tex)

_val_p = os.path.join(HERE, 'si_tex_validator.py')
exec(compile(open(_val_p, encoding='utf-8').read(), _val_p, 'exec'))

# Hard pre-compile text checks on .tex source
tex_txt = open(tex_path, encoding='utf-8').read()
assert '-999999' not in tex_txt and '−999999' not in tex_txt, 'sentinel found in tex!'
assert 'n.c.' not in tex_txt, 'legacy abbreviation found in tex!'
assert 'pre-specified' not in tex_txt and 'Pre-specified' not in tex_txt, 'prespecified hyphenated term found in tex!'
assert '0009-0004-1827-0441' not in tex_txt and 'exact_gauss_lk' not in tex_txt
assert '[INSERT_GITHUB_REPOSITORY_URL]' not in tex_txt and 'github.com/ShengyaoZheng/spatial-link-topology-three-body' not in tex_txt
assert '<code>' not in tex_txt and '</code>' not in tex_txt, 'HTML code tag leaked into tex!'
assert 'x_m_ok' not in tex_txt
for bd in BAD_DOIS:
    assert bd not in tex_txt, f'bad DOI in tex: {bd}'
assert '倪' not in tex_txt and '导师' not in tex_txt

# Compile pdflatex multiple passes until labels settle
env = dict(os.environ)
env['TEXINPUTS'] = os.pathsep.join([BUILD, FIG_DIR, ''])
prev_labels = None
for ext_name in ('.aux', '.out', '.toc'):
    _ap = os.path.join(BUILD, 'Supplementary_Material' + ext_name)
    if os.path.exists(_ap): os.remove(_ap)
for it in range(4):
    p = subprocess.run(
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-output-directory', BUILD, tex_path],
        cwd=BUILD, env=env, capture_output=True, encoding='utf-8', errors='replace', timeout=600,
    )
    log_txt = ''
    log_path = os.path.join(BUILD, 'Supplementary_Material.log')
    if os.path.exists(log_path):
        log_txt = open(log_path, encoding='utf-8', errors='replace').read()
    print(f'pdflatex pass {it+1}: returncode={p.returncode}')
    if p.returncode != 0:
        tail = (p.stdout + '\n' + log_txt)[-12000:]
        print('COMPILE ERROR TAIL:\n', tail)
        raise RuntimeError('pdflatex failed on pass ' + str(it + 1))
    aux_path = os.path.join(BUILD, 'Supplementary_Material.aux')
    aux_txt = open(aux_path, encoding='utf-8').read()
    import hashlib
    h = hashlib.md5(aux_txt.encode('utf-8')).hexdigest()
    if prev_labels is not None and h == prev_labels:
        break
    prev_labels = h

assert os.path.exists(os.path.join(BUILD, 'Supplementary_Material.pdf'))
assert 'Label(s) may have changed' not in log_txt, 'labels still changing after final pass'

# Scan log for real errors and large overfull hboxes
for bad_pat in ['LaTeX Error', 'Undefined control sequence', 'Emergency stop', 'Fatal error', 'Reference `', 'Citation `']:
    assert bad_pat not in log_txt, f'bad log pattern: {bad_pat}'
# check undefined references explicit
assert 'undefined references' not in log_txt.lower() or 'There were undefined references' not in log_txt

import re as _re
overfulls = []
for m in _re.finditer(r'Overfull \\hbox \(([0-9.]+)pt\)([^\n]*)', log_txt):
    pts = float(m.group(1))
    if pts > 15.0:
        overfulls.append((pts, m.group(2)[:160]))
print(f'Overfull hbox >15pt count: {len(overfulls)}')
assert len(overfulls) == 0, f'Overfull hbox >15pt detected: {overfulls[:5]}'
for ov in overfulls[:25]:
    print('  OVERFULL:', ov)

# Parse .aux labels into table label map
label_map_raw = {}
for m in _re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]*)\}', aux_txt):
    label_map_raw[m.group(1)] = m.group(2)

missing_labels = [k for k in TABLE_LABELS if f'tab:{k}' not in label_map_raw]
assert not missing_labels, f'missing table labels in aux: {missing_labels}'

tab_map = {}
for k in TABLE_LABELS:
    v = label_map_raw[f'tab:{k}']
    assert v.startswith('S') and v[1:].isdigit(), (k, v)
    tab_map[k] = v

nums = [int(v[1:]) for v in tab_map.values()]
assert nums[0] == 5 and nums == list(range(5, 5 + len(TABLE_LABELS))), f'table numbering not contiguous from S5: {nums}'
assert len(tab_map) == len(TABLE_LABELS) == 24, f'expected 24 SI tables, got {len(tab_map)}'
assert tab_map['chen_summary'] == 'S21' and tab_map['ci0_exact_crossings'] == 'S27' and tab_map['ve_heterogeneity'] == 'S28', tab_map

# Build dictionary keyed by both short key and tab:key for convenience; manuscript script uses short keys
with open(os.path.join(OUT_ROOT, 'si_label_map.json'), 'w', encoding='utf-8') as f:
    json.dump(tab_map, f, indent=2, ensure_ascii=False)
if not STANDALONE:
    with open(os.path.join(FIN, 'si_label_map.json'), 'w', encoding='utf-8') as f:
        json.dump(tab_map, f, indent=2, ensure_ascii=False)
print('SI label map saved. First 10:', list(tab_map.items())[:10], 'total tables:', len(tab_map))

# Copy deliverables into submission_files
import shutil
shutil.copyfile(os.path.join(BUILD, 'Supplementary_Material.pdf'), os.path.join(SUB, 'Supplementary_Material.pdf'))
if not STANDALONE:
    shutil.copyfile(os.path.join(BUILD, 'Supplementary_Material.pdf'), os.path.join(FIN, 'Supplementary_Material.pdf'))
si_fig_srcs = [
    ('FigS1_census_slices_and_records.pdf', 'FigS1.pdf'),
    ('FigS2_delayed_close_pass_geometry.pdf', 'FigS2.pdf'),
    ('FigS3_additional_words_and_pair_disagreement.pdf', 'FigS3.pdf'),
]
for src_n, dst_n in si_fig_srcs:
    shutil.copyfile(os.path.join(FIG_DIR, src_n), os.path.join(SUB, dst_n))

# Verify PDF pages and text hygiene using pdftotext
pdf_out = os.path.join(SUB, 'Supplementary_Material.pdf')
pt = subprocess.run(['pdftotext', pdf_out, '-'], capture_output=True, encoding='utf-8', errors='replace')
if pt.returncode == 0:
    ptxt = pt.stdout
    assert '-999999' not in ptxt and '−999999' not in ptxt
    for bd in BAD_DOIS:
        assert bd not in ptxt, f'bad DOI in PDF text: {bd}'
    print('PDF pdftotext length chars:', len(ptxt))
else:
    print('pdftotext not available, skipping PDF text scan:', pt.stderr[:200])
print('SI BUILD COMPLETED SUCCESSFULLY. PDF size bytes:', os.path.getsize(pdf_out))
