"""Benchmark tables of the Supplementary Material (tables_core.tex), with the physics-structured references in a
separate block."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
B = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
     'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
R = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec']
NAME = {'IEC-Bin': 'IEC bins', 'Logistic5': 'Logistic-5', 'WeibullCDF': 'Weibull-CDF', 'ExtraTrees': 'Extra trees',
        'XGB-Mono': 'XGB-mono', 'SplineGAM': 'Spline GAM', 'LGBM-Quantile': 'LGBM-quantile', 'LSTM-hist': 'LSTM',
        'Cp-Bins': 'Cp bins', 'Cp-Spline': 'Cp spline', 'Cp-GBDT': 'Cp GBDT', 'SD-Spec': 'Saint-Drenan'}
G = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
nm = lambda m: NAME.get(m, m)
tl = lambda t: t.replace('-P4', '').replace('>', r'$\to$')
rows = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s*.jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok':
            rows.append({k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'picp90', 'is90', 'aep_bias_pct', 'auc_4',
                                               'learned']})
d = pd.DataFrame(rows)
d['g'] = d['task'].map(lambda t: G[t.split('-')[-1]])
d['absbias'] = d['aep_bias_pct'].abs()
tm = d.groupby(['task', 'method'])['nrmse'].mean().unstack()
out = []


def wrap(caption, label, colspec, header, body, size=r'\scriptsize', sep='3.2pt', pre=''):
    s = [r'\begin{table}[p]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}', size,
         r'\setlength{\tabcolsep}{' + sep + '}', r'\begin{tabular}{' + colspec + '}', r'\toprule'] + ([pre] if pre else []) + \
        [header + r' \\', r'\midrule'] + body + [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    out.append('\n'.join(s))


def nrmse_table(tasks, caption, label):
    body = []
    for blk in (['PSPC'], B, R):
        for m in blk:
            cells = []
            for t in tasks:
                v = tm.loc[t, m]
                best = tm.loc[t, ['PSPC'] + B + R].min()
                cells.append(r'\textbf{%.4f}' % v if round(v, 4) == round(best, 4) else '%.4f' % v)
            body.append(nm(m) + ' & ' + ' & '.join(cells) + r' \\')
        body.append(r'\midrule')
    body = body[:-1]
    wrap(caption, label, '@{}l' + 'c' * len(tasks) + '@{}', 'Method & ' + ' & '.join(tl(t) for t in tasks), body)


nrmse_table(['K-P1', 'P-P1', 'A-P1', 'K-P3', 'P-P3', 'A-P3', 'K-P2', 'P-P2', 'A-P2'],
            'Seed-mean nRMSE of all methods for the in-distribution and seasonal-shift tasks. The last block lists the physics-structured references. Bold values mark the lowest nRMSE of each task.', 'tab:s-nrmse-1')
nrmse_table(['K-P5', 'P-P5', 'A-P5', 'K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4'],
            'Seed-mean nRMSE of all methods for the extrapolation and transfer tasks. The last block lists the physics-structured references. Bold values mark the lowest nRMSE of each task.', 'tab:s-nrmse-2')

# group means of tasks
tgm = d.groupby(['task', 'method'])[['picp90', 'is90', 'absbias', 'auc_4']].mean().reset_index()
tgm['g'] = tgm['task'].map(lambda t: G[t.split('-')[-1]])
gm = tgm.groupby(['g', 'method']).mean(numeric_only=True)
GRP = ['ID', 'Season', 'Extrap', 'Transfer']


def group_table(m1, m2, caption, label, h1, h2, best1, best2, f1, f2):
    body = []
    pool = ['PSPC'] + B + R
    bests1 = {g: (gm.loc[g].loc[pool, m1] - 0.9).abs().idxmin() if best1 == 'cov' else
              (gm.loc[g].loc[pool, m1].idxmin() if best1 == 'min' else gm.loc[g].loc[pool, m1].idxmax()) for g in GRP}
    bests2 = {g: gm.loc[g].loc[pool, m2].idxmin() if best2 == 'min' else gm.loc[g].loc[pool, m2].idxmax() for g in GRP}
    for blk in (['PSPC'], B, R):
        for m in blk:
            c1 = [(r'\textbf{' + f1 % gm.loc[(g, m), m1] + '}') if bests1[g] == m else f1 % gm.loc[(g, m), m1] for g in GRP]
            c2 = [(r'\textbf{' + f2 % gm.loc[(g, m), m2] + '}') if bests2[g] == m else f2 % gm.loc[(g, m), m2] for g in GRP]
            body.append(nm(m) + ' & ' + ' & '.join(c1 + c2) + r' \\')
        body.append(r'\midrule')
    body = body[:-1]
    pre = r' & \multicolumn{4}{c}{' + h1 + r'} & \multicolumn{4}{c}{' + h2 + r'} \\' + '\n' + r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}'
    wrap(caption, label, '@{}lcccccccc@{}', 'Method & ID & Season & Extrap. & Transfer & ID & Season & Extrap. & Transfer', body, pre=pre)


group_table('picp90', 'is90', 'Coverage of the 90\\% bands and interval score of all methods per protocol group, averaged over tasks and seeds. Bold values mark the coverage closest to 0.9 and the lowest interval score of each group.',
            'tab:s-bands', 'Coverage of 90\\% bands', 'Interval score', 'cov', 'min', '%.3f', '%.3f')
group_table('absbias', 'auc_4', 'Absolute energy bias (\\%) and detection AUC for a 4\\% partial-load loss of all methods per protocol group, averaged over tasks and seeds. Bold values mark the lowest bias and the highest AUC of each group.',
            'tab:s-bias-auc', 'Absolute energy bias (\\%)', 'Detection AUC', 'min', 'max', '%.2f', '%.3f')

# Wilcoxon within groups over task-seed pairs, Holm over the compared methods
pv = d.pivot_table(index=['task', 'seed'], columns='method', values='nrmse')
grp = pv.index.get_level_values(0).map(lambda t: G[t.split('-')[-1]])
res = {}
for g in GRP:
    sub = pv[grp == g]
    ps = {m: wilcoxon(sub['PSPC'], sub[m]).pvalue for m in B + R}
    order = sorted(ps, key=ps.get)
    run, adj = 0, {}
    for k, m in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * ps[m])); adj[m] = run
    for m in B + R:
        res[(g, m)] = (int((sub['PSPC'] < sub[m]).sum()), len(sub), adj[m])


def fp(p):
    if p >= 0.001:
        return '%.3f' % p
    e = int(np.floor(np.log10(p))); mnt = p / 10 ** e
    return r'$%.1f\times10^{%d}$' % (mnt, e)


body = []
for blk in (B, R):
    for m in blk:
        body.append(nm(m) + ' & ' + ' & '.join(f'{res[(g, m)][0]}/{res[(g, m)][1]} & {fp(res[(g, m)][2])}' for g in GRP) + r' \\')
    body.append(r'\midrule')
body = body[:-1]
pre = r' & \multicolumn{2}{c}{In-distribution} & \multicolumn{2}{c}{Seasonal shift} & \multicolumn{2}{c}{Extrapolation} & \multicolumn{2}{c}{Transfer} \\' + '\n' + r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}'
wrap('Paired Wilcoxon signed-rank tests of nRMSE between PSPC and each baseline or physics-structured reference within each protocol group, over task and seed pairs, with Holm correction over the 25 compared methods. Each entry gives the number of pairs in which PSPC has the lower nRMSE and the Holm-adjusted $p$ value.',
     'tab:s-wilcoxon', '@{}lcccccccc@{}', r'Method & Lower & $p_{\mathrm{Holm}}$ & Lower & $p_{\mathrm{Holm}}$ & Lower & $p_{\mathrm{Holm}}$ & Lower & $p_{\mathrm{Holm}}$', body, sep='4pt', pre=pre)

# ablation
VAR = [('PSPC-noNondim', r'\makecell{No non-\\dimensional form}'), ('PSPC-noTIconv', r'\makecell{No turbulence\\convolution}'),
       ('PSPC-noResid', r'\makecell{No site\\residual}'), ('PSPC-noDens', r'\makecell{No density\\normalization}'),
       ('PSPC-residAll', r'\makecell{Residual at\\unseen farm}'), ('PSPC-unbounded', r'\makecell{No bound or\\support weight}'),
       ('PSPC-noShape', r'\makecell{No Betz or\\monotonicity}'), ('PSPC-wideCutin', r'\makecell{Wider cut-in\\transition}'),
       ('PSPC-tempW', r'\makecell{Temperature\\support weight}')]
order = ['K-P1', 'P-P1', 'A-P1', 'K-P3', 'P-P3', 'A-P3', 'K-P2', 'P-P2', 'A-P2', 'K-P5', 'P-P5', 'A-P5', 'K>P-P4', 'P>K-P4',
         'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
body = [tl(t) + ' & ' + ' & '.join('%+.1f' % (100 * (tm.loc[t, v] / tm.loc[t, 'PSPC'] - 1)) for v, _ in VAR) + r' \\' for t in order]
wrap('Change in seed-mean nRMSE of each variant relative to PSPC per task (\\%). Positive values mark a higher error than PSPC. The last column is the variant with a support weight that also decays outside the temperature range of the training records.',
     'tab:s-ablation', '@{}l' + 'c' * len(VAR) + '@{}', 'Task & ' + ' & '.join(h for _, h in VAR), body, sep='2.5pt')

# learned parameters
lp = d[(d['method'] == 'PSPC') & d['learned'].notna()].copy()
lp['farm'] = lp['task'].str[0]
body = []
FARM = {'K': 'Kelmarsh', 'P': 'Penmanshiel', 'A': 'Altahullion'}
for f in 'KPA':
    L = pd.DataFrame(list(lp[lp['farm'] == f]['learned']))
    if 'learned_src' in L:
        pass
    L = L[[c for c in ['kappa', 'cp_max', 'v_rated', 'cutin_c', 'cutin_w'] if c in L.columns]]
    body.append(FARM[f] + ' & ' + ' & '.join(f'{L[c].mean():.2f} $\\pm$ {L[c].std():.2f}' for c in L.columns) + r' \\')
open(os.path.join(OUT, 'tables_core.tex'), 'w').write('\n'.join(out))
print(len(out), 'tables;', 'learned rows (check):', body)
