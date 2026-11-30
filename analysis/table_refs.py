"""LaTeX table: nRMSE of PSPC, the physics-structured references and the best data-driven baseline per group and
transfer, zero-shot and after one day of recalibration."""
import os, json, glob, sys, os
import numpy as np, pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
B = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
     'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
R = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec']
COLS = ['PSPC'] + R
G = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
FS_BASE = ['TabPFN-v2', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']


def load(pats, keys):
    rows = []
    for p in pats:
        for fn in sorted(glob.glob(os.path.join(RES, p))):
            for line in open(fn):
                r = json.loads(line)
                if r.get('status') == 'ok':
                    rows.append({k: r.get(k) for k in keys})
    return pd.DataFrame(rows)


def merge_fewshot(fs_main, fs_refg):
    """Use the Cp-scale recalibration of the Cp references (fewshot_refg) in place of their affine recalibration."""
    cpr = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT']
    if fs_refg is None or len(fs_refg) == 0:
        return fs_main
    keep = ~(fs_main['method'].isin(cpr) & (fs_main['regime'] == 'recal'))
    add = fs_refg[fs_refg['method'].isin(cpr) & (fs_refg['regime'] == 'recal')]
    return pd.concat([fs_main[keep], add], ignore_index=True)


m = load(['main_s*.jsonl', 'newsite_s*.jsonl'], ['task', 'seed', 'method', 'nrmse'])
tm = m.groupby(['task', 'method'])['nrmse'].mean().unstack()
fs = merge_fewshot(load(['fewshot_s[0-9].jsonl', 'fewshot_sd.jsonl'], ['task', 'seed', 'days', 'regime', 'method', 'nrmse']),
                   load(['fewshot_refg.jsonl'], ['task', 'seed', 'days', 'regime', 'method', 'nrmse']))
r1 = fs[(fs['regime'] == 'recal') & (fs['days'] == 1)].groupby(['task', 'method'])['nrmse'].mean().unstack() if len(fs) else None
ARW = r'$\to$'


def fmt(v, best):
    s = f'{v:.4f}'
    return r'\textbf{' + s + '}' if s == f'{best:.4f}' else s


lines = []
lines.append(r'\begin{tabular}{@{}lcccccccc@{}}')
lines.append(r'\toprule')
lines.append(r' & \multicolumn{6}{c}{Zero-shot or trained on the farm} & \multicolumn{2}{c}{One day of recalibration} \\')
lines.append(r'\cmidrule(lr){2-7}\cmidrule(lr){8-9}')
lines.append(r'Task & PSPC & Cp bins & Cp spline & Cp GBDT & Saint-Drenan & Best baseline & PSPC & Best other \\')
lines.append(r'\midrule')
for g, gl in [('ID', 'Within a farm (6 tasks)'), ('Season', 'Seasonal shift (3 tasks)'), ('Extrap', 'Extrapolation (3 tasks)')]:
    ts = [t for t in tm.index if G[t.split('-')[-1]] == g]
    vals = {c: tm.loc[ts, c].mean() for c in COLS}
    bb = tm.loc[ts, B].min(axis=1).mean()
    best = min(min(vals.values()), bb)
    lines.append(gl + ' & ' + ' & '.join(fmt(vals[c], best) for c in COLS) + f' & {fmt(bb, best)} & n/a & n/a \\\\')
lines.append(r'\midrule')
order = ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4', 'K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4',
         'A>H-P4']
for i, t in enumerate([t for t in order if t in tm.index]):
    if i == 6:
        lines.append(r'\addlinespace[2pt]')
    vals = {c: tm.loc[t, c] for c in COLS}
    bb = tm.loc[t, B].min()
    best = min(min(vals.values()), bb)
    rc = ''
    if r1 is not None and t in r1.index:
        p = r1.loc[t, 'PSPC']
        oth = r1.loc[t, [c for c in r1.columns if c != 'PSPC']]
        b2 = min(p, oth.min())
        rc = f' & {fmt(p, b2)} & {fmt(oth.min(), b2)}'
    else:
        rc = ' & n/a & n/a'
    lines.append(t[:3].replace('>', ARW) + ' & ' + ' & '.join(fmt(vals[c], best) for c in COLS) + f' & {fmt(bb, best)}{rc} \\\\')
lines.append(r'\midrule')
for name, sel in [('Mean, benchmark transfers', order[:6]), ('Mean, new target farms', order[6:])]:
    ts = [t for t in sel if t in tm.index]
    if not ts:
        continue
    vals = {c: tm.loc[ts, c].mean() for c in COLS}
    bb = tm.loc[ts, B].min(axis=1).mean()
    best = min(min(vals.values()), bb)
    rc = ' & n/a & n/a'
    if r1 is not None:
        tt = [t for t in ts if t in r1.index]
        if tt:
            p = r1.loc[tt, 'PSPC'].mean()
            o = r1.loc[tt, [c for c in r1.columns if c != 'PSPC']].min(axis=1).mean()
            rc = f' & {fmt(p, min(p, o))} & {fmt(o, min(p, o))}'
    lines.append(name + ' & ' + ' & '.join(fmt(vals[c], best) for c in COLS) + f' & {fmt(bb, best)}{rc} \\\\')
lines.append(r'\bottomrule')
lines.append(r'\end{tabular}')
open(os.path.join(OUT, 'table_refs.tex'), 'w').write('\n'.join(lines))
print('\n'.join(lines))
if r1 is not None:
    print('\nrecal 1 d, best other per task:', r1.drop(columns='PSPC').idxmin(axis=1).to_dict())
