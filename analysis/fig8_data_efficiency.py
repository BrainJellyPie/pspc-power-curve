"""Figure 8: data efficiency and commissioning of a new farm (six benchmark transfers)."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
SHOW = ['PSPC', 'TabPFN-v2', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
SHOW_FS = SHOW + ['SD-Spec']
COL7 = dict(COL, CatBoost='#16a34a')
POS = {0: 0, 1: 1, 2: 2, 4: 3, 7: 4, 14: 5}
BENCH = ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']


def load(pat):
    out = []
    for fn in sorted(glob.glob(os.path.join(RES, pat))):
        for line in open(fn):
            r = json.loads(line)
            if r.get('status') == 'ok':
                out.append(r)
    return out


lc = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'n_train', 'method', 'nrmse']} for r in load('lc_s*.jsonl')])
fs = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'days', 'regime', 'method', 'nrmse', 'picp90', 'aep_bias_pct']}
                   for r in load('fewshot_s[0-9].jsonl') + load('fewshot_sd.jsonl')])
fs = fs[fs['task'].isin(BENCH) & fs['method'].isin(SHOW_FS)]
fs['absbias'] = fs['aep_bias_pct'].abs()
setup()
fig = plt.figure(figsize=(10.0, 7.8))
gs = fig.add_gridspec(2, 3, left=0.085, right=0.985, top=0.875, bottom=0.075, hspace=0.5, wspace=0.34)
for k, (tasks, title) in enumerate([(['K-P1', 'A-P1'], 'In-distribution'),
                                    (['K>P-P4', 'P>A-P4'], 'Transfer'),
                                    (['K-P5'], 'Extrapolation')]):
    ax = fig.add_subplot(gs[0, k])
    if len(lc):
        sub = lc[lc['task'].isin(tasks)].groupby(['method', 'n_train'])['nrmse'].mean().unstack('n_train')
        for m in SHOW[::-1]:
            if m in sub.index:
                ax.plot(sub.columns, sub.loc[m], marker='o', ms=3, color=COL7[m], lw=2.4 if m == 'PSPC' else 1.3,
                        label=lab(m))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xticks([250, 500, 1000, 2000, 4000, 8000]); ax.set_xticklabels(['250', '500', '1k', '2k', '4k', '8k'])
        ax.minorticks_off()
        yt = [0.025, 0.03, 0.04, 0.05, 0.07, 0.1]
        lo_, hi_ = ax.get_ylim()
        yt = [v for v in yt if lo_ <= v <= hi_]
        ax.set_yticks(yt); ax.set_yticklabels([f'{v:g}' for v in yt])
    ax.set_xlabel('training records')
    if k == 0:
        ax.set_ylabel('nRMSE (p.u.)')
    panel(ax, 'abc'[k], title, x=-0.03, y=1.10)
    if k == 0:
        h, l = ax.get_legend_handles_labels()
        h, l = h[::-1], l[::-1]
        h.append(plt.Line2D([], [], color=COL7['SD-Spec'], marker='o', ms=3, lw=1.3)); l.append(lab('SD-Spec'))
        fig.legend(h, l, ncol=9, loc='upper center', bbox_to_anchor=(0.5, 0.998), fontsize=10.5, columnspacing=0.9,
                   handletextpad=0.35, handlelength=1.4)

for k, (met, ylab, title) in enumerate([('nrmse', 'nRMSE (p.u.)', 'Error, transfer'),
                                        ('picp90', '90% coverage', 'Coverage, transfer'),
                                        ('absbias', '|energy bias| (%)', 'Energy bias, transfer')]):
    ax = fig.add_subplot(gs[1, k])
    z = fs[fs['regime'] == 'zero'].groupby(['method', 'task'])[met].mean().groupby('method').mean()
    for regime, ls in [('recal', '-'), ('target', '--')]:
        sub = fs[fs['regime'] == regime].groupby(['method', 'days', 'task'])[met].mean().groupby(['method', 'days']).mean().unstack('days')
        for m in SHOW_FS[::-1]:
            if m not in sub.index:
                continue
            if regime == 'target' and m not in ('PSPC', 'TabPFN-v2', 'Logistic5'):
                continue
            if regime == 'recal' and m not in ('PSPC', 'TabPFN-v2', 'XGB+phys', 'SD-Spec'):
                continue
            xs = list(sub.columns); ys = list(sub.loc[m].values)
            if regime == 'recal':
                xs = [0] + xs; ys = [z[m]] + ys
            xs = [POS[x] for x in xs]
            ax.plot(xs, ys, ls=ls, marker='o' if regime == 'recal' else 's', ms=3, color=COL7[m], lw=2.2 if m == 'PSPC' else 1.3)
    if met == 'picp90':
        ax.axhline(0.9, color=INK, ls='--', lw=0.8)
    if met == 'nrmse':
        ax.set_yscale('log'); ax.minorticks_off()
        ax.set_yticks([0.025, 0.03, 0.04, 0.05, 0.07, 0.1]); ax.set_yticklabels(['0.025', '0.03', '0.04', '0.05', '0.07', '0.1'])
    ax.set_xticks(range(6)); ax.set_xticklabels(['0', '1', '2', '4', '7', '14'])
    ax.set_xlabel('days of target records'); ax.set_ylabel(ylab)
    if met == 'absbias':
        h2 = [plt.Line2D([], [], color=INK, ls='-', marker='o', ms=3), plt.Line2D([], [], color=INK, ls='--', marker='s', ms=3)]
        ax.legend(h2, ['recalibrated\nsource model', 'trained on\ntarget records'], loc='upper right', fontsize=10, handlelength=1.8)
    panel(ax, 'def'[k], title, x=-0.03, y=1.10)
fig.savefig(os.path.join(OUT, 'fig8_data_efficiency_commissioning.pdf'))
fig.savefig(os.path.join(OUT, 'fig8_data_efficiency_commissioning.png'), dpi=110)
print('saved')
