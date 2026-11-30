"""Figure 6: component ablations, learned coefficient curves, learned parameters and sensitivity to four settings."""
import os, json, glob, sys, os, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy.stats import wilcoxon
from figstyle import setup, panel, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
GROUP = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
GL = [('ID', 'In-dist.'), ('Season', 'Season'), ('Extrap', 'Extrap.'), ('Transfer', 'Transfer')]
VAR = [('PSPC-noNondim', 'no non-dimensional form'), ('PSPC-noTIconv', 'no turbulence convolution'),
       ('PSPC-noResid', 'no site residual'), ('PSPC-noDens', 'no density normalization'),
       ('PSPC-residAll', 'residual at unseen farm'), ('PSPC-unbounded', 'no bound or support weight'),
       ('PSPC-noShape', 'no Betz or monotonicity'), ('PSPC-wideCutin', 'wider cut-in transition')]
FARM = {'K': ('Kelmarsh (MM92)', '#0e7490'), 'P': ('Penmanshiel (MM82)', '#be185d'), 'A': ('Altahullion (SWT-1.3)', '#a16207')}
KNOTS = np.arange(1.0, 20.0001, 0.5)

recs = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok' and r['method'].startswith('PSPC'):
            recs.append(r)
d = pd.DataFrame([(r['task'], r['seed'], r['method'], r['nrmse']) for r in recs], columns=['task', 'seed', 'method', 'nrmse'])
pv = d.pivot_table(index=['task', 'seed'], columns='method', values='nrmse')
tm = d.groupby(['task', 'method'])['nrmse'].mean().unstack()

setup()
fig = plt.figure(figsize=(10.0, 7.8))
gs = fig.add_gridspec(1, 2, left=0.225, right=0.975, top=0.925, bottom=0.575, wspace=0.5, width_ratios=[1.15, 1])
gs2 = fig.add_gridspec(1, 2, left=0.085, right=0.975, top=0.435, bottom=0.085, wspace=0.27)

# (a) ablation heat map: mean over tasks of the change of the seed-mean nRMSE, paired Wilcoxon over task and seed pairs
ax = fig.add_subplot(gs[0, 0])
M = np.zeros((len(VAR), len(GL))); txt = [[''] * len(GL) for _ in VAR]
for i, (v, _) in enumerate(VAR):
    for j, (g, _) in enumerate(GL):
        ts = [t for t in tm.index if GROUP[t.split('-')[-1]] == g]
        M[i, j] = 100 * np.mean(tm.loc[ts, v] / tm.loc[ts, 'PSPC'] - 1)
        a, b = pv.loc[ts, v].values, pv.loc[ts, 'PSPC'].values
        if np.allclose(a, b, rtol=0, atol=1e-12):
            txt[i][j] = 'same'; M[i, j] = 0.0
        else:
            p = wilcoxon(a, b).pvalue
            txt[i][j] = f'{M[i, j]:+.1f}' + ('*' if p < 0.05 else '')
cmap = LinearSegmentedColormap.from_list('dv', ['#0f766e', '#99f6e4', '#f8fafc', '#fecdd3', '#be123c'])
im = ax.imshow(np.clip(M, -60, 60), cmap=cmap, norm=TwoSlopeNorm(0, -60, 60), aspect='auto')
for i in range(len(VAR)):
    for j in range(len(GL)):
        s = txt[i][j]
        ax.text(j, i, s, ha='center', va='center', fontsize=11, color='#6b7280' if s == 'same' else INK,
                fontweight='bold' if s.endswith('*') else 'normal', style='italic' if s == 'same' else 'normal')
ax.set_xticks(range(len(GL))); ax.set_xticklabels([g[1] for g in GL], fontsize=11)
ax.set_yticks(range(len(VAR))); ax.set_yticklabels([v[1] for v in VAR], fontsize=11)
ax.tick_params(length=0); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(GL)), minor=True); ax.set_yticks(np.arange(-0.5, len(VAR)), minor=True)
ax.grid(which='minor', color='white', lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label('nRMSE change (%)', fontsize=11); cb.ax.tick_params(labelsize=10.5); cb.outline.set_visible(False)
_p = ax.get_position(); panel(ax, 'a', 'Component ablations', x=(0.02 - _p.x0) / _p.width, y=1.09)

# learned parameters per training farm (within-farm tasks: the model itself; transfer tasks: the source model)
L = []
for r in recs:
    if r['method'] != 'PSPC':
        continue
    t = r['task']
    farm, lp = (t[0], r.get('learned_src') or r.get('learned')) if '>' in t else (t[0], r.get('learned'))
    if lp:
        L.append(dict(farm=farm, kappa=lp['kappa'], cpmax=lp['cp_max_below_rated'], vr=lp['v_rated'], cp=np.array(lp['cp_knots'])))
L = pd.DataFrame(L)

# (b) learned apparent power coefficient curves
ax = fig.add_subplot(gs[0, 1])
ax.axhspan(16 / 27, 0.66, color='#fecdd3', alpha=0.5, lw=0)
ax.axhline(16 / 27, color='#e11d48', ls='--', lw=1.4)
ax.text(19.6, 16 / 27 + 0.008, 'Betz limit 16/27', ha='right', va='bottom', fontsize=10.5, color='#e11d48')
for f, (fl, c) in FARM.items():
    s = L[L['farm'] == f]
    C = np.vstack(s['cp'].values)
    med, lo, hi = np.median(C, 0), np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0)
    vr = float(np.median(s['vr']))
    inr = KNOTS <= vr
    ax.fill_between(KNOTS[inr], lo[inr], hi[inr], color=c, alpha=0.2, lw=0)
    ax.plot(KNOTS[inr], med[inr], color=c, lw=2.4, label=fl)
    ax.plot(KNOTS[~inr | (KNOTS == KNOTS[inr][-1])], med[~inr | (KNOTS == KNOTS[inr][-1])], color=c, lw=1.6, ls=':')
    ax.plot([vr], [np.interp(vr, KNOTS, med)], marker='v', ms=9, color=c, mec='white', mew=0.8, zorder=5)
ax.set_xlim(1, 19.8); ax.set_ylim(0, 0.66)
ax.set_xlabel('$v_n$ (m/s)'); ax.set_ylabel('apparent $C_p$')
ax.legend(loc='lower center', fontsize=10.5, handlelength=1.4)
panel(ax, 'b', 'Learned power coefficient', x=-0.03, y=1.09)

# (c) learned turbulence scale against the maximum apparent coefficient
ax = fig.add_subplot(gs2[0, 0])
for f, (fl, c) in FARM.items():
    s = L[L['farm'] == f]
    ax.scatter(s['kappa'], s['cpmax'], s=26, color=c, alpha=0.6, lw=0.4, edgecolor='white')
    ax.scatter([s['kappa'].median()], [s['cpmax'].median()], s=230, marker='*', color=c, edgecolor=INK, lw=0.8, zorder=5)
    dy = {'K': 0.016, 'P': -0.012, 'A': 0.012}[f]
    ax.text(s['kappa'].median() + (0.0 if f != 'P' else -0.1), s['cpmax'].median() + dy, fl.split(' ')[0], ha='center',
            va='bottom' if dy > 0 else 'top', fontsize=11.5, color=c, fontweight='bold')
ax.axvline(1.0, color=INK, ls='--', lw=0.9)
ax.text(1.01, 0.02, 'IEC $\\kappa$ = 1', transform=ax.get_xaxis_transform(), fontsize=10.5, color=INK)
ax.set_xlabel('learned turbulence scale $\\kappa$'); ax.set_ylabel('maximum apparent $C_p$')
panel(ax, 'c', 'Learned parameters per farm', x=-0.03, y=1.09)

# (d) sensitivity to four settings (one at a time, 5 seeds)
ax = fig.add_subplot(gs2[0, 1])
SET = [('knot_h=0.25', '$\\Delta\\xi$\n0.25'), ('knot_h=1.0', '$\\Delta\\xi$\n1'), ('lam2=0.003', '$\\lambda_2$\n/10'),
       ('lam2=0.3', '$\\lambda_2$\n$\\times$10'), ('B=0.05', '$B$\n0.05'), ('B=0.2', '$B$\n0.2'), ('gh_n=5', '$J$\n5'), ('gh_n=21', '$J$\n21')]
TCOL = {'K-P1': '#0891b2', 'P-P3': '#155e75', 'A-P1': '#22d3ee', 'K>P-P4': '#059669', 'P>A-P4': '#34d399', 'K-P5': '#d97706'}
sens = []
for fn in sorted(glob.glob(os.path.join(RES, 'sens_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok':
            sens.append((r['task'], r['seed'], r['config'], r['nrmse']))
S = pd.DataFrame(sens, columns=['task', 'seed', 'config', 'nrmse'])
sm = S.groupby(['task', 'config'])['nrmse'].mean().unstack()
ch = 100 * (sm.drop(columns='default').div(sm['default'], axis=0) - 1)
ax.axhspan(-2, 2, color='#ede9fe', lw=0)
ax.axhline(0, color=INK, lw=0.9)
for k, (cfg, _) in enumerate(SET):
    vals = ch[cfg]
    for j, (t, v) in enumerate(vals.items()):
        ax.scatter(k + (j - 2.5) * 0.07, v, s=34, color=TCOL[t], edgecolor='white', lw=0.5, zorder=3,
                   label=t.replace('>', '→').replace('-P4', '') if k == 0 else None)
    ax.plot([k - 0.3, k + 0.3], [vals.median()] * 2, color=INK, lw=2.6, zorder=4)
ax.set_xticks(range(len(SET))); ax.set_xticklabels([s[1] for s in SET], fontsize=10.5)
ax.set_ylabel('nRMSE change (%)')
ax.set_ylim(min(-5.5, ch.values.min() - 0.6), max(4.5, ch.values.max() + 0.6))
ax.legend(ncol=3, fontsize=10.5, loc='upper center', handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
panel(ax, 'd', 'Sensitivity to the settings', x=-0.03, y=1.09)

fig.savefig(os.path.join(OUT, 'fig6_mechanism.pdf'))
fig.savefig(os.path.join(OUT, 'fig6_mechanism.png'), dpi=110)
print(pd.DataFrame(M, index=[v[0] for v in VAR], columns=[g[0] for g in GL]).round(1))
print(ch.round(2))
print('median |change|', np.median(np.abs(ch.values)).round(2), 'max', ch.values.max().round(2), 'min', ch.values.min().round(2))
print(L.groupby('farm')[['kappa', 'cpmax', 'vr']].median().round(3), L.groupby('farm').size())
