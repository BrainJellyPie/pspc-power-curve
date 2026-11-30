"""Figure 7: prediction bands and detection, PSPC and the 21 baselines."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
BASE21 = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
          'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
POOL = ['PSPC'] + BASE21
SHOW = ['PSPC', 'TabPFN-v2', 'GPR', 'XGB+phys', 'QRF', 'IEC-Bin']
GROUP = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
recs = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok' and r['method'] in POOL:
            recs.append(r)
df = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct',
                                          'auc_2', 'auc_4', 'auc_8']} for r in recs])
df['group'] = df['task'].map(lambda t: GROUP[t.split('-')[-1]])
levels = ['0.50', '0.60', '0.70', '0.80', '0.90', '0.95']
cl = {}
for r in recs:
    if 'cov_levels' in r:
        g = GROUP[r['task'].split('-')[-1]]
        cl.setdefault((g, r['method'], r['task']), []).append([r['cov_levels'][l] for l in levels])
setup()
fig = plt.figure(figsize=(10.0, 7.6))
gs = fig.add_gridspec(2, 3, left=0.075, right=0.975, top=0.87, bottom=0.075, hspace=0.62, wspace=0.36)


def calib(ax, g, letter, title):
    nom = np.array([float(l) for l in levels])
    ax.fill_between(nom, nom - 0.05, nom + 0.05, color='#e5e7eb', lw=0)
    ax.plot(nom, nom, ls='--', color=INK, lw=0.9)
    for m in SHOW[::-1]:
        ts = sorted({t for (gg, mm, t) in cl if gg == g and mm == m})
        v = np.mean([np.mean(cl[(g, m, t)], axis=0) for t in ts], axis=0)
        ax.plot(nom, v, marker='o', ms=3.5, color=COL[m], lw=2.4 if m == 'PSPC' else 1.4, label=lab(m))
    ax.set_xlabel('nominal coverage')
    ax.set_ylabel('empirical coverage')
    panel(ax, letter, title, x=-0.03, y=1.10)


ax = fig.add_subplot(gs[0, 0]); calib(ax, 'ID', 'a', 'Calibration, in-distribution')
h, l = ax.get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], ncol=6, loc='upper center', bbox_to_anchor=(0.5, 0.995), fontsize=11.5)
ax = fig.add_subplot(gs[0, 1]); calib(ax, 'Transfer', 'b', 'Calibration, transfer')

ax = fig.add_subplot(gs[0, 2])
gm = df.groupby(['group', 'method'])[['picp90', 'width90']].mean()
for g, mk in [('ID', 'o'), ('Transfer', 'D')]:
    for m in POOL:
        c = COL.get(m, '#94a3b8')
        ax.scatter(gm.loc[(g, m), 'width90'], gm.loc[(g, m), 'picp90'], marker=mk, s=60 if m == 'PSPC' else 16,
                   color=c if m in SHOW else '#cbd5e1', zorder=3 if m == 'PSPC' else 2, edgecolor='white', lw=0.5)
ax.axhline(0.9, color=INK, ls='--', lw=0.9)
ax.margins(x=0.08, y=0.08)
_y0, _y1 = ax.get_ylim(); ax.set_ylim(_y0, max(_y1, 0.94))
ax.set_xlabel('mean 90% band width (p.u.)')
ax.set_ylabel('90% coverage')
ax.scatter([], [], marker='o', color='#6b7280', label='in-distribution')
ax.scatter([], [], marker='D', color='#6b7280', label='transfer')
ax.legend(loc='lower right', fontsize=10.5)
panel(ax, 'c', 'Sharpness and coverage', x=-0.03, y=1.10)

# (d) ROC at a new farm, 4% loss, pooled over transfer tasks and seeds
ax = fig.add_subplot(gs[1, 0])
roc = {}
for r in recs:
    if GROUP[r['task'].split('-')[-1]] == 'Transfer' and r['method'] in SHOW and 'det_s0' in r:
        s0 = np.array(r['det_s0']); sy = np.array(r['det_sy'])
        a = roc.setdefault(r['method'], [[], []]); a[0].extend(s0); a[1].extend(s0 + 0.04 * sy)
for m in SHOW[::-1]:
    s0, s1 = map(np.array, roc[m])
    thr = np.quantile(s0, np.linspace(0, 1, 201))[::-1]
    fpr = [(s0 > t).mean() for t in thr]; tpr = [(s1 > t).mean() for t in thr]
    ax.plot(fpr, tpr, color=COL[m], lw=2.4 if m == 'PSPC' else 1.3)
ax.plot([0, 1], [0, 1], ls='--', color='#9ca3af', lw=0.8)
au = df[df['group'] == 'Transfer'].groupby('method')['auc_4'].mean()
bl = [au[m] for m in SHOW if m != 'PSPC']
ax.text(0.97, 0.04, f'AUC\nPSPC {au["PSPC"]:.3f}\nbaselines\n{min(bl):.3f} to {max(bl):.3f}', transform=ax.transAxes, ha='right',
        va='bottom', fontsize=10.5)
ax.set_xlabel('false-alarm rate'); ax.set_ylabel('detection rate')
panel(ax, 'd', '4% loss, transfer', x=-0.03, y=1.10)

# (e) AUC vs deficit
ax = fig.add_subplot(gs[1, 1])
for g, ls in [('ID', '-'), ('Transfer', '--')]:
    gm2 = df[df['group'] == g].groupby('method')[['auc_2', 'auc_4', 'auc_8']].mean()
    for m in SHOW[::-1]:
        ax.plot([2, 4, 8], gm2.loc[m].values, ls=ls, marker='o', ms=3, color=COL[m], lw=2.2 if m == 'PSPC' else 1.2)
ax.plot([], [], ls='-', color=INK, label='in-distribution'); ax.plot([], [], ls='--', color=INK, label='transfer')
ax.legend(loc='upper left', fontsize=10.5)
ax.set_xticks([2, 4, 8]); ax.set_xticklabels(['2%', '4%', '8%'])
ax.set_xlabel('injected partial-load loss'); ax.set_ylabel('detection AUC')
panel(ax, 'e', 'Sensitivity to loss size', x=-0.03, y=1.10)

# (f) rank scores
ax = fig.add_subplot(gs[1, 2], projection='polar')
_p = ax.get_position(); ax.set_position([_p.x0 + 0.035, _p.y0 + 0.01, _p.width * 0.72, _p.height * 0.72])
df['absbias'] = df['aep_bias_pct'].abs()
tmean = lambda met: df.groupby(['task', 'method'])[met].mean().unstack()[POOL]
scores = {}
axes_def = [('In-dist.', 'nrmse', 'ID', True), ('Season', 'nrmse', 'Season', True), ('Extrap.', 'nrmse', 'Extrap', True),
            ('Transfer', 'nrmse', 'Transfer', True), ('Interval', 'is90', None, True), ('Detect.', 'auc_4', None, False),
            ('|Bias|', 'absbias', None, True)]
for name, met, g, low in axes_def:
    t = tmean(met)
    if g:
        t = t[[GROUP[x.split('-')[-1]] == g for x in t.index]]
    r = (t if low else -t).rank(axis=1).mean()
    scores[name] = (r.max() - r) / (r.max() - r.min())
ang = np.linspace(0, 2 * np.pi, len(axes_def), endpoint=False)
for m in SHOW[::-1]:
    v = [scores[n][m] for n, *_ in axes_def]
    ax.plot(np.r_[ang, ang[0]], np.r_[v, v[0]], color=COL[m], lw=2.2 if m == 'PSPC' else 1.1)
    if m == 'PSPC':
        ax.fill(np.r_[ang, ang[0]], np.r_[v, v[0]], color=COL[m], alpha=0.15)
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
ax.set_xticks(ang); ax.set_xticklabels([n for n, *_ in axes_def], fontsize=10.5)
ax.tick_params(axis='x', pad=9)
ax.set_yticks([0.5, 1.0]); ax.set_yticklabels([]); ax.set_ylim(0, 1.05)
ax.text(0.5, 1.33, 'Rank scores', transform=ax.transAxes, ha='center', fontsize=13.5, fontweight='bold', color=INK)
ax.text(0.08, 1.33, 'f', transform=ax.transAxes, fontsize=14, fontweight='bold', color='white', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.3', fc='#7c3aed', ec='none'))
fig.savefig(os.path.join(OUT, 'fig7_uncertainty_detection.pdf'))
fig.savefig(os.path.join(OUT, 'fig7_uncertainty_detection.png'), dpi=110)
gmt = df.groupby(['group', 'method'])[['picp90', 'is90', 'auc_4']].mean()
print(gmt.loc['Transfer'].sort_values('picp90', ascending=False).head(5).round(3))
print(gmt.loc['Transfer'].sort_values('auc_4', ascending=False).head(4).round(3))
print({n: round(scores[n]['PSPC'], 3) for n in scores})
