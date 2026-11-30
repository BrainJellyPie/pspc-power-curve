import os
"""Figure 9: monitoring studies (injected losses and window length, delay and false alarms, faulty commissioning)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
det = pd.read_csv(os.path.join(OUT, 'det_runs.csv'))
rec = pd.read_csv(os.path.join(OUT, 'det_recall.csv'))
mat = pd.read_csv(os.path.join(OUT, 'delay_matched.csv'))
dly = pd.read_csv(os.path.join(OUT, 'delay_runs.csv'))
ff = pd.read_csv(os.path.join(OUT, 'fsfault_runs.csv'))
METH = [m for m in ['PSPC', 'Cp-Bins', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'IEC-Bin'] if m in set(det['method'])]
FAULTS = ['uniform', 'yaw', 'erosion', 'drift']
FLAB = {'uniform': 'uniform\n4%', 'yaw': 'yaw\n10\u00b0', 'erosion': 'erosion', 'drift': 'drift\n+3%'}
setup()
fig = plt.figure(figsize=(10.0, 7.6))
gs1 = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.865, bottom=0.575, wspace=0.42)
gs2 = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.405, bottom=0.08, wspace=0.3)


def auc_vs_len(ax, mode, letter, title):
    sub = det[det['mode'] == mode].groupby(['method', 'L'])['auc'].mean().unstack('L')
    for m in METH:
        if m in sub.index:
            ax.plot(sub.columns, sub.loc[m], marker='o', ms=3.5, lw=2.2 if m == 'PSPC' else 1.3, color=COL[m],
                    label=lab(m), zorder=3 if m == 'PSPC' else 2)
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 3, 7])
    ax.set_xticklabels(['0.5', '1', '3', '7'])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel('window length (days)')
    ax.set_ylabel('mean AUC of four losses')
    panel(ax, letter, title, x=-0.03, y=1.10)


ax = fig.add_subplot(gs1[0, 0])
auc_vs_len(ax, 'ID', 'a', 'Within a farm')
fig.legend(*ax.get_legend_handles_labels(), ncol=len(METH), loc='upper center', bbox_to_anchor=(0.5, 0.995), fontsize=11.5)
ax2 = fig.add_subplot(gs1[0, 1], sharey=ax)
auc_vs_len(ax2, 'Transfer recal 1 d', 'b', 'Unseen farm, after 1 day')

# (c) recall at 5% false-alarm rate, 7-day windows, per loss type
ax = fig.add_subplot(gs1[0, 2])
r = rec[(rec['L'] == 7.0) & (rec['mode'] == 'ID')]
x = np.arange(len(FAULTS))
w = 0.8 / len(METH)
for j, m in enumerate(METH):
    v = [r[(r['method'] == m) & (r['fault'] == f)]['rec5'].mean() for f in FAULTS]
    ax.bar(x + (j - (len(METH) - 1) / 2) * w, v, w * 0.9, color=COL[m])
ax.set_xticks(x)
ax.set_xticklabels([FLAB[f] for f in FAULTS], fontsize=10.5)
ax.set_ylabel('recall at 5% false alarms')
ax.set_ylim(0, 1)
panel(ax, 'c', 'Recall, within a farm', x=-0.03, y=1.10)

# (d) matched false-alarm rate at a new farm: share of turbines detected within 60 days
ax = fig.add_subplot(gs2[0, 0])
sub = mat[mat['group'] == 'Transfer']
x = np.arange(len(FAULTS))
w = 0.8 / len(METH)
for j, m in enumerate(METH):
    v = [sub[(sub['method'] == m) & (sub['fault'] == f)]['detected'].mean() for f in FAULTS]
    ax.bar(x + (j - (len(METH) - 1) / 2) * w, v, w * 0.9, color=COL[m])
ax.set_xticks(x)
ax.set_xticklabels([FLAB[f] for f in FAULTS], fontsize=10.5)
ax.set_ylabel('turbines detected in 60 days')
ax.set_ylim(0, 1)
panel(ax, 'd', 'Unseen farm, matched false alarms', x=-0.03, y=1.10)

# (e) fault already present at commissioning
ax = fig.add_subplot(gs2[0, 1])
g = ff.groupby('method')[['auc_none', 'auc_one', 'vis_all', 'vis_zero_all']].mean()
order = [m for m in METH + ['LGBM+phys', 'Logistic5', 'Cp-Spline'] if m in g.index]
y = np.arange(len(order))
ax.barh(y - 0.2, g.loc[order, 'auc_none'], 0.38, color='#cbd5e1', label='no fault')
ax.barh(y + 0.2, g.loc[order, 'auc_one'], 0.38, color=[COL.get(m, '#64748b') for m in order], label='one faulty turbine')
ax.set_yticks(y)
ax.set_yticklabels([lab(m) for m in order], fontsize=10.5)
ax.invert_yaxis()
ax.set_xlim(0.5, 0.85)
ax.set_xlabel('AUC, faulty against other turbines')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#cbd5e1', label='no fault'), Patch(facecolor='white', edgecolor=INK, lw=1.0, label='one faulty turbine\n(method color)')],
          loc='upper right', fontsize=10.5)
panel(ax, 'e', 'Fault present during recalibration', x=-0.03, y=1.10)
fig.savefig(os.path.join(OUT, 'fig9_detection.pdf'))
fig.savefig(os.path.join(OUT, 'fig9_detection.png'), dpi=110)
print('saved')
