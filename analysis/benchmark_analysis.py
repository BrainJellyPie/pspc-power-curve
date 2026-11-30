"""Statistical analysis of the main benchmark (errors per task, strata, cluster bootstrap and detection)."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
PAT = sys.argv[3] if len(sys.argv) > 3 else 'main_s*.jsonl'
os.makedirs(OUT, exist_ok=True)
BASE21 = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
          'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
REFS = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec']
GROUP = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
rng = np.random.default_rng(0)

recs = []
for fn in sorted(glob.glob(RES + '/' + PAT)):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok':
            recs.append(r)
print('records', len(recs))
df = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'nrmse_hi', 'picp90', 'width90', 'is90',
                                          'aep_bias_pct', 'auc_4', 'tpr5_4']} for r in recs])
df['group'] = df['task'].map(lambda t: GROUP[t.split('-')[-1]])
df['absbias'] = df['aep_bias_pct'].abs()
tasks = sorted(df['task'].unique(), key=lambda t: (['ID', 'Season', 'Extrap', 'Transfer'].index(GROUP[t.split('-')[-1]]), t))
lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))

piv = df.pivot_table(index=['task', 'seed'], columns='method', values='nrmse')
complete = piv.dropna(subset=['PSPC'] + BASE21 + REFS)
P('complete task-seed pairs', len(complete))
mt = complete.groupby(level=0).mean()


def rel_ci(a, b, n=4000):
    """relative change mean(a)/mean(b)-1 with paired bootstrap CI over seeds."""
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1) - 1
    return a.mean() / b.mean() - 1, np.quantile(r, 0.025), np.quantile(r, 0.975)


P('\n=== Per task: PSPC vs best data-driven baseline and vs best Cp reference (nRMSE, seed mean) ===')
P(f"{'task':9s} {'PSPC':>7s} {'bestBL':>12s} {'val':>7s} {'chg%':>6s} {'CI':>16s} | {'bestRef':>9s} {'val':>7s} {'chg%':>6s} {'CI':>16s} | win/10")
rows = []
for t in tasks:
    if t not in mt.index:
        continue
    sub = complete.loc[t]
    bb = mt.loc[t, BASE21].idxmin(); br = mt.loc[t, REFS].idxmin()
    c1 = rel_ci(sub['PSPC'], sub[bb]); c2 = rel_ci(sub['PSPC'], sub[br])
    w1 = int((sub['PSPC'] < sub[bb]).sum()); w2 = int((sub['PSPC'] < sub[br]).sum())
    P(f"{t:9s} {mt.loc[t,'PSPC']:.4f} {bb:>12s} {mt.loc[t,bb]:.4f} {100*c1[0]:+6.1f} [{100*c1[1]:+.1f},{100*c1[2]:+.1f}] | {br:>9s} {mt.loc[t,br]:.4f} {100*c2[0]:+6.1f} [{100*c2[1]:+.1f},{100*c2[2]:+.1f}] | {w1}/{w2}")
    rows.append(dict(task=t, pspc=mt.loc[t, 'PSPC'], best_bl=bb, bl=mt.loc[t, bb], chg_bl=c1[0], lo_bl=c1[1], hi_bl=c1[2],
                     best_ref=br, ref=mt.loc[t, br], chg_ref=c2[0], lo_ref=c2[1], hi_ref=c2[2], win_bl=w1, win_ref=w2))
pd.DataFrame(rows).to_csv(OUT + '/per_task.csv', index=False)

for pool_name, pool in [('22 methods (PSPC + 21 baselines)', ['PSPC'] + BASE21), ('26 methods (+4 physics-structured references)', ['PSPC'] + BASE21 + REFS)]:
    rk = mt[pool].rank(axis=1)
    P(f'\n=== Average nRMSE rank, {pool_name} ===')
    gr = rk.groupby(rk.index.map(lambda t: GROUP[t.split('-')[-1]])).mean()
    allr = rk.mean().sort_values()
    P('overall:', ', '.join(f'{m} {v:.2f}' for m, v in allr.head(8).items()))
    for g in ['ID', 'Season', 'Extrap', 'Transfer']:
        if g in gr.index:
            P(f'  {g:8s}', ', '.join(f'{m} {v:.2f}' for m, v in gr.loc[g].sort_values().head(6).items()))
    if len(mt) > 2:
        st = friedmanchisquare(*[mt[m].values for m in pool])
        P(f'Friedman chi2={st.statistic:.1f} p={st.pvalue:.2e}')

P('\n=== Wilcoxon PSPC vs Cp references within groups (task-seed pairs) ===')
for g in ['ID', 'Season', 'Extrap', 'Transfer']:
    sub = complete[complete.index.get_level_values(0).map(lambda t: GROUP[t.split('-')[-1]]) == g]
    if sub.empty:
        continue
    for m in REFS:
        d = sub['PSPC'] - sub[m]
        p = wilcoxon(sub['PSPC'], sub[m]).pvalue
        P(f'  {g:8s} vs {m:9s}: PSPC lower in {(d < 0).sum()}/{len(d)}, mean rel {100*(sub["PSPC"].mean()/sub[m].mean()-1):+.1f}%, p={p:.2e}')

P('\n=== Group means of band and energy metrics (task means averaged) ===')
for met in ['picp90', 'is90', 'absbias', 'auc_4', 'nrmse_hi']:
    tm = df.groupby(['task', 'method'])[met].mean().unstack()
    gm = tm.groupby(tm.index.map(lambda t: GROUP[t.split('-')[-1]])).mean()
    show = ['PSPC'] + REFS + ['TabPFN-v2', 'GPR', 'XGB+phys', 'QRF', 'LGBM-Quantile']
    P(f'{met}:')
    for g in [x for x in ['ID', 'Season', 'Extrap', 'Transfer'] if x in gm.index]:
        P(f'  {g:8s} ' + ' '.join(f'{m}={gm.loc[g, m]:.3f}' for m in show if m in gm.columns))
    best_other = gm[[m for m in gm.columns if m in BASE21]]
    if met in ('is90', 'absbias', 'nrmse_hi'):
        P('  best baseline per group: ' + ', '.join(f'{g}: {best_other.loc[g].idxmin()} {best_other.loc[g].min():.3f}' for g in best_other.index))
    elif met == 'auc_4':
        P('  best baseline per group: ' + ', '.join(f'{g}: {best_other.loc[g].idxmax()} {best_other.loc[g].max():.3f}' for g in best_other.index))
    else:
        P('  max baseline per group: ' + ', '.join(f'{g}: {best_other.loc[g].idxmax()} {best_other.loc[g].max():.3f}' for g in best_other.index))

# ---------------- conditional coverage and strata
P('\n=== Conditional coverage and nRMSE by operating region, TI and time of day ===')
ST = ['reg_cutin', 'reg_partial', 'reg_transition', 'reg_full', 'ti_low', 'ti_mid', 'ti_high', 'tod_day', 'tod_night']
agg = {}
for r in recs:
    if 'strata' not in r:
        continue
    g = GROUP[r['task'].split('-')[-1]]
    for k, v in r['strata'].items():
        a = agg.setdefault((g, r['method'], k), [0, 0.0, 0])
        a[0] += v['n']; a[1] += v['sse']; a[2] += v['cov']
show = ['PSPC', 'Cp-Bins', 'Cp-GBDT', 'TabPFN-v2', 'GPR', 'QRF', 'XGB+phys', 'IEC-Bin']
for g in ['ID', 'Transfer', 'Extrap', 'Season']:
    P(f'-- {g}')
    P('   stratum        ' + ' '.join(f'{m:>15s}' for m in show))
    for k in ST:
        cells = []
        for m in show:
            a = agg.get((g, m, k))
            cells.append(f'{a[2]/a[0]:.3f}/{np.sqrt(a[1]/a[0]):.4f}' if a and a[0] > 0 else '   -   ')
        n = agg.get((g, 'PSPC', k), [0])[0]
        P(f'   {k:14s} ' + ' '.join(f'{c:>15s}' for c in cells) + f'   n={n}')
json.dump({f'{g}|{m}|{k}': v for (g, m, k), v in agg.items()}, open(OUT + '/strata.json', 'w'))

# ---------------- cluster bootstrap over turbine-week clusters
P('\n=== Cluster bootstrap (turbine x ISO week clusters, seeds pooled): relative nRMSE change of PSPC ===')
W = {}
for r in recs:
    if 'wins' not in r:
        continue
    w = r['wins']
    W[(r['task'], r['seed'], r['method'])] = w
cb_rows = []
for t in tasks:
    if t not in mt.index:
        continue
    bb = mt.loc[t, BASE21].idxmin(); br = mt.loc[t, REFS].idxmin()
    cl, sp, sb, sr, nn = [], [], [], [], []
    for s in range(20, 30):
        a, b, c = W.get((t, s, 'PSPC')), W.get((t, s, bb)), W.get((t, s, br))
        if a is None or b is None or c is None:
            continue
        for i, wid in enumerate(a['id']):
            tb, day = wid.split('|')[0], pd.Timestamp(wid.split('|')[1])
            cl.append(f'{tb}|{day.isocalendar().year}-{day.isocalendar().week}')
            sp.append(a['sse'][i]); nn.append(a['n'][i])
            sb.append(b['sse'][b['id'].index(wid)]); sr.append(c['sse'][c['id'].index(wid)])
    cl = np.array(cl); sp, sb, sr, nn = map(np.array, (sp, sb, sr, nn))
    uc, inv = np.unique(cl, return_inverse=True)
    S = np.zeros((len(uc), 4))
    np.add.at(S, inv, np.column_stack([sp, sb, sr, nn]))
    est_b = np.sqrt(S[:, 0].sum() / S[:, 3].sum()) / np.sqrt(S[:, 1].sum() / S[:, 3].sum()) - 1
    est_r = np.sqrt(S[:, 0].sum() / S[:, 3].sum()) / np.sqrt(S[:, 2].sum() / S[:, 3].sum()) - 1
    bs_b, bs_r = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(uc), len(uc))
        T = S[idx].sum(0)
        bs_b.append(np.sqrt(T[0] / T[3]) / np.sqrt(T[1] / T[3]) - 1); bs_r.append(np.sqrt(T[0] / T[3]) / np.sqrt(T[2] / T[3]) - 1)
    P(f'{t:9s} clusters={len(uc):4d}  vs {bb:12s} {100*est_b:+6.1f}% [{100*np.quantile(bs_b,.025):+.1f},{100*np.quantile(bs_b,.975):+.1f}]'
      f'   vs {br:9s} {100*est_r:+6.1f}% [{100*np.quantile(bs_r,.025):+.1f},{100*np.quantile(bs_r,.975):+.1f}]')
    cb_rows.append(dict(task=t, clusters=len(uc), best_bl=bb, chg_bl=est_b, lo_bl=np.quantile(bs_b, .025), hi_bl=np.quantile(bs_b, .975),
                        best_ref=br, chg_ref=est_r, lo_ref=np.quantile(bs_r, .025), hi_ref=np.quantile(bs_r, .975)))
pd.DataFrame(cb_rows).to_csv(OUT + '/cluster_bootstrap.csv', index=False)

# ---------------- detection: pooled ROC from window scores (uniform 4% loss)
P('\n=== Detection, uniform 4% partial-load loss, pooled over seeds: AUC and recall at fixed false-alarm rates ===')
det = {}
for r in recs:
    if 'det_s0' not in r:
        continue
    g = GROUP[r['task'].split('-')[-1]]
    s0 = np.array(r['det_s0']); sy = np.array(r['det_sy'])
    d = det.setdefault((g, r['method']), [[], []])
    d[0].extend(s0); d[1].extend(s0 + 0.04 * sy)
from sklearn.metrics import roc_auc_score
for g in ['ID', 'Transfer']:
    P(f'-- {g}')
    res = []
    for m in ['PSPC'] + REFS + BASE21:
        if (g, m) not in det:
            continue
        s0, s1 = map(np.array, det[(g, m)])
        auc = roc_auc_score(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1])
        tpr = {f: float(np.mean(s1 > np.quantile(s0, 1 - f))) for f in (0.01, 0.05, 0.10)}
        res.append((m, auc, tpr[0.01], tpr[0.05], tpr[0.10]))
    res.sort(key=lambda x: -x[1])
    for m, auc, t1, t5, t10 in res[:10]:
        P(f'   {m:13s} AUC={auc:.3f}  recall@FPR1%={t1:.3f}  @5%={t5:.3f}  @10%={t10:.3f}')

# ---------------- residual diagnostics
P('\n=== Site residual diagnostics (PSPC, farms seen in training) ===')
rd = [(r['task'], r['resid_diag']) for r in recs if r['method'] == 'PSPC' and r.get('resid_diag')]
if rd:
    t = pd.DataFrame([dict(task=a, farm=a[0], **{k: v for k, v in b.items() if not isinstance(v, list)}) for a, b in rd])
    t['var_removed'] = 1 - t['mse_full'] / t['mse_phys']
    P(t.groupby('farm')[['abs_q50', 'abs_q90', 'abs_q99', 'frac_near_bound', 'var_removed']].mean().round(4).to_string())
    for f in sorted(t['farm'].unique()):
        sec = np.array([b['sector_mean'] for a, b in rd if a[0] == f], dtype=float)
        P(f'  {f} mean correction per 30-degree sector (p.u.):', ' '.join(f'{x:+.4f}' if np.isfinite(x) else '  nan  ' for x in np.nanmean(sec, 0)))

# ---------------- variants
P('\n=== PSPC variants: relative change of seed-mean nRMSE vs PSPC (%) per group ===')
var = [m for m in df['method'].unique() if m.startswith('PSPC-')]
tm = df.groupby(['task', 'method'])['nrmse'].mean().unstack()
for m in sorted(var):
    rel = 100 * (tm[m] / tm['PSPC'] - 1)
    grp = rel.groupby(rel.index.map(lambda t: GROUP[t.split('-')[-1]])).mean()
    P(f'  {m:16s} ' + ' '.join(f'{g}={grp.get(g, np.nan):+.1f}' for g in ['ID', 'Season', 'Extrap', 'Transfer']))
P('  PSPC-tempW on P2 tasks: ' + ', '.join(f'{t}: {100*(tm.loc[t,"PSPC-tempW"]/tm.loc[t,"PSPC"]-1):+.1f}%' for t in tm.index if t.endswith('P2') and 'PSPC-tempW' in tm.columns))
open(OUT + '/benchmark_analysis.txt', 'w').write('\n'.join(lines))
print('\n'.join(lines))
