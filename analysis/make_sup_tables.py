"""LaTeX tables of the additional studies for the Supplementary Material (tables_studies.tex)."""
import os, json, glob, sys, os
import numpy as np, pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
B = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
     'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
R = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec']
NAME = {'IEC-Bin': 'IEC bins', 'Logistic5': 'Logistic-5', 'WeibullCDF': 'Weibull-CDF', 'ExtraTrees': 'Extra trees',
        'XGB-Mono': 'XGB-mono', 'SplineGAM': 'Spline GAM', 'LGBM-Quantile': 'LGBM-quantile', 'LSTM-hist': 'LSTM',
        'Cp-Bins': 'Cp bins', 'Cp-Spline': 'Cp spline', 'Cp-GBDT': 'Cp GBDT', 'SD-Spec': 'Saint-Drenan'}
G = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
GL = {'ID': 'ID', 'Season': 'Season', 'Extrap': 'Extrap.', 'Transfer': 'Transfer', 'New': 'New target farms', 'Recal': 'Recal. 1 d'}
ARW = r'$\to$'
nm = lambda m: NAME.get(m, m)
tl = lambda t: t.replace('-P4', '').replace('>', ARW)
blocks = []


def load(pats):
    out = []
    for p in pats:
        for fn in sorted(glob.glob(os.path.join(RES, p))):
            for line in open(fn):
                r = json.loads(line)
                if r.get('status') == 'ok':
                    out.append(r)
    return out


def table(caption, label, header, rows, colspec, size=r'\footnotesize', sep=None):
    s = [r'\begin{table}[htbp]', r'\centering', size, r'\caption{' + caption + '}', r'\label{' + label + '}'] + \
        ([r'\setlength{\tabcolsep}{' + sep + '}'] if sep else []) + \
        [r'\begin{tabular}{' + colspec + '}', r'\toprule', header + r' \\', r'\midrule']
    s += [r + r' \\' if not r.startswith('\\') else r for r in rows]
    s += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    blocks.append('\n'.join(s))


main = load(['main_s*.jsonl'])
new = load(['newsite_s*.jsonl'])
# ---- S: nRMSE of all methods on the new target farms
d = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse']} for r in new])
tm = d.groupby(['task', 'method'])['nrmse'].mean().unstack()
order = ['K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4']
meths = ['PSPC'] + R + B
rows = []
for m in meths:
    cells = []
    for t in order:
        v = tm.loc[t, m]; best = tm.loc[t, meths].min()
        cells.append(r"\textbf{%.4f}" % v if round(v, 4) == round(best, 4) else "%.4f" % v)
    rows.append(nm(m) + ' & ' + ' & '.join(cells))
    if m == 'SD-Spec':
        rows.append(r'\midrule')
table('Seed-mean nRMSE of PSPC, the four physics-structured references and the 21 baselines for the transfers to SMARTEOLE (S) and Hill of Towie (H), 10 seeds. Bold values mark the lowest nRMSE of each task.',
      'tab:s-newfarms', 'Method & ' + ' & '.join(tl(t) for t in order), rows, 'l' + 'c' * len(order))

# ---- S: references per group, bands, bias and detection
allr = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct', 'auc_4']}
                     for r in main + new if r['method'] in ['PSPC'] + R])
allr['g'] = allr['task'].map(lambda t: 'New' if t[2:3] in ('S', 'H') else G[t.split('-')[-1]])
allr['absbias'] = allr['aep_bias_pct'].abs()
gm = allr.groupby(['task', 'method']).mean(numeric_only=True).reset_index()
gm['g'] = gm['task'].map(lambda t: 'New' if t[2:3] in ('S', 'H') else G[t.split('-')[-1]])
gg = gm.groupby(['g', 'method']).mean(numeric_only=True)
rows = []
for g in ['ID', 'Season', 'Extrap', 'Transfer', 'New']:
    for m in ['PSPC'] + R:
        x = gg.loc[(g, m)]
        rows.append(f"{GL[g] if m == 'PSPC' else ''} & {nm(m)} & {x.nrmse:.4f} & {x.picp90:.3f} & {x.width90:.3f} & {x.is90:.3f} & {x.absbias:.2f} & {x.auc_4:.3f}")
    rows.append(r'\addlinespace[2pt]')
# after one day of recalibration (commissioning study, twelve transfers, 3 seeds; Cp references with a Cp scale factor)
_fs = load(['fewshot_s[0-9].jsonl', 'fewshot_sd.jsonl'])
_fg = load(['fewshot_refg.jsonl'])
_cpr = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT']
_fs = [r for r in _fs if not (r['method'] in _cpr and r['regime'] == 'recal')] + [r for r in _fg if r['method'] in _cpr and r['regime'] == 'recal']
rc = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct']}
                   for r in _fs if r.get('regime') == 'recal' and r.get('days') == 1 and r['method'] in ['PSPC'] + R])
rc['absbias'] = rc['aep_bias_pct'].abs()
rgt = rc.groupby(['task', 'method']).mean(numeric_only=True).reset_index()
rgt['new'] = rgt['task'].map(lambda t: t[2:3] in ('S', 'H'))
for lbl, sel in [(GL['Recal'], None), (GL['Recal'] + ', Transfer', False), (GL['Recal'] + ', New target farms', True)]:
    rg = (rgt if sel is None else rgt[rgt['new'] == sel]).groupby('method').mean(numeric_only=True)
    for m in ['PSPC'] + R:
        x = rg.loc[m]
        rows.append(f"{lbl if m == 'PSPC' else ''} & {nm(m)} & {x.nrmse:.4f} & {x.picp90:.3f} & {x.width90:.3f} & {x.is90:.3f} & {x.absbias:.2f} & n/a")
    if sel is not True:
        rows.append(r'\addlinespace[2pt]')
table('nRMSE, coverage, mean width and interval score (IS) of the 90\\% bands, absolute energy bias ($|$Bias$|$, \\%) and detection AUC for a 4\\% partial-load loss of PSPC and the physics-structured references per protocol group, averaged over tasks and seeds. Transfer denotes the six transfers between the benchmark farms, New target farms the six transfers to SMARTEOLE and Hill of Towie, both zero-shot with 10 seeds, and Recal. 1 d the twelve transfers after one day of recalibration in the commissioning study with 3 seeds, also split into the transfers between the benchmark farms and those to the new target farms.',
      'tab:s-refs-groups', 'Group & Method & nRMSE & Coverage & Width & IS & $|$Bias$|$ & AUC', rows, 'llcccccc')

# ---- S: conditional coverage and nRMSE per stratum
ST = [('reg_cutin', 'cut-in ($v_n<4$)'), ('reg_partial', 'partial load (4 to 9)'), ('reg_transition', 'transition (9 to 12)'),
      ('reg_full', 'full load ($\\geq$12)'), ('ti_low', 'TI $<$ 0.08'), ('ti_mid', 'TI 0.08 to 0.14'), ('ti_high', 'TI $\\geq$ 0.14'),
      ('tod_day', 'day (9 to 17 h)'), ('tod_night', 'night (21 to 5 h)')]
SHOW = ['PSPC', 'Cp-Bins', 'SD-Spec', 'TabPFN-v2', 'GPR', 'QRF', 'XGB+phys']
fs = load(['fewshot_s[0-9].jsonl', 'fewshot_sd.jsonl'])
fsg = load(['fewshot_refg.jsonl'])
if fsg:
    cpr = {'Cp-Bins', 'Cp-Spline', 'Cp-GBDT'}
    fs = [r for r in fs if not (r['method'] in cpr and r['regime'] == 'recal')] + [r for r in fsg if r['method'] in cpr and r['regime'] == 'recal']
for gname, recs, filt in [('within a farm (P1 and P3)', main, lambda r: G[r['task'].split('-')[-1]] == 'ID'),
                          ('at an unseen farm, zero-shot (twelve transfers)', main + new, lambda r: r['task'].endswith('P4')),
                          ('at an unseen farm after one day of recalibration (twelve transfers, 3 seeds)', fs,
                           lambda r: r.get('regime') == 'recal' and r.get('days') == 1)]:
    agg = {}
    for r in recs:
        if 'strata' not in r or not filt(r) or r['method'] not in SHOW:
            continue
        for k, v in r['strata'].items():
            a = agg.setdefault((r['method'], k), [0, 0.0, 0])
            a[0] += v['n']; a[1] += v['sse']; a[2] += v['cov']
    if not agg:
        continue
    rows = []
    show = [m for m in SHOW if any((m, k) in agg for k, _ in ST)]
    for k, kl in ST:
        cells = []
        for m in show:
            a = agg.get((m, k))
            cells.append(f'{a[2] / a[0]:.2f} / {np.sqrt(a[1] / a[0]):.3f}' if a and a[0] > 0 else 'n/a')
        rows.append(kl + ' & ' + ' & '.join(cells))
    lab = {'w': 'id', 'a': 'zero', 'a ': 'recal'}
    tag = 'id' if gname.startswith('within') else ('zero' if 'zero' in gname else 'recal')
    table(f'Coverage of the 90\\% bands / nRMSE (p.u.) per operating region of $v_n$ (m/s), turbulence class and time of day {gname}. Records are pooled over tasks and seeds.',
          f'tab:s-strata-{tag}', 'Stratum & ' + ' & '.join(nm(m) for m in show), rows, 'l' + 'c' * len(show), size=r'\scriptsize')

# ---- S: residual diagnostics
rd = [(r['task'][0], r['resid_diag']) for r in main if r['method'] == 'PSPC' and r.get('resid_diag') and r['task'].split('-')[-1] in ('P1', 'P3')]
if rd:
    rows = []
    farm = {'K': 'Kelmarsh', 'P': 'Penmanshiel', 'A': 'Altahullion'}
    for f in 'KPA':
        x = [b for a, b in rd if a == f]
        q50, q90, q99 = (np.mean([b[k] for b in x]) for k in ('abs_q50', 'abs_q90', 'abs_q99'))
        nb = np.mean([b['frac_near_bound'] for b in x]); vr = np.mean([1 - b['mse_full'] / b['mse_phys'] for b in x])
        sec = np.nanmean(np.array([b['sector_mean'] for b in x], dtype=float), 0)
        rows.append(f'{farm[f]} & {q50:.4f} & {q90:.4f} & {q99:.4f} & {100 * nb:.1f} & {100 * vr:.1f} & {np.nanmin(sec):+.4f} & {np.nanmax(sec):+.4f}')
    table('Size of the site residual on the test records of the within-farm tasks (P1 and P3). The columns give quantiles of the absolute correction (p.u.), the share of records with a correction above 0.9$B$ (\\%), the share of the mean squared error of the physical mean removed by the residual (\\%), and the smallest and largest mean correction over 30$^\\circ$ wind-direction sectors (p.u.).',
          'tab:s-resid', r'Farm & $q_{50}$ & $q_{90}$ & $q_{99}$ & Near bound & MSE removed & Sector min & Sector max', rows, 'lccccccc')

# ---- S: cluster bootstrap
cb = os.path.join(OUT, 'cluster_bootstrap.csv')
if os.path.exists(cb):
    c = pd.read_csv(cb)
    cbn = os.path.join(OUT, 'newsite', 'cluster_bootstrap.csv')
    if os.path.exists(cbn):
        c = pd.concat([c, pd.read_csv(cbn)], ignore_index=True)
    ORD = ['K-P1', 'P-P1', 'A-P1', 'K-P3', 'P-P3', 'A-P3', 'K-P2', 'P-P2', 'A-P2', 'K-P5', 'P-P5', 'A-P5', 'K>P-P4', 'P>K-P4',
           'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4', 'K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4']
    c = c.set_index('task').loc[[t for t in ORD if t in set(c['task'])]].reset_index()
    rows = []
    f = lambda x: ('$-$' if x < 0 else '+') + '%.1f' % abs(100 * x)
    for _, r in c.iterrows():
        rows.append(f"{tl(r.task)} & {r.clusters} & {nm(r.best_bl)} & {f(r.chg_bl)} [{f(r.lo_bl)}, {f(r.hi_bl)}] & {nm(r.best_ref)} & {f(r.chg_ref)} [{f(r.lo_ref)}, {f(r.hi_ref)}]")
    table('Relative change of the nRMSE of PSPC against the best baseline and the best physics-structured reference of each task with 95\\% confidence intervals from a cluster bootstrap over turbine and calendar-week clusters (2,000 resamples, test windows of the 10 seeds pooled) for the 18 benchmark tasks and the six transfers to the new target farms.',
          'tab:s-cluster', 'Task & Clusters & Best baseline & Change (\\%) & Best reference & Change (\\%)', rows, 'lcllll')

# ---- region-wise conformal quantile (variant)
mon = load(['mondrian.jsonl'])
fsm = load(['fewshot_mondrian.jsonl'])
if mon:
    base = [r for r in main + new if r['method'] == 'PSPC']
    rowsd = []
    for r in base + mon:
        g = 'New' if r['task'][2:3] in ('S', 'H') else G[r['task'].split('-')[-1]]
        rowsd.append(dict(g=g, m=r['method'], picp=r['picp90'], w=r['width90'], is90=r['is90'], strata=r.get('strata', {})))
    # after recalibration on the first day (commissioning study, twelve transfers, 3 seeds)
    rc_m = [r for r in fsm if r.get('regime') == 'recal' and r.get('days') == 1]
    if rc_m:
        keys = {(r['task'], r['seed']) for r in rc_m}
        rc_b = [r for r in fs if r['method'] == 'PSPC' and r.get('regime') == 'recal' and r.get('days') == 1 and (r['task'], r['seed']) in keys]
        for r in rc_b + rc_m:
            rowsd.append(dict(g='Recal', m=r['method'], picp=r['picp90'], w=r.get('width90', np.nan), is90=r['is90'], strata=r.get('strata', {})))
    agg = {}
    for x in rowsd:
        for k, v in x['strata'].items():
            a = agg.setdefault((x['g'], x['m'], k), [0, 0]); a[0] += v['n']; a[1] += v['cov']
    dd = pd.DataFrame(rowsd).groupby(['g', 'm'])[['picp', 'w', 'is90']].mean()
    rows = []
    for g in ['ID', 'Season', 'Extrap', 'Transfer', 'New', 'Recal']:
        for m in ['PSPC', 'PSPC-mondrian']:
            if (g, m) not in dd.index:
                continue
            x = dd.loc[(g, m)]
            regs = ' & '.join('%.2f' % (agg[(g, m, k)][1] / agg[(g, m, k)][0]) for k in ['reg_cutin', 'reg_partial', 'reg_transition', 'reg_full'])
            rows.append(f"{GL[g] if m == 'PSPC' else ''} & {'global' if m == 'PSPC' else 'per region'} & {x.picp:.3f} & {x.w:.3f} & {x.is90:.3f} & {regs}")
    table('Global and region-wise conformal quantile of PSPC per protocol group, zero-shot at unseen farms (Transfer and New target farms) and after recalibration on the first day of target records (Recal. 1 d, twelve transfers, 3 seeds). The columns give the coverage, mean width and interval score (IS) of the 90\\% bands and the coverage in the cut-in, partial-load, transition and full-load regions.',
          'tab:s-mondrian', 'Group & Quantile & Coverage & Width & IS & Cut-in & Partial & Transition & Full', rows, 'llccccccc')

# ---- commissioning (twelve transfers), nRMSE and coverage per regime and day
fsx = [r for r in fs if r.get('days') is not None]
if fsx:
    f = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'days', 'regime', 'method', 'nrmse', 'picp90']} for r in fsx])
    f['set'] = np.where(f['task'].str[2].isin(['S', 'H']), 'new', 'bench')
    MS = ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'TabPFN-v2', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
    for met, lab_, fmtv in [('nrmse', 'nRMSE', '%.4f'), ('picp90', 'coverage of the 90\\% bands', '%.3f')]:
        rows = []
        for st, stl in [('bench', 'Transfers between the benchmark farms'), ('new', 'Transfers to SMARTEOLE and Hill of Towie')]:
            sub = f[f['set'] == st]
            if sub.empty:
                continue
            rows.append(r'\multicolumn{14}{l}{\textit{' + stl + r'}} \\')
            tm = sub.groupby(['regime', 'days', 'method', 'task'])[met].mean().groupby(['regime', 'days', 'method']).mean().unstack('method')
            for (rg, dd_), x in tm.iterrows():
                rl = {'zero': 'zero-shot', 'recal': 'recalibrated', 'target': 'target only'}[rg]
                vals = [x.get(m, np.nan) for m in MS]
                rows.append(f'{rl} & {int(dd_)} & ' + ' & '.join('n/a' if not np.isfinite(v) else fmtv % v for v in vals))
        table(f'{lab_[0].upper() + lab_[1:] if not lab_.startswith("nRMSE") else lab_} at an unseen farm against the number of days of target records for each regime of the commissioning study, mean over the transfers and 3 seeds. The references are recalibrated with a scale factor of their coefficient curve and the baselines with an affine correction. Because the Saint-Drenan model is not fitted to records, its target-only values equal its zero-shot values.',
              f'tab:s-comm-{met}', 'Regime & Days & ' + ' & '.join(nm(m) for m in MS), rows, 'lc' + 'c' * len(MS), size=r'\scriptsize', sep='2.4pt')

# ---- monitoring studies from the analysis outputs
def csv(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


det = csv('det_runs.csv'); rec = csv('det_recall.csv')
if det is not None:
    FAULTS = [('uniform', 'uniform 4\\%'), ('yaw', 'yaw 10$^\\circ$'), ('erosion', 'erosion'), ('drift', 'anemometer +3\\%')]
    for mode, ml in [('ID', 'within a farm (P1)'), ('Transfer zero', 'at an unseen farm, zero-shot'), ('Transfer recal 1 d', 'at an unseen farm after one day of recalibration')]:
        sub = det[det['mode'] == mode]
        if sub.empty:
            continue
        tm = sub.groupby(['fault', 'method', 'L'])['auc'].mean().unstack('L')
        rr = rec[rec['mode'] == mode].set_index(['fault', 'method', 'L'])
        meths = [m for m in ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5'] if m in set(sub['method'])]
        rows = []
        for fl, fll in FAULTS:
            for m in meths:
                if (fl, m) not in tm.index:
                    continue
                a = tm.loc[(fl, m)]
                r5 = [rr.loc[(fl, m, L), 'rec5'] if (fl, m, L) in rr.index else np.nan for L in (1.0, 7.0)]
                r1 = [rr.loc[(fl, m, L), 'rec1'] if (fl, m, L) in rr.index else np.nan for L in (1.0, 7.0)]
                rows.append(f"{fll if m == meths[0] else ''} & {nm(m)} & " + ' & '.join('%.3f' % a[L] for L in sorted(a.index)) +
                            f' & {r1[0]:.2f} & {r1[1]:.2f} & {r5[0]:.2f} & {r5[1]:.2f}')
            rows.append(r'\addlinespace[2pt]')
        table(f'Detection of four types of loss {ml}. The columns give the mean AUC for windows of 0.5, 1, 3 and 7 days and the recall at false-alarm rates of 1\\% and 5\\% (R1\\% and R5\\%) for windows of 1 and 7 days, with thresholds per task from the windows without loss.',
              f"tab:s-det-{mode.split()[0].lower()}{'' if mode != 'Transfer recal 1 d' else 'recal'}", 'Loss & Method & 0.5 d & 1 d & 3 d & 7 d & R1\\%, 1 d & R1\\%, 7 d & R5\\%, 1 d & R5\\%, 7 d',
              rows[:-1], 'llcccccccc', size=r'\scriptsize')

dl = csv('delay_runs.csv'); mt = csv('delay_matched.csv')
if dl is not None:
    rows = []
    for grp, gl in [('ID (P3)', 'Unseen turbines'), ('Transfer', 'Unseen farm')]:
        g = dl[dl['group'] == grp].groupby('method').mean(numeric_only=True)
        m2 = mt[mt['group'] == grp].set_index(['method', 'fault']) if mt is not None else None
        for i, m in enumerate([x for x in ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'GPR', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5'] if x in g.index]):
            x = g.loc[m]
            cells = []
            for fl in ['uniform', 'yaw', 'erosion', 'drift']:
                cells.append(f"{x[f'base_det_{fl}']:.2f} / {x[f'base_med_{fl}']:.0f}" if np.isfinite(x[f'base_med_{fl}']) else f"{x[f'base_det_{fl}']:.2f} / n/a")
            mm = []
            for fl in ['uniform', 'yaw', 'erosion', 'drift']:
                if m2 is not None and (m, fl) in m2.index:
                    mm.append(f"{m2.loc[(m, fl)]['detected']:.2f}")
                else:
                    mm.append('n/a')
            rows.append(f"{gl if i == 0 else ''} & {nm(m)} & {x['fa_base']:.2f} & {x['fa_events']:.2f} & {x['healthy_alarmed']:.2f} & " + ' & '.join(cells) + ' & ' + ' & '.join(mm))
        rows.append(r'\addlinespace[2pt]')
    table('Detection delay and false alarms with a 30-day reference and a 60-day monitoring period (three-day rolling daily score, threshold at the 99th percentile of the reference scores after subtracting the median reference score of each turbine). The columns give the alarm days and the alarm events (sequences of consecutive alarm days) per turbine-month of the turbines without loss, the share of these turbines with at least one alarm within the 60 days, and, for each loss, the share of turbines detected within 60 days / the median delay in days, averaged over tasks and seeds, counting only days on which the series of the same turbine without loss stays below the threshold. The last four columns give the share of turbines detected within 60 days when the threshold of each method is set to the 90\\% quantile of the largest score of the turbines without loss within the 60 days. Unseen turbines are the test turbines of the P3 tasks, and at an unseen farm the models are used zero-shot with the reference period of the target turbines.',
          'tab:s-delay', r'\multicolumn{5}{c}{} & \multicolumn{4}{c}{Detected / median delay (days)} & \multicolumn{4}{c}{Detected, matched threshold} \\ \cmidrule(lr){6-9}\cmidrule(lr){10-13}' + '\n' + r'Group & Method & \makecell{Alarm\\days} & \makecell{Alarm\\events} & \makecell{Turbines\\alarmed} & Uniform & Yaw & Erosion & Drift & Uniform & Yaw & Erosion & Drift', rows[:-1], 'llccccccccccc', size=r'\scriptsize', sep='3pt')

ff = csv('fsfault_runs.csv')
if ff is not None:
    rows = []
    g = ff.groupby(['fault', 'method']).mean(numeric_only=True)
    for fl, fll in [('uniform', 'uniform 4\\%'), ('erosion', 'erosion')]:
        for i, m in enumerate([x for x in ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5'] if (fl, x) in g.index]):
            x = g.loc[(fl, m)]
            gm_ = f"{x.gamma_none:.3f} / {x.gamma_all:.3f}" if np.isfinite(x.gamma_none) else 'n/a'
            rows.append(f"{fll if i == 0 else ''} & {nm(m)} & {x.auc_none:.3f} & {x.auc_one:.3f} & {x.vis_one:+.4f} & {x.vis_all:+.4f} & {x.vis_zero_all:+.4f} & {gm_}")
        rows.append(r'\addlinespace[2pt]')
    table('Recalibration on one day of commissioning records that already contain a loss (six transfers between the benchmark farms, 3 seeds). The columns give the AUC between the window scores of the faulty and the other turbines without and with the loss on one turbine, the increase of the mean score of the faulty turbine (p.u.), the increase of the mean score of all turbines when every turbine carries the loss, after recalibration and for the zero-shot model, and the scale factor $\\gamma$ without loss and with the loss on all turbines.',
          'tab:s-fsfault', 'Loss & Method & AUC, none & AUC, one & Shift, one & Shift, all & Shift, all, zero-shot & $\\gamma$ none / all', rows[:-1], 'llcccccc', size=r'\scriptsize')

ft = csv('fstime_runs.csv')
if ft is not None:
    rows = []
    for tn, tnl in [('near', 'days 14 to 74'), ('far', 'half a year after the start')]:
        tm = ft[ft['test'] == tn].groupby(['days', 'method'])[['nrmse', 'picp90']].mean()
        tm = tm.reset_index()
        order = ['0', '0.25', '0.5', '1', '7', 'cov']
        meths = [m for m in ['PSPC', 'Cp-Spline', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'IEC-Bin'] if m in set(tm['method'])]
        rows.append(r'\multicolumn{' + str(1 + len(meths)) + r'}{l}{\textit{Test period ' + tnl + r'}} \\')
        for dd_ in order:
            x = tm[tm['days'].astype(str) == dd_].set_index('method')
            if x.empty:
                continue
            lab2 = {'0': 'zero-shot', '0.25': '6 h', '0.5': '12 h', '1': '1 d', '7': '7 d', 'cov': 'wind-range rule'}[dd_]
            rows.append(f'{lab2} & ' + ' & '.join(f"{x.loc[m, 'nrmse']:.4f} ({x.loc[m, 'picp90']:.2f})" if m in x.index else 'n/a' for m in meths))
    MON = {1: 'January', 4: 'April', 7: 'July', 10: 'October'}
    for tn, tnl in [('near', 'days 14 to 74'), ('far', 'half a year after the start')]:
        tb = ft[(ft['test'] == tn) & (ft['days'].astype(str) == '1')].groupby(['month', 'method'])[['nrmse', 'bias']].mean()
        rows.append(r'\multicolumn{' + str(1 + len(meths)) + r'}{l}{\textit{One day of recalibration by start month, nRMSE / energy bias (\%), test period ' + tnl + r'}} \\')
        for mo in [1, 4, 7, 10]:
            rows.append(MON[mo] + ' & ' + ' & '.join(f"{tb.loc[(mo, m), 'nrmse']:.4f} / " + f"{tb.loc[(mo, m), 'bias']:+.1f}".replace('-', '$-$') if (mo, m) in tb.index else 'n/a' for m in meths))
    table('Recalibration timing on the four transfers to Kelmarsh and Penmanshiel (start in January, April, July and October, 3 seeds). Each cell gives the nRMSE and, in parentheses, the coverage of the 90\\% bands for an amount of recalibration records, and the last two blocks give the nRMSE and the energy bias after one day of recalibration per start month. The second test period holds the 60 days that start half a year after the start date, taken within the calendar year of the record. The wind-range rule takes the shortest period with at least 30 records in each of the ranges 4 to 6, 6 to 8 and 8 to 10~m/s.',
          'tab:s-fstime', 'Recalibration & ' + ' & '.join(nm(m) for m in meths), rows, 'l' + 'c' * len(meths), size=r'\scriptsize')

up = csv('upgrade_runs.csv')
if up is not None:
    rows = []
    sub = up[up['part'] == 'all']
    for inp, il in [('nbr', 'neighbor wind'), ('own', 'own anemometer')]:
        g = sub[sub['inp'] == inp].groupby(['regime', 'mode', 'method'])
        first = True
        for (reg, mode, m), t in g:
            if reg == 'transfer' and mode not in ('zero', 'recal1', 'recalcov'):
                continue
            ml = {'zero': 'zero-shot', 'recal1': '1 d', 'recal7': '7 d', 'recalcov': 'wind-range rule', 'local': 'trained on the farm'}[mode]
            pl = up[(up['part'] == 'pl') & (up['inp'] == inp) & (up['regime'] == reg) & (up['mode'] == mode) & (up['method'] == m)]
            rows.append(f"{il if first else ''} & {nm(m)} & {ml} & {100 * t['est'].mean():+.2f} [{100 * t['est'].min():+.2f}, {100 * t['est'].max():+.2f}] & {np.mean(t['rank'] == 1):.2f} & {t['z'].mean():.2f} & {100 * t['ctrl_sd'].mean():.2f} & {100 * t['est_x'].mean():+.2f} & {100 * pl['est'].mean():+.2f} & {pl['z'].mean():.2f}")
            first = False
        rows.append(r'\addlinespace[2pt]')
    table('Change of the ratio of measured to expected energy of Hill of Towie T13 after its aerodynamic upgrade, relative to the median change of the other 20 turbines (all valid records, October to June before and after), mean and range over source farms and seeds, for models transferred from the benchmark farms (zero-shot, recalibrated on the first day from 1 October 2020 or with the wind-range rule) and models trained on 4,000 records of the farm before the upgrade; share of repetitions in which T13 ranks first among the 21 turbines; standardized difference $z$ from the other turbines; standard deviation (SD) of the changes of the other turbines; the change of T13 relative to the 16 other turbines that keep at least a quarter of their records after the upgrade (without T05, T06, T10 and T15); and the change and $z$ of T13 in the partial-load records ($4 \\le v_n \\le 9$~m/s) relative to all 20 other turbines. The operator estimated an energy gain of 4.3\\% (90\\% confidence interval 3.3\\% to 5.3\\%).',
          'tab:s-upgrade', 'Wind input & Method & Regime & Change (\\%) & Rank 1 & $z$ & \\makecell{SD of other\\\\turbines (\\%)} & \\makecell{Change without\\\\T05, T06, T10, T15 (\\%)} & \\makecell{Change in\\\\partial load (\\%)} & \\makecell{$z$ in\\\\partial load}', rows[:-1], 'lllccccccc', size=r'\scriptsize', sep='2.5pt')

el = load(['elev.jsonl'])
if el:
    e = pd.DataFrame([{k: r.get(k) for k in ['offset', 'task', 'seed', 'method', 'nrmse']} for r in el])
    # offset 0 m is the setting of the main experiments: same tasks, seeds and methods
    keys = set(zip(e['task'], e['seed'], e['method']))
    e0 = pd.DataFrame([dict(offset=0.0, task=r['task'], seed=r['seed'], method=r['method'], nrmse=r['nrmse']) for r in new
                       if (r['task'], r['seed'], r['method']) in keys])
    e = pd.concat([e0, e[e['offset'] != 0.0]], ignore_index=True)
    tm = e.groupby(['method', 'offset'])['nrmse'].mean().unstack('offset')
    ordm = [m for m in ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'IEC-Bin'] if m in tm.index]
    rows = [f"{nm(m)} & " + ' & '.join('%.4f' % tm.loc[m, o] for o in sorted(tm.columns)) for m in ordm]
    table('Mean nRMSE over the six transfers to SMARTEOLE and Hill of Towie (3 seeds) when the site elevation used for the air pressure is raised from 0 to 150 or 300~m.',
          'tab:s-elev', 'Method & ' + ' & '.join(f'{o:g} m' for o in sorted(tm.columns)), rows, 'l' + 'c' * len(tm.columns))

# ---- sensitivity to four settings (one at a time, 5 seeds)
se = load(['sens_s*.jsonl'])
if se:
    S_ = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'config', 'nrmse']} for r in se])
    sm = S_.groupby(['task', 'config'])['nrmse'].mean().unstack()
    cfgs = ['knot_h=0.25', 'knot_h=1.0', 'lam2=0.003', 'lam2=0.3', 'B=0.05', 'B=0.2', 'gh_n=5', 'gh_n=21']
    rows = []
    for t_ in ['K-P1', 'A-P1', 'P-P3', 'K-P5', 'K>P-P4', 'P>A-P4']:
        rows.append(tl(t_) + ' & ' + ' & '.join(f"{100 * (sm.loc[t_, c] / sm.loc[t_, 'default'] - 1):+.1f}" for c in cfgs))
    table('Change in nRMSE of PSPC relative to the settings of the main text (Table 5) for one-at-a-time changes of four settings (\\%), mean over 5 seeds.',
          'tab:s-sens', r'Task & Knots 0.25 m/s & Knots 1 m/s & $\lambda_2/10$ & $10\lambda_2$ & $B=0.05$ & $B=0.2$ & $J=5$ & $J=21$', rows, '@{}lcccccccc@{}', size=r'\small', sep='4pt')

# ---- weight of the recalibration prior
pr = load(['prior_s*.jsonl'])
if pr:
    rr = []
    for r in pr:
        for k, v in r['results'].items():
            d_, lam, tn = k.split('|')
            rr.append(dict(task=r['task'], seed=r['seed'], d=d_, lam=lam, test=tn, **v))
    P_ = pd.DataFrame(rr)
    P_['new'] = P_['task'].str[2].isin(['S', 'H'])
    tmp = P_.groupby(['task', 'new', 'test', 'd', 'lam']).mean(numeric_only=True).reset_index()
    grp = [('val', False), ('test', False), ('test', True)]
    G_ = {gk: tmp[(tmp['test'] == gk[0]) & (tmp['new'] == gk[1])].groupby(['d', 'lam'])[['nrmse', 'picp90', 'is90']].mean() for gk in grp}
    rows = []
    for d_, dl in [('0', 'zero-shot'), ('0.25', '6 h'), ('1', '1 d'), ('7', '7 d')]:
        lams = ['-'] if d_ == '0' else ['0', '0.3', '1', '3']
        best = {gk: min(G_[gk].loc[(d_, l), 'is90'] for l in lams) for gk in grp}
        for i, l in enumerate(lams):
            cells = []
            for gk in grp:
                x = G_[gk].loc[(d_, l)]
                isv = f"{x['is90']:.3f}"
                if d_ != '0' and isv == f"{best[gk]:.3f}":
                    isv = r'\textbf{' + isv + '}'
                cells += [f"{x['nrmse']:.4f}", f"{x['picp90']:.3f}", isv]
            rows.append(f"{dl if i == 0 else ''} & {'n/a' if l == '-' else l} & " + ' & '.join(cells))
        if d_ != '7':
            rows.append(r'\addlinespace[2pt]')
    hdr = (r'\multicolumn{2}{c}{} & \multicolumn{3}{c}{Benchmark transfers, validation} & \multicolumn{3}{c}{Benchmark transfers, test} & '
           r'\multicolumn{3}{c}{New target farms, test} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}' + '\n' +
           r'Records & $\lambda_r$ & nRMSE & Coverage & IS & nRMSE & Coverage & IS & nRMSE & Coverage & IS')
    table('PSPC recalibrated with four weights $\\lambda_r$ of the prior on $\\gamma$ and $\\kappa$ on 6~h, 1~d and 7~d of target records (twelve transfers of the commissioning study, 3 seeds). The validation windows come from days 7 to 14 of the target records, between the recalibration records and the test windows after day 14, and the test windows are those of the commissioning study. IS denotes the interval score of the 90\\% bands, and bold values mark the lowest interval score of each amount of records and group.',
          'tab:s-prior-grid', hdr, rows, 'llccccccccc', size=r'\scriptsize', sep='3pt')
    x1 = tmp[(tmp['test'] == 'test') & (tmp['d'] == '1')].pivot_table(index='task', columns='lam', values='is90')
    x0 = tmp[(tmp['test'] == 'test') & (tmp['d'] == '0')].set_index('task')['is90']
    ordt = [t_ for t_ in ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4', 'K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4'] if t_ in x1.index]
    rows = []
    for t_ in ordt:
        b_ = min(x1.loc[t_, l] for l in ['0', '0.3', '1', '3'])
        cells = [(r'\textbf{%.3f}' if f'{x1.loc[t_, l]:.3f}' == f'{b_:.3f}' else '%.3f') % x1.loc[t_, l] for l in ['0', '0.3', '1', '3']]
        rows.append(tl(t_) + f" & {x0.loc[t_]:.3f} & " + ' & '.join(cells))
    table('Interval score of the 90\\% bands of PSPC per transfer, zero-shot and after one day of recalibration with four weights $\\lambda_r$ of the prior (test windows of the commissioning study, 3 seeds). Bold values mark the lowest interval score after recalibration of each transfer.',
          'tab:s-prior-task', r'Transfer & Zero-shot & $\lambda_r = 0$ & $\lambda_r = 0.3$ & $\lambda_r = 1$ & $\lambda_r = 3$', rows, 'lccccc')

open(os.path.join(OUT, 'tables_studies.tex'), 'w').write('\n'.join(blocks))
print(len(blocks), 'tables written')
