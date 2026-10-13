"""Aggregate the benchmark runs: statistics, tables (paper_tables.txt) and figure data (experiment_data.npy + .json).
python3 src/analyze.py [--partial]
"""
import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('PSPC_RES', os.path.join(ROOT, 'results'))
OUTROOT = os.environ.get('PSPC_OUTROOT', ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TASKS, TASKS_A, LEVELS, BIN_EDGES  # noqa: E402

ALL_TASKS = TASKS + TASKS_A
BASELINES = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
             'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys',
             'LGBM+phys']
POOL = ['PSPC'] + BASELINES
ABL = ['PSPC', 'PSPC-wideCutin', 'PSPC-noDens', 'PSPC-noTIconv', 'PSPC-noShape', 'PSPC-noResid', 'PSPC-noNondim',
       'PSPC-unbounded', 'PSPC-residAll']
GROUPS = {'ID': ['P1', 'P3'], 'Season': ['P2'], 'Transfer': ['P4'], 'Extrap': ['P5']}
FARM = {'K': 'Kelmarsh', 'P': 'Penmanshiel', 'A': 'Altahullion'}
METRICS = {'nrmse': 'min', 'nmae': 'min', 'abs_bias': 'min', 'is90': 'min', 'auc_4': 'max', 'tpr5_4': 'max',
           'nrmse_hi': 'min', 'auc_2': 'max', 'auc_8': 'max'}


def proto(t):
    return t.split('-')[-1]


def group_of(t):
    p = proto(t)
    return [g for g, ps in GROUPS.items() if p in ps][0]


def load(pattern):
    rows = []
    for fn in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(fn) as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def lines(out, s=''):
    out.append(s)


def fmt_table(df, floatfmt='{:.4f}'):
    return df.to_string(float_format=lambda x: floatfmt.format(x))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def nemenyi_cd(k, n, alpha=0.05):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n))), float(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    out = []
    data = {}

    # ================================================================= MAIN
    rows = load('main_s*.jsonl')
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('bins', 'det_s0', 'det_sy', 'learned', 'learned_src',
                                                                'cov_levels', 'wid_levels')} for r in rows])
    n_fail = int((df['status'] != 'ok').sum())
    df = df[df['status'] == 'ok'].copy()
    df['abs_bias'] = df['aep_bias_pct'].abs()
    df['group'] = df['task'].map(group_of)
    tasks = [t for t in ALL_TASKS if t in set(df['task'])]
    seeds = sorted(df['seed'].unique())
    lines(out, 'PSPC benchmark - TABLES')
    lines(out, '=' * 110)
    lines(out, f'main records ok={len(df)} failed={n_fail}; tasks={len(tasks)}; seeds={[int(s) for s in seeds]}; methods={df.method.nunique()}')
    cnt = df.groupby(['task', 'method']).size()
    lines(out, f'seeds per (task, method): min={cnt.min()} max={cnt.max()}')
    if a.partial:
        # keep only (task, seed) pairs that are complete for every method in the pool
        full = df[df.method.isin(POOL)].groupby(['task', 'seed']).method.nunique()
        keep = set(full[full == len(POOL)].index)
        df = df[[ (t, s) in keep for t, s in zip(df.task, df.seed)]]
        tasks = [t for t in ALL_TASKS if t in set(df['task'])]
        lines(out, f'PARTIAL: using {len(keep)} complete (task, seed) pairs')

    mean = df.groupby(['task', 'method']).mean(numeric_only=True)
    std = df.groupby(['task', 'method']).std(numeric_only=True)

    def tab(metric, methods, fmt='{:.4f}'):
        m = mean[metric].unstack('task').reindex(index=methods, columns=tasks)
        s = std[metric].unstack('task').reindex(index=methods, columns=tasks)
        txt = m.copy().astype(object)
        for i in m.index:
            for j in m.columns:
                txt.loc[i, j] = (fmt.format(m.loc[i, j]) + '±' + fmt.format(s.loc[i, j])) if np.isfinite(m.loc[i, j]) else 'nan'
        return txt

    # ---- ranks
    rank_tabs = {}
    for metric, how in METRICS.items():
        m = mean[metric].unstack('method').reindex(index=tasks, columns=POOL)
        r = m.rank(axis=1, ascending=(how == 'min'), method='average')
        rank_tabs[metric] = r
    avg = pd.DataFrame({k: v.mean(0) for k, v in rank_tabs.items()})
    for g, ps in GROUPS.items():
        tg = [t for t in tasks if proto(t) in ps]
        avg[f'nrmse_{g}'] = rank_tabs['nrmse'].loc[tg].mean(0)
    avg = avg.sort_values('nrmse')
    lines(out); lines(out, '=== Average rank over tasks (PSPC + 21 baselines; lower = better) ===')
    lines(out, fmt_table(avg, '{:.2f}'))
    data['avg_rank'] = {c: avg[c].to_dict() for c in avg.columns}
    data['rank_nrmse_task'] = rank_tabs['nrmse'].to_dict()
    data['tasks'] = tasks
    data['pool'] = POOL

    # ---- Friedman + Nemenyi
    M = mean['nrmse'].unstack('method').reindex(index=tasks, columns=POOL)
    fr = stats.friedmanchisquare(*[M[c].values for c in POOL])
    cd, q = nemenyi_cd(len(POOL), len(tasks))
    lines(out); lines(out, f'Friedman (nRMSE, {len(POOL)} methods x {len(tasks)} tasks): chi2={fr.statistic:.2f}, p={fr.pvalue:.2e}; '
                    f'Nemenyi CD(0.05)={cd:.2f} (q={q:.3f})')
    data['friedman'] = dict(chi2=float(fr.statistic), p=float(fr.pvalue), cd=cd, q=q, n_tasks=len(tasks), k=len(POOL))
    frs = {}
    for metric in ('is90', 'auc_4', 'abs_bias'):
        Mm = mean[metric].unstack('method').reindex(index=tasks, columns=POOL)
        f2 = stats.friedmanchisquare(*[Mm[c].values for c in POOL])
        frs[metric] = dict(chi2=float(f2.statistic), p=float(f2.pvalue))
        lines(out, f'Friedman ({metric}): chi2={f2.statistic:.2f}, p={f2.pvalue:.2e}')
    data['friedman_other'] = frs

    # ---- main tables
    for metric, title in [('nrmse', 'nRMSE (p.u.)'), ('is90', 'Interval score IS_0.1'), ('picp90', '90% PI coverage'),
                          ('width90', '90% PI width'), ('aep_bias_pct', 'AEP bias %'), ('auc_4', 'Detection AUC, 4% loss'),
                          ('nrmse_hi', 'nRMSE ws>=9')]:
        order = list(avg.index)
        fmt = '{:.4f}' if metric in ('nrmse', 'is90', 'nrmse_hi') else ('{:.3f}' if metric != 'aep_bias_pct' else '{:+.2f}')
        lines(out); lines(out, f'=== {title}: mean ± std over seeds ===')
        lines(out, tab(metric, order, fmt).to_string())

    # ---- per-task best baseline comparison (nRMSE)
    lines(out); lines(out, '=== PSPC vs best baseline per task (nRMSE; best = lowest seed-mean among 21 baselines) ===')
    per_task = {}
    rng = np.random.default_rng(0)
    for t in tasks:
        mb = mean.loc[t]['nrmse'].reindex(BASELINES)
        best = mb.idxmin()
        ps = df[(df.task == t) & (df.method == 'PSPC')].set_index('seed')['nrmse']
        bs = df[(df.task == t) & (df.method == best)].set_index('seed')['nrmse']
        common = ps.index.intersection(bs.index)
        ps, bs = ps.loc[common], bs.loc[common]
        rel = ps.mean() / bs.mean() - 1
        boots = []
        for _ in range(4000):
            idx = rng.integers(0, len(common), len(common))
            boots.append(ps.values[idx].mean() / bs.values[idx].mean() - 1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        won = int((ps.values < bs.values).sum())
        cls = 'lower (CI < 0)' if hi < 0 else ('higher (CI > 0)' if lo > 0 else 'parity (CI spans 0)')
        per_task[t] = dict(best=best, pspc=float(ps.mean()), base=float(bs.mean()), rel=float(rel), lo=float(lo), hi=float(hi),
                           won=won, n=len(common), rank=float(rank_tabs['nrmse'].loc[t, 'PSPC']), cls=cls)
        lines(out, f'{t:8s} best={best:12s} {bs.mean():.4f}  PSPC {ps.mean():.4f}  rel {100*rel:+6.1f}% '
                   f'[95% CI {100*lo:+.1f}, {100*hi:+.1f}]  seeds lower {won}/{len(common)}  {cls}')
    data['per_task'] = per_task
    nlow = sum(v['hi'] < 0 for v in per_task.values()); nhigh = sum(v['lo'] > 0 for v in per_task.values())
    lines(out, f'paired-seed bootstrap 95% CI of the relative change: PSPC lower on {nlow} tasks, parity on '
               f'{len(per_task) - nlow - nhigh}, higher on {nhigh}; lower seed-mean on {sum(v["rel"] < 0 for v in per_task.values())}/{len(per_task)}')

    tr = [t for t in tasks if proto(t) == 'P4']
    idt = [t for t in tasks if proto(t) in ('P1', 'P3')]
    ext = [t for t in tasks if proto(t) == 'P5']
    p2 = [t for t in tasks if proto(t) == 'P2']

    # ---- Wilcoxon-Holm
    lines(out); lines(out, '=== Paired Wilcoxon signed-rank PSPC vs baseline over (task, seed) pairs, nRMSE, Holm-adjusted ===')
    wil = {}
    for scope, tl in [('all', tasks), ('ID', idt), ('Season', p2), ('Transfer', tr), ('Extrap', ext)]:
        ps_ = df[(df.method == 'PSPC') & df.task.isin(tl)].set_index(['task', 'seed'])['nrmse']
        pv, rows_ = [], []
        for b in BASELINES:
            bs_ = df[(df.method == b) & df.task.isin(tl)].set_index(['task', 'seed'])['nrmse']
            ix = ps_.index.intersection(bs_.index)
            d = ps_.loc[ix].values - bs_.loc[ix].values
            try:
                p = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
            except ValueError:
                p = np.nan
            pv.append(p)
            rows_.append((b, int((d < 0).sum()), len(d), float(np.median(d))))
        adj = holm(np.nan_to_num(pv, nan=1.0))
        wil[scope] = {}
        for (b, w, n, md), p, pa in zip(rows_, pv, adj):
            wil[scope][b] = dict(won=w, n=n, median_diff=md, p=float(p), p_holm=float(pa))
        best3 = sorted(rows_, key=lambda r: -r[1])
        lines(out, f'[{scope}] ' + '; '.join(f'{b}: {w}/{n} p_holm={wil[scope][b]["p_holm"]:.1e}' for b, w, n, _ in
                                               sorted(rows_, key=lambda r: wil[scope][r[0]]['p_holm'], reverse=True)[:6]))
    data['wilcoxon'] = wil
    lines(out, '(listed: the 6 baselines with the largest Holm-adjusted p per scope)')
    for scope in wil:
        nsig = sum(v['p_holm'] < 0.05 for v in wil[scope].values())
        worse = [b for b, v in wil[scope].items() if v['p_holm'] < 0.05 and v['median_diff'] > 0]
        lines(out, f'  {scope}: PSPC significantly different (Holm 0.05) from {nsig}/21 baselines; significantly WORSE than: {worse or "none"}')

    # ---- ablations
    lines(out); lines(out, '=== Ablations: nRMSE seed-mean, relative change vs PSPC (%) ===')
    mA = mean['nrmse'].unstack('task').reindex(index=ABL, columns=tasks)
    relA = (mA / mA.loc['PSPC'] - 1) * 100
    lines(out, fmt_table(relA, '{:+.1f}'))
    abl_g = {}
    for g, ps in GROUPS.items():
        tg = [t for t in tasks if proto(t) in ps]
        abl_g[g] = relA[tg].mean(1).to_dict()
    lines(out, 'group means (%): ' + json.dumps({g: {k: round(v, 1) for k, v in d.items()} for g, d in abl_g.items()}))
    data['ablation_rel'] = {t: relA[t].to_dict() for t in tasks}
    data['ablation_group'] = abl_g
    mI = mean['is90'].unstack('task').reindex(index=ABL, columns=tasks)
    data['ablation_rel_is90'] = {t: ((mI[t] / mI.loc['PSPC', t] - 1) * 100).to_dict() for t in tasks}
    # ablation paired wilcoxon per group
    abl_p = {}
    for v in ABL[1:]:
        abl_p[v] = {}
        for g, ps in GROUPS.items():
            tg = [t for t in tasks if proto(t) in ps]
            a1 = df[(df.method == 'PSPC') & df.task.isin(tg)].set_index(['task', 'seed'])['nrmse']
            a2 = df[(df.method == v) & df.task.isin(tg)].set_index(['task', 'seed'])['nrmse']
            ix = a1.index.intersection(a2.index)
            d = a2.loc[ix].values - a1.loc[ix].values
            try:
                p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else float('nan')
            except ValueError:
                p = float('nan')
            abl_p[v][g] = dict(p=p, worse=int((d > 0).sum()), n=len(d), identical=bool(np.all(d == 0)))
    data['ablation_p'] = abl_p
    lines(out, 'ablation paired Wilcoxon p (variant vs PSPC; "identical" = equal to PSPC by construction in every run):')
    for v, gg in abl_p.items():
        lines(out, f'  {v:15s} ' + '  '.join(f'{g}: ' + ('identical' if d['identical'] else f'p={d["p"]:.1e} ({d["worse"]}/{d["n"]} worse)') for g, d in gg.items()))

    # ---- per-task mean table for the figure data
    data['mean'] = {m: {t: {k: float(mean.loc[(t, k), m]) for k in POOL + ABL if (t, k) in mean.index}
                        for t in tasks} for m in ['nrmse', 'nmae', 'is90', 'picp90', 'width90', 'aep_bias_pct', 'auc_2',
                                                  'auc_4', 'auc_8', 'tpr5_4', 'nrmse_hi', 'nrmse_lo']}
    data['std'] = {m: {t: {k: float(std.loc[(t, k), m]) for k in POOL + ABL if (t, k) in std.index}
                       for t in tasks} for m in ['nrmse', 'is90', 'picp90', 'aep_bias_pct', 'auc_4']}
    data['per_seed'] = {m: {f'{t}|{k}': df[(df.task == t) & (df.method == k)].sort_values('seed')[m].tolist()
                            for t in tasks for k in POOL + ABL} for m in ['nrmse', 'aep_bias_pct', 'picp90', 'is90']}

    # ---- extended bookkeeping: reliability, binned curves, detection ROC
    rel_cov = {}
    bins = {}
    roc = {}
    fpr_grid = np.linspace(0, 1, 101)
    keep_pairs = set(zip(df.task, df.seed))
    for r in rows:
        if r.get('status') != 'ok' or (r['task'], r['seed']) not in keep_pairs:
            continue
        t, m = r['task'], r['method']
        if 'cov_levels' in r:
            rel_cov.setdefault(m, {}).setdefault(t, []).append([r['cov_levels'][f'{l:.2f}'] for l in LEVELS])
        if m in POOL + ['PSPC-noNondim', 'PSPC-noTIconv']:
            b = r['bins']
            acc = bins.setdefault(t, {}).setdefault(m, {k: np.zeros(len(BIN_EDGES) - 1) for k in b})
            for k in b:
                acc[k] += np.asarray(b[k], float)
        s0, sy = np.asarray(r['det_s0']), np.asarray(r['det_sy'])
        if len(s0) >= 5:
            s1 = s0 + 0.04 * sy
            thr = np.sort(np.concatenate([s0, s1]))[::-1]
            fp = np.array([(s0 >= th).mean() for th in thr]); tp = np.array([(s1 >= th).mean() for th in thr])
            fp = np.concatenate([[0], fp, [1]]); tp = np.concatenate([[0], tp, [1]])
            tpr_i = np.interp(fpr_grid, fp, tp)
            roc.setdefault(m, {}).setdefault(group_of(t), []).append(tpr_i)
    data['reliability'] = {m: {t: np.mean(v, 0).tolist() for t, v in d.items()} for m, d in rel_cov.items()}
    data['levels'] = list(LEVELS)
    data['bins'] = {t: {m: {k: v.tolist() for k, v in d.items()} for m, d in dd.items()} for t, dd in bins.items()}
    data['bin_edges'] = BIN_EDGES.tolist()
    data['roc'] = {m: {g: np.mean(v, 0).tolist() for g, v in d.items()} for m, d in roc.items()}
    data['fpr_grid'] = fpr_grid.tolist()

    # reliability summary table
    lines(out); lines(out, '=== Coverage at nominal levels 50..95% (mean over tasks in group) ===')
    for g, ps in GROUPS.items():
        tg = [t for t in tasks if proto(t) in ps]
        rowsr = []
        for m in ['PSPC', 'TabPFN-v2', 'GPR', 'CatBoost', 'XGB+phys', 'QRF', 'IEC-Bin', 'Logistic5']:
            if m in rel_cov:
                v = np.mean([np.mean(rel_cov[m][t], 0) for t in tg if t in rel_cov[m]], 0)
                rowsr.append(f'{m}: ' + ' '.join(f'{x:.2f}' for x in v))
        lines(out, f'[{g}] ' + ' | '.join(rowsr))

    # ---- learned physical parameters (PSPC primary fits trained on one farm)
    lp = []
    for r in rows:
        if r.get('status') != 'ok' or r['method'] not in ('PSPC', 'PSPC-wideCutin') or (r['task'], r['seed']) not in keep_pairs:
            continue
        L = r['learned_src'] if r.get('learned_src') else r['learned']
        trainf = r['task'][0]
        lp.append(dict(method=r['method'], task=r['task'], seed=r['seed'], farm=trainf, kappa=L['kappa'], cp_max=L['cp_max_below_rated'],
                       v_cpmax=L['v_at_cp_max'], v_rated=L['v_rated'], cutin_c=L['cutin_c'], cutin_w=L['cutin_w'],
                       betz=float(L['cp_max_below_rated'] is not None and L['cp_max_below_rated'] >= 16 / 27 - 1e-6),
                       knots=L['cp_knots']))
    lpd = pd.DataFrame(lp)
    lines(out); lines(out, '=== Learned physical parameters (training farm; PSPC and PSPC-wideCutin) ===')
    summ = lpd.groupby(['method', 'farm'])[['kappa', 'cp_max', 'v_cpmax', 'v_rated', 'cutin_c', 'cutin_w', 'betz']].agg(['mean', 'std'])
    lines(out, summ.round(3).to_string())
    prim = lpd[lpd.method == 'PSPC']
    data['learned'] = {f: dict(kappa=prim[prim.farm == f]['kappa'].tolist(), cp_max=prim[prim.farm == f]['cp_max'].tolist(),
                               v_rated=prim[prim.farm == f]['v_rated'].tolist(), cutin_c=prim[prim.farm == f]['cutin_c'].tolist(),
                               cutin_w=prim[prim.farm == f]['cutin_w'].tolist(),
                               knots=np.array(prim[prim.farm == f]['knots'].tolist()).tolist())
                       for f in sorted(prim.farm.unique())}
    wc_ = lpd[lpd.method == 'PSPC-wideCutin']
    data['learned_wide_cutin'] = {f: dict(cp_max=wc_[wc_.farm == f]['cp_max'].tolist(), cutin_w=wc_[wc_.farm == f]['cutin_w'].tolist(),
                                      knots=np.array(wc_[wc_.farm == f]['knots'].tolist()).tolist()) for f in sorted(wc_.farm.unique())}

    # ---- PSPC vs PSPC-wideCutin
    lines(out); lines(out, '=== PSPC vs PSPC-wideCutin ===')
    a1 = df[df.method == 'PSPC'].set_index(['task', 'seed'])['nrmse']; a2 = df[df.method == 'PSPC-wideCutin'].set_index(['task', 'seed'])['nrmse']
    ix = a1.index.intersection(a2.index)
    d = a1.loc[ix] - a2.loc[ix]
    lines(out, f'nRMSE diff PSPC - PSPC-wideCutin: mean {d.mean():+.5f}, PSPC better in {(d < 0).sum()}/{len(d)}, equal {(d == 0).sum()}')
    rk_f = mean['nrmse'].unstack('method').reindex(index=tasks)[['PSPC-wideCutin'] + BASELINES].rank(axis=1).mean(0)['PSPC-wideCutin']
    lines(out, f'average nRMSE rank of PSPC-wideCutin in the same 22-method pool: {rk_f:.2f}')
    data['wide_cutin_rank'] = float(rk_f)

    # ---- runtime
    lines(out); lines(out, '=== Runtime per fit (wall s / cpu s, mean over runs) ===')
    rt = df.groupby('method')[['time_s', 'cpu_s']].mean().sort_values('cpu_s', ascending=False)
    lines(out, fmt_table(rt, '{:.2f}'))
    tot_cpu = df['cpu_s'].sum()
    lines(out, f'total single-thread CPU of the main study: {tot_cpu/60:.1f} min over {len(df)} fits; '
               f'PSPC alone {df[df.method=="PSPC"]["cpu_s"].sum()/60:.1f} min; per (task,seed) sweep of the 22-method pool '
               f'{df[df.method.isin(POOL)].groupby(["task","seed"])["cpu_s"].sum().mean()/60:.2f} min')
    data['runtime'] = rt.to_dict()
    data['runtime_total_cpu_min'] = float(tot_cpu / 60)

    # ================================================================= data efficiency
    r1 = load('lc_*.jsonl')
    if r1:
        d1 = pd.DataFrame(r1); d1 = d1[d1.status == 'ok']
        g1 = d1.groupby(['task', 'n_train', 'method'])['nrmse'].agg(['mean', 'std', 'count']).reset_index()
        lines(out); lines(out, '=== Data efficiency: nRMSE mean (seeds) ===')
        piv = g1.pivot_table(index=['task', 'method'], columns='n_train', values='mean')
        lines(out, fmt_table(piv, '{:.4f}'))
        data['data_efficiency'] = {t: {m: dict(n=g1[(g1.task == t) & (g1.method == m)]['n_train'].tolist(),
                                  mean=g1[(g1.task == t) & (g1.method == m)]['mean'].tolist(),
                                  std=g1[(g1.task == t) & (g1.method == m)]['std'].fillna(0).tolist())
                          for m in g1.method.unique()} for t in g1.task.unique()}
        lines(out, 'Data-efficiency records: %d ok, seeds %s' % (len(d1), sorted(int(s) for s in d1.seed.unique())))
    # ================================================================= commissioning
    r2 = load('fewshot_*.jsonl')
    if r2:
        d2 = pd.DataFrame(r2)
        lines(out); lines(out, f'=== Few-shot commissioning: {len(d2)} records, failed/skipped {(d2.status != "ok").sum()} ===')
        for st_ in d2[d2.status != 'ok'].status.str[:60].value_counts().items():
            lines(out, f'  {st_}')
        d2 = d2[d2.status == 'ok'].copy()
        d2['abs_bias'] = d2['aep_bias_pct'].abs()
        g2 = d2.groupby(['task', 'regime', 'days', 'method'])[['nrmse', 'picp90', 'abs_bias', 'aep_bias_pct', 'is90']].mean().reset_index()
        e2 = {}
        for (reg, m), gg in g2.groupby(['regime', 'method']):
            agg = gg.groupby('days')[['nrmse', 'picp90', 'abs_bias', 'is90']].mean()
            e2.setdefault(reg, {})[m] = {c: dict(zip(agg.index.tolist(), agg[c].tolist())) for c in agg.columns}
        data['commissioning'] = e2
        data['commissioning_task'] = {f'{t}|{reg}|{m}': gg.sort_values('days')[['days', 'nrmse', 'picp90', 'aep_bias_pct']].values.tolist()
                           for (t, reg, m), gg in g2.groupby(['task', 'regime', 'method'])}
        piv = g2.groupby(['regime', 'method', 'days'])[['nrmse', 'picp90', 'abs_bias']].mean().unstack('days')
        lines(out, 'mean over the 6 transfer tasks:')
        lines(out, piv.round(4).to_string())
        # best regime per day for PSPC vs best baseline (any regime)
        lines(out, 'per days: best (method, regime) by mean nRMSE over tasks:')
        for dd in sorted(g2.days.unique()):
            s = g2[g2.days == dd].groupby(['method', 'regime'])['nrmse'].mean().sort_values()
            lines(out, f'  d={dd}: ' + '; '.join(f'{m}/{rg} {v:.4f}' for (m, rg), v in s.head(6).items()))
        nt = d2.groupby(['task', 'days'])['n_target'].max().unstack('days')
        lines(out, 'target records available per task/days (max):'); lines(out, nt.to_string())
    # ================================================================= sensitivity
    r3 = load('sens_*.jsonl')
    if r3:
        d3 = pd.DataFrame(r3); d3 = d3[d3.status == 'ok']
        g3 = d3.groupby(['task', 'config'])['nrmse'].mean().unstack('config')
        relc = (g3.div(g3['default'], axis=0) - 1) * 100
        lines(out); lines(out, '=== Sensitivity: nRMSE change vs default (%) ===')
        lines(out, fmt_table(relc, '{:+.1f}'))
        data['sensitivity'] = {c: relc[c].to_dict() for c in relc.columns}
        data['sensitivity_abs'] = {c: g3[c].to_dict() for c in g3.columns}


    with open(os.path.join(OUTROOT, 'paper_tables.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    np.save(os.path.join(OUTROOT, 'experiment_data.npy'), data, allow_pickle=True)
    with open(os.path.join(OUTROOT, 'experiment_data.json'), 'w') as f:
        json.dump(data, f, default=float)
    print('\n'.join(out[:60]))
    print('... written paper_tables.txt, experiment_data.npy/.json')


if __name__ == '__main__':
    main()
