"""Experiment driver for the PSPC benchmark.

  python3 src/run_all_pspc_experiments.py main     --out results/main_s0.jsonl     [--shard 0/2]
  python3 src/run_all_pspc_experiments.py lc       --out results/lc_s0.jsonl       [--shard 0/2]
  python3 src/run_all_pspc_experiments.py fewshot  --out results/fewshot_s0.jsonl  [--shard 0/2]
  python3 src/run_all_pspc_experiments.py sens     --out results/sens_s0.jsonl     [--shard 0/2]

Every run appends one JSON line per (study, task, seed, method, ...) and skips lines already present (resume).
Each process is single-threaded.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import copy
import json
import time
import numpy as np
import torch
torch.set_num_threads(1)
from common import (TASKS, TASKS_A, make_task, make_lc_task, make_fewshot, fewshot_split, evaluate, conf_q,
                    CLIP_LO, CLIP_HI, LEVELS, FS_DAYS, ALPHA)
from baselines import BASELINES, PHYS_REFS
from pspc import PSPC, PAPER_CFG

ALL_TASKS = TASKS + TASKS_A
MAIN_SEEDS = list(range(20, 30))
EXT_SEEDS = list(range(20, 23))   # data efficiency and commissioning studies
SENS_SEEDS = list(range(20, 25))
ALPHAS = [round(1 - l, 2) for l in LEVELS]

OURS = {
    'PSPC': dict(PAPER_CFG),
    'PSPC-wideCutin': {},   # wider cut-in transition (default cut-in bound of pspc.DEFAULT_CFG)
    'PSPC-noDens': dict(PAPER_CFG, dens=False),
    'PSPC-noTIconv': dict(PAPER_CFG, ticonv=False),
    'PSPC-noShape': dict(PAPER_CFG, shape=False),
    'PSPC-noResid': dict(PAPER_CFG, resid=False),
    'PSPC-noNondim': dict(PAPER_CFG, nondim=False),
    'PSPC-unbounded': dict(PAPER_CFG, bounded=False),
    'PSPC-residAll': dict(PAPER_CFG, resid_new_site=True),
    'PSPC-tempW': dict(PAPER_CFG, temp_supp=True),       # support weight also on ambient temperature
    'PSPC-mondrian': dict(PAPER_CFG, mondrian=True),     # conformal quantile per operating region
}
EXT_METHODS = ['PSPC', 'TabPFN-v2', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
LC_TASKS = ['K-P1', 'A-P1', 'K>P-P4', 'P>A-P4', 'K-P5']
FS_TASKS = [t for t in ALL_TASKS if t[1] == '>']
LC_N = [250, 500, 1000, 2000, 4000, 8000]
SENS_TASKS = ['K-P1', 'P-P3', 'A-P1', 'K>P-P4', 'P>A-P4', 'K-P5']
SENS = [('default', {})] + [(f'knot_h={v}', {'knot_h': v}) for v in (0.25, 1.0)] + \
       [(f'lam2={v}', {'lam2': v}) for v in (3e-3, 3e-1)] + [(f'B={v}', {'B': v}) for v in (0.05, 0.20)] + \
       [(f'gh_n={v}', {'gh_n': v}) for v in (5, 21)]


def _clip(mu, lo, hi):
    return np.clip(mu, CLIP_LO, CLIP_HI), np.clip(lo, CLIP_LO - 0.5, CLIP_HI), np.clip(hi, CLIP_LO, CLIP_HI + 0.5)


def _clip_levels(bands):
    return {a: (np.clip(l, CLIP_LO - 0.5, CLIP_HI), np.clip(h, CLIP_LO, CLIP_HI + 0.5)) for a, (l, h) in bands.items()}


def fit_predict(m, fit, cal, te, seed, cfg_over=None, want_levels=True):
    """Fit method m and predict the test frame. Returns (mu, lo, hi, level_bands, extra, model)."""
    extra = {}
    if m in OURS or m.startswith('PSPC'):
        cfg = dict(OURS.get(m, PAPER_CFG));
        if cfg_over:
            cfg.update(cfg_over)
        model = PSPC(cfg, seed=seed).fit(fit, cal)
        mu, lo, hi = model.predict(te)
        bands = dict(zip(ALPHAS, model.levels(te, ALPHAS))) if want_levels else None
        tgt_area = float(te['area'].iloc[0]); tgt_pr = float(te['rated_kw'].iloc[0] * 1000)
        extra['learned'] = model.learned_params(tgt_area, tgt_pr)
        src_area = float(fit['area'].iloc[0]); src_pr = float(fit['rated_kw'].iloc[0] * 1000)
        if src_area != tgt_area:
            extra['learned_src'] = model.learned_params(src_area, src_pr)
        rd = model.resid_diag(te) if m == 'PSPC' else None
        if rd is not None:
            extra['resid_diag'] = rd
        return mu, lo, hi, bands, extra, model
    pred = (PHYS_REFS[m] if m in PHYS_REFS else BASELINES[m])(fit, cal, seed)
    mu, lo, hi = pred(te)
    bands = dict(zip(ALPHAS, pred.levels(te, ALPHAS))) if (want_levels and hasattr(pred, 'levels')) else None
    return mu, lo, hi, bands, extra, pred


def _done(out):
    keys = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                keys.add(r['key'])
    return keys


def _write(out, rec):
    with open(out, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def _shard(items, shard):
    if shard is None:
        return items
    i, n = map(int, shard.split('/'))
    return [it for k, it in enumerate(items) if k % n == i]


def _timed(fn):
    t0, c0 = time.time(), time.process_time()
    r = fn()
    return r, time.time() - t0, time.process_time() - c0


# ------------------------------------------------------------------ main benchmark
def run_main(a):
    methods = a.methods or (list(BASELINES) + list(PHYS_REFS) + list(OURS))
    done = _done(a.out)
    jobs = _shard([(t, s) for s in a.seeds for t in a.tasks], a.shard)   # seed-major order
    for task, seed in jobs:
        fit, cal, te = make_task(task, seed)
        for m in methods:
            key = f'main|{task}|{seed}|{m}'
            if key in done:
                continue
            try:
                (mu, lo, hi, bands, extra, _), dt, dc = _timed(lambda: fit_predict(m, fit, cal, te, seed))
                mu, lo, hi = _clip(mu, lo, hi)
                res = evaluate(te, mu, lo, hi, level_bands=_clip_levels(bands) if bands else None)
                status = 'ok'
            except Exception as e:
                res, extra, dt, dc = {}, {}, float('nan'), float('nan'); status = f'fail: {type(e).__name__}: {e}'
            rec = dict(key=key, study='main', task=task, seed=seed, method=m, status=status, time_s=dt, cpu_s=dc,
                       n_fit=len(fit), n_cal=len(cal), n_test=len(te), **res, **extra)
            _write(a.out, rec)
            print(f'{task:8s} s{seed} {m:15s} nrmse={res.get("nrmse", float("nan")):.4f} is90={res.get("is90", float("nan")):.4f} '
                  f't={dt:.1f}s {status if status != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ data efficiency
def run_lc(a):
    done = _done(a.out)
    jobs = _shard([(t, s, n) for t in LC_TASKS for s in EXT_SEEDS for n in LC_N], a.shard)
    for task, seed, n in jobs:
        fit, cal, te = make_lc_task(task, seed, n)
        for m in EXT_METHODS:
            key = f'lc|{task}|{seed}|{n}|{m}'
            if key in done:
                continue
            try:
                (mu, lo, hi, bands, extra, _), dt, dc = _timed(lambda: fit_predict(m, fit, cal, te, seed, want_levels=False))
                mu, lo, hi = _clip(mu, lo, hi)
                res = evaluate(te, mu, lo, hi, extended=False)
                status = 'ok'
            except Exception as e:
                res, dt, dc = {}, float('nan'), float('nan'); status = f'fail: {type(e).__name__}: {e}'
            _write(a.out, dict(key=key, study='lc', task=task, seed=seed, n_train=n, method=m, status=status, time_s=dt,
                               cpu_s=dc, n_fit=len(fit), n_cal=len(cal), n_test=len(te), **res))
            print(f'LC {task:8s} s{seed} n={n:5d} {m:12s} nrmse={res.get("nrmse", float("nan")):.4f} t={dt:.1f}s {status if status != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ commissioning (few-shot)
def _recal_baseline(pred, m, r_fit, r_cal, te, mu_te_src):
    """Affine recalibration a + b mu(x) on r_fit; abs (GPR: normalised) split-conformal on r_cal.
    Rotor-scaled references (with gamma_fn) refit a scale factor of their power coefficient curve instead."""
    if hasattr(pred, 'gamma_fn'):
        from scipy.optimize import minimize_scalar
        yf = r_fit['y'].values
        res = minimize_scalar(lambda g: np.mean((yf - pred.gamma_fn(r_fit, g)) ** 2), bounds=(0.5, 1.5), method='bounded',
                              options={'xatol': 1e-4})
        g = float(res.x)
        q = conf_q(np.abs(r_cal['y'].values - pred.gamma_fn(r_cal, g)), ALPHA)
        mu = pred.gamma_fn(te, g)
        return mu, mu - q, mu + q, {'gamma': g}
    mu_f = pred(r_fit)[0]
    A = np.column_stack([np.ones_like(mu_f), mu_f])
    coef, *_ = np.linalg.lstsq(A, r_fit['y'].values, rcond=None)
    if hasattr(pred, 'mean_std'):
        mc, sc = pred.mean_std(r_cal); _, st = pred.mean_std(te)
    else:
        mc = pred(r_cal)[0]; sc = np.ones(len(r_cal)); st = np.ones(len(te))
    q = conf_q(np.abs(r_cal['y'].values - (coef[0] + coef[1] * mc)) / sc, ALPHA)
    mu = coef[0] + coef[1] * mu_te_src
    return mu, mu - q * st, mu + q * st, {'affine': [float(coef[0]), float(coef[1])]}


def run_fewshot(a):
    done = _done(a.out)
    jobs = _shard([(t, s) for t in FS_TASKS for s in EXT_SEEDS], a.shard)
    for task, seed in jobs:
        fit, cal, te, tgt, t0 = make_fewshot(task, seed)
        for m in EXT_METHODS:
            # ---- source model (zero-shot), fitted once per (task, seed, method)
            key0 = f'fs|{task}|{seed}|0|zero|{m}'
            if key0 in done and all(f'fs|{task}|{seed}|{d}|{rg}|{m}' in done for d in FS_DAYS[1:] for rg in ('recal', 'target')):
                continue
            try:
                (mu_s, lo_s, hi_s, _, extra, model), dt, dc = _timed(lambda: fit_predict(m, fit, cal, te, seed, want_levels=False))
                ok_src = True
            except Exception as e:
                ok_src = False; err = f'fail: {type(e).__name__}: {e}'
            if key0 not in done:
                if ok_src:
                    res = evaluate(te, *_clip(mu_s, lo_s, hi_s), extended=False, strata=True); st = 'ok'
                else:
                    res, st, dt, dc = {}, err, float('nan'), float('nan')
                _write(a.out, dict(key=key0, study='fewshot', task=task, seed=seed, days=0, regime='zero', method=m,
                                   status=st, time_s=dt, cpu_s=dc, n_target=0, **res))
            for d in FS_DAYS[1:]:
                adapt_all, r_fit, r_cal, t_fit, t_cal = fewshot_split(tgt, t0, d, seed)
                # ---- recalibration of the source model
                key = f'fs|{task}|{seed}|{d}|recal|{m}'
                if key not in done:
                    try:
                        if not ok_src:
                            raise RuntimeError('source fit failed')
                        if len(r_fit) < 20 or len(r_cal) < 20:
                            raise RuntimeError(f'too few target records ({len(adapt_all)})')
                        t1, c1 = time.time(), time.process_time()
                        if m.startswith('PSPC'):
                            mdl = copy.deepcopy(model).adapt(r_fit, r_cal)
                            mu, lo, hi = mdl.predict(te)
                            info = {'gamma': float(np.exp(mdl.curve.log_gamma.item())), 'kappa': float(mdl.curve.kappa().item())}
                        else:
                            mu, lo, hi, info = _recal_baseline(model, m, r_fit, r_cal, te, mu_s)
                        res = evaluate(te, *_clip(mu, lo, hi), extended=False, strata=True); st = 'ok'
                        dt2, dc2 = time.time() - t1, time.process_time() - c1
                    except Exception as e:
                        res, info, st, dt2, dc2 = {}, {}, f'fail: {type(e).__name__}: {e}', float('nan'), float('nan')
                    _write(a.out, dict(key=key, study='fewshot', task=task, seed=seed, days=d, regime='recal', method=m,
                                       status=st, time_s=dt2, cpu_s=dc2, n_target=len(adapt_all), **res, **info))
                # ---- target-only retraining
                key = f'fs|{task}|{seed}|{d}|target|{m}'
                if key not in done:
                    try:
                        if len(t_fit) < 40 or len(t_cal) < 10:
                            raise RuntimeError(f'too few target records ({len(adapt_all)})')
                        (mu, lo, hi, _, _, _), dt3, dc3 = _timed(lambda: fit_predict(m, t_fit, t_cal, te, seed, want_levels=False))
                        res = evaluate(te, *_clip(mu, lo, hi), extended=False, strata=True); st = 'ok'
                    except Exception as e:
                        res, st, dt3, dc3 = {}, f'fail: {type(e).__name__}: {e}', float('nan'), float('nan')
                    _write(a.out, dict(key=key, study='fewshot', task=task, seed=seed, days=d, regime='target', method=m,
                                       status=st, time_s=dt3, cpu_s=dc3, n_target=len(adapt_all), **res))
            print(f'FS {task:8s} s{seed} {m:12s} done', flush=True)


# ------------------------------------------------------------------ sensitivity
def run_sens(a):
    done = _done(a.out)
    jobs = _shard([(t, s) for t in SENS_TASKS for s in SENS_SEEDS], a.shard)
    for task, seed in jobs:
        fit, cal, te = make_task(task, seed)
        for name, over in SENS:
            key = f'sens|{task}|{seed}|{name}'
            if key in done:
                continue
            try:
                (mu, lo, hi, _, extra, _), dt, dc = _timed(lambda: fit_predict('PSPC', fit, cal, te, seed, cfg_over=over, want_levels=False))
                res = evaluate(te, *_clip(mu, lo, hi), extended=False); st = 'ok'
            except Exception as e:
                res, extra, st, dt, dc = {}, {}, f'fail: {type(e).__name__}: {e}', float('nan'), float('nan')
            _write(a.out, dict(key=key, study='sens', task=task, seed=seed, config=name, status=st, time_s=dt, cpu_s=dc,
                               **res, kappa=extra.get('learned', {}).get('kappa')))
            print(f'SENS {task:8s} s{seed} {name:12s} nrmse={res.get("nrmse", float("nan")):.4f} t={dt:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('study', choices=['main', 'lc', 'fewshot', 'sens'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=MAIN_SEEDS)
    ap.add_argument('--tasks', nargs='+', default=ALL_TASKS)
    ap.add_argument('--methods', nargs='+', default=None)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--ext_seeds', type=int, nargs='+', default=None, help='restrict the seeds of the additional studies (quick tests)')
    ap.add_argument('--ext_tasks', nargs='+', default=None, help='restrict the tasks of the additional studies (quick tests)')
    a = ap.parse_args()
    global EXT_SEEDS, SENS_SEEDS, EXT_METHODS, LC_TASKS, SENS_TASKS, FS_TASKS
    if a.ext_seeds:
        EXT_SEEDS = SENS_SEEDS = a.ext_seeds
    if a.methods and a.study != 'main':
        EXT_METHODS = a.methods
    if a.ext_tasks:
        LC_TASKS = SENS_TASKS = FS_TASKS = a.ext_tasks
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    t0 = time.time()
    {'main': run_main, 'lc': run_lc, 'fewshot': run_fewshot, 'sens': run_sens}[a.study](a)
    print('TOTAL wall-clock %.1f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
