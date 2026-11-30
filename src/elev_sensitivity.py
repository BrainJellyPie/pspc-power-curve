"""Sensitivity of the transfers to SMARTEOLE and Hill of Towie to the site elevation, which is not part of the
published data (the main runs use the standard-atmosphere pressure at hub height above sea level).

  python3 src/elev_sensitivity.py --out results/elev.jsonl
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import time
import numpy as np
import common as C
from common import make_task, load_farm, evaluate
from prep import std_atm_pressure, R_D
import run_all_pspc_experiments as R

TASKS = ['K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4']
OFFSETS = [0.0, 150.0, 300.0]
SEEDS = [20, 21, 22]
METHODS = ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'IEC-Bin']


def shift_elevation(d, dz):
    d = d.copy()
    p = std_atm_pressure(d['elev'].values + dz + d['hub_h'].values)
    d['rho'] = p / (R_D * (d['temp'].values + 273.15))
    d['ws_n'] = d['ws'].values * (d['rho'].values / C.RHO0) ** (1.0 / 3.0)
    d['xpow'] = 0.5 * d['rho'] * d['area'] * d['ws'] ** 3 / (d['rated_kw'] * 1000.0)
    d['sig_v'] = d['ti'] * d['ws_n']
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--offsets', type=float, nargs='+', default=OFFSETS)
    a = ap.parse_args()
    done = R._done(a.out)
    base = {k: load_farm(k).copy() for k in ('S', 'H')}
    for dz in a.offsets:
        for k in ('S', 'H'):
            C._CACHE[k] = shift_elevation(base[k], dz)
        for task in TASKS:
            for seed in SEEDS:
                fit, cal, te = make_task(task, seed)
                for m in METHODS:
                    key = f'elev|{dz:g}|{task}|{seed}|{m}'
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        mu, lo, hi, _, _, _ = R.fit_predict(m, fit, cal, te, seed, want_levels=False)
                        res = evaluate(te, *R._clip(mu, lo, hi), extended=False)
                        st = 'ok'
                    except Exception as e:
                        res, st = {}, f'fail: {type(e).__name__}: {e}'
                    R._write(a.out, dict(key=key, study='elev', offset=dz, task=task, seed=seed, method=m, status=st,
                                         time_s=time.time() - t0, **{k: res.get(k) for k in ('nrmse', 'picp90', 'aep_bias_pct')}))
                print(f'ELEV +{dz:g} m {task} s{seed}', flush=True)


if __name__ == '__main__':
    main()
