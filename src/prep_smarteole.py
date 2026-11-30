"""Preprocess the SMARTEOLE open dataset (Senvion MM82, northern France, February to May 2020) into the standardized
ten-minute frame of prep.py. The one-minute statistics are aggregated to ten minutes; the wind-speed standard
deviation combines the within-minute and between-minute variances. SMV6 carried the wake-steering controller and
SMV5 stands in its wake, so both are excluded.

Run from the repository root:  python3 src/prep_smarteole.py
"""
import os
import numpy as np
import pandas as pd
from prep import finish, std_atm_pressure, OUT, DATA

SRC = os.path.join(DATA, 'smarteole', 'SMARTEOLE-WFC-open-dataset', 'SMARTEOLE_WakeSteering_SCADA_1minData.csv')
TURBINES = [1, 2, 3, 4, 7]
RATED_KW, ROTOR_D, HUB_H = 2050.0, 82.0, 80.0
SITE_ELEV = 0.0   # site elevation not published; ISA pressure at hub height


def main():
    raw = pd.read_csv(SRC, parse_dates=['time'])
    raw = raw.sort_values('time')
    frames = []
    for k in TURBINES:
        c = lambda v, s: f'{v}_{k}_{s}'
        d = pd.DataFrame({'time': raw['time'],
                          'ws': raw[c('wind_speed', 'avg')], 'ws_s1': raw[c('wind_speed', 'std')],
                          'cnt': raw[c('wind_speed', 'count')], 'power': raw[c('active_power', 'avg')],
                          'temp': raw[c('temperature', 'avg')], 'wdir': raw[c('wind_direction', 'avg')],
                          'vane': raw[c('wind_vane', 'avg')], 'derate': raw[f'derate_{k}'] if f'derate_{k}' in raw else 0.0})
        d['t10'] = d['time'].dt.floor('10min')
        g = d.groupby('t10')
        ws = g['ws'].mean()
        var_between = g['ws'].var(ddof=0)
        var_within = g['ws_s1'].apply(lambda x: np.mean(x ** 2))
        ang = np.deg2rad(d['wdir'])
        wd = np.rad2deg(np.arctan2(np.sin(ang).groupby(d['t10']).mean(), np.cos(ang).groupby(d['t10']).mean())) % 360
        agg = pd.DataFrame({'ws': ws, 'ws_std': np.sqrt(var_between + var_within), 'power': g['power'].mean(),
                            'temp': g['temp'].mean(), 'wdir': wd, 'yaw_err': g['vane'].mean(),
                            'n_min': g['ws'].count(), 'min_cnt': g['cnt'].min(), 'derate_max': g['derate'].max()})
        agg = agg.reset_index().rename(columns={'t10': 'time'})
        agg['farm'] = 'SMARTEOLE'
        agg['turbine'] = f'SMV{k}'
        agg['rated_kw'] = RATED_KW
        agg['rotor_d'] = ROTOR_D
        agg['hub_h'] = HUB_H
        agg['elev'] = SITE_ELEV
        agg['pressure'] = std_atm_pressure(agg['elev'] + agg['hub_h'])
        agg['pressure_measured'] = False
        complete = (agg['n_min'] == 10) & (agg['min_cnt'] >= 50)
        agg['data_av'] = complete.astype(float)
        agg['sys_av'] = 1.0
        agg['lost_dt'] = 0.0
        agg['lost_curt'] = np.where(agg['derate_max'].fillna(1) > 0, 1.0, 0.0)
        agg['status_bad'] = ~complete
        frames.append(agg)
    t = pd.concat(frames, ignore_index=True)
    t = finish(t)
    t.to_pickle(os.path.join(OUT, 'smarteole.pkl'))
    print('SMARTEOLE rows', len(t), 'valid', int(t['valid'].sum()))
    print('valid per turbine', t[t['valid']].groupby('turbine').size().to_dict())
    print('valid per month', t[t['valid']].groupby(t['time'].dt.month).size().to_dict())


if __name__ == '__main__':
    main()
