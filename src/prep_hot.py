"""Preprocess the Hill of Towie open dataset (21 Siemens SWT-2.3-VS-82, Scotland) into the standardized ten-minute
frame of prep.py.

  python3 src/prep_hot.py 2017                 -> data/proc/hilloftowie.pkl          (unseen target farm)
  python3 src/prep_hot.py 2020 2021 2022 aero from:2020-10-01 to:2022-07-01
                                               -> data/proc/hilloftowie_aero.pkl     (documented upgrade study)

The data contain no yaw-misalignment signal; it is set to zero, as for Altahullion. The nacelle yaw position serves as
wind direction. Timestamps mark the end of each ten-minute period and are shifted to the period start.
"""
import os
import sys
import zipfile
import numpy as np
import pandas as pd
from prep import finish, std_atm_pressure, OUT, DATA

HOT = os.path.join(DATA, 'hilloftowie')
SITE_ELEV = 0.0   # site elevation not published; ISA pressure at hub height


def read_year(year):
    zf = zipfile.ZipFile(os.path.join(HOT, f'{year}.zip'))
    names = zf.namelist()
    spec = {'tblSCTurbine': ['TimeStamp', 'StationId', 'wtc_AcWindSp_mean', 'wtc_AcWindSp_stddev', 'wtc_YawPos_mean',
                             'wtc_PitcPosA_mean', 'wtc_PowerRef_endvalue'],
            'tblSCTurGrid': ['TimeStamp', 'StationId', 'wtc_ActPower_mean'],
            'tblSCTurTemp': ['TimeStamp', 'StationId', 'wtc_AmbieTmp_mean'],
            'tblSCTurFlag': ['TimeStamp', 'StationId', 'wtc_ScInOper_timeon', 'wtc_ScTurSto_timeon', 'wtc_ScGrdSto_timeon',
                             'wtc_ScEnvSto_timeon', 'wtc_ScComSto_timeon']}
    out = []
    for m in range(1, 13):
        parts = None
        for tb, cols in spec.items():
            fn = f'{tb}_{year}_{m:02d}.csv'
            if fn not in names:
                parts = None
                break
            with zf.open(fn) as f:
                d = pd.read_csv(f, usecols=lambda c: c in cols)
            d = d.drop_duplicates(['TimeStamp', 'StationId'])
            parts = d if parts is None else parts.merge(d, on=['TimeStamp', 'StationId'], how='inner')
        if parts is not None:
            out.append(parts)
    return pd.concat(out, ignore_index=True)


def main():
    years = [a for a in sys.argv[1:] if a.isdigit()]
    tag = 'hilloftowie_aero' if 'aero' in sys.argv[1:] else 'hilloftowie'
    meta = pd.read_csv(os.path.join(HOT, 'Hill_of_Towie_turbine_metadata.csv'), encoding='utf-8-sig')
    meta = meta.set_index('Station ID')
    lim = dict(a.split(':', 1) for a in sys.argv[1:] if a.startswith(('from:', 'to:')))
    raw = []
    for y in years:
        r = read_year(y)
        ts = pd.to_datetime(r['TimeStamp']) - pd.Timedelta(minutes=10)
        keep = np.ones(len(r), bool)
        if 'from' in lim:
            keep &= (ts >= pd.Timestamp(lim['from'])).values
        if 'to' in lim:
            keep &= (ts < pd.Timestamp(lim['to'])).values
        raw.append(r[keep])
    raw = pd.concat(raw, ignore_index=True)
    raw = raw[raw['StationId'].isin(meta.index)]
    t = pd.DataFrame({
        'time': pd.to_datetime(raw['TimeStamp']) - pd.Timedelta(minutes=10),
        'turbine': raw['StationId'].map(meta['Turbine Name']).values,
        'ws': raw['wtc_AcWindSp_mean'].values, 'ws_std': raw['wtc_AcWindSp_stddev'].values,
        'wdir': raw['wtc_YawPos_mean'].values % 360.0, 'yaw_err': 0.0,
        'power': raw['wtc_ActPower_mean'].values, 'temp': raw['wtc_AmbieTmp_mean'].values,
        'pitch': raw['wtc_PitcPosA_mean'].values, 'pref': raw['wtc_PowerRef_endvalue'].values,
        'inoper': raw['wtc_ScInOper_timeon'].values,
        'stops': (raw[['wtc_ScTurSto_timeon', 'wtc_ScGrdSto_timeon', 'wtc_ScEnvSto_timeon', 'wtc_ScComSto_timeon']].fillna(600).sum(axis=1)).values})
    t['farm'] = 'Hill of Towie'
    t['rated_kw'] = raw['StationId'].map(meta['Rated power (kW)']).values.astype(float)
    t['rotor_d'] = raw['StationId'].map(meta['Rotor Diameter (m)']).values.astype(float)
    t['hub_h'] = raw['StationId'].map(meta['Hub Height (m)']).values.astype(float)
    t['elev'] = SITE_ELEV
    t['pressure'] = std_atm_pressure(t['elev'] + t['hub_h'])
    t['pressure_measured'] = False
    t['data_av'] = 1.0
    t['sys_av'] = (t['inoper'] >= 600).astype(float)
    t['lost_dt'] = (t['stops'] > 0).astype(float)
    # derating: a binding power set point below rating, or pitched blades in the partial-load region
    binding = (t['pref'] < t['rated_kw'] - 10.0) & (t['power'] > t['pref'] - 0.05 * t['rated_kw'])
    t['lost_curt'] = (binding | ((t['pitch'] > 3.0) & (t['ws'] < 11.0)) | t['pref'].isna()).astype(float)
    t['status_bad'] = t[['ws', 'power', 'temp']].isna().any(axis=1)
    t = t.sort_values(['turbine', 'time']).reset_index(drop=True)
    del raw
    n_rows = len(t)
    if tag == 'hilloftowie':
        t = finish(t)
    else:
        # long record: process turbine by turbine and keep the valid records only
        parts = []
        for tb in t['turbine'].unique():
            g = finish(t[t['turbine'] == tb].copy())
            parts.append(g[g['valid']].drop(columns=['pitch', 'pref', 'inoper', 'stops']))
        t = pd.concat(parts, ignore_index=True)
    t.to_pickle(os.path.join(OUT, f'{tag}.pkl'))
    print(tag, 'rows', n_rows, 'valid', int(t['valid'].sum()))
    print('valid per turbine', t[t['valid']].groupby('turbine').size().to_dict())


if __name__ == '__main__':
    main()
