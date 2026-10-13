"""Preprocess the Altahullion SCADA data into the same standardized frame as prep.py.
Run from the repository root:  python3 src/prep_alta.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from prep import finish, std_atm_pressure, OUT, DATA

SITE_ELEV = 262.0  # m MSL, LiDAR deployment location near T11 (ZXMS-RES033-REP01 deployment report)
SRC = os.path.join(DATA, 'altahullion', 'x', 'turbine_data', 'scada_df_ALTA2_20250904_20260301.parquet')
META = os.path.join(DATA, 'altahullion', 'Altahullion_turbine_metadata.csv')


def main():
    meta = pd.read_csv(META, encoding='utf-8-sig')
    meta = meta.dropna(subset=['Station ID'])
    sid2row = {str(int(r['Station ID'])): r for _, r in meta.iterrows()}
    d = pd.read_parquet(SRC)
    frames = []
    for sid in d.columns.get_level_values(0).unique():
        g = d[sid]
        r = sid2row[str(sid)]
        df = pd.DataFrame({
            'time': pd.to_datetime(d.index),
            'ws': g['AcWindSp_AcWindSp_mean'].values,
            'ws_std': g['AcWindSp_AcWindSp_stddev'].values,
            'wdir': g['YawPos_Value_mean'].values,          # nacelle position as direction proxy
            'yaw_err': np.zeros(len(g)),                     # not available -> constant 0 for all methods
            'power': g['ActPower_Value_mean'].values,
            'temp': g['AmbieTmp_Value_mean'].values,
        })
        ok_av = (g['TurbinOK_TurbinOK_timeon'].values >= 599.5) & (g['ScReToOp_ScReToOp_timeon'].values >= 599.5)
        curt = (g['PowerRed_PowerRed_timeon'].fillna(600).values > 0) | (g['PowerRef_PowerRef_min'].fillna(0).values < 1329.5)
        smin, smax = g['WTOperSt_WTOperSt_min'].values, g['WTOperSt_WTOperSt_max'].values
        state_ok = np.isin(smin, [0, 1, 3]) & np.isin(smax, [0, 1, 3])
        df['data_av'] = ok_av.astype(float)
        df['sys_av'] = 1.0
        df['lost_dt'] = 0.0
        df['lost_curt'] = curt.astype(float)
        df['status_bad'] = ~state_ok
        df['farm'] = 'Altahullion'
        df['turbine'] = 'Alt' + r['Turbine Name'][1:]
        df['rated_kw'] = float(r['Rated power (kW)'])
        df['rotor_d'] = float(r['Rotor Diameter (m)'])
        df['hub_h'] = float(r['Hub Height (m)'])
        df['elev'] = SITE_ELEV
        df['model'] = r['Model']
        df['pressure'] = std_atm_pressure(df['elev'] + df['hub_h'])
        df['pressure_measured'] = False
        df['ws_dens_greenbyte'] = np.nan
        n = len(df)
        print(df['turbine'].iloc[0], sid, 'rows', n, 'avail-ok %.3f' % ok_av.mean(), 'curtailed %.3f' % curt.mean(),
              'state-ok %.3f' % state_ok.mean(), flush=True)
        frames.append(df)
    t = pd.concat(frames, ignore_index=True)
    t = finish(t)
    t.to_pickle(os.path.join(OUT, 'altahullion.pkl'))
    v = t[t.valid]
    print('Altahullion rows', len(t), 'valid', int(t.valid.sum()))
    print('valid per turbine', v.turbine.value_counts().sort_index().to_dict())
    print('valid per month', v.time.dt.month.value_counts().sort_index().to_dict())
    print('valid ws>=9 frac %.3f, ws>=12 frac %.3f' % ((v.ws >= 9).mean(), (v.ws >= 12).mean()))
    print('rho by month', v.groupby(v.time.dt.month).rho.mean().round(3).to_dict())


if __name__ == '__main__':
    main()
