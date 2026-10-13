"""Preprocess Kelmarsh 2018 and Penmanshiel 2017 (WT11-15) SCADA data into compact per-farm pickles
with standardized columns and the validity filter shared by all methods.

Run from the repository root:  python3 src/prep.py
"""
import io
import os
import sys
import zipfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(DATA, 'proc')
os.makedirs(OUT, exist_ok=True)

R_D = 287.05
RHO0 = 1.225
N_LAG = 5  # history length (10-min steps) for LSTM baseline (inputs only)


def std_atm_pressure(h):
    """ISA pressure [Pa] at altitude h [m]."""
    return 101325.0 * (1.0 - 2.25577e-5 * h) ** 5.25588


def read_greenbyte(zf, member, header_prefix):
    with zf.open(member) as f:
        raw = f.read().decode('utf-8', 'replace').split('\n')
    start = [i for i, l in enumerate(raw[:60]) if l.startswith(header_prefix)][0]
    return raw[start:]


COLMAP = {
    '# Date and time': 'time',
    'Wind speed (m/s)': 'ws',
    'Wind speed, Standard deviation (m/s)': 'ws_std',
    'Wind direction (°)': 'wdir',
    'Vane position 1+2 (°)': 'yaw_err',
    'Power (kW)': 'power',
    'Nacelle ambient temperature (°C)': 'temp',
    'Data Availability': 'data_av',
    'Time-based System Avail.': 'sys_av',
    'Lost Production to Downtime (kWh)': 'lost_dt',
    'Lost Production to Curtailment (Total) (kWh)': 'lost_curt',
    'Density adjusted wind speed (m/s)': 'ws_dens_greenbyte',  # kept only for a sanity check
}


def load_greenbyte_farm(zpath, static_csv, farm):
    st = pd.read_csv(static_csv, encoding='utf-8-sig').dropna(subset=['Title'])
    zf = zipfile.ZipFile(zpath)
    names = [i.filename for i in zf.infolist()]
    frames = []
    for _, row in st.iterrows():
        title = row['Title']
        tid = title.split()[-1]
        dn = [n for n in names if n.startswith(f'Turbine_Data_{farm}_{int(tid)}_') or n.startswith(f'Turbine_Data_{farm}_{tid}_')]
        if not dn:
            continue
        sn = [n for n in names if n.startswith(f'Status_{farm}_{int(tid)}_') or n.startswith(f'Status_{farm}_{tid}_')]
        lines = read_greenbyte(zf, dn[0], '# Date')
        hdr = pd.read_csv(io.StringIO('\n'.join(lines[:3])), nrows=0)
        cols = {c: c.replace('\n', ' ').strip() for c in hdr.columns}
        inv = {v: k for k, v in cols.items()}
        use = [inv[c] for c in COLMAP if c in inv]
        df = pd.read_csv(io.StringIO('\n'.join(lines)), usecols=use, low_memory=False)
        df = df.rename(columns={k: COLMAP[cols[k]] for k in use})
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time').reset_index(drop=True)
        # status events -> flag 10-min windows overlapping Stop / Warning / Communication events
        stl = read_greenbyte(zf, sn[0], 'Timestamp start')
        ev = pd.read_csv(io.StringIO('\n'.join(stl)))
        # Stop/Communication always; Warnings only when they carry an IEC availability category
        # (production-relevant); plus any event in a non-normal IEC category.
        bad_iec = ['Partial Performance', 'Forced outage', 'Requested Shutdown', 'Scheduled Maintenance',
                   'Out of Electrical Specification']
        sel = ev['Status'].isin(['Stop', 'Communication']) | ((ev['Status'] == 'Warning') & ev['IEC category'].notna()) \
            | ev['IEC category'].isin(bad_iec)
        ev = ev[sel].copy()
        ev['t0'] = pd.to_datetime(ev['Timestamp start'])
        ev['t1'] = pd.to_datetime(ev['Timestamp end'], errors='coerce')
        ev['t1'] = ev['t1'].fillna(ev['t0'] + pd.Timedelta(minutes=10))
        flag = np.zeros(len(df), bool)
        tw0 = df['time'].values  # Greenbyte timestamp = start of 10-min window
        tw1 = tw0 + np.timedelta64(10, 'm')
        for a, b in zip(ev['t0'].values, ev['t1'].values):
            i0 = np.searchsorted(tw1, a, side='right')
            i1 = np.searchsorted(tw0, b, side='left')
            flag[i0:i1] = True
        df['status_bad'] = flag
        df['farm'] = farm
        df['turbine'] = f'{farm[:3]}{int(tid):02d}'
        df['rated_kw'] = float(row['Rated power (kW)'])
        df['rotor_d'] = float(row['Rotor Diameter (m)'])
        df['hub_h'] = float(row['Hub Height (m)'])
        df['elev'] = float(row['Elevation (m)'])
        df['model'] = row['Model']
        # pressure: no barometer in Greenbyte export -> ISA at (site elevation + hub height)
        df['pressure'] = std_atm_pressure(df['elev'] + df['hub_h'])
        df['pressure_measured'] = False
        frames.append(df)
        print(farm, title, df.shape, 'status-flagged frac %.3f' % flag.mean(), flush=True)
    return pd.concat(frames, ignore_index=True)


def finish(df):
    T = df['temp'] + 273.15
    df['rho'] = df['pressure'] / (R_D * T)
    df['ws_n'] = df['ws'] * (df['rho'] / RHO0) ** (1.0 / 3.0)
    df['ti'] = df['ws_std'] / df['ws'].clip(lower=0.5)
    df['p_norm'] = df['power'] / df['rated_kw']
    # history features (inputs only, no past power) on the regular 10-min grid per turbine
    out = []
    for tb, g in df.groupby('turbine'):
        g = g.set_index('time').sort_index()
        g = g[~g.index.duplicated()]
        full = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq='10min'))
        for lag in range(1, N_LAG + 1):
            sh = full[['ws', 'temp']].shift(lag)
            g[f'ws_lag{lag}'] = sh['ws'].reindex(g.index)
        g = g.reset_index().rename(columns={'index': 'time'})
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    for lag in range(1, N_LAG + 1):
        df[f'ws_lag{lag}'] = df[f'ws_lag{lag}'].fillna(df['ws'])
    # ---- validity filter (identical for all methods) ----
    need = ['ws', 'power', 'temp', 'pressure']
    ok = df[need].notna().all(axis=1)
    ok &= df['ws_std'].notna() & df['wdir'].notna() & df['yaw_err'].notna()
    ok &= (df['ws_std'] > 0)
    ok &= (df['data_av'] >= 0.999) & (df['sys_av'] >= 0.999)
    ok &= (df['lost_dt'].fillna(1) == 0) & (df['lost_curt'].fillna(1) == 0)
    ok &= ~df['status_bad']
    ok &= (df['ws'] > 0) & (df['ws'] < 25)
    ok &= (df['p_norm'] > -0.02) & (df['p_norm'] < 1.05)
    # unflagged stops: (near) zero power at clearly productive wind speed
    ok &= ~((df['p_norm'] <= 0.01) & (df['ws'] >= 5.0))
    df['valid'] = ok
    return df


def main():
    t = load_greenbyte_farm(os.path.join(DATA, 'Kelmarsh_SCADA_2018_3084.zip'),
                            os.path.join(DATA, 'Kelmarsh_WT_static.csv'), 'Kelmarsh')
    t = finish(t)
    t.to_pickle(os.path.join(OUT, 'kelmarsh.pkl'))
    print('Kelmarsh rows', len(t), 'valid', int(t.valid.sum()))
    t = load_greenbyte_farm(os.path.join(DATA, 'Penmanshiel_SCADA_2017_WT11-15_3115.zip'),
                            os.path.join(DATA, 'Penmanshiel_WT_static.csv'), 'Penmanshiel')
    t = finish(t)
    t.to_pickle(os.path.join(OUT, 'penmanshiel.pkl'))
    print('Penmanshiel rows', len(t), 'valid', int(t.valid.sum()))


if __name__ == '__main__':
    main()
