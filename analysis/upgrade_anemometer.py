import os
"""Change of the nacelle anemometer of each Hill of Towie turbine relative to the mean of its three nearest
neighbors (records with 4 to 12 m/s), October to June after the upgrade against October to June before."""
import sys, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)
import upgrade_study as U

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
d = U.load_target()
nb = U.neighbour_inputs(d)
d = d.loc[nb.index]
rows = []
for tb in sorted(d['turbine'].unique()):
    m = (d['turbine'] == tb).values
    own, ref, t = d.loc[m, 'ws_n'].values, nb.loc[m, 'ws_n'].values, d.loc[m, 'time']
    sel = (own > 4) & (own < 12)
    pre = (t < U.PRE[1]).values
    post = (t >= U.POST[0]).values
    r_pre = own[sel & pre].mean() / ref[sel & pre].mean()
    r_post = own[sel & post].mean() / ref[sel & post].mean()
    rows.append(dict(turbine=tb, ratio_pre=r_pre, ratio_post=r_post, change_pct=100 * (r_post / r_pre - 1),
                     n_pre=int((sel & pre).sum()), n_post=int((sel & post).sum())))
c = pd.DataFrame(rows)
c.to_csv(os.path.join(OUT, 'upgrade_anemometer.csv'), index=False)
o = c[c['turbine'] != 'T13']['change_pct']
print(c.round(3).to_string(index=False))
print(f"T13 {c.loc[c['turbine'] == 'T13', 'change_pct'].item():+.2f}%  others: median {o.median():+.2f}%, range {o.min():+.2f}% to {o.max():+.2f}%, sd {o.std():.2f}%")
