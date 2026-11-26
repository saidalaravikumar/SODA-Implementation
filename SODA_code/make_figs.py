"""Export figure JSONs (figure schema of render_figures.py) from results; then render with
render_figures.py."""
import paths as P
import json, glob, os
import numpy as np
from scipy.optimize import least_squares

RES = P.RES
OUT = P.FIGDATA
os.makedirs(OUT, exist_ok=True)
B, V, G, Pp, Pk, A, S, K = [0, .447, .698], [.835, .369, 0], [0, .62, .451], [.482, .196, .58], [.8, .475, .655], [.902, .624, 0], [.337, .706, .914], [.35, .35, .35]
STY = {  # one style per scheme, identical in every figure
    'fedavg': dict(label='FedAvg', color=V, marker='s', line='--'),
    'fedprox': dict(label='FedProx', color=A, marker='v', line=':'),
    'fedlwf': dict(label='FedLwF', color=Pk, marker='p', line=':'),
    'uecons': dict(label='UE Cons', color=K, marker='>', line='-.'),
    'dfreplay': dict(label='DF Replay', color=Pp, marker='^', line='-.'),
    'soda': dict(label='SODA (proposed)', color=G, marker='d', line='-'),
    'sodaR': dict(label='SODA-R (proposed)', color=B, marker='o', line='-', proposed=True),
    'soda_dfr': dict(label='SODA+DFR', color=S, marker='h', line='--'),
    'nochurn': dict(label='No churn', color=[.55, .55, .55], marker='none', line=':'),
}
class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return super().default(o)
_dump = json.dump
json.dump = lambda obj, fp, **kw: _dump(obj, fp, cls=NpEnc, **kw)
json.dump(STY, open(P.PALETTE, 'w'), indent=1)


def ser(key, x, y, **kw):
    d = dict(STY[key]); d.update(id=key, x=list(map(float, x)), y=list(map(float, y))); d.update(kw); return d


def fig_E1():
    C = json.load(open(f'{RES}/E1_curves.json'))
    x = np.array(C['fedavg_rho0.0']['x']); keep = x <= 118
    series = []
    rho_sty = {'fedavg_rho1.0': ('FedAvg, $\\rho$ = 1', [.55, .55, .55], 'none', ':'),
               'fedavg_rho0.5': ('FedAvg, $\\rho$ = 0.5', A, 'v', '-.'),
               'fedavg_rho0.2': ('FedAvg, $\\rho$ = 0.2', Pk, 'p', ':'),
               'fedavg_rho0.0': ('FedAvg, $\\rho$ = 0', V, 's', '--')}
    for k, (lab, c, mk, ls) in rho_sty.items():
        series.append(dict(id=k, label=lab, color=c, marker=mk, line=ls, x=list(x[keep]), y=list(100 * np.array(C[k]['m'])[keep]), markevery=6))
    for k in ['dfreplay', 'soda', 'sodaR']:
        if f'{k}_rho0.0' in C:
            series.append(ser(k, x[keep], 100 * np.array(C[f'{k}_rho0.0']['m'])[keep], markevery=[i for i in range(0, int(keep.sum()), 6)]))
    series.append(dict(kind='vline', x=40))
    gains = []
    last = float(x[keep][-1]) - 2
    if 'sodaR_rho0.0' in C:
        gains.append(dict(type='ygap', **{'from': 'sodaR', 'to': 'fedavg_rho0.0'}, at=100, unit='diff', fmt='+%.1f', pos='right'))
    gains.append(dict(type='callout', point=[40.5, 55], text_at=[22, 58], text='holders leave', bold=False, color=[.3, .3, .3], ha='center'))
    gains.append(dict(type='callout', point=[49.5, 40], text_at=[70, 47], text='detected, rolled back', bold=False, color=G, ha='left'))
    json.dump(dict(name='fig_e1_curves', layout='col', xlabel='Round', ylabel='Accuracy of probe task (%)',
                   xlim=[0, 120], ylim=[-2, 92], lock_ylim=True, series=series, gains=gains, legend_cols=2, legend='upper center'), open(f'{OUT}/fig_e1_curves.json', 'w'))


def fig_E1_floor():
    F = json.load(open(f'{RES}/E1_fits.json'))
    rhos = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    fin = np.array([F[f'fedavg_rho{r}']['final'] for r in rhos]); ref = fin[-1]
    kept = 100 * fin / ref
    series = [dict(id='meas', label='FedAvg', color=V, marker='s', line='--', x=rhos, y=list(kept))]
    for k in ['sodaR', 'soda']:
        if f'{k}_rho0.0' in F:
            v = 100 * F[f'{k}_rho0.0']['final'] / ref
            d = dict(STY[k]); d.update(kind='hline', y=float(v), line='-.' if k == 'soda' else '-'); d.pop('marker', None)
            d['label'] = d['label'] + ', $\\rho$ = 0'; series.append(d)
    gains = [dict(type='callout', point=[0.1, float(kept[1])], text_at=[0.3, 6], text='10%% of data: %.0f%%' % kept[1], bold=False, color=V, ha='left')]
    if 'soda_rho0.0' in F:
        gains.append(dict(type='ellipse', center=[0.5, float(kept[4])], size=[0.12, 14], color=[.25, .25, .25], text='SODA ($\\rho$ = 0) = FedAvg ($\\rho$ = 0.5)', text_at=[0.03, 82], ha='left', weight='normal'))
    json.dump(dict(name='fig_e1_floor', layout='col', xlabel='Retained share $\\rho$ of the probe data', ylabel='Accuracy kept at round 118 (%)',
                   xlim=[-0.02, 1.02], ylim=[-5, 140], lock_ylim=True, series=series, legend='lower right', gains=gains), open(f'{OUT}/fig_e1_floor.json', 'w'))
    return kept


def fig_E2():
    rows = json.load(open(f'{RES}/E2_rows.json'))
    hh = np.array([r['hhi'] for r in rows]); fa = 100 * np.array([r['nochurn'] - r['fedavg'] for r in rows])
    fs = 100 * np.array([r['nochurn'] - r['soda'] for r in rows]); orph = np.array([r['orph'] for r in rows], float)
    edges = [0, 0.1, 0.2, 0.35, 0.6, 1.01]; xc, ma, msd, po = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (hh >= lo) & (hh < hi)
        if k.sum() < 2: continue
        xc.append(hh[k].mean()); ma.append((fa[k].mean(), fa[k].std() / np.sqrt(k.sum()))); msd.append((fs[k].mean(), fs[k].std() / np.sqrt(k.sum()))); po.append(100 * orph[k].mean())
    series = [dict(kind='scatter', label='', x=list(hh), y=list(fa), color=V, size=6, alpha=0.35),
              ser('fedavg', xc, [m[0] for m in ma], kind='errorbar', err=[m[1] for m in ma]),
              ser('soda', xc, [m[0] for m in msd], kind='errorbar', err=[m[1] for m in msd]),
              dict(id='po', label='Tasks orphaned (%)', color=K, marker='o', open=True, line=':', x=xc, y=po)]
    json.dump(dict(name='fig_e2_hhi', layout='col', xlabel='Concentration HHI$_t$', ylabel='Forgetting vs. no churn (points)',
                   xlim=[0, 1.02], series=series, legend='upper left',
                   gains=[dict(type='ygap', **{'from': 'fedavg', 'to': 'soda'}, at=float(xc[-1]), unit='diff', fmt='%.1f', pos='left')]),
              open(f'{OUT}/fig_e2_hhi.json', 'w'))


def fig_E3(ds):
    C = json.load(open(f'{RES}/E3_curves_{ds}.json'))
    series = []
    for k in ['nochurn', 'fedavg', 'dfreplay', 'soda', 'sodaR']:
        if k in C:
            series.append(ser(k, C[k]['x'], 100 * np.array(C[k]['m']), markevery=8))
    xe = C['fedavg']['x'][-1]
    gains = [dict(type='ygap', **{'from': 'sodaR', 'to': 'fedavg'}, at=xe, unit='diff', fmt='+%.1f', pos='left')] if 'sodaR' in C else []
    gains.append(dict(type='ellipse', members=['sodaR', 'soda', 'dfreplay'], at=C['fedavg']['x'][-1] - 20, width=0.035, pad=0.03,
                      text='protected', text_at=[C['fedavg']['x'][-1] - 45, 28] if ds == 'c100' else [C['fedavg']['x'][-1] - 35, 94], color=[.25, .25, .25]))
    name = 'CIFAR-100' if ds == 'c100' else 'CIFAR-10'
    json.dump(dict(name=f'fig_e3_{ds}', layout='pair', xlabel='Round', ylabel=f'All task accuracy, {name} (%)',
                   series=series, gains=gains, legend='lower left' if ds == 'c100' else 'lower right', lock_ylim=True,
                   ylim=[15, 92] if ds == 'c100' else [15, 100]), open(f'{OUT}/fig_e3_{ds}.json', 'w'))


if __name__ == '__main__':
    import sys
    for f in sys.argv[1:] or ['E1', 'E1f', 'E2', 'E3']:
        if f == 'E1': fig_E1()
        if f == 'E1f': print('beta', fig_E1_floor())
        if f == 'E2': fig_E2()
        if f == 'E3': fig_E3('c100'); fig_E3('c10')
