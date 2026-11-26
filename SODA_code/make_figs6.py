"""Figure JSONs (figure schema of render_figures.py) added in version_12:
  fig_hhi_orph   P[task fully orphaned] vs HHI: Corollary 1(i) bound, Monte Carlo, measured runs
  fig_hhi_forget measured forgetting vs HHI bins, FedAvg and SODA (random scenario, 60 tasks)
  fig_trade_c100 / fig_trade_c10  orphaned vs active accuracy, mean and 95% CI over five seeds
"""
import paths as P
import json, os, sys
import numpy as np
import scipy.stats as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figs import B, V, G, Pp, Pk, A, S, K   # palette shared with all earlier figures

RES = P.RES
OUT = P.FIGDATA


def dump(name, obj):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)


def ci(x):
    x = np.asarray(x, float)
    return float(st.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def fig_hhi():
    rows = json.load(open(f'{RES}/E2_rows.json'))
    p = 0.6                                   # departure probability of a holder in the random scenario
    # Monte Carlo of the random scenario's split: m in {1,2,4,8,16} holders, Dirichlet(0.5) shares,
    # every holder leaves independently with probability p (Corollary 1(i)).
    rng = np.random.default_rng(0)
    H, O = [], []
    for _ in range(200000):
        m = rng.choice([1, 2, 4, 8, 16]); sh = rng.dirichlet(0.5 * np.ones(m)) if m > 1 else np.ones(1)
        H.append((sh ** 2).sum()); O.append(float((rng.random(m) < p).all()))
    H, O = np.array(H), np.array(O)
    edges = np.linspace(0.05, 1.0, 12)
    xm, ym = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (H >= a) & (H < b) if b < 1 else (H >= a)
        if k.sum() > 200: xm.append(H[k].mean()); ym.append(100 * O[k].mean())
    xb = np.linspace(0.05, 1, 60)
    bins = [(0, .2), (.2, .4), (.4, .6), (.6, 1.01)]
    xe, ye = [], []
    for a, b in bins:
        r = [x for x in rows if a <= x['hhi'] < b]
        xe.append(np.mean([x['hhi'] for x in r])); ye.append(100 * np.mean([x['orph'] for x in r]))
    series = [dict(id='bound', label='Bound $p^{1/\\mathrm{HHI}}$', color=K, marker='none', line='--', x=list(xb), y=list(100 * p ** (1 / xb))),
              dict(id='mc', label='Monte Carlo', color=B, marker='o', line='-', open=True, x=xm, y=ym),
              dict(id='meas', label='Measured (%d tasks)' % len(rows), color=V, marker='s', line='none', x=xe, y=ye)]
    dump('fig_hhi_orph', dict(name='fig_hhi_orph', layout='pair', height_in=2.2, xlabel='Concentration HHI$_t$', ylabel='Fully orphaned (%)',
                              xlim=[0, 1.04], ylim=[0, 70], series=series, legend='upper left',
                              gains=[dict(type='callout', point=[0.25, 100 * p ** 4], text_at=[0.5, 12], text='equal shares, $m_t=4$',
                                          bold=False, color=K, ha='left')]))
    # (b) measured loss vs. no churn per HHI bin, every method of the random scenario (six seeds, 60 tasks)
    meths = [('fedavg', 'FedAvg', K, 's', '-', False), ('fedprox', 'FedProx', A, 'v', '-', False),
             ('fedlwf', 'FedLwF', Pk, '<', '-', False), ('fedrs', 'FedRS', S, '>', '-', False),
             ('dfreplay', 'DF Replay', V, 'D', '-', False), ('soda', 'SODA (proposed)', B, 'o', '-', True),
             ('sodaR', 'SODA-R (proposed)', G, '^', '-', True), ('sodaE', 'SODA-E (proposed)', Pp, 'p', '-', True)]
    rows2 = []
    for sd in range(6):
        nc = json.load(open(f'{RES}/E2/nochurn_s{sd}.json'))
        cl = nc['clients']; T = len(nc['final'])
        R = {m: json.load(open(f'{RES}/E2/{m}_s{sd}.json')) for m, *_ in meths}
        fa0 = R['fedavg']
        for t in range(T):
            ns = np.array([c['n'] for c in fa0['clients'] if c['task'] == t], float); sh = ns / ns.sum()
            rows2.append(dict(hhi=float((sh ** 2).sum()), **{m: 100 * (nc['final'][t] - R[m]['final'][t]) for m, *_ in meths}))
    xc = [np.mean([r['hhi'] for r in rows2 if a <= r['hhi'] < b]) for a, b in bins]
    series, means = [], {}
    for m, lab, c, mk, ls, prop in meths:
        y = [float(np.mean([r[m] for r in rows2 if a <= r['hhi'] < b])) for a, b in bins]
        means[m] = y
        series.append(dict(id=m, label=lab, color=c, marker=mk, line=ls, proposed=prop, x=xc, y=y))
    base = min((m for m, *_ in meths[:5]), key=lambda m: means[m][-1])     # best baseline on the most concentrated bin
    best = min((m for m, *_ in meths[5:]), key=lambda m: means[m][-1])
    dump('fig_hhi_forget', dict(name='fig_hhi_forget', layout='pair', height_in=2.2, xlabel='Concentration HHI$_t$ (bin mean)',
                                ylabel='Loss vs. no churn (points)', xlim=[0.08, 0.98], ylim=[-6, 62], series=series,
                                legend='upper left', legend_cols=2, lock_ylim=True,
                                gains=[dict(type='ygap', **{'from': best, 'to': base}, at=xc[-1], unit='diff', pos='left',
                                            text='%.1f' % (round(means[base][-1], 1) - round(means[best][-1], 1)))]))
    json.dump(dict(bins=[list(b) for b in bins], xc=xc, means=means, n=[sum(a <= r['hhi'] < b for r in rows2) for a, b in bins],
                   best=best, base=base, orph_meas=ye), open(f'{RES}/E2_methods.json', 'w'), indent=1, default=float)
    return dict(orph_meas=ye)


def fig_trade():
    """Grouped bars per method: accuracy on tasks with holders (Act) and on orphaned tasks (Orph), mean of five seeds."""
    names = [('fedavg', 'FedAvg'), ('fedrs', 'FedRS'), ('dfreplay', 'DF Replay'),
             ('soda', 'SODA'), ('sodaR', 'SODA-R'), ('sodaE', 'SODA-E'), ('soda_dfr', 'SODA+DFR')]
    out = {}
    for ds in ['c100', 'c10']:
        act, orp = [], []
        for m, lab in names:
            a_, o_ = [], []
            for s in range(5):
                d = json.load(open(f'{RES}/E3/{ds}_{m}_s{s}.json'))
                a_.append(100 * d['acc_act'])
                if d['acc_orph'] is not None: o_.append(100 * d['acc_orph'])
            act.append(float(np.mean(a_))); orp.append(float(np.mean(o_)))
            out[f'{ds}_{m}'] = dict(act=act[-1], orph=orp[-1])
        x = np.arange(len(names), dtype=float)
        top = 112 if ds == 'c10' else 90
        series = [dict(id='act', kind='bar', label='Tasks with holders (Act)', color=[0.62, 0.62, 0.62], x=list(x - 0.2), y=act, width=0.38),
                  dict(id='orph', kind='bar', label='Orphaned tasks (Orph)', color=list(B), x=list(x + 0.2), y=orp, width=0.38,
                       values=True, value_rot=0, value_gap=1.0)]
        gain = orp[4] - orp[0]
        dump(f'fig_trade_{ds}', dict(name=f'fig_trade_{ds}', layout='pair', height_in=2.25, xlabel='', ylabel='Accuracy (%)',
                                     xlim=[-0.6, len(names) - 0.4], ylim=[0, top], xticks=list(x), xticklabels=[n for _, n in names],
                                     xtickrot=30, series=series, legend='upper left', lock_ylim=True,
                                     brackets=[dict(x0=2.62, x1=6.38, y=max(act[3:] + orp[3:]) + 9, h=2.5, text='proposed', color=list(B))],
                                     gains=[dict(type='callout', point=[4.3, orp[4] + 7.5], text_at=[5.6, max(act[3:] + orp[3:]) + 20],
                                                 text='+%.1f vs. FedAvg' % gain, color=list(G))]))
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    r = dict(hhi=fig_hhi(), trade=fig_trade())
    json.dump(r, open(f'{RES}/FIG6_values.json', 'w'), indent=1, default=float)
    print(json.dumps(r, indent=1, default=lambda v: round(float(v), 2))[:1500])
