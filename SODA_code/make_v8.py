"""Version 8 analysis: main table over three datasets, paired tests, Fig. 4 (three panels), Fig. 2(b) smoothed."""
import paths as P
import json, glob, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figs import B, V, G, Pp, Pk, A, S, K

RES = P.RES
OUT = P.FIGDATA
DS = [('c100', 'E3', 'CIFAR-100'), ('c10', 'E3', 'CIFAR-10'), ('tin', 'TIN', 'Tiny-ImageNet')]
METH = [('nochurn', 'No churn (reference)'), ('fedavg', 'FedAvg'), ('fedrs', 'FedRS'), ('lga', 'LGA'), ('cgofed', 'CGoFed'),
        ('dfreplay', 'DF Replay'), ('soda', 'SODA (proposed)'), ('sodaA', 'SODA, adaptive $\\gamma$ (proposed)'),
        ('sodaR', 'SODA-R (proposed)'), ('sodaRp', 'SODA-R+ (proposed)'), ('sodaE', 'SODA-E (proposed)'),
        ('soda_dfr', 'SODA+DFR (proposed)')]


def runs(ds, exp, m):
    out = {}
    for f in glob.glob(f'{RES}/{exp}/{ds}_{m}_s[0-9]*.json'):
        d = json.load(open(f)); out[d['cfg']['seed']] = d
    return out


def ci(v):
    v = np.asarray(v, float)
    return float(stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def summary():
    S_ = {}
    for ds, exp, _ in DS:
        for m, _ in METH:
            R = runs(ds, exp, m)
            if not R: continue
            al = [100 * r['acc_all'] for r in R.values()]
            o = [100 * r['acc_orph'] for r in R.values() if r['acc_orph'] is not None]
            a = [100 * r['acc_act'] for r in R.values() if r['acc_act'] is not None]
            S_[f'{ds}|{m}'] = dict(all=np.mean(al), all_ci=ci(al), orph=np.mean(o) if o else None, act=np.mean(a), n=len(R),
                                   srv=np.mean([r['srv_time'] for r in R.values()]))
    return S_


def table(S_):
    L = [r'\begin{tabular}{lccccccccc}', r'\toprule',
         r'& \multicolumn{3}{c}{CIFAR-100} & \multicolumn{3}{c}{CIFAR-10} & \multicolumn{3}{c}{Tiny-ImageNet} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
         r'Method & All & Orph & Act & All & Orph & Act & All & Orph & Act \\', r'\midrule']
    best = {}
    for ds, _, _ in DS:
        for key in ['all', 'orph', 'act']:
            vals = [(S_[f'{ds}|{m}'][key], m) for m, _ in METH[1:] if f'{ds}|{m}' in S_ and S_[f'{ds}|{m}'][key] is not None]
            best[(ds, key)] = max(vals)[1] if vals else None
    for m, lab in METH:
        cells = [lab]
        for ds, _, _ in DS:
            s = S_.get(f'{ds}|{m}')
            if s is None: cells += ['n/a'] * 3; continue
            for key in ['all', 'orph', 'act']:
                v = s[key]
                if v is None: c = 'n/a'
                elif key == 'all': c = f"{v:.1f}$\\pm${s['all_ci']:.1f}"
                else: c = f'{v:.1f}'
                if m != 'nochurn' and best[(ds, key)] == m and v is not None: c = r'\textbf{' + c + '}'
                if m == 'nochurn' and key == 'orph': c = 'n/a'
                cells.append(c)
        L.append(' & '.join(cells) + r' \\')
        if m == 'nochurn': L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{RES}/table_E3.tex', 'w').write('\n'.join(L) + '\n')


def paired():
    out = {}
    comps = [('sodaRp', 'fedavg'), ('sodaRp', 'lga'), ('sodaRp', 'cgofed'), ('sodaRp', 'dfreplay'), ('sodaRp', 'soda_dfr'),
             ('sodaRp', 'sodaR'), ('sodaA', 'soda'), ('sodaA', 'dfreplay'), ('sodaR', 'fedavg'), ('sodaR', 'dfreplay'), ('sodaR', 'lga'), ('sodaR', 'cgofed'), ('soda', 'fedavg'), ('soda', 'dfreplay'),
             ('soda', 'lga'), ('soda_dfr', 'dfreplay'), ('soda_dfr', 'lga'), ('sodaE', 'fedavg')]
    for a, b in comps:
        d = []
        for ds, exp, _ in DS:
            Ra, Rb = runs(ds, exp, a), runs(ds, exp, b)
            for s in sorted(set(Ra) & set(Rb)): d.append(100 * (Ra[s]['acc_all'] - Rb[s]['acc_all']))
        if len(d) < 3: continue
        out[f'{a}>{b}'] = dict(n=len(d), wins=int(sum(x > 0 for x in d)), mean=float(np.mean(d)),
                               p=float(stats.wilcoxon(d).pvalue))
    return out


def dump(name, obj):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)


def fig_trade(S_):
    names = [('fedavg', 'FedAvg'), ('lga', 'LGA'), ('cgofed', 'CGoFed'), ('dfreplay', 'DF Replay'),
             ('soda', 'SODA'), ('sodaR', 'SODA-R'), ('sodaRp', 'SODA-R+'), ('soda_dfr', 'SODA+DFR')]
    for ds, _, _ in DS:
        act = [S_[f'{ds}|{m}']['act'] for m, _ in names]; orp = [S_[f'{ds}|{m}']['orph'] or 0.0 for m, _ in names]
        x = np.arange(len(names), dtype=float)
        top = max(act + orp) + 32
        series = [dict(id='act', kind='bar', label='Act', color=[0.62, 0.62, 0.62], x=list(x - 0.2), y=act, width=0.38),
                  dict(id='orph', kind='bar', label='Orph', color=list(B), x=list(x + 0.2), y=orp, width=0.38,
                       values=True, value_rot=90, value_gap=1.0, value_fmt='%.0f')]
        dump(f'fig_trade_{ds}', dict(name=f'fig_trade_{ds}', layout='trio', height_in=1.95, margins_in=[0.42, 0.62, 0.08, 0.06], xlabel='', ylabel='Accuracy (%)',
                                     xlim=[-0.6, len(names) - 0.4], ylim=[0, top], xticks=list(x), xticklabels=[n for _, n in names],
                                     xtickrot=40, series=series, legend='upper left', legend_cols=2, lock_ylim=True,
                                     brackets=[dict(x0=3.62, x1=7.38, y=max(act[4:] + orp[4:]) + 12, h=2.5, text='proposed', color=list(B))]))


def fig_hhi_b():
    meths = [('fedavg', 'FedAvg', K, 's', False), ('fedrs', 'FedRS', S, '>', False), ('lga', 'LGA', Pk, '<', False),
             ('cgofed', 'CGoFed', A, 'v', False), ('dfreplay', 'DF Replay', V, 'D', False),
             ('soda', 'SODA (proposed)', B, 'o', True), ('sodaR', 'SODA-R (proposed)', G, '^', True),
             ('sodaE', 'SODA-E (proposed)', Pp, 'p', True)]
    rows = []
    seeds = sorted(int(f.split('_s')[-1][:-5]) for f in glob.glob(f'{RES}/E2/nochurn_s*.json'))
    for sd in seeds:
        nc = json.load(open(f'{RES}/E2/nochurn_s{sd}.json'))
        R = {}
        for m, *_ in meths:
            f = f'{RES}/E2/{m}_s{sd}.json'
            if os.path.exists(f): R[m] = json.load(open(f))
        if len(R) < len(meths): continue
        for t in range(len(nc['final'])):
            ns = np.array([c['n'] for c in R['fedavg']['clients'] if c['task'] == t], float); sh = ns / ns.sum()
            rows.append(dict(hhi=float((sh ** 2).sum()), **{m: 100 * (nc['final'][t] - R[m]['final'][t]) for m, *_ in meths}))
    h = np.array([r['hhi'] for r in rows])
    grid = np.linspace(0.12, 0.98, 44); bw = 0.15          # Gaussian kernel regression over tasks
    Wk = np.exp(-0.5 * ((grid[:, None] - h[None, :]) / bw) ** 2); Wk /= Wk.sum(1, keepdims=True)
    series, curves = [], {}
    for m, lab, c, mk, prop in meths:
        y = Wk @ np.array([r[m] for r in rows]); curves[m] = y
        series.append(dict(id=m, label=lab, color=c, marker=mk, line='-', proposed=prop, x=list(grid), y=list(y),
                           markevery=7))
    base = min((m for m, *_ in meths[:5]), key=lambda m: curves[m][-1])
    best = min((m for m, *_ in meths[5:]), key=lambda m: curves[m][-1])
    gap = round(curves[base][-1], 1) - round(curves[best][-1], 1)
    dump('fig_hhi_forget', dict(name='fig_hhi_forget', layout='pair', height_in=2.2, xlabel='Concentration HHI$_t$',
                                ylabel='Loss vs. no churn (points)', xlim=[0.1, 1.0], ylim=[-4, 66], series=series,
                                legend='upper left', legend_cols=2, lock_ylim=True,
                                gains=[dict(type='ygap', **{'from': best, 'to': base}, at=float(grid[-1]) - 0.004, unit='diff',
                                            pos='left', text='%.1f' % gap)]))
    return dict(n_tasks=len(rows), seeds=len(set(seeds)), base=base, best=best, gap=gap,
                end={m: float(curves[m][-1]) for m in curves}, start={m: float(curves[m][0]) for m in curves},
                corr={m: float(np.corrcoef(h, [r[m] for r in rows])[0, 1]) for m, *_ in meths})


if __name__ == '__main__':
    S_ = summary(); table(S_)
    P = paired()
    out = dict(summary=S_, paired=P)
    try: fig_trade(S_)
    except KeyError as e: print('trade figure skipped, missing', e)
    out['hhi'] = fig_hhi_b()
    json.dump(out, open(f'{RES}/V8_summary.json', 'w'), indent=1, default=float)
    for k, v in S_.items(): print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items()})
    for k, v in P.items(): print(k, v)
    print(out['hhi'])
