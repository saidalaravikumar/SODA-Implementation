"""Figure JSONs (figure schema of render_figures.py) for the version_4 experiments."""
import paths as P
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figs import STY, ser, B, V, G, Pp, Pk, A, S, K   # same palette and scheme styles as version_1

RES = P.RES
OUT = P.FIGDATA


def dump(name, obj):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)


def fig_det():
    d = json.load(open(f'{RES}/DET_summary.json'))
    qs = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    get = lambda part, m, key: [100 * d[f'q{q}_{part}']['acc'][m][key] for q in qs if f'q{q}_{part}' in d]
    qu = [q for q in qs if f'q{q}_u' in d]; qn = [q for q in qs if f'q{q}_nu' in d]
    series = [dict(id='cu', label='Individual, uniform', color=B, marker='o', line='-', proposed=True, x=qu, y=get('u', 'client', 'prec')),
              dict(id='su', label='Secure aggregate, uniform', color=G, marker='d', line='--', x=qu, y=get('u', 'secagg', 'prec')),
              dict(id='cn', label='Individual, nonuniform', color=V, marker='s', line='-.', x=qn, y=get('nu', 'client', 'prec')),
              dict(id='n3', label='Aggregate + noise 3$\\sigma_0$', color=K, marker='^', line=':', x=qu, y=get('u', 'noise3.0', 'prec')),
              dict(id='rec', label='Recall, noise free tests', color=Pp, marker='none', line='-', x=qu, y=get('u', 'client', 'rec'))]
    dump('fig_det_prec', dict(name='fig_det_prec', layout='col', xlabel='Participation probability $q$', ylabel='Precision (%)',
                              xlim=[0.05, 1.05], ylim=[0, 168], yticks=[0, 20, 40, 60, 80, 100], lock_ylim=True, series=series, legend='upper center', legend_cols=2,
                              gains=[dict(type='callout', point=[0.1, get('u', 'client', 'prec')[0]], text_at=[0.42, 50], text='holder absent for $W$ rounds', bold=False, color=B, ha='left')]))
    tot = np.zeros((10, 2))
    for v in d.values(): tot += np.array(v['share_bins'])
    xs, ys = [], []
    for b in range(10):
        if tot[b, 0] >= 10:
            xs.append(10 ** (b / 2 - 5 + 0.25)); ys.append(100 * tot[b, 1] / tot[b, 0])
    series = [dict(id='agg', label='Secure aggregate test', color=G, marker='d', line='-', x=xs, y=ys),
              dict(kind='hline', y=100.0, line=':', label='Individual test')]
    dump('fig_det_cancel', dict(name='fig_det_cancel', layout='col', xlabel='Share of class $c$ in the round', ylabel='Rounds with a certificate (%)',
                                xscale='log', xlim=[1e-3, 1], ylim=[55, 105], lock_ylim=True, series=series, legend='lower right',
                                gains=[dict(type='callout', point=[xs[0], ys[0]], text_at=[0.012, 70], text='cancelled by non holders', bold=False, color=G, ha='left')]))


def fig_cnn():
    C = json.load(open(f'{RES}/CNN_curves.json'))
    STY2 = dict(STY); STY2['sodaE'] = dict(label='SODA-E (proposed)', color=B, marker='o', line='-', proposed=True)
    STY2['sodaR'] = dict(label='SODA-R (proposed)', color=A, marker='h', line='--')
    series = []
    for k in ['nochurn', 'fedavg', 'dfreplay', 'soda', 'sodaR', 'sodaE']:
        if k in C:
            dd = dict(STY2[k]); dd.update(id=k, x=C[k]['x'], y=list(100 * np.array(C[k]['m'])), markevery=4); series.append(dd)
    xe = C['fedavg']['x'][-1]
    gains = [dict(type='ygap', **{'from': 'sodaE', 'to': 'fedavg'}, at=xe, unit='diff', fmt='+%.1f', pos='left')] if 'sodaE' in C else []
    dump('fig_cnn', dict(name='fig_cnn', layout='col', xlabel='Round', ylabel='All task accuracy, trainable CNN (%)',
                         series=series, gains=gains, legend='upper right', ylim=[5, 55], lock_ylim=True, legend_cols=2))


def fig_dir():
    d = json.load(open(f'{RES}/DIR_summary.json'))
    al = [0.01, 0.1, 0.3, 0.5, 1.0, 10.0]
    STY2 = dict(STY); STY2['fedrs'] = dict(label='FedRS', color=A, marker='v', line=':')
    STY2['rasoda'] = dict(label='RA-SODA (proposed)', color=B, marker='o', line='-', proposed=True)
    for metric, yl, nm in [('all', 'All class accuracy (%)', 'fig_dir_all'), ('low', 'Low support class accuracy (%)', 'fig_dir_low')]:
        series = []
        for k in ['fedavg', 'fedrs', 'soda', 'rasoda']:
            xs, ys = [], []
            for a in al:
                v = d.get(f'a{a}|{k}')
                if v and v[metric][0] == v[metric][0]: xs.append(a); ys.append(v[metric][0])
            dd = dict(STY2[k]); dd.update(id=k, x=xs, y=ys); series.append(dd)
        dump(nm, dict(name=nm, layout='pair', xlabel='Dirichlet concentration $\\alpha$', ylabel=yl, xscale='log',
                      xticks=al, xticklabels=['0.01', '0.1', '0.3', '0.5', '1', '10'], series=series, legend='lower right'))


if __name__ == '__main__':
    for f in sys.argv[1:]:
        globals()['fig_' + f]()
