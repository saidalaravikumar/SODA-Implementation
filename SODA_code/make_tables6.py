"""Tables changed in version_12: table_OPT (certificate and zero sum shown separately)
and table_CNN (five seeds with 95% intervals)."""
import paths as P
import json, glob
import numpy as np
from scipy import stats

RES = P.RES
Y, N = r'\checkmark', r'$\times$'


def opt():
    o = json.load(open(f'{RES}/OPT_summary.json'))
    rows = [('sgd', 'SGD, ReLU'), ('momentum', 'SGD + momentum 0.9'), ('clip', 'SGD + clipping'), ('adam', 'Adam'),
            ('adamw', 'AdamW, decay 0.05'), ('sgdwd', 'SGD + $L_2$ decay'), ('leaky', 'SGD, leaky ReLU'), ('gelu', 'SGD, GELU')]
    f = lambda v: '0' if v == 0 else ('%.2f' % (100 * v) if 100 * v >= 0.005 else '$<$0.01')
    def e(v):
        m, x = ('%.1e' % v).split('e'); return f'{m}e$-${int(x[1:])}' if x[0] == '-' else f'{m}e{int(x)}'
    L = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r'& \multicolumn{4}{c}{Certificate, Lemma~\ref{lem:sign} (\%)} & \multicolumn{2}{c}{Zero sum, Lemma~\ref{lem:zero}} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}',
         r'Local training & Raw & Corr. & Bias & Holds & Residual & Holds \\', r'\midrule']
    for k, name in rows:
        v = o[f'{k}|viol']
        cert = Y if v['corr'] < 1e-3 else r'bias only'
        if k == 'sgdwd': cert = Y + '$^\\ast$'
        zs = Y if v['zs'] < 1e-5 else (r'known' if k == 'sgdwd' else N)
        L.append(f"{name} & {f(v['raw'])} & {f(v['corr'])} & {f(v['bias'])} & {cert} & {e(v['zs'])} & {zs} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{RES}/table_OPT.tex', 'w').write('\n'.join(L) + '\n')


def mci(v):
    v = np.array([x for x in v if x is not None], float) * 100
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return v.mean(), h, len(v)


def cnn():
    names = [('nochurn', 'No churn'), ('fedavg', 'FedAvg'), ('dfreplay', 'DF Replay'), ('soda', 'SODA'),
             ('sodaR', 'SODA-R'), ('sodaR_bb', 'SODA-R, anchored$^\\dagger$'), ('sodaE', 'SODA-E')]
    out = {}
    L = [r'\begin{tabular}{lcccccc}', r'\toprule', r'Method & All & Orph & Act & AOT & Cos & Server (s) \\', r'\midrule']
    for k, name in names:
        rs = [json.load(open(f)) for f in sorted(glob.glob(f'{RES}/CNN/c100_{k}_s[0-9]*.json'))]
        a = mci([r['acc_all'] for r in rs]); o = mci([r['acc_orph'] for r in rs]); c = mci([r['acc_act'] for r in rs])
        aot = np.mean([np.nanmean(np.nanmean(np.array(r['hist'], float), 1)) for r in rs]) * 100
        dr = [np.mean(list(r['drift'].values())) for r in rs if r.get('drift')]
        srv = np.mean([r['srv_time'] for r in rs])
        out[k] = dict(all=a, orph=o, act=c, aot=aot, cos=np.mean(dr) if dr else None, srv=srv, n=len(rs),
                      per_seed_orph=[100 * r['acc_orph'] if r['acc_orph'] is not None else None for r in rs],
                      per_seed_all=[100 * r['acc_all'] for r in rs])
        pm = lambda t: f'{t[0]:.1f}$\\pm${t[1]:.1f}' if t[2] > 1 else f'{t[0]:.1f}'
        orph = 'n/a' if k == 'nochurn' else pm(o)
        cos = 'n/a' if not dr else f'{np.mean(dr):.2f}'
        L.append(f'{name} & {pm(a)} & {orph} & {c[0]:.1f} & {aot:.1f} & {cos} & {srv:.1f} \\\\')
        if k == 'nochurn': L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    open(f'{RES}/table_CNN.tex', 'w').write('\n'.join(L) + '\n')
    # paired comparison of SODA-E with FedAvg over seeds
    fa = {json.load(open(f))['cfg']['seed']: json.load(open(f)) for f in glob.glob(f'{RES}/CNN/c100_fedavg_s*.json')}
    se = {json.load(open(f))['cfg']['seed']: json.load(open(f)) for f in glob.glob(f'{RES}/CNN/c100_sodaE_s*.json')}
    common = sorted(set(fa) & set(se))
    d_all = [100 * (se[s]['acc_all'] - fa[s]['acc_all']) for s in common]
    d_orph = [100 * (se[s]['acc_orph'] - fa[s]['acc_orph']) for s in common if se[s]['acc_orph'] is not None]
    out['paired_sodaE_fedavg'] = dict(seeds=common, d_all=d_all, d_orph=d_orph,
                                      wins_all=int(sum(x > 0 for x in d_all)),
                                      t_p_all=float(stats.ttest_rel([se[s]['acc_all'] for s in common], [fa[s]['acc_all'] for s in common]).pvalue) if len(common) > 1 else None)
    json.dump(out, open(f'{RES}/CNN_summary6.json', 'w'), indent=1, default=float)
    for k, v in out.items(): print(k, v)


if __name__ == '__main__':
    opt(); cnn()
