"""Analysis of the version_4 experiments.  Writes results/summary4.txt, LaTeX tables and
figure data (figures/data/*.json)."""
import paths as P
import json, glob, os, sys
import numpy as np
from scipy import stats

RES = P.RES
FIG = P.FIGDATA
os.makedirs(FIG, exist_ok=True)
OUT = open(f'{RES}/summary4.txt', 'a')


def P(*a):
    print(*a); print(*a, file=OUT, flush=True)


def L(exp, name):
    return [json.load(open(f)) for f in sorted(glob.glob(f'{RES}/{exp}/{name}_s[0-9]*.json'))]


def mci(v):
    v = np.array([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(v) == 0: return (np.nan, np.nan, 0)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return (100 * v.mean(), 100 * h, len(v))


def dump(name, obj):
    class E(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            return super().default(o)
    json.dump(obj, open(f'{RES}/{name}.json', 'w'), cls=E, indent=1)


# ------------------------------------------------------------------ E3 with 5 seeds + FedRS
NM = [('nochurn', 'No churn (reference)'), ('fedavg', 'FedAvg'), ('fedprox', 'FedProx'), ('fedlwf', 'FedLwF'),
      ('fedrs', 'FedRS'), ('uecons', 'UE Cons'), ('dfreplay', 'DF Replay'), ('soda', 'SODA (proposed)'),
      ('sodaR', 'SODA-R (proposed)'), ('sodaE', 'SODA-E (proposed)'), ('soda_dfr', 'SODA+DFR (proposed)')]


def E3():
    P('\n==== E3 stream benchmark, all seeds')
    V = {}
    for ds in ['c100', 'c10']:
        for k, _ in NM:
            rs = L('E3', f'{ds}_{k}')
            if not rs: continue
            aot = [np.nanmean(np.nanmean(np.array(r['hist'], float), 1)) for r in rs]
            V[(ds, k)] = dict(all=mci([r['acc_all'] for r in rs]), orph=mci([r['acc_orph'] for r in rs]) if k != 'nochurn' else (np.nan, 0, 0),
                              act=mci([r['acc_act'] for r in rs]), aot=mci(aot), srv=np.mean([r['srv_time'] for r in rs]),
                              seeds=[r['cfg']['seed'] for r in rs], allv=[r['acc_all'] for r in rs])
            v = V[(ds, k)]
            P(f"{ds} {k:9s} n={v['all'][2]} all {v['all'][0]:.1f}+-{v['all'][1]:.1f} orph {v['orph'][0]:.1f} act {v['act'][0]:.1f} aot {v['aot'][0]:.1f} srv {v['srv']:.1f}")
    # paired tests: sodaR vs others, seeds matched
    T = {}
    for ds in ['c100', 'c10']:
        for b in ['fedavg', 'dfreplay', 'fedrs', 'soda', 'sodaR', 'soda_dfr']:
            a = {r['cfg']['seed']: r['acc_all'] for r in L('E3', f'{ds}_sodaR')}
            c = {r['cfg']['seed']: r['acc_all'] for r in L('E3', f'{ds}_{b}')}
            s = sorted(set(a) & set(c))
            if len(s) < 3: continue
            d = 100 * (np.array([a[i] for i in s]) - np.array([c[i] for i in s]))
            t = stats.ttest_rel([a[i] for i in s], [c[i] for i in s])
            w = stats.wilcoxon(d) if np.any(d != 0) else None
            ci = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            T[(ds, b)] = dict(mean=d.mean(), ci=ci, p_t=t.pvalue, p_w=w.pvalue if w else 1.0, n=len(d), wins=int((d > 0).sum()))
            P(f"paired {ds} sodaR - {b}: {d.mean():+.1f} [{d.mean()-ci:+.1f}, {d.mean()+ci:+.1f}] t-test p={t.pvalue:.3f} wilcoxon p={T[(ds,b)]['p_w']:.3f} wins {int((d>0).sum())}/{len(d)}")
    # LaTeX table
    best = {}
    for ds in ['c100', 'c10']:
        for m in ['all', 'orph', 'act', 'aot']:
            best[(ds, m)] = max(V[(ds, k)][m][0] for k, _ in NM[1:] if (ds, k) in V and not np.isnan(V[(ds, k)][m][0]))
    lines = [r'\begin{tabular}{lccccccccc}', r'\toprule', r'& \multicolumn{4}{c}{CIFAR-100} & \multicolumn{4}{c}{CIFAR-10} & Server \\',
             r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}', r'Method & All & Orph & Act & AOT & All & Orph & Act & AOT & time (s) \\', r'\midrule']
    for k, lab in NM:
        if ('c100', k) not in V or ('c10', k) not in V: continue
        cells = [lab]
        for ds in ['c100', 'c10']:
            for m in ['all', 'orph', 'act', 'aot']:
                mu, h, n = V[(ds, k)][m]
                if np.isnan(mu): cells.append('n/a'); continue
                s = f'{mu:.1f}' + (f'$\\pm${h:.1f}' if m == 'all' and not np.isnan(h) else '')
                if k != 'nochurn' and abs(mu - best[(ds, m)]) < 1e-9: s = r'\textbf{' + s + '}'
                cells.append(s)
        cells.append(f"{V[('c100', k)]['srv']:.1f}")
        lines.append(' & '.join(cells) + r' \\')
        if k == 'nochurn': lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    open(f'{RES}/table_E3.tex', 'w').write('\n'.join(lines) + '\n')
    dump('E3_stats', {f'{a}_{b}': v for (a, b), v in T.items()})
    # curves for the figure (all seeds)
    for ds in ['c100', 'c10']:
        cur = {}
        for k, _ in NM:
            rs = L('E3', f'{ds}_{k}')
            if not rs: continue
            R = rs[0]['cfg']['R']; xs = [i for i in range(R) if i % 2 == 0 or i == R - 1]
            H = np.array([np.nanmean(np.array(r['hist'], float), 1) for r in rs])
            cur[k] = dict(x=xs[:H.shape[1]], m=H.mean(0).tolist())
        dump(f'E3_curves_{ds}', cur)
    return V, T


# ------------------------------------------------------------------ CNN (trainable network)
def CNN():
    P('\n==== CNN fully trainable network, CIFAR-100 stream')
    out = {}
    for k in ['nochurn', 'fedavg', 'dfreplay', 'soda', 'sodaR', 'sodaR_bb', 'sodaE']:
        rs = L('CNN', f'c100_{k}')
        if not rs: continue
        dr = [np.mean(list(r['drift'].values())) for r in rs if r.get('drift')]
        aot = [np.nanmean(np.nanmean(np.array(r['hist'], float), 1)) for r in rs]
        out[k] = dict(all=mci([r['acc_all'] for r in rs]), orph=mci([r['acc_orph'] for r in rs]), act=mci([r['acc_act'] for r in rs]),
                      aot=mci(aot), drift=float(np.mean(dr)) if dr else None, srv=float(np.mean([r['srv_time'] for r in rs])),
                      tot=float(np.mean([r['time'] for r in rs])), n=len(rs))
        v = out[k]
        P(f"{k:9s} n={v['n']} all {v['all'][0]:.1f}+-{v['all'][1]:.1f} orph {v['orph'][0]:.1f} act {v['act'][0]:.1f} aot {v['aot'][0]:.1f} drift cos {v['drift']} srv {v['srv']:.1f}s total {v['tot']:.0f}s")
    dump('CNN_summary', out)
    cur = {}
    for k in out:
        rs = L('CNN', f'c100_{k}'); R = rs[0]['cfg']['R']; xs = [i for i in range(R) if i % 5 == 0 or i == R - 1]
        H = np.array([np.nanmean(np.array(r['hist'], float), 1) for r in rs]); cur[k] = dict(x=xs[:H.shape[1]], m=H.mean(0).tolist())
    dump('CNN_curves', cur)
    return out


# ------------------------------------------------------------------ detection
def DET():
    P('\n==== DET detection, holders scenario K = 100')
    rows = {}
    for f in sorted(glob.glob(f'{RES}/DET/*_s0.json')):
        name = os.path.basename(f)[:-8]
        rs = L('DET', name)
        acc = {}
        for m in rs[0]['det']:
            tp = sum(r['det'][m]['tp'] for r in rs); fp = sum(r['det'][m]['fp'] for r in rs)
            tn = sum(r['det'][m]['tn'] for r in rs); fl = sum(r['det'][m]['fn_late'] for r in rs); la = sum(r['det'][m]['late'] for r in rs)
            dl = [r['det'][m]['delay'] for r in rs if r['det'][m]['delay'] is not None]
            acc[m] = dict(prec=tp / max(tp + fp, 1), rec=1 - fl / max(la, 1), fpr=fp / max(fp + tn, 1), delay=float(np.mean(dl)) if dl else None)
        canc = sum(r['cancel']['both'] for r in rs) / max(sum(r['cancel']['indiv'] for r in rs), 1)
        sb = np.sum([np.array(r['share_bins']) for r in rs], 0)
        rows[name] = dict(acc=acc, cancel=canc, share_bins=sb.tolist(), all=mci([r['acc_all'] for r in rs]))
        P(name, ' '.join(f"{m}:P{a['prec']:.2f}/R{a['rec']:.2f}/FPR{a['fpr']:.3f}/d{a['delay']}" for m, a in acc.items()), f'cancel {canc:.3f}')
    dump('DET_summary', rows)
    return rows


def group(exp, names, methods):
    out = {}
    for n in names:
        for m in methods:
            rs = L(exp, f'{n}_{m}')
            if not rs: continue
            out[(n, m)] = dict(all=mci([r['acc_all'] for r in rs]), orph=mci([r['acc_orph'] for r in rs]), low=mci([r['acc_low'] for r in rs]),
                               act=mci([r['acc_act'] for r in rs]), n_orph=np.mean([r['n_orph'] for r in rs]), n_low=np.mean([r['n_low'] for r in rs]),
                               viol=[r['viol'] for r in rs], zs=np.mean([r['zero_sum'] for r in rs]), allv=[r['acc_all'] for r in rs])
            v = out[(n, m)]
            P(f"{exp} {n:10s} {m:7s} all {v['all'][0]:.1f}+-{v['all'][1]:.1f} orph {v['orph'][0]:.1f} low {v['low'][0]:.1f} act {v['act'][0]:.1f} | orphaned {v['n_orph']:.1f} low {v['n_low']:.1f} | zs {v['zs']:.2e}")
    return out


def DIR():
    P('\n==== DIR Dirichlet multi class clients')
    o = group('DIR', [f'a{a}' for a in [0.01, 0.1, 0.3, 0.5, 1.0, 10.0]], ['fedavg', 'fedrs', 'soda', 'rasoda'])
    dump('DIR_summary', {f'{a}|{b}': v for (a, b), v in o.items()}); return o


def TEMP():
    P('\n==== TEMP churn patterns')
    o = group('TEMP', ['A_perm', 'B_temp5', 'B_temp20', 'C_stagger', 'D_rejoin'], ['fedavg', 'soda', 'rasoda'])
    dump('TEMP_summary', {f'{a}|{b}': v for (a, b), v in o.items()}); return o


def OPT():
    P('\n==== OPT optimizer and activation robustness')
    names = ['sgd', 'momentum', 'adam', 'adamw', 'sgdwd', 'clip', 'leaky', 'gelu']
    o = group('OPT', names, ['fedavg', 'soda'])
    for n in names:
        rs = L('OPT', f'{n}_soda') + L('OPT', f'{n}_fedavg')
        if not rs: continue
        pr = sum(r['viol']['pairs'] for r in rs)
        raw = sum(r['viol']['raw'] for r in rs) / pr; cor = sum(r['viol']['corr'] for r in rs) / pr; br = sum(r['viol']['bias_raw'] for r in rs) / pr
        zs = np.mean([r['zero_sum'] for r in rs])
        P(f"OPT {n:9s} violation rate raw {raw:.4f} corrected {cor:.4f} bias {br:.4f} zero-sum residual {zs:.2e}")
        o[(n, 'viol')] = dict(raw=raw, corr=cor, bias=br, zs=zs)
    dump('OPT_summary', {f'{a}|{b}': v for (a, b), v in o.items()}); return o


def RISK():
    """AUC of predicting orphaning within H rounds: risk pi_c vs number of certified holders."""
    P('\n==== RISK predictor (RA-SODA logs, DIR and TEMP)')
    from sklearn.metrics import roc_auc_score
    ys, pis, nhs = [], [], []
    for f in glob.glob(f'{RES}/DIR/*rasoda_s*.json') + glob.glob(f'{RES}/TEMP/*rasoda_s*.json'):
        r = json.load(open(f)); lg = r['risk_log']; Hh = r['cfg']['ra_H']
        held = {e['r']: np.array(e['held']) for e in lg}
        rounds = sorted(held)
        for e in lg:
            fut = [rr for rr in rounds if e['r'] < rr <= e['r'] + Hh]
            if not fut or e['r'] + Hh > r['cfg']['R'] - 1: continue
            now = np.array(e['held'])
            y = now & np.any([~held[rr] for rr in fut], 0)
            m = now
            ys += list(y[m]); pis += list(np.array(e['pi'])[m]); nhs += list(-np.array(e['nh'])[m])
    ys = np.array(ys)
    if ys.sum() == 0: P('no positive events'); return None
    a1 = roc_auc_score(ys, pis); a2 = roc_auc_score(ys, nhs)
    P(f'events {int(ys.sum())} of {len(ys)}: AUC risk pi {a1:.3f}, AUC holder count {a2:.3f}')
    dump('RISK_summary', dict(auc_pi=a1, auc_nh=a2, events=int(ys.sum()), n=len(ys)))
    return a1, a2


if __name__ == '__main__':
    for w in sys.argv[1:] or ['E3', 'CNN', 'DET', 'DIR', 'TEMP', 'OPT', 'RISK']:
        try: globals()[w]()
        except Exception as e: P('ERROR', w, repr(e))
