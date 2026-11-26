"""Aggregate result JSON files into tables (text + LaTeX rows) and figure data (figures/data/*.json)."""
import paths as P
import json, glob, os, sys
import numpy as np
from scipy.optimize import curve_fit

RES = P.RES
FIG = P.FIGDATA
os.makedirs(FIG, exist_ok=True)
out_txt = open(f'{RES}/summary.txt', 'w')


def P(*a):
    print(*a); print(*a, file=out_txt)


def load(exp, name):
    fs = sorted(glob.glob(f'{RES}/{exp}/{name}_s[0-9]*.json'))
    return [json.load(open(f)) for f in fs]


def rounds_of(r):
    R = r['cfg']['R']; ev = r['cfg']['eval_every']
    xs = [i for i in range(R) if i % ev == 0 or i == R - 1]
    return np.array(xs[:len(r['hist'])])


def ms(v):
    v = np.array([x for x in v if x is not None and not np.isnan(x)], float)
    return (np.mean(v), np.std(v)) if len(v) else (np.nan, np.nan)


# ------------------------------------------------------------------ E1 forgetting curves
def E1():
    P('\n==== E1 controlled orphaning (probe task 0, holders leave at round 40)')
    curves, fits = {}, {}
    expo = lambda s, Ainf, A0, T: Ainf + (A0 - Ainf) * np.exp(-s / T)
    for name in ['fedavg_rho0.0', 'fedavg_rho0.1', 'fedavg_rho0.2', 'fedavg_rho0.3', 'fedavg_rho0.5', 'fedavg_rho1.0',
                 'soda_rho0.0', 'sodaR_rho0.0', 'sodaH_rho0.0', 'dfreplay_rho0.0', 'fedlwf_rho0.0']:
        rs = load('E1', name)
        if not rs: continue
        x = rounds_of(rs[0]); H = np.array([np.array(r['hist'])[:, 0] for r in rs])
        others = np.array([np.nanmean(np.array(r['hist'])[-1, 1:]) for r in rs])
        m = H.mean(0); curves[name] = (x, m, H.std(0))
        pre = m[x == 38][0]
        post = x >= 40
        try:
            p, _ = curve_fit(expo, x[post] - 40, m[post], p0=[m[-1], pre, 3.0], bounds=([0, 0, 0.05], [1, 1, 500]))
        except Exception:
            p = [np.nan] * 3
        # rounds until the probe loses half of the eventual drop
        drop = pre - m[-1]
        half = next((int(xx - 40) for xx, mm in zip(x[post], m[post]) if pre - mm >= 0.5 * drop), -1) if drop > 0.02 else -1
        fits[name] = dict(pre=pre, final=m[-1], Ainf=p[0], T=p[2], half=half, others=others.mean(), others_sd=others.std(),
                          final_sd=H.std(0)[-1])
        P(f'{name:18s} pre {pre:.3f} final {m[-1]:.3f}+-{H.std(0)[-1]:.3f} fit Ainf {p[0]:.3f} T {p[2]:.2f} half-drop rounds {half} others {others.mean():.3f}+-{others.std():.3f}')
    json.dump({k: dict(x=v[0].tolist(), m=v[1].tolist(), sd=v[2].tolist()) for k, v in curves.items()}, open(f'{RES}/E1_curves.json', 'w'))
    json.dump(fits, open(f'{RES}/E1_fits.json', 'w'), indent=1)
    return curves, fits


# ------------------------------------------------------------------ E2 concentration
def E2():
    P('\n==== E2 concentration (random departures)')
    rows = []
    for s in range(10):                      # all seeds of the concentration study
        fa = glob.glob(f'{RES}/E2/fedavg_s{s}.json'); fs = glob.glob(f'{RES}/E2/soda_s{s}.json'); fn = glob.glob(f'{RES}/E2/nochurn_s{s}.json')
        if not (fa and fs and fn): continue
        a, b, n = json.load(open(fa[0])), json.load(open(fs[0])), json.load(open(fn[0]))
        cl = a['clients']; T = len(a['final']); R = a['cfg']['R']
        for t in range(T):
            ns = np.array([c['n'] for c in cl if c['task'] == t], float); sh = ns / ns.sum()
            hhi = float((sh ** 2).sum())
            kept = sum(c['n'] for c in cl if c['task'] == t and c['depart'] is None) / ns.sum()
            rows.append(dict(seed=s, task=t, hhi=hhi, m=len(ns), rho=kept, nochurn=n['final'][t],
                             fedavg=a['final'][t], soda=b['final'][t], orph=a['orph_round'][t] >= 0))
    if not rows: return None
    json.dump(rows, open(f'{RES}/E2_rows.json', 'w'))
    hh = np.array([r['hhi'] for r in rows]); rho = np.array([r['rho'] for r in rows])
    fa = np.array([r['nochurn'] - r['fedavg'] for r in rows]); fs = np.array([r['nochurn'] - r['soda'] for r in rows])
    orph = np.array([r['orph'] for r in rows])
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.6), (0.6, 1.01)]
    P('HHI bin | n | P(orphan) | mean rho | forgetting FedAvg | forgetting SODA')
    for lo, hi in bins:
        k = (hh >= lo) & (hh < hi)
        if k.sum() == 0: continue
        P(f'[{lo:.2f},{hi:.2f}) {k.sum():3d} {orph[k].mean():.2f} {rho[k].mean():.2f} {fa[k].mean():.3f}+-{fa[k].std()/np.sqrt(k.sum()):.3f} {fs[k].mean():.3f}+-{fs[k].std()/np.sqrt(k.sum()):.3f}')
    c1 = np.corrcoef(hh, fa)[0, 1]; c2 = np.corrcoef(hh, fs)[0, 1]
    P(f'Pearson corr(HHI, forgetting): FedAvg {c1:.3f}, SODA {c2:.3f}; orphaned tasks {orph.sum()} of {len(orph)}')
    P(f'mean forgetting orphaned: FedAvg {fa[orph].mean():.3f} SODA {fs[orph].mean():.3f}; non orphaned: FedAvg {fa[~orph].mean():.3f} SODA {fs[~orph].mean():.3f}')
    return rows


# ------------------------------------------------------------------ E3 benchmark
NAMES = ['nochurn', 'fedavg', 'fedprox', 'fedlwf', 'uecons', 'dfreplay', 'soda', 'sodaR', 'soda_dfr']


def E3():
    P('\n==== E3 stream benchmark')
    tab = {}
    for ds in ['c100', 'c10']:
        for nm in NAMES:
            rs = load('E3', f'{ds}_{nm}')
            if not rs: continue
            aot = [np.nanmean(np.nanmean(np.array(r['hist'], float), 1)) for r in rs]
            tab[(ds, nm)] = dict(all=ms([r['acc_all'] for r in rs]), orph=ms([r['acc_orph'] for r in rs]),
                                 act=ms([r['acc_act'] for r in rs]), aot=ms(aot), srv=ms([r['srv_time'] for r in rs]),
                                 tot=ms([r['time'] for r in rs]), n=len(rs))
            t = tab[(ds, nm)]
            P(f"{ds} {nm:9s} n={t['n']} all {t['all'][0]*100:.2f}+-{t['all'][1]*100:.2f} orph {t['orph'][0]*100:.2f}+-{t['orph'][1]*100:.2f} act {t['act'][0]*100:.2f}+-{t['act'][1]*100:.2f} AOT {t['aot'][0]*100:.2f}+-{t['aot'][1]*100:.2f} srv {t['srv'][0]:.1f}s")
    # curves of mean accuracy over rounds (for figure)
    for ds in ['c100', 'c10']:
        cur = {}
        for nm in NAMES:
            rs = load('E3', f'{ds}_{nm}')
            if not rs: continue
            x = rounds_of(rs[0]); H = np.array([np.nanmean(np.array(r['hist'], float), 1) for r in rs])
            cur[nm] = dict(x=x.tolist(), m=H.mean(0).tolist())
        json.dump(cur, open(f'{RES}/E3_curves_{ds}.json', 'w'))
    return tab


def E4():
    P('\n==== E4 ablations (CIFAR-100 stream)')
    base = load('E3', 'c100_soda'); out = {}
    if base:
        out['soda'] = dict(all=ms([r['acc_all'] for r in base]), orph=ms([r['acc_orph'] for r in base]), act=ms([r['acc_act'] for r in base]))
    for n in ['no_leak', 'no_align', 'align_track', 'no_rollback', 'hid_proj', 'hid_anchor', 'test_bias', 'secagg', 'W3', 'W20']:
        rs = load('E4', n)
        if not rs: continue
        out[n] = dict(all=ms([r['acc_all'] for r in rs]), orph=ms([r['acc_orph'] for r in rs]), act=ms([r['acc_act'] for r in rs]))
    for n, v in out.items():
        P(f"{n:12s} all {v['all'][0]*100:.2f}+-{v['all'][1]*100:.2f} orph {v['orph'][0]*100:.2f} act {v['act'][0]*100:.2f}")
    return out


def det_stats(r):
    """false declarations (class declared orphaned while a holder is active) and delays"""
    cl = r['clients']; cpt = 100 // len(r['final']) if len(r['final']) == 10 else 2
    W = r['cfg']['W']; false = 0; tot = 0; delays = []
    for (rr, c, ev) in r.get('det_log', []):
        if ev != 'orphan': continue
        t = c // cpt; tot += 1
        held = any(x['task'] == t and x['arrive'] <= rr and (x['depart'] is None or rr < x['depart']) for x in cl)
        if held: false += 1
        else:
            tau = r['orph_round'][t]
            if tau >= 0: delays.append(rr - tau)
    return false, tot, delays


def E5():
    P('\n==== E5 detection under partial participation q = 0.5')
    out = {}
    for W in [2, 5, 10, 20]:
        for sa in ['', '_secagg']:
            rs = load('E5', f'q05_W{W}{sa}')
            if not rs: continue
            st = [det_stats(r) for r in rs]
            fa = sum(s[0] for s in st); tot = sum(s[1] for s in st); d = sum((s[2] for s in st), [])
            out[f'W{W}{sa}'] = dict(false=fa, total=tot, delay=float(np.mean(d)) if d else np.nan, all=ms([r['acc_all'] for r in rs]))
            P(f"W={W:2d}{sa:8s} declarations {tot:4d} false {fa:4d} ({fa/max(tot,1)*100:.1f}%) mean delay {out[f'W{W}{sa}']['delay']:.1f} acc {out[f'W{W}{sa}']['all'][0]*100:.2f}")
    # full participation (E3 soda runs)
    for nm in ['c100_soda', 'c10_soda']:
        rs = load('E3', nm)
        if rs:
            st = [det_stats(r) for r in rs]; d = sum((s[2] for s in st), [])
            P(f"{nm} q=1: declarations {sum(s[1] for s in st)} false {sum(s[0] for s in st)} delay {np.mean(d) if d else np.nan:.1f}")
    return out


if __name__ == '__main__':
    which = sys.argv[1:] or ['E1', 'E2', 'E3', 'E4', 'E5']
    for w in which: globals()[w]()
