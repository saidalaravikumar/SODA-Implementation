"""version_4 simulator: multi class clients, partial and nonuniform participation, temporary
churn, general optimizers and activations, noisy aggregation, detection statistics and
RA-SODA (risk aware graded protection).  Frozen CIFAR-100 features as in fcl_churn.py.

Scenarios ('scn.type')
  holders : each class c is split equally over m_c clients chosen at random among K
            (m_c cycles over m_list), so clients hold several classes.
  dir     : each class is split over the K clients with Dirichlet(alpha) shares.
Churn: each client leaves with probability p at a round U[lo, hi]; with probability p_ret it
returns after a gap U[glo, ghi] (temporary dropout and rejoining).

Certificates (computed every round for every sampled client k and class c)
  client : any entry of (Delta W2[c], Delta b2[c]) - d_c > tau            (Lemma 1 / Prop. 5)
  secagg : the same test on the weighted sum of the updates (secure aggregation)
  bias   : Delta b2[c] - d_c > tau only
  d_c is the deterministic weight decay drift ((1 - eta lam)^E - 1) theta_c (zero without decay),
  tau is 0 without noise and sigma * z_{1 - delta/(H+1)} with Gaussian aggregation noise.
"""
import os, sys, json, copy, time, math
import numpy as np, torch, torch.nn.functional as Fn
torch.set_num_threads(int(os.environ.get('NTH', '2')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fcl_churn as FC
from scipy.stats import norm

ACT = {'relu': torch.relu, 'leaky': lambda x: Fn.leaky_relu(x, 0.1), 'gelu': Fn.gelu}


def fwd(p, X, act='relu'):
    return Fn.linear(ACT[act](Fn.linear(X, p['W1'], p['b1'])), p['W2'], p['b2'])


# ------------------------------------------------------------------ clients
def build(scn, ytr, C, K, seed):
    rng = np.random.RandomState(seed)
    y = ytr.numpy(); per = [[] for _ in range(K)]
    for c in range(C):
        idx = rng.permutation(np.where(y == c)[0])
        if scn['type'] == 'holders':
            m = scn['m_list'][c % len(scn['m_list'])]
            hs = rng.choice(K, m, replace=False)
            for h, part in zip(hs, np.array_split(idx, m)): per[h].append(part)
        else:
            w = rng.dirichlet(scn['alpha'] * np.ones(K))
            cuts = (np.cumsum(w)[:-1] * len(idx)).astype(int)
            for h, part in enumerate(np.split(idx, cuts)):
                if len(part): per[h].append(part)
    clients = []
    for k in range(K):
        idx = np.concatenate(per[k]) if per[k] else np.array([], int)
        u, g, gap, rr = rng.rand(), int(rng.randint(scn['lo'], scn['hi'] + 1)), int(rng.randint(scn.get('glo', 10), scn.get('ghi', 30) + 1)), rng.rand()
        iv = [(0, None)]
        if u < scn['p']:
            iv = [(0, g)]
            if rr < scn.get('p_ret', 0.0): iv.append((g + gap, None))
        qk = scn.get('q', 1.0)
        if scn.get('nonuniform'):           # heterogeneous availability, mean q
            a = 1.0; qk = float(np.clip(rng.beta(a * qk / (1 - qk + 1e-9) if qk < 1 else 50, a), 0.02, 1.0))
        counts = np.bincount(y[idx], minlength=C) if len(idx) else np.zeros(C, int)
        clients.append(dict(idx=idx, iv=iv, q=qk, counts=counts))
    return clients


def is_active(c, r):
    return any(a <= r and (d is None or r < d) for a, d in c['iv'])


# ------------------------------------------------------------------ local training
def make_opt(params, cfg):
    o, lr, wd = cfg['opt'], cfg['lr'], cfg['wd']
    if o == 'sgd': return torch.optim.SGD(params, lr=lr)
    if o == 'momentum': return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if o == 'sgdwd': return torch.optim.SGD(params, lr=lr, weight_decay=wd)
    if o == 'adam': return torch.optim.Adam(params, lr=lr)
    if o == 'adamw': return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(o)


def local_train(theta, X, y, cfg, rng, local_classes):
    P = {k: v.clone().requires_grad_(True) for k, v in theta.items()}
    opt = make_opt(list(P.values()), cfg)          # optimizer state is reset every round
    rs = None
    if cfg['method'] == 'fedrs':
        rs = torch.full((cfg['C'],), cfg['rs_alpha']); rs[local_classes] = 1.0
    n = len(y)
    for _ in range(cfg['tau']):
        idx = torch.from_numpy(rng.randint(0, n, cfg['batch']))
        z = fwd(P, X[idx], cfg['act'])
        if rs is not None: z = z * rs
        loss = Fn.cross_entropy(z, y[idx])
        opt.zero_grad(); loss.backward()
        if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(list(P.values()), cfg['clip'])
        opt.step()
    return {k: v.detach() for k, v in P.items()}


def decay_drift(theta, cfg):
    if cfg['opt'] in ('sgdwd', 'adamw') and cfg['wd'] > 0:
        f = (1 - cfg['lr'] * cfg['wd']) ** cfg['tau'] - 1.0
        return f * theta['W2'], f * theta['b2']
    return torch.zeros_like(theta['W2']), torch.zeros_like(theta['b2'])


def cert(dW, db, dW_d, db_d, tau, bias_only=False):
    sb = (db - db_d) > tau
    if bias_only: return sb
    return sb | ((dW - dW_d).max(1).values > tau)


# ------------------------------------------------------------------ RA-SODA
class Risk:
    """Graded protection of supported classes.  Holder set H_c = clients that certified c in
    the last Wh rounds and are still registered; departure hazard h = observed departures /
    observed client rounds; risk pi_c = prod_{k in H_c} (1 - (1 - h)^Hz), the probability that
    every certified holder leaves within Hz rounds (independent departures).  Every round the
    suppression that non certifying clients pushed into row c is removed with weight
    s_c = min(1, lam_ra pi_c) and returned as a common shift of the other supported rows."""
    def __init__(self, C, K, cfg):
        self.C, self.cfg = C, cfg; self.lastcert = np.full((K, C), -10 ** 9)
        self.departs = 0; self.exposure = 0; self.prev_active = set(); self.log = []

    def observe(self, r, active, sampled, certs):
        A = set(active)
        self.departs += len(self.prev_active - A); self.exposure += len(self.prev_active); self.prev_active = A
        for k, cv in zip(sampled, certs): self.lastcert[k, cv] = r

    def risk(self, r, active):
        h = (self.departs + 1) / (self.exposure + 10.0)
        surv = (1 - h) ** self.cfg['ra_H']
        act = np.zeros(self.lastcert.shape[0], bool); act[list(active)] = True
        recent = (r - self.lastcert <= self.cfg['ra_W']) & act[:, None]
        nh = recent.sum(0)
        pi = np.where(nh > 0, (1 - surv) ** nh, 1.0)
        return pi, nh, h

    def apply(self, th, deltas, ns, certs, S, pi):
        N = float(sum(ns)); th = FC.clone(th)
        s = np.minimum(1.0, self.cfg['lam_ra'] * pi)
        leakW = torch.zeros_like(th['W2'][0]); leakb = torch.tensor(0.0)
        # erosion ratio: share of the row change pushed down by non certifying clients against
        # the positive push of the certifying ones (mass aware, computed from updates only)
        Wst = torch.stack([d['W2'] for d in deltas]); bst = torch.stack([d['b2'] for d in deltas])
        cm = torch.tensor(np.array(certs), dtype=torch.float32)                  # clients x classes
        w = torch.tensor(ns, dtype=torch.float32) / N
        nonW = torch.einsum('k,kc,kcj->cj', w, 1 - cm, Wst); nonb = torch.einsum('k,kc,kc->c', w, 1 - cm, bst)
        posW = torch.einsum('k,kc,kcj->cj', w, cm, Wst.clamp(min=0))
        ero = (nonW.abs().sum(1) / (nonW.abs().sum(1) + posW.sum(1) + 1e-12)).numpy()
        self.ero = ero
        # data free estimate of the retained share: positive push of certifying clients (a proxy of the
        # class mass that is still trained) relative to its running peak
        Pc = torch.einsum('k,kc,kcj->c', torch.tensor(ns, dtype=torch.float32), cm, Wst.clamp(min=0)).numpy()
        self.ema = Pc if not hasattr(self, 'ema') else 0.7 * self.ema + 0.3 * Pc
        self.peak = self.ema.copy() if not hasattr(self, 'peak') else np.maximum(self.peak, self.ema)
        self.rho_hat = self.ema / np.maximum(self.peak, 1e-12)
        e0 = self.cfg['ra_e0']
        s = np.maximum(s, np.clip((ero - e0) / (1 - e0), 0, 1) if e0 < 1 else 0.0)
        self.last_s = s
        for c in S:
            if s[c] <= 0: continue
            supW, supb = nonW[c], nonb[c]
            th['W2'][c] -= s[c] * supW; th['b2'][c] -= s[c] * supb
            leakW += s[c] * supW; leakb += s[c] * supb
        if len(S):
            th['W2'][S] += leakW / len(S); th['b2'][S] += leakb / len(S)
        return th


# ------------------------------------------------------------------ main loop
def run(cfg):
    Xtr, ytr, Xte, yte, C, T = FC.load('c100'); cfg['C'] = C; K = cfg['K']
    rng = np.random.RandomState(cfg['seed'] + 100); torch.manual_seed(cfg['seed'])
    clients = build(cfg['scn'], ytr, C, K, cfg['seed'])
    for c in clients:
        ii = torch.from_numpy(c['idx']); c['X'] = Xtr[ii]; c['y'] = ytr[ii]
        c['lc'] = torch.tensor(np.where(c['counts'] > 0)[0], dtype=torch.long)
    theta = FC.init_model(Xtr.shape[1], cfg['H'], C, cfg['seed'])
    meth = cfg['method']
    soda = FC.SODA(C, cfg['H'], cfg) if meth in ('soda', 'sodaR', 'rasoda') else None
    if meth == 'sodaR':
        soda.cfg['replay_orph'] = True; soda.inverter = FC.DFReplay(C, Xtr.shape[1], cfg, cfg['seed'])
    ra = Risk(C, K, cfg) if meth == 'rasoda' else None
    # shadow detectors for statistics: test mode -> last certified round
    modes = ['client', 'secagg', 'bias'] + [f'noise{s}' for s in cfg['noise_list']]
    last = {m: np.full(C, -10 ** 9) for m in modes}; ever = {m: np.zeros(C, bool) for m in modes}
    st = {m: dict(tp=0, fp=0, fn=0, tn=0, fn_late=0, late=0, delays=[]) for m in modes}
    true_orph_since = np.full(C, -1); ever_true = np.zeros(C, bool); ever_orph = np.zeros(C, bool)
    canc = dict(both=0, indiv=0); share_bins = np.zeros((10, 2))
    viol = dict(raw=0, corr=0, pairs=0, bias_raw=0); zs = []
    risk_log = []
    hist = []; t0 = time.time()
    for r in range(cfg['R']):
        active = [k for k, c in enumerate(clients) if is_active(c, r) and len(c['idx'])]
        sampled = [k for k in active if rng.rand() < clients[k]['q']]
        if not sampled and active: sampled = [active[rng.randint(len(active))]]
        # ground truth support
        act_counts = sum((clients[k]['counts'] for k in active), np.zeros(C, int))
        held = act_counts > 0; ever_true |= held
        for c in range(C):
            if ever_true[c] and not held[c] and true_orph_since[c] < 0: true_orph_since[c] = r; ever_orph[c] = True
            if held[c]: true_orph_since[c] = -1
        if not sampled:
            continue
        new, ns, deltas, certs = [], [], [], []
        dW_d, db_d = decay_drift(theta, cfg)
        for k in sampled:
            cl = clients[k]
            th_k = local_train(theta, cl['X'], cl['y'], cfg, rng, cl['lc'])
            d = {kk: th_k[kk] - theta[kk] for kk in th_k}
            new.append(th_k); ns.append(len(cl['y'])); deltas.append(d)
            cv = cert(d['W2'], d['b2'], dW_d, db_d, 0.0).numpy(); certs.append(cv)
            absent = cl['counts'] == 0                        # Lemma 1 audit on absent classes
            raw = ((d['W2'].max(1).values > 0) | (d['b2'] > 0)).numpy()
            viol['raw'] += int((raw & absent).sum()); viol['corr'] += int((cv & absent).sum())
            viol['bias_raw'] += int(((d['b2'] > 0).numpy() & absent).sum()); viol['pairs'] += int(absent.sum())
            rown = d['W2'].norm(dim=1).sum()
            zs.append(float(d['W2'].sum(0).norm() / (rown + 1e-12)))
        N = float(sum(ns))
        agg = {kk: sum(n * m[kk] for n, m in zip(ns, new)) / N for kk in theta}
        dagg = {kk: agg[kk] - theta[kk] for kk in theta}
        # ---- detection statistics for every test mode
        sig = {'client': np.any(certs, 0), 'secagg': cert(dagg['W2'], dagg['b2'], dW_d, db_d, 0.0).numpy(),
               'bias': np.any([cert(d['W2'], d['b2'], dW_d, db_d, 0.0, True).numpy() for d in deltas], 0)}
        for s_ in cfg['noise_list']:
            sigma = s_ * float(dagg['W2'].abs().mean() + 1e-12)          # noise relative to the mean update size
            tau = sigma * norm.ppf(1 - cfg['delta'] / (cfg['H'] + 1))
            g = torch.Generator().manual_seed(cfg['seed'] * 1000 + r)
            nW = dagg['W2'] + sigma * torch.randn(dagg['W2'].shape, generator=g); nb = dagg['b2'] + sigma * torch.randn(C, generator=g)
            sig[f'noise{s_}'] = cert(nW, nb, dW_d, db_d, tau).numpy()
        samp_counts = sum((clients[k]['counts'] for k in sampled), np.zeros(C, int))
        indiv = sig['client']; aggc = sig['secagg']
        canc['indiv'] += int((indiv & (samp_counts > 0)).sum()); canc['both'] += int((indiv & ~aggc & (samp_counts > 0)).sum())
        share = samp_counts / N
        for c in np.where(samp_counts > 0)[0]:
            b = int(np.clip(np.floor((np.log10(share[c]) + 5) * 2), 0, 9))
            share_bins[b, 0] += 1; share_bins[b, 1] += aggc[c]
        for m in modes:
            last[m][sig[m]] = r; ever[m] |= sig[m]
            if r >= 2 * cfg['W']:
                dec = ever[m] & (r - last[m] >= cfg['W']); tru = ever_true & ~held
                consider = ever[m] | ever_true
                st[m]['tp'] += int((dec & tru & consider).sum()); st[m]['fp'] += int((dec & ~tru & consider).sum())
                st[m]['fn'] += int((~dec & tru & consider).sum()); st[m]['tn'] += int((~dec & ~tru & consider).sum())
                late = tru & ever[m] & (true_orph_since >= 0) & (r - true_orph_since >= cfg['W'])   # seen classes past the window
                st[m]['fn_late'] += int((~dec & late).sum()); st[m]['late'] += int(late.sum())
                for c in np.where(dec & tru & (r - last[m] == cfg['W']))[0]:
                    if true_orph_since[c] >= 0: st[m]['delays'].append(r - true_orph_since[c])
        # ---- server step
        if soda is not None:
            sup = sig['secagg'] if cfg['secagg'] else sig['client']
            if ra is not None:
                ra.observe(r, active, sampled, certs)
                pi, nh, h = ra.risk(r, active)
                S = [c for c in range(C) if soda.ever[c] and r - soda.last[c] < soda.W and c not in soda.orph]
                agg = ra.apply(agg, deltas, ns, certs, S, pi)
                sup = sup & (ra.ero < cfg['ra_eth']) & (ra.rho_hat >= cfg['ra_rho'])   # graded certificate
                if r % 5 == 0: risk_log.append(dict(r=r, pi=pi.tolist(), nh=nh.tolist(), held=held.tolist()))
            theta = soda.step(r, agg, sup, theta)
        else:
            theta = agg
        if r % cfg['eval_every'] == 0 or r == cfg['R'] - 1:
            served = soda.calibrate(theta) if (soda is not None and cfg['align'] == 'serve') else theta
            with torch.no_grad():
                pred = fwd(served, Xte, cfg['act']).argmax(1)
            acc_c = np.array([float((pred[yte == c] == c).float().mean()) for c in range(C)])
            hist.append(acc_c.tolist())
    # ---- groups at the end
    end = cfg['R'] - 1
    act_end = [k for k, c in enumerate(clients) if is_active(c, end)]
    cnt_end = sum((clients[k]['counts'] for k in act_end), np.zeros(C, int))
    cnt_all = sum((c['counts'] for c in clients), np.zeros(C, int))
    rho = cnt_end / np.maximum(cnt_all, 1)
    acc = np.array(hist[-1])
    g_orph = rho == 0; g_low = (rho > 0) & (rho < cfg['low_rho']); g_ok = rho >= cfg['low_rho']
    mean = lambda m: float(acc[m].mean()) if m.any() else None
    for m in modes:
        s = st[m]; s['delay'] = float(np.mean(s['delays'])) if s['delays'] else None; s.pop('delays')
    return dict(cfg={k: v for k, v in cfg.items() if k != 'C'}, acc_all=float(acc.mean()), acc_orph=mean(g_orph), acc_low=mean(g_low),
                acc_ever_orph=mean(ever_orph), n_ever_orph=int(ever_orph.sum()), aot=float(np.mean([np.mean(h) for h in hist])),
                acc_act=mean(g_ok), n_orph=int(g_orph.sum()), n_low=int(g_low.sum()), rho=rho.tolist(), final=acc.tolist(),
                hist_mean=[float(np.mean(h)) for h in hist], det=st, cancel=canc, share_bins=share_bins.tolist(), viol=viol,
                zero_sum=float(np.mean(zs)), risk_log=risk_log, time=time.time() - t0,
                hhi=[hhi_of(np.array([cl['counts'][c] for cl in clients], float)) for c in range(C)])


def hhi_of(v):
    s = v.sum()
    return float(((v / s) ** 2).sum()) if s > 0 else 0.0


DEFAULT = dict(FC.DEFAULT)
DEFAULT.update(K=40, R=60, tau=20, batch=64, lr=0.5, eval_every=5, opt='sgd', wd=0.0, clip=0.0, act='relu', rs_alpha=0.5,
               noise_list=[], delta=0.01, low_rho=0.25, ra_W=20, ra_H=20, lam_ra=1.0, ra_e0=1.0, ra_eth=1.01, ra_rho=0.15,
               scn=dict(type='dir', alpha=0.1, p=0.5, lo=15, hi=40, p_ret=0.0, q=1.0))

SODA = dict(method='soda', hid='none', align='serve', W=10, leak=True, anchor_head=True)


def all_jobs():
    J = []
    # DET: detection under partial / nonuniform participation, holders per class m_c
    for q in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        for nu in [False, True]:
            if nu and q == 1.0: continue
            for s in range(3):
                J.append(('DET', f'q{q}_{"nu" if nu else "u"}', s,
                          dict(SODA, K=100, R=60, noise_list=[0.1, 0.3, 1.0, 3.0],
                               scn=dict(type='holders', m_list=[1, 2, 5, 10, 20], p=0.5, lo=15, hi=45, q=q, nonuniform=nu))))
    # DIR: Dirichlet multi class clients
    for a in [0.01, 0.1, 0.3, 0.5, 1.0, 10.0]:
        for n, v in [('fedavg', dict(method='fedavg')), ('fedrs', dict(method='fedrs')), ('soda', dict(SODA)),
                     ('rasoda', dict(SODA, method='rasoda'))]:
            for s in range(3):
                J.append(('DIR', f'a{a}_{n}', s, dict(v, scn=dict(type='dir', alpha=a, p=0.5, lo=15, hi=40, q=1.0))))
    # TEMP: permanent versus temporary churn (Dirichlet 0.1)
    TS = {'A_perm': dict(p_ret=0.0), 'B_temp5': dict(p_ret=1.0, glo=5, ghi=5), 'B_temp20': dict(p_ret=1.0, glo=20, ghi=20),
          'C_stagger': dict(p_ret=0.0, lo=5, hi=55), 'D_rejoin': dict(p_ret=0.5, glo=10, ghi=30)}
    for tn, tv in TS.items():
        for n, v in [('fedavg', dict(method='fedavg')), ('soda', dict(SODA)), ('rasoda', dict(SODA, method='rasoda'))]:
            for s in range(3):
                J.append(('TEMP', f'{tn}_{n}', s, dict(v, scn=dict(dict(type='holders', m_list=[1, 2, 3], p=0.5, lo=15, hi=40, q=1.0), **tv))))
    # OPT: optimizer and activation robustness (Dirichlet 0.1)
    OC = {'sgd': dict(), 'momentum': dict(opt='momentum', lr=0.05), 'adam': dict(opt='adam', lr=0.003),
          'adamw': dict(opt='adamw', lr=0.003, wd=0.05), 'sgdwd': dict(opt='sgdwd', wd=5e-3), 'clip': dict(clip=0.5),
          'leaky': dict(act='leaky'), 'gelu': dict(act='gelu')}
    for on, ov in OC.items():
        for n, v in [('fedavg', dict(method='fedavg')), ('soda', dict(SODA))]:
            for s in range(3):
                J.append(('OPT', f'{on}_{n}', s, dict(v, **ov)))
    return J


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', default='{}'); a = ap.parse_args()
    cfg = copy.deepcopy(DEFAULT); u = json.loads(a.cfg)
    if 'scn' in u: cfg['scn'] = dict(cfg['scn'], **u.pop('scn'))
    cfg.update(u); r = run(cfg)
    print({k: r[k] for k in ['acc_all', 'acc_orph', 'acc_low', 'acc_act', 'n_orph', 'n_low', 'zero_sum', 'viol', 'cancel', 'time']})
    print({m: r['det'][m] for m in r['det']})
