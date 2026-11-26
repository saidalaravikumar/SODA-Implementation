"""Reviewer item R1: SODA with a fully trainable network.

A convolutional network is trained end to end from random initialisation on raw CIFAR
images (no frozen backbone, no random projection):
    conv(3,32)-ReLU-pool, conv(32,64)-ReLU-pool, conv(64,128)-ReLU-pool  ->  f in R^2048 (f >= 0)
    h = ReLU(W1 f + b1) in R^256,  z = W2 h + b2.
All parameters are trained by every client and averaged by the server (FedAvg).  The server
steps of fcl_churn.py act on the head (W1, b1, W2, b2); the convolutional backbone drifts
freely unless 'bb_lam' > 0 (proximal anchor of the backbone to the rollback snapshot,
a representation stabiliser tested as an option).

Stream scenario as in the paper (task t arrives at round P t with m_t holders, holders leave
with probability p_leave after U[Lmin, Lmax] rounds).  The script also records feature drift:
for each task orphaned before the end, the cosine similarity between the penultimate features
h of its test images under the model of the round before orphaning and under the final model.
"""
import paths as P
import os, io, sys, json, copy, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import pyarrow.parquet as pq
from PIL import Image
torch.set_num_threads(int(os.environ.get('NTH', '2')))
sys.path.insert(0, os.path.dirname(__file__))
import fcl_churn as FC

DATA = P.DATA
CACHE = P.FEAT


def load_raw(ds):
    f = f'{P.DATA}/{ds}_raw.npz'
    if os.path.exists(f):
        d = np.load(f); return d['Xtr'], d['ytr'], d['Xte'], d['yte']
    lab = 'fine_label' if ds == 'c100' else 'label'
    out = []
    for split in ['train', 'test']:
        t = pq.read_table(f'{DATA}/{ds}_{split}.parquet').to_pydict()
        X = np.stack([np.array(Image.open(io.BytesIO(im['bytes'])).convert('RGB')) for im in t['img']])
        out += [X, np.array(t[lab])]
    np.savez(f, Xtr=out[0], ytr=out[1], Xte=out[2], yte=out[3])
    return out


def prep(ds):
    Xtr, ytr, Xte, yte = load_raw(ds)
    C, T = (100, 10) if ds == 'c100' else (10, 5)
    order = np.random.RandomState(1993).permutation(C); remap = np.empty(C, int); remap[order] = np.arange(C)
    mean = np.array([0.507, 0.487, 0.441]); std = np.array([0.267, 0.256, 0.276])
    f = lambda X: torch.tensor(((X / 255.0 - mean) / std).transpose(0, 3, 1, 2), dtype=torch.float32)
    return f(Xtr), torch.tensor(remap[ytr]), f(Xte), torch.tensor(remap[yte]), C, T


class Net(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, padding=1); self.c2 = nn.Conv2d(32, 64, 3, padding=1); self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.C = C

    def feat(self, x):
        x = Fn.max_pool2d(torch.relu(self.c1(x)), 2); x = Fn.max_pool2d(torch.relu(self.c2(x)), 2)
        return Fn.max_pool2d(torch.relu(self.c3(x)), 2).flatten(1)          # nonnegative, 2048


BB = ['c1.weight', 'c1.bias', 'c2.weight', 'c2.bias', 'c3.weight', 'c3.bias']


def init(C, seed):
    torch.manual_seed(seed); net = Net(C)
    bb = {k: v.detach().clone() for k, v in net.state_dict().items()}
    g = torch.Generator().manual_seed(seed)
    head = {'W1': torch.randn(256, 2048, generator=g) * np.sqrt(2 / 2048), 'b1': torch.zeros(256),
            'W2': torch.randn(C, 256, generator=g) * np.sqrt(1 / 256), 'b2': torch.zeros(C)}
    return bb, head


NET = None


def features(bb, X, bs=1000):
    NET.load_state_dict(bb)
    with torch.no_grad():
        return torch.cat([NET.feat(X[i:i + bs]) for i in range(0, len(X), bs)])


def local_train(bb, head, X, y, cfg, rng):
    NET.load_state_dict(bb)
    P = {k: v.clone().requires_grad_(True) for k, v in head.items()}
    params = list(NET.parameters()) + list(P.values())
    for p in NET.parameters(): p.requires_grad_(True)
    opt = torch.optim.SGD(params, lr=cfg['lr'])           # plain SGD, state free, no weight decay
    n = len(y)
    for s in range(cfg['tau']):
        idx = torch.from_numpy(rng.randint(0, n, cfg['batch']))
        xb = X[idx]
        flip = torch.from_numpy(rng.rand(len(idx)) < 0.5)
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        z = FC.forward(P, NET.feat(xb))
        loss = Fn.cross_entropy(z, y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().clone() for k, v in NET.state_dict().items()}, {k: v.detach() for k, v in P.items()}


def evaluate(bb, head, Xte, yte, C, T, arrived):
    z = FC.forward(head, features(bb, Xte)); return FC.evaluate_logits(z, yte, C, T, arrived)


def run(cfg):
    global NET
    Xtr, ytr, Xte, yte, C, T = prep(cfg['dataset']); cfg['C'] = C; cpt = C // T
    NET = Net(C)
    rng = np.random.RandomState(cfg['seed'] + 100)
    clients = FC.build_clients(cfg['scn'], ytr, C, T, cfg['seed'])
    for c in clients:
        ii = torch.from_numpy(c['idx']); c['X'] = Xtr[ii]; c['y'] = ytr[ii]
    bb, head = init(C, cfg['seed'])
    meth = cfg['method']
    soda = FC.SODA(C, 256, cfg) if meth in ('soda', 'sodaR', 'sodaE') else None
    experts = []        # SODA-E: frozen rollback snapshots that serve the logits of their orphaned classes
    if soda is not None and meth == 'sodaR':
        soda.cfg['replay_orph'] = True; soda.inverter = FC.DFReplay(C, 2048, cfg, cfg['seed'])
    dfr = FC.DFReplay(C, 2048, cfg, cfg['seed']) if meth == 'dfreplay' else None
    bb_buf = {}; bb_anchor = None
    arrived = np.zeros(T, bool); orph_round = np.full(T, -1); hist = []; snap_before = {}; prev_global = None
    t0 = time.time(); srv = 0.0
    for r in range(cfg['R']):
        active = [k for k, c in enumerate(clients) if c['arrive'] <= r and (c['depart'] is None or r < c['depart'])]
        for k in active: arrived[clients[k]['task']] = True
        held = np.zeros(T, bool)
        for k in active: held[clients[k]['task']] = True
        for t in range(T):
            if arrived[t] and not held[t] and orph_round[t] < 0:
                orph_round[t] = r; snap_before[t] = (copy.deepcopy(bb), FC.clone(head))
            if held[t]: orph_round[t] = -1
        newbb, newhd, ns, deltas = [], [], [], []
        for k in active:
            b_k, h_k = local_train(bb, head, clients[k]['X'], clients[k]['y'], cfg, rng)
            newbb.append(b_k); newhd.append(h_k); ns.append(len(clients[k]['y']))
            deltas.append({kk: h_k[kk] - head[kk] for kk in h_k})
        if not active:
            continue
        N = float(sum(ns))
        bb_agg = {k: sum(n * m[k] for n, m in zip(ns, newbb)) / N for k in bb}
        hd_agg = {k: sum(n * m[k] for n, m in zip(ns, newhd)) / N for k in head}
        ts = time.time()
        if soda is not None:
            sup = soda.support(r, deltas, ns, False)
            n_or = len(soda.orph); nlog = len(soda.log)
            head = soda.step(r, hd_agg, sup, head)
            if meth == 'sodaE':
                for e in experts: e['cls'] -= set(int(c) for c in np.where(sup)[0])       # holder returned
                experts[:] = [e for e in experts if e['cls']]
                newc = [c for (rr, c, ev) in soda.log[nlog:] if ev == 'orphan']
                byl = {}
                for c in newc: byl.setdefault(int(soda.last[c]), []).append(int(c))
                for l, cs in byl.items():
                    experts.append(dict(cls=set(cs), bb=copy.deepcopy(bb_buf.get(l, bb)), head=FC.clone(soda.buf.get(l, head))))
            if cfg['bb_lam'] > 0:              # representation stabiliser: pull backbone to rollback snapshot
                if len(soda.orph) > n_or:
                    l = max(soda.last[c] for c in soda.orph)
                    bb_anchor = copy.deepcopy(bb_buf.get(int(l), bb))
                if soda.orph and bb_anchor is not None:
                    kap = cfg['bb_lam']
                    bb_agg = {k: (bb_agg[k] + kap * bb_anchor[k]) / (1 + kap) for k in bb_agg}
            bb_buf[r] = copy.deepcopy(bb_agg)
            for kk in list(bb_buf):
                if kk < r - cfg['W'] - 2: del bb_buf[kk]
        elif dfr is not None:
            sup = np.zeros(C, bool)
            for d in deltas: sup |= (d['b2'] > 0).numpy() | (d['W2'].max(1).values > 0).numpy()
            seen = np.zeros(C, bool)
            for t in range(T):
                if arrived[t]: seen[t * cpt:(t + 1) * cpt] = True
            head = dfr.step(r, hd_agg, np.where(sup)[0], seen)
        else:
            head = hd_agg
        srv += time.time() - ts
        bb = bb_agg
        if r % cfg['eval_every'] == 0 or r == cfg['R'] - 1:
            served = soda.calibrate(head) if soda is not None else head
            if experts:
                z = FC.forward(served, features(bb, Xte))
                for e in experts:
                    ze = FC.forward(e['head'], features(e['bb'], Xte)); cl = sorted(e['cls'])
                    z[:, cl] = ze[:, cl]
                hist.append(FC.evaluate_logits(z, yte, C, T, arrived))
            else:
                hist.append(evaluate(bb, served, Xte, yte, C, T, arrived))
            print(f"r{r} acc={np.nanmean(hist[-1]):.3f} orph={int(np.sum(orph_round >= 0))} {time.time() - t0:.0f}s", flush=True)
    final = hist[-1]
    held_end = np.zeros(T, bool)
    for c in clients:
        if c['depart'] is None: held_end[c['task']] = True
    # feature drift of orphaned tasks
    drift = {}
    hf = lambda b, h, X: torch.relu(Fn.linear(features(b, X), h['W1'], h['b1']))
    for t, (b0, h0) in snap_before.items():
        if orph_round[t] < 0: continue
        m = (yte // cpt) == t
        f0 = hf(b0, h0, Xte[m]); f1 = hf(bb, head, Xte[m])
        drift[int(t)] = float(Fn.cosine_similarity(f0, f1, dim=1).mean())
    return dict(cfg={k: v for k, v in cfg.items() if k != 'C'}, final=final.tolist(), acc_all=float(np.nanmean(final)),
                acc_orph=float(np.nanmean(final[arrived & ~held_end])) if np.any(arrived & ~held_end) else None,
                acc_act=float(np.nanmean(final[held_end])) if np.any(held_end) else None,
                orph_round=orph_round.tolist(), hist=[h.tolist() for h in hist], drift=drift, time=time.time() - t0, srv_time=srv,
                det_log=soda.log if soda is not None else [], n_experts=len(experts))


DEFAULT = dict(FC.DEFAULT); DEFAULT.update(inv_unit=False, dataset='c100', tau=20, batch=32, lr=0.05, R=150, eval_every=5, bb_lam=0.0,
                                           scn=dict(type='stream', P=12, m_list=[1, 2, 3], alpha=1.0, Lmin=15, Lmax=45, p_leave=0.7))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', default='{}'); ap.add_argument('--out', default=None)
    a = ap.parse_args(); cfg = copy.deepcopy(DEFAULT); u = json.loads(a.cfg)
    if 'scn' in u: cfg['scn'] = dict(cfg['scn'], **u.pop('scn'))
    cfg.update(u)
    res = run(cfg)
    print('all %.4f orph %s act %s drift %s' % (res['acc_all'], res['acc_orph'], res['acc_act'], res['drift']))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, 'w'))
