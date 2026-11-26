"""Federated learning under client churn: orphaned-task forgetting and data-free
server-side protection (SODA: Server-side Orphan Detection and Anchoring).

System model (Section III of the paper)
  * K clients; client k holds a fixed local dataset D_k drawn from one task t(k)
    (a set of classes).  It is active in rounds [a_k, d_k) and never returns.
  * Each round r, a fraction q of the active clients is sampled; each runs E local
    epochs of plain SGD (no momentum, no weight decay) on softmax cross entropy
    starting from the global model theta_r and returns theta_k.
  * The server aggregates theta_agg = sum_k n_k theta_k / sum_k n_k and may apply a
    data-free server step theta_{r+1} = S(theta_agg, history).
  * The model is a two layer head on frozen, L2 normalised backbone features
    (||f|| = 1):  z = W2 relu(W1 f + b1) + b2.
  * A task is orphaned at round r when no active client holds any of its data.

SODA server step (all quantities come from parameters/updates only, no data)
  1) support test: class c is supported in round r if some sampled client returns
     Delta b2[c] > 0.  Lemma 1: a client without class c always returns
     Delta b2[c] <= 0, so an orphaned class never passes the test.
  2) a class seen before and unsupported for W consecutive rounds is declared
     orphaned; its head row is anchored to the snapshot taken right after the last
     supported round (rollback buffer of W+1 models).
  3) zero-sum leak correction (Lemma 2: sum_c Delta w_c = 0, sum_c Delta b_c = 0 for
     softmax CE): the change pushed into orphaned rows is moved back as a common
     shift of the currently supported rows, which leaves supported/supported
     margins unchanged.
  4) certificate weighted consolidation of the hidden layer: unit j gets weight
     Omega_j = sum_{c in O} |wbar_cj| / mean_j |wbar_cj| and the closed form
     proximal step theta_j <- (theta_agg_j + kappa_j A_j) / (1 + kappa_j),
     kappa_j = lambda Omega_j (Theorem 2).
"""
import paths as P
import argparse, json, time, copy, os
import numpy as np
import torch
import torch.nn.functional as Fn

import os
torch.set_num_threads(int(os.environ.get('NTH', '2')))
FEAT = P.FEAT
RP = 256


# ----------------------------------------------------------------------------- data
def load(dataset):
    cache = f'{P.FEAT}/{dataset}_rp{RP}_cache.pt'
    if os.path.exists(cache):
        return torch.load(cache)
    out = _load(dataset)
    torch.save(out, cache)
    return out


def _load(dataset):
    if dataset == 'c100':
        tr = np.load(f'{FEAT}/c100_resnet50_160_train.npz'); te = np.load(f'{FEAT}/c100_resnet50_160_test.npz')
        C, T = 100, 10
    elif dataset == 'tin':          # Tiny-ImageNet, 200 classes in 20 tasks of 10 classes
        tr = np.load(f'{FEAT}/tin_resnet50_160_train.npz'); te = np.load(f'{FEAT}/tin_resnet50_160_test.npz')
        C, T = 200, 20
    else:
        tr = np.load(f'{FEAT}/c10_resnet50_160_train.npz'); te = np.load(f'{FEAT}/c10_resnet50_160_test.npz')
        C, T = 10, 5
    order = np.random.RandomState(1993).permutation(C)          # fixed class order
    remap = np.empty(C, int); remap[order] = np.arange(C)        # task t = classes [tC/T,(t+1)C/T)
    # data independent Gaussian random projection 2048 -> RP dims, then renormalise to the
    # unit sphere (||f|| = 1 is used by the drift certificate); seed fixed for all runs
    R = torch.randn(tr['F'].shape[1], RP, generator=torch.Generator().manual_seed(0)) / np.sqrt(RP)
    Xtr = torch.tensor(tr['F']) @ R; Xtr /= Xtr.norm(dim=1, keepdim=True)
    Xte = torch.tensor(te['F']) @ R; Xte /= Xte.norm(dim=1, keepdim=True)
    ytr = torch.tensor(remap[tr['y']]); yte = torch.tensor(remap[te['y']])
    return Xtr, ytr, Xte, yte, C, T


# ----------------------------------------------------------------------------- model
def init_model(D, H, C, seed):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(H, D, generator=g) * np.sqrt(2.0 / D)
    return {'W1': W1, 'b1': torch.zeros(H), 'W2': torch.randn(C, H, generator=g) * np.sqrt(1.0 / H),
            'b2': torch.zeros(C)}


def forward(p, X):
    return Fn.linear(torch.relu(Fn.linear(X, p['W1'], p['b1'])), p['W2'], p['b2'])


def clone(p):
    return {k: v.clone() for k, v in p.items()}


# ----------------------------------------------------------------------------- clients
def local_train(theta, X, y, cfg, rng, teacher=None, local_classes=None):
    """Plain minibatch SGD for tau steps with explicit gradients of the two layer head.
    Optional FedProx proximal term or LwF distillation on the non local logits."""
    W1, b1, W2, b2 = (theta[k].clone() for k in ('W1', 'b1', 'W2', 'b2'))
    n = len(y); B = cfg['batch']; lr = cfg['lr']; C = cfg['C']
    mask_old = None
    if teacher is not None:
        mask_old = torch.ones(C, dtype=torch.bool); mask_old[local_classes] = False
        Tk, al = cfg['kd_T'], cfg['kd_alpha']
    prox = cfg['method'] == 'fedprox'; mu = cfg['mu']
    rs = None
    if cfg['method'] == 'fedrs':
        rs = torch.full((C,), cfg.get('rs_alpha', 0.5)); rs[local_classes] = 1.0
    # tau local SGD steps per round (same for every client, as in the FedAvg analysis);
    # minibatches are drawn by reshuffled passes over the local data
    steps, perm, pos = 0, torch.from_numpy(rng.permutation(n)), 0
    while steps < cfg['tau']:
        if pos >= n:
            perm, pos = torch.from_numpy(rng.permutation(n)), 0
        idx = perm[pos:pos + B]; pos += B; steps += 1
        if True:
            xb, yb = X[idx], y[idx]; bs = len(idx)
            pre = torch.addmm(b1, xb, W1.t()); h = torch.relu(pre)
            z = torch.addmm(b2, h, W2.t())
            if rs is not None:                    # FedRS: restricted softmax on locally absent classes
                dz = torch.softmax(z * rs, 1); dz[torch.arange(bs), yb] -= 1.0; dz = dz * rs / bs
            else:
                dz = torch.softmax(z, 1); dz[torch.arange(bs), yb] -= 1.0; dz /= bs
            if mask_old is not None:
                with torch.no_grad():
                    ht = torch.relu(torch.addmm(teacher['b1'], xb, teacher['W1'].t()))
                    zt = torch.addmm(teacher['b2'], ht, teacher['W2'].t())
                ps = torch.softmax(z[:, mask_old] / Tk, 1); pt = torch.softmax(zt[:, mask_old] / Tk, 1)
                dz[:, mask_old] += al * Tk * (ps - pt) / bs
            gW2 = dz.t() @ h; gb2 = dz.sum(0)
            dpre = (dz @ W2) * (pre > 0)
            gW1 = dpre.t() @ xb; gb1 = dpre.sum(0)
            if prox:
                gW1 += mu * (W1 - theta['W1']); gb1 += mu * (b1 - theta['b1'])
                gW2 += mu * (W2 - theta['W2']); gb2 += mu * (b2 - theta['b2'])
            W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}


def local_train_fcil(theta, X, y, cfg, rng, local_classes, seen_old, bases=None):
    """Recent FCIL baselines on the same head (autograd).
    LGA [Dong et al., TPAMI 2024]: class aware gradient compensation of the cross entropy (per sample weight
      |p_y - 1| normalised by its batch mean) and class semantic relation distillation: KL between the
      current softmax over seen classes and the target [old model probabilities on old classes, one hot
      on local classes]; the old model is the received global model. The proxy server of LGA, which needs
      perturbed prototype samples from clients, is not used.
    CGoFed [Feng et al., TKDE 2025]: constrained gradient optimisation; the gradient of each layer is
      projected out of the representation subspace of the other tasks (bases kept by the server), with a
      relaxation factor that keeps a fraction of the projected component."""
    p = {k: v.clone().requires_grad_(True) for k, v in theta.items()}
    n = len(y); B = cfg['batch']; lr = cfg['lr']; meth = cfg['method']
    old = torch.as_tensor(seen_old, dtype=torch.long)
    cols = torch.cat([old, local_classes]) if len(old) else local_classes
    steps, perm, pos = 0, torch.from_numpy(rng.permutation(n)), 0
    while steps < cfg['tau']:
        if pos >= n: perm, pos = torch.from_numpy(rng.permutation(n)), 0
        idx = perm[pos:pos + B]; pos += B; steps += 1
        xb, yb = X[idx], y[idx]
        z = forward(p, xb)
        if meth == 'lga':
            ce = Fn.cross_entropy(z, yb, reduction='none')
            with torch.no_grad():
                g = 1.0 - torch.softmax(z, 1)[torch.arange(len(yb)), yb]
                wgt = g / g.mean().clamp_min(1e-8)
            loss = (wgt * ce).mean()
            if len(old):
                with torch.no_grad():
                    zt = forward(theta, xb); Tk = cfg['kd_T']
                    q_old = torch.softmax(zt[:, old] / Tk, 1)
                    oh = torch.zeros(len(yb), len(local_classes)); oh[torch.arange(len(yb)), yb - local_classes[0]] = 1.0
                    q = torch.cat([q_old, oh], 1) / 2.0
                ls = torch.log_softmax(z[:, cols] / cfg['kd_T'], 1)
                loss = loss + cfg['lga_rd'] * Fn.kl_div(ls, q, reduction='batchmean')
        else:
            loss = Fn.cross_entropy(z, yb)
        gr = torch.autograd.grad(loss, [p['W1'], p['b1'], p['W2'], p['b2']])
        gW1, gb1, gW2, gb2 = gr
        if meth == 'cgofed' and bases is not None:
            rel = cfg['cg_relax']
            if bases.get('B1') is not None: gW1 = gW1 - (1 - rel) * (gW1 @ bases['B1']) @ bases['B1'].t()
            if bases.get('B2') is not None: gW2 = gW2 - (1 - rel) * (gW2 @ bases['B2']) @ bases['B2'].t()
        with torch.no_grad():
            p['W1'] -= lr * gW1; p['b1'] -= lr * gb1; p['W2'] -= lr * gW2; p['b2'] -= lr * gb2
    return {k: v.detach() for k, v in p.items()}


def _left_basis(A, energy):
    """Orthonormal basis of the column space of A keeping the given fraction of spectral energy
    (double precision; eigendecomposition of A A^T as a fallback when the SVD does not converge)."""
    A = A.double()
    try:
        U, S, _ = torch.linalg.svd(A, full_matrices=False); ev = S ** 2
    except Exception:
        ev, U = torch.linalg.eigh(A @ A.t()); ev, U = ev.flip(0).clamp_min(0), U.flip(1)
    e = torch.cumsum(ev, 0) / ev.sum().clamp_min(1e-30)
    return U[:, :int((e < energy).sum()) + 1].float()


def rep_basis(M, energy):
    """Basis of the span of the rows of M (representations of one task)."""
    return _left_basis(M.t(), energy)


def merge_basis(Bold, Bnew, energy):
    if Bold is None: return Bnew
    return _left_basis(torch.cat([Bold, Bnew], 1), energy)


# ----------------------------------------------------------------------------- scenarios
def build_clients(scn, ytr, C, T, seed):
    """Return list of dicts {task, idx, arrive, depart}.  depart = None means stays."""
    rng = np.random.RandomState(seed)
    cpt = C // T
    task_idx = [np.where((ytr.numpy() // cpt) == t)[0] for t in range(T)]
    clients = []

    def split(idx, m, alpha):
        idx = rng.permutation(idx)
        if m == 1: return [idx]
        while True:
            w = rng.dirichlet(alpha * np.ones(m)) if alpha else np.ones(m) / m
            cuts = (np.cumsum(w)[:-1] * len(idx)).astype(int)
            parts = np.split(idx, cuts)
            if min(len(q) for q in parts) >= 10: return parts

    if scn['type'] == 'controlled':
        # tasks 0..T-1 present from round 0; at round t_dep the holders of the probe task
        # carrying a fraction 1-rho of its data leave.  Probe = task 0.
        m = scn['m_probe']; keep = int(round(scn['rho'] * m))
        for t in range(T):
            mt = m if t == 0 else scn['m_other']
            for j, part in enumerate(split(task_idx[t], mt, 0)):
                dep = None
                if t == 0 and j >= keep: dep = scn['t_dep']
                clients.append(dict(task=t, idx=part, arrive=0, depart=dep))
    elif scn['type'] == 'random':
        # all tasks from round 0, task t split over m_t holders (Dirichlet alpha);
        # every client independently leaves with prob p at a uniform round in [lo,hi]
        ms = scn['m_list']
        for t in range(T):
            for part in split(task_idx[t], ms[t % len(ms)], scn['alpha']):
                u, dd = rng.rand(), int(rng.randint(scn['lo'], scn['hi'] + 1))   # same draws for every p
                dep = dd if u < scn['p'] else None
                clients.append(dict(task=t, idx=part, arrive=0, depart=dep))
    elif scn['type'] == 'stream':
        # class incremental with churn: task t arrives at round t*P with m_t holders
        # (m_t drawn from m_list); each holder leaves with probability p_leave after
        # L ~ U[Lmin, Lmax] rounds and otherwise stays until the end
        for t in range(T):
            mt = scn['m_list'][rng.randint(len(scn['m_list']))]
            for part in split(task_idx[t], mt, scn['alpha']):
                a = t * scn['P']
                L = int(rng.randint(scn['Lmin'], scn['Lmax'] + 1))
                u = rng.rand()                                   # drawn in every case (same splits)
                leave = (not scn.get('nochurn')) and u < scn.get('p_leave', 1.0)
                dep = a + L if leave else None
                clients.append(dict(task=t, idx=part, arrive=a, depart=dep))
    return clients


# ----------------------------------------------------------------------------- server: SODA
class SODA:
    def __init__(self, C, H, cfg):
        self.C, self.cfg = C, cfg
        self.W = cfg['W']
        self.last = np.full(C, -10 ** 9); self.ever = np.zeros(C, bool)
        self.orph = {}                 # c -> (wbar, bbar)
        self.tgt = {}                  # c -> (u_c, u_c^T W1bar, u_c^T b1bar) for the projection
        self.ref = {}                  # c -> mean norm of supported rows when c was anchored
        self.S = []
        self.bank = {}                 # SODA-R: c -> (synthetic unit features, snapshot logits)
        self.abank = {}                # SODA-R+: synthetic features of supported classes
        self.inverter = None
        self.events = []               # list of dict(classes=set, A_W1, A_b1)
        self.buf = {}                  # round -> model after server step
        self.log = []                  # detection log (r, c, event)

    def support(self, r, deltas, ns, secagg):
        """Lemma 1: if client k holds no sample of class c then, for any number of local SGD
        steps, Delta b2[c] <= 0 and every entry of Delta W2[c] is <= 0 (ReLU features are
        nonnegative).  A positive entry is therefore a certificate of local support."""
        test = self.cfg['test']
        def sig(db, dW):
            if test == 'bias': return (db > 0).numpy()
            return ((db > 0) | (dW.max(1).values > 0)).numpy()
        if secagg:
            N = sum(ns)
            return sig(sum(n * d['b2'] for d, n in zip(deltas, ns)) / N, sum(n * d['W2'] for d, n in zip(deltas, ns)) / N)
        s = np.zeros(self.C, bool)
        for d in deltas: s |= sig(d['b2'], d['W2'])
        return s

    def step(self, r, theta_agg, sup, theta_prev_end):
        cfg = self.cfg
        for c in np.where(sup)[0]:
            self.last[c] = r; self.ever[c] = True
            if c in self.orph:                         # holder returned: release
                del self.orph[c]; self.tgt.pop(c, None); self.bank.pop(int(c), None); self.log.append((r, int(c), 'release'))
                for e in self.events: e['classes'].discard(int(c))
                self.events = [e for e in self.events if e['classes']]
        # new orphans
        new = [c for c in range(self.C) if self.ever[c] and c not in self.orph and r - self.last[c] >= self.W]
        groups = {}
        for c in new: groups.setdefault(int(self.last[c]), []).append(c)
        S_now = [c for c in range(self.C) if self.ever[c] and r - self.last[c] < self.W]
        for l, cs in groups.items():
            snap = self.buf.get(l, theta_prev_end) if cfg['rollback'] else theta_prev_end
            ref = float(snap['W2'][S_now].norm(dim=1).mean()) if S_now else float(snap['W2'][cs].norm(dim=1).mean())
            for c in cs:
                self.orph[c] = (snap['W2'][c].clone(), snap['b2'][c].clone()); self.log.append((r, c, 'orphan'))
                self.ref[c] = ref                                  # supported row scale at anchor time
                if cfg.get('replay_orph') and self.inverter is not None:
                    self.bank[c] = self.inverter.invert(snap, c)     # synthetic features from the snapshot
                u = snap['W2'][c].clone()
                self.tgt[c] = (u, u @ snap['W1'], u @ snap['b1'])   # readout targets w_c^T W1, w_c^T b1
            self.events.append(dict(classes=set(cs), A_W1=snap['W1'].clone(), A_b1=snap['b1'].clone()))
        th = clone(theta_agg)
        if self.orph:
            O = list(self.orph.keys())
            Sset = [c for c in range(self.C) if self.ever[c] and r - self.last[c] < self.W]
            # --- head anchoring and zero-sum leak correction
            leak_w = torch.zeros_like(th['W2'][0]); leak_b = torch.tensor(0.)
            for c in O:
                wbar, bbar = self.orph[c]
                leak_w += th['W2'][c] - wbar; leak_b += th['b2'][c] - bbar
                if cfg['anchor_head']:
                    th['W2'][c] = wbar; th['b2'][c] = bbar
            if cfg['leak'] and cfg['anchor_head'] and Sset:
                th['W2'][Sset] += leak_w / len(Sset); th['b2'][Sset] += leak_b / len(Sset)
            # --- readout preserving projection of the hidden layer: the minimum norm change
            # of (W1, b1) such that u_c^T W1 = u_c^T W1bar_c and u_c^T b1 = u_c^T b1bar_c for
            # every orphaned class (exact orphan pre-activation readout for all inputs)
            if cfg['hid'] == 'proj':
                U = torch.stack([self.tgt[c][0] for c in O], 1)            # H x m
                TW = torch.stack([self.tgt[c][1] for c in O]); tb = torch.stack([self.tgt[c][2] for c in O])
                G = U.t() @ U + cfg['eps'] * torch.eye(len(O))
                th['W1'] = th['W1'] - U @ torch.linalg.solve(G, U.t() @ th['W1'] - TW)
                th['b1'] = th['b1'] - U @ torch.linalg.solve(G, (U.t() @ th['b1'] - tb)[:, None]).squeeze(1)
            # --- certificate weighted hidden consolidation
            if cfg['hid'] == 'anchor' and cfg['lam'] > 0 and self.events:
                Om_tot = torch.zeros(th['b1'].shape); AW = torch.zeros_like(th['W1']); Ab = torch.zeros_like(th['b1'])
                for e in self.events:
                    Om = torch.zeros(th['b1'].shape)
                    for c in e['classes']:
                        a = self.orph[c][0].abs(); Om += a / a.mean()
                    Om_tot += Om; AW += Om[:, None] * e['A_W1']; Ab += Om * e['A_b1']
                nz = Om_tot > 0
                AW[nz] /= Om_tot[nz, None]; Ab[nz] /= Om_tot[nz]
                kap = cfg['lam'] * Om_tot
                if cfg['excl'] and Sset:              # exclusivity: units the supported rows rely on stay plastic
                    a = th['W2'][Sset].abs(); OmS = (a / a.mean(1, keepdim=True)).sum(0)
                    kap = kap * Om_tot / (Om_tot + OmS)
                th['W1'] = torch.where(nz[:, None], (th['W1'] + kap[:, None] * AW) / (1 + kap[:, None]), th['W1'])
                th['b1'] = torch.where(nz, (th['b1'] + kap * Ab) / (1 + kap), th['b1'])
        self.S = [c for c in range(self.C) if self.ever[c] and r - self.last[c] < self.W]
        if cfg.get('replay_act') and self.inverter is not None and r % cfg.get('act_every', 20) == 0:
            for c in self.S: self.abank[int(c)] = self.inverter.invert(th, int(c))     # SODA-R+: active classes too
            for c in list(self.abank):
                if c in self.orph: del self.abank[c]
        if cfg.get('replay_orph') and (self.bank or self.abank):
            th = self.rehearse(th)
        if cfg['align'] == 'train': th = self.calibrate(th)
        self.buf[r] = clone(th)
        for k in list(self.buf):
            if k < r - self.W - 2: del self.buf[k]
        return th


    def rehearse(self, th):
        """SODA-R: G server SGD steps on the synthetic features of orphaned classes only
        (cross entropy + logit match to the rollback snapshot); orphaned rows stay frozen."""
        bank = dict(self.abank); bank.update(self.bank)      # orphaned classes keep their snapshot features
        keys = list(bank.keys())
        Fb = torch.cat([bank[c][0] for c in keys]); Zb = torch.cat([bank[c][1] for c in keys])
        yb = torch.cat([torch.full((len(bank[c][0]),), c) for c in keys])
        O = torch.tensor(list(self.orph.keys()), dtype=torch.long)
        p = {k: v.clone().requires_grad_(True) for k, v in th.items()}
        for _ in range(self.cfg['G']):
            z = forward(p, Fb)
            loss = Fn.cross_entropy(z, yb) + Fn.mse_loss(z, Zb)
            gr = torch.autograd.grad(loss, list(p.values()))
            with torch.no_grad():
                for (k, v), g in zip(p.items(), gr):
                    if k in ('W2', 'b2'): g[O] = 0.0
                    v -= self.cfg['srv_lr'] * g
        return {k: v.detach() for k, v in p.items()}

    def track(self, th):
        """scale tracking: orphan row c (and bias) is multiplied by
        g_c = mean_{s in S} ||w_s||(now) / mean_{s in S} ||w_s||(anchor time of c), which keeps
        the orphan/supported logit scale ratio that held while c was still trained."""
        if not self.orph or not self.S: return th
        ns = float(th['W2'][self.S].norm(dim=1).mean()); th = clone(th)
        for c in self.orph:
            g = max(1.0, ns / self.ref[c])
            th['W2'][c] *= g; th['b2'][c] *= g
        return th

    def calibrate(self, th):
        """norm alignment: scale the supported rows (and biases) by
        gamma = mean_{c in O} ||wbar_c|| / mean_{c in S} ||w_c|| when gamma < 1.  A common
        positive scale leaves every supported/supported comparison unchanged."""
        if not self.orph or not self.S: return th
        no = torch.stack([self.orph[c][0].norm() for c in self.orph]).mean()
        ns = th['W2'][self.S].norm(dim=1).mean()
        kap = self.cfg.get('align_pow', 1.0)
        if kap == 'auto':          # adaptive strength: share of supported classes among the seen ones
            kap = len(self.S) / (len(self.S) + len(self.orph))
        g = float(no / ns) ** kap
        if g < 1.0:
            th = clone(th); th['W2'][self.S] *= g; th['b2'][self.S] *= g
        return th


# ----------------------------------------------------------------------------- server: baselines
class UECons:
    """Importance weighted consolidation without orphan awareness: importance = cumulative
    energy of the global updates (a data-free Fisher proxy), anchor refreshed every P rounds."""
    def __init__(self, cfg):
        self.cfg = cfg; self.Om = None; self.A = None

    def step(self, r, theta_agg, theta_prev):
        if self.Om is None:
            self.Om = {k: torch.zeros_like(v) for k, v in theta_agg.items()}
        for k in theta_agg: self.Om[k] += (theta_agg[k] - theta_prev[k]) ** 2
        th = clone(theta_agg)
        if self.A is not None:
            for k in th:
                kap = self.cfg['lam_ue'] * self.Om[k] / (self.Om[k].mean() + 1e-12)
                th[k] = (th[k] + kap * self.A[k]) / (1 + kap)
        if r % self.cfg['P'] == self.cfg['P'] - 1: self.A = clone(th)
        return th


class DFReplay:
    """Server side data-free replay: features of every class seen so far are synthesised
    by inverting the global model while the class is supported; after aggregation the
    server takes G SGD steps on the synthetic bank (cross entropy + logit distillation)."""
    def __init__(self, C, D, cfg, seed):
        self.cfg, self.C, self.D = cfg, C, D
        self.bank = {}; self.g = torch.Generator().manual_seed(seed + 7)

    def invert(self, theta, c):
        M = self.cfg['inv_M']
        unit = self.cfg.get('inv_unit', True)
        F = (torch.randn(M, self.D, generator=self.g) * (1.0 if unit else 0.05)).requires_grad_(True)
        opt = torch.optim.Adam([F], lr=0.05 if unit else 0.01)
        nf = (lambda F: F / F.norm(dim=1, keepdim=True)) if unit else (lambda F: torch.relu(F))
        for _ in range(self.cfg['inv_steps']):
            f = nf(F)
            z = forward(theta, f)
            loss = Fn.cross_entropy(z, torch.full((M,), c)) - 0.1 * torch.cdist(f, f).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            f = nf(F)
        return f.detach(), forward(theta, f).detach()

    def step(self, r, theta_agg, sup_classes, seen):
        if r % self.cfg['inv_every'] == 0:
            for c in sup_classes: self.bank[int(c)] = self.invert(theta_agg, int(c))
        keys = [c for c in self.bank if seen[c]]
        if not keys: return theta_agg
        Fb = torch.cat([self.bank[c][0] for c in keys]); Zb = torch.cat([self.bank[c][1] for c in keys])
        yb = torch.cat([torch.full((len(self.bank[c][0]),), c) for c in keys])
        p = {k: v.clone().requires_grad_(True) for k, v in theta_agg.items()}
        for _ in range(self.cfg['G']):
            z = forward(p, Fb)
            loss = Fn.cross_entropy(z, yb) + Fn.mse_loss(z, Zb)
            gr = torch.autograd.grad(loss, list(p.values()))
            with torch.no_grad():
                for (k, v), g in zip(p.items(), gr): v -= self.cfg['srv_lr'] * g
        return {k: v.detach() for k, v in p.items()}


# ----------------------------------------------------------------------------- evaluation
def evaluate(theta, Xte, yte, C, T, arrived):
    """class incremental accuracy: argmax over classes of tasks that have arrived."""
    with torch.no_grad():
        return evaluate_logits(forward(theta, Xte), yte, C, T, arrived)


def evaluate_logits(z, yte, C, T, arrived):
    cpt = C // T
    z = z.clone()
    with torch.no_grad():
        allowed = torch.zeros(C, dtype=torch.bool)
        for t in range(T):
            if arrived[t]: allowed[t * cpt:(t + 1) * cpt] = True
        z[:, ~allowed] = -1e9
        pred = z.argmax(1)
        acc = []
        for t in range(T):
            m = (yte // cpt) == t
            acc.append(float((pred[m] == yte[m]).float().mean()) if arrived[t] else np.nan)
    return np.array(acc)


# ----------------------------------------------------------------------------- main loop
def run(cfg):
    Xtr, ytr, Xte, yte, C, T = load(cfg['dataset'])
    cfg['C'] = C
    D = Xtr.shape[1]; H = cfg['H']; cpt = C // T
    torch.manual_seed(cfg['seed']); rng = np.random.RandomState(cfg['seed'] + 100)
    clients = build_clients(cfg['scn'], ytr, C, T, cfg['seed'])
    for c in clients:
        ii = torch.from_numpy(c['idx']); c['X'] = Xtr[ii].contiguous(); c['y'] = ytr[ii].contiguous()
    theta = init_model(D, H, C, cfg['seed'])
    meth = cfg['method']
    soda = SODA(C, H, cfg) if meth in ('soda', 'soda_dfr', 'sodaE') else None
    experts = []
    if soda is not None and cfg.get('replay_orph'): soda.inverter = DFReplay(C, D, cfg, cfg['seed'])
    ue = UECons(cfg) if meth == 'uecons' else None
    dfr = DFReplay(C, D, cfg, cfg['seed']) if meth in ('dfreplay', 'soda_dfr') else None
    arrived = np.zeros(T, bool); hist = []; orph_round = np.full(T, -1); task_bases = {}; cg_cache = {}
    t0 = time.time(); srv_time = 0.0
    for r in range(cfg['R']):
        active = [k for k, c in enumerate(clients) if c['arrive'] <= r and (c['depart'] is None or r < c['depart'])]
        for k in active: arrived[clients[k]['task']] = True
        held = np.zeros(T, bool)
        for k in active: held[clients[k]['task']] = True
        for t in range(T):
            if arrived[t] and not held[t] and orph_round[t] < 0: orph_round[t] = r
            if held[t]: orph_round[t] = -1
        if not active:
            hist.append(evaluate(theta, Xte, yte, C, T, arrived)); continue
        nsel = max(1, int(round(cfg['q'] * len(active))))
        sel = rng.choice(active, nsel, replace=False)
        new, ns, deltas = [], [], []
        teacher = theta if meth == 'fedlwf' else None
        for k in sel:
            cl = clients[k]
            lc = torch.arange(cl['task'] * cpt, (cl['task'] + 1) * cpt)
            if meth in ('lga', 'cgofed'):
                seen_old = [c for t in range(T) if arrived[t] and t != cl['task'] for c in range(t * cpt, (t + 1) * cpt)]
                bases = None
                if meth == 'cgofed':
                    if cl.get('sent') is None:       # first participation: send representation bases of the local task
                        with torch.no_grad():
                            Xs = cl['X'][:min(len(cl['y']), 500)]
                            hs = torch.relu(Fn.linear(Xs, theta['W1'], theta['b1']))
                        cl['sent'] = True
                        tb = task_bases.setdefault(cl['task'], {'B1': None, 'B2': None})
                        tb['B1'] = merge_basis(tb['B1'], rep_basis(Xs, cfg['cg_energy']), cfg['cg_energy'])
                        tb['B2'] = merge_basis(tb['B2'], rep_basis(hs, cfg['cg_energy']), cfg['cg_energy'])
                        cg_cache.clear()                 # bases changed
                    if cl['task'] not in cg_cache:
                        others = [v for t, v in task_bases.items() if t != cl['task']]
                        B1 = None; B2 = None
                        for v in others:
                            B1 = merge_basis(B1, v['B1'], cfg['cg_energy']); B2 = merge_basis(B2, v['B2'], cfg['cg_energy'])
                        cg_cache[cl['task']] = {'B1': B1, 'B2': B2} if others else None
                    bases = cg_cache[cl['task']]
                th_k = local_train_fcil(theta, cl['X'], cl['y'], cfg, rng, lc, seen_old, bases)
            else:
                th_k = local_train(theta, cl['X'], cl['y'], cfg, rng, teacher=teacher, local_classes=lc)
            new.append(th_k); ns.append(len(cl['y'])); deltas.append({kk: th_k[kk] - theta[kk] for kk in th_k})
        N = float(sum(ns))
        agg = {kk: sum(n * m[kk] for n, m in zip(ns, new)) / N for kk in theta}
        ts = time.time()
        if soda is not None:
            sup = soda.support(r, deltas, ns, cfg['secagg'])
            if dfr is not None:              # complementary use: replay first, then SODA step
                seen = np.zeros(C, bool)
                for t in range(T):
                    if arrived[t]: seen[t * cpt:(t + 1) * cpt] = True
                agg = dfr.step(r, agg, np.where(sup)[0], seen)
            nlog = len(soda.log)
            theta = soda.step(r, agg, sup, theta)
            if meth == 'sodaE':                      # frozen rollback experts serve orphaned logits
                for e in experts: e['cls'] -= set(int(c) for c in np.where(sup)[0])
                experts[:] = [e for e in experts if e['cls']]
                byl = {}
                for (rr, c, ev) in soda.log[nlog:]:
                    if ev == 'orphan': byl.setdefault(int(soda.last[c]), []).append(int(c))
                for l, cs in byl.items():
                    experts.append(dict(cls=set(cs), th=clone(soda.buf.get(l, theta))))
        elif ue is not None:
            theta = ue.step(r, agg, theta)
        elif dfr is not None:
            sup = np.zeros(C, bool)
            for d in deltas: sup |= (d['b2'] > 0).numpy()
            seen = np.zeros(C, bool)
            for t in range(T):
                if arrived[t]: seen[t * cpt:(t + 1) * cpt] = True
            theta = dfr.step(r, agg, np.where(sup)[0], seen)
        else:
            theta = agg
        srv_time += time.time() - ts
        if r % cfg['eval_every'] == 0 or r == cfg['R'] - 1:
            served = theta
            if soda is not None and cfg['align'] == 'serve': served = soda.calibrate(theta)
            if soda is not None and cfg['align'] == 'track': served = soda.track(theta)
            if experts:
                with torch.no_grad():
                    z = forward(served, Xte)
                    for e in experts:
                        cl = sorted(e['cls']); z[:, cl] = forward(e['th'], Xte)[:, cl]
                a = evaluate_logits(z, yte, C, T, arrived)
            else:
                a = evaluate(served, Xte, yte, C, T, arrived)
            hist.append(a)
            if cfg.get('verbose') and r % 20 == 0:
                print(f"r{r:3d} acc={np.nanmean(a):.3f} active={len(active)} orphan={np.sum(orph_round>=0)} {time.time()-t0:.0f}s", flush=True)
    final = hist[-1]
    held_end = np.zeros(T, bool)
    for c in clients:
        if c['arrive'] <= cfg['R'] - 1 and (c['depart'] is None or cfg['R'] - 1 < c['depart']): held_end[c['task']] = True
    out = dict(cfg={k: v for k, v in cfg.items() if k != 'C'}, final=final.tolist(),
               acc_all=float(np.nanmean(final)),
               acc_orph=float(np.nanmean(final[arrived & ~held_end])) if np.any(arrived & ~held_end) else None,
               acc_act=float(np.nanmean(final[held_end])) if np.any(held_end) else None,
               orph_round=orph_round.tolist(), hist=[h.tolist() for h in hist], time=time.time() - t0,
               srv_time=srv_time,
               clients=[dict(task=c['task'], n=len(c['idx']), arrive=c['arrive'], depart=c['depart']) for c in clients])
    if soda is not None: out['det_log'] = soda.log
    return out


DEFAULT = dict(dataset='c100', H=256, tau=40, batch=64, lr=0.2, q=1.0, R=150, eval_every=2, seed=0,
               method='fedavg', mu=0.01, kd_T=2.0, kd_alpha=1.0, lga_rd=1.0, cg_relax=0.8, cg_energy=0.95,
               W=10, lam=0.01, hid='none', eps=1e-4, test='row', excl=False, rollback=True, replay_orph=False, anchor_head=True, leak=True, secagg=False, align='serve',
               lam_ue=1.0, P=15, inv_M=20, inv_steps=60, inv_every=5, G=10, srv_lr=0.05,
               scn=dict(type='stream', P=12, m_list=[1, 2, 3, 4, 6], alpha=1.0, Lmin=15, Lmax=45, p_leave=0.7))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='{}'); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = copy.deepcopy(DEFAULT); upd = json.loads(a.cfg)
    if 'scn' in upd: cfg['scn'].update(upd.pop('scn'))
    cfg.update(upd); cfg['verbose'] = True
    res = run(cfg)
    print('acc_all %.4f acc_orph %s acc_act %s time %.0fs srv %.1fs' % (res['acc_all'], res['acc_orph'], res['acc_act'], res['time'], res['srv_time']))
    if a.out: json.dump(res, open(a.out, 'w'))
