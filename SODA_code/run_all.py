"""Resumable experiment runner.  Every job writes results/<exp>/<name>_s<seed>.json and
is skipped if that file already exists, so a killed session can simply be restarted:
    python3 run_all.py E1 E2 E3 E4 E5        (two worker processes, one thread each)
"""
import paths as P
import sys, os, json, copy, itertools, multiprocessing as mp

RES = P.RES
SEEDS = [0, 1, 2]
SODA = dict(method='soda', hid='none', align='serve', W=10, leak=True, anchor_head=True)


def jobs_E1():   # controlled orphaning, forgetting curves versus retained share rho
    J = []
    for rho in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        for s in SEEDS:
            scn = dict(type='controlled', m_probe=10, m_other=3, rho=rho, t_dep=40)
            J.append(('E1', f'fedavg_rho{rho}', s, dict(method='fedavg', R=120, scn=scn)))
    for name, v in [('soda', SODA), ('sodaR', dict(SODA, replay_orph=True)), ('sodaH', dict(SODA, hid='anchor', lam=0.01)),
                    ('dfreplay', dict(method='dfreplay')), ('fedlwf', dict(method='fedlwf', kd_alpha=0.1))]:
        for s in SEEDS:
            scn = dict(type='controlled', m_probe=10, m_other=3, rho=0.0, t_dep=40)
            J.append(('E1', f'{name}_rho0.0', s, dict(v, R=120, scn=scn)))
    return J


def jobs_E2():   # concentration study: random departures, Dirichlet splits
    J = []
    for s in range(6):
        scn = dict(type='random', m_list=[1, 2, 4, 8, 16], alpha=0.5, p=0.6, lo=20, hi=60)
        for name, v in [('fedavg', dict(method='fedavg')), ('soda', SODA)]:
            J.append(('E2', name, s, dict(v, R=100, scn=scn)))
        J.append(('E2', 'nochurn', s, dict(method='fedavg', R=100, scn=dict(scn, p=0.0))))
    return J


METHODS = [('nochurn', dict(method='fedavg', scn=dict(nochurn=True))),
           ('fedavg', dict(method='fedavg')), ('fedprox', dict(method='fedprox')),
           ('fedlwf', dict(method='fedlwf', kd_alpha=0.1)), ('uecons', dict(method='uecons', lam_ue=0.01)),
           ('dfreplay', dict(method='dfreplay')), ('soda', SODA), ('sodaR', dict(SODA, replay_orph=True)),
           ('soda_dfr', dict(SODA, method='soda_dfr'))]


def jobs_E3():   # stream benchmark, CIFAR-100 and CIFAR-10
    J = []
    for ds in ['c100', 'c10']:
        for name, v in METHODS:
            for s in SEEDS:
                cfg = copy.deepcopy(v); cfg['dataset'] = ds
                if ds == 'c10':
                    cfg['scn'] = dict(cfg.get('scn', {}), P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
                J.append(('E3', f'{ds}_{name}', s, cfg))
    return J


def jobs_E4():   # ablations on CIFAR-100 stream
    A = [('no_leak', dict(SODA, leak=False)), ('no_align', dict(SODA, align='none')),
         ('align_track', dict(SODA, align='track')), ('no_rollback', dict(SODA, rollback=False)),
         ('hid_proj', dict(SODA, hid='proj')), ('hid_anchor', dict(SODA, hid='anchor', lam=0.01)),
         ('test_bias', dict(SODA, test='bias')), ('secagg', dict(SODA, secagg=True)),
         ('W3', dict(SODA, W=3)), ('W20', dict(SODA, W=20))]
    return [('E4', n, s, v) for n, v in A for s in SEEDS]


def jobs_E5():   # detection under partial participation (q = 0.5): false alarms versus W
    J = []
    for W in [2, 5, 10, 20]:
        for s in SEEDS:
            J.append(('E5', f'q05_W{W}', s, dict(SODA, W=W, q=0.5)))
            J.append(('E5', f'q05_W{W}_secagg', s, dict(SODA, W=W, q=0.5, secagg=True)))
    return J


def work(job):
    exp, name, seed, v = job
    out = f'{RES}/{exp}/{name}_s{seed}.json'
    if os.path.exists(out): return out
    os.environ['NTH'] = '1'
    import fcl_churn as F
    cfg = copy.deepcopy(F.DEFAULT); v = copy.deepcopy(v)
    if 'scn' in v: cfg['scn'].update(v.pop('scn'))
    cfg.update(v); cfg['seed'] = seed
    r = F.run(cfg)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(r, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    print('done', exp, name, seed, 'all %.3f orph %s act %s %.0fs' % (r['acc_all'], r['acc_orph'], r['acc_act'], r['time']), flush=True)
    return out


if __name__ == '__main__':
    J = []
    for e in sys.argv[1:]: J += globals()['jobs_' + e]()
    J = [j for j in J if not os.path.exists(f'{RES}/{j[0]}/{j[1]}_s{j[2]}.json')]
    print(len(J), 'jobs to run', flush=True)
    with mp.get_context('fork').Pool(int(os.environ.get('NWORK', '2'))) as p:
        for _ in p.imap_unordered(work, J): pass
