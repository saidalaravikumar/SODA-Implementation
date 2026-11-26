"""Resumable runner for the version_4 experiments.  Each job writes
results/<exp>/<name>_s<seed>.json and is skipped when the file exists.
    NWORK=2 python3 run_v4.py CNN V4 E3X E2X V8E3 V8E2 V8TIN V8K V8CG V9 V9S
"""
import paths as P
import os, sys, json, copy, multiprocessing as mp
RES = P.RES
SODA = dict(method='soda', hid='none', align='serve', W=10, leak=True, anchor_head=True)


def jobs_CNN():
    J = []
    for s in [0, 1, 2, 3, 4]:
        for n, v in [('nochurn', dict(method='fedavg', scn=dict(nochurn=True))), ('fedavg', dict(method='fedavg')),
                     ('dfreplay', dict(method='dfreplay')), ('soda', dict(SODA)), ('sodaR', dict(SODA, method='sodaR')),
                     ('sodaR_bb', dict(SODA, method='sodaR', bb_lam=0.5)), ('sodaE', dict(SODA, method='sodaE'))]:
            if n == 'sodaR_bb' and s > 0: continue
            J.append(('CNN', f'c100_{n}', s, v, 'cnn'))
    return J


def jobs_E3X():   # two more seeds of the frozen-feature stream benchmark (5 seeds in total)
    import run_all
    J = []
    for ds in ['c100', 'c10']:
        for n, v in run_all.METHODS + [('fedrs', dict(method='fedrs')), ('sodaE', dict(SODA, method='sodaE'))]:
            for s in [3, 4] + ([0, 1, 2] if n in ('fedrs', 'sodaE') else []):
                cfg = copy.deepcopy(v); cfg['dataset'] = ds
                if ds == 'c10':
                    cfg['scn'] = dict(cfg.get('scn', {}), P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
                J.append(('E3', f'{ds}_{n}', s, cfg, 'head'))
    return J


def jobs_E2X():   # version_12: more methods in the concentration study (random departures)
    import run_all
    J = []
    for s in range(6):
        scn = dict(type='random', m_list=[1, 2, 4, 8, 16], alpha=0.5, p=0.6, lo=20, hi=60)
        for n, v in [('fedprox', dict(method='fedprox')), ('fedlwf', dict(method='fedlwf', kd_alpha=0.1)),
                     ('fedrs', dict(method='fedrs')), ('dfreplay', dict(method='dfreplay')),
                     ('sodaR', dict(SODA, replay_orph=True)), ('sodaE', dict(SODA, method='sodaE'))]:
            J.append(('E2', n, s, dict(v, R=100, scn=scn), 'head'))
    return J


def jobs_V4():   # generalized simulator: detection, Dirichlet, temporary churn, optimizers, RA-SODA
    import fl4
    return [(e, n, s, v, 'fl4') for (e, n, s, v) in fl4.all_jobs()]


def work(job):
    exp, name, seed, v, kind = job
    out = f'{RES}/{exp}/{name}_s{seed}.json'
    if os.path.exists(out): return out
    os.environ['NTH'] = '1'
    import torch; torch.set_num_threads(1)
    if kind == 'cnn':
        import fcl_cnn as M
    elif kind == 'fl4':
        import fl4 as M
    else:
        import fcl_churn as M
    cfg = copy.deepcopy(M.DEFAULT); v = copy.deepcopy(v)
    if 'scn' in v: cfg['scn'] = dict(cfg['scn'], **v.pop('scn'))
    cfg.update(v); cfg['seed'] = seed
    r = M.run(cfg)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(r, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
    print('done', exp, name, seed, 'all %.3f orph %s act %s %.0fs' % (r['acc_all'], r.get('acc_orph'), r.get('acc_act'), r['time']), flush=True)
    return out



NEWB = [('lga', dict(method='lga')), ('cgofed', dict(method='cgofed'))]


def jobs_V8E3():   # recent baselines on the CIFAR streams, five seeds
    J = []
    for ds in ['c100', 'c10']:
        for n, v in NEWB:
            for s in range(5):
                cfg = copy.deepcopy(v); cfg['dataset'] = ds
                if ds == 'c10':
                    cfg['scn'] = dict(P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
                J.append(('E3', f'{ds}_{n}', s, cfg, 'head'))
    return J


def jobs_V8TIN():  # Tiny-ImageNet stream: 200 classes, 20 tasks, five seeds
    import run_all
    M = dict(run_all.METHODS)
    names = ['nochurn', 'fedavg', 'fedrs', 'dfreplay', 'soda', 'sodaR', 'soda_dfr']
    meth = [(n, M[n]) for n in names if n in M] + NEWB + [('fedrs', dict(method='fedrs')), ('sodaE', dict(SODA, method='sodaE'))]
    seen, J = set(), []
    for s in range(5):
        for n, v in meth:
            if (n, s) in seen: continue
            seen.add((n, s))
            cfg = copy.deepcopy(v); cfg['dataset'] = 'tin'; cfg['R'] = 300
            cfg['scn'] = dict(cfg.get('scn', {}), P=12)
            J.append(('TIN', f'tin_{n}', s, cfg, 'head'))
    return J


def jobs_V8E2():   # concentration study: six more seeds for all methods, recent baselines on all seeds
    J = []
    scn = dict(type='random', m_list=[1, 2, 4, 8, 16], alpha=0.5, p=0.6, lo=20, hi=60)
    meth = [('nochurn', dict(method='fedavg', scn=dict(scn, p=0.0))), ('fedavg', dict(method='fedavg')), ('fedrs', dict(method='fedrs')),
            ('dfreplay', dict(method='dfreplay')), ('soda', dict(SODA)), ('sodaR', dict(SODA, replay_orph=True)),
            ('sodaE', dict(SODA, method='sodaE'))] + NEWB
    for s in range(10):
        for n, v in meth:
            if s < 6 and n not in ('lga', 'cgofed'): continue
            cfg = copy.deepcopy(v); cfg['R'] = 100
            cfg['scn'] = dict(scn, **v.get('scn', {}))
            J.append(('E2', n, s, cfg, 'head'))
    return J


def jobs_V8CG():   # CGoFed relaxation sweep, CIFAR-100 seeds 0 and 1
    J = []
    for rel in [0.5, 0.8]:
        for s in [0, 1]:
            J.append(('CGT', f'c100_cgofed_rel{rel}', s, dict(method='cgofed', dataset='c100', cg_relax=rel), 'head'))
    return J


def jobs_V8K():   # sensitivity: serving calibration at half strength (gamma^(1/2)), all three stream datasets
    J = []
    for s in range(5):
        for ds in ['tin', 'c100', 'c10']:
            cfg = dict(SODA, align_pow=0.5, dataset=ds)
            if ds == 'c10': cfg['scn'] = dict(P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
            if ds == 'tin': cfg['R'] = 300; cfg['scn'] = dict(P=12)
            J.append(('TIN' if ds == 'tin' else 'E3', f'{ds}_sodaK', s, cfg, 'head'))
    return J


def jobs_V8TINR():  # same jobs as V8TIN in reverse order, for a second runner
    return jobs_V8TIN()[::-1]


def jobs_V9():    # adaptive serving calibration (SODA-A) and SODA-R+ (rehearses active classes too)
    J = []
    for s in range(5):
        for ds in ['tin', 'c100', 'c10']:
            for n, extra in [('sodaA', dict(align_pow='auto')), ('sodaRp', dict(align_pow='auto', replay_orph=True, replay_act=True))]:
                cfg = dict(SODA, dataset=ds, **extra)
                if ds == 'c10': cfg['scn'] = dict(P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
                if ds == 'tin': cfg['R'] = 300; cfg['scn'] = dict(P=12)
                J.append(('TIN' if ds == 'tin' else 'E3', f'{ds}_{n}', s, cfg, 'head'))
    return J


def jobs_V9R():
    return jobs_V9()[::-1]


def jobs_V9S():   # seeds 5 to 9 for every method of the stream benchmark, three datasets
    import run_all
    M = dict(run_all.METHODS)
    base = [(n, M[n]) for n in ['nochurn', 'fedavg', 'dfreplay', 'soda', 'sodaR', 'soda_dfr']] + NEWB + \
           [('fedrs', dict(method='fedrs')), ('sodaE', dict(SODA, method='sodaE')),
            ('sodaA', dict(SODA, align_pow='auto')), ('sodaRp', dict(SODA, align_pow='auto', replay_orph=True, replay_act=True))]
    J = []
    for s in range(5, 10):
        for ds in ['c100', 'c10', 'tin']:
            for n, v in base:
                cfg = copy.deepcopy(v); cfg['dataset'] = ds
                if ds == 'c10': cfg['scn'] = dict(cfg.get('scn', {}), P=20, m_list=[1, 2, 3, 4, 6]); cfg['R'] = 130
                if ds == 'tin': cfg['R'] = 300; cfg['scn'] = dict(cfg.get('scn', {}), P=12)
                J.append(('TIN' if ds == 'tin' else 'E3', f'{ds}_{n}', s, cfg, 'head'))
    return J


def jobs_V9SR():
    return jobs_V9S()[::-1]

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    J = []
    for e in sys.argv[1:]: J += globals()['jobs_' + e]()
    J = [j for j in J if not os.path.exists(f'{RES}/{j[0]}/{j[1]}_s{j[2]}.json')]
    print(len(J), 'jobs', flush=True)
    with mp.get_context('spawn').Pool(int(os.environ.get('NWORK', '2'))) as p:
        for _ in p.imap_unordered(work, J): pass
