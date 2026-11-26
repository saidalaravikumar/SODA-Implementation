import paths as P
import json, glob, numpy as np
RES=P.RES
def load(exp,name): return [json.load(open(f)) for f in sorted(glob.glob(f'{RES}/{exp}/{name}_s[0-9]*.json'))]
def ms(v):
    v=np.array([x for x in v if x is not None],float); return v.mean()*100, v.std()*100
NM=[('nochurn','No churn (reference)'),('fedavg','FedAvg'),('fedprox','FedProx'),('fedlwf','FedLwF'),('uecons','UE Cons'),('dfreplay','DF Replay'),('soda','SODA (proposed)'),('sodaR','SODA-R (proposed)'),('soda_dfr','SODA+DFR (proposed)')]
vals={}
for ds in ['c100','c10']:
    for k,_ in NM:
        rs=load('E3',f'{ds}_{k}')
        aot=[np.nanmean(np.nanmean(np.array(r['hist'],float),1)) for r in rs]
        vals[(ds,k)]=dict(all=ms([r['acc_all'] for r in rs]),orph=ms([r['acc_orph'] for r in rs]) if k!='nochurn' else (np.nan,0),
                          act=ms([r['acc_act'] for r in rs]),aot=ms(aot),srv=np.mean([r['srv_time'] for r in rs]))
best={}
for ds in ['c100','c10']:
    for m in ['all','orph','act','aot']:
        best[(ds,m)]=max(vals[(ds,k)][m][0] for k,_ in NM[1:])
lines=[]
for k,lab in NM:
    cells=[lab]
    for ds in ['c100','c10']:
        for m in ['all','orph','act','aot']:
            mu,sd=vals[(ds,k)][m]
            if np.isnan(mu): cells.append('n/a'); continue
            s=f'{mu:.1f}'
            if k!='nochurn' and abs(mu-best[(ds,m)])<1e-9: s=r'\textbf{'+s+'}'
            cells.append(s)
    cells.append(f"{vals[('c100',k)]['srv']:.1f}")
    lines.append(' & '.join(cells)+r' \\')
    if k=='nochurn': lines.append(r'\midrule')
head=[r'\begin{tabular}{lccccccccc}',r'\toprule',r'& \multicolumn{4}{c}{CIFAR-100} & \multicolumn{4}{c}{CIFAR-10} & Server \\',
      r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}','Method & All & Orph & Act & AOT & All & Orph & Act & AOT & time (s) \\\\',r'\midrule']
open(f'{RES}/table_E3.tex','w').write('\n'.join(head+lines+[r'\bottomrule',r'\end{tabular}'])+'\n')
print('\n'.join(lines))
# std summary
for ds in ['c100','c10']:
    print(ds, {k: round(vals[(ds,k)]['all'][1],1) for k,_ in NM})

# ---- ablation table
rows=[('soda','SODA (full)'),('no_leak','without leak return'),('no_rollback','without rollback'),('no_align','without norm alignment'),
      ('align_track','tracking instead of alignment'),('hid_anchor','with hidden anchor, $\\lambda=0.01$'),('hid_proj','with readout projection'),
      ('test_bias','bias test only'),('secagg','secure aggregate test'),('W3','$W=3$'),('W20','$W=20$')]
L=[r'\begin{tabular}{lccc}',r'\toprule','Variant & All & Orph & Act \\\\',r'\midrule']
for k,lab in rows:
    rs=load('E3','c100_soda') if k=='soda' else load('E4',k)
    a=ms([r['acc_all'] for r in rs]); o=ms([r['acc_orph'] for r in rs]); c=ms([r['acc_act'] for r in rs])
    L.append(f'{lab} & {a[0]:.1f} & {o[0]:.1f} & {c[0]:.1f} \\\\')
    if k=='soda': L.append(r'\midrule')
L+= [r'\bottomrule',r'\end{tabular}']
open(f'{RES}/table_E4.tex','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
