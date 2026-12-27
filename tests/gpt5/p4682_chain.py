"""Combine only rows linked by model, digitized input and intervention. Different arms stay distinct."""
from p4682_panel import *
from p4680_metrics import endpoint
def traces(tag):
    root=B/tag[0]
    add=B/(tag[0]+'i')
    late=B/(tag[0]+'l')
    rows=read(B/f'{tag}_test.json')
    for d in (root,late,add):
        assert read(d/'audit.json')['n']==len(rows)
        assert sha(d/'arms.npz')==read(d/'done.json')['arms.npz']
    src=np.array([r['source'] for r in rows])
    dst=np.array([r['goal'] for r in rows])
    ix=np.arange(len(rows))
    table=dict(row=ix,donor=ix^4,pair=ix//16,text=[r['text']for r in rows],source=[colors[i] for i in src],target=[colors[i] for i in dst])
    components=np.load(add/'components.npz')
    for k in ['E','N','cos']:table['hs8_'+k]=components[k]
    for k in [0,8,20]:
        z=np.load(root/f'forecast{k}.npz')['role']
        table[f'forecast{k}_bridge']=endpoint(z[:,11:22],src,dst)['margin']
    paths=np.load(root/'path.npz')
    natural=np.load(root/'last.npy',mmap_mode='r')
    for k in [14,20,24,28,36,40]:
        ref=natural[k,ix^4].astype(float)
        den=((ref-natural[k])**2).sum(-1)
        err=((ref-paths['bridge'+str(k)])**2).sum(-1)
        table[f'bridge{k}_recovery']=[1-a/b if b else '' for a,b in zip(err,den)]
    shifts=np.load(late/'changes.npz')
    for k in range(28,36):
        table[f'joint_B{k}_group_norm']=np.linalg.norm(shifts[str(k)],axis=1)
    for key,d,keys in [('primary',root,['base','bridge','free']),('joint',late,['late','both','cut','ctrl','keep','ctrlkeep']),('explore',add,['E','N','cut','ctrl','keep','ctrlkeep'])]:
        a=np.load(d/'arms.npz')
        for k in keys:
            ep=endpoint(a[k].astype(float),src,dst)
            table[key+'_'+k]=ep['margin']
            table[key+'_'+k+'_win']=[colors[i]for i in ep['win']]
    assert all(len(x)==704 for x in table.values())
    with (B/f'{tag}_trace.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(table.keys())
        w.writerows(zip(*table.values()))
    print(tag,len(table),table['joint_both'][0],table['explore_N'][0])
for tag in models:traces(tag)
