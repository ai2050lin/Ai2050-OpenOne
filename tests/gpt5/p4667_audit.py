"""Independent item-level reconstruction from branch scores; exploratory strata."""
from p4667_eval import *
def audit(tag):
    root=B/(tag[0]+'t')
    disc=B/(tag[0]+'d')
    rows=[r for r in read(B/(tag+'.json'))['rows'] if not r['dev']]
    raw=dict(np.load(root/'effects.npz'))
    fr=np.load(disc/'freeze.npz')
    up=np.load(root/'up.npz')['write']
    val=read(B/(tag+'t.json'))
    assert not ({v['family']for v in panel if v['dev']}&{v['family']for v in panel if not v['dev']})
    out={}
    for k in layers:
        lookup={j:x.astype(float)for j,x in zip(raw['names'],raw['values'])}
        group=np.load(root/f'D{k}.npz')
        assert np.array_equal(group['ids'],fr[f'D{k}'])
        table={}
        for o in sorted({v['i']for v in rows if v['i']<len(panel)}):
            ind=[i for i,v in enumerate(rows)if v['i']==o and v['frame']=='B']
            assert (up[ind]==up[ind[0]]).all()
            def measure(typ):
                return np.stack([(lookup[f'D{k}{typ}{j}'][ind,:11]-raw['bad'][ind,:11]).std(axis=1) for j in range(5)],axis=1)
            table[o]=(measure('save'),measure('unit'))
        delta=[];idx=[];sub={}
        for o,(m,w) in table.items():
            start=0 if len(m)==2 else 2
            idx.append(o)
            t=m[:,start:start+len(m)]
            delta.append(np.diag(t).mean()-(t.sum()-np.trace(t))/(len(t)*(len(t)-1)))
            for i,j in [(0,1)] if len(m)==2 else [(2,3),(2,4),(3,4)]:
                for label,v in [('raw',m),('unit',w)]:
                    margin=(v[i-start,i]+v[j-start,j]-v[i-start,j]-v[j-start,i])/2
                    sub.setdefault(roles[i]+'_'+roles[j]+'_'+label,[]).append([o,margin])
        main=ci(np.array(delta),idx)
        assert np.allclose(main,val['frames']['B']['all'][str(k)]['save']['contrasts'][0],atol=1e-10)
        out[k]={key:ci(np.array([m for o,m in z]),[o for o,m in z])for key,z in sub.items()}
    return out
if __name__=='__main__':
    check_write(B,1<<26)
    for obj in [read(B/'cross.json')['files'],read(B/'seal.json')]:
        for k,h in obj.items():assert sha(ROOT/k)==h,k
    for path in B.glob('*/done.json'):
        for k,h in read(path).items():assert sha(path.parent/k)==h
    a={t:audit(t)for t in ['qwen','glm']}
    write(B/'audit_pairs.json',a)
    for t in a:print(t,{k:np.round(x[:3],6).tolist()for k,x in a[t][34].items()})
