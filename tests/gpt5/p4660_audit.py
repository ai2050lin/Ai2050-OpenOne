"""Local recomputation from uncentered color scores and all 55 margins."""
from p4660_metrics import *

def audit(tag):
    items=read(B/'pairs.json')
    old=read(O58/'pairs.json')
    assert not {s for row in items for s in row['names']}&{s for row in old for s in row['names']}
    assert not {a['group']for a in items}&{a['group']for a in old}
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    for model in tags:
        rr=read(B/(model+'.json'))
        scores=np.load(folder(model,2)/'scores.npy')
        for i,a in enumerate(items):
            assert (scores[:,a['index']].argmax(-1)==a['gold']).all()
            for j in (0,1):
                def span(k):
                    row=rr[j*len(rr)//2+2*items[k]['index']]
                    return (row['start'],row['end'])
                for g,r in enumerate(refs[j,i]):
                    if r<0:continue
                    assert r!=i and span(i)==span(r)
                    assert (a['gold']==items[r]['gold'])==(g!=2)
                    if g:assert i//2!=r//2
                    else:assert r==i^1
    out=check(folder(tag,3))
    assert read(out/'phase.json')['proofs']['forecast']==sha(B/'forecast.json')
    raw=np.load(out/'scores.npz')
    p=np.load(B/(tag+'_prediction.npz'))
    rows=read(B/(tag+'_metrics.json'))
    impact=np.load(folder(tag,2)/'write.npy')
    W=impact.reshape(2,-1,2,impact.shape[-2]*impact.shape[-1])[:,[a['index']for a in items]].astype(float)
    E=(W[:,:,1]-W[:,:,0])
    E=(E-E[:,np.arange(len(items))^1])/2
    U=np.load(O57/(tag[0]+'3/bases.npz'))['0'].astype(float)
    E-=E@U@U.T
    max_d=float(abs(E.reshape(2*len(items),-1)-np.load(out/'d.npy')).max())
    assert max_d<1e-5
    labels=np.array([o['group']for o in items])
    def agg(v):
        return np.mean([v[(labels==g)&complete].mean()for g in set(labels[complete])])
    low,high=np.triu_indices(11,1)
    def sq(v):return ((v[...,low]-v[...,high])**2).sum(-1)/121
    def step(name):
        return (raw[name+'_plus'].astype(float)-raw[name+'_minus'])*4
    errors=[]
    for j in (0,1):
        table=rows[j]['main']
        def compare(key,value):
            errors.append(float(abs(value-table[key][0])))
        joint=[]
        for g,name in enumerate(roles):
            K,V,T=[(step(f'r{g}_{k}')-step('open')).reshape(2,-1,11)[j]for k in [1,2,3]]
            den=agg(sq(T))
            compare(name+'_j_int',agg(sq(T-K-V))/den)
            # Polarization of <T,V-K> retains the effect of the interaction in T.
            compare(name+'_j_Vshare',.5+agg(sq(T+V-K)-sq(T-V+K))/(8*den))
            joint.append(T)
        joint=np.stack(joint,1)
        for method in methods:
            err=joint-p[method][j,:,:,2,2]
            compare('KV_j_R_'+method,1-agg(sq(err))/agg(sq(joint)))
        mask=np.load(out/'valid.npy')
        matrix=np.zeros((len(mask),6,11))
        for i in range(6):
            def delta(name):
                return (raw[f'{name}_{i}_1'].astype(float)-raw[f'{name}_{i}_-1'])*4
            matrix[mask,i]=delta('other')-delta('base')
        matrix=matrix.reshape(2,-1,6,11)[j]
        lam=np.linalg.eigvalsh(matrix@(np.eye(11)-1/11)@matrix.transpose(0,2,1))
        compare('shift_oracle2',agg(lam[:,-2:].sum(1))/agg(lam.sum(1)))
    assert max(errors)<1e-8,errors
    summary=dict(arithmeticMax=max(errors),checks=len(errors),max_d=max_d,
                 complete=int(complete.sum()),**read(out/'errors.json'))
    write(B/(tag+'_audit.json'),summary)
    print(tag,summary)
if __name__=='__main__':
    check_write(B,64<<20)
    for tag in sys.argv[1:]or tags:audit(tag)
