"""Opposite layout prediction. Only the response uses anything measured after hs34."""
from p4518_sources import *
def inputs18():
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    ids=h[:,0];ref=k[:,0]
    with np.load(S18/'local'/'panel.npz') as s:
        x=s['proj'];dx=x[ids]-x[ref];allh=s['headsAll']
        need(np.array_equal(s['test'],te),'fold')
    t=np.load(TR17/'local'/'projection.npz')
    gamma=t['gamma'];raw=t['raw'];obs=t['measured'][:,1,:2].astype(float)
    length=[len(p[i]['spans']['N']) for i in ids[:,0]]
    peer=[min((r for r,v in enumerate(m['a']) if r!=j and v['genus']==m['a'][j]['genus']),key=lambda r:(abs(length[r]-length[j]),m['a'][r]['code']))for j in range(len(h))]
    need(all(peer[i]in te and peer[i]!=i for i in te),'peer')
    x={name:dx[:,:,a,:,:2].sum(2)for a,name in enumerate(METHODS)}
    x.update(wrong=x['focus'][peer],heads=dx[:,:,0,0,:2],products=dx[:,:,0,1,:2],h14=allh[ids,54,:2]-allh[ref,54,:2],
        hs31=raw[62,ids,1,:2]-raw[62,ref,1,:2],hs34=raw[68,ids,1,:2]-raw[68,ref,1,:2])
    scores={tag:r@gamma[:2] for tag,r in x.items()}
    scores['otherTwo']=dx[:,:,0,:,2:].sum(2)@gamma[2:4]
    early=lens[34,:,3].astype(float)
    new=f[:,:,[1,4]]
    scores['lens']=zero16(early[new[:,0]]-early[b[:,0]])
    final=zero16(z[:,:11].astype(float))
    return m,te,x,scores,obs[h]-obs[k],final[new]-final[b]
def forecast18(q,log):
    m,te,x,scores,u,t=inputs18()
    need(list(inv.HUES[-2:])==['white','yellow'],'nine')
    rows=[];summ=[];results={}
    for r,role in enumerate(['taxon','common']):
        sel=[j for j in te if not r or ' 'in m['a'][j]['common']]
        g=bygen17(m,sel);nf=len({s[0]for s,i in g})
        for d,layout in enumerate(['NPtoPN','PNtoNP','both']):
            source=[d]if d<2 else [0,1];target=[1-i for i in source]
            for task in ['up','9998','7339','color','nine','added']:
                isup=task in ('up','9998','7339')
                def subset(a):
                    if isup:return a if task=='up' else a[...,0:1]if task=='9998'else a[...,1:2]
                    return zero16(a[...,:9] if task=='nine' else a)
                y=subset((u if isup else t)[:,r][:,target])
                X={k:subset(v[:,source])for k,v in (x if isup else scores).items()}
                if task=='added':
                    data={k:nested17([X['lens']] if k=='lens'else [X['lens'],X[k]],y,g)[0]for k in ['focus','lens','wrong','otherTwo','static','energy','history','random','oldrows']}
                else:
                    data={k:predict17(v,y,g)[0]for k,v in X.items()}
                f0=data['focus'];gains=[]
                for tag,v in data.items():
                    q0=ci17(v);inc=ci17(f0-v)
                    rows.append(dict(role=role,layout=layout,task=task,method=tag,n=len(sel),genera=len(g),families=nf,R=q0[0],lo=q0[1],hi=q0[2],
                        focusMinus=inc[0],diffLo=inc[1],diffHi=inc[2]))
                    if tag in ['wrong','static','energy','random','history','oldrows']or (task=='added'and tag in ['lens','otherTwo']):
                        gains.append(inc[0]>.05 and inc[1]>0)
                passed=bool(len(g)>=20 and nf>=10 and f0[0]>.1 and ci17(f0)[1]>0 and all(gains))
                summ.append(dict(role=role,layout=layout,task=task,R=f0[0],lo=ci17(f0)[1],hi=ci17(f0)[2],passed=passed))
                if d==2:results[role+'_'+task]=ci17(f0)
            log(role+'_'+layout,1+d+3*r,6)
    return dict(focus=results,anyPass=any(v['passed']for v in summ)),rows,summ
if __name__=='__main__':
    stage18(F18,forecast18,dict(common=SPEC18,source='Unnormalized upstream residual increments projected onto B34 up rows. Fixed static centered gamma template for output. No future gate/scale. Scores predicted via nonnegative slope. Compare joint, each row separately, direct vs incremental on hs34 lens. Controls with same budget include identical pair of historical heads replacing selected heads only. h14 from discovery is exploratory. Form direction specified by source to target. Both stacks the two directions in one fit.'),[S18],['p4518_sources.py'])
