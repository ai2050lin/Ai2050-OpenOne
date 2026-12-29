"""Post-hoc diagnostics. Do not refit groups, select new thresholds or count as replication."""
from p4753_score import *
def analyze():
    rows=read(R/'rows.json');outputs={};eligible=[];strict=[];allm=[]
    for k in MODELS:
        d=R/k;gr=read(R/(k+'.json'))['groups'];doc=read(R/(k+'.json'))
        f=np.load(d/'output.npz');kl=f['kl'].astype(float);z=np.load(d/'natural.npy',mmap_mode='r')
        w=read(R/(k+'_effects.json'));out={};outputs[k]=out
        eligible.append(np.array([v['qualified']for v in w['words'][:48]]))
        x=f['logits'].astype(float);m=[];other=np.load(d/'base.npz')['logits'][0]
        for i in range(C,C+384):
            a,b=[doc['words'].index(v) for v in rows[i]['candidates'][::1-2*rows[i]['target']]]
            m.append(np.r_[x[:,i,a]-x[:,i,b],other[i+np.arange(4)*512,a]-other[i+np.arange(4)*512,b]])
        m=np.stack(m).reshape(48,2,2,2,-1)
        ok=(m>0).all(3)
        strict.append(ok[:,:,:,0]&~ok[:,:,:,-4:].any(-1))
        allm.append(m)
        y=m.mean(3)
        a=y[:,:,:,0]-y[:,:,:,-4:-2].mean(-1)
        v=y[:,:,:,0]-y[:,:,:,3]
        out['orderTrueMinusFoil']=ci((a[:,:,1]-a[:,:,0]).mean(1))
        out['orderRouteLoss']=ci((v[:,:,1]-v[:,:,0]).mean(1))
        for i,q in enumerate(tasks[:4]):
            ix=np.arange(i,C,4)
            signed=kl[7,ix]-kl[12,ix]
            r=dict(worse=int((signed<0).sum()),negativeClasses=int((signed.reshape(32,4).mean(1)<0).sum()),
                   median=float(np.median(signed)),singleKL=kl[[7,10,11,12],:][:,ix].mean(1).tolist(),
                   maxDamage=rows[ix[np.argmin(signed)]]['w'])
            for which in ['S','U']:
                ids=gr[which][i]
                a,b=z[ix][:,ids].astype(float),z[N+ix][:,ids].astype(float)
                r[which]=dict(rmsRatio=float(np.linalg.norm(b)/np.linalg.norm(a)),cos=float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)),
                  medianAbsChange=np.median(abs(a-b),axis=0).tolist(),ids=ids)
            out[q]=r
    joint=np.logical_and.reduce(eligible);m=np.array(allm)
    ids=[int(C+8*i+2*j)for i,j in zip(*np.where(joint))]
    data=dict(models=outputs,qualified=ids,distinct=len(set(rows[i]['w']for i in ids)),stable=int(joint.all(-1).sum()),
            strict=int(np.logical_and.reduce(strict).sum()),
            means=m.reshape(3,48,4,2,-1)[:,joint].mean((1,2)).tolist())
    write(R/'posthoc.json',data)
    print(ids,data['distinct'],data['stable'],data['strict'])
    for k,v in outputs.items():print(k,v['orderTrueMinusFoil'],v['orderRouteLoss'])
    print(outputs['glm']['texture'])
if __name__=='__main__':analyze()
