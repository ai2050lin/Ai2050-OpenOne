"""Layer profiles for the frozen natural alignment criteria."""
from p4510_scores import *
from p4510_trace import *
PR=BASE10/'profile'
def evaluate_t(q,log):
    ix=verifyt(protocol10()[0]);f=fam(q);ok=jt.rowsets(q)
    fmat=(f[:,None]!=f[None,:]).astype(float)
    fmat/=fmat.sum(1,keepdims=True)
    out={};cases=[];rows=[]
    def measure(l,site,values):
        x=f64(values).astype(float).reshape(2,85,2,2,2,-1)
        for p,organ in enumerate(['flower','fruit']):
            z=x[:,:,p].copy()
            diff=z[:,:,0]-z[:,:,1]
            energy=(diff*diff).sum((0,2,3))
            frame=(diff*diff[::-1]).sum((0,2,3))
            name=(diff*diff[:,:,::-1]).sum((0,2,3))
            key=f'{site}_{l}_{organ}'
            r=out[key]=dict(defined=bool(energy.sum()>0),energy=float(energy.sum()),frame=None,name=None,qualified=False)
            if energy.sum()>0:r.update(frame=ratio(frame,energy,f),name=ratio(name,energy,f))
            z/=np.linalg.norm(z,axis=-1,keepdims=True).clip(1e-12)
            # Group means within frame, part, register; no held-family examples.
            for j,title in enumerate(FRAMES):
                mu=(fmat@z[j].mean(1).reshape(85,-1)).reshape(85,2,-1)
                h=(z[j]-mu[:,None]).reshape(85,4,-1)
                h/=np.linalg.norm(h,axis=-1,keepdims=True).clip(1e-12)
                margin=(h*(h[:,np.arange(4)^1]-h[:,np.arange(4)^3])).sum(2)
                passed=(margin>1e-9).all(1)
                r[title]=dict(strict=int(passed.sum()),known=int(passed[ok].sum()))
                if organ=='flower' and site=='end' and l==27:
                    old=[v['E27'] for v in lines(identity.D) if v['case'].startswith(title+'_flower_')]
                    eq(margin.ravel(),old)
            r['qualified']=bool(r['defined'] and r['name'][0]>.30 and r['name'][1]>0 and
                all(r[a]['strict']>=43 and r[a]['known']>=11 for a in FRAMES))
            for i in range(85):
                cases.append(dict(case=key+'_'+str(i),family=f[i],stable=bool(ok[i]),energy=energy[i],frame=frame[i],name=name[i]))
            rows.append(dict(layer=l,site=site,organ=organ,defined=r['defined'],frame=r['frame'][0] if r['defined'] else '',
                name=r['name'][0] if r['defined'] else '',lower=r['name'][1] if r['defined'] else '',upper=r['name'][2] if r['defined'] else '',
                card=r['card']['strict'],profile=r['profile']['strict'],stableCard=r['card']['known'],stableProfile=r['profile']['known'],qualified=r['qualified']))
    for l in range(41):
        for site,v in load_trace(l).items():measure(l,site,v)
        if l%4==0:log('hs'+str(l),l+1,43)
    for j,l in enumerate([28,30]):
        measure(l,'head',np.load(probe.D/f'head{l}.npy')[:,0,:128])
        log('head'+str(l),42+j,43)
    return dict(trace=file_sha(DT/'index.json'),sites=out),cases,rows
if __name__=='__main__':run_stage(PR,evaluate_t)
