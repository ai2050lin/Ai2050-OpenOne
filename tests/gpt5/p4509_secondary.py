"""P4509 same-protocol alias test and local downstream forecasts from products. No weight change."""
from p4509_plan import *
from p4496_verify import eq,score0
import json
SEC=BASE9/'secondary'
LOC=SEC/'local'
def sets():
    a=np.load(D/'rank.npz');rank=a['order']
    return {**{k:rank[:j] for k,j in zip(['one','k16','k128','k1024'],[1,16,128,1024])},
      'norm':a['by_norm'][:128],'random':a['random'][:128],'all':rank}
def matrices(log):
    for l in range(28,34):
        a=np.load(D/f'step{l}.npy',mmap_mode='r')
        yield 'B'+str(l),predict.gram(f64(a[:,1,0]))
        log('residual'+str(l),l-27,6)
    yield 'X',predict.gram(f64(np.load(D/'x.npy')[:,0]))
    for f in ['gate','up','product']:
        a=np.load(D/(f+'.npy'),mmap_mode='r')[:,0]
        for k,idx in sets().items():
            if k in ('one','k16','k1024') and f!='product':continue
            yield f+'_'+k,predict.gram(f64(a[:,idx]))
        log(f,1,1)
def retrieval(q,log):
    old=lines(identity.D);ok=jt.rowsets(q);r={};rows=[]
    for name,K in matrices(log):
        C=identity.centered(q,K)
        for j,fr in enumerate(FRAMES):
            a=np.where(np.arange(680)%8<4)[0]+680*j
            b0=a^4
            Y=C[np.ix_(a,a)]
            contrast=Y+C[np.ix_(b0,b0)]-C[np.ix_(a,b0)]-C[np.ix_(b0,a)]
            for title,v in [('flower',Y),('difference',contrast)]:
                g=fr+'_'+title
                matched=[u for u in old if u['case'].startswith(g+'_')]
                def previous(k):
                    y=np.array([row[k] for row in matched])
                    return (np.where(abs(y)<=1e-9,0,np.sign(y))*.5+.5).reshape(85,4)
                base={k:previous(k) for k in ['spelling','embedding','E27']}
                acc,margin=identity.compare(v)
                z=identity.summary(q,acc,base,ok);z['margins']=margin.tolist()
                r.setdefault(g,{})[name]=z
                rows.append(dict(label=g,method=name,strict=z['strict'],stable=z['known'],correct=z['individual'],gain=z['gain']['E27'][0],passed=z['qualified']))
    return r,rows
def native_predictions(q,log):
    L=np.load(D/'rank.npz')['projection'].astype(float)
    Z=f64(np.load(D/'product.npy'))
    delta=Z[:,1]-Z[:,0]
    f=np.tile(fam(q).repeat(8),2)
    outputs={};estimates={};fits={}
    raw=dict(data07(D))['native']['ten']
    for step,(k,idx) in enumerate(sets().items()):
        base=delta[:,idx]@L[:,idx].T
        for a,tag in enumerate(['copy','restore']):
            target=(raw[:,14+a]-raw[:,a])*(1-2*a)
            guess=np.empty_like(base);betas={}
            for h in np.unique(f):
                train=(np.arange(N)<680)&(f!=h)
                x=base[train]
                beta=float(np.sum(x*target[train])/max(1e-14,np.sum(x*x)))
                guess[f==h]=base[f==h]*beta;betas[str(h)]=beta
            estimates[k+'_'+tag]=guess
            fits[k+'_'+tag]=betas
        log('lens '+k,step+1,len(sets()))
    for mode,views in data07(D):
        y=views['ten']
        for frame,x in views07(y):
            j=FRAMES.index(frame.split('_')[0]);kind=frame.split('_')[1]
            for a,way in enumerate(['copy','restore']):
                target=(x[14+a]-x[a])*(1-2*a)
                z={k:segment(estimates[k+'_'+way],j,kind) for k in sets()}
                name='_'.join([mode,frame,way])
                for k,v in z.items():
                    r=stats99(q,target,v,z['norm'])
                    eq(r['R'][0],score0(target,v))
                    r['gainRandom']=stats99(q,target,v,z['random'])['gain']
                    r['qualified']=bool(r['R'][0]>.1 and all(t[0]>=.05 and t[1]>0 for t in [r['gain'],r['gainRandom']]))
                    outputs.setdefault(name,{})[k]=r
    return outputs,fits,estimates
def transitions(q):
    y=np.load(D/'scores.npz')
    arrays=[y[k][:,:,:11].argmax(2) for k in ['native','tail32']]
    u,v=arrays;i=np.arange(N)
    gold=np.array([r['gold'] if r['gold'] is not None else -1 for r in testrows(q)])
    stable=jt.rowsets(q)[i%680//8]&(i%8<4)
    need(stable.sum()==168,'stable')
    def mask(c,d):return (u[:,c]==v[:,c])&(u[:,d]==v[:,d])&(u[:,c]!=u[:,d])
    changed=mask(0,1);rest=mask(0,14)&mask(1,15)
    bothrest=rest&(u[:,0]==u[:,15])&(u[:,1]==u[:,14])
    flags={};report={}
    for k,a in [('D',6),('E',7),('D28',8),('D30',9),('X',3),('M',2)]:
        flags[k]=changed&np.logical_and.reduce([t[:,a]==t[:,1] for t in arrays])
    for k,a in [('rest',14),('one',16),('k16',18),('k128',20),('k1024',22),('norm',24),('random',26),('roll128',28),('roll1',30)]:
        flags[k]=changed&np.logical_and.reduce([(t[:,a]==t[:,1])&(t[:,a+1]==t[:,0]) for t in arrays])
    need(np.array_equal(flags['rest'],changed&bothrest),'rest labels')
    for name,m in [('all',i>=0),('nonwhiteChange',(u[:,0]!=9)&(u[:,1]!=9)),('nonwhiteRefFlower',(gold>=0)&(gold!=9)&(i%8<4)),('stableFlower',stable)]:
        extra={}
        for k,a in [('D',6),('E',7),('k128',20),('norm',24),('random',26)]:
            extra[k]=int((m&(u[:,0]==u[:,1])&(u[:,a]!=u[:,0])).sum())
        report[name]=dict(n=int(m.sum()),changes=int((changed&m).sum()),hit={k:int((f&m).sum()) for k,f in flags.items()},extraNative=extra)
    rows=[dict(case=r['case_id'],noun=r['noun'],stable=bool(stable[j]),changed=bool(changed[j]),**{k:bool(x[j]) for k,x in flags.items()}) for j,r in enumerate(testrows(q))]
    return report,rows
def inputs():
    bind();quota(BASE9)
    ix=read(D/'index.json')
    need(ix['state']=='completed' and ix['plan']==digest(plan9()[0]) and ix['files']==src.inventory(D),'probe')
    for m in STAGES:check07(m,read(OUT/'complete.json')['stages'][m.ROOT.name])
    need(read(BASE9/'secondary.json')==rule(),'protocol')
    return plan9()[1]
@threadpool_limits.wrap(limits=3)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['local','verify'])
    first=p.parse_args().action=='local';q=inputs()
    plan=dict(code=file_sha(Path(__file__)),input=file_sha(D/'index.json'),protocol=digest(rule()),scope=SCOPE9,receipt=None)
    if first:
        SEC.mkdir(exist_ok=True);b.host.freeze(SEC/'offline_plan.json',plan);LOC.mkdir()
    need(plan==read(SEC/'offline_plan.json'),'plan')
    start=parent.now();log=cpu_log(LOC) if first else lambda *args:None
    A,rows=retrieval(q,log);fore,betas,est=native_predictions(q,log)
    top,tab=transitions(q)
    b.host.write(LOC,dict(aliases=A,lens=fore,betas=betas,top=top),tab,rows,first=first)
    if first:
        np.savez(LOC/'predictions.npz',**est)
        save(LOC/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(LOC)))
    with np.load(LOC/'predictions.npz') as npz:
        for k,y in est.items():need(np.array_equal(y,npz[k]),'drift')
    ix=read(LOC/'index.json');need(ix['plan']==digest(plan) and ix['files']==src.inventory(LOC),'index')
    print(parent.now(),file_sha(LOC/'index.json'),flush=True)
if __name__=='__main__':main()
