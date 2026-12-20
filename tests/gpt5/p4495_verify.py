"""P4495. Same-node artifact hashes, score replay and independent reductions on raw saved contrasts."""
from p4495_base import *
import p4495_trace as failed,p4495_stream as st,p4495_clamp as failedcl,p4495_paths as cl
import p4495_factor as fc,p4495_dose as dose
import p4473_verify as audit,p4494_verify as av
def eq(a,b0):
    need(np.allclose(a,b0,atol=1e-7,rtol=2e-6),'number '+str((a,b0)))
def contrast(v):
    u=v[0::8]+v[6::8]-v[2::8]-v[4::8]
    w=v[1::8]+v[7::8]-v[3::8]-v[5::8]
    return np.hstack([u,w])
def transform(a):
    z=np.concatenate([a[...,:9],a[...,10:11]],-1).astype(float)
    return z-z.sum(-1,keepdims=True)*.1
def project(a):
    j=np.load(rev.D/'full.npy')[DEV:].astype(float)
    return transform((j@a[...,None])[...,0])
def score0(a,b0):
    return 1-((a-b0)**2).sum()/(a*a).sum()
def expand(x,mod,key,l,shift):
    if mod==upstream:
        y=x[:,mod.ARMS.index(key+str(l))-shift]
        return y-x[:,1] if shift==0 else y
    i=mod.ARMS.index(key+str(l)+'+')-shift
    return (x[:,i]-x[:,i-1])*.5
def evalsets():
    for i,fr in enumerate(FRAMES):
        for name,fn in [('single',lambda a:a),('interaction',contrast)]:
            yield fr,name,lambda a:fn(a[680*i:680*(i+1)])
def checkstream():
    rep=read(st.D/'conclusion.json')
    inputs=np.load(st.D/'trace.npy').astype(float)
    e=np.load(st.D/'energy.npy')
    need(e.shape==(25,680,len(st.ARMS)) and (e>=0).all() and (e[:15,:,1]==0).all(),'inactive')
    errors=np.array(read(st.D/'source.json')['errors'])
    need(np.array_equal(errors[:,0],np.arange(6,30)) and max(errors[:,1])<.001 and max(errors[:,2])<.02,'jacobian')
    checks=0
    for tag,mod,seq in route.readouts():
        raw=-np.concatenate([np.load(mod.D/f'd{l}.npy') for l in [28,30]],axis=2).swapaxes(0,1).astype(float)
        for l in [5,20]:
            k=tag+str(l);p=inputs[:,st.ARMS.index(k)]
            d=expand(raw,mod,'norm' if tag=='large' else 'direct',l,3)
            for mode,v0 in [('V',None)]+seq:
                v=expand(raw,mod,'live',l,3) if mode=='V' else expand(transform(v0),mod,'live',l,0)
                a,c=(p,d) if mode=='V' else (project(p),project(d))
                for fr,name,fn in evalsets():
                    rr=rep[k][mode][fr][name]
                    eq(score0(fn(v),fn(a)),rr['R'][0]);eq(score0(fn(v),fn(c)),rr['simple'][0])
                    checks+=2
    return checks
def checkclamp():
    rep=read(cl.D/'conclusion.json')
    inputs=np.load(st.D/'trace.npy').astype(float)
    e=np.load(cl.D/'energy.npy')
    need(e.shape==(25,len(cl.BR),680) and np.isfinite(e).all(),'curve')
    eq(e[:8,cl.BR.index('stop13')],e[:8,0]);eq(e[:15,cl.BR.index('stop20')],e[:15,0])
    v=np.concatenate([np.load(cl.D/f'd{l}.npy') for l in [28,30]],axis=-1).astype(float)
    z=transform(np.load(cl.D/'scores.npy'))
    checks=0
    for mode,x in [('V',v),('native',z[:,2:]-z[:,1:2])]:
        for key in list(cl.CUT)[1:]:
            y=x[:,0];g=x[:,cl.BR.index(key)]
            if key in st.VARS:
                t=inputs[:,st.ARMS.index(key)]-inputs[:,0]
                p=t if mode=='V' else project(t)
            for fr,name,fn in evalsets():
                a=fn(y);b0=fn(g);rr=rep[mode][fr][name][key]
                eq(score0(a,b0),rr['R'][0])
                eq(np.sum(a*b0)/np.sum(a*a),rr['projection'][0]);eq(np.sum(b0*b0)/np.sum(a*a),rr['energy'][0])
                checks+=3
                if key in st.VARS:
                    eq(score0(b0-a,fn(p)),rr['forecast']['R'][0])
                    checks+=1
    return checks
def checkfactor():
    report=read(fc.D/'conclusion.json');n=0
    v=np.concatenate([np.load(cl.D/f'd{l}.npy') for l in [28,30]],-1).astype(float)
    w=transform(np.load(cl.D/'scores.npy'));x=w[:,2:]-w[:,1:2]
    with np.load(fc.D/'predict.npz') as store:
        for k,ids in zip(['att_mlp','gate_up','weight_value','at13','at20'],
                         [(5,6,8),(4,3,5),(2,1,6),(9,11,8),(10,12,8)]):
            u,b0,c=ids
            def d(a):return (a[:,0]+a[:,c])-(a[:,u]+a[:,b0])
            iv=d(v);ix=d(x);p=project(iv)
            eq(store[k][:,0],ix);eq(store[k][:,1],p)
            for fr,name,fn in evalsets():
                f=report[k][fr][name]
                eq(score0(fn(ix),fn(p)),f['conditional']['R'][0])
                for left,q0,key in [(iv,v,'V'),(ix,x,'native')]:
                    a=fn(left);b1=fn(q0[:,0])
                    eq((a*a).sum()/(b1*b1).sum(),f[key]['relative'][0])
                    eq((a*b1).sum()/(b1*b1).sum(),f[key]['projection'][0])
                n+=5
    return n
def checkdose():
    rep=read(dose.D/'conclusion.json')
    d=np.load(cl.D/'doses.npy').astype(float).reshape(-1,8,2).sum(0)[[1,2,3,4,5,6,0,7]]
    eq(np.sqrt(d[:,0]/d[:,1]),rep['rms'])
    p=np.load(st.D/'trace.npy')[:,0].astype(float)
    q=project(p);num=0
    order=[13,14,15,16,17,18,0,19]
    v=np.concatenate([np.load(cl.D/f'd{l}.npy')[:,order] for l in (28,30)],-1)
    h=np.concatenate([np.load(cc.D/f'H{l}.npy') for l in (28,30)],-1)[:,None]
    import torch
    applied=torch.from_numpy(h+v).bfloat16().float().numpy()-h
    seq=dict(V=v.astype(float),applied=applied.astype(float))
    with np.load(cl.D/'precision.npz') as a:
        for k in ['native','score32','tail32']:
            z=transform(a[k] if k!='native' else np.load(cl.D/'scores.npy'))
            seq[k]=z[:,2:][:,order]-z[:,1:2]
    cases=np.array([1281,1283,1285,1287])
    data0=np.load(cl.D/'scores.npy')
    _,grid,_=dose.design()
    for j,amount in enumerate([.125,.25,.5,1.]):
        card=rep['example'][str(amount)]
        for kind,arr in [('prediction',amount*q)]+[(name,seq[name][:,2*j]) for name in ['native','score32','tail32']]:
            row=arr[cases,4]
            eq(row,card[kind][:4]);eq(row@[1,-1,-1,1],card[kind][4])
        for key,k in [('before',1),('after',2+order[2*j])]:
            need(card[key]==[grid['design']['colors'][int(data0[i,k,:11].argmax())] for i in cases],'case scores')
    for m,a in seq.items():
        r=p if a.shape[-1]==256 else q
        for i,level in enumerate([.125,.25,.5,1.]):
            lo=a[:,i*2];hi=a[:,i*2+1]
            for method,y in [('minus',lo),('plus',-hi),('odd',(lo-hi)*.5)]:
                for fr,name,fn in evalsets():
                    w=rep[m][method][str(level)][fr][name]
                    eq(score0(fn(y),level*fn(r)),w['R'][0]);num+=1
                    if level==.25:
                        eq(w['dose_gain'][0],w['R'][0]-rep[m][method]['1.0'][fr][name]['R'][0])
                        if m=='tail32':eq(w['precision_gain'][0],w['R'][0]-rep['native'][method]['0.25'][fr][name]['R'][0])
    return num
def restore(mod):
    result=audit.stage(mod)
    _,q,s=mod.design()
    need(s==read(mod.D/'selection.json'),'settings')
    rep,tab,summary=mod.score(q,s,False)
    need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay')
    src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
    allfiles=[x for x in mod.ROOT.rglob('*') if x.is_file()]
    need(sum(x.stat().st_size for x in allfiles)<72*2**20,'budget')
    info=read(mod.D/'runtime.json')
    need(info['receipt']==result['receipt'] and info['plan']==file_sha(mod.ROOT/'plan.json'),'identity')
    return result
def main():
    disk(BASE);st.prior()
    stages=dict(trace=av.bad(failed,st.BAD,'resources or duration'))
    stages['clamp']=av.bad(failedcl,cl.BAD,'UnboundLocalError')
    for mod in [st,cl,fc,dose]:
        if mod in (fc,dose):
            item=audit.stage(mod)
            _,q,s=mod.design()
            need(s==read(mod.D/'selection.json'),'CPU selection')
            rep,tab,summary=mod.score(q,s,False)
            need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'CPU replay')
            src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
            stages[mod.ROOT.name]=item
        else:stages[mod.ROOT.name]=restore(mod)
    need(stages['stream']['end']<=stages['clamp']['start'] and stages['clamp']['end']<=stages['paths']['start'],'retry')
    need(stages['stream']['index']==cl.PAR and stages['trace']['end']<=stages['stream']['start']
         and stages['stream']['end']<=stages['paths']['start'],'time')
    need(stages['paths']['index']==fc.PAR and stages['paths']['end']<=stages['factor']['start'],'parent')
    need(cl.PAR==stages['stream']['index'] and dose.PAR==stages['paths']['index'] and stages['paths']['end']<=stages['dose']['start'],'serial')
    with threadpool_limits(limits=2):
        counts=dict(stream=checkstream(),paths=checkclamp(),factor=checkfactor(),dose=checkdose())
    out=dict(stages=stages,counts=counts,previous=REF95,script=file_sha(HERE/'p4495_verify.py'),
         bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload',
         failed_steps=dict(trace='VRAM safeguard, use stream',clamp='name collision, use paths'))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
