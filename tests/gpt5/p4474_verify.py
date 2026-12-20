"""Independent local recomputation. Do not aggregate repeated prompts as new evidence."""
import p4473_verify as v
import p4474_rescue as r
from p4474_rescue import (f,m,np,BASE,late,unit,bias,k,LS,read,save,need,src,execute,file_sha,lines,HERE,b,ci,
    natural,make,threadpool_limits,delta,floats,check_write,parent,HUES)
def alignment(q,ids):
    z=lines(m.D)
    y=v.bits(natural(q['cases'],33)[:,3]).astype(float)
    L=y[::4]-y[2::4];R=y[1::4]-y[3::4]
    denom=np.linalg.norm(L,axis=1)*np.linalg.norm(R,axis=1)
    target=np.einsum('ij,ij->i',L,R)/denom
    need(np.allclose(target,[a['total'] for a in z],atol=1e-10,rtol=0),'cos')
    expected={}
    for l in LS:
        for j in 'AM':
            key=str(l)+j
            with np.load(m.D/(key+'.npz')) as t:
                p=v.bits(t['y'][ids]).astype(float)
                s=((p[::4]-p[2::4])*R+(p[1::4]-p[3::4])*L).sum(1)/(2*denom)
                need(np.allclose(s,[a[key] for a in z],atol=1e-10,rtol=0),'contrib')
                expected[key]=s
    return dict(positive=int((target>0).sum()),branches=len(expected))
def checkfits(q,ids):
    rows=q['cases'];iy=np.array([r['gold'] for r in rows])
    raw=np.load(unit.D/'scores.npy')
    gap=np.array([x[0,y]-np.delete(x[0,:11],y).max() for x,y in zip(raw.astype(float),iy)])
    M=raw[:,0,:11].astype(float);M-=M.mean(1,keepdims=True)
    yy=np.column_stack((M,gap,v.bits(np.load(unit.D/'units.npy'))[:,0,-1,0],v.decisions(raw,q)[:,2]!=iy))
    y=yy.reshape(40,4,14)[:,:2]-yy.reshape(40,4,14)[:,2:]
    need(np.max(abs(y-f.truth(q)))<1e-10,'targets')
    folds=read(f.D/'folds.json');ix=np.load(f.D/'index.npz')
    families=[{r['family'] for r in rows[i:i+4]} for i in range(0,160,4)]
    forecasts=np.load(f.D/'forecasts.npz')
    report=read(f.D/'conclusion.json')
    for split,g in enumerate(families):
        need([i for i,h in enumerate(families) if not g&h]==folds[split],'families')
    for j,budget in [('A',8),('M',1024)]:
        x,c,e=f.native(j,ids)
        for i,fit in enumerate(folds):
            for key,mat in [(j,c),(j+'Energy',e)]:
                ids0=ix[key][i];scores=mat[fit].astype(float).sum(0)
                need(len(np.unique(ids0))==budget and np.min(scores[ids0])>=np.partition(scores,-budget)[-budget],'rank')
                for t in range(2):
                    a=x[fit,1-t][:,ids0].reshape(len(fit),-1).astype(float)
                    z=x[i,t,ids0].flatten().astype(float)
                    K=a@a.T
                    P=np.linalg.lstsq(K+np.eye(len(fit))*.25*np.trace(K)/len(fit),a@z,rcond=None)[0]
                    need(np.max(abs(P@y[fit,1-t]-forecasts[key][i,t]))<1e-7,'fit')
        del x,c,e
    for key,g in forecasts.items():
        for t,h in zip(['hue','gap','u9998','damage'],[slice(11),11,12,13]):
            R=1-np.linalg.norm(g[:,:,h]-y[:,:,h])**2/np.linalg.norm(y[:,:,h])**2
            need(abs(R-report[t][key])<1e-10,'recovery')
    return dict(folds=len(folds),fits=320,methods=len(forecasts.files))
def checkrescue(q):
    pred,gap=v.scorecheck(r,q)
    y=np.array([u['gold'] for u in q['cases']])
    raw=np.load(r.D/'scores.npy')[:,:,:11].astype(float)
    x=raw-raw[:,:1]
    x-=x.mean(2,keepdims=True)
    rep=read(r.D/'conclusion.json');names=r.ARMS
    need(np.array_equal(pred[:,0],y),'base')
    for a,result in zip(names,rep['arms'],strict=True):
        j=names.index(a)
        need(result['changes']==int(sum(pred[:,j]!=y)) and
             abs(np.linalg.norm(x[:,j])/np.sqrt(len(y))-result['rms'])<1e-10,'effect')
    for tag in ['AM','M','A','energy','random']:
        for measure,d in [('hue',x),('gap',gap),('hs33',v.bits(np.load(r.D/'last33.npy'))),('z',v.bits(np.load(r.D/'units.npy')))]:
            w=d.astype(float)-d[:,0:1].astype(float)
            n=np.linalg.norm(w[:,names.index(tag+'_mid')])
            if not n:continue
            R=1-(np.linalg.norm(w[:,names.index(tag+'_alias')])/n)**2
            need(abs(R-rep[measure][tag]['R'])<1e-8,'alias score')
    a=np.load(r.D/'dose.npz')
    for tag in ['A','M','AM','energy','random']:
        sub=[u for u in a.files if (u.split('_')[0][-1]==tag and u.split('_')[-1]=='AM' if tag in ('A','M') else u.split('_')[-1]==tag)]
        amp=[np.sqrt(sum(np.dot(a[u][:,i].astype(float),a[u][:,i].astype(float)) for u in sub)/len(y)) for i in range(3)]
        need(np.allclose(amp,rep['dose'][tag]['rms'],rtol=0,atol=1e-8),'dose')
    return dict(n=int(pred.size),equal=bool(rep['dose']['AM']['ok']))
@threadpool_limits.wrap(limits=3)
def verify():
    check_write(BASE,2**20)
    _,q,s=r.design()
    entries={mod.ROOT.name:v.stage(mod) for mod in [m,f,r]}
    report=dict(prior=m.REF,local_only=True,stages=entries,code=file_sha(HERE/'p4474_verify.py'),
                alignment=alignment(q,s['ids']),forecast=checkfits(q,s['ids']),interventions=checkrescue(q),
                bytes=sum(e['bytes'] for e in entries.values()))
    dest=BASE/'verification.json'
    if not dest.exists():save(dest,report)
    need(read(dest)==report,'read-back')
    print(report['bytes'],file_sha(dest))
if __name__=='__main__':verify()
