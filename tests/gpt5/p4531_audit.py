"""Independent numerical checks using reciprocal gain constraints and support traces."""
import p4524_base
from p4531_anatomy import *
from p4531_protection import P31
from p4531_bounds import B31
from p4531_competition import CHOICE31
def audit31():
    print(parent.now(),'validate',flush=True)
    q=prior31()
    roots=[M31,N31,S31,H31,G31,A31,P31,B31]
    stages={d.name:check31(d)for d in roots}
    for d in roots:
        plan=read(d/'offline_plan.json')
        need(plan['snapshot']==q['snapshot']and plan['design']==q['design']and all(stages[k]==h for k,h in plan['inputs'].items()),'parents')
    old=raw31();need(old==book(N31)['receipt'],'recovery')
    m=sites31();t=readcsv16(M31);owners=m['owner'];supported=m['train']
    need(len({z['code']for z in t})==1931 and len(set(z['family']for z in t))==89,'roster')
    need(not {v['family']for v,g in zip(t,supported)if g}&{v['family']for v,g in zip(t,supported)if not g},'families')
    ix=offsets31(docs31())
    sel=np.r_[0,122:126,4917,6929,6932,7176:7184,8207]
    Y=panel28(H31);C=panel28(G31)
    select=np.r_[6932:7588];dev=select[supported[m['ids'][select]]]
    use=np.r_[select,sel]
    delta=[]
    for k in ('span12','span20','twoHeads','z33'):
        if k.startswith('span'):
            Z=arr31(k)
            X=np.stack([B17(Z[ix[j]:ix[j+1]]).mean(0,dtype=float)for j in use])
        elif k=='twoHeads':
            X=np.concatenate([B17(arr31(f'b{l}_head')[use,128*a:128*(a+1)])for l,a in [(28,6),(30,5)]],axis=1).astype(float)
        else:X=B17(arr31('b33_z')[use]).astype(float)
        X/=np.linalg.norm(X,axis=1,keepdims=True)
        X-=X[dev-6932].mean(0);X/=np.linalg.norm(X,axis=1,keepdims=True)
        sim=(X[:656]@X[656:].T).reshape(164,2,2,len(sel)).max(2)
        delta.append(float(abs(sim-Y[k][:,:,sel]).max()))
    need(max(delta)<1.e-6,'similarities')
    A=panel28(A31)
    closure=max(float(abs(A['z'+s]-A['gate'+s]-A['up'+s]-A['cross'+s]-A['rem'+s]).max())for s in ('20','33'))
    need(closure<1.e-8,'interaction')
    print(parent.now(),'terms',closure,flush=True)
    s=panel28(S31);w=C['condition_coeff'];predict=np.full((164,8208),w[0],float)
    for j,k in enumerate(CHOICE31['condition']):
        a,b0=Y[k].transpose(1,0,2)
        values=(a,b0,np.maximum(a,b0),a*b0)
        for u,x in enumerate(values):predict+=w[4*j+1+u]*x.astype(float)
    need(abs(predict-C['condition']).max()<1.e-8,'condition')
    rows=readcsv16(B31);check=readcsv16(G31)
    count=0;groups={}
    for method in ['condition','one','spelling','hybrid','noProduct']:
        values=C[method]
        for pool,(ids,cols) in sides31(m).items():
            V=np.exp(values[np.ix_(ids,cols)])
            other=(np.ones((len(ids),len(ids)))-np.eye(len(ids)))@V
            prob=V/(1+V+other)
            detail=[r for r in rows if r['pool']==pool and r['method']==method]
            actual=[r for r in check if r['pool']==pool and r['method']==method and r['op']=='compete']
            need(len(detail)==len(actual)==len(ids),'count')
            flags=[]
            for h,i in enumerate(ids):
                d=detail[h];a=actual[h];p=owners[cols]==i;n=~p
                need(d['code']==a['code']==t[i]['code'],'row')
                need(max(abs(float(a['on'])-prob[h,p].min()),abs(float(a['off'])-prob[h,n].max()))<1.e-9,'score')
                L=V[h,p];R=V[h,n];Yp=other[h,p];Yn=other[h,n]
                # Reciprocal gains t=1/alpha and z=lambda/alpha.
                # Need max(0,9*R-z*Yn) <= t <= min(L-z*Yp) and t>0.
                dif=Yn[None,:]-Yp[:,None];off=9*R[None,:]-L[:,None]
                ratio=np.divide(off,dif,out=np.zeros_like(off),where=dif!=0)
                z=max(0.,float(ratio[dif>0].max(initial=0.)))
                ok=z<=ratio[dif<0].min(initial=np.inf) and z<(L/Yp).min() and not ((dif==0)&(off>0)).any()
                need(bool(ok)==(d['bothPossible']=='True'),'reciprocal')
                lb=max(0.,float(((9*R-1)/Yn).max()));upper=float(((L-1)/Yp).min())
                need((lb<=upper)==(d['lambdaPossible']=='True'),'fixed bound')
                bad=any(np.any((R>x*np.exp(1e-7))&(Yn<y*np.exp(-1e-7)))for x,y in zip(L,Yp))
                need(bad==(d['dominated']=='True'),'partial order')
                if method=='condition'and m['group'][i]==1:
                    flags.append([L.min()<1,lb<=upper,bad,int(cols[np.flatnonzero(p)[L.argmin()]])<484 and L.min()<1])
                count+=1
            if method=='condition':groups[pool]=[len(flags)]+np.sum(flags,axis=0).tolist()
    need(count==1640,'number')
    data=dict(phase=4531,receipt=None,parent=HASH31,scope=MODE15,stages=stages,snapshot=q['snapshot']['model_snapshot'],failedCapture=old,
        code={f.name:file_sha(f)for f in sorted(HERE.glob('p4531_*.py'))},
        checks=dict(columns=len(sel),similarityError=max(delta),directRoundingClosure=closure,bands=count,
        focus110=groups,fields=['subjects','weak','recoverableByCompetition','dominated','weakestHistorical']),
        limit='Rechecks on same host, not a blind validation. One failed capture index retained. Use recovered stage and read-only arr31. No editing or center registration.')
    path=R31/'audit.json';emit28(path,data)
    print(parent.now(),file_sha(path),data['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit31()
