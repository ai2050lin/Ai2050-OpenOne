"""Independent numerical checks on the same host. No new inference or archive."""
import p4524_base
from p4530_units import *
from p4530_late import L30
from p4530_envelope import J30,T30,scores30

from p4530_ordering import K30,GROUPS30

def columns30(q,U):
    from safetensors import safe_open
    root=grid.parent.MDL;index=read(root/'model.safetensors.index.json')['weight_map']
    W=panel28(S29)['answer34_W'];largest=0.;columns=0
    for l in range(27,34):
        p=np.load(D30/f'b{l}.npz')
        for tag,suffix in [('O','self_attn.o_proj'),('D','mlp.down_proj')]:
            key=f'model.layers.{l}.{suffix}.weight'
            ids=U['unit_development_ids' if tag=='D' else 'head_development_ids']
            k=17408 if tag=='D' else 40
            pick=ids[ids//k==l-27]%k
            if tag=='O':pick=(pick[:,None]*128+np.arange(128)).ravel()
            pick=np.unique(np.r_[0,pick,p[tag].shape[1]-1]).tolist()
            name=index[key]
            need(name in q['snapshot']['hashes'],'snapshot')
            with safe_open(root/name,framework='pt',device='cpu') as h:
                col=h.get_tensor(key)[:,pick].double().numpy()
            largest=max(largest,float(abs(W@col-p[tag][:,pick]).max()));columns+=len(pick)
    need(largest<1.e-4,'column projection')
    return columns,largest
def audit30():
    print(parent.now(),'validate',flush=True)
    q=prior30()
    roots=[M30,F30,C30,A30,U30,X30,L30,T30,J30,K30]
    stages={r.name:check30(r)for r in roots}
    for r in roots:
        p=read(r/'offline_plan.json')
        need(p['snapshot']==q['snapshot'] and p['design']==q['design'] and all(stages[k]==v for k,v in p['inputs'].items()),'lineage')
    M=panel28(M30);O=panel28(O29);S=panel28(S29);A=panel28(A30)['parts']
    F=panel28(F30);U=panel28(U30);E=panel28(X30);T=panel28(T30)
    need(book(C30)==review30(q,M),'anchors')
    nativeError=max(float(abs(A[:,:,h,:,3].sum(1)-U[tag+'_total']).max())for h,tag in enumerate(['head','unit']))
    for flip in (0,1):
        s,i,j=indices30(M,flip)
        a=F['y'][:,s,M['used'][i]]-F['y'][:,s,M['used'][j]]
        nativeError=max(nativeError,float(abs(np.diff(a,axis=0)-A[flip,:,:,:,0].sum(1)).max()))
    need(nativeError<1.e-8,'links')
    for pool,subset in enumerate(masks30(M).values()):
        w=F['witness'][-1,pool];idx=M['selector'][subset];good=M['dominated'][subset]
        need(np.array_equal(w[idx[good],:2],np.stack((M['p'],M['q']),1)[subset][good]),'witness')
    count,err=columns30(q,U)
    print(parent.now(),'columns',count,err,flush=True)
    r,m,owner,V=scores30(q,lambda *a:None)
    need(len(owner)==8208 and np.array_equal(owner[:6932],O['owner']),'input order')
    J=panel28(J30);K=panel28(K30)
    need(np.array_equal(owner,J['owner']),'lp order')
    hits=[];flag=np.zeros((2,3),int);peak=0.
    for i in range(164):
        P=owner==i;N=~P;subset=P[:6932]
        D=np.stack([f[i]for f in V]+[V[0][i]*V[1][i],np.ones(len(P))],1)
        Q=D[:6932,:13]
        for h,(key,eligible)in enumerate([('all',~subset),('near',M['same'][i]&M['gen'][i]&~subset)]):
            if not eligible.any():continue
            a,b=Q[subset],Q[eligible]
            comp=np.ones((len(b),len(a)),bool)
            for j in range(13):
                comp&=b[:,j,None]>a[None,:,j]+1.e-7
                if not j:continue
                z=comp.reshape(len(b)//2,2,len(a)//2,2)
                truth=[comp.any(),(z[:,0,:,0]&z[:,1,:,1]).any(),z.all((1,3)).any()]
                need(np.array_equal(T[key][j-1,i,:,2]>1.e-7,truth),'all-pairs')
            flag[h]+=truth
        hits.append(bool((D[P,0]*D[P,12]).min()>=.5 and abs(D[N,0]*D[N,12]).max()<=.1))
        for k,ids in GROUPS30.items():
            X=D[:,ids];d=len(ids);u=K[k+'_U'][i];w=K[k+'_W'][i]
            lo,hi,act,up=K[k+'_bounds'][i]
            gap=(X[P]@w).min()-(X[N]@w).max()
            need(abs(w).sum()<1+1.e-9 and u[P].min()>=0 and u[N].max()<=0 and
                 abs(u[P].sum()-1)<1.e-9 and abs(u[N].sum()+1)<1.e-9,'order witnesses')
            need(abs(max(gap,0)-lo)<1.e-8 and abs(abs(X.T@u).max()-hi)<1.e-8 and abs(hi-lo)<5.e-8,'order range')
            if d in (1,3):b=K[k+'_beta'][i];c=K[k+'_dual'][i]
            else:
                b=J['beta'+str(d)][i];c=J['dual'+str(d)][i]
                need(np.array_equal(J['range'+str(d)][i],[act,up]),'bound')
            Z=np.c_[np.ones(len(X)),X]
            a=Z@b
            need(abs(a[N]).max()<.100000001 and abs(a[P].min()-act)<1.e-8,'primal')
            need(c[P].min()>=0 and abs(c[P].sum()-1)<1.e-9,'dual')
            # Correct the residual with an explicit least-squares negative combination.
            residual=Z.T@c
            corr,_,rank,_=np.linalg.lstsq(Z[N].T,residual,rcond=None)
            need(rank==d+1 and abs(Z[N].T@corr-residual).max()<1.e-9,'correction')
            upper=.1*abs(c[N]-corr).sum()
            peak=max(peak,float(abs(upper-act)))
            need(abs(upper-act)<2e-6 and abs(upper-up)<2e-6 and (act>.5000001 or upper<.4999999),'dual agreement')
    need(np.array_equal(hits,S['product_pass']) and sum(hits)==3 and not (hits&m['six'][:164]).any(),'late readout')
    checks=dict(nativeMax=nativeError,columns=count,columnError=err,all13=flag.tolist(),LPpairs=164*len(GROUPS30),
          maxDualGap=peak,naturalPlusDelta=0,deltaPass=sum(hits),trainingAndEval=len(owner),
          oldInputs=6932,replayed=549)
    info=dict(phase=4530,scope=MODE15,receipt=None,parent=HASH30,stages=stages,snapshot=q['snapshot']['model_snapshot'],
      code={p.name:file_sha(p)for p in sorted(HERE.glob('p4530_*.py'))},checks=checks,
      limit='Same-host rechecks only. Exposed material. No new validation, no edits or center registration. Oracle fits are not operating rules.')
    path=R30/'audit.json';emit28(path,info)
    print(parent.now(),file_sha(path),checks,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit30()
