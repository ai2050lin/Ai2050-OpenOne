"""Independent reconstruction of early kernels, four cells, dose grid and sampled outcomes."""
from p4741_score import *
def verify(tag):
    d=R/tag;doc=read(R/(tag+'.json'));r=doc['rows']
    a=read(old40/(tag+'.json'));t=old40/tag
    assert not {w['name'].casefold()for w in r}&{w['name'].casefold()for w in a['rows']+doc['cal']}
    for j,x in enumerate(r):
        assert all(p==r[j^2]['ids'][k]for k,p in enumerate(x['ids'])if k not in x['N'])
    e=np.load(d/'early.npz');m=np.load(d/'map.npz');f=np.load(t/'rows_early.npz')
    Z=np.load(t/'rows_map.npz');z=Z['z'].astype(float)
    logits=read(t/'rows_arms.json');b=np.load(t/'scores.npz')['logits'].astype(float)
    x=b[logits.index('D')];s=(b[logits.index('plus')]-b[logits.index('minus')])/(2*float(Z['half']))
    y=np.concatenate([center(x),center(s),(z[2]-z[1])[:,None]],1).reshape(384,4,2,23).mean(axis=1)
    checks={'train':float(abs(y-e['train']).max())}
    for k in ['0','8','14']:
        X=f['hs'+k].astype(float).reshape(3,384,4,2,-1).mean(2);q=e['hs'+k].astype(float)
        dev=e['p'+k].reshape(640,2,23);error=0.
        for j in range(2):
            p=X[:,:,j];u=np.concatenate([p,q[:,j::2]],axis=1);u-=p.mean(1,keepdims=True)
            u/=np.maximum(1.e-12,np.linalg.norm(u,axis=2,keepdims=True))
            a1,b1,c1=u@u[:,:384].transpose(0,2,1)
            K=((1+a1)*(1+b1)+c1-1)*.25
            tgt=y[:,j];avg=tgt.mean(0)
            val=avg+K[384:]@np.linalg.solve(K[:384]+.5*np.eye(384),tgt-avg)
            error=max(error,float(abs(val-dev[:,j]).max()))
        checks['krr'+k]=error
    state=m['D'].astype(float);cal=state[:64].reshape(16,4,-1)
    checks['mean']=float(abs((cal[:,[1,0,3,2]]-cal).mean(0)-m['mD']).max())
    labels=read(d/'arms.json');sc=np.load(d/'scores.npz')
    l=dict(zip(labels,sc['logits'][:,128:].astype(float)))
    h=float(m['half']);S=center((l['D+']-l['D-'])/(2*h));T=S[np.arange(len(r))^1]-S
    q=center((l['shared+']-l['shared-'])/(2*h))-S
    mix=np.load(d/'suffix.npz')['kv'].astype(float)[:,0]
    q2=center(mix[1,1]-mix[1,2]-mix[0,1]+mix[0,2])/(2*h)
    M=read(R/(tag+'_metrics.json'))
    mat=np.stack([q[0::4],q2[0::4],q2[2::4],q[2::4]],1)
    mat2=np.stack([q[1::4],q2[1::4],q2[3::4],q[3::4]],1)
    joint=np.concatenate([mat,mat2]).reshape(640,2,2,11)
    B=joint-joint.mean((1,2),keepdims=True);A=B.mean(2,keepdims=True);C=B.mean(1,keepdims=True)
    v=np.array([norm2(A)*2,norm2(C)*2,norm2(B-A-C)])/norm2(B)
    checks['quad']=float(abs(v-M['quad']['format']['share']).max())
    data=dict(checks=checks,continuous={},witness={})
    F=np.array([w['frame'] for w in r]);n=len(r);i=np.arange(n)
    for k in ['0','8','14']:
        p=e['p'+k];xx=p[:,:11];ss=p[:,11:22]
        data['continuous'][k]={}
        for name,a,b in [('early',xx,ss),('trueD',l['D'],ss),('local',l['D'],S)]:
            true=top(l['D']);w=top(a);hits=0;err=0;count=0;false=0;third=0
            for sign in (1,-1):
                grid=[sign*j for j in [1,2,4,8]]
                curves=np.stack([l['D+'if c==1 else 'D-'if c==-1 else str(c)]for c in grid],1)
                actual=top(curves)!=true[:,None]
                stage=np.where(actual.any(1),actual.argmax(1)+1,5)
                j=top(curves)[i,np.minimum(stage-1,3)]
                gap=a[i,w,None]-a;diff=sign*h*(b-b[i,w,None])
                cost=np.divide(gap,diff,out=np.full_like(diff,np.inf),where=diff>0)
                pred=np.searchsorted([1,2,4,8],cost.min(1))+1
                pe=(stage==pred)&(stage<5)&(true==w)
                hit=pe&(j==top(a+sign*h*np.array([1,2,4,8,8])[pred-1,None]*b))
                hits+=int(hit.sum());false+=int(((pred<5)&(stage==5)).sum())
                count+=int((stage<5).sum());err+=int(sq((stage-pred).astype(float)))
                third+=int((hit&(j==rank(l['D'])[:,2])).sum())
            key='hs'+k if name=='early' else ('trueD' if name=='trueD' else 'linear')
            y0=M['dose'][key]['all']
            if k=='14' or name=='early':
                assert (hits,false,count,third)==tuple(y0[k]for k in ('strict','false','events','thirdHit'))
                assert abs(err/(2*n)-y0['mse'])<1e-7
            data['continuous'][k][name]=[hits,false,count,third,err/(2*n)]
    for j in [0,1,2,3]:
        data['witness'][str(j)]=dict(row=r[j],slopes=dict(nat=S[j].tolist(),true=T[j].tolist(),own=q[j].tolist(),swapKV=q2[j].tolist(),swapX=q2[j^2].tolist(),both=q[j^2].tolist()),raw={key:l[key][j].tolist() for key in ['D','nat','D+','D-','shared+','shared-','2','4','8','-2','-4','-8','J','pred']})
    assert max(checks.values())<.01 and max(checks['krr'+k] for k in ('0','8','14'))<1.e-8
    write(R/(tag+'_verify.json'),data)
    print(tag,checks)
if __name__=='__main__':
    for tag in sys.argv[1:]or list(MODELS):verify(tag)
