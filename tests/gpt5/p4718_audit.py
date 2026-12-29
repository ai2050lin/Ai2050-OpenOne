"""Check sealed regressions by augmented system and recompute effects using 55 contrasts."""
from p4718_score import *
def audit(tag):
    path=verify(tag)
    doc=read(R/f'{tag}.json')
    assert doc18(tag)==doc and groups18()==read(R/'groups.json')
    log=(path/'progress.log').read_text('utf8')
    assert log.index('forecast sealed')<log.index(' B14 ')
    assert (path/'forecast.json').stat().st_mtime_ns<(path/'test.npz').stat().st_mtime_ns
    z=dict(np.load(path/'test.npz'));p=dict(np.load(path/'forecast.npz'))
    sc=read(R/f'{tag}_score.json')
    d=read(path/'source.json')
    assert d['sha']==sha(Path(d['path']))
    err={}
    def check(k,a,b,lim=1.e-6):
        v=float(np.max(abs(a-b)))
        assert v<lim,(k,v)
        err[k]=v
    assert all(np.isfinite(v).all() for v in list(z.values())+list(p.values()))
    check('natural',z['natural'],z['replay'][::-1].transpose(1,2,3,0,4),.005)
    w=doc['model'];kv=w['width']//w['heads']*w['kv_heads']
    u=np.split(z['offsets'].astype(float),[kv,2*kv],axis=-1)
    r=[a-a.mean(1,keepdims=True)for a in u]
    h=np.stack([norm(a)for a in r])
    unit=(h**2).mean(2).min(0)**.5
    check('unit',unit,z['units'],.0001)
    for j,a in enumerate(np.split(z['equal'].astype(float),[kv,2*kv],axis=-1)):
        check('equal'+str(j),a,r[j]*(unit[:,None]/h[j])[...,None],.0001)
    i,j=np.triu_indices(11,1)
    def pairs(a):return (a[...,i].astype(float)-a[...,j])/np.sqrt(11)
    def g(a):return pairs((a[...,1,:].astype(float)-a[...,0,:])*2)
    def e(a):return np.sum(a*a)
    def double(a):return a-a.mean(0)-a.mean(2,keepdims=True)+a.mean((0,2),keepdims=True)
    source=dict(np.load(d['path']))
    y=np.stack([g(source[k])-g(source['common'])[:,:,:,None]for k in ['V','QK']],-2).reshape(N,2,12,2,55)
    y=np.concatenate([y,norm(y)[...,None]],-1)
    for l,key in enumerate(methods):
        src={'names':'embed','wrong':'h14','mean':'embed','noReceiver':'h14'}.get(key,key)
        idx=int(key!='names');sim=p[src+'1'][idx]
        mat=np.linalg.solve(sim[:12,:12]+np.eye(12)*.25,sim[:12,12:]).T
        if key=='wrong':mat=mat[[3,0,1,2]]
        if key=='mean':mat*=0
        check('weight'+key,mat,p['weights'][l])
        mat=mat+(1-mat.sum(1,keepdims=True))/12
        for fr in range(3):
            for order,G in enumerate(p[src+'0'][fr,idx].astype(float)):
                obs=np.einsum('ij,njpc->nipc',mat,y[:,order]).reshape(N,-1)
                M=np.ones((N+1,N+1));M[:-1,:-1]=G[:,:N]+np.eye(N)*.08;M[-1,-1]=0
                sol=np.linalg.solve(M,np.vstack([obs,np.zeros((1,obs.shape[1]))]))
                pred=np.column_stack([G[:,N:].T,np.ones(N)])@sol
                if key in ('mean','noReceiver'):pred[:]=obs.mean(0)
                pred=pred.reshape(N,4,2,56);pred[...,55]=np.maximum(0,pred[...,55])
                v=p['pred'][l,fr,:,order]
                check(f'fit{l}_{fr}_{order}',pred,np.concatenate([pairs(v[...,:11]),v[...,11:]],-1),.0002)
    for fr,cell in enumerate(sc['cells']):
        D={k:g(z[k][fr])-g(z['common'][fr])[:,:,None]for k in read(path/'arms.json')['arms']}
        for k in ['K','V','Q','KV','QK','QV','half','wrong','noise']:
            check(f'{fr}_{k}',1-e(D[k]-D['QKV'])/e(D['QKV']),cell['causal'][k][0])
        for b,k in enumerate(['V','QK']):
            t=D['native'+k];base=e(norm(t)-p['pred'][0,fr,:,:,:,b,11])
            for m,key in enumerate(methods):
                v=p['pred'][m,fr,:,:,:,b];h=pairs(v[...,:11])
                for name,value in dict(direction=cos(t,h).mean(),gain=1-e(v[...,11]-norm(t))/base,interaction=1-e(double(t-h))/e(double(t))).items():
                    check(f'{fr}_{k}_{key}_{name}',value,cell[k][key][name][0])
    print(tag,len(err),max(err.items(),key=lambda x:x[1]))
    write(R/f'{tag}_audit.json',dict(checks=err,run=read(path/'audit.json')))
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:audit(tag)
