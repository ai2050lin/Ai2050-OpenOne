"""Reconstruct the contrast, ridge fits and interventions through the 55 pairwise scores."""
from p4717_score import *
def audit(tag):
    f=verify(tag);sco=read(R/f'{tag}_score.json')
    d=read(R/f'{tag}.json')
    assert groups17()==read(R/'groups.json')and panel17(tag,groups17())==d
    logs=(f/'progress.log').read_text('utf8')
    assert logs.index('forecast sealed')<logs.index('frame 0 B14')<logs.index('frame 1 B14')
    assert (f/'forecast.json').stat().st_mtime_ns<(f/'frame0.npz').stat().st_mtime_ns
    err={}
    def verifykey(k,x,y,lim=1.e-6):
        delta=float(np.max(abs(x-y)))
        assert delta<lim,(k,delta)
        err[k]=delta
    p=dict(np.load(f/'forecast.npz'))
    oldtrain=p16/'cross'/tag[0]/'train.npz'
    assert read(f/'source.json')['sha']==sha(oldtrain)
    ii,jj=np.triu_indices(11,1)
    def pairs(y):return y[...,ii].astype(float)-y[...,jj]
    def g(y):return np.diff(pairs(y),axis=-2)[...,0,:]*2
    def E(y):return (y**2).sum()
    def double(y):return y-y.mean(0)-y.mean(2,keepdims=True)+y.mean((0,2),keepdims=True)
    y=g(np.load(oldtrain)['grid'][:,:,:,1])
    y-=y.mean(axis=2,keepdims=True)
    for fr in range(2):
        a=dict(np.load(f/f'frame{fr}.npz'))
        assert all(np.isfinite(v).all()for v in a.values())
        verifykey(f'native{fr}',a['natural'],a['replay'][::-1].transpose(1,2,0,3),.005)
        verifykey(f'equal{fr}',a['norms'][...,1:],a['norms'][...,:1],.005)
        w=d['model'];kv=w['width']//w['heads']*w['kv_heads']
        for i,u in enumerate(np.split(a['offsets'].astype(float),[kv,2*kv],axis=-1)):
            r=u-u.mean(2,keepdims=True)
            verifykey(f'length{fr}_{i}',np.linalg.norm(r,axis=-1),a['norms'][:,i,:,:,0],.005)
        for l,key in enumerate(methods):
            src={'word':'embed','raw14':'h14','shift':'h14','zero':'h14'}.get(key,key)
            ind=int(key!='word')
            sim=p[src+'1'][fr,ind]
            weights=np.stack([np.linalg.solve(sim[0]+np.eye(4)*.25,h.T).T for h in sim[1:]])
            if key=='raw14':weights=p[src+'2'][fr]
            if key=='shift':weights=weights[:,[3,0,1,2]]
            if key=='zero':weights*=0
            verifykey(f'w{fr}_{key}',weights,p['weights'][l,fr])
            for order,G in enumerate(p[src+'0'][fr,ind].astype(float)):
                obs=np.einsum('bij,njd->nbid',weights,y[:,order]).reshape(N,-1)
                M=np.ones((N+1,N+1));M[:-1,:-1]=G[:,:N]+np.eye(N)*.08;M[-1,-1]=0
                W0=np.linalg.solve(M,np.vstack([obs,np.zeros((1,obs.shape[1]))]))
                pred=np.column_stack([G[:,N:].T,np.ones(N)])@W0
                verifykey(f'fit{fr}_{order}_{key}',pred,pairs(p['pred'][l,fr,:,order]).reshape(N,-1),.0002)
        for j in range(3):
            c=g(a['common'][:,:,j])[:,:,None]
            full=g(a['full'][:,:,j]);I=double(full)
            sc=sco['cells'][fr][j]
            for k in ('half','reverse','wrong','noise','V','QK','anchor'):
                z=g(a[k][:,:,j])
                verifykey(f'raw{fr}_{j}_{k}',1-E(z-full)/E(full-c),sc['rescue'][k][0])
                verifykey(f'inter{fr}_{j}_{k}',1-E(double(z)-I)/E(I),sc['interaction'][k][0])
            for idx,key in enumerate(methods):
                verifykey(f'R{fr}_{j}_{key}',1-E(double(pairs(p['pred'][idx,fr,:,:,j]))-I)/E(I),sc['pred'][key][0])
    print('audit',tag,len(err),max(err.items(),key=lambda x:x[1]))
    write(R/f'{tag}_audit.json',dict(checks=err,run=read(f/'audit.json')))
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:audit(tag)
