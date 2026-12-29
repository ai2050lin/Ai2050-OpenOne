"""Recheck the layered intervention, two-way contrasts and sealed fits in all 55 logit differences."""
from p4719b_score import *
def audit(tag):
    f=verify_b(tag)
    m=read(R/f'{tag}.json');assert doc19(tag,material())==m
    a=dict(np.load(f/'test.npz'));p=dict(np.load(f/'forecast.npz'))
    sc=read(R/f'{tag}_score.json');err={}
    def test(k,v,w,tol=1e-6):
        val=float(np.max(np.abs(v-w)))
        assert val<tol,(k,val)
        err[k]=val
    log=(f/'progress.log').read_text('utf8')
    assert log.index('forecast sealed')<log.index('cross B14') and (f/'forecast.json').stat().st_mtime_ns<(f/'test.npz').stat().st_mtime_ns
    from safetensors import safe_open
    import torch
    key='model.embed_tokens.weight'
    path=MODELS[tag]
    toks=Tokenizer.from_file(str(path/'tokenizer.json'))
    def ids(s):return toks.encode(' '+s,add_special_tokens=False).ids
    names=[a for a,b in read(p17/'groups.json')[-12:]]
    def embedding(t):
        with safe_open(path/read(path/'model.safetensors.index.json')['weight_map'][key],framework='pt',device='cpu')as sf:
            emb=sf.get_slice(key)
            def group(items,b):
                x=np.stack([torch.stack([emb[i:i+1].float()[0] for i in ids(w)]).mean(0).numpy() for w in items]).astype(float)
                x=x.reshape(b,-1,x.shape[-1]);x-=x.mean(1,keepdims=True)
                x=x.reshape(len(items),-1)
                return x/np.linalg.norm(x,axis=1,keepdims=True)
            x=group(names,3)
            q=read(t/'pairs.json')
            y=group([s['names'][j]for j in (0,1)for pair in q for s in pair],2)
            return np.vstack([x,y])@x.T
    test('word-gather',embedding(R),p['embed'][0],.00002)
    with np.load(f/'repaired.npz')as rep:test('word-gather-retro',embedding(first),rep['embed'][0],.00002)
    assert all(norm(p['pred'][i]).mean()>0 for i in range(len(methods)))
    with np.load(verify(tag)/'test.npz')as prev:test('replay',a['common'],prev['common'][:1],.005)
    test('natural',a['natural'],a['replay'][::-1].transpose(1,2,0,3),.005)
    ix,iy=np.triu_indices(11,1)
    def dif(v):return (v[...,ix]-v[...,iy])/np.sqrt(11)
    def g(v):return dif(2*np.diff(v.astype(float),axis=-2)[...,0,:])
    def dc0(v):return v-v.mean(2,keepdims=True)-v.mean(0,keepdims=True)+v.mean((0,2),keepdims=True)
    def length(x):return np.linalg.norm(x)
    A=g(a['plant'])-g(a['common'][0])[:,:,None,None]
    flip=np.arange(A.shape[3])^1
    test('alias',np.mean(cos(A[:,:,0],A[:,:,1])-cos(A[:,:,0],A[:,:,1][:,:,flip])),sc['match']['diff'][0])
    tr=np.load(p17/'cross'/tag[0]/'frame0.npz')
    y=(g(tr['V'])-g(tr['common'])[:,:,:,None]).reshape(N,2,12,55)
    recv=np.load(p18/'cross'/tag[0]/'forecast.npz')
    d=read(f/'source.json')
    assert d['train']==sha(p17/'cross'/tag[0]/'frame0.npz')and d['receiverKernel']==sha(p18/'cross'/tag[0]/'forecast.npz')
    for l,key in enumerate(methods):
        src={'names':'embed','swap':'h14','noReceiver':'h14'}.get(key,key)
        idx=int(key!='names')
        u=p[src][idx];mat=np.linalg.solve(u[:12]+.25*np.eye(12),u[12:].T).T
        if key=='swap':mat=mat[np.arange(len(mat))^1]
        test('weights'+key,mat,p['weights'][l])
        for order,G in enumerate(recv[src+'0'][0,idx].astype(float)):
            M=np.ones((N+1,N+1));M[:-1,:-1]=G[:,:N]+np.eye(N)*.08;M[-1,-1]=0
            tgt=(y[:,order]-y[:,order].mean(1,keepdims=True)).reshape(N,-1)
            sol=np.linalg.solve(M,np.vstack([tgt,np.zeros((1,tgt.shape[1]))]))
            b=np.column_stack([G[:,N:].T,np.ones(N)])@sol
            if key=='noReceiver':b[:]=b.mean(0)
            pred=np.einsum('ij,njc->nic',mat,b.reshape(N,12,55))
            test(f'fit{l}_{order}',pred,dif(p['pred'][l,:,order]),.0002)
        for j,k in enumerate(['latin','alias']):
            h=dif(p['pred'][l]).reshape(N,2,2,-1,55)[:,:,j];truth=A[:,:,j]
            base=norm(y).mean((0,2))[None,:,None]
            test(k+key+'dir',cos(truth,h).mean(),sc['pred'][k][key]['direction'][0])
            test(k+key+'mag',1-(length(norm(truth)-norm(h))/length(norm(truth)-base))**2,sc['pred'][k][key]['strength'][0])
            if key=='h14':test(k+key+'int',1-(length(dc0(truth-h))/length(dc0(truth)))**2,sc['pred'][k]['interaction'][0])
    print(tag,len(err),max(err.items(),key=lambda v:v[1]))
    write(R/f'{tag}_audit.json',dict(checks=err,run=read(f/'audit.json')))
if __name__=='__main__':
    check_write(R,1<<26)
    for tag in sys.argv[1:]or MODELS:audit(tag)
