"""Exploratory recovery with real intermediate entrances after input forecasting."""
from p4598_score import *
entrances=['copy8','true8step','copy14','true14step','first','rest']
def relaystart():
    dr=valid98('test1')
    for k,h in jsonread(D/'startpoints.json')['source'].items():check(dr/k,h)
    need(np.load(D/'teacher.npz')['true14step'].shape==(len(raw(dr,20)),64),'teacher')
    p=initial82('relay1')
    q=jsonread(D/'test1/offline_plan.json')
    need(p['snapshot']==q['snapshot']and p['choices']==q['choices'],'snapshot')
    p.update(phase=4598,parent=prior,seed=4598,code=q['code'].copy(),design=q['design'].copy())
    for k in ['p4598_diagnose','p4598_relay','p4598_score','p4597_score']:
        p['code'][k+'.py']=sha(Path(__file__).with_name(k+'.py'))
    p['design']['additional']={s:sha(D/s)for s in ['relay.md','teacher.npz','startpoints.json','test1/local/index.json']}
    b.gpu.__globals__['D']=D;b.gpu(p,rerun)
@t.inference_mode()
def rerun(p,d):
    r=Run98(p,d);dr=D/'test1/local'
    pre=r.x[:32].clone()
    for l in range(20):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),pre)
        r.log('prefix B'+str(l),l+1,41)
    x=r.x;x[:,:5]=pre[0,:5]
    H=ten98(np.load(dr/'h20.npy'));x[:r.n][r.name]=H;x[r.n:][r.name]=H
    x[t.arange(len(x),device='cuda')[:,None],r.at.repeat(2,1)]=ten98(np.load(dr/'q20.npy'))
    a=cat([r.a,r.a+r.n]);h=cat([r.h,r.h+r.n])
    # four predictions and a small self-replay sample in both directions
    indices=ten98([k*len(r.aa)+j for k in range(4)for j in range(32)])
    ends=cat([r.end[r.a]]*(2*len(entrances))+[r.end[a[indices]%r.n]]*2)
    work=t.empty((len(ends),r.W,5120),device='cuda')
    teacher=np.load(D/'teacher.npz');offset=0
    for k in entrances+['natural','actual']:
        if k.startswith('copy'):w=ten98(np.load(dr/('h'+k[4:]+'.npy')))@r.U
        elif k.startswith('true'):w=ten98(teacher[k])
        else:w=H@r.U
        Z=t.zeros((r.n,r.W,64),device='cuda');Z[r.name]=w
        sel=t.arange(len(a),device='cuda') if k in entrances else indices
        for rows in sel.split(32):
            j=a[rows];i=h[rows]
            values=x[i]+(Z[j%r.n]-Z[i%r.n])@r.U.T
            if k=='first':values[:,6:]=x[i,6:]
            if k=='rest':values[:,5]=x[i,5]
            work[offset:offset+len(j)]=x[j] if k=='natural' else t.where(r.name[j%r.n,:,None],values,x[j])
            offset+=len(j)
    need(offset==len(ends),'count')
    del x,H,Z,w,values,pre
    t.cuda.empty_cache()
    for l in range(20,40):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),work)
        r.log('suffix B'+str(l),l+1,41)
    y=cpu(r.scores(work[t.arange(len(ends),device='cuda'),ends+6]))
    full=np.load(dr/'effects.npz')['cross40']
    act=y[:len(entrances)*len(a)].reshape(len(entrances),2,2,len(r.aa),11).transpose(1,0,3,2,4)
    samples=y[len(entrances)*len(a):].reshape(2,2,2,32,11).transpose(1,0,3,2,4)
    err=float(abs(full[:,[0,2],:32]-samples).max());print('self',err,flush=True)
    need(err<.0005 and np.isfinite(act).all(),'diagnostic replay')
    np.savez(d/'scores.npz',y=act,ref=samples,err=err,arms=entrances)
    r.log('done',41,41)
def relayreport(store=True):
    dr=valid98('relay1')
    for k,v in jsonread(dr.parent/'offline_plan.json')['design']['additional'].items():check(D/k,v)
    _,rr,c,aliases,a,h,u,v,w,fam,gold,z=read98('test1')
    Y=center(z['cross40']);q=np.load(dr/'scores.npz')
    need(q['arms'].tolist()==entrances and abs(center(q['ref'])-Y[:,[0,2],:32]).max()<.0005,'replay')
    X=center(q['y']);source=Y[:,0]
    g=Family(fam[a]);loss={};out={}
    base=mse((Y[:,1]-source).transpose(1,0,2,3))
    for k,val in [*zip(entrances,X.transpose(1,0,2,3,4)),('dynamic',Y[:,arms98.index('dynamic')]),('actual',Y[:,2])]:
        e=mse((val-source).transpose(1,0,2,3))
        loss[k]=e
        out[k]=dict(gain=reg(g,e,base),top=g.ci((source.argmax(-1)==val.argmax(-1)).mean((0,2))))
    results=dict(methods=out,replay=float(q['err']),contrast={a+'-'+b:ratio(g,loss[b]-loss[a],base)for a,b in [('true8step','copy8'),('true14step','copy14'),('true14step','true8step'),('actual','true14step')]})
    if store:save(D/'relay.json',results)
    else:need(results==jsonread(D/'relay.json'),'relay results')
    print(results)
if __name__=='__main__':
    if sys.argv[-1]=='launch':relaystart()
    else:relayreport()
