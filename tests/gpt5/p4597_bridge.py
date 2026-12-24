from p4597_score import *
modes=['zero','ampZero','pcZero','joint20','local20','direct20','reverse','actual','natural']
def launch():
    get97()
    p=initial82('bridge1')
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    p.update(phase=4597,parent=prior96,seed=4597)
    plan=jsonread(D/'cross1/offline_plan.json')
    p['code']=plan['code'].copy()
    for u in ['p4597_score','p4597_bridge']:
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['design']=plan['design'].copy()
    for u in ['bridge.md','cross1/local/index.json','result.json']:p['design']['docs'][u]=sha(D/u)
    b.gpu.__globals__['D']=D;b.gpu(p,run)
def create(r,x):
    ten=lambda z:t.as_tensor(z,device='cuda')
    c=r.cc
    data=np.load(D/'grad1/local/basis.npz')
    V=ten(data['active'][:,:64]);R=ten(data['random'][:,:64])
    P0=ten(np.load(D96/'test1/local/basis.npz')['pc'][:,:64])
    a,h=[ten([o[k] for o in c]) for k in 'ab']
    aa=cat([a[:330],h[:330]]);bb=cat([h[:330],a[:330]])
    def project(X,U=V):return (X@U)@U.T
    size=len(aa);u=a[420::2];v=h[420::2];w=h[421::2]
    need(len(u)==66 and (a[421::2]==u).all(),'aliases')
    ends=cat([r.end[aa]]*len(modes)+[r.end[u]]*3)
    out=t.empty((len(ends),r.W,5120),device='cuda')
    for k,mode in enumerate(modes):
        if mode.endswith('20') or mode=='reverse':
            y=t.zeros_like(x)
            y[r.name]=ten(np.load(D/((mode if mode!='reverse' else 'joint20')+'.npy')))
        for i in range(0,size,40):
            sl=slice(i,min(size,i+40));s=aa[sl];q=bb[sl]
            A=x[s];B=x[q];d=A-B
            if mode=='zero':z=A-.5*project(d)
            elif mode=='pcZero':z=A-.5*project(d,P0)
            elif mode=='ampZero':z=A-.5*F.normalize(project(d,R),dim=-1)*project(d).norm(dim=-1,keepdim=True)
            elif mode=='actual':z=B+project(d)
            elif mode=='natural':z=A
            else:z=B+(-1 if mode=='reverse'else 1)*project(y[s]-y[q])
            out[k*size+i:k*size+sl.stop]=t.where(r.name[s,:,None],z,A)
    for k,j in enumerate([w,v,u]):
        start=size*len(modes)+k*66
        out[start:start+66]=t.where(r.name[u,:,None],x[w]+project(x[j]-x[w]),x[u])
    return out,ends
@t.inference_mode()
def run(p,d):
    r=Model96(p,d,'test');x=r.x
    r.rows,r.cc=panel97()
    save(d/'rows.json',dict(rows=r.rows,cases=r.cc))
    src=D/'cross1/local'
    x[r.name]=t.as_tensor(raw(D96/'test1/local',20)[pos(r.rows)[1]<11],device='cuda')
    x[r.valid&~r.name]=t.as_tensor(np.load(src/'questions.npy'),device='cuda')
    # Only five causal prefix positions are retained, independent of the suffix.
    pre=x[:32].clone()
    for l in range(20):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),pre)
        r.log('prefix B'+str(l),l+1,41)
    x[:,:5]=pre[0,:5]
    states,ends=create(r,x);t.cuda.empty_cache()
    for l in range(20,40):
        with r.net.block(l)as L:r.step(L.float().requires_grad_(False),states)
        r.log('bridge B'+str(l),l+1,41)
    scores=cpu(r.scores(states[t.arange(len(ends),device='cuda'),ends+6]))
    u=scores[:-198].reshape(len(modes),2,330,11).transpose(0,2,1,3)
    v=scores[-198:].reshape(3,66,11)
    old=np.load(src/'measure.npz')
    dif=[float(abs(U-V).max()) for U,V in [(u[-1],old['y40'][:330][:,[0,3]]),(u[-2],old['cut40'][0][:,[1,2]]),(v[0],old['y40'][421::2,1])]]
    print('replay',dif,flush=True)
    need(max(dif)<.0005 and np.isfinite(scores).all(),'replay')
    np.savez(d/'bridge.npz',u=u,v=v,modes=modes,dif=dif)
    r.log('done',41,41)
if __name__=='__main__':launch()
