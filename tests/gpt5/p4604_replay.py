"""Reload all factors; no context or learned prompt is prepended at test time."""
from p4604_predict import *
def preflight(first,half):
    a=prev();b1=valid(first);c=valid(half)
    need(a.name=='local'and a.parent.name=='assoc2','superseded')
    for k in [first,half]:
        z=jsonread(O/k/'offline_plan.json')['design']
        check(O/'pred.json',z['forecast'])
        if k==half:
            need(z['step']==first,'step')
            check(b1/'index.json',z['history'])
    return a,b1,c
@t.no_grad()
def run(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    sel,pairs,labels=groups64();n=len(sel);W=33
    pars=p['design']
    dr,first,half=[O/tg/'local' for tg in pars['sources']]
    for a,h in zip([dr,first,half],pars['indexes']):check(a/'index.json',h)
    h0=np.load(dr/'h19.npy',mmap_mode='c')
    inp,adj,adj2=[np.load(f,mmap_mode='c')for f in [first/'a.npy',first/'d.npy',half/'d.npy']]
    r,r2=[t.from_numpy(np.load(f/'updates.npz')['r']).float().cuda()for f in [first,half]]
    # [pair, condition, new colour, direction, prompt, position, hidden]
    y=t.empty((n,5,2,2,16,W,5120),device='cuda')
    indices=t.tensor(np.tile(sel[:,None]*16+np.arange(16),(1,20)).ravel(),device='cuda')
    errors=[];cross=[];log('loaded',0,22)
    with group(19,20)as L:
        for i in range(n):
            for j in range(4):
                taps=[];h=block(L[0],t.from_numpy(h0[i,j]).cuda(),taps=taps)
                if i==0 and j==0:original=h.clone()
                u=taps[-1][0].flatten(0,1)
                a=t.from_numpy(inp[i,j]).cuda().flatten(0,1)
                v=t.from_numpy(adj[i,j]).cuda()
                B=(v[:,None]*r[i,j,...,None,None]).flatten(2,3)
                prod=u@a.T
                def apply(B0,inspect):
                    z=prod@B0
                    if inspect:
                        dense=B0[0,0].T@a
                        errors.append(float(abs(z[0,0]-u@dense.T).max()))
                    return h+z.reshape(2,2,16,W,5120)
                y[i,j]=apply(B,i==0)
                if j==1:
                    v2=t.from_numpy(adj2[i]).cuda()
                    C=(v2*r2[i,...,None,None]).flatten(2,3)
                    y[i,4]=apply(.5*B+C,i==0)
                    aa=(a.double()@a.double().T)
                    def inner(x,z):return ((x.double()@z.double().transpose(-2,-1))*aa).sum((-1,-2))
                    cross.append(t.stack([inner(B,B),inner(C,C),inner(B,C)],-1).cpu().numpy())
                    del v2,C,aa
                del h,u,taps,v,a,B,prod
            if i%10==0:log('write '+str(i),1,22)
    del L
    need(max(errors)<.0005,'dense')
    log('reloaded',2,22)
    for l in range(20,40):
        with group(l,l+1)as layers:
            for chunk in y.view(-1,W,5120).split(24):
                chunk.copy_(block(layers[0],chunk))
            del chunk
            original=block(layers[0],original)
        del layers
        log('read '+str(l),l-17,22)
    s=score(y.view(-1,W,5120),indices).cpu().numpy().reshape(n,5,2,2,16,11)
    ref=score(original,t.tensor(sel[0]*16+np.arange(16),device='cuda')).cpu().numpy()
    roll=float(abs(ref-np.load(first/'scores.npy')[0,0]).max())
    need(roll<.0005 and np.isfinite(s).all(),'score')
    np.savez(d/'effects.npz',scores=s,geometry=np.stack(cross),baseline=ref)
    save(d/'check.json',dict(dense=errors,rollback=roll))
if __name__=='__main__':
    a,b1,c=preflight(*sys.argv[1:3])
    launch(sys.argv[-1],run,sources=[x.parent.name for x in [a,b1,c]],indexes=[sha(x/'index.json')for x in [a,b1,c]])
