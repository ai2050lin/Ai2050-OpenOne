from p4632_jet import *
@t.no_grad()
def run():
    f=done32('jet1');ix=read(f/'meta.json')['ix'][:132]
    d,pp=panel()
    assert all(p['panel']=='dual' for p in pp[:66])
    x,last=engine.inputs([d['rows'][j]['ids'] for j in ix]+[[0]*28]);x=x[:-1];last=last[:-1]
    for j in range(8):s.fwd(x,j,32)
    c,h=cd(x[:,:20].unflatten(0,(-1,2)).transpose(0,1))
    n=len(h)
    mask=masks(last)[0][:,:20]
    nodes=[];weights=[]
    for order in (1,4):
        z,w=np.polynomial.legendre.leggauss(order)
        for a,b in zip((z+1)/2,w/2):
            for sign in (1,-1):
                nodes.append(float(a*sign));weights.append(float(b))
    # No endpoint data in the quadrature.
    jets=c.new_zeros((10,8,n,20,s.H))
    for k,r in enumerate(nodes):
        jets[k,0]=c+r*h
        jets[k,1]=h
    for j in range(8,14):
        with s.layers(j)as ls:
            for k,jet in enumerate(jets):
                for i in range(0,n,6):
                    z=slice(i,i+6)
                    jet[:,z]=advance(jet[:,z],ls[0])
                if k%5==4:s.log('integrate B'+str(j)+' part'+str(k),5+int(((j-8)*10+k+1)*.82))
            c=s.block(ls[0],c)
    arms=[];memo=[]
    for rng in (range(2),range(2,10)):
        odd=sum(jets[k,1]*(.5*weights[k]) for k in rng)
        terms=sum(jets[k,2:]*(weights[k]*(1-abs(nodes[k])))for k in rng)
        arms.append(both(c+terms.sum(0),odd))
        memo.append((odd,terms))
    del jets,jet
    pred=t.stack(arms).transpose(1,2).flatten(1,2)
    np.save(s.out/'pred.npy',pred.cpu().numpy())
    # use natural reference only now
    x=t.from_numpy(np.load(B/'early1/n0.npy',mmap_mode='r')[ix]).cuda()
    a,b=cd(x[:,:20].unflatten(0,(-1,2)).transpose(0,1))
    truth=a-c
    def dot(u,v):return (u*v*mask[::2,:,None]).sum((-1,-2))
    def ss(u):return dot(u,u)
    moments=[]
    for odd,terms in memo:
        r=truth-terms.sum(0)
        line=[ss(truth),ss(r),ss(b),ss(b-odd)]
        for term in terms:line.extend([ss(term),dot(term,truth),ss(r+term)])
        moments.append(t.stack(line,-1).cpu().numpy())
    np.save(s.out/'moment.npy',np.stack(moments))
    z=x.repeat(3,1,1,1);z[:2,:,:20]=t.where(mask[...,None],pred,x[:,:20])
    for j in range(14,40):
        s.fwd(z.flatten(0,1),j,40)
        if j%2:s.log('path tail B'+str(j),55+int((j-13)*1.65))
    y=t.stack([s.score(w,last)for w in z]).cpu().numpy()
    err=float(abs(y[-1]-np.load(B/'test1/y.npy')[0,ix]).max())
    assert err<.002 and np.isfinite(y).all() and np.isfinite(moments).all()
    np.save(s.out/'scores.npy',y)
    write(s.out/'meta.json',dict(err=err,nodes=nodes,weights=weights,ix=ix,source=src))
    print('replay',err)
if __name__=='__main__':launch32(run)
