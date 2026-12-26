from p4635_grad import *
@t.no_grad()
def run(doc):
    ix=selected(doc);rr=[doc['rows'][i]for i in ix]
    p=done('early1');tr=sys.argv[3]=='train'
    gr=done('grad1'if tr else 'grad2')
    assert ix==read(gr/'audit.json')['ix']
    x,last=inp(rr);del x
    def data(key):
        a=np.load(p/(key+'.npy'),mmap_mode='r')
        return t.from_numpy(a[ix+[-2,-1]]).cuda()
    n=t.tensor([o['n']for o in rr+doc['refs']],device='cuda')
    b,start,stop=paired(data('hs8'),n)
    z=b.repeat(3,1,1,1);del b
    for j in range(8,14):
        with s.layers(j)as ls:
            for k in range(3):
                for i in range(0,len(start),32):
                    sl=slice(i,i+32)
                    z[k,sl]=change(ls[0],z[k,sl],start[sl],stop[sl],k+1)
        s.log('actual B'+str(j),3+4*(j-7))
    n=n[:-2];N=len(n)
    h=data('hs14')[:-2]
    d=t.stack([aligned(v[::2]-h.repeat_interleave(2,0),n.repeat_interleave(2)) for v in z])
    del z
    np.save(s.out/'d.npy',d.cpu().numpy())
    d=d.unflatten(1,(N,2)).transpose(1,2)
    a,b=d[2]
    u=(a+b)/2;r=(a-b)/2
    grad=t.from_numpy(np.load(gr/'grad.npy')).cuda()
    def proj(v,g):
        return g*((g*v).sum((1,2),keepdim=True)/g.square().sum((1,2),keepdim=True).clamp_min(1.e-16))
    arms=dict(base=u*0,G0=d[0,0],G1=d[0,1],R0=d[1,0],R1=d[1,1],GR0=a,GR1=b)
    if not tr:
        pg=t.from_numpy(np.load(J/'ghat.npy')[ix]).cuda()
        jet=t.from_numpy(np.load(p/'jet.npy',mmap_mode='r')[2,np.asarray(ix)[:,None]*2+np.arange(2)]).cuda()
        arms.update(common=u,residual0=r,residual1=-r)
        for j,v in enumerate((a,b)):
            cut=proj(v,grad);gcut=proj(v,pg)
            arms['ablate'+str(j)]=v-cut
            arms['control'+str(j)]=v-cut.roll(509,dims=-1)
            arms['predcut'+str(j)]=v-gcut
            arms['jet'+str(j)]=jet[:,j]
            arms['roll'+str(j)]=v.roll(509,dims=-1)
        arms['rescue']=arms['ablate0']+proj(a,grad)
    base=t.empty((len(arms),*h.shape),device='cuda')
    for i,v in enumerate(arms.values()):base[i]=h+restore(v,n)
    if not tr:del jet,pg
    del d
    for j in range(14,40):
        s.fwd(base.flatten(0,1),j,40)
        s.log('actual read B'+str(j),28+int((j-13)*2.7))
    y=t.stack([s.score(w,last)[:,:11]for w in base]).cpu().numpy()
    err=float(abs(y[0]-np.load(gr/'score.npy')).max())
    if not tr:err=max(err,float(abs(y[5]-y[-1]).max()))
    print(err);assert err<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(ix=ix,err=err,arms=list(arms),frozen=None if tr else sha(J/'lock.json')))
if __name__=='__main__':launch35(run)
