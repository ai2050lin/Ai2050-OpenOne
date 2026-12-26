from p4627_base import *
def feat(x,last):
    idx=t.arange(len(x),device=x.device)
    mask=(t.arange(s.W,device=x.device)[None,:]>=9)&(t.arange(s.W,device=x.device)[None,:]<=last[:,None]-8)
    return t.stack([s.pool(x,mask),x[idx,last-8],x[idx,last]],1)
@t.no_grad()
def run(d):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[r for r in d['rows']if d['pairs'][r['pair']]['pilot']==(sys.argv[3]=='pilot')]
    ids=[r['ids']for r in rr]
    blank=[tok.encode(r['text'].split('Name\n')[0]+'Name\nUnknown\n'+r['text'].split('Name\n')[1].split('\n',1)[1]).ids for r in rr[:24:2]]
    x,last=engine.inputs(ids+blank+[[0]*28])
    n=len(rr);assert s.W==28
    idx=t.arange(n,device=x.device);loc=last[:n,None]-8-t.arange(11,device=x.device)
    valid=loc>=9
    stats=[];errs=[]
    def snap(i):
        f=feat(x,last)
        if i in (0,8,14,20,26,32,40):np.save(s.out/f'f{i}.npy',f.cpu().numpy())
        m=(x[idx[:,None],loc]*valid[:,:,None]).view(-1,2,2,3,2,11,s.H)
        e=float((m[:,:,0]-m[:,:,0,:1]).abs().max())
        assert e<.002,(i,e)
        errs.append(e)
        delta=m[:,:,:,:,0]-m[:,:,:,:,1]
        if i in (8,14):np.save(s.out/f'd{i}.npy',delta.cpu().numpy())
        tail=f[:n,2].view(-1,2,2,3,2,s.H).diff(dim=4).squeeze(4)
        def norms(z):
            a=z.flatten(4)
            return t.stack([a[:,:,:,0].norm(dim=-1),(a[:,:,:,0]-a[:,:,:,1]).norm(dim=-1),(a[:,:,:,1]-a[:,:,:,2]).norm(dim=-1),(a[:,:,:,0]-a.flip(1)[:,:,:,0]).norm(dim=-1)],-1)
        stats.append(t.stack([norms(delta),norms(tail)],-1).cpu().numpy())
    for j in range(40):
        snap(j)
        if j%5==0:check_write(U,9<<30)
        s.fwd(x,j,40);s.log('B'+str(j),2+j*2)
    snap(40)
    y=s.score(x,last).cpu().numpy()
    assert np.isfinite(y).all()
    np.save(s.out/'scores.npy',y)
    np.save(s.out/'levels.npy',np.stack(stats))
    write(s.out/'audit.json',dict(err=errs,blank=blank,n=n))
    for k in range(3):
        sel=[i for i,r in enumerate(rr) if r['k']==k and r['truth']!=None]
        z=slice(0,11)if k<2 else slice(11,None)
        print(k,len(sel),Counter(y[sel,z].argmax(-1)),np.mean(y[sel,z].argmax(-1)==[rr[i]['truth']for i in sel]))
if __name__=='__main__':start27(run)
