"""P4652. Complete native gradient atlas and per-example training-dose calibration."""
from p4651_run import *
from p4651_control import cpu
from p4652_panel import B as DEST
def arr(v):return v.detach().cpu().numpy()
@t.no_grad()
def forward(x,last,mp,arms,r,lo,hi):
    rows=t.arange(64,device=C)[:,None]*10+t.arange(r,device=C)
    batch=2400//(64*r)
    ys=[]
    for start in range(0,len(arms),batch):
        group=arms[start:start+batch]
        y=t.empty(len(group)*64*r,*x.shape[1:],device=C)
        with s.layers(0)as (l,):
            for j,(e,u,d) in enumerate(group):
                for i in range(0,64,24//r):
                    h=slice(i,min(64,i+24//r));idx=rows[h].flatten()
                    a,b,c=[v[h].repeat_interleave(r,0)for v in (e,u,d)]
                    out=block0(l,x[idx]+mp[idx]@a,b,c)
                    off=(j*64+i)*r;y[off:off+len(out)]=out
        for k in range(1,40):
            s.fwd(y,k,32)
            if k%6==1 or k==39:s.log('eval r%d %d/%d B%d'%(r,start+len(group),len(arms),k),int(lo+(hi-lo)*(start+len(group)*(k+1)/40)/len(arms)))
        ys.append(arr(s.score(y,last[rows.flatten()].repeat(len(group))).reshape(len(group),64,r,11)))
        del y
    return np.concatenate(ys)
def capture(rr,x,last,im,target,p):
    roles=[2,6,7,8,9]
    rs=[rr[10*i+j]for i in range(64) for j in roles]
    ids=[list(dict.fromkeys(r['ids'][r['start']:r['end']])) for r in rs]
    k=max(map(len,ids));n=len(rs)
    tok=t.tensor([v+[-1]*(k-len(v)) for v in ids],device=C)
    ix=(10*t.arange(64,device=C)[:,None]+t.tensor(roles,device=C)).flatten()
    mp=(im[ix,:,None]==tok[:,None,:]).float()
    c=x[ix],last[ix],s.span(rr)[ix],mp,target.repeat_interleave(5)
    with s.layers(0)as (l,):
        D=sum(i.out_features for i in triple(l))
        with t.no_grad():
            a=x[:4]
            assert (block0(l,a,t.zeros(4,1,s.H,device=C),t.zeros(4,1,D,device=C))-s.block(l,a)).abs().max()<.002
    s.log('own-name gradients '+str((n,k,s.H)),1)
    y,err,parts=bg(c,t.arange(n,device=C),[t.zeros(n,k,s.H,device=C),t.zeros(n,1,s.H,device=C),t.zeros(n,1,D,device=C)],1,25,True)
    val=arr(y).reshape(64,5,11)
    gap=abs(val[:,0]-np.load(p/'plantgrad.npz')['y'][:,2]).max()
    assert gap<.002,gap
    np.savez(s.out/'atlas.npz',roles=roles,ids=arr(tok),y=val,err=[err,gap],**{k:arr(a)for k,a in zip(['z','u','d','emb','norm','q','k','v','attention'],parts)})
    s.log('atlas saved alias error '+str(gap),26)
def run():
    s.init_scores()
    tag=s.tag[0]+'1';p=L/tag
    rows,w,b,shared,overlap=cpu(tag)
    panel=read(DEST/(s.tag+'.json'))
    assert all(r['rows'][:6]==a['rows']for r,a in zip(panel,rows))
    write(s.out/'shared_rows.json',dict(repeated_across_segments=overlap,assignment='genus priority for E, separate positions for W'))
    write(s.out/'run.json',dict(script=sha(Path(__file__)),baseline=sha(p/'done.json'),source=sha(DEST/'seal.json')))
    rr=[r for v in panel for r in v['rows']]
    x,last=old.inputs([r['ids'] for r in rr])
    im=t.tensor([r['ids']+[-2]*(s.W-len(r['ids']))for r in rr],device=C)
    target=t.tensor([v['target']for v in panel],device=C)
    capture(rr,x,last,im,target,p)
    t.cuda.empty_cache()
    tok=t.tensor(np.load(p/'plantgrad.npz')['ids'],device=C)
    mp=(im[:,:,None]==tok.repeat_interleave(10,0)[:,None,:]).float()
    assert b.shape[-1]==s.W
    e=t.tensor(w['e1'],device=C)
    u,d=[t.tensor(w[k][:,:s.W],device=C)for k in ['uj','dj']]
    arms=[]
    for k,sel in enumerate([shared,~shared]):
        v=e*t.tensor(sel,device=C)[:,:,None]
        z=d*t.tensor(b[:,k],device=C)[:,:,None]
        arms.append((mul(unit(v),norm(e)),u,mul(z,gram(u,d)/gram(u,z))))
    arms.append((e,u,d))
    zero=e*0,u,d*0
    doses=np.array([.5,1,2,3,4,6,8,12]if tag=='q1' else [.125,.25,.5,.75,1,1.5,2,3],np.float32)
    cal=forward(x,last,mp,[zero]+[(a*float(h),m,z*float(h)) for a,m,z in arms for h in doses],1,26,39)[:,:,0]
    base=cal[0];q=cal[1:].reshape(3,len(doses),64,11)
    ref=np.load(L/(tag[0]+'2')/'control.npz')['scores'][[2,4,0],:,0]
    err=abs(q[:,list(doses).index(1)]-ref).max()
    assert err<.002 and np.isfinite(cal).all(),err
    mask=np.arange(11)==arr(target)[:,None]
    lead=(q*mask).sum(-1)-np.where(mask,-np.inf,q).max(-1)
    pick=np.where((lead>=.25).any(1),np.where(lead>=.25,lead,np.inf).argmin(1),lead.argmax(1))
    scales=doses[pick]
    np.savez(s.out/'cal.npz',q=q,doses=doses,base=base,lead=lead,pick=pick,scales=scales,err=err)
    s.log('training locked '+sha(s.out/'cal.npz')+' wins '+str((lead.max(1)>0).sum(1)),40)
    models=[zero]
    for h,(a,m,z) in zip(scales,arms):
        g=t.tensor(h,device=C)
        v=mul(a,g);w0=mul(z,g)
        models.extend([(v,m,w0),(v,m,z*0),(a*0,m,w0)])
    y=forward(x,last,mp,models,10,40,99)
    gaps=[abs(y[0,:,:6]-np.load(p/'plantscores.npz')['scores'][0]).max(),abs(y[1::3,:,0]-q[np.arange(3)[:,None],pick,np.arange(64)]).max()]
    np.savez(s.out/'eval.npz',scores=y,err=gaps,lock=sha(s.out/'cal.npz'))
    assert max(gaps)<.002 and np.isfinite(y).all(),gaps
if __name__=='__main__':
    old.B=DEST
    for k,h in read(DEST/'seal.json').items():
        if 'model-' not in k:assert sha(ROOT/k)==h,k
    log=s.log
    def monitor(msg,pct):log(msg+' rss/free/commit='+str(mem()),pct)
    s.log=monitor
    old.start(run)
