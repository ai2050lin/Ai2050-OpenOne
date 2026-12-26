from p4634_extra import *
@t.no_grad()
def run(rr):
    tag=sys.argv[3]
    assert tag in ['train','test','controls']
    if tag!='train':
        for k,h in read(F/'lock.json')['files'].items():assert sha(ROOT/k)==h,k
    full=combined()['rows']
    ix=[i for i,r in enumerate(full)if r['tag']==tag or (tag=='test'and r['tag']=='local')]
    rr=[full[i] for i in ix]
    n=len(rr);pick=np.array(ix)[:,None]*2+np.arange(2)
    p=valid('early1')
    assert read(p/'audit.json')['design']==sha(F/'combined.json')
    x,last,start,stop=inputs(rr);del x
    def fetch(k):return t.from_numpy(np.load(p/(k+'.npy'),mmap_mode='r')[pick.ravel()]).cuda()
    x=fetch('hs8')
    arms=[1,2,3]if tag=='controls'else [1,2,3,7,11]
    left=t.minimum(stop[::2],stop[1::2]).repeat_interleave(2)
    z=x.repeat(len(arms),1,1,1)
    for j in range(8,14):
        with s.layers(j)as ls:
            for a,arm in enumerate(arms):
                for i in range(0,len(x),32):
                    sl=slice(i,i+32)
                    z[a,sl]=change(ls[0],z[a,sl],start[sl],(left if arm==11 else stop)[sl],arm&7)
            for h in x.split(32):h.copy_(s.block(ls[0],h))
        s.log(tag+' paired B'+str(j),3+5*(j-7))
    ref=fetch('hs14')
    e=max(float((a-b).abs().max())for a,b in zip(x.split(48),ref.split(48)))
    del x
    print('replay',e,n)
    assert e<.002
    rng=t.arange(s.W,device=last.device)[None,:]
    for a,arm in enumerate(arms):
        m=((rng>=start[:,None])&(rng<(left if arm==11 else stop)[:,None]))[:,:,None]
        z[a,::2]=t.where(m[::2],z[a,::2],ref[::2])
    if tag!='controls':
        d=(z[2,::2]-ref[::2])[:,:14]
        np.save(s.out/'gr.npy',d.cpu().numpy())
        del d
    y=t.cat([ref,z[:,::2].flatten(0,1)],dim=0)
    del z,ref
    for j in range(14,40):
        s.fwd(y,j,40)
        s.log(tag+' read B'+str(j),33+int((j-13)*2.5))
    v=t.cat([last,last[::2].repeat(len(arms))])
    out=s.score(y,v)[:,:11].cpu().numpy()
    target=np.concatenate([out[:2*n:2][None],out[2*n:].reshape(len(arms),n,11)],axis=0)
    ref=out[1:2*n:2]
    selfix=[i for i,r in enumerate(rr)if r['ids'][0]==r['ids'][1]]
    se=float(np.max(abs(target[:,selfix]-target[:1,selfix])))if selfix else None
    print('self',se)
    assert (se is None or se<.002)and np.isfinite(out).all()
    np.save(s.out/'y.npy',target);np.save(s.out/'ref.npy',ref)
    write(s.out/'audit.json',dict(ix=ix,arms=[0]+arms,self_error=se,replay=e,lock=sha(F/'lock.json')if tag!='train'else None))
if __name__=='__main__':launch34(run)
