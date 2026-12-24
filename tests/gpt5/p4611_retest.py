from p4611_twins import *
@t.no_grad()
def run():
    assert s.tag=='qwen'
    pairs=read(verify('twin1')/'check.json')['pairs']
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    prefix='Record\nIndex\n'
    rr=[];ii=[]
    for j,k in [(1,7),(12,14)]:
        for i in pairs:
            for pos in (j,k):
                r=s.doc['rows'][16*i+pos]
                ids=tok.encode(prefix+r['text']).ids
                assert ids[4:]==r['ids']
                rr.append(dict(r,text=prefix+r['text'],start=4+r['start'],end=4+r['end'],ids=ids))
                ii.append(i)
            a,b=rr[-2:]
            for r in [a,b]:
                assert r['form']==0
            assert (a['start'],a['end'])==(b['start'],b['end'])and a['ids'][:a['start']]==b['ids'][:b['start']]and a['ids'][a['end']:]==b['ids'][b['end']:]
    write(s.out/'rows.json',rr)
    x,last=inputs([r['ids']for r in rr])
    s.init_scores()
    with np.load(R/'qg2/factors.npz')as f:
        a=t.from_numpy(f['a'][:,0]).cuda();b=t.from_numpy(f['b'][:,0]).cuda()
    for j in range(7):s.fwd(x,j)
    X=x[None].repeat(g,1,1,1)
    p=t.arange(s.W,device='cuda')
    region=t.stack([(p>=r['start']).long()+(p>=r['end']).long()for r in rr])
    s.log('B6',2)
    diag=[]
    for j in range(7,40):
        nt=1 if j<=19 else 3
        with s.layers(j)as L:
            if j==19:Y=t.empty((g,len(ii),3,s.W,s.H),device='cuda')
            for k,h in enumerate(X.split(4*nt,1)):
                sl=slice(k*4*nt,(k+1)*4*nt)
                out=exchange(L[0],h,j,region[sl],diag)
                if j==19:
                    z,u=out
                    pair=t.tensor(ii[sl],device='cuda')
                    Y[:,sl,0]=z;Y[:,sl,1:]=z[:,:,None]+(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
                    del z,u
                else:h.copy_(out)
                del out
            if j==19:
                X=Y.flatten(1,2);del Y
                region=region.repeat_interleave(3,0)
        if j%2:s.log('B'+str(j),int(2.9*(j-6)))
    y=s.score(X.flatten(0,1),last.repeat_interleave(3).repeat(g)).view(g,48,2,3,11).cpu().numpy()
    err=np.abs(y[:3]-y[:1]).max(axis=(1,2,3,4))
    diff=t.stack(diag).amax(0).cpu().tolist()
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(names=names,pairs=pairs,errors=err.tolist(),KV=diff))
    assert max(err)<.002 and max(diff)<.002 and np.isfinite(y).all()
if __name__=='__main__':start(run)
