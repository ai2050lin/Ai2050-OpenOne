"""Supplement: break the prefix at the end of the name, leave final four states fixed."""
from p4687_run import *
@t.no_grad()
def run():
    main=runner.verify(s.tag[0])
    data=read(B/f'{s.tag}_test.json')
    raw=np.load(main/'arms.npz')
    ii,jj=raw['rec'],raw['donor']
    keep=ii!=jj
    ii,jj=ii[keep],jj[keep]
    pool,ids=np.unique(np.r_[ii,jj],return_inverse=True)
    left,right=t.tensor(ids,device='cuda').chunk(2)
    s.init_scores()
    x,p=runner.inputs([data[i]['ids']for i in pool])
    n=len(left)
    assert t.equal(p[left],p[right])
    start=2 if s.tag=='qwen'else 4
    ends=[]
    for i,j in zip(ii,jj):
        r=data[i]
        tail=[9,12][r['frame']]
        stop=len(r['ids'])-tail
        assert r['ids'][:start]==data[j]['ids'][:start]and r['ids'][stop:]==data[j]['ids'][stop:]and stop>start
        ends.append(stop)
    slots=p[left,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    pos=ar(s.W)[None,:]
    end=t.tensor(ends,device='cuda')[:,None]
    name=(pos>=start)&(pos<end)
    post=(pos>=end)&(pos<slots[:,:1])
    rot=tuple(a[0,slots]for a in s.rot)
    delta=t.from_numpy(np.load(main/'direction.npy')).cuda()[t.tensor(ii%2,device='cuda')]
    labels=[''.join(map(str,c)) for c in product([0,1],repeat=5)]
    flags=t.tensor([[int(i)for i in key]for key in labels],device='cuda').bool().repeat_interleave(n,0)
    live=None
    s.log('start',1)
    for k in range(40):
        if k==14:
            h=x[left[:,None],slots]
            live=t.cat([h+int(a[-1])*delta for a in labels])
        with s.layers(k) as (block,):
            mem=[]
            for batch in x.split(32):
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache if k>=14 else None,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                for offset in range(0,len(live),192):
                    y=live[offset:offset+192]
                    j=(ar(len(y))+offset)%n
                    a=flags[offset:offset+len(y)]
                    chosen=[]
                    for l,v in enumerate(kv):
                        use=(name[j]&a[:,l:l+1])|(post[j]&a[:,l+2:l+3])
                        chosen.append(t.where(use[:,None,:,None],v[right[j]],v[left[j]]))
                    cache=Prefix(chosen,ar(len(j)),slots[j])
                    y.copy_(block(y,position_embeddings=tuple(v[j]for v in rot),attention_mask=mask[j],past_key_values=cache,use_cache=False))
                del kv,cache
            del mem
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,18,98])))
    z={key:array(last_score(y[:,-1]))for key,y in zip(labels,live.split(n),strict=True)}
    errs={}
    for a,b,o in product([0,1],repeat=3):
        key=f'{a}{b}{a}{b}{o}'
        check(errs,key,z[key]-raw[f'{a}{b}0{o}'][keep])
    np.savez(s.out/'split.npz',**z,rec=ii,donor=jj,stop=ends)
    write(s.out/'audit.json',dict(n=n,errors=errs,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'split_lock.json')
    runner.start(run)
