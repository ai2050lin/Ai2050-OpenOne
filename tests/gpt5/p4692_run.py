"""Intervene only in V at B14:40 for the trailing four queries. Prefix is always native."""
from p4691_run import Prefix,runner,s,t,ar,Cache,array,psutil,last_score,check
from p4692_panel import *

def old_array(name):
    return np.concatenate([np.load(bank/folder/name) for folder in [s.tag[0]+'t',s.tag[0]]])
def gpu(x):
    return t.as_tensor(x,device='cuda')

def suffix_arms(h,indices):
    paired=gpu(old_array('f14.npy')[:,2:]).reshape(168,2,-1)
    targets=paired[indices].clone()
    targets[:,0]=h[indices].flatten(1)
    train=paired[:72]
    mu=train.mean(0)
    centers=train.reshape(3,8,3,2,-1).mean((0,2))
    c=[]
    for frame in [0,1]:
        basis=t.linalg.qr((centers[1:,frame]-centers[0,frame]).T,mode='reduced').Q
        c.append(((targets[:,frame]-mu[frame])@basis)@basis.T)
    common=t.stack(c,1)
    residual=targets-mu-common
    def match(v):
        return v[:,1]*(v[:,0].norm(dim=1)/v[:,1].norm(dim=1))[:,None]
    x=targets[:,0]
    no_c=x-common[:,0]
    no_d=x-residual[:,0]
    return {label:value.reshape(-1,4,s.H).clone() for label,value in
            dict(full=x,noC=no_c,noD=no_d,both=mu[0].expand_as(x),
                 rescueC=no_c+match(common),rescueD=no_d+match(residual)).items()}

def mapping(rows,rec,donor):
    # Uniform interpolation across name slots only when lengths differ.
    start=gpu([r['lo'] for r in rows])
    end=gpu([r['hi'] for r in rows])
    width=end-start
    i,offset=t.where(ar(s.W)[None,:]<width[rec,None])
    src=donor[i]
    size=width[rec[i]]
    u=t.where(size==1,.5,offset.float()/(size-1).clamp_min(1))
    loc=u*(width[src]-1)
    low=loc.floor().long()
    high=loc.ceil().long()
    return i,rec[i],start[rec[i]]+offset,end[rec[i]]+offset,src,start[src]+low,start[src]+high,(loc-low)[:,None,None]

def differences(v,plan):
    i,dst,pos,other,src,low,high,w=plan
    a=v[src,low]
    return (a+w*(v[src,high]-a))-v[dst,pos]

def initialize(rows,h,known,nnew):
    if known:
        rec=gpu([i for i,r in enumerate(rows) if i>=72 and r['complete']])
        suffix=suffix_arms(h,rec)
        assert all(r['hi']+r['hi']-r['lo']<=len(r['ids'])-4 for r in rows)
        modes=['native','like','different','outside','control','rawLike','rawDifferent','rawOutside']
        branches={mode:{k:v.clone() for k,v in suffix.items() if not mode.startswith('raw') or k=='full'}
                  for mode in modes}
        plans={key:mapping(rows,rec,gpu([r[key]for r in rows])[rec]) for key in ['like','different','outside']}
    else:
        rec=ar(len(rows)-nnew)+nnew
        branches={mode:{'full':h[rec].clone()}for mode in ['alias','wrong']}
        plans={'alias':mapping(rows,rec,rec^1),
               'wrong':mapping(rows,rec,gpu([r['wrong']+nnew for r in rows[nnew:]]))}
    cycle=ar(nnew)
    plans['cycle']=mapping(rows,cycle,gpu([r['cycle']for r in rows[:nnew]]))
    branches['cycle']={'full':h[:nnew].clone()}
    branches['replay']={'full':h.clone()}
    np.save(s.out/'rec.npy',array(rec).astype(int))
    return rec,plans,branches

@t.no_grad()
def run():
    known=s.out.name.endswith('t')
    rows=read(B/f"{s.tag}_{'known' if known else 'new'}.json")
    nnew=len(rows)
    if not known:rows.extend(read(B/f'{s.tag}_names.json'))
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    n=len(rows)
    idx=ar(n)
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([r[key]for r in rows])for key in ['lo','hi']]
    assert (hi<=slots[:,0]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={}
    amplitudes=[]
    s.log('start',1)
    for k in range(40):
        if k in [0,4,8,14]:
            h=x[idx[:,None],slots]
            mean=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            features=t.cat([mean,x[idx,hi-1][:,None],h],1)
            np.save(s.out/f'f{k}.npy',array(features))
            if known:check(errors,'old',array(features)-old_array(f'f{k}.npy')[::2])
            if k==14:
                if not known:
                    from p4692_predict import forecast
                    forecast(s.tag,runner.verify(s.tag[0]+'t'),s.out,nnew)
                    s.log('locked',30)
                rec,plans,branches=initialize(rows,h,known,nnew)
        with s.layers(k)as (block,):
            mem=[]
            for start in range(0,n,32):
                batch=x[start:start+32]
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                key,val=[t.cat(v)for v in zip(*mem)]
                v=val.transpose(1,2)
                delta={name:differences(v,plan)for name,plan in plans.items()}
                if known:
                    norms={}
                    for name in ['like','different','outside']:
                        sq=delta[name].square().sum((1,2))
                        norms[name]=t.zeros(len(rec),device='cuda').index_add_(0,plans[name][0],sq).sqrt()
                    minimum=t.stack(list(norms.values())).amin(0)
                    amplitudes.append(array(t.stack([*norms.values(),minimum])))
                for mode,variants in branches.items():
                    target=idx if mode=='replay' else idx[:nnew]if mode=='cycle' else rec
                    value=val
                    if mode not in ['native','replay']:
                        name='different' if mode=='control' else mode.removeprefix('raw').lower()
                        i,dst,pos,other,*_=plans[name]
                        change=delta[name]
                        if known and name in norms and not mode.startswith('raw'):
                            change=change*(minimum/norms[name].clamp_min(1e-12))[i,None,None]
                            power=t.zeros_like(minimum).index_add_(0,i,change.square().sum((1,2)))
                            check(errors,'energy',array((power.sqrt()-minimum)/(1+minimum)))
                        value=val.clone()
                        value.transpose(1,2)[dst,other if mode=='control'else pos]+=change
                    for label,branch in variants.items():
                        for start in range(0,len(branch),192):
                            j=target[start:start+192]
                            part=branch[start:start+192]
                            cache=Prefix((key,value),j,slots[j])
                            part.copy_(block(part,position_embeddings=tuple(r[j]for r in rot),
                                             attention_mask=mask[j],past_key_values=cache,use_cache=False))
                        if mode=='replay':
                            real=x[idx[:,None],slots]
                            check(errors,'replay',array((branch-real)/(1+real.abs())))
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,29,98])))
    z={mode+'_'+label:array(last_score(h[:,-1]))for mode,states in branches.items()for label,h in states.items()}
    z['base']=array(s.score(x,p))
    check(errors,'score',z['base']-z['replay_full'])
    if known:
        y=np.concatenate([np.load(bank/f/'arms.npz')['base'][::2]for f in [s.tag[0]+'t',s.tag[0]]])
        check(errors,'natural',y-z['base'])
        check(errors,'native',z['native_full']-y[array(rec).astype(int)])
        np.save(s.out/'norms.npy',np.stack(amplitudes))
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(s.out/'arms.npz',**z)
    write(s.out/'audit.json',dict(n=n,rec=len(rec),errors=errors,host=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    if not sys.argv[2].endswith('t'):old.verify(B/'prediction_lock.json')
    runner.start(run)
