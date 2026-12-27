"""Run all directed exchanges. Factor the signed response to identical donor contrasts."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4694_predict import *
def four(x,rect):
    a,b,c,d=rect.T
    return (x[a]-x[b])-(x[c]-x[d])

def track(x,rect):
    v=four(x,rect)
    return array(t.stack([norm(v),v[:,-1].norm(dim=1)],1))

def controls(w,near,table,errors):
    # Each rectangle: i+k, i+l, j+k, j+l. Keep midpoint fixed for each receiver.
    a,b=table.reshape(-1,2).T
    mid=(w[a]+w[b])*.5
    delta=(w[a]-w[b])*.5
    length=norm(delta)
    paired=ar(len(a))^1
    target=(length+length[paired])*.5
    aligned=resize(delta,target)
    nearby=resize((near[a]-near[b])*.5,target)
    check(errors,'equal',array((norm(aligned)-target)/target))
    check(errors,'near',array((norm(nearby)-target)/target))
    def inject(v):
        return t.stack([mid+v,mid-v],1).flatten(0,1)
    obs=t.stack([length,target,t.nn.functional.cosine_similarity(delta.flatten(1),delta[paired].flatten(1))],1)
    return {'own':inject(aligned),'cross':inject(aligned[paired]),'near':inject(nearby)},array(obs)
@t.no_grad()
def run():
    doc=read(B/f'{s.tag}.json')
    rows=doc['rows']
    rec,don=gpu(doc['edges']).T
    focus=t.where((rec%8)<4)[0]
    r,d=rec[focus],don[focus]
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(len(rows))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([row[key]for row in rows])for key in ['lo','hi']]
    assert (hi+hi-lo<=slots[:,0]).all() and (hi[rec]==hi[don]).all() and (p[rec]==p[don]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={}
    traces=[]
    lenses=[]
    shapes=[]
    rect=gpu(cells(len(rows)//4))
    table=gpu(cells(len(rows)//8))
    rec4=r[table.flatten()]
    assert t.equal(focus[table],rect.reshape(-1,12,4)[:,:6].reshape(-1,4))
    cuts={}
    assert t.equal(rec4.reshape(-1,2)[:,0],rec4.reshape(-1,2)[:,1])
    s.log('start',1)
    for k in range(40):
        h=x[idx[:,None],slots]
        if k in [0,4,8,14]:
            pooled=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled,x[idx,hi-1][:,None],h],1)))
        if k==14:
            forecast(s.tag,s.out,doc)
            s.log('locked',27)

            live={key:h[rec4]for key in ('own','cross','near')}
            dynamic=h[rec]
            fixed=h[r]
            replay=h.clone()
        with s.layers(k)as (block,):
            mem=[]
            for start in range(0,len(x),32):
                part=x[start:start+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                advance(block,kv,slots,mask,rot,rows,replay,idx)
                ref=x[idx[:,None],slots]
                check(errors,'replay',array((replay-ref)/(1+ref.abs())))
                # Capture residual just after attention from the actual block.
                parts=[]
                def tap(module,args,out):
                    parts.append(out[0].clone())
                hook=block.self_attn.register_forward_hook(tap)
                before=dynamic.clone()
                try:advance(block,kv,slots,mask,rot,rows,dynamic,rec,don)
                finally:hook.remove()
                att=t.cat(parts)
                middle=before+att
                step=dynamic-middle
                shapes.append(np.stack([track(u,rect)for u in (att,step,middle,dynamic)]))
                lenses.append(np.stack([array(last_score(u[:,-1]))for u in (middle,dynamic)]))
                del before,att,middle,step,parts
                for arm in cuts.values():advance(block,kv,slots,mask,rot,rows,arm,rec)
                if k in (19,25,31,35):cuts[k]=dynamic.clone()
                w,other,near,size=instrument(block,kv,h,mask,rot,rows,r,d)
                advance(block,kv,slots,mask,rot,rows,fixed,r,write_delta=w)
                changes,obs=controls(w,near,table,errors)
                traces.append(obs)
                for key,v in changes.items():advance(block,kv,slots,mask,rot,rows,live[key],rec4,write_delta=v)
                if k==14:check(errors,'first',array((dynamic[focus]-fixed)/(1+dynamic[focus].abs())))
                del changes,w,other,near,kv,v
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,26,98])))
    scores={key:array(last_score(v[:,-1]))for key,v in live.items()}
    scores.update({f'cut{k}':array(last_score(v[:,-1]))for k,v in cuts.items()})
    scores.update(dynamic=array(last_score(dynamic[:,-1])),base=array(s.score(x,p)),fixed=array(last_score(fixed[:,-1])))
    check(errors,'end',array(last_score(replay[:,-1]))-scores['base'])
    check(errors,'lens',lenses[-1][1]-scores['dynamic'])
    assert all(np.isfinite(v).all()for v in list(scores.values())+[traces,lenses,shapes])
    np.savez(s.out/'arms.npz',**scores,focus=array(focus).astype(int))
    np.savez(s.out/'layers.npz',trace=np.array(traces),lens=np.array(lenses),state=np.array(shapes))
    write(s.out/'audit.json',dict(n=len(rows),edges=len(rec),controls=len(r),errors=errors,host=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
