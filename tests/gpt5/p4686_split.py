"""Exploratory hs14 orthogonal components. Replay the same prefix and half-dose state."""
from p4686_run import *
from p4686_retry import check

def changes(h,e,c):
    j=ar(len(h))
    n=h[j^1]-h-e
    dev=c[j%8]
    d=n-dev
    def project(v):
        return v-(unit(n)*v).sum(-1,keepdim=True)*unit(n)
    a=project(-d)
    start=h+e+.5*n
    size=sqrt(.75)*norm(n)
    states=dict(half=start,recipient=start+size*unit(a))
    errors={}
    for num,offset in enumerate((8,-8)):
        donor=(j+offset)%len(j)
        b=project(d[donor])
        v=project(n[donor])
        check(errors,'decomposition',v-a-b,.001)
        assert norm(b).min()>1e-9 and norm(a).min()>1e-9
        states[f'donor{num}']=start+size*unit(b)
        states[f'other{num}']=start+size*unit(v)
        states[f'a{num}']=start+size*a/norm(v)
        states[f'b{num}']=start+size*b/norm(v)
    for key in ['recipient','donor0','donor1','other0','other1']:
        direction=(states[key]-start)/size
        check(errors,'scale',norm(direction)-1,.001)
        check(errors,'orth',(direction*unit(n)).sum(-1),.001)
    return states,errors

@t.no_grad()
def run():
    root=runner.verify(s.tag[0])
    train=runner.verify(s.tag[0]+'t')
    rows=read(B/f'{s.tag}_test.json')
    s.init_scores()
    x,p=runner.inputs([r['ids'] for r in rows])
    j=ar(len(p))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(v[0,slots]for v in s.rot)
    e=x[j[:,None],slots]
    c=t.from_numpy(np.load(train/'common14.npy')).cuda()
    s.log('start',1)
    for k in range(40):
        if k==14:
            states,errors=changes(x[j[:,None],slots],e[j^1]-e,c)
            live=t.cat(list(states.values()))
            labels=list(states)
            del states
        with s.layers(k)as (block,):
            mem=[]
            for chunk in x.split(32):
                cache=Cache()
                chunk.copy_(block(chunk,position_embeddings=s.rot,past_key_values=cache if k>=14 else None,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(z)for z in zip(*mem))
                for start in range(0,len(live),192):
                    y=live[start:start+192]
                    ids=(ar(len(y))+start)%len(j)
                    y.copy_(block(y,position_embeddings=tuple(v[ids] for v in rot),attention_mask=mask[ids],
                        past_key_values=Prefix(kv,ids,slots[ids]),use_cache=False))
                del kv,cache
            del mem
        s.log('B'+str(k),2+int(95*(k+1)/40))
    scores={label:array(last_score(y[:,-1]))for label,y in zip(labels,live.split(len(j)),strict=True)}
    baseline=np.load(root/'arms.npz')
    for key in ['half','other0','other1']:
        check(errors,key,scores[key]-baseline['14_'+key])
    np.savez(s.out/'arms.npz',**scores)
    write(s.out/'audit.json',dict(errors=errors,n=len(rows),peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'split_lock.json')
    runner.start(run)
