"""Exploratory application of discovery set positive units on changed examples."""
from p4772_main import *
arms=arms+['singlePos','singlePosCtl','singleOpposed','remaining7','bothSinglesExtra','returnPos','returnNeg','returnBoth','h23_10544','h30_10544','joint_10544']
class Extra(Data):
    def __init__(self,d,start,n):
        self.rows=d['rows'];self.q=ar(n);self.n=n
        self.x,self.p=runner.inputs(d['seq'])
        self.reg=gpu([v+[0]*(s.W-len(v))for v in d['reg']])
        self.units=read(R/'main/lock.json')['units'];self.pick=[0,1]
        self.proj=t.cat([s.load('model.layers.31.mlp.'+x+'_proj.weight',t.tensor(G8))for x in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
def work(d,start,lock):
    P=Extra(d,start,640);P.buff=collections.defaultdict(list)
    pack={};track=[P.get()@P.proj.T];progress=lambda j:int((start/640*36+j)*99/36)
    for j in range(32):
        v=P.get()
        if j==23 and lock:P.last=v[None].repeat(len(branches),1,1)
        with s.layers(j)as(b,):
            kv,data=fwd(b,j,P);u=data['attn'];ref=None
            if j in [23,30]:
                ref,mass,proj,norm=heads(b,v,kv,P)
                pack['p'+str(j)]=proj;pack['mass'+str(j)]=mass;pack['norm'+str(j)]=norm
            if j>=23 and lock:step_end(b,j,kv,P,lock,ref)
            track.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if j==31:down=b.mlp.down_proj.weight[:,P.units].clone();pre=v+u
            del kv,ref
        if j%4==3:s.log(f'{start}+640 B{j}',progress(j+1))
    comp=t.stack(track[:-1],1);rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    err=(comp.sum(1)/rms-t.cat((data['gate'],data['up']),1)).abs().max().item()
    assert err<.001,err
    w=s.load('lm_head.weight')
    D=(w[sum(s.cols,[])]*s.net.model.norm.weight)@down
    natural=score(P.get(),w)
    pack.update(z=cpu(data['z']),gate=cpu(data['gate']),up=cpu(data['up']),proj=cpu(comp),preRMS=cpu(rms),err=err,direct=cpu(D),units=P.units,**{'natural_'+k:x for k,x in natural.items()})
    out=s.out/f'part{start}.npz'
    Z,G,U=[t.cat(P.buff[k],1)for k in ['z','gate','up']]
    assert (Z[0]-data['z']).abs().max()<.001 and (t.nn.functional.silu(G)*U-Z).abs().max()<.001
    pack.update(branchZ=cpu(Z),branchGate=cpu(G),branchUp=cpu(U))
    results=collections.defaultdict(list)
    def record(a):
        for k,v in score(a,w).items():results[k].append(v)
    for a in P.last:record(a)
    def write_z(z,ids):
        h=[P.units.index(u)for u in ids]
        return z[:,h]@down[:,h].T
    pos=lock['pos'];control=lock['ctrl'];neg=[11873];pair=neg+pos;ctl=[3359]+control
    for group in [neg,[1978],pos,control,pair,ctl,pair+[1978,3024],[11873,1978,3024],[1978,3024],[3359]]:
        record(P.last[0]-write_z(Z[0],group))
    for label in cuts:
        k=branches.index(label)
        for group in [neg,pos,pair,ctl]:record(P.last[k]+write_z(Z[0]-Z[k],group))
    assert pos[0]==10544
    for group in [[10544],[control[0]],[10544,11873],pos[1:],[10544,11873,1978,3024],[11873,1978,3024],[10544,1978,3024],[1978,3024]]:
        record(P.last[0]-write_z(Z[0],group))
    for k in [2,4,6]:
        record(P.last[k]+write_z(Z[0]-Z[k],[10544]))
    result={k:np.stack(x,1)for k,x in results.items()}
    assert len(arms)==result['ids'].shape[1] and np.array_equal(result['ids'][:,0],result['ids'][:,1])
    bad=np.flatnonzero(result['ids'][:,0,0]!=natural['ids'][:,0])
    drift=abs(result['option'][:,0]-natural['option']).max()
    assert len(bad)<P.n*.01 and drift<.03,(bad,drift)
    np.savez(out,**pack,**result,changed=bad,maxerr=drift)
    s.log(f'{start}+640 verified',progress(36))
def extra(doc):
    d=read(R/'transfer_input.json')
    write(s.out/'arms.json',arms);work(d,0,read(R/'main/lock.json'))
if __name__=='__main__':run(extra,'transfer')
