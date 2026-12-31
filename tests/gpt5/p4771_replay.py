"""Use unchanged main intervention branches with the two held heads."""
from p4771_main import *
class RoleData(Data):
    def __init__(self,d,start,n):
        self.start=start;self.rows=d['rows'][start:start+n]
        self.x,self.p=runner.inputs(d['seq'][start:start+n])
        self.q=ar(n);self.n=n
        self.reg=gpu([v+[0]*(s.W-len(v))for v in d['reg'][start:start+n]])
        self.track=[];self.heads=[];self.parts=[];self.g=d['groups'];self.units=self.g[8]+self.g[7]
        self.pick=[self.units.index(u)for u in G8]
        self.proj=t.cat([s.load('model.layers.31.mlp.'+x+'_proj.weight',t.tensor(G8))for x in ['gate','up']])*s.load('model.layers.31.post_attention_layernorm.weight')
def work(d,start,lock=None):
    P=RoleData(d,start,512);train=lock is None;P.z=[];P.gates=[];P.ups=[]
    frac=lambda j:int(start/1024*99+min(j,36)*99/72)
    inputs=P.get()@P.proj.T
    for j in range(32):
        v=P.get()
        events=[]if train else [(k,h,o)for k,(l,h,o)in enumerate(lock['heads'])if l==j]
        if events and not hasattr(P,'branch'):P.branch=v[None].repeat(len(headarms),1,1)
        with s.layers(j)as(b,):
            kv,data=fwd(b,j,P);u=data['attn']
            vec=mass=None
            if train or events:
                vec,mass,rank=heads(b,v,kv,P)
                if train:P.heads.append(rank)
            if hasattr(P,'branch'):edit(P,b,j,kv,P.branch,events,vec,mass)
            P.track.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if j==31:down=b.mlp.down_proj.weight[:,P.units].clone();pre=v+u
            del kv,vec,mass
        if (j+1)%4==0:s.log(f'rows {start}+512 B{j}',frac(j+1))
    comp=t.stack([inputs]+P.track[:-1],1);rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    gate=data['gate'];up=data['up'];z=data['z']
    err=(comp.sum(1)/rms-t.cat((gate,up),1)).abs().max().item()
    assert err<.01 and t.allclose(t.nn.functional.silu(gate)*up,z[:,P.pick],atol=1e-5,rtol=1e-5),err
    w=s.load('lm_head.weight');y=P.get()
    natural=score(y,w)
    pack=dict(gate=cpu(gate),up=cpu(up),z=cpu(z),proj=cpu(comp),preRMS=cpu(rms),err=err,units=P.units,**{'natural_'+k:a for k,a in natural.items()})
    out=s.out/f'part{start}.npz'
    if train:
        H=np.stack(P.heads)
        np.savez(out,**pack,heads=H)
        lock=dict(heads=select(H),gate=cpu(gate.mean(0)).tolist(),up=cpu(up.mean(0)).tolist(),z=cpu(z[:,P.pick].mean(0)).tolist(),arms=arms,source=sha(out),at=time.strftime('%F %T'))
        write(s.out/'lock.json',lock);s.log('lock '+str(lock['heads']),frac(36))
        return lock
    # Native single-unit effects at the final block: Down writes add before final RMS.
    Z=t.cat(P.z,1);assert (Z[0]-z).abs().max()<.01
    pack['branchZ']=cpu(Z)
    for k,info,xy in P.parts:pack['head'+str(k)]=info;pack['vectors'+str(k)]=xy
    def change(a,ids,alt=0):
        cols=[P.units.index(k)for k in ids]
        return (a[:,cols]-alt)@down[:,cols].T
    results=collections.defaultdict(list)
    def record(a):
        for k,x in score(a,w).items():results[k].append(x)
    for branch in P.branch:record(branch)
    # All readouts use the replayed natural path for the same reference.
    x=P.branch[0];clean=Z[0]
    ctrl=[3359,3024]
    for g in [G8,ctrl,P.g[8],[u for u in P.g[8]if u not in G8],[11873],[1978]]:
        record(x-change(clean,g))
    for u in G8:record(x-2*change(clean,[u]))
    for alt in [t.nn.functional.silu(gpu(lock['gate']))*up,t.nn.functional.silu(gate)*gpu(lock['up'])]:
        record(x-change(clean,G8,alt))
    gateB=t.cat(P.gates,1);upB=t.cat(P.ups,1)
    assert (t.nn.functional.silu(gateB)*upB-Z[:,:,P.pick]).abs().max()<.001
    pack.update(branchGate=cpu(gateB),branchUp=cpu(upB))
    for k in [2,4,6]:
        for alt in [t.nn.functional.silu(gateB[0])*upB[k],t.nn.functional.silu(gateB[k])*upB[0]]:
            record(P.branch[k]-change(Z[k],G8,alt))
        for g in [G8,ctrl,[11873],[1978]]:record(P.branch[k]+change(clean-Z[k],g))
    result={k:np.stack(a,1)for k,a in results.items()}
    assert len(arms)==result['ids'].shape[1] and np.array_equal(result['ids'][:,0],result['ids'][:,1])
    bad=np.flatnonzero(result['ids'][:,0,0]!=natural['ids'][:,0])
    drift=abs(result['option'][:,0]-natural['option']).max()
    assert len(bad)<P.n*.01 and drift<.03,(bad,drift)
    D=(w[sum(s.cols,[])]*s.net.model.norm.weight)@down[:,P.pick]
    np.savez(out,**pack,**result,changed=bad,maxerr=drift,direct=cpu(D))
    s.log(f'rows {start}+512 sealed',frac(36))
def runrole(doc):
    d=read(R/'role_input.json');d['groups']=doc['groups'];lock=read(R/'main/lock.json')
    assert lock['arms']==arms
    for i in [0,512]:work(d,i,lock)
if __name__=='__main__':run(runrole,'role')
