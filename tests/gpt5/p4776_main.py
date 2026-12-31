"""P4776 native writer screen, factorial contrasts and causal recomputation."""
from p4775_resume import Data
import p4772_main as lib,p4772_run as runtime
from p4772_main import s,t,ar,gpu,cpu,last,score,fwd
from p4776_panel import *
lib.R=runtime.R=R;lib.G8=anchor
arms=['clean','noop','offH','offM','offHM','peerH','peerM','peerHM','reverseH','reverseM','reverseHM',
      'restoreH','restoreM','restoreHM','other','wrong','otherPos','otherLabel','otherRole','otherAnswer',
      'state14','state21','state14H','state14M','state14HM','state14Other','state14Wrong','state14Peer']
N=len(arms);j=arms.index
def indices(n):
    a=ar(n);m=(a%6)//2;slot=a//6
    alt=slot*6+gpu([2,0,0])[m]+a%2
    return {'other':alt,'wrong':alt^1,'otherPos':((slot^7)*6+alt%6)^1,
      'otherLabel':(slot^4)*6+alt%6,'otherRole':(slot^2)*6+alt%6,'otherAnswer':(slot^1)*6+alt%6}
def record_layer(b,l,D):
    taps=[];buf=collections.defaultdict(list)
    def watch(key,post=False):
        def fn(mod,args,y):
            v=y if post else args[0];start=sum(len(a)for a in buf[key])
            buf[key].append(v[ar(len(v)),D.p[start:start+len(v)]].clone())
        return fn
    if 14<=l<=20 or l in [21,28]:
        taps.append(b.self_attn.o_proj.register_forward_hook(watch('H')))
    if 14<=l<=20:
        for k,key,post in [('down_proj','M',False),('up_proj','U',True),('gate_proj','G',True)]:
            taps.append(getattr(b.mlp,k).register_forward_hook(watch(key,post)))
    try:kv,info=fwd(b,l,D)
    finally:
        for h in taps:h.remove()
    return kv,info,{k:t.cat(v)for k,v in buf.items()}
def features(z,w,k,signs):
    # Norm in residual space, using the exact Gram of each head's columns.
    n=len(z);a=z.view(n,32,128)if k=='H'else z
    if k=='H':
        cols=w.T.reshape(32,128,-1);G=cols@cols.transpose(1,2)
        b=t.bmm(a.transpose(0,1),G).transpose(0,1)
        inner=lambda x,y:(x*y).sum(-1)
    else:
        b=a*w.square().sum(0);inner=lambda x,y:x*y
    norm=inner(a,b).clamp_min(0).mean(0).sqrt()
    x=(a[::2]-a[1::2]).reshape(-1,3,*a.shape[1:])
    y=(b[::2]-b[1::2]).reshape_as(x)
    cross=inner(x[:,0],y[:,1]).mean(0)
    pairs=t.stack([inner(x[:,p],y[:,q]).mean(0)for p,q in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]])
    # Within-pair signed factorial effects, holding the other selected factors balanced.
    shape=(n//48,16,3,-1)
    def effects(x):
        cells=x.reshape(n//48,8,3,2,-1).transpose(2,3).reshape(shape)
        return t.einsum('fc,bcte->bfte',signs,cells)/16
    X=effects(a).reshape(n//48,len(signs),3,*a.shape[1:])
    Y=effects(b).reshape_as(X)
    return {'norm':cpu(norm),'cross':cpu(cross),'pair':cpu(pairs),'effects':cpu(inner(X,Y).mean(0))}
def lock(metrics,k):
    rank=np.argsort(-metrics['cross']);n=1 if k=='H'else 8
    choice=rank[:n].tolist();peer=[];r=metrics['norm']
    for h in choice:
        peer.append(next(int(u)for u in np.argsort(abs(r-r[h])) if u not in choice+peer))
    return [choice,peer]
def columns(x,k):
    return [h*128+i for h in x for i in range(128)]if k=='H'else x
def prepare(b,buf,k,F,D,pack,l):
    sel,peer=F[str(l)][k];X=gpu(columns(sel,k));C=gpu(columns(peer,k))
    mod=b.self_attn.o_proj if k=='H'else b.mlp.down_proj
    W=mod.weight[:,X];U=mod.weight[:,C]
    a=buf[k][:,X];c=buf[k][:,C]
    y=a@W.T;z=c@U.T
    amp=y.norm(dim=1,keepdim=True);pamp=z.norm(dim=1,keepdim=True)
    scale=amp/pamp.clamp_min(1.e-12)
    assert t.allclose((z*scale).norm(dim=1,keepdim=True),amp,atol=.001,rtol=.001)
    pack[f'{l}{k}amp']=cpu(t.cat([amp,pamp,scale],1))
    pack[f'{l}{k}']=cpu(a)
    if k=='M':
        for key in ['G','U']:pack[str(l)+key]=cpu(buf[key][:,X])
    return mod,X,C,a,c,scale
def do_layer(b,l,D,kv,targets,pack):
    watched=collections.defaultdict(list)
    for ids in D.q.split(10):
        nn=len(ids);ii=ids.repeat(N);taps=[]
        def intervene(k,X,C,orig,peer,scale):
            def fn(mod,args):
                x=args[0].view(N,nn,-1).clone()
                assert (x[0][:,X]-orig[ids]).abs().max()<.003
                for end in [k,'HM']:
                    x[j('off'+end)][:,X]=0
                    x[j('peer'+end)][:,C]-=peer[ids]*scale[ids]
                    x[j('reverse'+end)][:,X]=orig[ids^1]
                for end in ['H','M','HM']:
                    x[j('restore'+end)][:,X]=orig[ids if k in end else ids^1]
                    if k in end:x[j('state14'+end)][:,X]=orig[ids]
                for key,idx in D.donors.items():x[j(key)][:,X]=orig[idx[ids]]
                for key,op in [('state14Other','other'),('state14Wrong','wrong')]:x[j(key)][:,X]=orig[D.donors[op][ids]]
                x[j('state14Peer')][:,C]=peer[ids]
                return (x.reshape_as(args[0]),)
            return fn
        for k,(mod,*args) in targets.items():taps.append(mod.register_forward_pre_hook(intervene(k,*args)))
        def capture(key,col,post=False):
            def fn(mod,args,y):
                x=y if post else args[0];watched[key].append(x.reshape(N,nn,-1)[:,:,col].clone())
            return fn
        if l in [21,28]:
            h=15 if l==21 else 0;taps.append(b.self_attn.o_proj.register_forward_hook(capture('edge'+str(l),slice(h*128,h*128+128))))
        if l==31:
            for mod,key,post in [('gate_proj','gate',True),('up_proj','up',True),('down_proj','z',False)]:
                taps.append(getattr(b.mlp,mod).register_forward_hook(capture(key,anchor,post)))
        try:D.last[:,ids]=last(b,D.last[:,ids].flatten(0,1),tuple(v[ii]for v in kv),D.p[ii]).view(N,nn,-1)
        finally:
            for h in taps:h.remove()
    for k,v in watched.items():pack[k]=cpu(t.cat(v,1))
def work(doc,start,F):
    check_write(R,6<<30);n=384;D=Data(doc,start,n);D.units=anchor;D.donors=indices(n)
    signs=gpu(np.array(doc['signs'],np.float32))
    pack={};new={};path=M/f'part{start}.npz'
    def progress(t0):return min(99,int(100*(start+n*t0/35)/len(doc['seq'])))
    for l in range(32):
        v=D.get()
        if l==14 and F:
            D.last=v[None].repeat(N,1,1);D.last[j('state14')]=v[D.q^1];D.last[j('state14H'):]=v[D.q^1]
        if l in [14,21]:
            pack['hs'+str(l)]=cpu(v)
            if l==21 and F:D.last[j('state21')]=v[D.q^1]
        with s.layers(l)as(b,):
            kv,info,buf=record_layer(b,l,D)
            targets={}
            if 14<=l<=20:
                new[str(l)]={}
                for k,w in [('H',b.self_attn.o_proj.weight),('M',b.mlp.down_proj.weight)]:
                    m=features(buf[k],w,k,signs)
                    for name,z in m.items():pack[str(l)+k+name]=z
                    if not F:new[str(l)][k]=lock(m,k)
                    else:targets[k]=prepare(b,buf,k,F,D,pack,l)
                pack[str(l)+'natural']=cpu(t.stack([info['attn'],D.get()-v-info['attn']]))
            if l>=14 and F:
                do_layer(b,l,D,kv,targets,pack)
                if l<21:
                    true=D.get();rel=true[D.q^1]-true;change=D.last-true
                    pack[str(l)+'drift']=cpu(t.stack([change.norm(dim=-1),(change*rel).sum(-1),rel.square().sum(-1).expand(N,-1)],2))
                    if l==20:
                        assert (D.last[j('restoreHM')]-true).abs().max()<.02
            del kv,buf,targets
        if l%4==3:s.log(f'{start}+{n} B{l}',progress(l+1))
    w=s.load('lm_head.weight');ref=score(D.get(),w)
    pack.update({'orig_'+k:v for k,v in ref.items()});pack['natZ']=cpu(info['z'])
    if not F:
        np.savez(path,**pack);new.update(arms=arms,freeze=time.strftime('%F %T'),sha=sha(path))
        write(M/'lock.json',new);s.log('frozen '+str([new[str(l)]['H']for l in range(14,21)]),progress(35));return new
    results=[score(y,w)for y in D.last]
    for k in ref:pack[k]=np.stack([v[k]for v in results],1)
    for k in ['clean','noop','restoreHM']:
        e=abs(pack['option'][:,j(k)]-ref['option']).max();pack['error'+k]=e
        assert e<.03 and np.array_equal(pack['ids'][:,j(k),0],ref['ids'][:,0]),(k,e)
    assert np.max(abs(pack['natZ']-pack['z'][0]))<.002
    np.savez(path,**pack);s.log(f'{start}+{n} verified',progress(35))
def main(doc):
    F=work(doc,0,None)
    for i in range(384,len(doc['seq']),384):work(doc,i,F)
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'seal.json').exists()
        doc=read(R/'llama.json');rows=read(R/'rows.json')
        design=np.array([[1-2*rows[p*6+b][k]for k in ['pos','label','role','target']]for p in range(8)for b in range(2)])
        # Row order in features uses factor-cell-major, then expression.
        signs=np.stack([np.prod(design[:,[j for j in range(4)if m>>j&1]],axis=1) for m in range(16)])
        assert np.array_equal(signs@signs.T,16*np.eye(16))
        doc['signs']=signs.tolist();write(R/'llama.json',doc)
        fs=[src/'p4776_main.py',src/'p4776_panel.py',R/'llama.json',R/'rows.json',R/'verified.json',R/'protocol.md',parent/'final.json',parent/'seal.json',parent/'run2_seal.json',base/'p4775/llama.json']
        fs+=[ROOT/k for c in ['seal.json','run2_seal.json'] for k in read(parent/c) if k.endswith('.py')]
        write(R/'seal.json',{str(k.relative_to(ROOT)):sha(k)for k in fs})
    else:runtime.run(main,'main')
