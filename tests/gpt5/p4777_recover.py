"""P4777. Frozen writer groups and factorial cross-expression donors."""
from p4776_main import Data,lib,s,t,score,fwd,runtime,record_layer,prepare,ar,cpu,last
from p4777_panel import *
from p4776_main import prepare
M=R/"main3"
lib.R=runtime.R=R;lib.G8=anchor
# writer subset, layers, operation, expression donor offsets. Flips in order: topic, code.
def design():
    a={'clean':(14,20,'HM','none',0),'replay':(14,20,'HM','copy',0)}
    for tag,lo,hi in [('mid',15,18),('full',14,20)]:
        for k in ['H','M','HM']:
            for op in ['off','peer']:
                a[tag+op+k]=(lo,hi,k,op,0)
        a[tag+'rev']=(lo,hi,'HM','copy',1)
        for key,offset in [('00',2),('01',10),('10',11),('11',3),('10content',14),('11content',6)]:
            a[tag+key]=(lo,hi,'HM','copy',offset)
        for flag in [0,1]:a[tag+'direct'+str(flag)]=(lo,hi,'HM','transfer',flag)
    for k in ['H','M']:
        for key,offset in [('00',2),('01',10),('10',11),('11',3)]:
            a['mid'+k+key]=(15,18,k,'copy',offset)
    for suffix,op,offset in [('damage','none',0),('peer','peerfix',0),('self','copy',0),('00','copy',2),('01','copy',10),('10','copy',11),('11','copy',3)]:
        a['early'+suffix]=(15,18,'HM',op,offset)
    return a
A=design();arms=list(A);N=len(A);j=arms.index
def source(row,op,offset):
    base=(row//24)*24;local=row%24
    # direct trials have no independently switchable code. Duplicate cells are not analysed.
    if op=='transfer':return base+(0 if local>=16 else 16)+(local%8^2^offset)
    return base+(local^(offset%8 if local>=16 else offset))
def branches(b,l,d,kv,targets,pack):
    taps=[];tracks=collections.defaultdict(list)
    for ids in d.q.split(4):
        n=len(ids);ii=ids.repeat(N)
        def modify(k,X,C,orig,peer,scale):
            def pre(mod,args):
                v=args[0].reshape(N,n,-1).clone()
                assert (v[0][:,X]-orig[ids]).abs().max()<.003
                for a,(lo,hi,g,op,offset)in enumerate(A.values()):
                    if not lo<=l<=hi or k not in g:continue
                    if op=='off':v[a][:,X]=0
                    elif op=='peer':v[a][:,C]-=peer[ids]*scale[ids]
                    elif op=='peerfix':v[a][:,C]=peer[ids]
                    elif op in ['copy','transfer']:v[a][:,X]=orig[d.src[a,ids]]
                return (v.reshape_as(args[0]),)
            return pre
        for k,(mod,*rest)in targets.items():taps.append(mod.register_forward_pre_hook(modify(k,*rest)))
        def keep(key,col,after=False):
            def fn(mod,args,y):
                z=y if after else args[0]
                tracks[key].append(z.reshape(N,n,-1)[:,:,col].clone())
            return fn
        if l in [21,28]:
            h=15 if l==21 else 0
            taps.append(b.self_attn.o_proj.register_forward_hook(keep('edge'+str(l),slice(h*128,h*128+128))))
        if l==31:
            for m,k,p in [('down_proj','z',False),('gate_proj','gate',True),('up_proj','up',True)]:taps.append(getattr(b.mlp,m).register_forward_hook(keep(k,anchor,p)))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(v[ii]for v in kv),d.p[ii]).view(N,n,-1)
        finally:
            for h in taps:h.remove()
            taps.clear()
    for key,v in tracks.items():pack[key]=cpu(t.cat(v,1))

def main(doc):
    F=read(prev/'main/lock.json');write(M/'arms.json',A)
    for start in range(384,len(doc['seq']),384):
        check_write(R,6<<30);n=384;d=Data(doc,start,n);d.units=anchor;pack={}
        d.src=t.tensor([[source(r,op,k)for r in range(n)]for _,_,_,op,k in A.values()],device='cuda')
        pack['source']=cpu(d.src)+start
        for l in range(32):
            v=d.get()
            if l==14:
                d.last=v[None].repeat(N,1,1)
                d.last[j('earlydamage'):]=v[d.q^1]
            if l in [8,14,15,16,17,18,19,20,21,24,28,31]:pack['hs'+str(l)]=cpu(v)
            with s.layers(l)as(b,):
                kv,info,buf=record_layer(b,l,d);targets={}
                if 14<=l<=20:
                    for k in ['H','M']:
                        z=prepare(b,buf,k,F,d,pack,l);targets[k]=z
                        mod,X,_,a,_,_=z
                        pack[str(l)+k+'write']=cpu(a@mod.weight[:,X].T)
                if l>=14:
                    branches(b,l,d,kv,targets,pack)
                    if l in (18,20):
                        ref=d.get();delta=ref[d.q^1]-ref;shift=d.last-ref
                        pack[f'shift{l}']=cpu(t.stack([(shift*delta).sum(-1),delta.square().sum(-1).expand(N,-1),shift.square().sum(-1)],-1))
                del targets,kv,buf
            if l%4==3:s.log(f'{start}+384 B{l}',int(100*(start+n*(l+1)/34)/len(doc['seq'])))
        t.cuda.empty_cache()
        w=s.load('lm_head.weight');ref=score(d.get(),w);out=[score(y,w)for y in d.last];del w
        for k in ref:
            pack['orig_'+k]=ref[k]
            pack[k]=np.stack([z[k]for z in out],1)
        for k in ['clean','replay']:
            err=abs(pack['option'][:,j(k)]-ref['option']).max()
            assert err<.03 and np.array_equal(pack['ids'][:,j(k),0],ref['ids'][:,0]),(k,err)
        assert np.max(abs(cpu(info['z'])-pack['z'][0]))<.002
        np.savez(M/f'part{start}.npz',**pack)
        del d,pack
        t.cuda.empty_cache()
        s.log(f'batch {start+384} verified',int(100*(start+384)/len(doc['seq'])))
if __name__=='__main__':
    assert not (R/'main3_seal.json').exists()
    files=[src/'p4777_recover.py',R/'seal.json',R/'main2_seal.json',*(R/'main2').iterdir()]
    write(R/'main3_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    runtime.run(main,'main3')
