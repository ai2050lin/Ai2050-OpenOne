"""P4778. Manipulate only frozen last-position writers. Keep prefix caches unchanged."""
from p4778_panel import *
from p4776_main import Data,lib,s,t,score,runtime,record_layer,prepare,ar,cpu,last
M=R/'diagnostic'
runtime.R=lib.R=R;lib.G8=anchor
target=10857;peer=2496
A={'clean':{},'replay':dict(lo=14,hi=20,xor=0)}
for g in ('15','17','both'):
    A[g]=dict(cut=g);A[g+'ctl']=dict(ctl=g)
    for u in ['G','U','GU','equal','wrong']:A[g+u]=dict(cut=g,fix=u)
for k,f in [('17self','lock'),('17peer','control')]:A['15to'+k]=dict(cut='15',via=f)
for u in ['zero','zeroCtl','reverse']:A[u]=dict(fix=u)
for u in ['cross','crossBad','anti','other']:A['both'+u]=dict(cut='both',fix=u)
for win,lo,hi in [('mid',15,18),('left',14,18),('right',15,20),('full',14,20)]:
    for key,bits in [('00',2),('01',10),('10',11),('11',3)]:
        A[win+key]=dict(lo=lo,hi=hi,xor=bits)
arms=list(A);j=arms.index;N=len(A)
def branches(b,l,d,kv,targets,pack,buf):
    tracks=collections.defaultdict(list)
    if l==18:
        W=b.mlp.down_proj.weight
        ratio=W[:,target].norm()/W[:,peer].norm()
        pack['ratio']=cpu(ratio.reshape(1))
    for ids in d.q.split(4):
        n=len(ids);ii=ids.repeat(N);taps=[];pre={}
        def modify(k,X,C,orig,matched,scale):
            def fn(mod,args):
                v=args[0].reshape(N,n,-1).clone()
                assert (v[0][:,X]-orig[ids]).abs().max()<.003
                if k=='H' and l==17:tracks['enter17'].append(v[:,:,X].clone())
                if k=='M' and l==18:
                    g=pre['gate'];u=pre['up']
                    z=v[:,:,target].clone();tracks['before'].append(z)
                    natural=orig[ids,0]
                    diff=natural-z[j('both')]
                    sign=t.where(matched[ids,0]>=v[j('both'),:,peer],1.,-1.)
                    force=t.nn.functional.silu
                    tracks['peerBefore'].append(v[:,:,peer].clone())
                for a,desc in enumerate(A.values()):
                    if desc.get('lo',99)<=l<=desc.get('hi',-1):
                        v[a][:,X]=orig[ids^desc['xor']]
                    if k=='H' and l in (15,17):
                        if desc.get('cut') in (str(l),'both'):v[a][:,X]=0
                        if desc.get('ctl') in (str(l),'both'):v[a][:,C]-=matched[ids]*scale[ids]
                        if l==17 and desc.get('via')=='lock':v[a][:,X]=orig[ids]
                        if l==17 and desc.get('via')=='control':v[a][:,C]=matched[ids]
                    if k=='M' and l==18:
                        action=desc.get('fix')
                        if action=='G':v[a,:,target]=force(g[0])*u[a]
                        if action=='U':v[a,:,target]=force(g[a])*u[0]
                        if action=='GU':v[a,:,target]=natural
                        if action=='equal':v[a,:,peer]+=sign_for(matched[ids,0]-v[a,:,peer])*ratio*(natural-z[a]).abs()
                        if action=='anti':v[a,:,peer]-=sign*ratio*diff.abs()
                        if action=='other':v[a,:,peer]=matched[ids,0]
                        if action=='zero':v[a,:,target]=0
                        if action=='zeroCtl':v[a,:,peer]-=sign_for(matched[ids,0])*ratio*natural.abs()
                        for name,off in [('wrong',8),('reverse',1),('cross',2),('crossBad',10)]:
                            if action==name:v[a,:,target]=orig[ids^off,0]
                if k=='M' and l==18:
                    tracks['applied'].append(v[:,:,target].clone());tracks['peerAfter'].append(v[:,:,peer].clone())
                return (v.reshape_as(args[0]),)
            return fn
        def sign_for(v):return t.where(v>=0,1.,-1.)
        def watch(key,col,after=False):
            def fn(mod,args,y):
                r=y if after else args[0]
                v=r.reshape(N,n,-1)[:,:,col].clone()
                tracks[key].append(v);pre[key]=v
            return fn
        for k,(mod,*rest) in targets.items():taps.append(mod.register_forward_pre_hook(modify(k,*rest)))
        if l==18:
            for k in ['gate','up']:taps.append(getattr(b.mlp,k+'_proj').register_forward_hook(watch(k,target,True)))
        if l in [21,28]:
            h=15 if l==21 else 0
            taps.append(b.self_attn.o_proj.register_forward_hook(watch('edge'+str(l),slice(h*128,h*128+128))))
        if l==31:
            for m,k,p in [('down_proj','z31',False),('gate_proj','gate31',True),('up_proj','up31',True)]:
                taps.append(getattr(b.mlp,m).register_forward_hook(watch(k,anchor,p)))
        try:d.last[:,ids]=last(b,d.last[:,ids].flatten(0,1),tuple(v[ii]for v in kv),d.p[ii]).reshape(N,n,-1)
        finally:
            for h in taps:h.remove()
    for key,v in tracks.items():pack[key]=cpu(t.cat(v,1))

def main(doc):
    F=read(prev/'main/lock.json');write(M/'arms.json',A)
    assert F['18']['M'][0][0]==target and F['18']['M'][1][0]==peer
    assert F['15']['H'][0]==[8]and F['17']['H'][0]==[24]
    n=256
    for start in range(1792,len(doc['seq']),n):
        check_write(R,6<<30);d=Data(doc,start,n);d.units=anchor;pack={}
        for l in range(32):
            if l==14:d.last=d.get()[None].repeat(N,1,1)
            with s.layers(l)as(b,):
                kv,info,buf=record_layer(b,l,d);targets={}
                if 14<=l<=20:
                    for k in ['H','M']:targets[k]=prepare(b,buf,k,F,d,pack,l)
                if l>=14:
                    branches(b,l,d,kv,targets,pack,buf)
                del targets,kv,buf
            if l%4==3:s.log(f'{start}+{n} B{l}',int(100*(start+n*(l+1)/34)/len(doc['seq'])))
        t.cuda.empty_cache()
        w=s.load('lm_head.weight');ref=score(d.get(),w);out=[score(y,w)for y in d.last];del w
        for k in ref:
            pack['orig_'+k]=ref[k]
            pack[k]=np.stack([z[k]for z in out],1)
        diagnostic={}
        for k in ['clean','replay']:
            e=abs(pack['option'][:,j(k)]-ref['option']).max()
            bad=np.flatnonzero(pack['ids'][:,j(k),0]!=ref['ids'][:,0])
            diagnostic[k]=dict(error=float(e),bad=(bad+start).tolist(),passAll=bool(e<.03 and not len(bad)))
            print(k,diagnostic[k],flush=True)
            assert e<.03
        write(M/'status.json',diagnostic)
        assert np.max(abs(cpu(info['z'])-pack['z31'][0]))<.002
        assert abs(pack['before']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
        for g in ['15','17','both']:
            assert np.allclose(abs(pack['peerAfter'][j(g+'equal')]-pack['peerBefore'][j(g+'equal')]),
                pack['ratio']*abs(pack['18M'][:,0]-pack['before'][j(g+'equal')]),atol=.001,rtol=.001)
        np.savez(M/f'part{start}.npz',**pack)
        del d,pack,out
        t.cuda.empty_cache()
        s.log(f'batch {start+n} diagnostic only',int(100*(start+n)/len(doc['seq'])))
if __name__=='__main__':
    assert not (R/'diagnostic_seal.json').exists()
    fs=[src/'p4778_diagnostic.py',R/'seal.json',R/'diagnostic.md',*(R/'main').iterdir()]
    write(R/'diagnostic_seal.json',{str(k.relative_to(ROOT)):sha(k)for k in fs})
    runtime.run(main,'diagnostic')
