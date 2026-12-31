"""P4779. Manipulate only frozen last-position writers. Keep prefix caches unchanged."""
from p4779_panel import *
from p4776_main import Data,lib,s,t,score,runtime,record_layer,prepare,ar,cpu,last
M=R/'main3';runtime.R=lib.R=R;lib.G8=anchor
target=10857;peer=2496
A={'clean':{},'replay':dict(lo=14,hi=20,xor=0)}
for mask in range(1,8):A['off'+str(mask)]=dict(mask=mask)
A['control']=dict(ctl='both');A['ctl15']=dict(ctl='15');A['ctl17']=dict(ctl='17')
for k,f in [('24','lock'),('27','control'),('pair','pair')]:A['back'+k]=dict(mask=1,via=f)
for u in ['G','U','GU','equal','wrong','order','topic','anti']:A['fix'+u]=dict(mask=3,fix=u)
for mask in [1,2,4,5,7]:A[f'save{mask}']=dict(mask=mask,fix='GU')
for win,lo,hi in [('mid',15,18),('tail',19,20),('b19',19,19),('b20',20,20),('joint',15,20)]:
    for key,bits in [('00',2),('01',6),('10',7),('11',3)]:
        A[win+key]=dict(lo=lo,hi=hi,xor=bits)
arms=list(A);j=arms.index;N=len(A)
def branches(b,l,d,kv,targets,pack,buf,vec):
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
                if k=='H' and l==17:
                    for c,h in [(X,'24'),(C,'27')]:tracks['enter'+h].append(v[:2,:,c].clone())
                if k=='M' and l==18:
                    g=pre['gate'];u=pre['up']
                    z=v[:,:,target].clone();tracks['before'].append(z)
                    natural=orig[ids,0]
                    diff=natural-z[j('off3')]
                    sign=t.where(matched[ids,0]>=v[j('off3'),:,peer],1.,-1.)
                    force=t.nn.functional.silu
                    tracks['peerBefore'].append(v[:,:,peer].clone())
                for a,desc in enumerate(A.values()):
                    if desc.get('lo',99)<=l<=desc.get('hi',-1):
                        v[a][:,X]=orig[ids^desc['xor']]
                    if k=='H' and l in (15,17):
                        if desc.get('mask',0)&(1 if l==15 else 2):v[a][:,X]=0
                        if l==17 and desc.get('mask',0)&4:v[a][:,C]=0
                        if desc.get('ctl') in (str(l),'both'):v[a][:,C]-=matched[ids]*scale[ids]
                        if l==17 and desc.get('via')in ('lock','pair'):v[a][:,X]=orig[ids]
                        if l==17 and desc.get('via')in ('control','pair'):v[a][:,C]=matched[ids]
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
                        for name,off in [('wrong',4),('order',8),('topic',5)]:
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
            def norms(mod,args):
                x=args[0].reshape(N,n,-1)
                tracks['numer'].append(x@vec)
                tracks['rms'].append((x.square().mean(-1)+mod.variance_epsilon).sqrt())
            taps.append(b.post_attention_layernorm.register_forward_pre_hook(norms))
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
    for start in range(0,len(doc['seq']),n):
        check_write(R,6<<30);d=Data(doc,start,n);d.units=anchor;pack={}
        vec=s.load('model.layers.18.mlp.up_proj.weight',t.tensor([target]))[0]*s.load('model.layers.18.post_attention_layernorm.weight')
        for l in range(32):
            if l==14:d.last=d.get()[None].repeat(N,1,1)
            with s.layers(l)as(b,):
                kv,info,buf=record_layer(b,l,d);targets={}
                if 14<=l<=20:
                    for k in ['H','M']:targets[k]=prepare(b,buf,k,F,d,pack,l)
                if l in (15,17):
                    mod,X,C,a,c,scale=targets['H']
                    for col,h in [(X,'8' if l==15 else '24'),(C,'21' if l==15 else '27')]:
                        w=vec@mod.weight[:,col]
                        pack['coef'+h]=cpu(w)
                        pack['proj'+h]=cpu(buf['H'][:,col]@w)
                if l>=14:
                    branches(b,l,d,kv,targets,pack,buf,vec)
                del targets,kv,buf
            if l%4==3:s.log(f'{start}+{n} B{l}',int(100*(start+n*(l+1)/34)/len(doc['seq'])))
        t.cuda.empty_cache()
        w=s.load('lm_head.weight');ref=score(d.get(),w);out=[score(y,w)for y in d.last];del w
        for k in ref:
            pack['orig_'+k]=ref[k]
            pack["lastRMS" if k=="rms" else k]=np.stack([z[k]for z in out],1)
        for k in ['clean','replay']:
            e=abs(pack['option'][:,j(k)]-ref['option']).max()
            bad=np.where(pack['ids'][:,j(k),0]!=ref['ids'][:,0])[0]
            pack[k+'Bad']=bad
            assert e<.03,(k,e)
            if len(bad):s.log('quarantine pairs '+str(start+bad),int(start/len(doc['seq'])*100))
        assert np.max(abs(cpu(info['z'])-pack['z31'][0]))<.002
        assert abs(pack['before']-pack['gate']/(1+np.exp(-pack['gate']))*pack['up']).max()<.002
        for g in ['fix']:
            assert np.allclose(abs(pack['peerAfter'][j(g+'equal')]-pack['peerBefore'][j(g+'equal')]),
                pack['ratio']*abs(pack['18M'][:,0]-pack['before'][j(g+'equal')]),atol=.001,rtol=.001)
        assert abs(pack['numer']/pack['rms']-pack['up']).max()<.002
        np.savez(M/f'part{start}.npz',**pack)
        del d,pack,out
        t.cuda.empty_cache()
        s.log(f'batch {start+n} verified',int(100*(start+n)/len(doc['seq'])))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'main3_seal.json').exists()
        write(R/'main3_seal.json',{str(k.relative_to(ROOT)):sha(k)for k in [src/'p4779_launch.py',R/'seal.json',R/'main2_seal.json',*(R/'main2').glob('*.*')]})
    else:runtime.run(main,'main3')
