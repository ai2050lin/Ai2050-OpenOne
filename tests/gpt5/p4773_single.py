"""Post-selection single-neuron causal check on replay and changed X/Y. Frozen group predictor."""
from p4773_main import *
F=read(R/'main/lock.json')
names=['clean','joint','off','ctlOff','restore','ctlRestore','other15','predict','only7212','without7212','negative','mean']
def material():
    q=read(old/'transfer_input.json')
    d=read(R/'llama.json');r=read(R/'rows.json')
    ret=dict(seq=[],rows=[],reg=[])
    for v,x in [(d,r),(q,q['rows'])]:
        for i,item in enumerate(x):
            if (x is r and (item['train'] or item['task']!='replay'))or (x is not r and item['domain']=='transport'):continue
            ret['rows'].append(dict(item,sourceRow=i,origin='replay'if x is r else 'transfer'))
            for k in ['seq','reg']:ret[k].append(v[k][i])
    assert len(ret['seq'])==1248 and F['units'][9]==7212 and F['units'][25]==3575
    assert not (R/'single_seal.json').exists()
    write(R/'single_input.json',ret)
    files=[src/'p4773_single.py',R/'single_input.json',R/'single_protocol.md',R/'main/lock.json',R/'diagnostic.json',old/'transfer_input.json']
    write(R/'single_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
def process(d,begin,n):
    check_write(R,5<<30)
    x,p=orig.runner.inputs(d['seq'][begin:begin+n]);ix=ar(n);ids=F['units'];buf=collections.defaultdict(list)
    for l in range(32):
        with s.layers(l)as(b,):
            if l==23:y=x[ix,p][None].repeat(2,1,1)
            kv=step(b,x,s.rot,s.W if l>=23 else None)
            if l>=23:
                for take in ix.split(48):
                    extra=[];mask=take.repeat(2)
                    def head(m,args):
                        t0=args[0].reshape(2,len(take),32,128).clone()
                        t0[1,:,13 if l==23 else 12]=0
                        return (t0.view_as(args[0]),)
                    def store(key,inp=False):
                        def store0(m,args,out):
                            a=args[0]if inp else out
                            buf[key].append(a.view(2,len(take),-1)[:,:,ids].clone())
                        return store0
                    if l in [23,30]:extra.append(b.self_attn.o_proj.register_forward_pre_hook(head))
                    if l==31:
                        extra.extend([b.mlp.down_proj.register_forward_hook(store('z',True)),b.mlp.gate_proj.register_forward_hook(store('g')),b.mlp.up_proj.register_forward_hook(store('u'))])
                        down=b.mlp.down_proj.weight[:,ids].clone()
                    try:y[:,take]=last(b,y[:,take].reshape(-1,s.H),tuple(h[mask]for h in kv),p[mask]).reshape(2,len(take),-1)
                    finally:
                        for o in extra:o.remove()
            del kv
        if l%4==3:s.log(f'{begin}+{n} B{l}',int(100*(begin+n*(l+1)/36)/1248))
    pack={k:cpu(t.cat(v,1))for k,v in buf.items()}
    assert abs(pack['g']/(1+np.exp(-pack['g']))*pack['u']-pack['z']).max()<.001
    f=F['fit'];a=pack['z'][1];pack['prediction']=((a-f['mu'])/f['scale']@np.array(f['beta'])+f['average']).astype('float32')
    z=gpu(pack['z']);dz=z[0]-z[1];pred=gpu(pack['prediction'])
    D=down.T;w=s.load('lm_head.weight');ref=score(x[ix,p],w)
    arms=[y[0],y[1],y[0]-z[0,:,9:10]@D[9:10],y[0]-z[0,:,25:26]@D[25:26],
          y[1]+dz[:,9:10]@D[9:10],y[1]+dz[:,25:26]@D[25:26],y[1]+dz[:,10:25]@D[10:25],
          y[1]+pred@D[9:25],y[1]+pred[:,:1]@D[9:10],y[1]+pred[:,1:]@D[10:25],y[1]-pred[:,:1]@D[9:10],y[1]+float(f['average'][0])*D[9]]
    scores=[score(r,w)for r in arms]
    assert len(names)==len(scores)
    pack.update({k:np.stack([o[k]for o in scores],1)for k in ref})
    pack['maxerr']=abs(pack['option'][:,0]-ref['option']).max()
    assert pack['maxerr']<.03 and np.array_equal(ref['ids'][:,0],pack['ids'][:,0,0])
    np.savez(s.out/f'part{begin}.npz',**pack)
def single(_):
    write(s.out/'arms.json',names)
    d=read(R/'single_input.json')
    for i,n in [(0,384),(384,384),(768,480)]:process(d,i,n)
if __name__=='__main__':
    if 'seal'in sys.argv:material()
    else:runtime.run(single,'single')
