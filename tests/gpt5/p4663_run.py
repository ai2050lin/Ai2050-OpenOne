"""Interventions on natural K/V and B13 last-position components."""
from p4663_map import *
import sys
from p4609_panel import check_write

windows=[(0,7),(8,12),(13,13)]
edits=['head','headControl','product','productControl','joint','jointControl',
       'self','same','other','gateSame','upSame','gateOther','upOther','headSame','productSame']

def kv_swap(layer,x,panel,kv,donor,mode):
    for i in range(0,len(x),48):
        sl=slice(i,i+48)
        hooks=[]
        for name,z,mod in zip('KV',kv,[layer.self_attn.k_proj,layer.self_attn.v_proj]):
            if name in mode:
                def swap(module,args,value,z=z):
                    return t.where(panel.span[panel.rec[sl],:,None],z[donor[sl]],value)
                hooks.append(mod.register_forward_hook(swap))
        try:x[sl].copy_(s.block(layer,x[sl]))
        finally:
            for hook in hooks:hook.remove()

def component_tests(layer,x,panel,fields):
    bank={name:v[:,1] for name,v in fields.items()}
    means={k:panel.average(v) for k,v in bank.items() if k in panel.candidates}
    states={}
    scales={}
    for test in edits:
        y=x.clone()
        control=test.endswith('Control')
        for i in range(0,len(x),48):
            sl=slice(i,i+48)
            rec=panel.rec[sl]
            row=t.arange(len(rec),device='cuda')
            pos=panel.last[rec]
            hooks=[]
            for name,proj in [('head',layer.self_attn.o_proj),('product',layer.mlp.down_proj)]:
                if test.removesuffix('Control') in ('head','product') and not test.startswith(name):continue
                chosen,active=panel.candidates[name]
                ids=active if control else chosen
                def change(mod,args,key=name,sel=ids,top=chosen):
                    z=args[0]
                    orig=z[row,pos]
                    ref=means[key][sl]
                    new=ref[:,sel]
                    if control:
                        def size(ix):
                            return ((orig[:,ix]-ref[:,ix])@mod.weight[:,ix].T).norm(dim=1,keepdim=True)
                        scale=size(top)/size(sel).clamp_min(1e-12)
                        scales.setdefault(test+'_'+key,[]).append(scale.cpu().numpy())
                        new=orig[:,sel]+scale*(new-orig[:,sel])
                    elif test in ('same','other','self'):
                        donor={'same':panel.same[sl],'other':panel.other[sl],'self':rec}[test]
                        new=bank[key][donor][:,sel]
                    elif test==key+'Same':
                        new=bank[key][panel.same[sl]][:,sel]
                    elif key=='product' and test.startswith(('gate','up')):
                        donor=panel.same[sl] if test.endswith('Same') else panel.other[sl]
                        # Hold the other branch at the recipient value under the head ablation.
                        # gate/up are captured at this actual working point below.
                        new=(bank['gate'][donor][:,sel]*local['up'][:,sel] if test.startswith('gate')
                             else local['gate'][:,sel]*bank['up'][donor][:,sel])
                    out=z.clone()
                    out[row[:,None],pos[:,None],sel[None,:]]=new
                    return (out,)
                hooks.append(proj.register_forward_pre_hook(change))
            local={}
            def read_gate(m,args,v):local['gate']=layer.mlp.act_fn(v[row,pos])
            def read_up(m,args,v):local['up']=v[row,pos]
            def read_joint(m,args,v):
                gate,local['up']=v[row,pos].chunk(2,-1)
                local['gate']=layer.mlp.activation_fn(gate)
            if test.startswith(('gate','up')) and s.tag=='glm':
                hooks.append(layer.mlp.gate_up_proj.register_forward_hook(read_joint))
            elif test.startswith(('gate','up')):
                hooks.extend([layer.mlp.gate_proj.register_forward_hook(read_gate),
                              layer.mlp.up_proj.register_forward_hook(read_up)])
            try:y[sl].copy_(s.block(layer,x[sl]))
            finally:
                for hook in hooks:hook.remove()
        states[test]=y
    np.savez(s.out/'scales.npz',**{k:np.concatenate(v) for k,v in scales.items()})
    return states

@t.no_grad()
def run():
    s.init_scores()
    panel=Panel()
    panel.save_state(panel.x,0)
    arms={}
    n=len(panel.rec)
    def end(x):return x[t.arange(n),panel.last[panel.rec]]
    for k in range(20):
        with s.layers(k) as (layer,):
            for lo,hi in windows:
                if k==lo:
                    for d in ['same','other']:
                        for mode in ('K','V','KV'):
                            arms[f'B{lo}_{d}_{mode}']=panel.x[panel.rec].clone()
            if k==13:
                before={key:end(x) for key,x in arms.items()}
                seed=panel.x[panel.rec]
            fields,keys,values=capture(panel,layer,k)
            panel.save_state(panel.x,k+1)
            if k<=13:
                for key,x in arms.items():
                    window,d,mode=key.split('_')
                    if any(lo==int(window[1:]) and lo<=k<=hi for lo,hi in windows):
                        kv_swap(layer,x,panel,(keys,values),getattr(panel,d),mode)
                    else:
                        for chunk in x.split(48):chunk.copy_(s.block(layer,chunk))
            if k==13:
                arms.update(component_tests(layer,seed,panel,fields))
                base=end(seed)
                writes={key:end(x)-before.get(key,base) for key,x in arms.items()}
                writes['natural']=end(panel.x[panel.rec])-base
                writes['reference_all']=panel.reference
                np.savez(s.out/'writes.npz',**{key:v.cpu().numpy() for key,v in writes.items()})
                names=list(arms)
                batch=t.cat(list(arms.values()))
                arms.clear()
                del x,writes,before
            if k>13:
                for chunk in batch.split(48):chunk.copy_(s.block(layer,chunk))
            del fields,keys,values
        s.log('atlas B'+str(k),int(2+2.2*k))
    check_write(s.out,3<<30)
    for label,values in panel.storage.items():
        np.save(s.out/(label+'.npy'),np.stack(values))
    panel.storage.clear()
    for k in range(20,40):
        with s.layers(k) as (layer,):
            for data in (panel.x,batch):
                for chunk in data.split(48):chunk.copy_(s.block(layer,chunk))
        if k%2==1:s.log('suffix B'+str(k),int(47+2.5*(k-19)))
    natural=s.score(panel.x,panel.last)
    panel.replay('scores',natural)
    answer=s.score(batch,panel.last[panel.rec].repeat(len(names))).reshape(len(names),n,11)
    assert t.isfinite(answer).all()
    assert (answer[names.index('self')]-natural[panel.rec]).abs().max()<.005
    np.savez(s.out/'scores.npz',natural=natural.cpu().numpy(),**dict(zip(names,answer.cpu().numpy())))

if __name__=='__main__':
    runner.B=B
    if sys.argv[1]=='freeze':
        files=read(B/'sources.json')
        for path in [B/'sources.json',B/'protocol.md',Path(__file__),Path(__file__).with_name('p4663_map.py')]:
            files[str(path.relative_to(ROOT))]=sha(path)
        write(B/'seal.json',files)
    else:
        for name,h in read(B/'seal.json').items():
            if 'model-' not in name:assert sha(ROOT/name)==h,name
        runner.start(run)
