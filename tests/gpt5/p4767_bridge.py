"""Mechanism diagnostic for the fixed discovery head, zero based. Fixed softmax weights for value source cuts."""
from p4767_path import *
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
labels=['BOS','object','rest','last']
conditions=['clean','off','sum','mlpOff','mlpOffHeadFixed','mlpFixedHeadChanged','mlpOffHeadOff']+['only'+a for a in labels]+['no'+a for a in labels]
def regions(d):
    rows,seq,_=design(d)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'));reg=[]
    for r,ids in zip(rows[D:],seq[D:]):
        z=tk.encode(r['text']);assert z.ids==ids
        x=r['text'].index(r['word']);end=x+len(r['word'])
        zone=[1 if hi>x and lo<end else 2 for lo,hi in z.offsets]
        zone[0]=0;zone[-1]=3
        assert 1 in zone
        reg.append(zone+[-1]*(24-len(zone)))
    return np.array(reg)
def inspect_path(d):
    rows,seq,_=design(d);x,p=runner.inputs(seq[D:]);N=len(p);pos=ar(N)
    region=gpu(regions(d))
    for j in range(31):
        with s.layers(j)as(b,):
            writes=[]
            def save(m,args,out):writes.append(out[ar(len(out)),p[len(writes)*48:len(writes)*48+len(out)]].clone())
            if j==30:hh=b.mlp.register_forward_hook(save)
            try:step(b,x,s.rot)
            finally:
                if j==30:hh.remove()
        s.log(f'prefix KV B{j}',int(70*(1+j)/31))
    delta=t.cat(writes);y=x[pos,p].clone()
    rec=collections.defaultdict(list)
    with s.layers(31)as(b,):
        kv=step(b,x,s.rot,s.W);del x
        hd=b.self_attn.head_dim;assert hd==128
        for ii in pos.split(32):
            n=len(ii);pp=p[ii];kk,vv=(a[ii]for a in kv)
            q=b.self_attn.q_proj(b.input_layernorm(y[ii])).view(n,32,1,128)[:,14:15]
            co,si=(a[0,pp,None,:]for a in s.rot)
            q=apply_rotary_pos_emb(q,q,co,si)[0]
            L=(q[:,0]@kk[:,3].transpose(-1,-2)).squeeze(1)*b.self_attn.scaling
            prob=L.masked_fill(region[ii]<0,-t.inf).softmax(1)
            by=prob[:,None,:]*(region[ii,None]==ar(4)[None,:,None])
            pieces=by@vv[:,3]
            C=len(conditions);z=y[ii].repeat(C,1,1)
            for i in [3,4,6]:z[i]-=delta[ii]
            def mod(m,args):
                v=args[0].view(C,n,32,128);a=v.clone();actual=v[0,:,14]
                rec['maxErr'].append(cpu((actual-pieces.sum(1)).abs().amax(1)))
                a[1,:,14]=0;a[2,:,14]=pieces.sum(1)
                a[4,:,14]=actual;a[5,:,14]=v[3,:,14];a[6,:,14]=0
                for j in range(4):
                    a[7+j,:,14]=pieces[:,j];a[11+j,:,14]=actual-pieces[:,j]
                return (a.view_as(args[0]),)
            def log_branch(k):
                def hook(m,args,out):
                    rec[k].append(cpu(out.reshape(C,n,-1)[:,:,UNITS].transpose(0,1)))
                return hook
            hs=[b.self_attn.o_proj.register_forward_pre_hook(mod),b.mlp.up_proj.register_forward_hook(log_branch('up')),b.mlp.gate_proj.register_forward_hook(log_branch('gate'))]
            r=ar(n).repeat(C)
            try:ans=last(b,z.flatten(0,1),(kk[r],vv[r]),pp[r])
            finally:
                for hh in hs:hh.remove()
            rec['y'].append(cpu(ans.reshape(C,n,-1).transpose(0,1)))
            rec['mass'].append(cpu(by.sum(-1)));rec['prob'].append(cpu(prob))
            W=b.self_attn.o_proj.weight[:,14*hd:15*hd]
            rec['proj'].append(cpu(pieces@(W.T@(b.mlp.up_proj.weight[UNITS]*b.post_attention_layernorm.weight).T)))
            rec['norm'].append(cpu((pieces@W.T).norm(dim=-1)))
            if int(ii[0])%320==0:s.log(f'source {int(ii[0])}/{N}',70+int(17*int(ii[0])/N))
    rec={k:np.concatenate(v)for k,v in rec.items()}
    w=s.load('lm_head.weight')
    for k,v in score(gpu(rec.pop('y')).reshape(-1,s.H),w).items():rec[k]=v.reshape(N,C,*v.shape[1:])
    rec['region']=cpu(region);np.savez(s.out/'sources.npz',**rec)
    main=np.load(R/'main/cause.npz')
    assert rec['maxErr'].max()<.001
    for a,key in [(0,'clean'),(1,'head'),(2,'clean'),(3,'mlp'),(6,'joint')]:
        ix=arms.index(key)
        err=float(abs(rec['gap'][:,a]-main['gap'][:,ix]).max())
        assert err<.01 and np.mean(rec['ids'][:,a,0]!=main['ids'][:,ix,0])<.01,(key,err)
    write(s.out/'conditions.json',dict(arms=conditions,regions=labels,maxErr=float(rec['maxErr'].max())))
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[Path(__file__),R/'main/lock.json',R/'main/cause.npz',R/'bridge_protocol.md',R/'seal.json']
        assert not(R/'bridge_seal.json').exists()
        write(R/'bridge_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:run(inspect_path,'bridge')
